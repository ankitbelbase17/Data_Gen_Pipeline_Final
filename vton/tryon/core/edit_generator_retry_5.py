"""
Flux.2-Klein 9B Try-On Image Generator — Retry Pass 5
======================================================
Reads JSON triplets from:
    dataset_v3/dataset_ultimate_12/{diff}/{gender}/tryon_image/*.json

Each JSON must contain an 'improved_prompt' field (written by an evaluator pass).

Filenames in dataset_ultimate_12 have NO label suffix (clean names), e.g.:
    tryon_image/mh_000001_e01_mc00101_upper.json
    cloth_image/mh_000001_e01_mc00101_upper.png   (same stem as JSON)
    initial_person_image/mh_000001_e01.png         (first 3 underscore tokens of the stem)

Uses improved_prompt + person + cloth images to generate with Flux.2-klein-9B.

Writes to dataset_v3/dataset_ultimate_13/{diff}/{gender}/:
    tryon_image/{stem}.png               — Flux.2 generation result  (NO JSONs written)
    initial_person_image/{person}.png    — copied from dataset_ultimate_12
    cloth_image/{stem}.png               — copied from dataset_ultimate_12

Directory structure of dataset_ultimate_13 mirrors dataset_ultimate_12 exactly.

Skips any tryon PNG that already exists in dataset_ultimate_13 (re-run safe).

How Flux receives images
------------------------
Flux.2KleinPipeline accepts a list via the `image=` kwarg.
    image = [person_image, cloth_image]
              ^index 0           ^index 1

  • index 0  →  initial_person_image  — the subject whose body will be used
  • index 1  →  cloth_image           — the garment to be virtually tried on

The person image is always passed FIRST so Flux treats it as the reference
body/identity, and the cloth image is passed SECOND as the item to put on.
"""

import argparse
import faulthandler
import gc
import json
import os
import queue
import shutil
import signal
import sys
import threading
import time
import traceback as tb
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

RANK       = int(os.environ.get("RANK",       os.environ.get("SLURM_PROCID",  "0")))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS",  "1")))
IS_MAIN    = (RANK == 0)


def log(msg: str):
    print(f"[GPU {LOCAL_RANK} | RANK {RANK}] {msg}", flush=True)


try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from diffusers import Flux2KleinPipeline
except ImportError as e:
    print(f"[RANK {RANK}] CRITICAL IMPORT ERROR: {e}", flush=True)
    sys.exit(1)

try:
    sys.path.append(os.path.dirname(__file__))
    from ALL_DRESS_INFO import DRESS_INFO
except ImportError:
    log("Warning: ALL_DRESS_INFO.py not found, garment prompts will use fallback.")
    DRESS_INFO = []

IMAGE_HEIGHT   = 1024
IMAGE_WIDTH    = 1024
NUM_STEPS      = 4
GUIDANCE_SCALE = 1.0


def _fallback_prompt(cloth_stem: str) -> str:
    """Build a DRESS_INFO prompt from the cloth stem, or generic if no match."""
    cloth_lower    = cloth_stem.lower()
    best_match_len = -1
    found_name = found_type = found_desc = None
    for d in DRESS_INFO:
        key = d["name"].replace(" ", "_").lower()
        if cloth_lower.endswith(key) and len(key) > best_match_len:
            best_match_len = len(key)
            found_name = d["name"]
            found_type = d["dress_type"]
            found_desc = d["description"]
    if found_desc:
        return (f"Make this person wear this dress, which is a {found_name}, "
                f"a {found_type} characterized by its {found_desc}.")
    return "Make this person try on this cloth."


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class Retry5FluxDataset(Dataset):
    """
    Scans dataset_ultimate_12/{diff}/{gender}/tryon_image/*.json for items
    whose corresponding output PNG does NOT yet exist in dataset_ultimate_13.

    Filename convention (no label suffix, clean names):
      json_fname   = mh_000001_e01_mc00101_upper.json
      cloth_fname  = mh_000001_e01_mc00101_upper.png   (same stem as JSON)
      person_fname = mh_000001_e01.png                 (first 3 underscore tokens)
      out_tryon    = dataset_ultimate_13/.../tryon_image/mh_000001_e01_mc00101_upper.png
    """

    def __init__(self, dataset_v3_dir: str, rank: int = 0, world_size: int = 1,
                 category_limit: int = -1):
        self.dataset_v3_dir = dataset_v3_dir
        src_root = os.path.join(dataset_v3_dir, "dataset_ultimate_12")
        dst_root = os.path.join(dataset_v3_dir, "dataset_ultimate_13")

        if not os.path.exists(src_root):
            log(f"WARNING: dataset_ultimate_12 not found: {src_root}")
            self.samples: List[Dict] = []
            return

        all_samples: List[Dict] = []

        for diff in ["easy", "medium", "hard"]:
            for gender in ["male", "female"]:
                src_base       = os.path.join(src_root, diff, gender)
                src_tryon_dir  = os.path.join(src_base, "tryon_image")
                src_person_dir = os.path.join(src_base, "initial_person_image")
                src_cloth_dir  = os.path.join(src_base, "cloth_image")

                dst_base       = os.path.join(dst_root, diff, gender)
                dst_tryon_dir  = os.path.join(dst_base, "tryon_image")
                dst_person_dir = os.path.join(dst_base, "initial_person_image")
                dst_cloth_dir  = os.path.join(dst_base, "cloth_image")

                if not os.path.exists(src_tryon_dir):
                    continue
                if not os.path.exists(src_person_dir) or not os.path.exists(src_cloth_dir):
                    log(f"WARNING: Missing person or cloth dir in dataset_ultimate_12 "
                        f"for {diff}/{gender}, skipping.")
                    continue

                # Create output dirs upfront (mirror structure)
                os.makedirs(dst_tryon_dir,  exist_ok=True)
                os.makedirs(dst_person_dir, exist_ok=True)
                os.makedirs(dst_cloth_dir,  exist_ok=True)

                person_files = {f for f in os.listdir(src_person_dir) if f.endswith(".png")}
                cloth_files  = {f for f in os.listdir(src_cloth_dir)  if f.endswith(".png")}

                json_files = sorted(
                    f for f in os.listdir(src_tryon_dir) if f.endswith(".json")
                )

                if not json_files:
                    log(f"No JSON files found in {src_tryon_dir} — skipping.")
                    continue

                category_count = 0
                for json_fname in json_files:
                    png_stem    = json_fname.replace(".json", "")
                    cloth_fname = f"{png_stem}.png"  # same stem, no stripping needed

                    # Read improved_prompt from JSON
                    json_path = os.path.join(src_tryon_dir, json_fname)
                    try:
                        with open(json_path, "r", encoding="utf-8") as jf:
                            eval_data = json.load(jf)
                        prompt: Optional[str] = eval_data.get("improved_prompt")
                    except Exception as e:
                        log(f"WARNING: Could not read {json_path}: {e}")
                        prompt = None

                    if not prompt:
                        prompt = _fallback_prompt(png_stem)

                    # Person: first 3 underscore tokens of the cloth stem
                    # e.g. "mh_000001_e01_mc00101_upper" → "mh_000001_e01"
                    parts = png_stem.split("_")
                    if len(parts) < 3:
                        log(f"Unexpected filename format (< 3 parts): {json_fname}")
                        continue
                    person_base  = f"{parts[0]}_{parts[1]}_{parts[2]}"
                    person_fname = f"{person_base}.png"

                    if person_fname not in person_files:
                        log(f"Person not found: {person_fname} (from {json_fname})")
                        continue
                    if cloth_fname not in cloth_files:
                        log(f"Cloth not found: {cloth_fname} (from {json_fname})")
                        continue

                    out_tryon_fname = cloth_fname  # tryon and cloth share the same filename

                    # Skip if already generated in dataset_ultimate_13 (re-run safe)
                    if os.path.exists(os.path.join(dst_tryon_dir, out_tryon_fname)):
                        continue

                    all_samples.append({
                        "prompt":       prompt,
                        "person_path":  os.path.join(src_person_dir, person_fname),
                        "cloth_path":   os.path.join(src_cloth_dir,  cloth_fname),
                        "out_tryon":    os.path.join(dst_tryon_dir,  out_tryon_fname),
                        "out_person":   os.path.join(dst_person_dir, person_fname),
                        "out_cloth":    os.path.join(dst_cloth_dir,  cloth_fname),
                        "fname":        out_tryon_fname,
                        "diff":         diff,
                        "gender":       gender,
                    })

                    category_count += 1
                    if category_limit > 0 and category_count >= category_limit:
                        break

        my_samples = [s for i, s in enumerate(all_samples) if i % world_size == rank]
        self.samples = my_samples
        log(f"Dataset: Total={len(all_samples)} | Shard(Rank {rank})={len(my_samples)} items.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        person_img = Image.open(s["person_path"]).convert("RGB").resize(
            (IMAGE_WIDTH, IMAGE_HEIGHT), Image.LANCZOS
        )
        cloth_img = Image.open(s["cloth_path"]).convert("RGB").resize(
            (IMAGE_WIDTH, IMAGE_HEIGHT), Image.LANCZOS
        )
        return {
            "person_image": person_img,
            "cloth_image":  cloth_img,
            "prompt":       s["prompt"],
            "out_tryon":    s["out_tryon"],
            "out_person":   s["out_person"],
            "out_cloth":    s["out_cloth"],
            "person_path":  s["person_path"],
            "cloth_path":   s["cloth_path"],
        }


def collate_fn(batch: List[Dict]) -> Dict:
    return {
        "prompts":       [b["prompt"]       for b in batch],
        "person_images": [b["person_image"] for b in batch],
        "cloth_images":  [b["cloth_image"]  for b in batch],
        "out_tryons":    [b["out_tryon"]    for b in batch],
        "out_persons":   [b["out_person"]   for b in batch],
        "out_cloths":    [b["out_cloth"]    for b in batch],
        "person_paths":  [b["person_path"]  for b in batch],
        "cloth_paths":   [b["cloth_path"]   for b in batch],
    }


# ---------------------------------------------------------------------------
# Async writer
# ---------------------------------------------------------------------------

class BackgroundWriter:
    """
    Writes results asynchronously to avoid blocking the GPU:
      - Saves Flux-generated tryon PNG to dataset_ultimate_13/tryon_image/
      - Copies person PNG  to dataset_ultimate_13/initial_person_image/
      - Copies cloth PNG   to dataset_ultimate_13/cloth_image/
    No JSONs are written in dataset_ultimate_13.
    """

    def __init__(self, num_workers: int = 8):
        self._q: queue.Queue = queue.Queue(maxsize=128)
        self._saved  = 0
        self._errors = 0
        self._lock   = threading.Lock()
        self._workers = []
        for _ in range(num_workers):
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
            self._workers.append(t)

    def _worker(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            try:
                img, out_tryon, src_person, out_person, src_cloth, out_cloth = item
                Path(out_tryon).parent.mkdir(parents=True, exist_ok=True)
                # Save Flux generation result as tryon PNG
                img.save(out_tryon, format="PNG")
                # Copy source person image (initial_person_image)
                if not os.path.exists(out_person):
                    shutil.copy2(src_person, out_person)
                # Copy source cloth image (cloth_image)
                if not os.path.exists(out_cloth):
                    shutil.copy2(src_cloth, out_cloth)
                with self._lock:
                    self._saved += 1
            except Exception as e:
                log(f"[BackgroundWriter] Error: {e}")
                with self._lock:
                    self._errors += 1
            finally:
                self._q.task_done()

    def submit(self, img, out_tryon, src_person, out_person, src_cloth, out_cloth):
        self._q.put((img, out_tryon, src_person, out_person, src_cloth, out_cloth))

    def stop(self):
        self._q.join()
        for _ in self._workers:
            self._q.put(None)
        for t in self._workers:
            t.join()
        log(f"[BackgroundWriter] Done. Saved={self._saved}, Errors={self._errors}")


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def load_pipeline(model_path: str, device: str, max_retries: int = 3):
    for attempt in range(1, max_retries + 1):
        log(f"Loading FLUX.2-klein-9B (attempt {attempt}/{max_retries}) ...")
        t0 = time.time()
        try:
            try:
                pipe = Flux2KleinPipeline.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="flash_attention_2",
                )
                log("Flash Attention 2 enabled")
            except Exception as e:
                log(f"FA2 failed ({e}), falling back to default attention")
                pipe = Flux2KleinPipeline.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                )
            pipe = pipe.to(device)
            pipe.set_progress_bar_config(disable=True)
            log(f"Model ready in {time.time() - t0:.1f}s")
            return pipe
        except torch.cuda.OutOfMemoryError:
            log("FATAL: CUDA OOM during model load — not retryable.")
            raise
        except Exception as e:
            log(f"Model load attempt {attempt} failed: {e}")
            if attempt < max_retries:
                torch.cuda.empty_cache()
                gc.collect()
                time.sleep(30)
            else:
                raise


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    faulthandler.enable(all_threads=True)

    parser = argparse.ArgumentParser(
        description="Flux.2-klein-9B try-on generator: dataset_ultimate_12 → dataset_ultimate_13"
    )
    parser.add_argument("--dataset_v3_dir", type=str, required=True,
                        help="Root of dataset_v3; must contain dataset_ultimate_12/")
    parser.add_argument("--model_path",     type=str, required=True,
                        help="Path or HF ID for Flux.2-klein-9B")
    parser.add_argument("--batch_size",     type=int, default=1)
    parser.add_argument("--num_workers",    type=int, default=16)
    parser.add_argument("--category_limit", type=int, default=-1,
                        help="Max items per diff/gender bucket (test mode)")
    args = parser.parse_args()

    JOB_START = datetime.now()

    if IS_MAIN:
        print(f"\n{'='*60}", flush=True)
        print(f"Flux Retry Generator 5  |  {WORLD_SIZE} workers", flush=True)
        print(f"Source  : {args.dataset_v3_dir}/dataset_ultimate_12", flush=True)
        print(f"Dest    : {args.dataset_v3_dir}/dataset_ultimate_13", flush=True)
        print(f"Output  : PNGs only (no JSONs)", flush=True)
        print(f"{'='*60}\n", flush=True)

    device = "cuda:0"

    log("Scanning dataset_ultimate_12 for ungenerated items ...")
    dataset = Retry5FluxDataset(
        dataset_v3_dir=args.dataset_v3_dir,
        rank=RANK,
        world_size=WORLD_SIZE,
        category_limit=args.category_limit,
    )

    if len(dataset) == 0:
        log("Nothing to generate — all items already exist in dataset_ultimate_13.")
        return

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
        prefetch_factor=2,
        persistent_workers=True,
    )

    pipe   = load_pipeline(args.model_path, device)
    writer = BackgroundWriter(num_workers=8)

    total_start     = time.perf_counter()
    total_generated = 0
    batch_errors    = 0

    for batch_idx, batch in enumerate(loader):
        bsz = len(batch["prompts"])
        try:
            t0 = time.perf_counter()

            # ----------------------------------------------------------------
            # Flux image order:
            #   image[0] = person_image  (initial_person_image) — the body reference
            #   image[1] = cloth_image   — the garment to try on
            # ----------------------------------------------------------------
            image_list = [batch["person_images"][0], batch["cloth_images"][0]]

            results = pipe(
                prompt=batch["prompts"],
                image=image_list,
                height=IMAGE_HEIGHT,
                width=IMAGE_WIDTH,
                num_inference_steps=NUM_STEPS,
                guidance_scale=GUIDANCE_SCALE,
            ).images

            batch_time = time.perf_counter() - t0

            for j, img in enumerate(results):
                writer.submit(
                    img,
                    batch["out_tryons"][j],    # save Flux output → tryon_image/
                    batch["person_paths"][j],   # copy person     → initial_person_image/
                    batch["out_persons"][j],
                    batch["cloth_paths"][j],    # copy cloth      → cloth_image/
                    batch["out_cloths"][j],
                )
                per_sample_time = batch_time / bsz if bsz > 0 else 0.0
                log(
                    f"Batch {batch_idx+1}/{len(loader)} | "
                    f"{os.path.basename(batch['out_tryons'][j])} | "
                    f"batch={batch_time:.2f}s per_sample={per_sample_time:.2f}s"
                )

            total_generated += bsz

        except torch.cuda.OutOfMemoryError:
            batch_errors += 1
            log(f"OOM on batch {batch_idx} — clearing VRAM and continuing")
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            batch_errors += 1
            log(f"ERROR in batch {batch_idx}: {e}")
            torch.cuda.empty_cache()
            gc.collect()

    writer.stop()

    total_time = time.perf_counter() - total_start
    JOB_END    = datetime.now()

    log(f"\n{'─'*50}")
    log(f"SUMMARY  (Rank {RANK} / GPU {LOCAL_RANK})")
    log(f"{'─'*50}")
    log(f"  Images generated : {total_generated}")
    log(f"  Batches failed   : {batch_errors}")
    log(f"  Wall time        : {total_time:.2f}s")
    log(f"  Throughput       : {total_generated/total_time:.3f} imgs/sec" if total_time > 0 else "")
    log(f"  Job start        : {JOB_START}")
    log(f"  Job end          : {JOB_END}")
    log(f"{'─'*50}\n")

    torch.cuda.empty_cache()
    log("Flux Retry Generation 5 Complete.")


if __name__ == "__main__":
    def _segfault_handler(signum, frame):
        print(f"[RANK {RANK}] SIGSEGV caught!", flush=True)
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        os._exit(0)

    signal.signal(signal.SIGSEGV, _segfault_handler)
    try:
        main()
    except Exception:
        tb.print_exc(file=sys.stdout)
        sys.exit(1)
