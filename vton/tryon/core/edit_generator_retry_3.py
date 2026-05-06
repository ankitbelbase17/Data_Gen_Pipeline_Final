"""
Flux.2-Klein 9B Try-On Image Generator — Retry Pass 3
======================================================
Reads incorrect triplets from:
    dataset_v3/dataset_ultimate_6/{diff}/{gender}/tryon_image/*.json

Each JSON contains an 'improved_prompt' field written by edit_evaluator_3.py.

The tryon filenames in dataset_ultimate_6 already carry a label suffix,
e.g. mh_000001_e01_mc00101_upper_incorrect.png
The corresponding cloth and person files are resolved as:
    cloth_fname  = strip trailing _correct/_incorrect from png stem + ".png"
                   e.g. mh_000001_e01_mc00101_upper.png
    person_fname = first 3 underscore tokens of cloth stem + ".png"
                   e.g. mh_000001_e01.png

Uses improved_prompt + person + cloth images to re-generate with Flux.

Writes to dataset_v3/dataset_ultimate_7/{diff}/{gender}/:
    tryon_image/{name}.png   — Flux generation  (NO JSONs written here, same name as cloth)
    initial_person_image/{name}.png  — copied from dataset_ultimate_6
    cloth_image/{name}.png           — copied from dataset_ultimate_6

Skips any tryon PNG that already exists in dataset_ultimate_7 (re-run safe).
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
from typing import List, Dict, Optional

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

_LABEL_SUFFIXES = ("_correct", "_incorrect")


def _strip_label_suffix(stem: str) -> str:
    """Remove trailing _correct / _incorrect from a stem."""
    for suffix in _LABEL_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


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

class Retry3FluxDataset(Dataset):
    """
    Scans dataset_ultimate_6/{diff}/{gender}/tryon_image/*.json for items
    whose corresponding output PNG does NOT yet exist in dataset_ultimate_7.

    For each JSON:
      png_stem    = json_fname without .json
      cloth_stem  = strip _correct/_incorrect from png_stem
      cloth_fname = cloth_stem + ".png"   (lookup in u6 cloth_image/)
      person_fname = parts[0]_parts[1]_parts[2].png  (first 3 tokens of cloth_stem)
      out_tryon   = dataset_ultimate_7/.../tryon_image/{cloth_stem}.png
    (same name as cloth_fname — no label suffix)
    """

    def __init__(self, dataset_v3_dir: str, rank: int = 0, world_size: int = 1,
                 category_limit: int = -1):
        self.dataset_v3_dir = dataset_v3_dir
        u6_root = os.path.join(dataset_v3_dir, "dataset_ultimate_6")
        u7_root = os.path.join(dataset_v3_dir, "dataset_ultimate_7")

        if not os.path.exists(u6_root):
            log(f"WARNING: dataset_ultimate_6 not found: {u6_root}")
            self.samples: List[Dict] = []
            return

        all_samples: List[Dict] = []

        for diff in ["easy", "medium", "hard"]:
            for gender in ["male", "female"]:
                u6_base       = os.path.join(u6_root, diff, gender)
                u6_tryon_dir  = os.path.join(u6_base, "tryon_image")
                u6_person_dir = os.path.join(u6_base, "initial_person_image")
                u6_cloth_dir  = os.path.join(u6_base, "cloth_image")

                u7_base       = os.path.join(u7_root, diff, gender)
                u7_tryon_dir  = os.path.join(u7_base, "tryon_image")
                u7_person_dir = os.path.join(u7_base, "initial_person_image")
                u7_cloth_dir  = os.path.join(u7_base, "cloth_image")

                if not os.path.exists(u6_tryon_dir):
                    continue
                if not os.path.exists(u6_person_dir) or not os.path.exists(u6_cloth_dir):
                    log(f"WARNING: Missing person or cloth dir in dataset_ultimate_6 "
                        f"for {diff}/{gender}, skipping.")
                    continue

                # Create output dirs upfront
                os.makedirs(u7_tryon_dir,  exist_ok=True)
                os.makedirs(u7_person_dir, exist_ok=True)
                os.makedirs(u7_cloth_dir,  exist_ok=True)

                person_files = {f for f in os.listdir(u6_person_dir) if f.endswith(".png")}
                cloth_files  = {f for f in os.listdir(u6_cloth_dir)  if f.endswith(".png")}

                json_files = sorted(
                    f for f in os.listdir(u6_tryon_dir) if f.endswith(".json")
                )

                category_count = 0
                for json_fname in json_files:
                    png_stem  = json_fname.replace(".json", "")
                    png_fname = f"{png_stem}.png"

                    # Read improved_prompt and label from JSON
                    json_path = os.path.join(u6_tryon_dir, json_fname)
                    try:
                        with open(json_path, "r", encoding="utf-8") as jf:
                            eval_data = json.load(jf)
                        prompt: Optional[str] = eval_data.get("improved_prompt")
                        label: str = eval_data.get("label", "incorrect").strip().lower()
                    except Exception as e:
                        log(f"WARNING: Could not read {json_path}: {e}")
                        prompt = None
                        label  = "incorrect"

                    # Cloth stem = strip _correct/_incorrect from the png stem
                    cloth_stem  = _strip_label_suffix(png_stem)
                    cloth_fname = f"{cloth_stem}.png"

                    if not prompt:
                        prompt = _fallback_prompt(cloth_stem)

                    # Person: first 3 underscore tokens of cloth stem
                    parts = cloth_stem.split("_")
                    if len(parts) < 3:
                        log(f"Unexpected filename format (< 3 cloth parts): {json_fname}")
                        continue
                    person_base  = f"{parts[0]}_{parts[1]}_{parts[2]}"
                    person_fname = f"{person_base}.png"

                    if person_fname not in person_files:
                        log(f"Person not found: {person_fname} ({json_fname})")
                        continue
                    if cloth_fname not in cloth_files:
                        log(f"Cloth not found: {cloth_fname} ({json_fname})")
                        continue

                    # Output tryon filename: same as cloth_stem (no label suffix)
                    out_tryon_fname = cloth_fname  # e.g. mh_000001_e01_mc00101_upper.png

                    # Skip if already generated in dataset_ultimate_7 (re-run safe)
                    if os.path.exists(os.path.join(u7_tryon_dir, out_tryon_fname)):
                        continue

                    all_samples.append({
                        "prompt":       prompt,
                        "person_path":  os.path.join(u6_person_dir, person_fname),
                        "cloth_path":   os.path.join(u6_cloth_dir,  cloth_fname),
                        "out_tryon":    os.path.join(u7_tryon_dir,  out_tryon_fname),
                        "out_person":   os.path.join(u7_person_dir, person_fname),
                        "out_cloth":    os.path.join(u7_cloth_dir,  cloth_fname),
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
    Async writer:
      - Saves generated tryon PNG to dataset_ultimate_7/tryon_image/
      - Copies person PNG to dataset_ultimate_7/initial_person_image/
      - Copies cloth PNG to dataset_ultimate_7/cloth_image/
    No JSONs are written in dataset_ultimate_7.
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
                img.save(out_tryon, format="PNG")
                if not os.path.exists(out_person):
                    shutil.copy2(src_person, out_person)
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

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_v3_dir", type=str, required=True,
                        help="Root of dataset_v3; must contain dataset_ultimate_6/")
    parser.add_argument("--model_path",     type=str, required=True,
                        help="Path or HF ID for Flux.2-klein-9B")
    parser.add_argument("--batch_size",     type=int, default=1)
    parser.add_argument("--num_workers",    type=int, default=16)
    parser.add_argument("--category_limit", type=int, default=-1)
    args = parser.parse_args()

    JOB_START = datetime.now()

    if IS_MAIN:
        print(f"\n{'='*60}", flush=True)
        print(f"Flux Retry Generator 3  |  {WORLD_SIZE} workers", flush=True)
        print(f"Source  : {args.dataset_v3_dir}/dataset_ultimate_6", flush=True)
        print(f"Dest    : {args.dataset_v3_dir}/dataset_ultimate_7", flush=True)
        print(f"{'='*60}\n", flush=True)

    device = "cuda:0"

    log("Scanning dataset_ultimate_6 for ungenerated items ...")
    dataset = Retry3FluxDataset(
        dataset_v3_dir=args.dataset_v3_dir,
        rank=RANK,
        world_size=WORLD_SIZE,
        category_limit=args.category_limit,
    )

    if len(dataset) == 0:
        log("Nothing to generate.")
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
                    batch["out_tryons"][j],
                    batch["person_paths"][j],
                    batch["out_persons"][j],
                    batch["cloth_paths"][j],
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
    log("Flux Retry Generation 3 Complete.")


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
