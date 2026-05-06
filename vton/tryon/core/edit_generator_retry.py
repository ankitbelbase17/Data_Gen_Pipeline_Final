"""
Flux.2-Klein 9B Try-On Image Generator — Retry Pass
=====================================================
Reads incorrect triplets from:
    dataset_v3/dataset_ultimate_1/{diff}/{gender}/tryon_image/*.json

Each JSON contains an 'improved_prompt' field written by the evaluator.
Uses that prompt to re-generate with Flux.

Writes to dataset_v3/dataset_ultimate_2/{diff}/{gender}/:
    tryon_image/{name}.png          — Flux generation (no JSONs here)
    initial_person_image/{name}.png — copied from dataset_ultimate_1
    cloth_image/{name}.png          — copied from dataset_ultimate_1

Naming convention is identical to dataset_ultimate_1.
Skips any tryon PNG that already exists in dataset_ultimate_2.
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


def _fallback_prompt(fname: str) -> str:
    """Build a DRESS_INFO prompt from filename, or use generic fallback."""
    cloth_no_ext   = fname.replace(".png", "").lower()
    best_match_len = -1
    found_name = found_type = found_desc = None
    for d in DRESS_INFO:
        key = d["name"].replace(" ", "_").lower()
        if cloth_no_ext.endswith(key) and len(key) > best_match_len:
            best_match_len = len(key)
            found_name = d["name"]
            found_type = d["dress_type"]
            found_desc = d["description"]
    if found_desc:
        return (f"Make this person wear this dress, which is a {found_name}, "
                f"a {found_type} characterized by its {found_desc}.")
    return "Make this person try on this cloth."


class RetryFluxDataset(Dataset):
    """
    Scans dataset_ultimate_1/{diff}/{gender}/tryon_image/*.json for items
    whose corresponding PNG does NOT yet exist in dataset_ultimate_2.

    For each item the prompt is taken from json["improved_prompt"] when
    present (NOT_SUCCESS cases); REJECT / SUCCESS sidecars have no
    improved_prompt so the DRESS_INFO fallback is used.
    """

    def __init__(self, dataset_v3_dir: str, rank: int = 0, world_size: int = 1,
                 category_limit: int = -1):
        self.dataset_v3_dir = dataset_v3_dir
        u1_root = os.path.join(dataset_v3_dir, "dataset_ultimate_1")
        u2_root = os.path.join(dataset_v3_dir, "dataset_ultimate_2")

        if not os.path.exists(u1_root):
            log(f"WARNING: dataset_ultimate_1 not found: {u1_root}")
            self.samples: List[Dict] = []
            return

        all_samples: List[Dict] = []

        for diff in ["easy", "medium", "hard"]:
            for gender in ["male", "female"]:
                u1_base        = os.path.join(u1_root, diff, gender)
                u1_tryon_dir   = os.path.join(u1_base, "tryon_image")
                u1_person_dir  = os.path.join(u1_base, "initial_person_image")
                u1_cloth_dir   = os.path.join(u1_base, "cloth_image")

                u2_base        = os.path.join(u2_root, diff, gender)
                u2_tryon_dir   = os.path.join(u2_base, "tryon_image")
                u2_person_dir  = os.path.join(u2_base, "initial_person_image")
                u2_cloth_dir   = os.path.join(u2_base, "cloth_image")

                if not os.path.exists(u1_tryon_dir):
                    continue
                if not os.path.exists(u1_person_dir) or not os.path.exists(u1_cloth_dir):
                    log(f"WARNING: Missing person or cloth dir in dataset_ultimate_1 "
                        f"for {diff}/{gender}, skipping.")
                    continue

                # Create output dirs upfront
                os.makedirs(u2_tryon_dir,  exist_ok=True)
                os.makedirs(u2_person_dir, exist_ok=True)
                os.makedirs(u2_cloth_dir,  exist_ok=True)

                person_files = {f for f in os.listdir(u1_person_dir) if f.endswith(".png")}
                cloth_files  = {f for f in os.listdir(u1_cloth_dir)  if f.endswith(".png")}

                json_files = sorted(
                    f for f in os.listdir(u1_tryon_dir) if f.endswith(".json")
                )

                category_count = 0
                for json_fname in json_files:
                    png_fname = json_fname.replace(".json", ".png")

                    # Skip if already generated in dataset_ultimate_2
                    if os.path.exists(os.path.join(u2_tryon_dir, png_fname)):
                        continue

                    # Resolve person filename: first 3 underscore tokens
                    parts = png_fname.replace(".png", "").split("_")
                    if len(parts) < 3:
                        continue
                    person_base          = f"{parts[0]}_{parts[1]}_{parts[2]}"
                    expected_person_file = f"{person_base}.png"

                    if expected_person_file not in person_files:
                        log(f"Person not found: {expected_person_file} ({png_fname})")
                        continue
                    if png_fname not in cloth_files:
                        log(f"Cloth not found: {png_fname}")
                        continue

                    # Read improved_prompt from JSON; fall back if absent (REJECT case)
                    json_path = os.path.join(u1_tryon_dir, json_fname)
                    try:
                        with open(json_path, "r", encoding="utf-8") as jf:
                            eval_data = json.load(jf)
                        prompt: Optional[str] = eval_data.get("improved_prompt")
                    except Exception as e:
                        log(f"WARNING: Could not read {json_path}: {e}")
                        prompt = None

                    if not prompt:
                        prompt = _fallback_prompt(png_fname)

                    all_samples.append({
                        "prompt":       prompt,
                        "person_path":  os.path.join(u1_person_dir, expected_person_file),
                        "cloth_path":   os.path.join(u1_cloth_dir,  png_fname),
                        "out_tryon":    os.path.join(u2_tryon_dir,  png_fname),
                        "out_person":   os.path.join(u2_person_dir, expected_person_file),
                        "out_cloth":    os.path.join(u2_cloth_dir,  png_fname),
                        "fname":        png_fname,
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
        "prompts":       [b["prompt"]        for b in batch],
        "person_images": [b["person_image"]  for b in batch],
        "cloth_images":  [b["cloth_image"]   for b in batch],
        "out_tryons":    [b["out_tryon"]     for b in batch],
        "out_persons":   [b["out_person"]    for b in batch],
        "out_cloths":    [b["out_cloth"]     for b in batch],
        "person_paths":  [b["person_path"]   for b in batch],
        "cloth_paths":   [b["cloth_path"]    for b in batch],
    }


class BackgroundWriter:
    """
    Async writer:
      - Saves generated tryon PNG to dataset_ultimate_2/tryon_image/
      - Copies person PNG to dataset_ultimate_2/initial_person_image/
      - Copies cloth PNG to dataset_ultimate_2/cloth_image/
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
                # Copy person image
                if not os.path.exists(out_person):
                    shutil.copy2(src_person, out_person)
                # Copy cloth image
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
            try:
                pipe.transformer = torch.compile(
                    pipe.transformer,
                    mode="max-autotune",
                    fullgraph=False,
                )
                log("torch.compile applied to transformer (max-autotune)")
            except Exception as compile_err:
                log(f"torch.compile failed ({compile_err}), continuing without it")
            log(f"Model ready in {time.time() - t0:.1f}s")
            return pipe
        except torch.cuda.OutOfMemoryError:
            log("FATAL: CUDA OOM during model load — not retryable.")
            raise
        except Exception as e:
            log(f"Pipeline load attempt {attempt} failed: {e}")
            if attempt < max_retries:
                torch.cuda.empty_cache()
                gc.collect()
                time.sleep(30)
            else:
                raise


@torch.inference_mode()
def run_inference(pipe, prompts, person_imgs, cloth_imgs, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    image_list = [person_imgs[0], cloth_imgs[0]]
    result = pipe(
        prompt=prompts,
        image=image_list,
        height=IMAGE_HEIGHT,
        width=IMAGE_WIDTH,
        guidance_scale=GUIDANCE_SCALE,
        num_inference_steps=NUM_STEPS,
        generator=generator,
    )
    return result.images


def main():
    faulthandler.enable(all_threads=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_v3_dir", type=str, required=True,
                        help="Root of dataset_v3; must contain dataset_ultimate_1/")
    parser.add_argument("--model_path", type=str,
                        default="black-forest-labs/FLUX.2-klein-9B")
    parser.add_argument("--batch_size",     type=int, default=1)
    parser.add_argument("--num_workers",    type=int, default=8)
    parser.add_argument("--category_limit", type=int, default=-1,
                        help="Per-category sample cap (for testing)")
    args = parser.parse_args()

    JOB_START = datetime.now()

    if IS_MAIN:
        print(f"\n{'='*60}", flush=True)
        print(f"Try-On Retry Generator  |  {WORLD_SIZE} workers", flush=True)
        print(f"dataset_v3_dir : {args.dataset_v3_dir}", flush=True)
        print(f"{'='*60}\n", flush=True)

    device_id = 0 if torch.cuda.device_count() == 1 else LOCAL_RANK
    torch.cuda.set_device(device_id)
    device = f"cuda:{device_id}"

    log("Scanning dataset_ultimate_1 for items to retry ...")
    dataset = RetryFluxDataset(
        dataset_v3_dir=args.dataset_v3_dir,
        rank=RANK,
        world_size=WORLD_SIZE,
        category_limit=args.category_limit,
    )

    if len(dataset) == 0:
        log("Nothing to generate.")
        return

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=False,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=True if args.num_workers > 0 else False,
        drop_last=False,
    )

    pipe   = load_pipeline(args.model_path, device)
    writer = BackgroundWriter(num_workers=8)

    # Warmup
    log("Warming up ...")
    t_warmup = time.time()
    first = dataset[0]
    _ = run_inference(
        pipe,
        prompts=[first["prompt"]],
        person_imgs=[first["person_image"]],
        cloth_imgs=[first["cloth_image"]],
        device=device,
        seed=42 + RANK,
    )
    torch.cuda.synchronize(torch.device(device))
    log(f"Warmup done in {time.time() - t_warmup:.1f}s")

    t_start    = time.time()
    generated  = 0
    errors     = 0

    for batch_idx, batch in enumerate(dataloader):
        prompts      = batch["prompts"]
        person_imgs  = batch["person_images"]
        cloth_imgs   = batch["cloth_images"]
        out_tryons   = batch["out_tryons"]
        out_persons  = batch["out_persons"]
        out_cloths   = batch["out_cloths"]
        src_persons  = batch["person_paths"]
        src_cloths   = batch["cloth_paths"]

        try:
            t0 = time.time()
            result_images = run_inference(
                pipe,
                prompts=prompts,
                person_imgs=person_imgs,
                cloth_imgs=cloth_imgs,
                device=device,
                seed=hash(prompts[0]) % (2 ** 31),
            )
            torch.cuda.synchronize(torch.device(device))
            inf_time = time.time() - t0

            for img, out_tryon, src_person, out_person, src_cloth, out_cloth in zip(
                result_images, out_tryons, src_persons, out_persons, src_cloths, out_cloths
            ):
                writer.submit(img, out_tryon, src_person, out_person, src_cloth, out_cloth)

            generated += len(prompts)
            log(f"Batch {batch_idx+1}/{len(dataloader)} | {len(prompts)} images | {inf_time:.1f}s")

        except Exception as e:
            errors += len(prompts)
            log(f"ERROR in batch {batch_idx}: {e}")
            torch.cuda.empty_cache()
            gc.collect()

    writer.stop()

    total_time = time.time() - t_start
    log(f"\n{'─'*50}")
    log(f"SUMMARY  (Rank {RANK} / GPU {LOCAL_RANK})")
    log(f"{'─'*50}")
    log(f"  Generated : {generated}")
    log(f"  Errors    : {errors}")
    log(f"  Wall time : {total_time:.2f}s")
    log(f"  Job start : {JOB_START}")
    log(f"  Job end   : {datetime.now()}")
    log(f"{'─'*50}\n")
    log("Retry Generation Stage Complete.")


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
