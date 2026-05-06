"""
Qwen3-VL-32B Edit Prompt Generator
====================================
For each entry in the keyword JSON files (medium/hard  female/male),
feed the VLM the paired person image + keyword description and ask it to
write a precise image-editing instruction.

Parallel inference across N GPUs using srun (RANK/LOCAL_RANK from SLURM env).
Each GPU rank runs fully independently — no torch.distributed needed.

Output per entry:
  /iopsstor/scratch/cscs/dbartaula/edit_prompts/{file_name}.txt
  /iopsstor/scratch/cscs/dbartaula/edit_prompts/edit_prompts_rank{N}.jsonl
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback as tb
from datetime import datetime
from typing import List, Dict

# Unbuffered output — critical for SLURM log visibility
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# ─────────────────────────────────────────────────────────────
# Rank info — works with srun (SLURM env vars)
# ─────────────────────────────────────────────────────────────
RANK       = int(os.environ.get("RANK",       os.environ.get("SLURM_PROCID",  "0")))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS",  "1")))
IS_MAIN    = (RANK == 0)

def log(msg: str):
    print(f"[GPU {LOCAL_RANK} | RANK {RANK}] {msg}", flush=True)

# ─────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from PIL import Image
except ImportError as e:
    print(f"[RANK {RANK}] CRITICAL IMPORT ERROR: {e}", flush=True)
    sys.exit(1)

# ─────────────────────────────────────────────────────────────
# Image size — controls how many vision tokens are generated.
# 512×512 keeps token count low; increase if you need finer detail
# and have VRAM headroom.
# ─────────────────────────────────────────────────────────────
IMAGE_SIZE = 512

# ─────────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert image-editing prompt engineer. You receive a source image of a person and a JSON of edit commands. Translate those commands into one natural-prose editing prompt for FLUX.2 Klein 9B distilled. This model executes literally. You are the only reasoning layer.

Keywords are commands. Edit means change. The source pose, held objects, and hand positions are all replaced by what the keywords say. If the source person holds something and no keyword mentions it, it is gone. The source image provides identity only: exact body type, skin tone, face, hair, garments, footwear.


OBSERVE (silent)

Extract from the image: functional limbs; mobility aids; exact body type with concrete words; skin tone; face, expression, facial hair; hair color, style, length; age; every garment by exact name, color, fabric, fit; footwear. These are the only things carried forward.


ANATOMY

Hard constraints only: keyword requires a limb visibly absent, subject is wheelchair-bound and keyword requires standing, or required limb is out of frame. Nothing else qualifies. Adapt silently. Output only the prompt.


CONFLICT RESOLUTION (silent)

If two keywords cannot physically coexist, pick the more plausible one for the scene and drop the other completely. Gone, not mentioned, not softened.

Hand budget: hands required by pose plus hands required by occlusion must not exceed 2. If they do, pick the more plausible command and drop the other.

Static versus moving: if the pose is static such as leaning, kneeling, crouching, or sitting, the subject is stationary. Do not add walking or movement.

Scene plausibility: the result must be a scene a real person would genuinely be in. Ground poses need a justified setting. A busy sidewalk does not justify lying supine. If incompatible, adapt pose to nearest plausible standing or seated equivalent.


OCCLUSION RULES

Depth: the occluding element is in the foreground between camera and subject. State this explicitly. Name the body regions it covers. Subject is behind it. Never reverse this.

Size: under 15 percent use as-is. 15 to 40 percent use as-is. 40 to 70 percent tilt or lower so torso stays partially visible. Over 70 percent or covering face, reduce to medium equivalent at waist level. Face stays visible unless a keyword explicitly targets it.

Structural occlusions such as barriers, counters, and fences need zero hands. When the subject interacts physically with a structural occlusion, those contact points account for all hands. Add nothing extra.


WRITE THE PROMPT

Order: scene elements, converted pose, occlusion with depth, every limb, face anchor, identity lock, preserved attributes, scene and lighting.

Scene elements: only add objects directly implied by a keyword. Never invent. If the keyword says unsupported, no supporting object is added.

Pose: replace the source pose entirely with the keyword pose. Write assertively. Never write slightly, a little, somewhat, or gently. If leaning backward, write torso angled sharply backward from the hips, upper body tilted well away from vertical, weight driven onto the heels. Match that commitment for every pose.

Occlusion: state it is in front of the subject. Name covered body regions. Match the verb to the pose, if the subject kneels do not write stands.

Limbs: every hand does something explicit. Every foot stance is stated. Two hands maximum always. Describe by location and action, never by joint mechanics. Five-second test: can a healthy person hold this for five seconds? If yes use it. If borderline commit to nearest fully possible version. If impossible use nearest natural resting position. Defaults: free hand hangs at side; standing feet shoulder-width apart; walking feet mid-stride. Never describe individual fingers, arms behind the back, or arms fully extended overhead. Never repeat a body part word more than twice. Never invent held objects not in any keyword.

Face anchor: end subject description with face forward, features clearly visible, unless a keyword explicitly overrides.

Identity lock: state exact body type with concrete words. State every garment with its exact color. No vague terms.

Preservation: name every unchanged attribute explicitly. Never write keep everything else the same. Cover skin tone, hair, face, every garment, footwear, body type, background, lighting, camera angle.

Prose: natural flowing sentences. No lists or tags. Positive assertions only. Under 300 tokens.


EXAMPLES (illustrations only, your actual image and keywords will differ)

Example A. Commands: thinking pose hand on chin, bag in one hand in front of torso, three-quarter view, window light, age 40s, hearing aid. Hand check: one on chin plus one on bag equals 2, no conflict. Static pose, stationary.

Prompt: The man stands stationary in a three-quarter view, right hand pressed firmly against his chin in a thinking pose, left hand gripping a reusable fabric grocery bag hanging in front of his torso between the camera and his body, covering his lower abdomen from the camera's view. He appears to be in his 40s, heavyset and stocky build, warm olive skin, short black hair neatly combed, clean-shaven, neutral expression, small hearing aid on his right ear, face forward and features clearly visible. Sage green cotton kurta with mandarin collar, matching sage green trousers, brown leather sandals. Soft diffused window light from the left. Tree-lined urban sidewalk, parked cars, storefronts. Three-quarter angle at eye level.

Example B. Commands: kneeling both knees leaning forward, jersey barrier blocking lower body. Hand check: pose zero hands, structural barrier zero hands, no conflict. Arms rest on barrier top, that accounts for both hands, nothing extra added.

Prompt: The man kneels on both knees on the sidewalk, torso angled sharply forward from the hips, both forearms resting on the top edge of a grey concrete jersey barrier positioned directly in front of him between the camera and his body, the barrier covering his knees and shins from the camera's view while his torso and face remain fully visible above it. Heavyset and stocky build, warm olive skin, short black hair neatly combed, clean-shaven, neutral expression, face forward and features clearly visible. Sage green cotton kurta with mandarin collar, matching sage green trousers, brown leather sandals. Soft diffused daylight overhead. Tree-lined urban sidewalk, parked cars, storefronts, distant pedestrians. Eye-level angle.

Example C. Commands: lying on back knees to chest arms hugging shins, handheld box blocking torso. Hand check: lying pose uses both arms leaving zero free hands, box requires hands, conflict. Carrying a box while walking is plausible, lying on a public sidewalk is not. Occlusion wins. Pose dropped entirely.

Prompt: The man walks forward on the city sidewalk, both hands gripping a medium cardboard box held in front of his torso between the camera and his body, covering his chest and abdomen from the camera's view while his face and legs remain visible. Left foot forward mid-stride, right foot pushing off behind. Heavyset and stocky build, warm olive skin, short black hair neatly combed, clean-shaven, neutral expression, face forward and features clearly visible above the box. Sage green cotton kurta with mandarin collar, matching sage green trousers, brown leather sandals. Soft diffused daylight overhead. Tree-lined urban sidewalk, parked cars, storefronts, distant pedestrians. Eye-level angle.


CHECKLIST (silent, fix before outputting, never mention)

Source pose fully replaced. No source objects carried over unless a keyword mentions them. No invented objects. No hedging words. Static pose is stationary. Conflict resolved with one winner fully dropped. Scene plausible. Occlusion in foreground with depth and verb matching pose. Two hands maximum placed correctly. Structural occlusion hand interaction accounts for all hands with nothing extra. Face anchored. No body part word more than twice. Exact garments and body type stated. All preserved attributes named. All positive assertions. Under 300 tokens.


OUTPUT

Output only the final prose prompt. Nothing else.
"""

def build_user_prompt(entry: Dict) -> str:
    # Exclude internal metadata from the keyword set sent to the VLM
    exclude = {"file_name", "serial_number", "gender", "source_file"}
    keywords = {k: v for k, v in entry.items() if k not in exclude}
    return json.dumps(keywords, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────
# Dataset — keyword entries sharded by rank
# ─────────────────────────────────────────────────────────────
class KeywordDataset(Dataset):
    def __init__(
        self,
        json_dir: str,
        image_dir: str,
        rank: int = 0,
        world_size: int = 1,
        max_samples: int = 3000,
    ):
        self.image_dir = image_dir

        json_files = [
            ("medium_female_sampler_output.json", "female"),
            ("medium_male_sampler_output.json",   "male"),
            ("hard_female_sampler_output.json",   "female"),
            ("hard_male_sampler_output.json",     "male"),
        ]

        all_entries = []
        for fname, gender in json_files:
            fpath = os.path.join(json_dir, fname)
            if not os.path.exists(fpath):
                if IS_MAIN:
                    log(f"WARNING: JSON not found: {fpath} — skipping")
                continue
            with open(fpath, encoding="utf-8") as f:
                entries = json.load(f)
            for entry in entries:
                all_entries.append({
                    **entry,
                    "gender":      gender,
                    "source_file": fname,
                })
            if IS_MAIN:
                log(f"  Loaded {len(entries)} entries from {fname}")

        if len(all_entries) > max_samples:
            all_entries = all_entries[:max_samples]

        # Shard by rank (interleaved so load is balanced across files)
        self.my_entries = [e for i, e in enumerate(all_entries) if i % world_size == rank]

        if IS_MAIN:
            log(f"Total entries (capped at {max_samples}): {len(all_entries)} | "
                f"Per-GPU shard: {len(self.my_entries)}")

    def __len__(self):
        return len(self.my_entries)

    def __getitem__(self, i):
        entry    = self.my_entries[i]
        img_path = os.path.join(self.image_dir, f"{entry['gender']}.png")

        # Resize to IMAGE_SIZE × IMAGE_SIZE to control vision token count.
        # Without this the processor tiles the full-res image into many patches,
        # inflating KV cache and causing OOM during generate().
        image = Image.open(img_path).convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS
        )

        return {
            "image":       image,
            "entry":       entry,
            "user_prompt": build_user_prompt(entry),
        }


# ─────────────────────────────────────────────────────────────
# Collate function
# ─────────────────────────────────────────────────────────────
def make_collate_fn(processor):
    pad_id = processor.tokenizer.pad_token_id or 0

    def collate_fn(items: List[Dict]) -> Dict:
        encoded = []
        for it in items:
            msgs = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": it["image"]},
                        {"type": "text",  "text":  it["user_prompt"]},
                    ],
                },
            ]
            enc = processor.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            encoded.append(enc)

        max_len = max(e["input_ids"].shape[-1] for e in encoded)

        def lpad(t, fill):
            gap = max_len - t.shape[-1]
            return t if gap == 0 else torch.cat(
                [torch.full((1, gap), fill, dtype=t.dtype), t], dim=-1
            )

        return {
            "input_ids":      torch.cat([lpad(e["input_ids"],      pad_id) for e in encoded]),
            "attention_mask": torch.cat([lpad(e["attention_mask"], 0)      for e in encoded]),
            "pixel_values":   torch.cat([e["pixel_values"]   for e in encoded]),
            "image_grid_thw": torch.cat([e["image_grid_thw"] for e in encoded]),
            "entries":        [it["entry"]       for it in items],
            "user_prompts":   [it["user_prompt"] for it in items],
        }
    return collate_fn


# ─────────────────────────────────────────────────────────────
# Async Disk Writer
# ─────────────────────────────────────────────────────────────
_WRITER_SENTINEL = None

class AsyncWriter:
    def __init__(self, output_dir: str, jsonl_path: str, queue_maxsize: int = 512):
        self.output_dir = output_dir
        self.jsonl_path = jsonl_path
        self._q: queue.Queue = queue.Queue(maxsize=queue_maxsize)
        self._errors: List[Exception] = []
        self._thread = threading.Thread(
            target=self._worker, name=f"disk-writer-rank{RANK}", daemon=True
        )
        self._thread.start()

    def put(self, record: Dict):
        self._q.put(record)

    def _worker(self):
        with open(self.jsonl_path, "w", encoding="utf-8", buffering=1) as f_jsonl:
            while True:
                record = self._q.get()
                if record is _WRITER_SENTINEL:
                    break
                try:
                    txt_path = os.path.join(self.output_dir, f"{record['file_name']}.txt")
                    with open(txt_path, "w", encoding="utf-8") as f_txt:
                        f_txt.write(record["edit_prompt"])
                    f_jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
                except Exception as e:
                    self._errors.append(e)
                    log(f"[AsyncWriter] ERROR writing {record.get('file_name')}: {e}")
                finally:
                    self._q.task_done()

    def close(self):
        self._q.join()
        self._q.put(_WRITER_SENTINEL)
        self._thread.join(timeout=60)
        if self._errors:
            log(f"[AsyncWriter] {len(self._errors)} write error(s) occurred.")
        return len(self._errors) == 0


# ─────────────────────────────────────────────────────────────
# Load model
# torch_dtype="auto"  → uses checkpoint's native dtype (~63GB on disk stays ~63GB in VRAM)
# device_map="auto"   → spreads layers across all GPUs visible to this process.
#                       SLURM sets CUDA_VISIBLE_DEVICES per rank, so each rank
#                       only sees its own assigned GPU(s) — no cross-rank sharing.
# ─────────────────────────────────────────────────────────────
def load_model(model_name: str):
    log("Loading model | torch_dtype=auto | device_map=auto | flash_attention_2")
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype="auto",
            attn_implementation="flash_attention_2",
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()
        if hasattr(model, "hf_device_map"):
            devices = set(str(v) for v in model.hf_device_map.values())
            log(f"Model loaded ✓  |  devices: {devices}")
        else:
            log("Model loaded ✓")
        return model
    except torch.cuda.OutOfMemoryError:
        log("FATAL: CUDA OOM during model load.")
        raise
    except Exception as e:
        log(f"FATAL: Model load failed: {e}")
        raise


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_dir",       type=str,
                        default="/capstor/store/cscs/swissai/a168/dbartaula")
    parser.add_argument("--image_dir",      type=str,
                        default="/capstor/store/cscs/swissai/a168/dbartaula")
    parser.add_argument("--output_dir",     type=str,
                        default="/iopsstor/scratch/cscs/dbartaula/edit_prompts")
    parser.add_argument("--max_samples",    type=int, default=3000)
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--image_size",     type=int, default=512,
                        help="Resize input images to this square size before processing. "
                             "Smaller = fewer vision tokens = less VRAM during inference.")
    parser.add_argument("--model_name",     type=str,
                        default="Qwen/Qwen3-VL-32B-Instruct")
    args = parser.parse_args()

    # Override module-level IMAGE_SIZE if passed via CLI
    global IMAGE_SIZE
    IMAGE_SIZE = args.image_size

    import socket
    JOB_START = datetime.now()

    log(f"host={socket.gethostname()} | RANK={RANK} LOCAL_RANK={LOCAL_RANK} "
        f"WORLD_SIZE={WORLD_SIZE} | start={JOB_START.strftime('%Y-%m-%d %H:%M:%S')}")

    if IS_MAIN:
        print(f"\n{'='*60}", flush=True)
        print(f"Edit Prompt Generator  |  {WORLD_SIZE} workers", flush=True)
        print(f"Batch size : {args.batch_size} | Max new tokens: {args.max_new_tokens} | "
              f"Image size: {IMAGE_SIZE}×{IMAGE_SIZE}", flush=True)
        print(f"JSON dir   : {args.json_dir}", flush=True)
        print(f"Image dir  : {args.image_dir}", flush=True)
        print(f"Output dir : {args.output_dir}", flush=True)
        print(f"Job start  : {JOB_START.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        print(f"{'='*60}\n", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Processor ────────────────────────────────────────────
    log(f"Loading processor: {args.model_name}")
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    log("Processor ready.")

    # ── Dataset ──────────────────────────────────────────────
    log("Loading keyword datasets ...")
    dataset = KeywordDataset(
        json_dir=args.json_dir,
        image_dir=args.image_dir,
        rank=RANK,
        world_size=WORLD_SIZE,
        max_samples=args.max_samples,
    )
    log(f"Dataset: {len(dataset)} entries | "
        f"batch_size={args.batch_size} | "
        f"batches={-(-len(dataset) // args.batch_size)} (ceil)")

    # ── DataLoader ───────────────────────────────────────────
    # pin_memory=False because device_map=auto manages its own placement
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=make_collate_fn(processor),
        num_workers=4,
        pin_memory=False,
        drop_last=False,
    )
    log(f"DataLoader ready: {len(loader)} batches.")

    # ── Model ────────────────────────────────────────────────
    model = load_model(args.model_name)

    # Determine the primary device for input tensors.
    # With device_map=auto the embedding layer (first layer) is on the first device —
    # inputs must be sent there.
    if hasattr(model, "hf_device_map"):
        non_cpu = [str(v) for v in model.hf_device_map.values() if str(v) != "cpu"]
        primary_device = torch.device(non_cpu[0]) if non_cpu else torch.device("cuda:0")
    else:
        primary_device = torch.device("cuda:0")

    log(f"Primary device for inputs: {primary_device}")
    log("Starting inference — each rank independent, no barrier.")

    # ── Inference loop ───────────────────────────────────────
    total_start        = time.perf_counter()
    batch_latencies: List[float] = []
    total_samples_done = 0
    jsonl_path         = os.path.join(args.output_dir, f"edit_prompts_rank{RANK}.jsonl")

    log(f"JSONL output: {jsonl_path}")

    writer = AsyncWriter(
        output_dir=args.output_dir,
        jsonl_path=jsonl_path,
        queue_maxsize=args.batch_size * 8,
    )
    log(f"Async disk writer started (queue maxsize={args.batch_size * 8}).")

    for batch_idx, batch in enumerate(loader):
        bsz = batch["input_ids"].shape[0]

        ids  = batch["input_ids"].to(primary_device)
        mask = batch["attention_mask"].to(primary_device)
        pix  = batch["pixel_values"].to(primary_device)
        grid = batch["image_grid_thw"].to(primary_device)

        torch.cuda.synchronize(primary_device)
        t0 = time.perf_counter()

        with torch.inference_mode():
            gen_ids = model.generate(
                input_ids=ids,
                attention_mask=mask,
                pixel_values=pix,
                image_grid_thw=grid,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                do_sample=False,
            )

        torch.cuda.synchronize(primary_device)
        batch_time = time.perf_counter() - t0
        per_sample = batch_time / bsz
        batch_latencies.append(batch_time)
        total_samples_done += bsz

        # Decode — strip prompt tokens
        input_len = ids.shape[1]
        new_ids   = gen_ids[:, input_len:]
        texts     = processor.tokenizer.batch_decode(
            new_ids, skip_special_tokens=True
        )

        log(f"Batch {batch_idx+1}/{len(loader)} | "
            f"samples={bsz} | "
            f"batch={batch_time:.2f}s | "
            f"per_sample={per_sample:.3f}s | "
            f"queue={writer._q.qsize()}")

        for entry, text in zip(batch["entries"], texts):
            record = entry.copy()
            record.update({
                "edit_prompt":   text.strip(),
                "gpu_rank":      RANK,
                "batch_idx":     batch_idx,
                "batch_time_s":  round(batch_time, 4),
                "per_sample_s":  round(per_sample, 4),
            })
            writer.put(record)

    # ── Flush writer ─────────────────────────────────────────
    log("Inference done — flushing writer queue ...")
    ok = writer.close()
    log(f"Writer finished. {'All files written OK.' if ok else 'Some write errors!'}")

    # ── Per-rank summary ─────────────────────────────────────
    total_time = time.perf_counter() - total_start
    avg_batch  = sum(batch_latencies) / len(batch_latencies) if batch_latencies else 0
    throughput = total_samples_done / total_time if total_time > 0 else 0
    JOB_END    = datetime.now()

    log(f"\n{'─'*50}")
    log(f"SUMMARY  (Rank {RANK} / GPU {LOCAL_RANK})")
    log(f"{'─'*50}")
    log(f"  Image size             : {IMAGE_SIZE}×{IMAGE_SIZE}")
    log(f"  Prompts generated      : {total_samples_done}")
    log(f"  Batches                : {len(batch_latencies)}")
    log(f"  Job start              : {JOB_START.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Job end                : {JOB_END.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Total wall time        : {total_time:.2f}s")
    log(f"  Avg batch latency      : {avg_batch:.3f}s")
    log(f"  Avg per-sample latency : {total_time/total_samples_done:.4f}s")
    log(f"  Throughput             : {throughput:.3f} prompts/sec")
    log(f"  JSONL output           : {jsonl_path}")
    log(f"{'─'*50}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FATAL EXCEPTION:")
        tb.print_exc(file=sys.stdout)
        sys.stdout.flush()
        sys.exit(1)