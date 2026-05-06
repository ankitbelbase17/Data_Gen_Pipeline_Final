#!/bin/bash --login
#SBATCH --account a168
#SBATCH --partition normal
#SBATCH --job-name=vton_tryon_retry_5
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=/capstor/store/cscs/swissai/a168/dbartaula/logs/%A_vton_tryon_retry_5.log
#SBATCH --error=/capstor/store/cscs/swissai/a168/dbartaula/logs/%A_vton_tryon_retry_5.err
#SBATCH --mem=400GB

# ── Environment ──────────────────────────────────────────────
export HF_HOME=/iopsstor/scratch/cscs/dbartaula/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
export DIFFUSERS_CACHE=$HF_HOME
# DO NOT COMMIT THE TOKEN
export HF_TOKEN="<YOUR_HF_TOKEN>"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# ── Distributed setup (needed for GPU isolation) ─────────────
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=29504
export WORLD_SIZE=$((SLURM_NNODES * 4))

# Exit immediately if any command fails
set -e

# --- PATH CONFIGURATION ---
WORKING_DIR="/capstor/store/cscs/swissai/a168/dbartaula"
cd ${WORKING_DIR}

mkdir -p /capstor/store/cscs/swissai/a168/dbartaula/logs

# --- CONFIGURATION (Sourced from vton/config.py) ---
export MODEL_PATH_FLUX=$(python3 -c "from vton.config import MODEL_PATH_FLUX; print(MODEL_PATH_FLUX)")
export DATASET_V3_DIR="/iopsstor/scratch/cscs/dbartaula/human_gen/dataset_v3"

# --- CONTAINER CONFIGURATION ---
CONTAINER_ARG="--environment=qwen3vl-fa2"

JOB_START=$(date '+%Y-%m-%d %H:%M:%S')

echo "============================================================"
echo "Job ID     : $SLURM_JOB_ID"
echo "Nodes      : $(scontrol show hostnames "$SLURM_NODELIST" | tr '\n' ' ')"
echo "MASTER     : $MASTER_ADDR:$MASTER_PORT"
echo "WORLD_SIZE : $WORLD_SIZE"
echo "START TIME : $JOB_START"
echo "============================================================"
echo "SOURCE     : ${DATASET_V3_DIR}/dataset_ultimate_12  (JSONs with improved_prompt + person/cloth PNGs)"
echo "DEST       : ${DATASET_V3_DIR}/dataset_ultimate_13  (tryon PNGs only, no JSONs)"
echo "============================================================"

# ==============================================================================
# TRY-ON RETRY GENERATION 5 (Flux.2-klein-9B) — reads from dataset_ultimate_12
#
# Input  : dataset_ultimate_12/{diff}/{gender}/tryon_image/*.json  (improved_prompt field)
#          dataset_ultimate_12/{diff}/{gender}/initial_person_image/{person_base}.png
#          dataset_ultimate_12/{diff}/{gender}/cloth_image/{cloth_stem}.png
#
# Output : dataset_ultimate_13/{diff}/{gender}/tryon_image/{cloth_stem}.png   (Flux PNG, NO JSONs)
#          dataset_ultimate_13/{diff}/{gender}/initial_person_image/{person_base}.png (copied)
#          dataset_ultimate_13/{diff}/{gender}/cloth_image/{cloth_stem}.png           (copied)
#
# Flux image order: image[0] = person_image (body reference), image[1] = cloth_image (garment)
# Prompt : json["improved_prompt"] from dataset_ultimate_12 JSON; DRESS_INFO fallback if absent
# Naming : tryon and cloth share the same filename stem (no label suffix)
# Re-run safe: skips any tryon PNG already present in dataset_ultimate_13
# ==============================================================================

# --- TEST MODE ---
TEST_LIMIT_ARG=""
if [ "$1" == "test" ]; then
    TEST_LIMIT_ARG="--category_limit 16"
    echo "RUNNING IN TEST MODE (LIMIT 16 per category)"
fi

echo "Starting Try-On Retry Generation 5... (64 nodes, 256 GPUs)"
echo "Running Try-On Retry Generator 5 (Flux.2) — improved_prompt from dataset_ultimate_12 JSONs..."

srun -u ${CONTAINER_ARG} bash -c "
    export RANK=\$SLURM_PROCID
    export LOCAL_RANK=\$SLURM_LOCALID

    python vton/tryon/core/edit_generator_retry_5.py \\
        --dataset_v3_dir ${DATASET_V3_DIR} \\
        --model_path ${MODEL_PATH_FLUX} \\
        --batch_size 1 \\
        --num_workers 16 \\
        ${TEST_LIMIT_ARG}
"

JOB_END=$(date '+%Y-%m-%d %H:%M:%S')
echo "============================================================"
echo "START TIME : $JOB_START"
echo "END TIME   : $JOB_END"
echo "TRY-ON RETRY GENERATION 5 COMPLETE."
echo "============================================================"
