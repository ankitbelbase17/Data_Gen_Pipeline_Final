#!/bin/bash --login
#SBATCH --account a168
#SBATCH --partition normal
#SBATCH --job-name=vton_tryon_eval_6
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/capstor/store/cscs/swissai/a168/dbartaula/logs/%A_vton_tryon_eval_6.log
#SBATCH --error=/capstor/store/cscs/swissai/a168/dbartaula/logs/%A_vton_tryon_eval_6.err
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

# ── Distributed setup ────────────────────────────────────────
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=29503
export WORLD_SIZE=$((SLURM_NNODES * 4))

# Exit immediately if any command fails
set -e

# --- PATH CONFIGURATION ---
WORKING_DIR="/capstor/store/cscs/swissai/a168/dbartaula"
cd ${WORKING_DIR}

mkdir -p /capstor/store/cscs/swissai/a168/dbartaula/logs

# --- CONFIGURATION ---
export MODEL_PATH_QWEN=$(python3 -c "from vton.config import MODEL_PATH_QWEN; print(MODEL_PATH_QWEN)")
export TRYON_EVAL_PROMPT_FILE=$(python3 -c "from vton.config import TRYON_EVAL_PROMPT_FILE; print(TRYON_EVAL_PROMPT_FILE)")
export DATASET_V3_DIR="/iopsstor/scratch/cscs/dbartaula/human_gen/dataset_v3"
export DATASET_ULTIMATE_13_DIR="${DATASET_V3_DIR}/dataset_ultimate_13"
export DATASET_ULTIMATE_14_DIR="${DATASET_V3_DIR}/dataset_ultimate_14"
export DATASET_ULTIMATE_15_DIR="${DATASET_V3_DIR}/dataset_ultimate_15"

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

# --- TEST MODE ---
TEST_LIMIT_ARG=""
if [ "$1" == "test" ]; then
    TEST_LIMIT_ARG="--category_limit 16"
    echo "RUNNING IN TEST MODE (LIMIT 16 per category)"
fi

# ==============================================================================
# EVALUATE PASS 6 (Qwen3-VL) — dataset_ultimate_13 → correct/incorrect split
# Input  : dataset_ultimate_13/{diff}/{gender}/tryon_image/*.png  (no label suffix)
#          dataset_ultimate_13/{diff}/{gender}/initial_person_image/{person}.png
#          dataset_ultimate_13/{diff}/{gender}/cloth_image/{cloth}.png  (same name as tryon)
# VLM order : Image A = initial_person_image | Image B = cloth_image | Image C = tryon_image
# Output : dataset_ultimate_14/{diff}/{gender}/  ← correct triplets + JSON (improved_prompt: "")
#          dataset_ultimate_15/{diff}/{gender}/  ← incorrect triplets + JSON (improved_prompt from VLM)
# Threshold : 0.6
# ==============================================================================
echo "Running Try-On Evaluator 6 (Qwen3-VL) on dataset_ultimate_13..."
srun -u ${CONTAINER_ARG} bash -c "
    export RANK=\$SLURM_PROCID
    export LOCAL_RANK=\$SLURM_LOCALID

    python vton/tryon/core/edit_evaluator_6.py \\
        --dataset_v3_dir ${DATASET_V3_DIR} \\
        --dataset_ultimate_14_dir ${DATASET_ULTIMATE_14_DIR} \\
        --dataset_ultimate_15_dir ${DATASET_ULTIMATE_15_DIR} \\
        --prompt_file ${TRYON_EVAL_PROMPT_FILE} \\
        --model_name ${MODEL_PATH_QWEN} \\
        --threshold 0.6 \\
        --batch_size 8 \\
        --max_new_tokens 300 \\
        ${TEST_LIMIT_ARG}
"

JOB_END=$(date '+%Y-%m-%d %H:%M:%S')
echo "============================================================"
echo "START TIME : $JOB_START"
echo "END TIME   : $JOB_END"
echo "TRY-ON EVALUATION 6 COMPLETE."
echo "============================================================"
