#!/bin/bash --login
#SBATCH --account a168
#SBATCH --partition normal
#SBATCH --job-name=vton_tryon_eval_3
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
#SBATCH --output=/capstor/store/cscs/swissai/a168/dbartaula/logs/%A_vton_tryon_eval_3.log
#SBATCH --error=/capstor/store/cscs/swissai/a168/dbartaula/logs/%A_vton_tryon_eval_3.err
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
export MASTER_PORT=29504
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
export DATASET_ULTIMATE_5_DIR="${DATASET_V3_DIR}/dataset_ultimate_5"
export DATASET_ULTIMATE_6_DIR="${DATASET_V3_DIR}/dataset_ultimate_6"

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
echo "SOURCE     : ${DATASET_V3_DIR}/dataset_ultimate_4"
echo "CORRECT  → : ${DATASET_ULTIMATE_5_DIR}"
echo "INCORRECT→ : ${DATASET_ULTIMATE_6_DIR}"
echo "============================================================"

# --- TEST MODE ---
TEST_LIMIT_ARG=""
if [ "$1" == "test" ]; then
    TEST_LIMIT_ARG="--category_limit 16"
    echo "RUNNING IN TEST MODE (LIMIT 16 per category)"
fi

# ==============================================================================
# EVALUATE PASS 3 (Qwen3-VL) — dataset_ultimate_4 → correct/incorrect split
# Input  : dataset_ultimate_4/{diff}/{gender}/tryon_image/*.png
#          dataset_ultimate_4/{diff}/{gender}/initial_person_image/{person_base}.png
#          dataset_ultimate_4/{diff}/{gender}/cloth_image/{cloth}.png
# Output : dataset_ultimate_5/{diff}/{gender}/tryon_image/{name}.png  + {name}.json
#          dataset_ultimate_5/{diff}/{gender}/initial_person_image/{person_base}.png
#          dataset_ultimate_5/{diff}/{gender}/cloth_image/{cloth}.png
#          dataset_ultimate_6/{diff}/{gender}/tryon_image/{name}.png  + {name}.json
#          dataset_ultimate_6/{diff}/{gender}/initial_person_image/{person_base}.png
#          dataset_ultimate_6/{diff}/{gender}/cloth_image/{cloth}.png
# JSON (correct)  : improved_prompt: ""
# JSON (incorrect): improved_prompt: <VLM-provided correction>
# Naming : cloth filename = tryon stem with trailing _correct/_incorrect stripped
#          person filename = first 3 underscore tokens of cloth stem + ".png"
# ==============================================================================
echo "Running Try-On Evaluator 3 (Qwen3-VL) on dataset_ultimate_4..."
srun -u ${CONTAINER_ARG} bash -c "
    export RANK=\$SLURM_PROCID
    export LOCAL_RANK=\$SLURM_LOCALID

    python vton/tryon/core/edit_evaluator_3.py \
        --dataset_v3_dir ${DATASET_V3_DIR} \
        --dataset_ultimate_5_dir ${DATASET_ULTIMATE_5_DIR} \
        --dataset_ultimate_6_dir ${DATASET_ULTIMATE_6_DIR} \
        --prompt_file ${TRYON_EVAL_PROMPT_FILE} \
        --model_name ${MODEL_PATH_QWEN} \
        --threshold 0.8 \
        --batch_size 8 \
        --max_new_tokens 300 \
        ${TEST_LIMIT_ARG}
"

JOB_END=$(date '+%Y-%m-%d %H:%M:%S')
echo "============================================================"
echo "START TIME : $JOB_START"
echo "END TIME   : $JOB_END"
echo "TRY-ON EVALUATION 3 COMPLETE."
echo "============================================================"
