#!/bin/bash
#SBATCH --account=a168
#SBATCH --partition=normal
#SBATCH --job-name=generate_cloth
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=4:00:00
#SBATCH --output=../../logs/gen_cloth_%j.out
#SBATCH --error=../../logs/gen_cloth_%j.err



# ── Distributed env vars ──────────────────────────────────────────────────────
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29505
export WORLD_SIZE=4
export OMP_NUM_THREADS=8

# Clariden inter-node networking (safeguard, though 1 node doesn't strictly need IB)
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=hsn0
export GLOO_SOCKET_IFNAME=hsn0

# ── HuggingFace cache ─────────────────────────────────────────────────────────
export HF_HOME=/iopsstor/scratch/cscs/dbartaula/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
export DIFFUSERS_CACHE=$HF_HOME
export HF_TOKEN="<YOUR_HF_TOKEN>"

echo "Job started: $(date)"
echo "Master node: $MASTER_ADDR:$MASTER_PORT"
echo "Running on node: $(hostname)"

# ── One SRUN pointing to the worker script ────────────────────────────────────
# Note: Ensure you are using your container environment, assuming "qwen3vl-fa2" as in reference
srun --label --kill-on-bad-exit=1 \
    --environment=qwen3vl-fa2 \
    bash /capstor/store/cscs/swissai/a168/dbartaula/Add_Cloth/AnujJi/run_cloth_worker.sh

echo "Job finished: $(date)"
