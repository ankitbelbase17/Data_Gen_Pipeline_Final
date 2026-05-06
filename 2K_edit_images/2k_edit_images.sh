#!/bin/bash
#SBATCH --account=a168
#SBATCH --partition=normal
#SBATCH --job-name=flux-2k-edit
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=logs/2k_edit_%j.out
#SBATCH --error=logs/2k_edit_%j.err

mkdir -p logs

# ── Distributed env vars ──────────────────────────────────────────────────────
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29502
export WORLD_SIZE=8
export OMP_NUM_THREADS=8

# Clariden inter-node networking
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=hsn0
export GLOO_SOCKET_IFNAME=hsn0

# ── HuggingFace cache ─────────────────────────────────────────────────────────
export HF_HOME=$SCRATCH/model_benchmarking/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
export DIFFUSERS_CACHE=$HF_HOME
export HF_TOKEN="<YOUR_HF_TOKEN>"

echo "Job started: $(date)"
echo "Master node: $MASTER_ADDR:$MASTER_PORT"
echo "Running on nodes: $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"

# ── ONE srun per node, container provides the full environment ────────────────
srun --label --kill-on-bad-exit=1 \
    --environment=qwen3vl-fa2 \
    bash run_worker.sh

echo "Job finished: $(date)"