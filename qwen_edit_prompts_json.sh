#!/bin/bash --login
#SBATCH --account a168
#SBATCH --partition normal
#SBATCH --time 12:00:00
#SBATCH --nodes 2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem 400G
#SBATCH --output /capstor/store/cscs/swissai/a168/dbartaula/logs/%A_humans_json.log
#SBATCH --error  /capstor/store/cscs/swissai/a168/dbartaula/logs/%A_humans_json.err

# -- Environment --
export HF_HOME=/iopsstor/scratch/cscs/dbartaula/.cache/huggingface
export PYTHONUNBUFFERED=1
export NCCL_IB_DISABLE=0

# -- Distributed setup --
# Find the master node to coordinate the 8 GPUs across 2 nodes
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=29505
export WORLD_SIZE=8

echo "============================================================"
echo "Job ID    : $SLURM_JOB_ID"
echo "Nodes     : $(scontrol show hostnames "$SLURM_NODELIST" | tr '\n' ' ')"
echo "MASTER    : $MASTER_ADDR:$MASTER_PORT"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "START TIME: $(date)"
echo "============================================================"

# Ensure directories exist before launching workers
mkdir -p /capstor/store/cscs/swissai/a168/dbartaula/logs
mkdir -p /iopsstor/scratch/cscs/dbartaula/s3-buckets/humans_updated_revised

# Launch 8 parallel tasks (1 per GPU)
# drop_last=False is handled by the DataLoader in the Python script
srun -u \
    --environment=qwen3vl-fa2 \
    bash -c "
        export RANK=\$SLURM_PROCID
        export LOCAL_RANK=\$SLURM_LOCALID
        
        python /capstor/store/cscs/swissai/a168/dbartaula/qwen_edit_prompts_json.py \
            --root_dir   /iopsstor/scratch/cscs/dbartaula/s3-buckets/downloaded_bucket_v1 \
            --target_dir /iopsstor/scratch/cscs/dbartaula/s3-buckets/humans_updated_revised \
            --batch_size 20 \
            --model_name 'Qwen/Qwen3-VL-32B-Instruct'
    "

echo "============================================================"
echo "END TIME   : $(date)"
echo "============================================================"
