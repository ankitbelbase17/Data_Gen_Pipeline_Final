Step 1: Create the Dockerfile

On the login node:

mkdir -p $SCRATCH/fa2-build
nano $SCRATCH/fa2-build/Dockerfile


Paste the following:

FROM nvcr.io/nvidia/pytorch:25.02-py3

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    wget \
    tmux \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip wheel

# Core ML packages
RUN pip install --root-user-action=ignore \
    accelerate \
    transformers \
    datasets \
    tokenizers \
    safetensors \
    huggingface_hub \
    sentencepiece \
    peft \
    trl

# Inference utilities
RUN pip install --root-user-action=ignore \
    qwen-vl-utils \
    Pillow \
    numpy \
    requests

# Flash Attention 2 (prebuilt GH200 / Hopper wheel)
RUN pip install --root-user-action=ignore --no-deps \
    https://static.abacus.ai/pypi/abacusai/gh200-llm/pytorch-2412-cuda126/flash_attn-2.7.2.post1-cp312-cp312-linux_aarch64.whl

# Sanity checks
RUN python -c "import flash_attn; print('flash_attn:', flash_attn.__version__)"
RUN python -c "import torch; print('torch:', torch.__version__)"

Step 2: Build on a Compute Node

Container builds must not be done on the login node.

srun -A a168 --pty bash


Then:

cd $SCRATCH/fa2-build
podman build -t qwen3vl-fa2:latest .


Convert the image to SquashFS for Enroot:

mkdir -p $SCRATCH/ce-images

enroot import -x mount \
  -o $SCRATCH/ce-images/qwen3vl-fa2.sqsh \
  podman://qwen3vl-fa2:latest

exit

Step 3: Create EDF Environment File

Create the EDF config:

nano $HOME/.edf/qwen3vl-fa2.toml

image = "/iopsstor/scratch/cscs/dbartaula/ce-images/qwen3vl-fa2.sqsh"

mounts = [
    "/capstor",
    "/iopsstor",
]

workdir = "/capstor/store/cscs/swissai/a168/dbartaula"

Step 4: Interactive Test
srun --environment=qwen3vl-fa2 --pty -A a168 bash


Inside the container:

python -c "import flash_attn; print('flash_attn:', flash_attn.__version__)"
python -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "from transformers import Qwen3VLForConditionalGeneration; print('transformers OK')"


Exit when finished:

exit

Step 5: Slurm Job Script

Create the job file:

nano /capstor/store/cscs/swissai/a168/dbartaula/run_qwen_hf.sh

#!/bin/bash --login
#SBATCH --account a168
#SBATCH --partition normal
#SBATCH --time 4:00:00
#SBATCH --output /capstor/store/cscs/swissai/a168/dbartaula/logs/%A.log
#SBATCH --nodes 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem 400G

export HF_HOME=/iopsstor/scratch/cscs/dbartaula/.cache/huggingface

srun -u --environment=qwen3vl-fa2 bash -c "
    echo '=== Environment Check ==='
    python -c 'import flash_attn; print(\"flash_attn:\", flash_attn.__version__)'
    python -c 'import torch; print(\"torch:\", torch.__version__, \"| GPUs:\", torch.cuda.device_count())'
    echo '========================='
    cd /capstor/store/cscs/swissai/a168/dbartaula
    python qwen_hf_beans.py
"


Submit the job:

sbatch /capstor/store/cscs/swissai/a168/dbartaula/run_qwen_hf.sh


Monitor logs:

tail -f /capstor/store/cscs/swissai/a168/dbartaula/logs/<jobid>.log

Using FlashAttention-2 in Code

Inside qwen_hf_beans.py, this now works correctly:

attn_implementation = "flash_attention_2"


No fallback, no silent disabling.

Risk Note (Important)

FlashAttention wheel is built for CUDA 12.6

Clariden host uses CUDA 13.x

No conflict occurs because:

The NGC container bundles its own CUDA runtime

Execution is fully container-isolated

This is the same mechanism used by NVIDIA’s official GH200 / vLLM containers.