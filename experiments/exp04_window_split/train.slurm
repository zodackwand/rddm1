#!/bin/bash
#SBATCH --job-name=exp04-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=3700
#SBATCH --gres=gpu:quadro_rtx_6000:2
#SBATCH --time=48:00:00
#SBATCH --output=experiments/exp04_window_split/logs/train_%j.log

# 2 GPUs, batch 256 (128 per GPU, as one GPU in v1), 500 epochs, lr schedule of v1. Resumes from runs/exp04_window/last.pt.
# From the repo root: sbatch experiments/exp04_window_split/train.slurm
.venv/bin/torchrun --standalone --nproc_per_node=2 train.py --data-root experiments/exp04_window_split/data \
  --path runs/exp04_window --n-epoch 500 --batch-size 256 --micro-batch 128 --save-every 50 "$@"
