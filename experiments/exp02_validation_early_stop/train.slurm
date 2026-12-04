#!/bin/bash
#SBATCH --job-name=exp02-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3700
#SBATCH --gres=gpu:quadro_rtx_6000:1
#SBATCH --time=48:00:00
#SBATCH --output=train_%j.log

# Run from the repository root: sbatch experiments/exp02_validation_early_stop/train.slurm --path ... --results ...
.venv/bin/python experiments/exp02_validation_early_stop/train_exp02.py "$@"
