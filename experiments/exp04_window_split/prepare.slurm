#!/bin/bash
#SBATCH --job-name=exp04-prepare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=3700
#SBATCH --time=04:00:00
#SBATCH --output=experiments/exp04_window_split/logs/prepare_%j.log

# From the repo root: sbatch experiments/exp04_window_split/prepare.slurm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python experiments/exp04_window_split/prepare.py
