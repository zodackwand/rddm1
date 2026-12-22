#!/bin/bash
#SBATCH --job-name=rddm-preprocess-ext
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3700
#SBATCH --time=02:00:00
#SBATCH --output=preprocess_external_%j.log

# WildPPG and PTT-PPG: one process per subject (a WildPPG file is ~1.2 GB in memory), single-threaded numerics
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

.venv/bin/python preprocess_external.py "$@"
