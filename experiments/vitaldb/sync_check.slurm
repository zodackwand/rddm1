#!/bin/bash
#SBATCH --job-name=vitaldb-sync
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3700
#SBATCH --time=04:00:00
#SBATCH --output=vitaldb_sync_%j.log

# No network on compute nodes: the venv is made on the login node (README). ~4 s per case per core.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
# submit from experiments/vitaldb: sbatch sync_check.slurm
.venv/bin/python -I sync_check.py --data data --out data/sync --workers 16 "$@"
