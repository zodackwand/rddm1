#!/bin/bash
#SBATCH --job-name=exp03-subj
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3700
#SBATCH --gres=gpu:quadro_rtx_6000:1
#SBATCH --time=06:00:00
#SBATCH --output=experiments/exp03_per_subject_exp02/logs/per_subject_%j.log

# From the repo root: sbatch experiments/exp03_per_subject_exp02/run.slurm [--runs A] [--out <json>]
# A later --out overrides the default one, so a second run does not overwrite the first
EXP=experiments/exp03_per_subject_exp02
mkdir -p $EXP/results
.venv/bin/python $EXP/per_subject.py --out $EXP/results/per_subject.json "$@"
