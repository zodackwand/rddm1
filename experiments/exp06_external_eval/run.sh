#!/bin/bash
#SBATCH --job-name=exp06
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3700
#SBATCH --gres=gpu:quadro_rtx_6000:1
#SBATCH --time=08:00:00
#SBATCH --output=experiments/exp06_external_eval/logs/%x_%j.log

# The whole Exp 06 in one script: bash experiments/exp06_external_eval/run.sh
# Run by hand it creates the log folder and submits itself to Slurm; inside the job it does the work.
# Needs runs/authors and the output of preprocess_external.py (datasets/{WildPPG,PTT-PPG}/*_all_*.npy).
set -euo pipefail
EXP=experiments/exp06_external_eval
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $EXP/logs
  exec sbatch $EXP/run.sh
fi
cd "$SLURM_SUBMIT_DIR"
OUT=$EXP/results
mkdir -p $OUT
PY=.venv/bin/python

# 1) Evaluation windows: per subject at most 750 windows of 8 s and 1500 of 4 s, evenly spaced, no randomness
$PY $EXP/select_windows.py --root datasets --per-subject 750 --out $OUT/windows.json
# 2) Authors' weights, fixed seed and deterministic kernels: RMSE / FD on 4 s, heart rate on 8 s; .npz keep every window
$PY evaluate.py --authors runs/authors --datasets WildPPG PTT-PPG --part ext --seed 31 --deterministic --out $OUT/eval
# 3) Metrics for test subjects (splits.json) and all subjects, per subject, and the table against the paper
$PY $EXP/make_table.py --eval $OUT/eval --root datasets --splits $EXP/splits.json \
    --authors-test experiments/exp05_full_eval/results/authors/eval_test/metrics.json --out $OUT
