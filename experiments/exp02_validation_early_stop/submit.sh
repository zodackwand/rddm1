#!/bin/bash
# Exp 02: puts every job of the experiment in the Slurm queue with dependencies.
# Usage (from anywhere inside the repo): bash experiments/exp02_validation_early_stop/submit.sh
# If the subject-id job of Exp 01 is already queued: IDS_JOB=<jobid> bash .../submit.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
EXP=experiments/exp02_validation_early_stop
mkdir -p "$EXP/logs"

# 1) Subject id of every window (shared with Exp 01). Skipped when all files exist or a job for it is given.
dep=""
missing=0
for name in BIDMC CAPNO DALIA MIMIC-AFib WESAD; do
  for part in train; do
    for sec in 4 8; do [ -f "datasets/$name/subj_${part}_${sec}sec.npy" ] || missing=1; done
  done
done
if [ -n "${IDS_JOB:-}" ]; then
  dep="--dependency=afterok:$IDS_JOB"
elif [ $missing = 1 ]; then
  ids=$(sbatch --parsable --job-name=exp02-ids --partition=compute --nodes=1 --ntasks=1 \
    --cpus-per-task=32 --mem-per-cpu=3700 --time=04:00:00 --output="$EXP/logs/ids_%j.log" \
    --wrap "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; .venv/bin/python preprocess.py --ids-only")
  echo "ids: $ids"
  dep="--dependency=afterok:$ids"
fi

# 2) Three runs, 1 GPU each (the per-user limit is 3), batch 128, cosine over 1000 epochs as in the authors' code,
#    validation on held-out train subjects every 10 epochs; 3) evaluation of the best epoch after each run
for name in A B C; do
  case $name in
    A) extra="" ;;
    B) extra="--stretch 0.25 --ppg-noise 0.05" ;;
    C) extra="--weight-decay 0.1" ;;
  esac
  mkdir -p "$EXP/results/$name"
  train=$(sbatch --parsable $dep --job-name=exp02-$name --output="$EXP/logs/train_${name}_%j.log" \
    $EXP/train.slurm --path runs/exp02_$name --results $EXP/results/$name $extra)
  ev=$(sbatch --parsable --dependency=afterok:$train --job-name=exp02-eval-$name --output="$EXP/logs/eval_${name}_%j.log" \
    $EXP/eval_best.slurm $name)
  echo "$name: train $train, eval $ev"
done
