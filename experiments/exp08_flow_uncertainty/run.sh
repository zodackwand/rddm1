#!/bin/bash
#SBATCH --job-name=exp08
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=3700
#SBATCH --output=experiments/exp08_flow_uncertainty/logs/%x_%A_%a.log

# Exp 08 from the repo root, one command per step (each submits itself to SLURM):
#   bash experiments/exp08_flow_uncertainty/run.sh prep    records, split, test windows, baselines B2-B4 (CPU)
#   bash experiments/exp08_flow_uncertainty/run.sh pilot   reg / fm / mf at SD 0 and 60 ms, seed 0 (6 GPU jobs)
#   bash experiments/exp08_flow_uncertainty/run.sh grid    reg / fm / mf at SD 0, 30, 60, 120 ms, seeds 0-2 (runs done are skipped)
#   bash experiments/exp08_flow_uncertainty/run.sh ae      autoencoder: the same net from the true ECG
# Results: experiments/exp08_flow_uncertainty/results/ (small; copy to the laptop). Data and checkpoints stay in work/ and runs/*/ema.pt.
set -euo pipefail
EXP=experiments/exp08_flow_uncertainty
MODE=${1:?prep, pilot, grid or ae}
PY=.venv/bin/python
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $EXP/logs $EXP/results/runs
  if [ "$MODE" = prep ]; then
    exec sbatch --job-name=exp08-prep --partition=compute --cpus-per-task=32 --time=02:00:00 $EXP/run.sh prep
  fi
  case $MODE in
    pilot) models="reg fm mf"; sds="0 60"; seeds="0" ;;
    grid)  models="reg fm mf"; sds="0 30 60 120"; seeds="0 1 2" ;;
    ae)    models="ae"; sds="0"; seeds="0" ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
  esac
  LIST=$EXP/logs/tasks_$MODE.txt
  : > $LIST
  for m in $models; do for sd in $sds; do for s in $seeds; do
    [ -f $EXP/results/runs/${m}_sd${sd}_s${s}/meta.json ] || echo "$m $sd $s" >> $LIST
  done; done; done
  n=$(wc -l < $LIST)
  [ "$n" -gt 0 ] || { echo "all runs of $MODE are done"; exit 0; }
  echo "submitting $n runs of $MODE"
  exec sbatch --job-name=exp08-$MODE --partition=gpu --gres=gpu:quadro_rtx_6000:1 --cpus-per-task=16 \
    --time=08:00:00 --array=1-$n $EXP/run.sh task $LIST
fi
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$MODE" = prep ]; then
  $PY $EXP/prep.py --root datasets --out $EXP/work --results $EXP/results
else
  read -r m sd s < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$2")
  export OMP_NUM_THREADS=4
  $PY $EXP/train.py --model $m --sd $sd --seed $s --work $EXP/work --out $EXP/runs
  mkdir -p $EXP/results/runs/${m}_sd${sd}_s${s}
  cp $EXP/runs/${m}_sd${sd}_s${s}/{windows.csv.gz,timing.csv.gz,loss.csv,examples.npz,meta.json} $EXP/results/runs/${m}_sd${sd}_s${s}/
  cp $EXP/runs/${m}_sd${sd}_s${s}/spread.csv.gz $EXP/results/runs/${m}_sd${sd}_s${s}/ 2>/dev/null || true
fi
