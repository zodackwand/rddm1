#!/bin/bash
#SBATCH --job-name=exp07
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=3700
#SBATCH --time=03:00:00
#SBATCH --output=experiments/exp07_baselines_clock/logs/%x_%j.log

# Exp 07 in one command, from the repo root:
#   bash experiments/exp07_baselines_clock/run.sh preview   one subject per dataset, peaks over the signals
#   bash experiments/exp07_baselines_clock/run.sh full PTT-PPG   the whole experiment on PTT-PPG only (DaLiA waits for the clock check)
#   bash experiments/exp07_baselines_clock/run.sh extract S1 S2 --wesad S2 S3   clock check: compact beat / accelerometer data
#                                                           of these DaLiA (and WESAD) subjects and all PTT-PPG records, for the laptop
#   bash experiments/exp07_baselines_clock/run.sh rddm      authors' RDDM on the PTT-PPG baseline windows (GPU)
# Results of full go to results/full_v2_<datasets> (v2: fixed B2 population delay; v1 stays in results/full_PTT-PPG)
# No model, so no GPU: the work is peak detection and templates, parallel over records on a CPU node.
set -euo pipefail
EXP=experiments/exp07_baselines_clock
MODE=${1:?preview, full or extract}
shift
SUBJECTS="$*"
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $EXP/logs
  GPU=""
  [ "$MODE" = rddm ] && GPU="--partition=gpu --gres=gpu:quadro_rtx_6000:1 --cpus-per-task=16 --time=04:00:00"
  exec sbatch --job-name=exp07-$MODE $GPU $EXP/run.sh "$MODE" $SUBJECTS
fi
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$MODE" = extract ]; then
  .venv/bin/python $EXP/extract.py --root datasets --ptt --subjects $SUBJECTS --out $EXP/results/extract
elif [ "$MODE" = rddm ]; then
  .venv/bin/python $EXP/rddm_ptt.py --root datasets --authors runs/authors --out $EXP/results/rddm_ptt
else
  DS=${SUBJECTS:+--datasets $SUBJECTS}
  .venv/bin/python $EXP/exp07.py "$MODE" --root datasets --out $EXP/results/${MODE}_v2${SUBJECTS:+_${SUBJECTS// /_}} $DS
fi
