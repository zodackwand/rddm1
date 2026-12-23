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
#   bash experiments/exp07_baselines_clock/run.sh full      the whole experiment
# No model, so no GPU: the work is peak detection and templates, parallel over records on a CPU node.
set -euo pipefail
EXP=experiments/exp07_baselines_clock
MODE=${1:?preview or full}
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $EXP/logs
  exec sbatch --job-name=exp07-$MODE $EXP/run.sh "$MODE"
fi
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python $EXP/exp07.py "$MODE" --root datasets --out $EXP/results/$MODE
