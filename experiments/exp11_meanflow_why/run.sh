#!/bin/bash
#SBATCH --job-name=exp11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=3700
#SBATCH --output=experiments/exp11_meanflow_why/logs/%x_%A_%a.log

# Exp 11, from the repo root on Avon: run.sh all   submits 6 GPU jobs (one per training variant, 3 seeds each) and 1 CPU job
# (all latent runs). Finished runs are skipped when it is started again.
set -euo pipefail
X=experiments/exp11_meanflow_why
PY=.venv/bin/python
MODE=${1:?all}
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $X/logs $X/results
  [ "$MODE" = all ] || { echo "unknown mode $MODE"; exit 1; }
  sbatch --job-name=exp11-latent --partition=compute --cpus-per-task=32 --time=04:00:00 $X/run.sh latent
  exec sbatch --job-name=exp11-signal --partition=gpu --gres=gpu:quadro_rtx_6000:1 --cpus-per-task=16 --time=24:00:00 --array=1-6 $X/run.sh signal
fi
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
case $MODE in
  latent) $PY $X/toy11.py latent --results $X/results --workers 16 ;;
  signal) V=(mf mfU mfI fm mfUI mfL); nvidia-smi -L
          $PY $X/toy11.py signal --variant ${V[$((SLURM_ARRAY_TASK_ID - 1))]} --results $X/results --need-gpu ;;
esac
