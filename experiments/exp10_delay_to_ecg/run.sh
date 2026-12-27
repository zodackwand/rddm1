#!/bin/bash
#SBATCH --job-name=exp10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=3700
#SBATCH --output=experiments/exp10_delay_to_ecg/logs/%x_%A_%a.log

# Exp 10, from the repo root on Avon: run.sh all   submits everything in the right order:
#   prep (CPU), then 12 trainings (GPU, flow first); apart from them one short GPU job: delay net on other devices and
#   foundation-model features. Finished runs are skipped when it is started again.
#   run.sh train   only the 12 trainings, when prep is done
set -euo pipefail
X=experiments/exp10_delay_to_ecg
FM=experiments/exp08b_information/work/fm
PY=.venv/bin/python
MODE=${1:?all or train}
GPU="--partition=gpu --gres=gpu:quadro_rtx_6000:1 --cpus-per-task=16"
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $X/logs $X/results
  [ -f experiments/exp09_delay_vitaldb/work/models.pkl ] || { echo "no Exp 09 model: experiments/exp09_delay_vitaldb/work/models.pkl"; exit 1; }
  case $MODE in
    all)
      if [ -f $FM/papagei_s.pt ] && [ -f $FM/AnyPPG/load_anyppg/anyppg_ckpt.pth ]; then
        sbatch --job-name=exp10-fm $GPU --time=03:00:00 $X/run.sh fm
      else
        echo "NO foundation-model weights: run  bash experiments/exp08b_information/run.sh download  and then  bash $X/run.sh fmonly"
      fi
      sbatch --job-name=exp10-transfer --partition=compute --cpus-per-task=8 --time=01:00:00 $X/run.sh transfer
      ID=$(sbatch --parsable --job-name=exp10-prep --partition=compute --cpus-per-task=32 --time=04:00:00 $X/run.sh prep)
      echo "prep: job $ID"
      exec sbatch --job-name=exp10-train --dependency=afterok:${ID%%;*} $GPU --time=16:00:00 --array=1-12 $X/run.sh task ;;
    fmonly) exec sbatch --job-name=exp10-fm $GPU --time=03:00:00 $X/run.sh fm ;;
    train) exec sbatch --job-name=exp10-train $GPU --time=16:00:00 --array=1-12 $X/run.sh task ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
  esac
fi
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case $MODE in
  prep) $PY $X/e10.py prep ;;
  transfer) OMP_NUM_THREADS=8 $PY $X/e10.py transfer ;;
  fm) nvidia-smi -L; $PY $X/fm_delay.py run ;;
  task) nvidia-smi -L; T=(); for m in fm reg; do for s in 0 1 2; do for r in align none; do T+=("--model $m --arm $r --seed $s"); done; done; done
        $PY $X/e10.py run ${T[$((SLURM_ARRAY_TASK_ID - 1))]} --need-gpu ;;
esac
