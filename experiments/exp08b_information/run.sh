#!/bin/bash
#SBATCH --job-name=exp08b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=3700
#SBATCH --output=experiments/exp08b_information/logs/%x_%j.log

# Exp 08b from the repo root, one command per step (all but download submit themselves to SLURM):
#   run.sh stage0     synthetic ruler (CPU; also runs on a laptop)
#   run.sh stage1     time information on PTT-PPG (+ CapnoBase), shift SD 0/30/60/120 ms (CPU)
#   run.sh download   LOGIN NODE (network): PaPaGei + AnyPPG code and weights into work/fm
#   run.sh features   frozen PaPaGei / AnyPPG features for the stage-2 windows (GPU)
#   run.sh stage2     bits by condition: hr, raw, raw10, PaPaGei, AnyPPG (GPU)
#   run.sh stage3 F   bits from generator samples, F = comma-separated .npz files (see stage3.py) (CPU)
# Needs experiments/exp08_flow_uncertainty/work/records.pkl and test_windows.csv (exp08 run.sh prep), read only.
# Results: experiments/exp08b_information/results/ (small; copy to the laptop). work/ stays on the cluster.
set -euo pipefail
EXP=experiments/exp08b_information
W08=experiments/exp08_flow_uncertainty/work
MODE=${1:?stage0, stage1, download, features, stage2 or stage3}
PY=.venv/bin/python
GPU="--partition=gpu --gres=gpu:quadro_rtx_6000:1 --cpus-per-task=8"
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $EXP/logs $EXP/results $EXP/work
  case $MODE in
    download)
      FM=$EXP/work/fm
      mkdir -p $FM
      [ -d $FM/papagei-foundation-model ] || git clone --depth 1 https://github.com/Nokia-Bell-Labs/papagei-foundation-model.git $FM/papagei-foundation-model
      [ -d $FM/AnyPPG ] || git clone --depth 1 https://github.com/PKUDigitalHealth/AnyPPG.git $FM/AnyPPG
      [ -f $FM/papagei_s.pt ] || curl -L --fail -o $FM/papagei_s.pt "https://zenodo.org/api/records/13983110/files/papagei_s.pt/content"
      echo "a4cdb32392e2a7b25999128af92813b5  $FM/papagei_s.pt" | md5sum -c -
      ls -l $FM/AnyPPG/load_anyppg/anyppg_ckpt.pth   # in the git repo; ~16 MB (a ~130-byte file would be a git-lfs pointer)
      { echo "papagei $(git -C $FM/papagei-foundation-model rev-parse HEAD)"; echo "anyppg $(git -C $FM/AnyPPG rev-parse HEAD)"; } | tee $EXP/results/fm_versions.txt
      exit 0 ;;
    stage0)   exec sbatch --job-name=exp08b-s0 --partition=compute --cpus-per-task=8 --time=03:00:00 $EXP/run.sh stage0 ;;
    stage1)   exec sbatch --job-name=exp08b-s1 --partition=compute --cpus-per-task=4 --time=01:00:00 $EXP/run.sh stage1 ;;
    features) exec sbatch --job-name=exp08b-feat $GPU --time=01:00:00 $EXP/run.sh features ;;
    stage2)   exec sbatch --job-name=exp08b-s2 $GPU --time=08:00:00 $EXP/run.sh stage2 ;;
    stage3)   exec sbatch --job-name=exp08b-s3 --partition=compute --cpus-per-task=16 --time=04:00:00 $EXP/run.sh stage3 "${2:?sample files}" ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
  esac
fi
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
case $MODE in
  stage0)   $PY $EXP/stage0.py --out $EXP/results/stage0 ;;
  stage1)   $PY $EXP/stage1.py --work $W08 --out $EXP/results/stage1 ;;
  features) $PY $EXP/features.py --work $W08 --fm $EXP/work/fm --out $EXP/work/features ;;
  stage2)   $PY $EXP/stage2.py --work $W08 --features $EXP/work/features --out $EXP/results/stage2 ;;
  stage3)   $PY $EXP/stage3.py --work $W08 --samples "$2" --out $EXP/results/stage3 ;;
esac
