#!/bin/bash
#SBATCH --job-name=exp05
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3700
#SBATCH --gres=gpu:quadro_rtx_6000:1
#SBATCH --time=08:00:00
#SBATCH --output=experiments/exp05_full_eval/logs/%x_%j.log

# One model, all evaluations. From the repo root: sbatch --job-name=exp05-v2 experiments/exp05_full_eval/run_model.slurm v2
# Model names: authors, v1, v2, A (Exp 02 A at the epoch chosen on validation)
NAME=$1
EXP=experiments/exp05_full_eval
OUT=$EXP/results/$NAME
mkdir -p $OUT
case $NAME in
  authors) MODEL="--authors runs/authors" ;;
  v1) MODEL="--path runs/rddm_v1 --epoch 499" ;;
  v2) MODEL="--path runs/rddm_v2 --epoch 499" ;;
  A)  EPOCH=$(.venv/bin/python -c "import json; print(json.load(open('experiments/exp02_validation_early_stop/results/A/best.json'))['epoch'])")
      MODEL="--path runs/exp02_A --epoch $EPOCH" ;;
  *) echo "unknown model $NAME"; exit 1 ;;
esac
echo "model $NAME: $MODEL"

# 1) Test, all windows, RMSE / FD on 4 s and heart rate on 8 s; .npz keep real, fake and PPG of every window
.venv/bin/python evaluate.py $MODEL --part test --out $OUT/eval_test
# 2) Train, 2000 windows per dataset spread evenly over all train subjects (not the first subjects only)
.venv/bin/python evaluate.py $MODEL --part train --max-windows 2000 --spread --out $OUT/eval_train
# 3) Denoising loss at every step t, train and test
.venv/bin/python diag3_loss_per_step.py $MODEL --out $OUT/d3_loss_per_step.json
# 4) Heart rate over training epochs (v1 only: the curve of v2 exists, authors have one checkpoint, A keeps only the best one)
if [ "$NAME" = v1 ] && ls runs/rddm_v1/RDDM_epoch*.pth >/dev/null 2>&1; then
  .venv/bin/python diag2_epoch_curve.py --path runs/rddm_v1 --out $OUT/d2_epoch_curve.json
fi
