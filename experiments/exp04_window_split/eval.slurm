#!/bin/bash
#SBATCH --job-name=exp04-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3700
#SBATCH --gres=gpu:quadro_rtx_6000:1
#SBATCH --time=06:00:00
#SBATCH --output=experiments/exp04_window_split/logs/eval_%j.log

# Test windows of every checkpoint given (default: last one) and the first 2000 train windows of the last.
# From the repo root: sbatch experiments/exp04_window_split/eval.slurm [epochs, e.g. 100 300 499]
EXP=experiments/exp04_window_split
EPOCHS=${@:-499}
for e in $EPOCHS; do
  .venv/bin/python evaluate.py --data-root $EXP/data --path runs/exp04_window --epoch $e --out $EXP/results/eval_test_epoch$e
done
LAST=${EPOCHS##* }
.venv/bin/python evaluate.py --data-root $EXP/data --path runs/exp04_window --epoch $LAST --part train --max-windows 2000 --out $EXP/results/eval_train_epoch$LAST
