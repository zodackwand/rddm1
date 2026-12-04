#!/bin/bash
#SBATCH --job-name=exp02-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3700
#SBATCH --gres=gpu:quadro_rtx_6000:1
#SBATCH --time=06:00:00
#SBATCH --output=eval_%j.log

# Evaluates the epoch chosen on validation: sbatch eval_best.slurm <run name, e.g. A>
# Test on all windows, train on the first 2000 windows of every dataset (as for v1 and v2)
RUN=$1
EXP=experiments/exp02_validation_early_stop
EPOCH=$(.venv/bin/python -c "import json; print(json.load(open('$EXP/results/$RUN/best.json'))['epoch'])")
echo "run $RUN, best epoch $EPOCH"
.venv/bin/python evaluate.py --path runs/exp02_$RUN --epoch $EPOCH --out $EXP/results/$RUN/eval_test
.venv/bin/python evaluate.py --path runs/exp02_$RUN --epoch $EPOCH --part train --max-windows 2000 --out $EXP/results/$RUN/eval_train
