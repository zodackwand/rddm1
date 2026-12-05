#!/bin/bash
# Exp 04: prepare the window split, train on 2 GPUs, evaluate. Usage from anywhere inside the repo: bash experiments/exp04_window_split/submit.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
EXP=experiments/exp04_window_split
mkdir -p $EXP/logs $EXP/results
prep=$(sbatch --parsable $EXP/prepare.slurm)
train=$(sbatch --parsable --dependency=afterok:$prep $EXP/train.slurm)
ev=$(sbatch --parsable --dependency=afterok:$train $EXP/eval.slurm 100 300 499)
echo "prepare $prep, train $train, eval $ev"
