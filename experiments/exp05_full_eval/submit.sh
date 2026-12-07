#!/bin/bash
# Exp 05: the same evaluations for the authors' weights and our three models. Usage: bash experiments/exp05_full_eval/submit.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
EXP=experiments/exp05_full_eval
mkdir -p $EXP/logs
for name in authors v1 v2 A; do
  job=$(sbatch --parsable --job-name=exp05-$name $EXP/run_model.slurm $name)
  echo "$name: $job"
done
