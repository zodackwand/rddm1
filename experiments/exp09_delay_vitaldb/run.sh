#!/bin/bash
#SBATCH --job-name=exp09
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=3700
#SBATCH --output=experiments/exp09_delay_vitaldb/logs/%x_%j.log

# Exp 09, from the repo root on Avon, in this order (README.md):
#   run.sh get      login node, inside tmux: downloads about 2,040 cases (22 GB, 9 GB after prep), resumable
#   run.sh prep     CPU job: unpacks the files, delays per minute, PPG segments; then stages 0 and 1 (results at the end of the log)
#   run.sh fit      GPU job: stage 2, only if stage 1 says so; the test people are not read
#   run.sh test     GPU job: opens the test people once
set -euo pipefail
X=experiments/exp09_delay_vitaldb
V=experiments/vitaldb
MODE=${1:?get, prep, fit or test}
PY=.venv/bin/python
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $X/logs $X/results $X/work
  case $MODE in
    get)  # own small environment, made with the repo's Python: `uv` is not needed, the repo's .venv is not changed
          if ! $V/.venv/bin/python -c "import vitaldb, pandas, scipy" 2>/dev/null; then
            $PY -m venv --clear $V/.venv
            $V/.venv/bin/python -m pip install -q numpy scipy pandas vitaldb
          fi
          exec $V/.venv/bin/python -I $X/get.py --out $V/data --workers 4 ;;
    prep) exec sbatch --job-name=exp09-prep --partition=compute --cpus-per-task=32 --time=03:00:00 $X/run.sh prep ;;
    fit|test) exec sbatch --job-name=exp09-$MODE --partition=gpu --gres=gpu:quadro_rtx_6000:1 --cpus-per-task=16 --time=04:00:00 $X/run.sh $MODE ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
  esac
fi
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case $MODE in
  prep) $V/.venv/bin/python -I $X/get.py --out $V/data --unpack --workers 16
        $PY $X/prep.py --data $V/data --work $X/work --results $X/results
        $PY $X/stage01.py --results $X/results ;;
  fit|test) OMP_NUM_THREADS=8 $PY $X/fit.py $MODE --work $X/work --results $X/results ;;
esac
