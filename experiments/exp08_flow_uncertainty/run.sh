#!/bin/bash
#SBATCH --job-name=exp08
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=3700
#SBATCH --output=experiments/exp08_flow_uncertainty/logs/%x_%A_%a.log

# Exp 08 from the repo root, one command per step (each submits itself to SLURM):
#   run.sh prep    records (PTT-PPG, CapnoBase, BIDMC for training), split, test windows, baselines B2-B4 (CPU)
#   run.sh pilot   reg / fm / mf at SD 0 and 60 ms, seed 0, no validation (done)
#   run.sh ae      autoencoder: the same net from the true ECG (done)
#   run.sh extra   no training: medoid of 20 samples, spread vs error per person, train and test people (GPU)
#   run.sh retime  no training: model beats moved to the true R, and the population beat at the model's times (GPU)
#   run.sh table [mf|mfi]   one table, 3 seeds, SD 0 / 30 / 60: without an argument regression, flow and the beat-time
#                  network; with mf or mfi that MeanFlow variant is added (the one that passed the toy, PREREG.md)
#   run.sh tablev  the table's scores for early-stopped flows of v2: is overconfidence a matter of training length?
#   run.sh align   does the personal PPG delay help new people: 3 folds over the training people, the test is not used
#   run.sh toy [models]   MeanFlow toy: one pulse, the answer known; one GPU job per model (default: mf mfi)
#   run.sh toy2    2-step MeanFlow on the toy: mfp, mf, fm on 3 fresh seeds (9 GPU jobs, about 3 h each)
#   run.sh v2      overfitting: validation people + best checkpoint; big vs small net; BIDMC; people curve;
#                  train at SD 30, test at SD 0 (regression and flow only)
#   run.sh grid    full grid; only after the condition in PREREG.md holds
# Results: experiments/exp08_flow_uncertainty/results/ (small; copy to the laptop). Runs found there are skipped.
set -euo pipefail
EXP=experiments/exp08_flow_uncertainty
MODE=${1:?prep, pilot, ae, extra, toy, v2 or grid}
PY=.venv/bin/python
GPU="--partition=gpu --gres=gpu:quadro_rtx_6000:1 --cpus-per-task=16"
if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/../.."
  mkdir -p $EXP/logs $EXP/results/runs
  case $MODE in
    prep)  exec sbatch --job-name=exp08-prep --partition=compute --cpus-per-task=32 --time=02:00:00 $EXP/run.sh prep ;;
    extra) exec sbatch --job-name=exp08-extra $GPU --time=04:00:00 $EXP/run.sh extra ;;
    retime) exec sbatch --job-name=exp08-retime $GPU --time=03:00:00 $EXP/run.sh retime ;;
    toy)   for m in ${2:-mf mfi}; do sbatch --job-name=exp08-toy-$m $GPU --time=08:00:00 $EXP/run.sh toy $m; done; exit 0 ;;
  esac
  if [ "$MODE" = toy2 ]; then
    LIST=$EXP/logs/tasks_toy2.txt
    : > $LIST
    for s in 1 2 3; do for m in mfp mf fm; do echo "$m $s" >> $LIST; done; done
    exec sbatch --job-name=exp08-toy2 $GPU --time=06:00:00 --array=1-9 $EXP/run.sh toy2task $LIST
  fi
  if [ "$MODE" = table ]; then  # one array: train what is missing, then score that run (table.py eval)
    LIST=$EXP/logs/tasks_table_${2:-base}.txt
    : > $LIST
    for s in 0 1 2; do for sd in 0 30 60; do
      if [ -n "${2:-}" ]; then
        echo "$2_sd${sd}_s$s --model $2 --sd $sd --seed $s" >> $LIST
      else
        for m in reg fm beat; do echo "${m}_sd${sd}_s$s --model $m --sd $sd --seed $s" >> $LIST; done
        echo "beat_sd${sd}_s${s}_v2_small --model beat --sd $sd --seed $s --val" >> $LIST
      fi
    done; done
    exec sbatch --job-name=exp08-table $GPU --time=08:00:00 --array=1-$(($(wc -l < $LIST))) $EXP/run.sh tabletask $LIST
  fi
  if [ "$MODE" = tablev ]; then  # no training: early-stopped flows (protocol v2, checkpoint of the validation people)
    LIST=$EXP/logs/tasks_tablev.txt
    : > $LIST
    for r in fm_sd0_s0_v2 fm_sd60_s0_v2 fm_sd0_s0_v2_tr30; do echo "$r" >> $LIST; done
    exec sbatch --job-name=exp08-tablev $GPU --time=02:00:00 --array=1-3 $EXP/run.sh evaltask $LIST
  fi
  if [ "$MODE" = align ]; then
    LIST=$EXP/logs/tasks_align.txt
    : > $LIST
    for f in 0 1 2; do for m in reg fm beat; do for arm in none align; do
      echo "--model $m --arm $arm --fold $f" >> $LIST
    done; done; done
    exec sbatch --job-name=exp08-align $GPU --time=06:00:00 --array=1-$(($(wc -l < $LIST))) $EXP/run.sh aligntask $LIST
  fi
  LIST=$EXP/logs/tasks_$MODE.txt
  : > $LIST
  case $MODE in
    pilot) for m in reg fm mf; do for sd in 0 60; do echo "--model $m --sd $sd --seed 0" >> $LIST; done; done ;;
    ae)    echo "--model ae --sd 0 --seed 0" >> $LIST ;;
    v2)
      for m in reg fm; do
        for sd in 0 60; do for net in big small; do echo "--model $m --sd $sd --seed 0 --val --net $net" >> $LIST; done; done
        echo "--model $m --sd 0 --seed 0 --val --train-sd 30" >> $LIST
        for f in 0.25 0.5 1; do echo "--model $m --sd 0 --seed 0 --val --datasets PTT-PPG,CAPNO,BIDMC --people-frac $f" >> $LIST; done
        echo "--model $m --sd 60 --seed 0 --val --datasets PTT-PPG,CAPNO,BIDMC" >> $LIST
      done ;;
    grid) for m in reg fm mf; do for sd in 0 30 60 120; do for s in 0 1 2; do echo "--model $m --sd $sd --seed $s" >> $LIST; done; done; done ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
  esac
  n=$(wc -l < $LIST)
  echo "submitting $n runs of $MODE (runs already in results/ are skipped inside)"
  exec sbatch --job-name=exp08-$MODE $GPU --time=08:00:00 --array=1-$n $EXP/run.sh task $LIST
fi
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
case $MODE in
  prep)  OMP_NUM_THREADS=1 $PY $EXP/prep.py --root datasets --out $EXP/work --results $EXP/results ;;
  retime) $PY $EXP/retime.py --work $EXP/work --runs $EXP/runs --out $EXP/results/retime --runs-list \
            reg_sd0_s0 fm_sd0_s0 mf_sd0_s0 reg_sd60_s0 fm_sd60_s0 mf_sd60_s0 reg_sd0_s0_v2 fm_sd0_s0_v2 ;;
  extra) $PY $EXP/eval_extra.py --work $EXP/work --runs $EXP/runs --out $EXP/results/extra ;;
  toy)   nvidia-smi -L || true; $PY $EXP/toy.py --out $EXP/results/toy --models $2 ;;
  toy2task) read -r m s < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$2")
         O=$EXP/results/toy2/s$s
         if [ -f $O/toy_results_$m.csv ]; then echo "$m seed $s: done already"; exit 0; fi
         nvidia-smi -L; $PY $EXP/toy.py --out $O --models $m --seed $s --need-gpu ;;
  evaltask) $PY $EXP/table.py eval --run "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$2")" --work $EXP/work --runs $EXP/runs --out $EXP/results/table ;;
  aligntask) $PY $EXP/align.py run $(sed -n "${SLURM_ARRAY_TASK_ID}p" "$2") --work $EXP/work --runs $EXP/runs --out $EXP/results/align ;;
  tabletask) read -r run args < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$2")
         $PY $EXP/train.py $args --work $EXP/work --out $EXP/runs --results $EXP/results/runs
         $PY $EXP/table.py eval --run $run --work $EXP/work --runs $EXP/runs --out $EXP/results/table ;;
  task)  $PY $EXP/train.py $(sed -n "${SLURM_ARRAY_TASK_ID}p" "$2") --work $EXP/work --out $EXP/runs --results $EXP/results/runs ;;
esac
