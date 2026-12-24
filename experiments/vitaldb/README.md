# VitalDB: ECG II + PLETH from one ADC

VitalDB (Lee et al. 2022, Sci Data 9:279; CC BY 4.0, open, no registration) has 6,388 surgeries. `SNUADC/ECG_II` and
`SNUADC/PLETH` are analogue outputs of the GE Tram-Rac 4A monitor digitised by one converter (SNUADC) at 500 Hz,
so the PPG-ECG delay has no inter-device clock drift. 6,156 cases have both tracks, 5,886 people (first case per person),
about 18,000 h.

**Caveat:** PLETH lags R by ~0.72 s (finger PAT plus the monitor's output delay), not 0.15-0.4 s. The
`delays()` rule of `exp08/prep.py` (first upstroke at 0.05-0.5 s) gives wrong matches here. Use the case lag from
`sync_check.py` (`lag0_ms`), or shift PLETH by a constant before windowing.

## Files
- `download.py`: picks cases with both tracks (one per person, seeded order) and writes `NNNN.npz` per case, holding
  raw codes `ecg_ii`, `pleth` (uint16; 65535 = missing) and `*_meta` = `[srate, gain, offset, start_s]`, where
  value = code × gain + offset. Resumable: existing files are skipped. Writes `cases.csv` (clinical columns) and
  `download_log.jsonl`. Each case is ~12 MB of traffic and ~4.5 MB on disk, so all of them take ~27 GB.
- `sync_check.py`: per case, R-peaks, PLETH upstrokes, case lag, per-60-s block delay; writes `summary.csv`
  (median, IQR, block SD, Theil-Sen drift, matched share, usable 4 s windows, flags), `blocks.csv` and `sync.png`.
- Flags: `drift` (|drift| > 50 ms over the case), `unstable` (block SD > 25 ms), `low_quality` (< 50% valid blocks),
  `beat_ambiguous`, `implausible_delay`, `too_few_blocks`. For training, use the cases with an empty `flags`.

## Local smoke (data in `.smoke/`, git-ignored)
```zsh
R() { uv run -q --no-project --with numpy --with scipy --with neurokit2 --with matplotlib --with pandas --with vitaldb python -I -W ignore "$@"; }
R download.py --out .smoke --n 30
R sync_check.py --data .smoke --out .smoke/sync --workers 6
```

## Avon
Only the login node has network, so download there with few workers; the sync check runs in Slurm.
```bash
cd ~/research/theoretical_signals/rddm1/experiments/vitaldb                       # this folder on the cluster
uv venv .venv && uv pip install -p .venv numpy scipy neurokit2 matplotlib pandas vitaldb
mmlsquota --block-size auto                         # need ~30 GB for every case
tmux new -s vdb                                     # downloading 2,000 cases takes ~1-2 h; resumable after a disconnect
.venv/bin/python -I download.py --out data --n 2000 --workers 4
sbatch sync_check.slurm                             # -> data/sync/summary.csv, sync.png
```
Running `download.py` again with a larger `--n` keeps the same order and adds only the missing cases.

Pretraining overlap: PaPaGei (5,866 VitalDB people) and AnyPPG (via PulseDB, 2,938 VitalDB people) were trained on
VitalDB. For foundation-model features, use VitalDB only for training, never as a test set.
