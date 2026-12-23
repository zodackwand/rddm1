# Exp 07, point 3: the authors' RDDM weights on the same PTT-PPG windows, people and metrics as the baselines.
# RDDM gets its own input pipeline (as preprocess_external.py: 128 Hz, band-pass 0.5-8 Hz, z-score per record,
# 4 s halves min-maxed and ppg_clean). PPG polarity: raw as in Exp 06 (+1) and flipped (-1, the sign the beats need).
# Variants per window:
#   RDDM            the generated 8 s (two 4 s halves), z-scored
#   RDDM_at_true_R  RDDM's own mean beat of the window placed on the true R-peaks (RDDM shape, true time)
#   true_at_RDDM    the person's calibration beat placed on the beats detected in RDDM (true shape, RDDM time)
# Metrics against two targets: "raw" (the baselines' target, high-pass 0.5 Hz) and "rddm" (what RDDM was trained to
# produce: min-max, ecg_clean pantompkins1985, per 4 s half).
#   python rddm_ptt.py --authors runs/authors --out <dir>
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from exp07 import (FS, WIN, SEED, METRICS, TEMPLATE, beat_template, detect_generated, list_records, prepare,  # noqa: E402
                   summarize, synth, window_metrics, zs, PTT_PPG)
from preprocess import FILTER_ORDER, minmax  # noqa: E402
from preprocess_external import read_wfdb_212  # noqa: E402
from evaluate import load_authors  # noqa: E402
from train import generate_ecg  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402
from exp07 import to_fs  # noqa: E402

HALF = 4 * FS


def rddm_inputs(rec, wins, sign):
    sig, fs, _ = read_wfdb_212(rec["path"])
    ppg = to_fs(np.nan_to_num(sig[PTT_PPG].astype(float)), fs) * sign
    ppg = sosfiltfilt(butter(FILTER_ORDER, [0.5, 8], "bandpass", fs=FS, output="sos"), ppg)
    ppg = (ppg - ppg.mean()) / ppg.std()
    out = []
    for w in wins:
        x = ppg[w["t0"] * FS:(w["t0"] + WIN) * FS]
        out.append([nk.ppg_clean(minmax(x[i * HALF:(i + 1) * HALF]), sampling_rate=FS) for i in range(2)])
    return np.asarray(out, dtype=np.float32)  # windows x 2 halves x 512


def rddm_target(truth):
    return np.concatenate([nk.ecg_clean(minmax(truth[i * HALF:(i + 1) * HALF]), sampling_rate=FS, method="pantompkins1985")
                           for i in range(2)])


def window_template(y, beats):
    half0, half1 = int(round(-TEMPLATE[0] * FS)), int(round(TEMPLATE[1] * FS))
    segs = [y[int(round(b * FS)) - half0:int(round(b * FS)) + half1] for b in beats
            if int(round(b * FS)) - half0 >= 0 and int(round(b * FS)) + half1 <= len(y)]
    return np.mean(segs, axis=0) if segs else None


def prep_record(rec):
    warnings.filterwarnings("ignore")
    p = prepare(rec)
    wins = [w for w in p["wins"] if not w["calib"] and w["bad"] is None]
    own_tpl = beat_template(p["wins"], p["r"], lambda w: w["calib"])
    return {"rec": rec, "r": p["r"], "wins": wins, "own_tpl": own_tpl,
            "inputs": {s: rddm_inputs(rec, wins, s) for s in (1, -1)}}


def score_record(job):
    warnings.filterwarnings("ignore")
    d, fakes = job
    rows = []
    for sign, fake in fakes.items():
        for w, y in zip(d["wins"], fake):
            t0 = w["t0"]
            truth = w["ecg"].astype(float)
            targets = {"raw": truth, "rddm": zs(rddm_target(truth))}
            ref = d["r"][(d["r"] >= t0) & (d["r"] < t0 + WIN)] - t0
            g = zs(y.astype(float))
            det = detect_generated(g)
            variants = {"RDDM": g}
            tpl = window_template(g, det)
            if tpl is not None:
                variants["RDDM_at_true_R"] = zs(synth(ref, tpl))
            if d["own_tpl"] is not None and len(det):
                variants["true_at_RDDM"] = zs(synth(det, d["own_tpl"]))
            for name, x in variants.items():
                for tname, tgt in targets.items():
                    m = window_metrics(x, tgt, ref)
                    rows.append({"dataset": "PTT-PPG", "activity": w["activity"], "subject": d["rec"]["subject"],
                                 "record": d["rec"]["record"], "window": w["k"], "ppg_sign": sign, "target": tname,
                                 "baseline": f"{name}{'' if sign == -1 else '_rawsign'}", **m})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--authors", default="runs/authors")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    models = load_authors(args.authors, device)

    recs = [r for r in list_records(Path(args.root)) if r["dataset"] == "PTT-PPG"]
    with ProcessPoolExecutor(args.workers) as pool:
        data = list(pool.map(prep_record, recs))
    print(f"{len(data)} records, {sum(len(d['wins']) for d in data)} windows", flush=True)

    fakes = [{} for _ in data]
    for sign in (1, -1):
        x = np.concatenate([d["inputs"][sign].reshape(-1, HALF) for d in data])
        torch.manual_seed(SEED)
        gen = []
        with torch.no_grad():
            for i in range(0, len(x), args.batch):
                b = torch.from_numpy(x[i:i + args.batch]).unsqueeze(1).to(device)
                gen.append(generate_ecg(*models, b).squeeze(1).cpu().numpy())
        gen = np.concatenate(gen).reshape(-1, 2 * HALF)
        k = 0
        for j, d in enumerate(data):
            n = len(d["wins"])
            fakes[j][sign] = gen[k:k + n]
            k += n
        print(f"sign {sign:+d}: generated {len(gen)} windows", flush=True)
    np.savez_compressed(out / "rddm_ptt_generated.npz", **{f"{d['rec']['record']}_{s:+d}": f[s].astype(np.float16)
                                                           for d, f in zip(data, fakes) for s in f})

    for d in data:
        d.pop("inputs")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for rr in pool.map(score_record, list(zip(data, fakes))) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(out / "rddm_windows.csv.gz", index=False)
    rng = np.random.default_rng(SEED)
    parts = []
    for tname, g in df.groupby("target"):
        both = pd.concat([g, g.assign(activity="ALL")])
        parts.append(summarize(both, rng).assign(target=tname))
    summary = pd.concat(parts)
    summary.to_csv(out / "rddm_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summary[summary["activity"] == "ALL"][["target", "baseline", "subjects"] + METRICS].round(3))


if __name__ == "__main__":
    main()
