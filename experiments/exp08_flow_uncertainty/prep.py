# Exp 08 step 0 (CPU): records at 128 Hz, split by people, fixed test windows and shifts, baselines B2 / B3 / B4.
#   python prep.py --root datasets --out work            real data: PTT-PPG + CapnoBase
#   python prep.py --synthetic --out /tmp/x               fake records, to test the code
import argparse
import glob
import json
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import (CALIB, DELAY_RANGE, EXP, FS, MARGIN, N, RR_RANGE, SHIFT_CLIP, SHIFT_SDS, TEMPLATE, WIN,
                    synth, window_metrics, zs)
from exp07 import bp, load as load_ptt, ppg_upstrokes, r_peaks, to_fs, f1  # noqa: E402
from preprocess import list_bidmc, load_bidmc, load_capno  # noqa: E402

SEED = 31
CAPNO_TEST = 9          # of 42 people
RR_RATIO = 1.6
GRID = 1 / 16           # s, resolution of the valid window starts used in training
EXPECTED_SIGN = {"PTT-PPG": -1, "CAPNO": 1, "BIDMC": 1}


def capno_peaks(signal_csv, ours, fs=300):
    """Reference R-peaks from CapnoBase's labels file (column ecg_peak_x). The unit (samples at 300 Hz or seconds)
    is chosen by agreement with our detector, and the labels are accepted only if F1 at 50 ms >= 0.8."""
    path = signal_csv.replace("_signal.csv", "_labels.csv")
    if not os.path.exists(path):
        return None, "no labels file"
    df = pd.read_csv(path)
    if "ecg_peak_x" not in df.columns:
        return None, f"no ecg_peak_x: {list(df.columns)}"
    # One row: every column is one string of space-separated sample numbers
    v = np.unique([float(x) for cell in df["ecg_peak_x"].dropna().astype(str) for x in cell.split()])
    best = max(((f1(ours, v * k, 0.05), name, v * k) for k, name in [(1 / fs, "samples"), (1.0, "seconds")]), key=lambda x: x[0])
    if best[0] < 0.8:
        return None, f"ecg_peak_x rejected: F1 vs ours {best[0]:.2f} ({best[1]})"
    return best[2], f"ecg_peak_x ({best[1]}, F1 vs ours {best[0]:.2f})"


def list_raw(root):
    out = []
    for h in sorted(glob.glob(str(root / "PTT-PPG/raw/s*_*.hea"))):
        rec = os.path.basename(h)[:-4]
        out.append(("PTT-PPG", rec.split("_")[0], rec, h))
    for f in sorted(glob.glob(str(root / "CAPNO/raw/data/csv/*_8min_signal.csv"))):
        s = os.path.basename(f)[:4]
        out.append(("CAPNO", s, s, f))
    # BIDMC last, so the order and the random shifts of the PTT-PPG / CapnoBase test windows do not change.
    # Training only (no reference R-peaks: our detector); one ICU monitor for ECG II and PLETH.
    for s, (h,) in list_bidmc(root):
        out.append(("BIDMC", s, s, h))
    return out


def delays(r, up):
    """Median R -> PPG upstroke delay over R-peaks with an upstroke in DELAY_RANGE, and the share of such R."""
    d = []
    for t in r:
        k = np.searchsorted(up, t + DELAY_RANGE[0])
        if k < len(up) and up[k] <= t + DELAY_RANGE[1]:
            d.append(up[k] - t)
    return (float(np.median(d)) if d else np.nan), len(d) / max(len(r), 1)


def build(job):
    dataset, subject, record, path = job[:4]
    warnings.filterwarnings("ignore")
    if dataset == "SYN":
        ecg, ppg, r_src, fs = job[4]
        r = r_src
        r_source = "synthetic"
    elif dataset == "PTT-PPG":
        ecg, fs, ppg, _, r, _, _ = load_ptt({"dataset": "PTT-PPG", "record": record, "path": path})
        r_source = "atr"
    elif dataset == "BIDMC":
        ecg, fs, ppg, _ = load_bidmc(path)
        r, r_source = None, "no reference R"
    else:
        ecg, fs, ppg, _ = load_capno(path)
    ecg_f = bp(np.nan_to_num(ecg), fs, 0.5, 40)
    ours = r_peaks(ecg_f, fs)
    if dataset == "CAPNO":
        r, r_source = capno_peaks(path, ours)
    if r is None:
        r, r_source = ours, f"ours (labels: {r_source})"
    ppg_f = bp(np.nan_to_num(ppg), fs, 0.5, 8)
    ecg128 = to_fs(ecg_f, fs).astype(np.float32)
    # One sensor per dataset, so one polarity per dataset; the record-wise choice is only reported
    ds_name = dataset if dataset != "SYN" else job[5]
    cand = {}
    for sign in (1, -1):
        p128 = to_fs(sign * ppg_f, fs)
        up = ppg_upstrokes(p128, FS)
        d, share = delays(r, up)
        cand[sign] = {"sign": sign, "share": share, "delay": d, "ppg": p128.astype(np.float32), "up": up}
    best = cand[EXPECTED_SIGN[ds_name]]
    best["sign_by_record"] = max(cand, key=lambda k: cand[k]["share"])
    calib = r < CALIB
    d_cal, share_cal = delays(r[calib], best["up"])
    dur = min(len(ecg128), len(best["ppg"])) / FS
    return {"dataset": dataset if dataset != "SYN" else job[5], "subject": subject, "record": record, "dur": dur,
            "ecg": ecg128, "ppg": best["ppg"], "r": r, "up": best["up"], "sign": best["sign"],
            "matched_share": best["share"], "delay": best["delay"], "sign_by_record": best["sign_by_record"], "delay_calib": d_cal, "matched_calib": share_cal,
            "r_source": r_source, "r_agree_f1_50ms": f1(ours, r, 0.05)}


def valid_start(rec, t0):
    r = rec["r"]
    inside = r[(r >= t0) & (r < t0 + WIN)]
    near = r[(r >= t0 - 1) & (r < t0 + WIN + 1)]
    if len(inside) < 2 or len(near) < 3:
        return False
    rr = np.diff(near)
    return RR_RANGE[0] <= rr.min() and rr.max() <= RR_RANGE[1] and rr.max() / rr.min() <= RR_RATIO


def window(rec, t0, shift_k=0):
    i0 = int(round(t0 * FS))
    ecg = zs(rec["ecg"][i0:i0 + N].astype(float))
    ppg = zs(rec["ppg"][i0 + shift_k:i0 + shift_k + N].astype(float))
    r = rec["r"]
    return ecg, ppg, r[(r >= t0) & (r < t0 + WIN)] - t0


def split_people(records):
    sp = json.load(open(EXP.parent / "exp06_external_eval/splits.json"))
    ptt_test = set(sp["PTT-PPG"]["test"])
    capno = sorted({r["subject"] for r in records if r["dataset"] == "CAPNO" and not r["subject"].startswith("syn")})
    capno_test = set(np.random.default_rng(SEED).choice(capno, size=min(CAPNO_TEST, len(capno)), replace=False)) if capno else set()
    syn = sorted({r["subject"] for r in records if r["subject"].startswith("syn")})
    syn_test = set(syn[: len(syn) // 4])
    for r in records:
        r["split"] = "test" if r["subject"] in ptt_test | capno_test | syn_test else "train"


def template(records, dataset):
    half0, half1 = int(round(-TEMPLATE[0] * FS)), int(round(TEMPLATE[1] * FS))
    segs = []
    for rec in records:
        if rec["split"] != "train" or rec["dataset"] != dataset:
            continue
        for t0 in np.arange(MARGIN, rec["dur"] - WIN - MARGIN, WIN):
            if not valid_start(rec, t0):
                continue
            ecg, _, rr = window(rec, t0)
            for t in rr:
                c = int(round(t * FS))
                if c - half0 >= 0 and c + half1 <= N:
                    segs.append(ecg[c - half0:c + half1])
    return np.mean(segs, axis=0)


def synthetic_jobs(n_people=8, dur=300.0, fs=250.0):
    rng = np.random.default_rng(0)
    jobs = []
    t = np.arange(int(dur * fs)) / fs
    for k in range(n_people):
        hr = rng.uniform(55, 100) / 60
        r = np.cumsum(1 / hr * (1 + 0.05 * rng.standard_normal(int(dur * hr) + 5)))
        r = r[r < dur - 1] + 0.5
        ecg = np.zeros_like(t); ppg = np.zeros_like(t)
        delay = rng.uniform(0.15, 0.3)
        for b in r:
            ecg += np.exp(-0.5 * ((t - b) / 0.012) ** 2) - 0.15 * np.exp(-0.5 * ((t - b - 0.25) / 0.04) ** 2)
            ppg += 1 / (1 + np.exp(-(t - b - delay) / 0.03)) * np.exp(-np.clip(t - b - delay, 0, None) / 0.4)
        ecg += 0.05 * rng.standard_normal(len(t)); ppg += 0.02 * rng.standard_normal(len(t))
        ds = "PTT-PPG" if k % 2 else "CAPNO"
        jobs.append(("SYN", f"syn{k}", f"syn{k}_rec", "", (ecg, -ppg if ds == "PTT-PPG" else ppg, r, fs), ds))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--out", default=str(EXP / "work"))
    ap.add_argument("--results", default=str(EXP / "results"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    out, res = Path(a.out), Path(a.results)
    out.mkdir(parents=True, exist_ok=True); (res / "baselines").mkdir(parents=True, exist_ok=True)
    jobs = synthetic_jobs() if a.synthetic else list_raw(Path(a.root))
    with ProcessPoolExecutor(a.workers) as ex:
        records = list(ex.map(build, jobs))
    split_people(records)

    # Training: every valid start on a 1/16 s grid; test: non-overlapping windows after the calibration part
    rng = np.random.default_rng(SEED)
    test = []
    for i, rec in enumerate(records):
        lo = CALIB if rec["split"] == "test" else MARGIN
        if rec["split"] == "train":
            rec["starts"] = np.array([t for t in np.arange(MARGIN, rec["dur"] - WIN - MARGIN, GRID) if valid_start(rec, t)],
                                     dtype=np.float32)
        else:
            rec["starts"] = np.zeros(0, np.float32)
            for t0 in np.arange(lo, rec["dur"] - WIN - MARGIN, WIN):
                if valid_start(rec, t0):
                    test.append({"rec": i, "record": rec["record"], "subject": rec["subject"], "dataset": rec["dataset"],
                                 "activity": rec["record"].split("_")[1] if "_" in rec["record"] else "rest",
                                 "t0": float(t0), "z": float(np.clip(rng.standard_normal(), -SHIFT_CLIP, SHIFT_CLIP))})
    test = pd.DataFrame(test)
    test.insert(0, "window", np.arange(len(test)))
    for sd in SHIFT_SDS:  # same direction of the shift for every SD; whole samples at 128 Hz
        test[f"shift_k_{sd}"] = np.round(test.z * sd / 1000 * FS).astype(int)
    test.to_csv(out / "test_windows.csv", index=False)
    test.to_csv(res / "test_windows.csv", index=False)

    tpl = {ds: template(records, ds) for ds in sorted({r["dataset"] for r in records})}
    pop_delay = {ds: float(np.nanmedian([r["delay"] for r in records if r["split"] == "train" and r["dataset"] == ds
                                         and r["matched_share"] >= 0.8])) for ds in tpl}
    with open(out / "records.pkl", "wb") as f:
        pickle.dump({"records": records, "template": tpl, "pop_delay": pop_delay}, f)

    # Baselines on exactly the test windows and shifts the models get
    rows = []
    for sd in SHIFT_SDS:
        for w in test.itertuples():
            rec = records[w.rec]
            k = getattr(w, f"shift_k_{sd}")
            ecg, _, ref = window(rec, w.t0, k)
            s0 = w.t0 + k / FS
            up = rec["up"][(rec["up"] >= s0 - 0.5) & (rec["up"] < s0 + WIN + 0.5)] - s0
            for name, beats in [("B2", up - pop_delay[rec["dataset"]]),
                                ("B3", up - (rec["delay_calib"] if np.isfinite(rec["delay_calib"]) else pop_delay[rec["dataset"]])),
                                ("B4", ref)]:
                beats = beats[(beats >= 0) & (beats < WIN)]
                m, _ = window_metrics(synth(beats, tpl[rec["dataset"]]), ecg, ref)
                rows.append({"model": name, "steps": 0, "sd": sd, "seed": 0, "window": w.window, **m})
    pd.DataFrame(rows).to_csv(res / "baselines/windows.csv.gz", index=False)

    rep = {"records": [{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()
                        if k in ("dataset", "subject", "record", "split", "dur", "sign", "matched_share", "delay",
                                 "delay_calib", "matched_calib", "r_source", "r_agree_f1_50ms", "sign_by_record")} | {"train_starts": int(len(r["starts"]))}
                       for r in records],
           "pop_delay_s": pop_delay,
           "test_windows": test.groupby(["dataset", "activity"]).size().rename("n").reset_index().to_dict("records"),
           "test_people": sorted(test.subject.unique().tolist()),
           "train_hours": float(sum(r["dur"] for r in records if r["split"] == "train") / 3600)}
    rep["sign_by_record_differs"] = [f'{r["record"]} ({r["split"]}, matched {r["matched_share"]:.2f})' for r in records
                                     if r["sign_by_record"] != r["sign"]]
    json.dump(rep, open(res / "prep_report.json", "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("pop_delay_s", "test_windows", "train_hours", "sign_by_record_differs")}, indent=1))
    print("r_source:", pd.Series([r["r_source"].split(" (")[0] for r in records]).value_counts().to_dict())
    print("CAPNO R labels:", [r["r_source"] for r in records if r["dataset"] == "CAPNO"][:5])


if __name__ == "__main__":
    main()
