# Exp 09, step 2 (CPU): per case the minutes with a reliable delay, and one 10 s PPG segment from each of up to 20 of them.
#   python prep.py --data ../vitaldb/data --work work --results results
# Target: median R -> PPG upstroke delay of the 60 s block. Its error is measured by the odd and the even beats apart.
# Input: PPG only, 0.5-8 Hz, 128 Hz, z-score; the segment starts at a random time, so its position says nothing about R.
# Case checks and flags come from vitaldb/sync_check.py. Test people go to their own file, which only `fit.py test` reads.
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vitaldb"))
import sync_check as sc  # noqa: E402

FS, SEG_S, MAX_BLOCKS = 128, 10.0, 20
NSEG = int(SEG_S * FS)
DROP = ("implausible_delay", "beat_ambiguous", "low_quality", "too_few_blocks", "error")  # `drift` and `unstable` stay: real changes


def usable(flags):
    return not any(f in DROP for f in str(flags).split(","))


def one(args):
    path, seed = args
    warnings.filterwarnings("ignore")
    try:
        row, blocks = sc.check(path)
    except Exception as e:
        row, blocks = {"caseid": int(Path(path).stem), "error": f"{type(e).__name__}: {e}"}, None
    if blocks is None:
        return {**row, "flags": "error"}, [], None
    if not usable(row["flags"]):
        return row, [], None
    d = sc.load(path)
    (ecg, fs, st_e), (ppg, _, st_p) = d["ecg_ii"], d["pleth"]
    k = int(round((st_e - st_p) * fs))
    ecg, ppg = (ecg, ppg[k:]) if k > 0 else (ecg[-k:] if k < 0 else ecg, ppg)
    n = min(len(ecg), len(ppg))
    ecg, bad_e = sc.fill(ecg[:n]); ppg, bad_p = sc.fill(ppg[:n])
    bad_p = bad_p | np.array(sc.flat_mask(ppg, fs))
    bad = bad_p | bad_e | np.array(sc.flat_mask(ecg, fs))
    p128 = sc.to_fs(sc.bp(ppg, fs, 0.5, 8), fs)
    r, up = sc.r_peaks(sc.bp(ecg, fs, 0.5, 40), fs), sc.ppg_upstrokes(p128, FS)
    ok = lambda t: ~bad[np.clip((np.asarray(t) * fs).astype(int), 0, n - 1)]
    rm, dl = sc.match(r[ok(r)], up[ok(up)], row["lag0_ms"] / 1000, sc.MATCH_TOL)
    rng = np.random.default_rng([seed, row["caseid"]])
    v = blocks[blocks.valid]
    rows, segs = [], []
    for i in rng.permutation(len(v)):
        b = v.iloc[i]
        t0 = b.t_min * 60 - sc.BLOCK / 2
        x = dl[(rm >= t0) & (rm < t0 + sc.BLOCK)]
        s = t0 + rng.uniform(0, sc.BLOCK - SEG_S)
        j = int(s * FS)
        seg = p128[j:j + NSEG]
        if len(x) < 20 or len(seg) < NSEG or bad_p[int(s * fs):int((s + SEG_S) * fs)].any() or seg.std() < 1e-9:
            continue
        rows.append({"caseid": row["caseid"], "t_min": b.t_min, "delay_ms": 1000 * np.median(x), "odd_ms": 1000 * np.median(x[1::2]),
                     "even_ms": 1000 * np.median(x[::2]), "rr_ms": b.rr_ms})
        segs.append(((seg - seg.mean()) / seg.std()).astype(np.float32))
        if len(rows) == MAX_BLOCKS:
            break
    return row, rows, np.array(segs, np.float32) if segs else None


def hide_test(s):
    """The case table without anything about the delay for the test people."""
    c = [c for c in s if c != "flags" and any(k in c for k in ("delay", "lag", "slope", "drift", "block_s"))]
    s = s.copy()
    s[c] = s[c].astype(object).mask(s.split == "test")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    a = ap.parse_args()
    work, res = Path(a.work), Path(a.results)
    work.mkdir(parents=True, exist_ok=True); res.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(Path(a.data) / "exp09_cases.csv")
    paths = [Path(a.data) / f"{c:04d}.npz" for c in cases.caseid]
    have = [p for p in paths if p.exists()]
    print(f"{len(have)} of {len(paths)} cases on disk", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        out = []
        for i, o in enumerate(ex.map(one, [(str(p), 0) for p in have]), 1):
            out.append(o)
            if i % 100 == 0:
                print(f"[{i}/{len(have)}]", flush=True)
    keep = ["caseid", "split", "age", "sex", "height", "weight"]
    s = pd.DataFrame([o[0] for o in out]).merge(cases[keep], on="caseid")
    s["n_blocks"] = [len(o[1]) for o in out]
    b = pd.DataFrame([r for o in out for r in o[1]]).merge(cases[keep], on="caseid")
    seg = np.concatenate([o[2] for o in out if o[2] is not None])
    assert len(seg) == len(b)
    for sp in ("train", "val", "test"):
        i = np.flatnonzero(b.split == sp)
        np.savez(work / f"segments_{sp}.npz", x=seg[i])
        b.iloc[i].to_csv(work / f"blocks_{sp}.csv", index=False)
    # Copied to the laptop: no signals, and no delays of the test people
    b[b.split != "test"].to_csv(res / "blocks.csv", index=False)
    hide_test(s).to_csv(res / "cases.csv", index=False)
    s["ok"] = s.n_blocks > 0
    print(s.groupby("split").ok.agg(["size", "sum"]).rename(columns={"size": "cases", "sum": "used"}))
    print("flags:", s["flags"].fillna("").str.split(",").explode().value_counts().to_dict())


if __name__ == "__main__":
    main()
