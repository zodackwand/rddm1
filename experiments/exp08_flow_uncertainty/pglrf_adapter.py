# Exp 08: adapter between our windows and PG-LRF / PPG2ECG (Wang et al., NeurIPS 2026, arXiv 2605.12541).
# Their model: PPG 40 Hz and ECG 120 Hz, 10 s windows (400 / 1200 samples), each z-scored within its window.
# No code of theirs is imported or run here: we export .npz files, their model is run elsewhere, and its outputs
# come back as an .npz that we score with our own metrics (common.window_metrics) on our 4 s / 128 Hz windows.
#
#   python pglrf_adapter.py export-test  --work work --sd 0 --out pglrf/test_sd0.npz        (a) zero-shot input
#   python pglrf_adapter.py export-train --work work --sd 0 --out pglrf/train_sd0.npz       (b) retraining data
#   python pglrf_adapter.py import --work work --sd 0 --inp pglrf/test_sd0.npz --pred preds.npz --results results
#   python pglrf_adapter.py selftest --work <synthetic work> --tmp <dir>                    oracle round trip
#
# preds.npz: "ecg" (n, L) or (n, S, L) at 120 Hz, L = ctx * 120, rows in the order of the input file's "window".
# Context: our 4 s window sits inside a ctx-second PPG context (default 10 s, 3 s on each side if the record allows).
# The PPG context carries the same test shift k as prep.window(); the generated ECG is read on the unshifted grid,
# so the output is compared to exactly the ECG our models are compared to.
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from common import FS, N, SHIFT_CLIP, WIN, window_metrics, zs
from prep import valid_start, window

FS_PPG, FS_ECG = 40, 120         # their rates
PAD = 1.0                        # s, extra signal on both sides for resampling, cut afterwards
VAL_PEOPLE = {"PTT-PPG": 3, "CAPNO": 6}   # same as train.py (seed 7)
MIN_MATCHED = 0.3


def to_rate(x, fs_out):
    """128 Hz -> 40 Hz (5/16) or 120 Hz (15/16) and back (16/5, 16/15); polyphase, with anti-alias filter."""
    from fractions import Fraction
    r = Fraction(fs_out, FS)
    return resample_poly(x, r.numerator, r.denominator)


def from_rate(y, fs_in):
    from fractions import Fraction
    r = Fraction(FS, fs_in)
    return resample_poly(y, r.numerator, r.denominator)


def cut(sig, i0, n):
    """sig[i0:i0+n] with reflection outside the record (counted, should be rare)."""
    lo, hi = max(i0, 0), min(i0 + n, len(sig))
    seg = sig[lo:hi].astype(np.float64)
    pre, post = lo - i0, i0 + n - hi
    if pre or post:
        seg = np.pad(seg, (pre, post), mode="reflect" if len(seg) > max(pre, post) else "edge")
    return seg, pre + post


def context_start(rec, t0, k, ctx):
    """Start (s) of the ctx-second context around [t0, t0 + 4): centred, then moved inside the record."""
    if ctx <= WIN:
        return t0
    c = t0 - (ctx - WIN) / 2
    last = (min(len(rec["ppg"]), len(rec["ecg"])) - abs(k)) / FS - PAD - ctx
    c = min(c, last)
    c = max(c, PAD + abs(k) / FS, t0 + WIN - ctx)
    return float(min(c, t0))


def ppg_context(rec, c, k, ctx):
    """PPG over [c, c + ctx) shifted by k samples, at 40 Hz, z-scored over the context."""
    p = int(round(PAD * FS))
    i0 = int(round(c * FS)) + k
    seg, padded = cut(rec["ppg"], i0 - p, int(round(ctx * FS)) + 2 * p)
    y = to_rate(seg, FS_PPG)
    q = int(round(PAD * FS_PPG))
    return zs(y[q:q + int(ctx * FS_PPG)]), padded


def ecg_context(rec, c, ctx):
    p = int(round(PAD * FS))
    seg, padded = cut(rec["ecg"], int(round(c * FS)) - p, int(round(ctx * FS)) + 2 * p)
    y = to_rate(seg, FS_ECG)
    q = int(round(PAD * FS_ECG))
    return zs(y[q:q + int(ctx * FS_ECG)]), padded


def back_to_window(y120, c, t0):
    """Generated ECG over the context (120 Hz) -> our 4 s window at 128 Hz, z-scored."""
    y = from_rate(np.asarray(y120, np.float64), FS_ECG)
    j = int(round((t0 - c) * FS))
    out = y[j:j + N]
    if len(out) < N:
        out = np.pad(out, (0, N - len(out)), mode="edge")
    return zs(out)


def load(work):
    return pickle.load(open(Path(work) / "records.pkl", "rb"))["records"], pd.read_csv(Path(work) / "test_windows.csv")


# ---------------------------------------------------------------- (a) test windows -> their input
def export_test(a):
    records, test = load(a.work)
    ppg, ecg, cs, padded = [], [], [], 0
    for w in test.itertuples():
        rec, k = records[w.rec], int(getattr(w, f"shift_k_{a.sd}"))
        c = context_start(rec, w.t0, k, a.ctx)
        p, n1 = ppg_context(rec, c, k, a.ctx)
        e, n2 = ecg_context(rec, c, a.ctx)  # reference only: never given to the model
        ppg.append(p); ecg.append(e); cs.append(c); padded += (n1 > 0) + (n2 > 0)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ppg=np.array(ppg, np.float32), ecg_ref=np.array(ecg, np.float32),
                        window=test.window.to_numpy(), ctx_start=np.array(cs), t0=test.t0.to_numpy(),
                        subject=test.subject.to_numpy().astype(str), sd=a.sd, ctx=a.ctx)
    print(f"{out}: {len(ppg)} windows, PPG {np.array(ppg).shape} at {FS_PPG} Hz, ECG ref at {FS_ECG} Hz, "
          f"{padded} contexts needed reflection padding")


# ---------------------------------------------------------------- (b) our training people -> their training data
def export_train(a):
    records, _ = load(a.work)
    datasets = a.datasets.split(",")
    rng7, val = np.random.default_rng(7), set()
    for ds, n in VAL_PEOPLE.items():  # same validation people as train.py --val
        people = sorted({r["subject"] for r in records if r["split"] == "train" and r["dataset"] == ds})
        val |= set(rng7.choice(people, size=min(n, max(len(people) - 1, 0)), replace=False))
    rng = np.random.default_rng(1000 + a.seed)
    parts = {"train": ([], [], []), "val": ([], [], [])}
    for rec in records:
        if rec["split"] != "train" or rec["dataset"] not in datasets or rec["matched_share"] < MIN_MATCHED:
            continue
        part = "val" if rec["subject"] in val else "train"
        dur = min(len(rec["ppg"]), len(rec["ecg"])) / FS
        for c in np.arange(PAD + 0.5, dur - a.ctx - PAD - 0.5, a.stride):
            # every 4 s piece of the context must pass our window filter (RR range, ratio, >= 2 beats)
            if not all(valid_start(rec, t) for t in np.arange(c, c + a.ctx - WIN + 1e-9, max(a.ctx - WIN, 1) / 2)):
                continue
            k = int(round(np.clip(rng.standard_normal(), -SHIFT_CLIP, SHIFT_CLIP) * a.sd / 1000 * FS))
            parts[part][0].append(ppg_context(rec, c, k, a.ctx)[0])
            parts[part][1].append(ecg_context(rec, c, a.ctx)[0])
            parts[part][2].append(f'{rec["dataset"]}/{rec["subject"]}')
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{f"{p}_{n}": np.array(v[i], np.float32 if i < 2 else str)
                                for p, v in parts.items() for i, n in enumerate(["ppg", "ecg", "subject"])},
                        sd=a.sd, ctx=a.ctx, val_people=np.array(sorted(val)))
    print(f"{out}: train {len(parts['train'][0])}, val {len(parts['val'][0])} windows of {a.ctx} s; "
          f"validation people {sorted(val)}")


# ---------------------------------------------------------------- their output -> our metrics
def score(records, test, inp, ecg, sd):
    by_w = test.set_index("window")
    rows, timing, gap = [], [], []
    for i, wid in enumerate(inp["window"]):
        w = by_w.loc[wid]
        truth, _, ref = window(records[int(w.rec)], w.t0, int(w[f"shift_k_{sd}"]))
        y = back_to_window(ecg[i], float(inp["ctx_start"][i]), float(w.t0))
        m, err = window_metrics(y, truth, ref)
        rows.append({"window": int(wid), **m})
        timing += [(int(wid), e) for e in err]
        gap.append(float(np.max(np.abs(back_to_window(inp["ecg_ref"][i], float(inp["ctx_start"][i]), float(w.t0)) - truth))))
    return pd.DataFrame(rows), pd.DataFrame(timing, columns=["window", "err_ms"]), np.array(gap)


def do_import(a):
    records, test = load(a.work)
    inp, pred = np.load(a.inp), np.load(a.pred)
    ecg = pred["ecg"] if pred["ecg"].ndim == 2 else pred["ecg"][:, 0]
    assert ecg.shape == (len(inp["window"]), int(inp["ctx"]) * FS_ECG), ecg.shape
    if "window" in pred:
        assert np.array_equal(pred["window"], inp["window"]), "rows of preds.npz are not in the input order"
    df, tm, gap = score(records, test, inp, ecg, int(inp["sd"]))
    name = f"pglrf{a.tag}_sd{int(inp['sd'])}_s{a.seed}"
    df.insert(0, "seed", a.seed); df.insert(0, "sd", int(inp["sd"])); df.insert(0, "steps", a.steps); df.insert(0, "model", "pglrf" + a.tag)
    tm.insert(0, "steps", a.steps)
    dst = Path(a.results) / name; dst.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst / "windows.csv.gz", index=False); tm.to_csv(dst / "timing.csv.gz", index=False)
    meta = {"name": name, "model": "pglrf" + a.tag, "sd": int(inp["sd"]), "seed": a.seed, "steps": a.steps, "ctx": int(inp["ctx"]),
            "round_trip_max_abs_err": float(gap.max()), "note": a.note}
    json.dump(meta, open(dst / "meta.json", "w"), indent=1)
    print(name, df[["f1_50ms", "f1_150ms", "hr_err", "pearson", "rmse"]].mean().round(3).to_dict(), f"round trip {gap.max():.3f}")
    return df, tm, gap


# ---------------------------------------------------------------- checks without their model
def selftest(a):
    """Oracle 'models' built from the true ECG: the round trip must keep F1 ~ 1, and a known delay must come back."""
    tmp = Path(a.tmp); tmp.mkdir(parents=True, exist_ok=True)
    for sd in (0, 60):
        inp_path = tmp / f"test_sd{sd}.npz"
        export_test(argparse.Namespace(work=a.work, sd=sd, ctx=10, out=inp_path))
        inp = np.load(inp_path)
        assert inp["ppg"].shape[1] == 400 and inp["ecg_ref"].shape[1] == 1200
        for lag_ms in (0, 30):
            ecg = np.roll(inp["ecg_ref"], int(round(lag_ms / 1000 * FS_ECG)), axis=1)
            np.savez_compressed(tmp / "pred.npz", ecg=ecg, window=inp["window"])
            df, tm, gap = do_import(argparse.Namespace(work=a.work, inp=inp_path, pred=tmp / "pred.npz", results=tmp / "res",
                                                       tag=f"_oracle{lag_ms}", seed=0, steps=0, note="selftest"))
            print(f"  sd {sd} oracle +{lag_ms} ms: median timing error {tm.err_ms.median():.1f} ms, round trip max {gap.max():.3f}")
            assert gap.max() < 0.05, "context -> 4 s window does not give back our truth window"
            if lag_ms == 0:
                assert df.f1_50ms.mean() > 0.95 and df.pearson.mean() > 0.99
            else:
                assert abs(tm.err_ms.median() - lag_ms) <= 8
    for ctx in (10, 4):
        export_train(argparse.Namespace(work=a.work, sd=60, ctx=ctx, stride=5.0, seed=0, datasets="PTT-PPG,CAPNO,BIDMC",
                                        out=tmp / f"train_ctx{ctx}.npz"))
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export-test"); p.add_argument("--work", default="work"); p.add_argument("--sd", type=int, default=0)
    p.add_argument("--ctx", type=int, default=10); p.add_argument("--out", required=True)
    p = sub.add_parser("export-train"); p.add_argument("--work", default="work"); p.add_argument("--sd", type=int, default=0)
    p.add_argument("--ctx", type=int, default=10); p.add_argument("--stride", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--datasets", default="PTT-PPG,CAPNO,BIDMC"); p.add_argument("--out", required=True)
    p = sub.add_parser("import"); p.add_argument("--work", default="work"); p.add_argument("--inp", required=True)
    p.add_argument("--pred", required=True); p.add_argument("--results", default="results"); p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=10); p.add_argument("--note", default="")
    p = sub.add_parser("selftest"); p.add_argument("--work", required=True); p.add_argument("--tmp", required=True)
    a = ap.parse_args()
    {"export-test": export_test, "export-train": export_train, "import": do_import, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
