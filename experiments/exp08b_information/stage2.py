# Exp 08b stage 2 (GPU): how much information about beat time and beat shape (P, QRS, ST-T) each condition gives,
# with one small head for every condition.
#   python stage2.py --work ../exp08_flow_uncertainty/work --features work/features --out results/stage2
# Conditions: hr (PPG-derived heart rate only), raw (4 s PPG + small conv encoder; what the generators see),
# raw10 (10 s PPG + the same encoder; fair control for the foundation models, which see 10 s),
# papagei_pooled / papagei_seq, anyppg_pooled / anyppg_seq (frozen; features after / before temporal averaging).
# Estimators: MMG (loss difference; orthogonal next to it) for every condition and target; the Gaussian estimator (a)
# for shape where the condition is a vector. The dataset (one-hot) is given to both the conditional and the
# unconditional model, so the bits are information beyond knowing the dataset (PPG sensor -> ECG lead confound).
# Shape PCA, ridge alpha, checkpoints: training / validation people only. SD 0 only.
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infolib import (BITS_COLS, DATASETS, FS, N, REGIONS, WIN, RegionPCA, gauss_shape, merge_bits, mmg_bits,  # noqa: E402
                     people_ci, ppg_window, region_cols, time_x, train_mmg, window_targets)

TARGETS = ["time", *REGIONS]


def hr_feature(rec, t0):
    up = rec["up"][(rec["up"] >= t0 - 0.5) & (rec["up"] < t0 + WIN + 0.5)]
    d = np.diff(up)
    d = d[(d > 0.3) & (d < 2.0)]
    return 60 / np.median(d) if len(d) else np.nan


def conditions(records, W, feat_dir, names):
    out = {}
    if "hr" in names:
        hr = np.array([hr_feature(records[w.rec], w.t0) for w in W.itertuples()])
        med = np.nanmedian(hr[(W.role == "train").to_numpy()])
        out["hr"] = ("vec", np.c_[np.where(np.isfinite(hr), hr, med) / 60, ~np.isfinite(hr)].astype(np.float32))
    if "raw" in names:
        out["raw"] = ("raw", np.stack([ppg_window(records[w.rec], w.t0, N) for w in W.itertuples()])[:, None].astype(np.float32))
    if "raw10" in names:
        out["raw10"] = ("raw", np.stack([ppg_window(records[w.rec], w.t0, 10 * FS) for w in W.itertuples()])[:, None].astype(np.float32))
    for m in ("papagei", "anyppg"):
        if f"{m}_pooled" in names or f"{m}_seq" in names:
            f = Path(feat_dir) / f"{m}.npz"
            if not f.exists():
                print(f"{f} missing: {m} skipped", flush=True)
                continue
            z = np.load(f)
            assert len(z["pooled"]) == len(W), "features do not match the window table; rerun features.py"
            out[f"{m}_pooled"] = ("vec", z["pooled"].astype(np.float32))
            out[f"{m}_seq"] = ("seq", z["seq"].astype(np.float32))
    return {k: v for k, v in out.items() if k in names}


def standardize(F, tr):
    ax = (0,) if F.ndim == 2 else (0, 2)
    mu, sd = F[tr].mean(ax, keepdims=True), F[tr].std(ax, keepdims=True) + 1e-6
    return ((F - mu) / sd).astype(np.float32)


def fig3(summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summ[(summ.dataset == "all") & (summ.estimator == "mmg_lossdiff")]
    conds = [c for c in ["hr", "raw", "raw10", "papagei_pooled", "papagei_seq", "anyppg_pooled", "anyppg_seq"] if c in set(s.condition)]
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(3.2 * len(TARGETS), 3.6), sharey=False)
    for ax, t in zip(axes, TARGETS):
        q = s[s.target == t].set_index("condition").reindex(conds)
        x = np.arange(len(conds))
        ax.bar(x, q.bits_mean, color=["#7f7f7f"] + ["#1f77b4"] * 2 + ["#2ca02c"] * 2 + ["#d62728"] * 2)
        ax.errorbar(x, q.bits_mean, yerr=[q.bits_mean - q.ci_lo, q.ci_hi - q.bits_mean], fmt="none", color="k", lw=1)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels(conds, rotation=60, ha="right", fontsize=7)
        ax.set_title(t)
    axes[0].set_ylabel("bits (MMG, test people, 95% CI)")
    fig.suptitle("Fig. 3. Information about time / P / QRS / ST-T by condition (beyond the dataset)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--features", required=True, help="features.py output (stage2_windows.csv, papagei.npz, anyppg.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="hr,raw,raw10,papagei_pooled,papagei_seq,anyppg_pooled,anyppg_seq")
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    records = pickle.load(open(Path(a.work) / "records.pkl", "rb"))["records"]
    W0 = pd.read_csv(Path(a.features) / "stage2_windows.csv")
    phi, rr, beats, ok = window_targets(records, W0)
    conds = conditions(records, W0, a.features, a.conditions.split(","))
    conds = {k: (kind, F[ok]) for k, (kind, F) in conds.items()}
    W, phi, beats = W0[ok].reset_index(drop=True), phi[ok], beats[ok]
    role = W.role.to_numpy()
    tr, va, te = role == "train", role == "val", role == "test"
    pca = RegionPCA().fit(beats[tr])
    Z = pca.transform(beats)
    Xt = time_x(phi, np.random.default_rng(11))
    C = np.stack([(W.dataset == d).to_numpy() for d in DATASETS], 1).astype(np.float32)
    json.dump({"windows": {r: int((role == r).sum()) for r in ("train", "val", "test")},
               "pca_explained": pca.explained(), "conditions": {k: list(v[1].shape) for k, v in conds.items()}},
              open(out / "info.json", "w"), indent=1)
    rows = []
    for cname, (kind, F) in conds.items():
        F = standardize(F, tr)
        for t in TARGETS:
            X = Xt if t == "time" else Z[:, region_cols(t)]
            net = train_mmg(X[tr], F[tr], X[va], F[va], kind, iters=1000 if a.quick else a.iters, dev=dev,
                            Ctr=C[tr], Cva=C[va])
            ld, orth = mmg_bits(net, X[te], F[te], K=32 if a.quick else 64, M=2 if a.quick else 8, dev=dev, C=C[te])
            res = {"mmg_lossdiff": ld, "mmg_orth": orth}
            if t != "time" and kind == "vec":
                Fc = np.c_[F, C]
                b1, _ = gauss_shape(Fc[tr], X[tr], Fc[va], X[va], Fc[te], X[te])
                b0, _ = gauss_shape(C[tr], X[tr], C[va], X[va], C[te], X[te])
                res["gauss"] = b1 - b0
            for est, b in res.items():
                rows.append(pd.DataFrame({"condition": cname, "target": t, "estimator": est, "subject": W.subject[te],
                                          "dataset": W.dataset[te], "activity": W.activity[te], "bits": b}))
            print(cname, t, {k: round(float(v.mean()), 3) for k, v in res.items()}, flush=True)
    pw = pd.concat(rows, ignore_index=True)
    pw.to_csv(out / "windows.csv.gz", index=False)
    summ = []
    for (c, t, e), g in pw.groupby(["condition", "target", "estimator"]):
        for ds, gg in [("all", g)] + list(g.groupby("dataset")):
            summ.append({"stage": 2, "dataset": ds, "condition": c, "activity": "all", "sd_ms": 0, "target": t, "estimator": e,
                         "n_windows": len(gg), **people_ci(gg, "bits")})
    summ = pd.DataFrame(summ)
    summ.reindex(columns=BITS_COLS).to_csv(out / "bits.csv", index=False)
    # Shape beyond heart rate: per-person paired difference condition - hr
    diff = []
    if "hr" in conds:
        base = pw[pw.condition == "hr"].groupby(["target", "estimator", "subject"]).bits.mean()
        for (c, t, e), g in pw[pw.condition != "hr"].groupby(["condition", "target", "estimator"]):
            d = (g.groupby("subject").bits.mean() - base.loc[(t, e)]).dropna().rename("d").reset_index()
            diff.append({"condition": c, "target": t, "estimator": e, **people_ci(d, "d")})
    pd.DataFrame(diff).to_csv(out / "over_hr.csv", index=False)
    fig3(summ, out / "fig3_conditions.png")
    s = summ[(summ.dataset == "all")].pivot_table(index=["condition", "estimator"], columns="target", values="bits_mean")
    print(s.round(2).to_string())
    if out.parent.name == "results":
        merge_bits(out.parent)


if __name__ == "__main__":
    main()
