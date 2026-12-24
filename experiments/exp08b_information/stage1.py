# Exp 08b stage 1: information about beat time in PPG, real data (CPU). Uses exp08's work/records.pkl and
# test_windows.csv (same people, test windows and fixed shifts); nothing is re-split.
#   python stage1.py --work ../exp08_flow_uncertainty/work --out results/stage1
# Per window: target = phase of the window centre inside its true RR interval (circular). Prediction = B2
# (PPG upstrokes - population delay of the dataset, from exp08 prep on training people). Predictive density:
# wrapped Gaussian error (seconds) + uniform share for missed beats; mu, sigma, pi fitted on training people, per
# dataset x activity x shift SD. Bits = log2 density at the true phase (uniform = 0 bits); not clipped.
# Theory: log2(RR / (4.13 SD_tot)), SD_tot = sqrt(SD_own^2 + SD_shift^2); SD_own = fitted sigma at SD 0 (training),
# SD_shift = the actual SD of the applied shifts (clipped at 3 SD, whole samples).
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infolib import (BITS_COLS, DATASETS, FS, WIN, fit_time, merge_bits, people_ci, phase_of, time_bits,  # noqa: E402
                     train_windows, val_people)
from common import DELAY_RANGE, SHIFT_SDS  # noqa: E402

SEG = 60.0                        # s, segments for the delay-drift check


def phases(records, df, sd, pop):
    phi, rr, ph, rh = [], [], [], []
    for w in df.itertuples():
        rec = records[w.rec]
        a, b = phase_of(rec["r"] - w.t0)
        s0 = w.t0 + getattr(w, f"shift_k_{sd}") / FS
        up = rec["up"][(rec["up"] >= s0 - 0.5) & (rec["up"] < s0 + WIN + 0.5)] - s0
        c, d = phase_of(up - pop[rec["dataset"]])
        phi.append(a); rr.append(b); ph.append(c); rh.append(d)
    return np.array(phi), np.array(rr), np.array(ph), np.array(rh)


def delay_drift(records):
    """Does the R -> upstroke delay drift inside a record? Median delay per 60 s segment; range and slope per record."""
    rows = []
    for rec in records:
        if rec["dataset"] not in DATASETS:
            continue
        r, up = rec["r"], rec["up"]
        meds, mids = [], []
        for s in np.arange(0, rec["dur"] - SEG / 2, SEG):
            d = []
            for t in r[(r >= s) & (r < s + SEG)]:
                k = np.searchsorted(up, t + DELAY_RANGE[0])
                if k < len(up) and up[k] <= t + DELAY_RANGE[1]:
                    d.append(up[k] - t)
            if len(d) >= 20:
                meds.append(np.median(d)); mids.append(s + SEG / 2)
        slope = np.polyfit(np.array(mids) / 60, np.array(meds) * 1000, 1)[0] if len(meds) >= 3 else np.nan
        rows.append({"dataset": rec["dataset"], "record": rec["record"], "split": rec["split"], "segments": len(meds),
                     "delay_ms": 1000 * np.median(meds) if meds else np.nan,
                     "range_ms": 1000 * (np.max(meds) - np.min(meds)) if meds else np.nan, "slope_ms_per_min": slope})
    return pd.DataFrame(rows)


def fig2(summ, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [(ds, act) for ds, act in summ[["dataset", "activity"]].drop_duplicates().itertuples(index=False)]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.6), squeeze=False, sharey=True)
    for ax, (ds, act) in zip(axes[0], groups):
        s = summ[(summ.dataset == ds) & (summ.activity == act)].sort_values("sd_ms")
        x = np.log2(s.sd_tot_ms / 1000)
        ax.errorbar(x, s.bits_mean, yerr=[s.bits_mean - s.ci_lo, s.ci_hi - s.bits_mean], fmt="o", color="#d62728", label="measured")
        ax.plot(x, s.theory, "--", color="0.3", label="theory log2(RR/4.13 SD)")
        for xi, yi, sd in zip(x, s.bits_mean, s.sd_ms):
            ax.annotate(f"{sd}", (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
        sl = np.polyfit(x, s.bits_mean, 1)[0] if len(s) > 1 else np.nan
        ax.set_title(f"{ds} {act}\nslope {sl:.2f} (theory -1)", fontsize=9)
        ax.set_xlabel("log2(SD_tot, s)")
    axes[0][0].set_ylabel("bits about beat time (test people)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Fig. 2. Time information vs PPG shift (labels: shift SD, ms)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(Path(__file__).resolve().parent.parent / "exp08_flow_uncertainty/work"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results/stage1"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = pickle.load(open(Path(a.work) / "records.pkl", "rb"))
    records, pop = data["records"], data["pop_delay"]
    val = val_people(records)
    tr = train_windows(records, val)
    te = pd.read_csv(Path(a.work) / "test_windows.csv")
    te = te[te.dataset.isin(DATASETS)].copy()
    te["role"] = "test"
    split = {"val_people": sorted(val), "test_people": sorted(te.subject.unique().tolist()),
             "train_people": sorted(tr[tr.role == "train"].subject.unique().tolist()), "pop_delay_s": pop,
             "windows": {"train": int((tr.role == "train").sum()), "val": int((tr.role == "val").sum()), "test": len(te)}}
    json.dump(split, open(out / "split.json", "w"), indent=1)
    print(json.dumps(split, indent=1))

    rows, per_win, params = [], [], []
    for sd in SHIFT_SDS:
        P = {}
        for nm, df in [("fit", tr[tr.role == "train"]), ("val", tr[tr.role == "val"]), ("test", te)]:
            P[nm] = (df, *phases(records, df, sd, pop))
        for ds in DATASETS:
            for act in sorted(P["test"][0][P["test"][0].dataset == ds].activity.unique()):
                m = {k: (P[k][0].dataset == ds).to_numpy() & (P[k][0].activity == act).to_numpy() for k in P}
                df, phi, rr, ph, rh = P["fit"]
                if m["fit"].sum() < 20:
                    continue
                p = fit_time(phi[m["fit"]], ph[m["fit"]], rh[m["fit"]])
                shift_sd = float(np.std(P["test"][0][f"shift_k_{sd}"].to_numpy()[m["test"]] / FS)) if sd else 0.0
                params.append({"dataset": ds, "activity": act, "sd_ms": sd, **p, "shift_sd_test_s": shift_sd})
                for nm in ("val", "test"):
                    df, phi, rr, ph, rh = P[nm]
                    k = m[nm]
                    if not k.any():
                        continue
                    b = time_bits(phi[k], ph[k], rh[k], p)
                    per_win.append(pd.DataFrame({"role": nm, "dataset": ds, "activity": act, "sd_ms": sd,
                                                 "subject": df.subject.to_numpy()[k], "t0": df.t0.to_numpy()[k], "phi": phi[k],
                                                 "rr": rr[k], "phi_hat": ph[k], "rr_hat": rh[k], "bits": b}))
    pw = pd.concat(per_win, ignore_index=True)
    par = pd.DataFrame(params)
    own = par[par.sd_ms == 0].set_index(["dataset", "activity"]).sigma
    summ = []
    for (nm, ds, act, sd), g in pw.groupby(["role", "dataset", "activity", "sd_ms"]):
        pr = par[(par.dataset == ds) & (par.activity == act) & (par.sd_ms == sd)].iloc[0]
        sd_tot = float(np.hypot(own[(ds, act)], pr.shift_sd_test_s))
        g = g.assign(theory=np.log2(g.rr / (4.13 * sd_tot)))
        th = g.groupby("subject").theory.mean().mean()
        summ.append({"role": nm, "dataset": ds, "activity": act, "sd_ms": sd, "n_windows": len(g),
                     **people_ci(g, "bits"), "theory": th, "sd_own_ms": 1000 * own[(ds, act)],
                     "sd_shift_ms": 1000 * pr.shift_sd_test_s, "sd_tot_ms": 1000 * sd_tot, "sigma_fit_ms": 1000 * pr.sigma,
                     "mu_fit_ms": 1000 * pr.mu, "pi_fit": pr.pi, "no_prediction": float(np.mean(~np.isfinite(g.phi_hat)))})
    summ = pd.DataFrame(summ)
    pw.to_csv(out / "windows.csv.gz", index=False)
    par.to_csv(out / "params.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    dd = delay_drift(records)
    dd.to_csv(out / "delay_drift.csv", index=False)
    test = summ[summ.role == "test"]
    bits = test.assign(stage=1, condition="B2", target="time", estimator="gauss",
                       note=[f"sigma={s:.1f}ms pi={p:.3f} sd_tot={t:.1f}ms" for s, p, t in zip(test.sigma_fit_ms, test.pi_fit, test.sd_tot_ms)],
                       truth=np.nan)
    bits.reindex(columns=BITS_COLS).to_csv(out / "bits.csv", index=False)
    fig2(test, out / "fig2_time_vs_shift.png")
    cols = ["dataset", "activity", "sd_ms", "n_people", "bits_mean", "ci_lo", "ci_hi", "theory", "sd_own_ms", "sd_tot_ms", "pi_fit"]
    print(test[cols].round(3).to_string(index=False))
    print("\ndelay drift inside records (60 s segments), median / max range ms:",
          dd.groupby("dataset").range_ms.agg(["median", "max"]).round(1).to_dict("index"))
    if out.parent.name == "results":
        merge_bits(out.parent)


if __name__ == "__main__":
    main()
