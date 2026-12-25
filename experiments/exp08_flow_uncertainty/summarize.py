# Exp 08 on the laptop: tables from results/ (no raw data needed).
#   python summarize.py --results ~/research/theoretical_signals/local_results/exp08
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ["f1_50ms", "f1_150ms", "hr_err", "pearson", "rmse", "qrs_amp_ratio", "qrs_width_ratio"]
N_BOOT = 2000


def person_table(df, test, keys):
    """Mean over windows per person, then mean over people (and seeds) with a bootstrap CI over people."""
    d = df.merge(test[["window", "subject", "dataset", "activity"]], on="window")
    per = d.groupby(keys + ["seed", "subject"])[METRICS].mean().groupby(keys + ["subject"]).mean().reset_index()
    rng = np.random.default_rng(31)
    rows = []
    for k, g in per.groupby(keys):
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row["people"] = len(g)
        for m in METRICS:
            v = g[m].dropna().to_numpy()
            row[m] = v.mean() if len(v) else np.nan
            if len(v) > 1:
                bs = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(1)
                row[m + "_lo"], row[m + "_hi"] = np.percentile(bs, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--work", help="test_windows.csv; default: results/test_windows.csv")
    a = ap.parse_args()
    res = Path(a.results)
    test = pd.read_csv(Path(a.work or res) / "test_windows.csv")
    runs = sorted(glob.glob(str(res / "runs/*/windows.csv.gz")))
    df = pd.concat([pd.read_csv(res / "baselines/windows.csv.gz")] + [pd.read_csv(f) for f in runs], ignore_index=True)
    df["label"] = df.model + np.where(df.steps > 0, "_" + df.steps.astype(str), "")
    pd.set_option("display.width", 250)

    tab = person_table(df, test, ["sd", "label"])
    tab.to_csv(res / "summary.csv", index=False)
    seeds = df.groupby(["sd", "label"]).seed.nunique().rename("seeds").reset_index()
    tab = tab.merge(seeds, on=["sd", "label"])
    order = ["B2", "B3", "B4", "reg"] + [f"fm_{s}" for s in (1, 2, 5, 10, 25)] + ["mf_1", "mf_2", "mfi_1", "mfi_2", "ae"]
    tab["o"] = tab.label.map(lambda l: next((i for i, o in enumerate(order) if l == o or l.startswith(o.split("_")[0] + "_v2")), 99))
    for sd, g in tab.sort_values("o").groupby("sd"):
        print(f"\n== shift SD {sd} ms")
        print(g.set_index("label")[["people", "seeds"] + METRICS].round(3).to_string())

    per_ds = person_table(df, test, ["sd", "label", "dataset"])
    per_ds.to_csv(res / "summary_by_dataset.csv", index=False)
    per_act = person_table(df, test, ["sd", "label", "activity"])
    per_act.to_csv(res / "summary_by_activity.csv", index=False)

    # Condition for the full grid (PREREG.md): not worse than B2 on F1 and r, paired by person, 95% CI
    d = df.merge(test[["window", "subject"]], on="window")
    per = d.groupby(["sd", "label", "seed", "subject"])[["f1_50ms", "pearson"]].mean().groupby(["sd", "label", "subject"]).mean()
    rng = np.random.default_rng(31)
    pair_rows = []
    for (sd, label), g in per.groupby(level=[0, 1]):
        if label.startswith("B"):
            continue
        b2 = per.loc[(sd, "B2")]
        g = g.droplevel([0, 1])
        for m in ["f1_50ms", "pearson"]:
            diff = (g[m] - b2[m].reindex(g.index)).dropna().to_numpy()
            bs = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            # As written in PREREG.md this reduces to mean >= 0 (lo > 0 implies it); both columns kept until a margin is set
            pair_rows.append({"sd": sd, "label": label, "metric": m, "minus_B2": diff.mean(), "lo": lo, "hi": hi,
                              "mean_ge_0": diff.mean() >= 0, "superior": lo > 0, "non_inferior_0.05": lo > -0.05})
    pair = pd.DataFrame(pair_rows)
    pair.to_csv(res / "paired_vs_B2.csv", index=False)
    print("\n== model minus B2, paired by person (95% CI)")
    print(pair.round(3).to_string(index=False))

    # Stop rule: at SD 0 flow far below regression on F1 -> look for a bug first
    s0 = tab[tab.sd == 0].set_index("label")
    if "reg" in s0.index:
        for l in [x for x in s0.index if x.startswith("fm_") or x.startswith("mf_")]:
            gap = s0.loc["reg", "f1_50ms"] - s0.loc[l, "f1_50ms"]
            if gap > 0.1:
                print(f"STOP RULE: at SD 0 {l} F1@50 is {gap:.2f} below regression")

    # R-time spread over 20 samples vs the known spread sqrt(injected^2 + own spread at SD 0)
    sp = []
    for f in glob.glob(str(res / "runs/*/spread.csv.gz")):
        meta = json.load(open(Path(f).parent / "meta.json"))
        d = pd.read_csv(f)
        d["model"], d["sd"], d["seed"] = meta["model"] + meta.get("variant", ""), meta["sd"], meta["seed"]
        sp.append(d)
    if sp:
        sp = pd.concat(sp)
        g = sp.groupby(["model", "steps", "sd"]).agg(sd_ms=("sd_ms", "median"), bias_ms=("bias_ms", "median"),
                                                     found=("found", "mean"), beats=("sd_ms", "size")).reset_index()
        own0 = g[g.sd == 0].set_index(["model", "steps"]).sd_ms
        g["expected_ms"] = [np.sqrt(r.sd ** 2 + own0.get((r.model, r.steps), np.nan) ** 2) for r in g.itertuples()]
        g.to_csv(res / "spread_summary.csv", index=False)
        print("\n== R-time SD over 20 samples (median over beats), ms")
        print(g.round(1).to_string(index=False))

    cur = []
    for f in glob.glob(str(res / "runs/*/meta.json")):
        m = json.load(open(f))
        for c in m.get("curvature") or []:
            cur.append({"model": m["model"], "sd": m["sd"], "seed": m["seed"], **c})
        print(f"{m['name']}: final loss {m['final_loss']:.4f}, train {m['train_s'] / 60:.0f} min, eval {m['eval_s'] / 60:.0f} min")
    if cur:
        cur = pd.DataFrame(cur).groupby(["sd", "steps"])[["straightness_mean"]].mean().reset_index()
        cur.to_csv(res / "curvature.csv", index=False)
        print("\n== flow path straightness (0 = straight)\n", cur.round(4).to_string(index=False))

    # No-training analysis (eval_extra.py): medoid, spread vs real error per person, train vs test people
    if (res / "extra/windows.csv.gz").exists():
        ew = pd.read_csv(res / "extra/windows.csv.gz")
        t = ew.groupby(["sd", "part", "kind", "subject"])[["f1_50ms", "pearson", "qrs_amp_ratio"]].mean() \
              .groupby(["sd", "part", "kind"]).mean()
        print("\n== extra: sample vs medoid vs regression vs B2 (mean over people)")
        print(t.round(3).to_string())
        eb = pd.read_csv(res / "extra/beats.csv.gz")
        pp = eb.groupby(["sd", "part", "gen", "subject"]).agg(spread=("spread_ms", "median"), rms_err=("rms_err_ms", "median"),
                                                              bias=("bias_ms", "median"), found=("found", "mean")).reset_index()
        pp["ratio"] = pp.spread / pp.rms_err
        pp.to_csv(res / "extra/spread_vs_error_by_person.csv", index=False)
        print("\n== extra: spread of 20 samples vs their real R-time error, per person (median over people)")
        print(pp.groupby(["sd", "part", "gen"])[["spread", "rms_err", "bias", "ratio", "found"]].median().round(2).to_string())
    toy = sorted(glob.glob(str(res / "toy/toy_results_*.csv")))
    if toy:
        print("\n== toy: one pulse (ideal height 1, ideal spread = SIGMA)")
        print(pd.concat([pd.read_csv(f) for f in toy]).drop_duplicates(["model", "steps"]).round(3).to_string(index=False))

    # Loss curves and examples
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
    for f in sorted(glob.glob(str(res / "runs/*/loss.csv"))):
        name = Path(f).parent.name
        l = pd.read_csv(f)
        ax[["reg", "fm", "mf"].index(name.split("_")[0]) if name.split("_")[0] in ("reg", "fm", "mf") else 0].plot(
            l.iter, l.loss.rolling(5, min_periods=1).mean(), label=name)
    for x, t in zip(ax, ["regression (MSE)", "flow matching", "MeanFlow (weighted)"]):
        x.set_title(t); x.set_xlabel("iteration"); x.set_yscale("log"); x.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(res / "fig_loss.png", dpi=110); plt.close(fig)

    for sd in sorted(df.sd.unique()):
        ex = {Path(f).parent.name: np.load(f) for f in glob.glob(str(res / f"runs/*_sd{sd}_s0/examples.npz"))}
        if not ex:
            continue
        first = next(iter(ex.values()))
        fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
        t = np.arange(first["truth"].shape[1]) / 128
        for i in range(4):
            ax[i].plot(t, first["truth"][i], "k", lw=1.5, label="ECG")
            ax[i].plot(t, first["cond"][i] * 0.5 - 3, color="0.6", lw=1, label="PPG (shifted)")
            for name, e in ex.items():
                key = {"reg": "y_steps0", "fm": "y_steps25", "mf": "y_steps1"}.get(name.split("_")[0])
                if key in e.files:
                    ax[i].plot(t, e[key][i], lw=1, label=f"{name.split('_')[0]} {key[2:]}")
        ax[0].legend(fontsize=7, ncol=5); ax[-1].set_xlabel("s")
        fig.suptitle(f"test windows, shift SD {sd} ms"); fig.tight_layout()
        fig.savefig(res / f"fig_examples_sd{sd}.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
