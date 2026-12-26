# Exp 09, stages 0 and 1 (laptop or cluster, seconds): where CapnoBase's spread may come from, and the ceiling.
#   python stage01.py --results results
# Test people are not in blocks.csv.
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 5000
AGE_MS, NOT_AGE_MS = 60, 30          # stage 0
CEILING_MS = 15                      # stage 1


def stage0(b, rng=None):
    """Children minus adults, difference of the medians over people of the case delay, 95% bootstrap CI."""
    rng = rng or np.random.default_rng(31)
    p = b.groupby(["caseid", "split"]).agg(d=("delay_ms", "median"), age=("age", "first"), rr=("rr_ms", "median")).reset_index()
    ch, ad = p[p.split == "child"], p[p.split != "child"]
    boot = lambda x: np.median(x.d.to_numpy()[rng.integers(0, len(x), (N_BOOT, len(x)))], axis=1)
    if len(ch) < 10 or len(ad) < 10:
        return {"children": len(ch), "adults": len(ad), "verdict": "too few people"}, p
    lo, hi = np.percentile(boot(ch) - boot(ad), [2.5, 97.5])
    v = "age" if lo >= AGE_MS or hi <= -AGE_MS else "not age (the device is left)" if -NOT_AGE_MS <= lo and hi <= NOT_AGE_MS else "undecided"
    return {"children": len(ch), "adults": len(ad), "diff_ms": ch.d.median() - ad.d.median(), "lo": lo, "hi": hi, "verdict": v}, p


def rsd(x):
    """SD from the quartiles: a few cases matched to a wrong beat must not set the ceiling."""
    return float(np.subtract(*np.percentile(x, [75, 25])) / 1.349)


def stage1(b, rng=None):
    """SD of the delay of a random minute of a random adult, split into measurement error, within and between people."""
    rng = rng or np.random.default_rng(31)
    a = b[b.split.isin(["train", "val"])]
    g = {c: x[["delay_ms", "odd_ms", "even_ms"]].to_numpy() for c, x in a.groupby("caseid")}
    ids = [c for c, x in g.items() if len(x) >= 2]

    def parts(ids):
        # the median of all beats has about half the variance of the median of half the beats: var(odd - even) / 4
        noise = rsd(np.concatenate([g[c][:, 1] - g[c][:, 2] for c in ids])) / 2
        pick = np.array([g[c][rng.integers(len(g[c])), 0] for c in ids])
        pairs = np.array([np.subtract(*g[c][rng.choice(len(g[c]), 2, replace=False), 0]) for c in ids])
        total, wn = rsd(pick), rsd(pairs) / np.sqrt(2)
        root = lambda v: float(np.sqrt(max(v, 0)))
        return total, noise, root(wn ** 2 - noise ** 2), root(total ** 2 - wn ** 2), root(total ** 2 - noise ** 2)
    est = np.mean([parts(ids) for _ in range(20)], axis=0)
    bs = np.array([parts([ids[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(300)])
    names = ["total", "measurement error", "within a person", "between people", "real (within + between)"]
    t = pd.DataFrame({"part": names, "sd_ms": est, "lo": np.percentile(bs, 2.5, axis=0), "hi": np.percentile(bs, 97.5, axis=0)})
    return {"people": len(ids), "real_ms": est[4], "verdict": "go on to stage 2" if est[4] >= CEILING_MS else "nothing to predict: idea A is closed"}, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent / "results"))
    a = ap.parse_args()
    b = pd.read_csv(Path(a.results) / "blocks.csv")
    r0, p = stage0(b)
    print("== stage 0: children - adults, ms\n", {k: round(v, 1) if isinstance(v, float) else v for k, v in r0.items()})
    p["group"] = pd.cut(p.age, [0, 3, 9, 13, 18, 40, 60, 75, 120], right=False).astype(str)
    print(p.groupby("group").agg(people=("d", "size"), median_ms=("d", "median"), sd_ms=("d", "std"), hr=("rr", lambda x: 60000 / x.median())).round(0).to_string())
    print("children with a heart rate above 100 (the matched beat is less certain):", int(((p.split == "child") & (p.rr < 600)).sum()))
    r1, t = stage1(b)
    print("\n== stage 1: spread of the delay in adults\n", {k: round(v, 1) if isinstance(v, float) else v for k, v in r1.items()})
    print(t.round(1).to_string(index=False))
    t.to_csv(Path(a.results) / "stage1.csv", index=False)


if __name__ == "__main__":
    main()
