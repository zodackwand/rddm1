# Two-step MeanFlow on the toy, 3 fresh seeds: the verdicts of PREREG.md, "Two steps".
#   python toy2.py --results results/toy2
import argparse
from pathlib import Path

import pandas as pd

from common import EXP

SEEDS, MODELS = (1, 2, 3), ("mfp", "mf", "fm")
HEIGHT, SPREAD, TRUE_SPREAD = (0.9, 1.1), (5.4, 6.6), 6.0


def verdicts(d):
    """d: rows of toy_results with a `seed` column. Returns (main verdict, does the plain MSE keep the spread better)."""
    d = d.drop_duplicates(["model", "seed", "steps"])
    two = d[d.steps == 2].set_index(["model", "seed"])
    if any((m, s) not in two.index for m in MODELS for s in SEEDS):
        return "incomplete: runs are missing", None
    ok = two.height_mean.between(*HEIGHT) & two.spread_within_cue.between(*SPREAD)
    n, f = sum(ok["mfp", s] for s in SEEDS), sum(ok["fm", s] for s in SEEDS)
    if n < len(SEEDS):
        v = f"no: MeanFlow passes on {n} of {len(SEEDS)} seeds, stay with the flow at 5 steps"
    elif f:
        v = f"no gain: the flow with 2 steps passes too on {f} seeds"
    else:
        v = "yes: MeanFlow with 2 steps goes to ECG"
    err = (two.spread_within_cue - TRUE_SPREAD).abs()
    return v, all(err["mfp", s] < err["mf", s] for s in SEEDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(EXP / "results/toy2"))
    a = ap.parse_args()
    files = [(s, m, Path(a.results) / f"s{s}/toy_results_{m}.csv") for s in SEEDS for m in MODELS]
    print("missing:", [f"{m} seed {s}" for s, m, f in files if not f.exists()] or "nothing")
    have = [pd.read_csv(f).assign(seed=s) for s, _, f in files if f.exists()]
    if not have:
        return
    d = pd.concat(have, ignore_index=True)
    print(d.pivot_table(index=["model", "steps"], columns="seed", values=["height_mean", "spread_within_cue"]).round(2).to_string())
    v, w = verdicts(d)
    print("VERDICT two steps of MeanFlow (plain MSE):", v)
    print("VERDICT plain MSE keeps the spread better than the adaptive weight:", {None: "incomplete", True: "yes", False: "not on every seed"}[w])


if __name__ == "__main__":
    main()
