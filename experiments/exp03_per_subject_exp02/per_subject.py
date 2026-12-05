# Exp 03: heart-rate error per person for the Exp 02 runs, at the epoch chosen on validation.
# Every WESAD and DALIA person is processed once; every run is evaluated on the same windows.
# Person role per run: test (not trained on), val (held out of train in Exp 02, not trained on), train (trained on).
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from data import ROOT
from diag_common import device_name, generate, hr_stats, rmse
from preprocess import LOADERS, process_subject
from train import load_rddm

EXP02 = REPO / "experiments" / "exp02_validation_early_stop"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", default=["A", "B", "C"], help="Exp 02 run names; missing ones are skipped")
    parser.add_argument("--datasets", nargs="*", default=["WESAD", "DALIA"])
    parser.add_argument("--max-windows", type=int, default=300, help="8 s windows per person, evenly spaced")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    device = device_name()
    models, val_people = {}, {}
    for run in args.runs:
        best = EXP02 / "results" / run / "best.json"
        if not best.exists():
            print(f"run {run}: no best.json, skipped", flush=True)
            continue
        epoch = json.load(open(best))["epoch"]
        models[run] = (load_rddm(str(REPO / "runs" / f"exp02_{run}"), epoch, device), epoch)
        val_people[run] = set(json.load(open(EXP02 / "results" / run / "val_subjects.json")))
        print(f"run {run}: epoch {epoch}", flush=True)
    if not models:
        raise SystemExit("no finished Exp 02 runs")

    root = Path(ROOT)
    results = {}
    for name in args.datasets:
        splits = json.load(open(root / name / "splits.json"))
        listing = dict(LOADERS[name][0](root))
        for part, people in (("test", splits["test"]), ("train", splits["train"])):
            for subject in people:
                out = process_subject((name, subject, listing[subject]))
                if out["error"] or 8 not in out["windows"]:
                    print(f"{name} {subject}: skipped, {out['error']}", flush=True)
                    continue
                windows = out["windows"][8]
                keep = np.linspace(0, len(windows) - 1, min(args.max_windows, len(windows))).astype(int)
                real = windows[keep, 0].astype(np.float64)
                ppg = torch.from_numpy(windows[keep, 1]).float().unsqueeze(1)
                for run, (model, epoch) in models.items():
                    role = "val" if f"{name}/{subject}" in val_people[run] else part
                    fake = generate(model, ppg, device, args.seed)
                    row = hr_stats(real, fake)
                    row["rmse"] = rmse(real, fake)
                    row["windows"] = len(keep)
                    row["epoch"] = epoch
                    results[f"{name}/{subject}/{role}/{run}"] = row
                    print(f"{name} {subject} {role} {run}: mae_hr {row['mae_hr']:.2f} corr {row['hr_corr']:.2f} "
                          f"real hr {row['hr_real_mean']:.0f} fake hr {row['hr_fake_mean']:.0f}", flush=True)
        with open(args.out, "w") as f:  # saved after every dataset
            json.dump(results, f, indent=2)

    print("\nmean heart-rate MAE by dataset, role and run (people with equal weight)")
    groups = {}
    for key, row in results.items():
        name, _, role, run = key.split("/")
        groups.setdefault((name, role, run), []).append(row["mae_hr"])
    for (name, role, run), values in sorted(groups.items()):
        print(f"{name:6s} {role:6s} {run}: {np.mean(values):5.2f} over {len(values)} people")


if __name__ == "__main__":
    main()
