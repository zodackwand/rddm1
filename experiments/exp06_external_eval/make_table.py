# Metrics of Exp 06 from the saved generations, for the test subjects and for all subjects, plus per subject,
# and one table against the numbers of the paper (Tables 2 and 3) and the authors' weights on our test of their datasets.
# Same metric code as evaluate.py (copied from the authors' metrics.py). FD follows their scheme (batches of 512,
# shuffled with a fixed seed, mean over batches); the shuffle is numpy's, so FD of "all" can differ slightly from
# metrics.json of evaluate.py.
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluate import calculate_fd, ecg_bpm  # noqa: E402

# Section 5 of the paper, RDDM (Ours), T = 10
PAPER = {
    "WESAD": {"rmse": 0.21, "fd": 3.93, "mae_hr": 1.40},
    "DALIA": {"rmse": 0.25, "fd": 5.84, "mae_hr": 4.49},
    "CAPNO": {"rmse": 0.19, "fd": 2.94},
    "BIDMC": {"rmse": 0.24, "fd": 6.72},
    "MIMIC-AFib": {"rmse": 0.22, "fd": 6.71},
}
EXTERNAL = ["WildPPG", "PTT-PPG"]


def fd_batched(real, fake, seed, batch=512):
    order = np.random.default_rng(seed).permutation(len(real))
    return float(np.mean([calculate_fd(real[b], fake[b]) for b in np.array_split(order, max(1, round(len(order) / batch)))]))


def group_metrics(r4, f4, hr_real, hr_fake, seed):
    keep = hr_fake != -1
    return {"rmse": float(np.sqrt(np.mean((f4 - r4) ** 2))), "fd": fd_batched(r4, f4, seed),
            "mae_hr": float(np.mean(np.abs(hr_real[keep] - hr_fake[keep]))), "hr_found": float(keep.mean()),
            "windows_4s": int(len(r4)), "windows_8s": int(len(hr_real))}


def fmt(x, digits):
    return "—" if x is None else f"{x:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", required=True, help="output folder of evaluate.py --part ext")
    parser.add_argument("--root", required=True, help="datasets folder")
    parser.add_argument("--splits", required=True)
    parser.add_argument("--authors-test", help="metrics.json of the authors' weights on our test of their datasets")
    parser.add_argument("--out", required=True, help="folder for metrics.json and table.md")
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()
    splits = json.load(open(args.splits))
    out = Path(args.out)

    results = {}
    for name in EXTERNAL:
        d4, d8 = (np.load(Path(args.eval) / f"{name}_{s}sec.npz") for s in [4, 8])
        s4 = np.load(Path(args.root) / name / "subj_ext_4sec.npy")[d4["index"]]
        s8 = np.load(Path(args.root) / name / "subj_ext_8sec.npy")[d8["index"]]
        r4, f4 = d4["real"].astype(np.float64), d4["fake"].astype(np.float64)
        print(f"{name}: heart rate of {len(s8)} windows", flush=True)
        hr_real = np.array([ecg_bpm(x, clean=False) for x in d8["real"].astype(np.float64)])
        hr_fake = np.array([ecg_bpm(x, clean=True) for x in d8["fake"].astype(np.float64)])

        test = set(splits[name]["test"])
        groups = {"test": (np.isin(s4, list(test)), np.isin(s8, list(test))),
                  "all": (np.ones(len(s4), bool), np.ones(len(s8), bool))}
        results[name] = {g: group_metrics(r4[m4], f4[m4], hr_real[m8], hr_fake[m8], args.seed) for g, (m4, m8) in groups.items()}
        results[name]["test"]["subjects"] = len(test)
        results[name]["all"]["subjects"] = len(set(s8.tolist()))

        per_subject = {}
        for s in sorted(set(s8.tolist())):
            m4, m8 = s4 == s, s8 == s
            keep = m8 & (hr_fake != -1)
            per_subject[s] = {"test": s in test, "rmse": float(np.sqrt(np.mean((f4[m4] - r4[m4]) ** 2))),
                              "mae_hr": float(np.mean(np.abs(hr_real[keep] - hr_fake[keep]))) if keep.any() else None,
                              "hr_found": float(keep.sum() / m8.sum()), "real_hr_median": float(np.median(hr_real[m8 & (hr_real != -1)]))}
        results[name]["per_subject"] = per_subject
        for g in ["test", "all"]:
            maes = [v["mae_hr"] for v in per_subject.values() if v["mae_hr"] is not None and (g == "all" or v["test"])]
            results[name][g]["mae_hr_subjects_mean"], results[name][g]["mae_hr_subjects_sd"] = float(np.mean(maes)), float(np.std(maes, ddof=1))
        print(name, {g: results[name][g] for g in ["test", "all"]}, flush=True)

    authors = json.load(open(args.authors_test)) if args.authors_test and Path(args.authors_test).exists() else {}
    lines = ["| Датасет | Что | Людей | RMSE | FD | MAE пульса, bpm | Пульс найден |", "|---|---|---|---|---|---|---|"]
    for name, p in PAPER.items():
        lines.append(f"| {name} | статья | 20% | {fmt(p['rmse'], 2)} | {fmt(p['fd'], 2)} | {fmt(p.get('mae_hr'), 2)} | |")
        if name in authors:
            a = authors[name]
            lines.append(f"| {name} | веса авторов, наш test (Exp 05) | | {fmt(a.get('rmse'), 3)} | {fmt(a.get('fd'), 2)} | "
                         f"{fmt(a.get('mae_hr'), 2)} | {fmt(a.get('hr_found'), 2)} |")
    for name in EXTERNAL:
        for g, label in [("test", "веса авторов, тестовые люди"), ("all", "веса авторов, все люди")]:
            m = results[name][g]
            lines.append(f"| **{name}** | {label} | {m['subjects']} | {m['rmse']:.3f} | {m['fd']:.2f} | "
                         f"{m['mae_hr']:.2f} (по людям {m['mae_hr_subjects_mean']:.1f} ± {m['mae_hr_subjects_sd']:.1f}) | {m['hr_found']:.2f} |")
    lines += ["", "## По людям", "", "| Датасет | Человек | Тест | RMSE | MAE пульса, bpm | Пульс найден | Медиана настоящего пульса |",
              "|---|---|---|---|---|---|---|"]
    for name in EXTERNAL:
        for s, v in results[name]["per_subject"].items():
            lines.append(f"| {name} | {s} | {'да' if v['test'] else ''} | {v['rmse']:.3f} | {fmt(v['mae_hr'], 2)} | "
                         f"{v['hr_found']:.2f} | {v['real_hr_median']:.0f} |")

    table = "\n".join(lines) + "\n"
    (out / "table.md").write_text(table)
    with open(out / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(table)


if __name__ == "__main__":
    main()
