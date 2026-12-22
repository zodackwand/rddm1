# Builds the evaluation windows of Exp 06 from the "all" arrays of preprocess_external.py, without randomness:
# from every subject at most --per-subject windows (8 s; twice as many 4 s), evenly spaced over the whole recording.
# All subjects are kept (zero-shot on everyone); test subjects are told apart later by subj_ext_*.npy and splits.json.
# Writes datasets/<name>/{ecg,ppg,roi,subj}_ext_{4,8}sec.npy and the chosen indices into the experiment folder.
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ["ecg", "ppg", "roi", "subj"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="datasets folder")
    parser.add_argument("--datasets", nargs="*", default=["WildPPG", "PTT-PPG"])
    parser.add_argument("--per-subject", type=int, default=750, help="8 s windows per subject; 4 s get twice as many")
    parser.add_argument("--out", required=True, help="json with the chosen indices")
    args = parser.parse_args()

    chosen = {}
    for name in args.datasets:
        folder = Path(args.root) / name
        chosen[name] = {}
        for seconds, cap in [(4, 2 * args.per_subject), (8, args.per_subject)]:
            subj = np.load(folder / f"subj_all_{seconds}sec.npy")
            idx = []
            for s in sorted(set(subj.tolist())):
                rows = np.flatnonzero(subj == s)
                if len(rows) > cap:
                    rows = rows[np.linspace(0, len(rows) - 1, cap).round().astype(int)]
                idx.append(rows)
            idx = np.concatenate(idx)
            for key in KEYS:
                data = np.load(folder / f"{key}_all_{seconds}sec.npy", mmap_mode="r")
                np.save(folder / f"{key}_ext_{seconds}sec.npy", np.asarray(data[idx]))
            chosen[name][f"{seconds}s"] = idx.tolist()
            print(f"{name} {seconds}s: {len(idx)} of {len(subj)} windows, {len(set(subj.tolist()))} subjects", flush=True)

    with open(args.out, "w") as f:
        json.dump({"per_subject_8s": args.per_subject, "indices_into_all": chosen}, f)


if __name__ == "__main__":
    main()
