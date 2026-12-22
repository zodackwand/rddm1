# Fixes the test subjects of WildPPG and PTT-PPG once, before any model is evaluated; the output splits.json is committed.
# PTT-PPG: 7 of 22, stratified by sex (proportional) and by age inside each sex.
# WildPPG: 5 of 16, no sex or age per participant is published; exactly one of the three participants whose ECG the
# authors call noisy (fex, kjd, p5d) goes to test, the other four are drawn from the remaining 13.
# Run: python make_split.py --ptt-raw datasets/PTT-PPG/raw  (only the s*_sit.hea headers are read)
import argparse
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

SEED = 31
PTT_TEST = 7
WILDPPG_IDS = ["an0", "e61", "fex", "k2s", "kjd", "l38", "n31", "ngh",
               "p5d", "p9p", "qm9", "ssx", "trh", "tz8", "u7y", "w4p"]
WILDPPG_NOISY = ["fex", "kjd", "p5d"]  # "ECG recordings of this participant are noisy" in their notes
WILDPPG_TEST = 5


def stratified(ids_by_age, k, rng):
    # Split the age-sorted list into k consecutive bins and draw one subject from each
    return [str(rng.choice(b)) for b in np.array_split(np.array(ids_by_age), k)] if k else []


def ptt_split(raw, rng):
    people = {}
    for header in sorted(glob.glob(str(Path(raw) / "s*_sit.hea"))):
        text = open(header).read()
        subject = os.path.basename(header).split("_")[0]
        people[subject] = {"gender": re.search(r"<gender>: (\w+)", text).group(1),
                           "age": int(re.search(r"<age>: (\d+)", text).group(1))}
    assert len(people) == 22, f"found {len(people)} subjects"
    by_sex = {g: sorted([s for s in people if people[s]["gender"] == g], key=lambda s: (people[s]["age"], int(s[1:])))
              for g in sorted({p["gender"] for p in people.values()})}
    counts = {g: round(PTT_TEST * len(ids) / len(people)) for g, ids in by_sex.items()}
    assert sum(counts.values()) == PTT_TEST, counts
    test = sorted(sum((stratified(by_sex[g], counts[g], rng) for g in by_sex), []), key=lambda s: int(s[1:]))
    train = sorted(set(people) - set(test), key=lambda s: int(s[1:]))
    return {"test": test, "train": train, "test_per_sex": counts, "meta": people}


def wildppg_split(rng):
    noisy = [str(rng.choice(WILDPPG_NOISY))]
    clean = [s for s in WILDPPG_IDS if s not in WILDPPG_NOISY]
    test = sorted(noisy + [str(s) for s in rng.choice(clean, WILDPPG_TEST - 1, replace=False)])
    return {"test": test, "train": sorted(set(WILDPPG_IDS) - set(test)), "noisy_ecg": WILDPPG_NOISY}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptt-raw", required=True)
    parser.add_argument("--out", default=str(Path(__file__).parent / "splits.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    splits = {"seed": SEED, "PTT-PPG": ptt_split(args.ptt_raw, rng), "WildPPG": wildppg_split(rng)}
    with open(args.out, "w") as f:
        json.dump(splits, f, indent=2)
    for name in ["PTT-PPG", "WildPPG"]:
        print(name, "test:", splits[name]["test"])


if __name__ == "__main__":
    main()
