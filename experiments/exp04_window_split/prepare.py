# Exp 04: a split by windows instead of by people, written as a separate data folder in the layout of datasets/.
# Every recording is cut into 8 s blocks (4 s windows start at multiples of 4 s, 8 s windows at multiples of 8 s,
# so a block holds exactly two 4 s windows and one 8 s window). 20% of the blocks of every person go to test,
# the rest to train. A train window never overlaps a test block.
import argparse
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from data import DATASETS, ROOT
from preprocess import FS, LOADERS, SEED, TEST_FRACTION, WINDOW_SECONDS, process_subject

BLOCK = 8 * FS


def test_blocks(name, subject, starts):
    # starts: first sample of every kept 4 s and 8 s window of one person
    blocks = np.unique(np.concatenate([np.asarray(v) for v in starts.values()]) // BLOCK)
    rng = np.random.default_rng([SEED, zlib.crc32(f"{name}/{subject}".encode())])
    n_test = round(len(blocks) * TEST_FRACTION)
    return set(rng.choice(blocks, size=n_test, replace=False).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT), help="raw data lives in <root>/<dataset>/raw")
    parser.add_argument("--out", default=str(Path(__file__).parent / "data"))
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    root, out_root = Path(args.root), Path(args.out)

    for name in args.datasets:
        subjects = LOADERS[name][0](root)
        print(f"=== {name}: {len(subjects)} subjects", flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(process_subject, [(name, s, a) for s, a in subjects]))
        parts = {(part, sec): [] for part in ("train", "test") for sec in WINDOW_SECONDS}
        counts = {}
        for r in results:
            if r["error"]:
                print(f"  skipped {r['subject']}: {r['error']}", flush=True)
            if not r["windows"]:
                continue
            chosen = test_blocks(name, r["subject"], r["starts"])
            counts[r["subject"]] = {}
            for sec in WINDOW_SECONDS:
                if sec not in r["windows"]:
                    continue
                is_test = np.array([start // BLOCK in chosen for start in r["starts"][sec]])
                parts[("test", sec)].append(r["windows"][sec][is_test])
                parts[("train", sec)].append(r["windows"][sec][~is_test])
                counts[r["subject"]][sec] = [int((~is_test).sum()), int(is_test.sum())]
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for (part, sec), arrays in parts.items():
            data = np.concatenate(arrays)  # (windows, [ecg, ppg, roi], length)
            for i, key in enumerate(["ecg", "ppg", "roi"]):
                np.save(out_dir / f"{key}_{part}_{sec}sec.npy", data[:, i])
            print(f"  {part} {sec}s: {len(data)} windows", flush=True)
        with open(out_dir / "split.json", "w") as f:
            json.dump({"seed": SEED, "test_fraction": TEST_FRACTION, "windows per person [train, test]": counts}, f, indent=1)


if __name__ == "__main__":
    main()
