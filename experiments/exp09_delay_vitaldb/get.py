# Exp 09, step 1 (login node, needs network and experiments/vitaldb/.venv): download the first N adults of the seeded
# order and every person under 18. Resumable. The adults after the first N are never downloaded here: they are the reserve
# of fresh people for a later final test.
#   python get.py --out ../vitaldb/data --adults 2000
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vitaldb"))
from download import fetch, select  # noqa: E402

SEED = 31                       # the order of vitaldb/download.py
SPLIT = (("train", 1200), ("val", 300), ("test", 500))


def plan(cases, n_adults=2000, split=SPLIT):
    """First n_adults adults in the given order, split by position, and all children (split `child`)."""
    age = pd.to_numeric(cases.age, errors="coerce")
    ad = cases[age >= 18].head(n_adults).copy()
    names = [s for s, n in split for _ in range(n)]
    ad["split"] = (names + ["extra"] * n_adults)[:len(ad)]
    ch = cases[age < 18].copy()
    ch["split"] = "child"
    out = pd.concat([ad, ch], ignore_index=True)
    assert out.subjectid.is_unique
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--adults", type=int, default=2000)
    ap.add_argument("--max-children", type=int, default=0, help="code test")
    ap.add_argument("--max-min", type=float, default=0, help="code test: keep the first X minutes")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    p = plan(select(out, 0, SEED, False), a.adults)
    if a.max_children:
        p = pd.concat([p[p.split != "child"], p[p.split == "child"].head(a.max_children)])
    p.to_csv(out / "exp09_cases.csv", index=False)
    print(f"{len(p)} cases: {p.split.value_counts().to_dict()}", flush=True)
    bad = 0
    with ThreadPoolExecutor(a.workers) as ex, open(out / "download_log.jsonl", "a") as log:
        futs = [ex.submit(fetch, int(c), out, a.max_min) for c in p.caseid]
        for i, f in enumerate(as_completed(futs), 1):
            case, status, minutes = f.result()
            log.write(json.dumps({"caseid": case, "status": status, "minutes": round(minutes, 1)}) + "\n"); log.flush()
            bad += status not in ("ok", "exists")
            if status not in ("ok", "exists") or i % 25 == 0:
                print(f"[{i}/{len(p)}] case {case}: {status}", flush=True)
    print(f"finished, {bad} cases failed; run again to retry them")


if __name__ == "__main__":
    main()
