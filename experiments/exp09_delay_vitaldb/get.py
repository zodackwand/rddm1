# Exp 09, step 1 (login node, needs network and experiments/vitaldb/.venv): download the first N adults of the seeded
# order and every person under 18. Resumable. The adults after the first N are never downloaded here: they are the reserve
# of fresh people for a later final test.
#   python get.py --out ../vitaldb/data --adults 2000      login node: only copies the packed files, little memory and CPU
#   python get.py --out ../vitaldb/data --unpack           CPU job: keeps the two tracks, deletes each packed file
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import vitaldb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vitaldb"))
from download import API, fetch, select  # noqa: E402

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


def get_raw(case, out, raw, retries=3):
    """Copy one packed file to disk in 1 MB pieces, nothing is parsed; complete files only."""
    path = raw / f"{case}.vital"
    if path.exists() or (out / f"{case:04d}.npz").exists():
        return case, "exists"
    part = path.with_suffix(".part")
    for k in range(retries):
        try:
            with urlopen(f"{API}/{vitaldb.dataset.DATASET_VERSION}/{case}.vital", timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                want = r.headers.get("Content-Length")
            if want and part.stat().st_size != int(want):
                raise OSError("incomplete file")
            os.replace(part, path)
            return case, "ok"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(5 * (k + 1))
    return case, err


def unpack_one(args):
    case, out, max_min = args
    src = out / "raw" / f"{case}.vital"
    r = fetch(case, out, max_min, retries=1, src=src)
    if r[1] in ("ok", "exists"):
        src.unlink()                       # the two tracks are saved; the packed file can be downloaded again
    return r


def unpack(out, max_min, workers):
    """In the CPU job: two tracks of every packed file -> NNNN.npz."""
    cases = sorted(int(f.stem) for f in (out / "raw").glob("*.vital"))
    bad = 0
    with ProcessPoolExecutor(workers) as ex, open(out / "download_log.jsonl", "a") as log:
        for case, status, minutes in ex.map(unpack_one, [(c, out, max_min) for c in cases]):
            log.write(json.dumps({"caseid": case, "status": status, "minutes": round(float(minutes), 1)}) + "\n")
            if status not in ("ok", "exists"):
                bad += 1
                print(f"case {case}: {status}", flush=True)
    print(f"unpacked {len(cases) - bad} of {len(cases)} files", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--adults", type=int, default=2000)
    ap.add_argument("--unpack", action="store_true")
    ap.add_argument("--max-children", type=int, default=0, help="code test")
    ap.add_argument("--max-min", type=float, default=0, help="code test: keep the first X minutes")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.unpack:
        return unpack(out, a.max_min, a.workers)
    p = plan(select(out, 0, SEED, False), a.adults)
    if a.max_children:
        p = pd.concat([p[p.split != "child"], p[p.split == "child"].head(a.max_children)])
    p.to_csv(out / "exp09_cases.csv", index=False)
    print(f"{len(p)} cases: {p.split.value_counts().to_dict()}", flush=True)
    raw = out / "raw"; raw.mkdir(exist_ok=True)
    bad = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(get_raw, int(c), out, raw) for c in p.caseid]
        for i, f in enumerate(as_completed(futs), 1):
            case, status = f.result()
            bad += status not in ("ok", "exists")
            if status not in ("ok", "exists") or i % 25 == 0:
                print(f"[{i}/{len(p)}] case {case}: {status}", flush=True)
    print(f"finished, {bad} cases failed; run again to retry them")


if __name__ == "__main__":
    main()
