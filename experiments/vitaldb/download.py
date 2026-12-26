# VitalDB: pick cases that have both SNUADC/ECG_II and SNUADC/PLETH (one ADC, one clock, 500 Hz) and save
# only these two tracks, as raw ADC codes (uint16, 65535 = missing; value = code * gain + offset, see *_meta =
# [srate, gain, offset, start s]), one compressed npz per case. Resumable: finished cases are skipped.
#   python download.py --out data --n 1000                one case per person, random order (seed)
#   python download.py --out .smoke --n 8 --max-min 30    small local test (keeps only the first 30 min)
# The open API serves the whole packed .vital file; the vitaldb reader stops after the last wanted track,
# so one case costs about 10-15 MB of traffic and 3-8 MB on disk.
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import vitaldb

API = "https://api.vitaldb.net"
TRACKS = ["SNUADC/ECG_II", "SNUADC/PLETH"]
MISSING = 65535          # uint16 code of a missing sample in the saved files
CLIN = ["caseid", "subjectid", "casestart", "caseend", "anestart", "aneend", "opstart", "opend", "age", "sex",
        "height", "weight", "bmi", "asa", "emop", "department", "optype", "ane_type", "position", "approach"]


def select(out, n, seed, all_cases):
    """Cases with both tracks; by default the first case of every person (subjectid), then a seeded shuffle."""
    trks = pd.read_csv(f"{API}/trks")
    both = set.intersection(*[set(trks.caseid[trks.tname == t]) for t in TRACKS])
    ci = pd.read_csv(f"{API}/cases")
    ci = ci[ci.caseid.isin(both)][CLIN].sort_values("caseid")
    if not all_cases:
        ci = ci.drop_duplicates("subjectid", keep="first")
    ci = ci.sample(frac=1, random_state=seed).reset_index(drop=True)
    ci.to_csv(out / "cases_all.csv", index=False)  # the full ordered list, so a larger --n later extends it
    return ci.head(n) if n else ci


def fetch(caseid, out, max_min, retries=3, src=None):
    """src: a .vital file already on disk; without it the file is streamed from the API."""
    path = out / f"{caseid:04d}.npz"
    if path.exists():
        return caseid, "exists", 0.0
    for k in range(retries):
        try:
            vf = vitaldb.VitalFile(str(src) if src else f"{API}/{vitaldb.dataset.DATASET_VERSION}/{caseid}.vital", TRACKS)
            arrs = {}
            for name in TRACKS:
                tr = vf.trks.get(name)
                if tr is None or not tr.recs:
                    return caseid, f"no {name}", 0.0
                if len(tr.recs) != 1:  # packed files hold one record per track; anything else is not handled
                    return caseid, f"{name}: {len(tr.recs)} records", 0.0
                v = np.asarray(tr.recs[0]["val"], dtype=float)
                if max_min:
                    v = v[: int(max_min * 60 * tr.srate)]
                key = name.split("/")[1].lower()
                fin = np.isfinite(v) & (v != MISSING)  # the WORD format marks missing samples with 65535
                if np.all(v[fin] == np.round(v[fin])) and v[fin].min(initial=0) >= 0 and v[fin].max(initial=0) < MISSING:
                    arrs[key] = np.where(fin, v, MISSING).astype(np.uint16)  # raw ADC codes
                else:
                    arrs[key] = np.where(fin, v, np.nan).astype(np.float32)
                arrs[key + "_meta"] = np.array([tr.srate, tr.gain, tr.offset, tr.recs[0]["dt"] - vf.dtstart])
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrs)
            os.replace(tmp, path)
            return caseid, "ok", len(arrs["ecg_ii"]) / arrs["ecg_ii_meta"][0] / 60
        except Exception as e:  # network errors: wait and retry
            err = f"{type(e).__name__}: {e}"
            time.sleep(5 * (k + 1))
    return caseid, err, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="number of cases (0 = all that qualify)")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--all-cases", action="store_true", help="keep repeat surgeries of the same person")
    ap.add_argument("--max-min", type=float, default=0, help="keep only the first X minutes (0 = whole case)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = select(out, a.n, a.seed, a.all_cases)
    cases.to_csv(out / "cases.csv", index=False)
    print(f"{len(cases)} cases selected -> {out}", flush=True)
    log = open(out / "download_log.jsonl", "a")
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, int(c), out, a.max_min) for c in cases.caseid]
        for f in as_completed(futs):
            caseid, status, minutes = f.result()
            done += 1
            log.write(json.dumps({"caseid": caseid, "status": status, "minutes": round(minutes, 1)}) + "\n")
            log.flush()
            if status not in ("ok", "exists") or done % 25 == 0:
                print(f"[{done}/{len(cases)}] case {caseid}: {status}", flush=True)
    n_ok = len(list(out.glob("[0-9]*.npz")))
    print(f"done: {n_ok} npz files in {out}")


if __name__ == "__main__":
    main()
