# External test sets that the RDDM weights never saw: WildPPG and PTT-PPG.
# Same preprocessing as preprocess.py (resample to 128 Hz, filters, z-score per record, windows, min-max, clean, ROI).
# WildPPG also drops noisy ECG with the rule of its authors: 8 s windows marked bad by wildppg_quality.bad_windows,
# and every 4 s window inside them.
# No split is made here: all subjects are saved as part "all" ({ecg,ppg,roi,subj}_all_{4,8}sec.npy),
# so evaluate.py --part all runs zero-shot on everyone; test subjects are chosen later by subj_*.npy.
import argparse
import glob
import json
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from data import EXTERNAL_DATASETS, ROOT
from preprocess import FILTER_ORDER, FLAT_RANGE, FS, WINDOW_SECONDS, process_window, resample, zscore
from wildppg_quality import WINSIZE, bad_windows, load_wildppg_participant

# Wrist, as WESAD and DALIA (Empatica E4 measures green light); ECG is Lead I from the sternum device
WILDPPG_PPG = ("wrist", "ppg_g")
# Index finger, distal phalanx, infrared: closest to the finger pulse oximeters of BIDMC, CAPNO and MIMIC.
# The PTT-PPG README is contradictory: the channel list says pleth_2 = infrared, the hardware list says pleth_1.
PTT_PPG = "pleth_2"


# Every lister returns (subject_id, [records]); a record is loader args, loaders return (ecg, ecg_fs, ppg, ppg_fs, meta)
def list_wildppg(root):
    files = sorted(glob.glob(str(root / "WildPPG/raw/WildPPG_Part_*.mat")))
    return [(os.path.basename(f)[len("WildPPG_Part_"):-4], [(f,)]) for f in files]


def load_wildppg(path):
    p = load_wildppg_participant(path)
    loc, channel = WILDPPG_PPG
    ecg, ppg = p["sternum"]["ecg"], p[loc][channel]
    # Notes may name sample ranges to exclude ("Index 284544 to 286401", Matlab indexing, end included)
    notes = str(p["notes"])
    excluded = [(int(a) - 1, int(b)) for a, b in re.findall(r"[Ii]ndex (\d+) to (\d+)", notes)]
    meta = {"notes": notes, "excluded": excluded}
    return (np.asarray(ecg["v"], float), float(ecg["fs"]),
            np.asarray(ppg["v"], float), float(ppg["fs"]), meta)


def list_ptt(root):
    folder = root / "PTT-PPG/raw"
    subjects = {}
    for header in sorted(glob.glob(str(folder / "s*_*.hea"))):
        record = os.path.basename(header)[:-4]
        subjects.setdefault(record.split("_")[0], []).append((header,))
    return sorted(subjects.items(), key=lambda kv: int(kv[0][1:]))


def read_wfdb_212(header):
    # Minimal WFDB reader for one .dat in format 212: two 12-bit samples in every 3 bytes, channels interleaved
    with open(header) as f:
        lines = [line.strip() for line in f if line.strip()]
    _, n_channels, fs, n_samples = lines[0].split()[:4]
    n_channels, fs, n_samples = int(n_channels), float(fs), int(n_samples)
    gains, baselines, names = [], [], []
    for line in lines[1:n_channels + 1]:
        parts = line.split()
        assert parts[1] == "212", f"format {parts[1]} not supported"
        gain, baseline = parts[2].split("/")[0].rstrip(")").split("(")
        gains.append(float(gain))
        baselines.append(float(baseline))
        names.append(parts[-1])
    meta = {}
    for line in lines[n_channels + 1:]:
        tokens = line.lstrip("#").split("<")[1:]
        for token in tokens:
            key, value = token.split(">:")
            meta[key.strip()] = value.strip()

    raw = np.fromfile(header[:-4] + ".dat", dtype=np.uint8)
    raw = raw[:len(raw) // 3 * 3].reshape(-1, 3).astype(np.int32)
    first = raw[:, 0] | ((raw[:, 1] & 0x0F) << 8)
    second = raw[:, 2] | ((raw[:, 1] & 0xF0) << 4)
    digital = np.stack([first, second], axis=1).reshape(-1)
    digital = np.where(digital > 2047, digital - 4096, digital)[:n_samples * n_channels]
    digital = digital.reshape(n_samples, n_channels)
    signals = {name: (digital[:, i] - baselines[i]) / gains[i] for i, name in enumerate(names)}
    return signals, fs, meta


def load_ptt(header):
    signals, fs, meta = read_wfdb_212(header)
    return signals["ecg"], fs, signals[PTT_PPG], fs, meta


LOADERS = {
    "WildPPG": (list_wildppg, load_wildppg),
    "PTT-PPG": (list_ptt, load_ptt),
}


def process_record(name, args, out):
    ecg, ecg_fs, ppg, ppg_fs, meta = LOADERS[name][1](*args)
    record = {"meta": meta}
    if np.nanmax(ecg) == np.nanmin(ecg) or np.nanmax(ppg) == np.nanmin(ppg):
        raise ValueError("constant signal")

    bad8 = None
    if name == "WildPPG":
        assert ecg_fs == FS, "the authors' quotient filter assumes 128 Hz"
        bad8 = bad_windows(np.nan_to_num(ecg), int(ecg_fs))  # on the raw ECG, as the authors do
        record["windows_8s"], record["noisy_8s"] = int(len(bad8)), int(bad8.sum())

    ecg, ppg = resample(ecg, ecg_fs), resample(ppg, ppg_fs)
    n = min(len(ecg), len(ppg))
    ecg = sosfiltfilt(butter(FILTER_ORDER, 0.5, "highpass", fs=FS, output="sos"), ecg[:n])
    ppg = sosfiltfilt(butter(FILTER_ORDER, [0.5, 8], "bandpass", fs=FS, output="sos"), ppg[:n])
    ecg, ppg = zscore(ecg), zscore(ppg)
    record["minutes"] = n / FS / 60

    for seconds in WINDOW_SECONDS:
        length = seconds * FS
        for start in range(0, n - length + 1, length):
            if bad8 is not None:
                k = start // (WINSIZE * FS)  # 4 s and 8 s windows both lie inside one 8 s window of the authors
                if k >= len(bad8) or bad8[k]:
                    out["noisy"][seconds] += 1
                    continue
            ecg_w, ppg_w = ecg[start:start + length], ppg[start:start + length]
            if any(start < b and a < start + length for a, b in meta.get("excluded", [])):
                out["excluded"][seconds] += 1
                continue
            if np.ptp(ecg_w) < FLAT_RANGE or np.ptp(ppg_w) < FLAT_RANGE:
                out["dropped"][seconds] += 1
                continue
            try:
                out["windows"][seconds].append(process_window(ecg_w, ppg_w))
            except Exception:
                out["dropped"][seconds] += 1
    return record


def process_subject(job):
    name, subject, records = job
    warnings.filterwarnings("ignore")
    out = {"subject": subject, "windows": {s: [] for s in WINDOW_SECONDS}, "records": {},
           "noisy": {s: 0 for s in WINDOW_SECONDS}, "excluded": {s: 0 for s in WINDOW_SECONDS}, "dropped": {s: 0 for s in WINDOW_SECONDS}, "error": None}
    for args in records:
        record_id = os.path.basename(args[0]).rsplit(".", 1)[0]
        try:
            out["records"][record_id] = process_record(name, args, out)
        except Exception as e:
            out["records"][record_id] = {"error": f"{type(e).__name__}: {e}"}
    out["windows"] = {s: np.asarray(w, dtype="float32") for s, w in out["windows"].items() if w}
    if not out["windows"]:
        out["error"] = "no usable windows"
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--datasets", nargs="*", default=EXTERNAL_DATASETS)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--max-subjects", type=int, default=None, help="use only for a quick test")
    args = parser.parse_args()
    root = Path(args.root)

    for name in args.datasets:
        subjects = LOADERS[name][0](root)[:args.max_subjects]
        print(f"=== {name}: {len(subjects)} subjects", flush=True)
        if not subjects:
            raise RuntimeError(f"{name}: no subjects found in {root / name / 'raw'}")
        jobs = [(name, s, records) for s, records in subjects]
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(process_subject, jobs))

        report = {}
        for r in results:
            report[r["subject"]] = {
                "records": r["records"], "error": r["error"],
                "windows": {s: int(len(w)) for s, w in r["windows"].items()},
                "noisy": r["noisy"], "excluded": r["excluded"], "dropped": r["dropped"],
                "minutes": sum(rec.get("minutes", 0) for rec in r["records"].values()),
            }
            errors = [f"{k}: {v['error']}" for k, v in r["records"].items() if "error" in v]
            for e in errors + ([r["error"]] if r["error"] else []):
                print(f"  {r['subject']}: {e}", flush=True)

        usable = [r for r in results if not r["error"]]
        out_dir = root / name
        for seconds in WINDOW_SECONDS:
            parts = [r for r in usable if seconds in r["windows"]]
            data = np.concatenate([r["windows"][seconds] for r in parts])  # (windows, [ecg, ppg, roi], length)
            subj = np.concatenate([[r["subject"]] * len(r["windows"][seconds]) for r in parts])
            for i, key in enumerate(["ecg", "ppg", "roi"]):
                np.save(out_dir / f"{key}_all_{seconds}sec.npy", data[:, i])
            np.save(out_dir / f"subj_all_{seconds}sec.npy", subj.astype(str))
            noisy = sum(r["noisy"][seconds] for r in results)
            dropped = sum(r["dropped"][seconds] for r in results)
            excluded = sum(r["excluded"][seconds] for r in results)
            print(f"  all {seconds}s: {len(data)} windows ({len(data) * seconds / 3600:.1f} h), "
                  f"{len(parts)} subjects, noisy ECG dropped {noisy}, excluded by notes {excluded}, flat or failed dropped {dropped}", flush=True)

        if name == "WildPPG":
            total = sum(rec.get("windows_8s", 0) for r in results for rec in r["records"].values())
            noisy = sum(rec.get("noisy_8s", 0) for r in results for rec in r["records"].values())
            print(f"  authors' rule: {noisy} of {total} 8 s windows noisy ({100 * noisy / max(total, 1):.1f}%, paper 2.7%)", flush=True)
        with open(out_dir / "preprocess_report.json", "w") as f:
            json.dump({"ppg": WILDPPG_PPG if name == "WildPPG" else PTT_PPG, "subjects": report}, f, indent=2, default=str)


if __name__ == "__main__":
    main()
