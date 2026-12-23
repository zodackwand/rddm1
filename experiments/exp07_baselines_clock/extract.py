# Exp 07, clock check: compact data for the analysis on the laptop (beat times, accelerometer envelopes, tap snippets).
# Reads the synchronised DaLiA S*.pkl (not the raw E4 / RespiBAN files) and the PTT-PPG WFDB records.
#   python extract.py --subjects S1 S2 S3 --out <dir>      DaLiA subjects (S4-S15 later, after the tracker is frozen)
#   python extract.py --ptt --out <dir>                    all PTT-PPG records
import argparse
import json
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07 import TOLS, WIN, bp, f1, ppg_upstrokes, r_peaks, read_atr, read_wfdb_212, DALIA_ACTIVITY, PTT_PPG  # noqa: E402

ENV_FS = 10      # Hz, accelerometer envelopes
TAP_SPAN = 300   # s, start and end of the record kept at a higher rate for the double tap
TAP_FS = 100     # Hz, chest accelerometer for the tap snippets (wrist stays at its 32 Hz)


def envelope(acc, fs):
    # |a| -> remove gravity and slow posture (high-pass 0.3 Hz) -> rectify -> low-pass 1 Hz -> 10 Hz
    mag = np.linalg.norm(acc, axis=1)
    x = np.abs(sosfiltfilt(butter(2, 0.3, "highpass", fs=fs, output="sos"), mag))
    x = sosfiltfilt(butter(2, 1.0, "lowpass", fs=fs, output="sos"), x)
    return resample_poly(x, ENV_FS, int(fs)) if float(fs).is_integer() else None


def jerk_mag(acc, fs, out_fs):
    mag = np.linalg.norm(acc, axis=1)
    mag = sosfiltfilt(butter(2, 1.0, "highpass", fs=fs, output="sos"), mag)
    return resample_poly(mag, out_fs, int(fs)) if out_fs != fs else mag


def dalia(job):
    path, out = job
    warnings.filterwarnings("ignore")
    s = os.path.basename(path)[:-4]
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    ecg = d["signal"]["chest"]["ECG"][:, 0].astype(float)
    acc_c = d["signal"]["chest"]["ACC"].astype(float)
    bvp = d["signal"]["wrist"]["BVP"][:, 0].astype(float)
    acc_w = d["signal"]["wrist"]["ACC"].astype(float)
    durations = {"bvp_64": len(bvp) / 64, "acc_wrist_32": len(acc_w) / 32,
                 "ecg_700": len(ecg) / 700, "acc_chest_700": len(acc_c) / 700}
    dur = min(durations.values())

    ref = np.asarray(d["rpeaks"]).ravel() / 700.0
    ours = r_peaks(bp(ecg, 700, 0.5), 700)
    agree = {}
    for tol in TOLS:
        vals = [f1(ours[(ours >= t) & (ours < t + WIN)], ref[(ref >= t) & (ref < t + WIN)], tol)
                for t in range(0, int(dur) - WIN, WIN)]
        agree[f"f1_{int(tol * 1000)}ms"] = float(np.mean(vals))
    ppg_f = bp(bvp, 64, 0.5, 8)
    a4 = np.asarray(d["activity"]).ravel().astype(int)

    n_tap_c, n_tap_w = TAP_SPAN * TAP_FS, TAP_SPAN * 32
    jc, jw = jerk_mag(acc_c, 700, TAP_FS), jerk_mag(acc_w, 32, 32)
    np.savez_compressed(
        out / f"DaLiA_{s}.npz", r=ref[ref < dur], ours=ours, ppg_pos=ppg_upstrokes(ppg_f, 64), ppg_neg=ppg_upstrokes(-ppg_f, 64),
        dur=dur, activity_1hz=np.array([DALIA_ACTIVITY.get(v, str(v)) for v in a4[::4]]),
        env_chest=envelope(acc_c, 700), env_wrist=envelope(acc_w, 32),
        tap_chest_start=jc[:n_tap_c], tap_chest_end=jc[-n_tap_c:], tap_wrist_start=jw[:n_tap_w], tap_wrist_end=jw[-n_tap_w:],
        tap_chest_end_t0=(len(jc) - n_tap_c) / TAP_FS, tap_wrist_end_t0=(len(jw) - n_tap_w) / 32)
    return s, {"file": path, "durations_s": durations, "r_ours_vs_pkl": agree, "r_pkl": int(len(ref)), "r_ours": int(len(ours))}


def ptt(job):
    header, out = job
    warnings.filterwarnings("ignore")
    rec = os.path.basename(header)[:-4]
    sig, fs, meta = read_wfdb_212(header)
    ref = np.array([t for t, a in read_atr(header[:-4] + ".atr") if a == 1]) / fs
    ppg_f = bp(sig[PTT_PPG], fs, 0.5, 8)
    dur = len(sig["ecg"]) / fs
    np.savez_compressed(out / f"PTT_{rec}.npz", r=ref, ppg_pos=ppg_upstrokes(ppg_f, fs), ppg_neg=ppg_upstrokes(-ppg_f, fs),
                        dur=dur, activity=rec.split("_")[1])
    return rec, {"dur_s": dur, "r": int(len(ref))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--subjects", nargs="*", default=[])
    parser.add_argument("--ptt", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    jobs_d = [(str(root / f"DALIA/raw/PPG_FieldStudy/{s}/{s}.pkl"), out) for s in args.subjects]
    jobs_p = [(h, out) for h in sorted(map(str, (root / "PTT-PPG/raw").glob("s*_*.hea")))] if args.ptt else []
    info = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, i in list(pool.map(dalia, jobs_d)) + list(pool.map(ptt, jobs_p)):
            info[name] = i
            print(name, json.dumps(i), flush=True)
    path = out / "extract_info.json"
    old = json.load(open(path)) if path.exists() else {}
    with open(path, "w") as f:
        json.dump(old | info, f, indent=2)


if __name__ == "__main__":
    main()
