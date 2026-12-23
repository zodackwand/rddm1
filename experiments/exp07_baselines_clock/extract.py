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
LOCK = 3.0       # s, R-locked averages span -LOCK..+LOCK
LOCK_SEG = 600   # s, R-locked averages are kept per 10 min segment (the clock moves), rest beats only
WESAD_LABEL = {0: "transient", 1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
REST = {"sitting", "working", "baseline", "meditation"}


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


def r_locked(x, fs, r, keep):
    """Mean of x around the R-peaks in `keep`, -LOCK..+LOCK s, per LOCK_SEG segment: dict segment start -> (n, mean)."""
    half = int(LOCK * fs)
    out = {}
    for s0 in np.arange(0, r.max() if len(r) else 0, LOCK_SEG):
        sel = r[(r >= s0) & (r < s0 + LOCK_SEG) & keep(r)]
        segs = [x[int(t * fs) - half:int(t * fs) + half] for t in sel if int(t * fs) - half >= 0 and int(t * fs) + half <= len(x)]
        if len(segs) >= 30:
            out[int(s0)] = (len(segs), np.mean(segs, axis=0).astype(np.float32))
    return out


def dalia(job):
    path, out = job[:2]
    dataset = job[2] if len(job) > 2 else "DaLiA"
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

    ours = r_peaks(bp(ecg, 700, 0.5), 700)
    ref = np.asarray(d["rpeaks"]).ravel() / 700.0 if "rpeaks" in d else ours  # WESAD has no R-peaks: ours
    agree = {}
    for tol in TOLS:
        vals = [f1(ours[(ours >= t) & (ours < t + WIN)], ref[(ref >= t) & (ref < t + WIN)], tol)
                for t in range(0, int(dur) - WIN, WIN)]
        agree[f"f1_{int(tol * 1000)}ms"] = float(np.mean(vals))
    ppg_f = bp(bvp, 64, 0.5, 8)
    if dataset == "DaLiA":
        a4 = np.asarray(d["activity"]).ravel().astype(int)
        act1 = np.array([DALIA_ACTIVITY.get(v, str(v)) for v in a4[::4]])
    else:
        lab = np.asarray(d["label"]).ravel().astype(int)
        act1 = np.array([WESAD_LABEL.get(v, f"label{v}") for v in lab[::700]])
    rest = lambda t: np.isin(act1[np.minimum(t.astype(int), len(act1) - 1)], list(REST))

    # Point 4: R-locked means in rest. Chest accelerometer (same RespiBAN as the ECG): seismocardiogram per axis,
    # band-pass 5-40 Hz, at 100 Hz. BVP (E4): pulse wave at 64 Hz. Wrist accelerometer magnitude: should show no beat.
    scg = {ax: resample_poly(sosfiltfilt(butter(2, [5, 40], "bandpass", fs=700, output="sos"), acc_c[:, i]), 1, 7)
           for i, ax in enumerate("xyz")}
    locked = {f"scg_{ax}": r_locked(v, 100, ref, rest) for ax, v in scg.items()}
    locked["bvp"] = r_locked(ppg_f, 64, ref, rest)
    locked["accw"] = r_locked(np.linalg.norm(acc_w, axis=1), 32, ref, rest)
    locked_arrays = {f"lock_{k}_{s0}": v[1] for k, segs in locked.items() for s0, v in segs.items()}
    locked_n = {f"{k}_{s0}": v[0] for k, segs in locked.items() for s0, v in segs.items()}

    n_tap_c, n_tap_w = TAP_SPAN * TAP_FS, TAP_SPAN * 32
    jc, jw = jerk_mag(acc_c, 700, TAP_FS), jerk_mag(acc_w, 32, 32)
    np.savez_compressed(
        out / f"{dataset}_{s}.npz", r=ref[ref < dur], ours=ours, ppg_pos=ppg_upstrokes(ppg_f, 64), ppg_neg=ppg_upstrokes(-ppg_f, 64),
        dur=dur, activity_1hz=act1,
        bvp_raw=bvp.astype(np.float32), accw_xyz=acc_w.astype(np.float32), **locked_arrays,
        env_chest=envelope(acc_c, 700), env_wrist=envelope(acc_w, 32),
        tap_chest_start=jc[:n_tap_c], tap_chest_end=jc[-n_tap_c:], tap_wrist_start=jw[:n_tap_w], tap_wrist_end=jw[-n_tap_w:],
        tap_chest_end_t0=(len(jc) - n_tap_c) / TAP_FS, tap_wrist_end_t0=(len(jw) - n_tap_w) / 32)
    return f"{dataset}_{s}", {"file": path, "durations_s": durations, "r_ours_vs_pkl": agree, "r_pkl": int(len(ref)),
                              "r_ours": int(len(ours)), "r_locked_beats": locked_n}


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
    parser.add_argument("--wesad", nargs="*", default=[], help="WESAD subjects, e.g. S2 S3 S4")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    jobs_d = [(str(root / f"DALIA/raw/PPG_FieldStudy/{s}/{s}.pkl"), out) for s in args.subjects]
    jobs_d += [(str(root / f"WESAD/raw/WESAD/{s}/{s}.pkl"), out, "WESAD") for s in args.wesad]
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
