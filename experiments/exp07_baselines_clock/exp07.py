# Exp 07: floor and ceiling baselines for PPG -> ECG and a check of the clocks, without training any model.
# Datasets: PTT-PPG (finger PPG and ECG on one device) and PPG-DaLiA (wrist Empatica E4 and chest RespiBAN).
#   python exp07.py preview --out <dir>   one subject per dataset: peaks over the signals, data checks
#   python exp07.py full --out <dir>      everything: results.csv, delays.csv, summaries, figures 1-3
# All parameters below are fixed before looking at the test data; nothing is tuned on it.
import argparse
import glob
import json
import os
import pickle
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from preprocess_external import read_wfdb_212  # noqa: E402

SEED = 31
FS = 128                       # analysis rate of the windows
WIN = 8                        # s, non-overlapping windows
CALIB = 120                    # s, start of every record = calibration, never tested
TEMPLATE = (-0.25, 0.45)       # s around the R-peak
LAG_MAX = 5.0                  # s, coarse PPG-ECG shift searched by IBI cross-correlation
SEG = 300                      # s, segments for the coarse shift; their lags are pooled by the median
SEG_MIN_CORR = 0.5             # a segment counts only if its IBI cross-correlation peak is at least this
MATCH_TOL = 0.15               # s, a PPG beat is matched to an R-peak within this of R + shift
BLOCK, STEP = 60, 30           # s, delay blocks for part B
TOLS = [0.05, 0.10, 0.15]      # s, R-peak F1 tolerances
N_BOOT = 2000
PTT_PPG = "pleth_2"            # infrared, distal phalanx by the README channel list (the hardware list says pleth_1)
DALIA_ACTIVITY = {0: "transient", 1: "sitting", 2: "stairs", 3: "table_soccer", 4: "cycling",
                  5: "driving", 6: "lunch", 7: "walking", 8: "working"}
BASELINES = ["B0", "B1", "B2", "B3", "B3_match", "B3_snap", "B4", "B5", "B3_local", "B1_local"]
# PTT-PPG: ECG and PPG on one device, so there is no clock offset and the R -> finger PPG front delay is physiological.
# The search is limited to 0.1-0.4 s (narrower than the shortest RR, so a neighbouring beat cannot be taken).
# v1 searched +-5 s and on 8 of 66 walk / run records locked onto other beats (median delays -5..+5 s).
LAG_RANGE = {"PTT-PPG": (0.1, 0.4)}
VALID_MATCHED = 0.8            # a record's delays count for the population delay only if this share of R-peaks matched
SNAP_TOL = 0.15                # s, B3_match / B3_snap: a PPG-derived beat within this of a true R counts as found

# Bad 8 s windows, rule fixed in advance (ECG side only, so PPG quality cannot favour the PPG baselines,
# plus flat or clipped PPG which no method can use):
RR_RANGE = (0.3, 2.0)          # s, every RR inside the window
RR_RATIO = 1.6                 # max RR / min RR inside the window (artefacts, ectopic beats)
MIN_BEATS = 3
CLIP_SHARE = 0.05              # PPG samples at its own min or max


# ---------------------------------------------------------------- data
def list_records(root):
    recs = []
    for h in sorted(glob.glob(str(root / "PTT-PPG/raw/s*_*.hea"))):
        rec = os.path.basename(h)[:-4]
        recs.append({"dataset": "PTT-PPG", "subject": rec.split("_")[0], "record": rec, "path": h})
    for p in sorted(glob.glob(str(root / "DALIA/raw/PPG_FieldStudy/S*/S*.pkl"))):
        s = os.path.basename(p)[:-4]
        recs.append({"dataset": "DaLiA", "subject": s, "record": s, "path": p})
    return recs


def read_atr(path):
    # MIT annotation format: 16-bit words, 6-bit type and 10-bit time increment; SKIP/AUX/NUM/SUB/CHN handled
    w = np.fromfile(path, dtype="<u2")
    t, i, out = 0, 0, []
    while i < len(w):
        a, inc = int(w[i]) >> 10, int(w[i]) & 0x3FF
        i += 1
        if a == 0 and inc == 0:
            break
        if a == 59:  # SKIP: 32-bit interval, high word first
            t += np.int32(np.uint32((int(w[i]) << 16) | int(w[i + 1])))
            i += 2
            continue
        if a == 63:  # AUX: inc bytes follow, padded to a word
            i += (inc + 1) // 2
            continue
        if a in (60, 61, 62):
            continue
        t += inc
        out.append((t, a))
    return out


def load(rec):
    """Returns ecg, ecg_fs, ppg, ppg_fs, reference R-peaks (s) from the dataset, activity per second, info."""
    if rec["dataset"] == "PTT-PPG":
        sig, fs, meta = read_wfdb_212(rec["path"])
        ann = read_atr(rec["path"][:-4] + ".atr")
        ref = np.array([t for t, a in ann if a == 1]) / fs
        act = rec["record"].split("_")[1]
        n = len(sig["ecg"])
        info = {"ecg_unit": "mV", "ppg_unit": "NU", "ann_types": sorted({a for _, a in ann})}
        return sig["ecg"], fs, sig[PTT_PPG], fs, ref, np.array([act] * int(n / fs + 1)), info
    with open(rec["path"], "rb") as f:
        d = pickle.load(f, encoding="latin1")
    ecg = d["signal"]["chest"]["ECG"][:, 0]
    ppg = d["signal"]["wrist"]["BVP"][:, 0]
    ref = np.asarray(d["rpeaks"]).ravel() / 700.0 if "rpeaks" in d else np.array([])
    a4 = np.asarray(d["activity"]).ravel().astype(int)  # 4 Hz
    act = np.array([DALIA_ACTIVITY.get(v, str(v)) for v in a4[::4]])
    info = {"keys": sorted(d.keys()), "ecg_unit": "mV (RespiBAN)", "ppg_unit": "E4 BVP, arbitrary"}
    return ecg, 700.0, ppg, 64.0, ref, act, info


# ---------------------------------------------------------------- signal helpers
def bp(x, fs, lo, hi=None):
    if hi is None:
        return sosfiltfilt(butter(4, lo, "highpass", fs=fs, output="sos"), x)
    return sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=fs, output="sos"), x)


def to_fs(x, fs):
    r = Fraction(FS / fs).limit_denominator(10000)
    return resample_poly(x, r.numerator, r.denominator)


def parabolic(y, i):
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        return i + (0.5 * (a - c) / den if den != 0 else 0.0)
    return float(i)


def r_peaks(ecg_f, fs):
    _, info = nk.ecg_peaks(ecg_f, sampling_rate=int(round(fs)), method="neurokit", correct_artifacts=True)
    return np.asarray(info["ECG_R_Peaks"], dtype=float) / fs


def ppg_upstrokes(ppg_f, fs):
    # Beat = maximum of the first derivative (front of the wave) before each systolic peak, at the native rate
    peaks = nk.ppg_findpeaks(ppg_f, sampling_rate=int(round(fs)), method="elgendi")["PPG_Peaks"]
    d = np.gradient(ppg_f)
    out = []
    for p in peaks:
        lo = max(0, int(p - 0.3 * fs))
        if p - lo < 2:
            continue
        i = lo + int(np.argmax(d[lo:p + 1]))
        out.append(parabolic(d, i) / fs)
    return np.array(out)


def clean_ibi(beats):
    # Drop IBIs outside 0.3-2.0 s or more than 20% off the median of their 5 neighbours (missed or extra beats)
    rr, t = np.diff(beats), beats[1:]
    if len(rr) < 3:
        return t, rr
    med = pd.Series(rr).rolling(5, center=True, min_periods=1).median().to_numpy()
    ok = (rr > 0.3) & (rr < 2.0) & (np.abs(rr - med) < 0.2 * med)
    return t[ok], rr[ok]


def ibi_series(beats, t0, t1, fs=10.0):
    t = np.arange(t0, t1, 1 / fs)
    bt, rr = clean_ibi(beats[(beats >= t0 - 10) & (beats < t1 + 10)])
    if len(rr) < 3:
        return t, np.zeros_like(t)
    y = np.interp(t, bt, rr)
    return t, (y - y.mean()) / (y.std() + 1e-9)


def xcorr_lag(r, p, t0, t1, max_lag, center=0.0):
    # Lag L that best aligns the PPG IBI series with the ECG one: PPG(t + L) ~ ECG(t)
    fs = 10.0
    t, a = ibi_series(r, t0, t1, fs)
    lags = np.arange(center - max_lag, center + max_lag + 1e-9, 1 / fs)
    best, best_c = center, -np.inf
    for L in lags:
        _, b = ibi_series(p - L, t0, t1, fs)
        c = float(np.mean(a * b))
        if c > best_c:
            best, best_c = L, c
    return best, best_c


def match(r, p, lag, tol=MATCH_TOL):
    # For every R-peak the PPG beat nearest to R + lag, within tol; returns (R time, delay PPG - R)
    if len(p) == 0:
        return np.zeros(0), np.zeros(0)
    idx = np.clip(np.searchsorted(p, r + lag), 1, len(p) - 1)
    cand = np.where(np.abs(p[idx - 1] - (r + lag)) < np.abs(p[idx] - (r + lag)), idx - 1, idx)
    ok = np.abs(p[cand] - (r + lag)) <= tol
    return r[ok], p[cand][ok] - r[ok]


def block_lag(rb, p, lag0, half=0.5, bin_s=0.01):
    # Mode of the differences "PPG front - R" within lag0 +- half: one lag per block, robust to missed or extra beats
    diffs = np.concatenate([p[(p > r_ + lag0 - half) & (p < r_ + lag0 + half)] - r_ for r_ in rb]) if len(rb) else np.zeros(0)
    if len(diffs) < 5:
        return lag0
    edges = np.arange(lag0 - half, lag0 + half + bin_s, bin_s)
    h, _ = np.histogram(diffs, edges)
    h = np.convolve(h, np.ones(5) / 5, mode="same")  # 50 ms smoothing
    return float(edges[int(np.argmax(h))] + bin_s / 2)


def coarse_lag(r, p, dur):
    # IBI cross-correlation (+-5 s) in 5 min segments; median lag over the segments with a clear peak.
    # One record-wide correlation fails on long records: little heart-rate variability at rest and noisy PPG beats in motion.
    lags, corrs = [], []
    for s0 in np.arange(0, max(dur - SEG, 0) + 1e-9, SEG):
        L, c = xcorr_lag(r, p, s0, min(s0 + SEG, dur), LAG_MAX)
        corrs.append(c)
        if c >= SEG_MIN_CORR:
            lags.append(L)
    if lags:
        return float(np.median(lags)), {"segments": len(corrs), "used": len(lags), "lag_iqr": float(np.subtract(*np.percentile(lags, [75, 25])))}
    L, c = xcorr_lag(r, p, 0, dur, LAG_MAX)
    return L, {"segments": len(corrs), "used": 0, "fallback_corr": c}


def matched_delays(r, p, dur, lag_range=None):
    if lag_range is not None:
        # One device: per 60 s block the mode of PPG - R inside the physiological range, then nearest-front matching
        lo, hi = lag_range
        times, delays = [], []
        for b0 in np.arange(0, max(dur - BLOCK, 0) + 1e-9, BLOCK):
            last = b0 + BLOCK >= dur - BLOCK
            rb = r[(r >= b0) & ((r < b0 + BLOCK) | last)]
            lag = block_lag(rb, p, (lo + hi) / 2, half=(hi - lo) / 2)
            t, dl = match(rb, p, lag)
            times.append(t)
            delays.append(dl)
            if last:
                break
        return (np.concatenate(times) if times else np.zeros(0), np.concatenate(delays) if delays else np.zeros(0),
                (lo + hi) / 2, {"lag_range": lag_range})
    # Coarse lag (IBI cross-correlation, +-5 s, see coarse_lag), then per 60 s block the mode of PPG - R
    # around it, then every R-peak is matched to the PPG front nearest to R + block lag (within 150 ms)
    lag0, c0 = coarse_lag(r, p, dur)
    lag0 = block_lag(r, p, lag0)  # the IBI lag has 100 ms steps; the record-wide mode refines it
    times, delays = [], []
    for b0 in np.arange(0, max(dur - BLOCK, 0) + 1e-9, BLOCK):
        last = b0 + BLOCK >= dur - BLOCK  # the last block takes the tail of the record
        rb = r[(r >= b0) & ((r < b0 + BLOCK) | last)]
        t, dl = match(rb, p, block_lag(rb, p, lag0))
        times.append(t)
        delays.append(dl)
        if last:
            break
    return np.concatenate(times) if times else np.zeros(0), np.concatenate(delays) if delays else np.zeros(0), lag0, c0


def f1(det, ref, tol):
    if len(ref) == 0 and len(det) == 0:
        return 1.0
    if len(ref) == 0 or len(det) == 0:
        return 0.0
    used, tp = set(), 0
    for d in det:
        j = int(np.argmin(np.abs(ref - d)))
        if abs(ref[j] - d) <= tol and j not in used:
            used.add(j)
            tp += 1
    return 2 * tp / (len(det) + len(ref))


# ---------------------------------------------------------------- phase 1: per record
def prepare(rec, keep_signals=False):
    warnings.filterwarnings("ignore")
    ecg, efs, ppg, pfs, ref, act, info = load(rec)
    ecg, ppg = np.nan_to_num(ecg.astype(float)), np.nan_to_num(ppg.astype(float))
    dur = min(len(ecg) / efs, len(ppg) / pfs)
    ecg_f = bp(ecg, efs, 0.5)
    ppg_f = bp(ppg, pfs, 0.5, 8)
    ours = r_peaks(ecg_f, efs)
    ours = ours[ours < dur]
    # Reference R-peaks: the dataset's own (PTT-PPG: manually verified; DaLiA: "rpeaks"); ours only as a check
    r = ref[ref < dur] if len(ref) else ours

    # PPG polarity: both signs, the one whose matched delays are tighter (IQR) is kept later per dataset
    pol = {}
    for sign in [1, -1]:
        p = ppg_upstrokes(sign * ppg_f, pfs)
        t, dl, lag0, c0 = matched_delays(r, p, dur, LAG_RANGE.get(rec["dataset"]))
        iqr = float(np.subtract(*np.percentile(dl, [75, 25]))) if len(dl) > 10 else np.inf
        pol[sign] = {"beats": p, "t": t, "delay": dl, "lag0": lag0, "xcorr": c0, "iqr": iqr,
                     "matched_share": len(dl) / max(len(r), 1)}

    # 8 s windows at 128 Hz, z-scored ECG per window
    e128 = to_fs(ecg_f, efs)
    p128 = to_fs(ppg_f, pfs)
    n_win = int(dur // WIN)
    wins = []
    for k in range(n_win):
        t0 = k * WIN
        e = e128[t0 * FS:(t0 + WIN) * FS]
        pw = p128[t0 * FS:(t0 + WIN) * FS]
        rw = r[(r >= t0) & (r < t0 + WIN)] - t0
        rr = np.diff(rw)
        reason = None
        if np.ptp(e) < 1e-9:
            reason = "flat_ecg"
        elif len(rw) < MIN_BEATS:
            reason = "few_beats"
        elif rr.min() < RR_RANGE[0] or rr.max() > RR_RANGE[1]:
            reason = "rr_range"
        elif rr.max() / rr.min() > RR_RATIO:
            reason = "rr_ratio"
        elif np.ptp(pw) < 1e-9 or max(np.mean(pw <= pw.min() + 1e-9), np.mean(pw >= pw.max() - 1e-9)) > CLIP_SHARE:
            reason = "ppg_flat_or_clipped"
        a = act[min(int(t0 + WIN / 2), len(act) - 1)]
        wins.append({"k": k, "t0": t0, "calib": t0 < CALIB, "bad": reason, "activity": str(a),
                     "ecg": ((e - e.mean()) / (e.std() + 1e-9)).astype(np.float32)})

    # Agreement of our R-peaks with the dataset reference, outside bad windows
    agree = {}
    if len(ref):
        good = [w for w in wins if w["bad"] is None]
        for tol in TOLS:
            agree[f"f1_{int(tol * 1000)}ms"] = float(np.mean([f1(ours[(ours >= w["t0"]) & (ours < w["t0"] + WIN)],
                                                                 ref[(ref >= w["t0"]) & (ref < w["t0"] + WIN)], tol)
                                                              for w in good])) if good else None
    out = {"rec": rec, "r": r, "ref": ref, "ours": ours, "pol": pol, "wins": wins, "dur": dur, "info": info,
           "fs": {"ecg": efs, "ppg": pfs}, "agree": agree}
    if keep_signals:
        out["sig"] = {"ecg_f": ecg_f, "ppg_f": ppg_f}
    return out


# ---------------------------------------------------------------- templates and synthesis
def beat_template(windows, r, idx_filter):
    half0, half1 = int(round(-TEMPLATE[0] * FS)), int(round(TEMPLATE[1] * FS))
    segs = []
    for w in windows:
        if w["bad"] is not None or not idx_filter(w):
            continue
        for t in r[(r >= w["t0"]) & (r < w["t0"] + WIN)] - w["t0"]:
            c = int(round(t * FS))
            if c - half0 >= 0 and c + half1 <= WIN * FS:
                segs.append(w["ecg"][c - half0:c + half1])
    return np.mean(segs, axis=0) if segs else None


def synth(beats, tpl):
    # Overlap-free placement: every beat owns the template part between the midpoints to its neighbours
    y = np.full(WIN * FS, (tpl[0] + tpl[-1]) / 2)  # between beats: the template's own baseline
    half0 = int(round(-TEMPLATE[0] * FS))
    beats = np.sort(beats)
    for i, b in enumerate(beats):
        c = int(round(b * FS))
        lo_lim = (beats[i - 1] + b) / 2 if i > 0 else -np.inf
        hi_lim = (b + beats[i + 1]) / 2 if i < len(beats) - 1 else np.inf
        for j, v in enumerate(tpl):
            s = c - half0 + j
            ts = s / FS
            if 0 <= s < len(y) and lo_lim <= ts < hi_lim:
                y[s] = v
    return y


def zs(y):
    return (y - y.mean()) / y.std() if y.std() > 0 else y


def detect_generated(y):
    try:
        _, info = nk.ecg_peaks(y, sampling_rate=FS, method="neurokit")
        return np.asarray(info["ECG_R_Peaks"], dtype=float) / FS
    except Exception:
        return np.zeros(0)


def hr_of(beats):
    return 60.0 / np.mean(np.diff(beats)) if len(beats) >= 2 else np.nan


def window_metrics(y, truth, ref_beats):
    m = {"rmse": float(np.sqrt(np.mean((y - truth) ** 2))), "mae": float(np.mean(np.abs(y - truth)))}
    m["pearson"] = float(np.corrcoef(y, truth)[0, 1]) if y.std() > 0 else np.nan
    det = detect_generated(y) if y.std() > 0 else np.zeros(0)
    m["hr_err"] = float(abs(hr_of(det) - hr_of(ref_beats))) if len(det) >= 2 else np.nan
    for tol in TOLS:
        m[f"f1_{int(tol * 1000)}ms"] = f1(det, ref_beats, tol)
    return m


# ---------------------------------------------------------------- phase 2: baselines for one record
def pair_beats(est, ref, tol=SNAP_TOL):
    """One-to-one pairs of estimated and true beats within tol, nearest first. Returns (pairs, unmatched est, missed ref)."""
    cand = sorted((abs(e - q), i, j) for i, e in enumerate(est) for j, q in enumerate(ref) if abs(e - q) <= tol)
    ui, uj, pairs = set(), set(), []
    for _, i, j in cand:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
            pairs.append((i, j))
    extra = [i for i in range(len(est)) if i not in ui]
    missed = [j for j in range(len(ref)) if j not in uj]
    return pairs, extra, missed


def evaluate_record(job):
    warnings.filterwarnings("ignore")
    prep, pop_tpl, pop_delay, sign = job
    rng = np.random.default_rng([SEED, zlib.crc32(prep["rec"]["record"].encode())])
    r, wins, pol = prep["r"], prep["wins"], prep["pol"][sign]
    p_beats, d_t, d_val = pol["beats"], pol["t"], pol["delay"]

    own_tpl = beat_template(wins, r, lambda w: w["calib"])
    calib_d = d_val[d_t < CALIB]
    own_delay = float(np.median(calib_d)) if len(calib_d) >= 5 else np.nan

    # Oracle delay per 60 s block (B3_local) and the matching control (B1_local)
    blocks = np.arange(0, max(prep["dur"] - BLOCK, 0) + 1e-9, STEP)
    blk_delay, blk_train = {}, {}
    for b0 in blocks:
        sel = (d_t >= b0) & (d_t < b0 + BLOCK)
        blk_delay[b0] = float(np.median(d_val[sel])) if sel.sum() >= 5 else np.nan
        rb = r[(r >= b0) & (r < b0 + BLOCK)]
        if len(rb) >= 3:
            period = float(np.median(np.diff(rb)))
            phases = np.arange(0, period, 1 / FS)
            # one fitted parameter per block, as for B3_local: the phase that brings the train closest to the true R
            cost = [np.median(np.abs(((rb - b0 - ph + period / 2) % period) - period / 2)) for ph in phases]
            blk_train[b0] = (period, float(phases[int(np.argmin(cost))]))
    centers = blocks + BLOCK / 2

    rows, timing = [], []
    for w in wins:
        if w["calib"] or w["bad"] is not None:
            continue
        t0 = w["t0"]
        truth = w["ecg"].astype(float)
        ref_beats = r[(r >= t0) & (r < t0 + WIN)] - t0
        pw = p_beats[(p_beats >= t0 - 1) & (p_beats < t0 + WIN + 1)] - t0
        b = blocks[int(np.argmin(np.abs(centers - (t0 + WIN / 2))))] if len(blocks) else None
        rr = np.mean(np.diff(ref_beats))
        gen = {"B0": np.zeros(WIN * FS)}
        phase = rng.uniform(0, rr)
        gen["B1"] = zs(synth(np.arange(phase - rr, WIN + rr, rr), pop_tpl))
        gen["B2"] = zs(synth(pw - pop_delay, pop_tpl))
        gen["B3"] = zs(synth(pw - own_delay, pop_tpl)) if np.isfinite(own_delay) else None
        if np.isfinite(own_delay):
            # Decompose B3 -> B4: est = beats from PPG, ref = true R (with 1 s margins so edge beats pair correctly)
            est = pw - own_delay
            ref_ext = r[(r >= t0 - 1) & (r < t0 + WIN + 1)] - t0
            pairs, extra, missed = pair_beats(est, ref_ext)
            found = [est[i] for i, _ in pairs]
            # B3_match: found beats at their PPG time, missed beats added from the ECG, extra beats removed
            gen["B3_match"] = zs(synth(np.array(found + [ref_ext[j] for j in missed]), pop_tpl))
            # B3_snap: found beats moved onto the true R, extra beats kept, missed beats still missing
            gen["B3_snap"] = zs(synth(np.array([ref_ext[j] for _, j in pairs] + [est[i] for i in extra]), pop_tpl))
        else:
            gen["B3_match"] = gen["B3_snap"] = None
        # Signed time error of every beat of B2 and B3 inside the window (synthetic beat - nearest true R)
        if len(ref_beats):
            for name, delay in [("B2", pop_delay), ("B3", own_delay)]:
                if not np.isfinite(delay):
                    continue
                e = pw - delay
                e = e[(e >= 0) & (e < WIN)]
                ref_ext = r[(r >= t0 - 2) & (r < t0 + WIN + 2)] - t0
                for x in e:
                    err = x - ref_ext[int(np.argmin(np.abs(ref_ext - x)))]
                    timing.append({"record": prep["rec"]["record"], "subject": prep["rec"]["subject"],
                                   "activity": w["activity"], "baseline": name, "err_ms": 1000 * float(err)})
        gen["B4"] = zs(synth(ref_beats, pop_tpl))
        gen["B5"] = zs(synth(ref_beats, own_tpl)) if own_tpl is not None else None
        dl = blk_delay.get(b, np.nan) if b is not None else np.nan
        gen["B3_local"] = zs(synth(pw - dl, pop_tpl)) if np.isfinite(dl) else None
        if b in blk_train:
            period, ph = blk_train[b]
            first = b + ph
            train = first + period * np.arange(np.floor((t0 - 1 - first) / period), np.ceil((t0 + WIN + 1 - first) / period) + 1)
            gen["B1_local"] = zs(synth(train - t0, pop_tpl))
        else:
            gen["B1_local"] = None
        for name in BASELINES:
            if gen.get(name) is None:
                continue
            m = window_metrics(gen[name], truth, ref_beats)
            if name == "B0":
                m["pearson"], m["hr_err"] = np.nan, np.nan
            rows.append({"dataset": prep["rec"]["dataset"], "activity": w["activity"], "subject": prep["rec"]["subject"],
                         "record": prep["rec"]["record"], "window": w["k"], "baseline": name, **m})
    return rows, {"record": prep["rec"]["record"], "subject": prep["rec"]["subject"], "own_delay": own_delay,
                  "pop_delay": pop_delay, "matched_share": pol["matched_share"],
                  "record_median_delay": float(np.median(d_val)) if len(d_val) else np.nan,
                  "own_template": own_tpl is not None, "timing": timing}


# ---------------------------------------------------------------- part B: delays over time
def delay_blocks(prep, sign):
    pol = prep["pol"][sign]
    t, dl = pol["t"], pol["delay"]
    r = prep["r"]
    rows = []
    for b0 in np.arange(0, max(prep["dur"] - BLOCK, 0) + 1e-9, STEP):
        sel = (t >= b0) & (t < b0 + BLOCK)
        rb = r[(r >= b0) & (r < b0 + BLOCK)]
        acts = [w["activity"] for w in prep["wins"] if b0 <= w["t0"] < b0 + BLOCK]
        if sel.sum() < 10 or len(rb) < 3:
            continue
        rows.append({"dataset": prep["rec"]["dataset"], "subject": prep["rec"]["subject"], "record": prep["rec"]["record"],
                     "t_min": (b0 + BLOCK / 2) / 60, "delay_ms": 1000 * float(np.median(dl[sel])),
                     "iqr_ms": 1000 * float(np.subtract(*np.percentile(dl[sel], [75, 25]))),
                     "hr": 60 / float(np.median(np.diff(rb))), "matched_share": float(sel.sum() / len(rb)),
                     "activity": max(set(acts), key=acts.count) if acts else ""})
    return rows


def drift_stats(df):
    out = []
    for (ds, rec), g in df.groupby(["dataset", "record"]):
        for scope, h in [("all", g), ("rest", g[g["activity"].isin(["sitting", "sit"])])]:
            if len(h) < 5:
                continue
            X1 = np.c_[np.ones(len(h)), h["t_min"]]
            slope = np.linalg.lstsq(X1, h["delay_ms"], rcond=None)[0][1]
            X2 = np.c_[np.ones(len(h)), h["t_min"], h["hr"]]
            beta, *_ = np.linalg.lstsq(X2, h["delay_ms"], rcond=None)
            res = h["delay_ms"] - X2 @ beta
            cov = np.linalg.pinv(X2.T @ X2) * (res @ res) / max(len(h) - 3, 1)
            out.append({"dataset": ds, "record": rec, "scope": scope, "blocks": len(h),
                        "slope_ms_per_min": slope, "slope_adj_hr_ms_per_min": beta[1],
                        "slope_adj_hr_se": float(np.sqrt(cov[1, 1])), "hr_coef_ms_per_bpm": beta[2],
                        "range_ms": float(h["delay_ms"].max() - h["delay_ms"].min()),
                        "within_block_iqr_ms": float(h["iqr_ms"].median())})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- summaries and figures
METRICS = ["rmse", "mae", "pearson", "hr_err", "f1_50ms", "f1_100ms", "f1_150ms"]


def summarize(df, rng):
    rows = []
    for keys, g in df.groupby(["dataset", "activity", "baseline"]):
        per_subj = g.groupby("subject")[METRICS].mean()
        row = dict(zip(["dataset", "activity", "baseline"], keys), subjects=len(per_subj), windows=len(g))
        for m in METRICS:
            v = per_subj[m].dropna().to_numpy()
            if len(v) == 0:
                row[m], row[m + "_lo"], row[m + "_hi"] = np.nan, np.nan, np.nan
                continue
            boot = [rng.choice(v, len(v)).mean() for _ in range(N_BOOT)]
            row[m], row[m + "_lo"], row[m + "_hi"] = v.mean(), *np.percentile(boot, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def figure_metrics(summary, path):
    s = summary[summary["activity"] == "ALL"]
    shown = ["rmse", "pearson", "hr_err", "f1_50ms", "f1_100ms", "f1_150ms"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, m in zip(axes.ravel(), shown):
        for j, ds in enumerate(sorted(s["dataset"].unique())):
            g = s[s["dataset"] == ds].set_index("baseline").reindex(BASELINES)
            x = np.arange(len(BASELINES)) + (j - 0.5) * 0.35
            ax.bar(x, g[m], 0.35, label=ds, yerr=[g[m] - g[m + "_lo"], g[m + "_hi"] - g[m]], capsize=2)
        ax.set_xticks(np.arange(len(BASELINES)), BASELINES, rotation=45)
        ax.set_title(m)
    axes[0, 0].legend()
    fig.suptitle("Baselines, mean over subjects, 95% bootstrap CI over subjects (all activities)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def figure_delays(blocks, path):
    dss = sorted(blocks["dataset"].unique())
    fig, axes = plt.subplots(len(dss), 1, figsize=(14, 4.5 * len(dss)), squeeze=False)
    for ax, ds in zip(axes[:, 0], dss):
        g = blocks[blocks["dataset"] == ds]
        for subj, h in g.groupby("subject"):
            h = h.sort_values(["record", "t_min"])
            if ds == "PTT-PPG":  # sit, walk, run one after another on one axis
                offs = {"sit": 0, "walk": 10, "run": 20}
                x = h["t_min"] + h["record"].str.split("_").str[1].map(offs)
            else:
                x = h["t_min"]
            ax.plot(x, h["delay_ms"], ".-", lw=0.7, ms=2, label=subj)
        ax.set_title(f"{ds}: median delay R-peak -> PPG front in 60 s blocks"
                     + (" (sit 0-10, walk 10-20, run 20-30 min)" if ds == "PTT-PPG" else ""))
        ax.set_xlabel("minutes")
        ax.set_ylabel("ms")
        ax.legend(fontsize=6, ncol=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def figure_timing(timing, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, name in zip(axes, ["B2", "B3"]):
        e = timing.loc[timing["baseline"] == name, "err_ms"]
        e = e[e.abs() <= 400]
        ax.hist(e, bins=np.arange(-400, 401, 10))
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{name}: beat time - nearest true R, ms (median {e.median():+.0f}, |e|<=50 ms {np.mean(e.abs() <= 50):.2f})")
        ax.set_xlabel("ms")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_examples(examples, path):
    fig, axes = plt.subplots(len(examples), 1, figsize=(14, 2.6 * len(examples)), squeeze=False)
    t = np.arange(WIN * FS) / FS
    for ax, ex in zip(axes[:, 0], examples):
        ax.plot(t, ex["truth"], "k", lw=1.2, label="ECG")
        ax.plot(t, ex["ppg"] - 4, "g", lw=0.8, label="PPG (shifted)")
        for name, y in ex["gen"].items():
            ax.plot(t, y, lw=0.7, label=name, alpha=0.8)
        ax.set_title(ex["title"], fontsize=9)
    axes[0, 0].legend(fontsize=7, ncol=7, loc="upper right")
    axes[-1, 0].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def examples_for(preps, pops, sign_of, rng, n=3):
    out = []
    for ds in sorted({p["rec"]["dataset"] for p in preps}):
        cands = [(p, w) for p in preps if p["rec"]["dataset"] == ds for w in p["wins"] if not w["calib"] and w["bad"] is None]
        for i in rng.choice(len(cands), size=min(n, len(cands)), replace=False):
            p, w = cands[i]
            sign = sign_of[ds]
            pop_tpl, pop_delay = pops[p["rec"]["subject"]]
            own_tpl = beat_template(p["wins"], p["r"], lambda x: x["calib"])
            pol = p["pol"][sign]
            calib_d = pol["delay"][pol["t"] < CALIB]
            own_delay = float(np.median(calib_d)) if len(calib_d) else pop_delay
            t0 = w["t0"]
            ref_beats = p["r"][(p["r"] >= t0) & (p["r"] < t0 + WIN)] - t0
            pw = pol["beats"][(pol["beats"] >= t0 - 1) & (pol["beats"] < t0 + WIN + 1)] - t0
            sig = prepare(p["rec"], keep_signals=True)["sig"]  # PPG for the plot only
            ppg = to_fs(sig["ppg_f"], p["fs"]["ppg"])[t0 * FS:(t0 + WIN) * FS] * sign
            gen = {"B2": zs(synth(pw - pop_delay, pop_tpl)), "B3": zs(synth(pw - own_delay, pop_tpl)),
                   "B4": zs(synth(ref_beats, pop_tpl))}
            if own_tpl is not None:
                gen["B5"] = zs(synth(ref_beats, own_tpl))
            out.append({"truth": w["ecg"], "ppg": zs(ppg), "gen": gen,
                        "title": f"{ds} {p['rec']['record']} t={t0}s {w['activity']}"})
    return out


# ---------------------------------------------------------------- preview
def preview(root, out):
    recs = list_records(root)
    picks = [next((r for r in recs if r["dataset"] == "PTT-PPG" and r["record"] == "s1_walk"), None),
             next((r for r in recs if r["dataset"] == "DaLiA"), None)]
    picks = [r for r in picks if r is not None]
    report = {}
    for rec in picks:
        p = prepare(rec, keep_signals=True)
        sig = p["sig"]
        efs, pfs = p["fs"]["ecg"], p["fs"]["ppg"]
        bad = [w["bad"] for w in p["wins"]]
        report[rec["record"]] = {
            "dataset": rec["dataset"], "fs": p["fs"], "duration_min": p["dur"] / 60, "info": p["info"],
            "r_peaks_ours": len(p["ours"]), "reference_peaks": len(p["ref"]), "agreement_ours_vs_reference": p["agree"],
            "polarity": {str(s): {k: v for k, v in d.items() if k in ["lag0", "xcorr", "iqr", "matched_share"]}
                         | {"median_delay_ms": 1000 * float(np.median(d["delay"])) if len(d["delay"]) else None,
                            # R -> PPG front at the finger or wrist is physiologically ~50-600 ms; outside it the matching failed
                            "delay_plausible": bool(len(d["delay"]) and 0.05 < np.median(d["delay"]) < 0.6)}
                         for s, d in p["pol"].items()},
            "windows": len(bad), "bad_share": float(np.mean([b is not None for b in bad])),
            "bad_reasons": {k: bad.count(k) for k in set(bad) if k},
        }
        # Beat times only (small), to debug the matching on the laptop without the raw signals
        np.savez_compressed(out / f"beats_{rec['dataset']}_{rec['record']}.npz", r=p["r"], ours=p["ours"],
                            ppg_pos=p["pol"][1]["beats"], ppg_neg=p["pol"][-1]["beats"], dur=p["dur"],
                            activity=np.array([w["activity"] for w in p["wins"]]))
        if rec["dataset"] == "PTT-PPG":
            s, fs, _ = read_wfdb_212(rec["path"])
            report[rec["record"]]["pleth_stats"] = {c: {"mean": float(np.mean(s[c])), "std": float(np.std(s[c]))}
                                                   for c in s if c.startswith("pleth")}
        # Peaks over the signals: 3 stretches of 12 s (start, middle, end)
        fig, axes = plt.subplots(3, 1, figsize=(15, 9))
        for ax, start in zip(axes, [CALIB + 10, p["dur"] / 2, p["dur"] - 30]):
            te = np.arange(int(start * efs), int((start + 12) * efs))
            tp = np.arange(int(start * pfs), int((start + 12) * pfs))
            e = sig["ecg_f"][te]
            ax.plot(te / efs, (e - e.mean()) / e.std(), "k", lw=0.8, label="ECG")
            for s_, col in [(1, "g"), (-1, "m")]:
                pp = s_ * sig["ppg_f"][tp]
                ax.plot(tp / pfs, (pp - pp.mean()) / pp.std() - 4 - (3 if s_ < 0 else 0), col, lw=0.8,
                        label=f"PPG sign {s_:+d}")
                b = p["pol"][s_]["beats"]
                b = b[(b >= start) & (b < start + 12)]
                yy = np.interp(b, tp / pfs, (pp - pp.mean()) / pp.std()) - 4 - (3 if s_ < 0 else 0)
                ax.plot(b, yy, "o", color=col, ms=4)
            rr = p["ours"][(p["ours"] >= start) & (p["ours"] < start + 12)]
            ax.plot(rr, np.interp(rr, te / efs, (e - e.mean()) / e.std()), "rv", ms=6, label="R (our detector)")
            ref = p["ref"][(p["ref"] >= start) & (p["ref"] < start + 12)]
            ax.plot(ref, np.full(len(ref), 3.5), "b|", ms=10, label="R (dataset, used)")
            ax.set_xlim(start, start + 12)
        axes[0].legend(fontsize=7, ncol=6, loc="upper right")
        axes[0].set_title(f"{rec['dataset']} {rec['record']}: R-peaks (ours, triangles; dataset, bars), PPG fronts (dots)")
        axes[-1].set_xlabel("seconds")
        fig.tight_layout()
        fig.savefig(out / f"preview_{rec['dataset']}_{rec['record']}.png", dpi=110)
        plt.close(fig)
    with open(out / "preview.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))


# ---------------------------------------------------------------- full run
def full(root, out, workers, datasets=None):
    rng = np.random.default_rng(SEED)
    recs = [r for r in list_records(root) if not datasets or r["dataset"] in datasets]
    print(f"{len(recs)} records", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        preps = list(pool.map(prepare, recs))

    # Polarity per dataset: the sign with the smaller median IQR of matched delays over records (fixed rule)
    sign_of = {}
    for ds in sorted({p["rec"]["dataset"] for p in preps}):
        med = {s: np.median([p["pol"][s]["iqr"] for p in preps if p["rec"]["dataset"] == ds]) for s in [1, -1]}
        sign_of[ds] = min(med, key=med.get)
        print(f"{ds}: PPG sign {sign_of[ds]:+d}, median IQR of delays {med}", flush=True)

    # Population (LOSO) template and delay: mean over the other subjects of the same dataset, each subject weighted once
    subj_tpl, subj_delay = {}, {}
    for p in preps:
        s = p["rec"]["subject"]
        tpl = beat_template(p["wins"], p["r"], lambda w: not w["calib"])
        if tpl is not None:
            subj_tpl.setdefault((p["rec"]["dataset"], s), []).append(tpl)
        pol = p["pol"][sign_of[p["rec"]["dataset"]]]
        dl = pol["delay"]
        if len(dl) and pol["matched_share"] >= VALID_MATCHED:
            subj_delay.setdefault((p["rec"]["dataset"], s), []).append(dl)
    subj_tpl = {k: np.mean(v, axis=0) for k, v in subj_tpl.items()}
    subj_delay = {k: float(np.median(np.concatenate(v))) for k, v in subj_delay.items()}
    pops = {}
    for p in preps:
        ds, s = p["rec"]["dataset"], p["rec"]["subject"]
        others_t = [v for (d, q), v in subj_tpl.items() if d == ds and q != s]
        others_d = [v for (d, q), v in subj_delay.items() if d == ds and q != s]
        pops[s] = (np.mean(others_t, axis=0), float(np.median(others_d)))  # v1: mean, pulled by broken records

    jobs = [(p, *pops[p["rec"]["subject"]], sign_of[p["rec"]["dataset"]]) for p in preps]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate_record, jobs))
    df = pd.DataFrame([row for rows, _ in results for row in rows])
    timing = pd.DataFrame([t for _, rr in results for t in rr.pop("timing")])
    timing.to_csv(out / "timing_errors.csv.gz", index=False)
    delays_tab = pd.DataFrame([{k: v for k, v in rr.items()} for _, rr in results])
    delays_tab["own_minus_pop_ms"] = 1000 * (delays_tab["own_delay"] - delays_tab["pop_delay"])
    delays_tab.to_csv(out / "delays_records.csv", index=False)
    figure_timing(timing, out / "fig4_timing_b2_b3.png")
    df.to_csv(out / "results_windows.csv.gz", index=False)
    per = df.groupby(["dataset", "activity", "subject", "baseline"])[METRICS].mean().reset_index()
    per.to_csv(out / "results.csv", index=False)

    both = pd.concat([df, df.assign(activity="ALL")])
    summary = summarize(both, rng)
    summary.to_csv(out / "summary.csv", index=False)

    blocks = pd.DataFrame([row for p in preps for row in delay_blocks(p, sign_of[p["rec"]["dataset"]])])
    blocks.to_csv(out / "delays.csv", index=False)
    drift = drift_stats(blocks)
    drift.to_csv(out / "drift.csv", index=False)

    # Excluded data and checks
    excl = {}
    for ds in sorted({p["rec"]["dataset"] for p in preps}):
        ws = [w for p in preps if p["rec"]["dataset"] == ds for w in p["wins"] if not w["calib"]]
        reasons = [w["bad"] for w in ws if w["bad"]]
        agree = [p["agree"] for p in preps if p["rec"]["dataset"] == ds and p["agree"]]
        excl[ds] = {"test_windows": len(ws), "bad_windows": len(reasons), "bad_share": len(reasons) / max(len(ws), 1),
                    "bad_reasons": {k: reasons.count(k) for k in set(reasons)},
                    "ppg_sign": sign_of[ds],
                    "matched_share_median": float(np.median([p["pol"][sign_of[ds]]["matched_share"] for p in preps if p["rec"]["dataset"] == ds])),
                    "r_agreement_with_dataset": {k: float(np.mean([a[k] for a in agree if a.get(k) is not None]))
                                                 for k in (agree[0] if agree else {})}}
    with open(out / "checks.json", "w") as f:
        json.dump({"excluded": excl, "records": [r for _, r in results]}, f, indent=2, default=str)

    figure_metrics(summary, out / "fig1_baselines.png")
    figure_delays(blocks, out / "fig2_delays.png")
    figure_examples(examples_for(preps, pops, sign_of, rng), out / "fig3_examples.png")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary[summary["activity"] == "ALL"][["dataset", "baseline", "subjects"] + METRICS].round(3), flush=True)
        print(drift[drift["scope"] == "rest"].groupby("dataset")[["slope_ms_per_min", "slope_adj_hr_ms_per_min", "range_ms"]].describe().round(2))
    print(json.dumps(excl, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preview", "full"])
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--out", required=True)
    parser.add_argument("--datasets", nargs="*", default=None, help="full mode: only these (PTT-PPG, DaLiA)")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    (preview if args.mode == "preview" else lambda r, o: full(r, o, args.workers, args.datasets))(Path(args.root), out)


if __name__ == "__main__":
    main()
