# VitalDB sync check: is the R -> PPG upstroke delay stable within a case (one ADC, one clock)?
#   python sync_check.py --data .smoke --out .smoke/sync        (npz files from download.py)
# Per case: ECG 0.5-40 Hz, R-peaks at 500 Hz; PLETH 0.5-8 Hz at 128 Hz, upstrokes (exp07 detectors).
# The SNUADC PLETH comes from the monitor's analogue output and lags R by ~0.7 s (finger PAT + a monitor output
# delay), so the nearest-upstroke rule of prep.py (0.05-0.5 s) does not apply. IBI cross-correlation is ambiguous
# under anaesthesia (little HR variability), so the case lag is the mode of "upstroke - R" inside a prior window
# (default 0.45-1.05 s, one beat wide for HR < 100) and every R is matched to the upstroke nearest R + lag (+-0.15 s).
# Check that the right beat is matched: the slope of block delay on block RR must be near 0, not +-1.
# Then per 60 s block: median delay, matched share. Per case: median, IQR, SD of block medians, beat-to-beat
# jitter, Theil-Sen drift (ms/min), share of usable 4 s windows. Writes summary.csv, blocks.csv, sync.png.
import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp07_baselines_clock"))
from exp07 import block_lag, bp, match, ppg_upstrokes, r_peaks, to_fs  # noqa: E402

FS = 128
BLOCK = 60.0            # s
SEG = 300.0             # s, segments: spread of the lag inside a case
LAG_CENTER, LAG_HALF = 0.75, 0.30  # s, prior window of the case lag
MATCH_TOL = 0.15        # s
BLOCK_MIN_SHARE = 0.8   # block counts if this share of its R-peaks has a matched upstroke
BLOCK_MIN_BEATS = 30
WIN = 4.0               # s, model windows (exp08)
RR_RANGE, RR_RATIO = (0.3, 2.0), 1.6
MISSING = 65535
# flags
MAX_DRIFT_MS = 50       # |Theil-Sen slope| x duration
MAX_BLOCK_SD_MS = 25
MIN_VALID_BLOCKS = 0.5
PLAUSIBLE = (0.3, 1.2)  # s, case median delay (finger PAT 0.15-0.4 s + monitor output lag ~0.5 s)


def load(path):
    d = np.load(path, allow_pickle=False)
    out = {}
    for key in ("ecg_ii", "pleth"):
        srate, gain, offset, start = d[key + "_meta"]
        v = d[key].astype(float)
        v[(d[key] == MISSING) if d[key].dtype == np.uint16 else ~np.isfinite(v)] = np.nan
        out[key] = (v * gain + offset, float(srate), float(start))
    return out


def fill(x):
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x), bad
    if bad.any():
        i = np.arange(len(x))
        x = x.copy()
        x[bad] = np.interp(i[bad], i[~bad], x[~bad])
    return x, bad


def flat_mask(x, fs, sec=1.0):
    """True where a 1 s stretch is constant (lead off, saturation)."""
    n = int(sec * fs)
    k = len(x) // n
    s = x[: k * n].reshape(k, n).std(axis=1) < 1e-6
    return np.repeat(s, n).tolist() + [False] * (len(x) - k * n)


def check(path):
    warnings.filterwarnings("ignore")
    caseid = int(Path(path).stem)
    d = load(path)
    (ecg, fs_e, st_e), (ppg, fs_p, st_p) = d["ecg_ii"], d["pleth"]
    if fs_e != fs_p:
        return {"caseid": caseid, "error": f"rates differ: {fs_e} vs {fs_p}"}, None
    # Tracks may start at different times in the file: put both on the timeline of the later start
    k = int(round((st_e - st_p) * fs_e))
    if k > 0:
        ppg = ppg[k:]
    elif k < 0:
        ecg = ecg[-k:]
    n = min(len(ecg), len(ppg))
    ecg, ppg = ecg[:n], ppg[:n]
    fs = fs_e
    dur = n / fs
    ecg, bad_e = fill(ecg)
    ppg, bad_p = fill(ppg)
    bad = bad_e | bad_p | np.array(flat_mask(ecg, fs)) | np.array(flat_mask(ppg, fs))
    r = r_peaks(bp(ecg, fs, 0.5, 40), fs)
    up = ppg_upstrokes(to_fs(bp(ppg, fs, 0.5, 8), fs), FS)
    bad_t = lambda t: bad[np.clip((np.asarray(t) * fs).astype(int), 0, n - 1)]
    r, up = r[~bad_t(r)], up[~bad_t(up)]

    if len(r) < 100 or len(up) < 100:
        return {"caseid": caseid, "dur_min": dur / 60, "error": f"few beats: {len(r)} R, {len(up)} upstrokes"}, None
    lag0 = block_lag(r, up, LAG_CENTER, LAG_HALF)
    seg_lags = [block_lag(r[(r >= t0) & (r < t0 + SEG)], up, lag0, 0.15) for t0 in np.arange(0, dur - SEG / 2, SEG)]
    rm, dl = match(r, up, lag0, MATCH_TOL)

    blocks = []
    for t0 in np.arange(0, dur - BLOCK + 1e-9, BLOCK):
        nr = int(((r >= t0) & (r < t0 + BLOCK)).sum())
        sel = (rm >= t0) & (rm < t0 + BLOCK)
        share = sel.sum() / max(nr, 1)
        blocks.append({"caseid": caseid, "t_min": (t0 + BLOCK / 2) / 60, "n_r": nr, "share": share,
                       "bad_frac": float(bad[int(t0 * fs):int((t0 + BLOCK) * fs)].mean()),
                       "delay_ms": 1000 * float(np.median(dl[sel])) if sel.sum() else np.nan,
                       "rr_ms": 1000 * float(np.median(np.diff(r[(r >= t0) & (r < t0 + BLOCK)]))) if nr > 2 else np.nan,
                       "jitter_ms": 1000 * float(np.std(dl[sel])) if sel.sum() > 2 else np.nan})
    b = pd.DataFrame(blocks)
    b["valid"] = (b.share >= BLOCK_MIN_SHARE) & (b.n_r >= BLOCK_MIN_BEATS) & (b.bad_frac < 0.05)
    v = b[b.valid]
    row = {"caseid": caseid, "dur_min": dur / 60, "missing_frac": float(bad.mean()), "lag0_ms": 1000 * lag0, "start_offset_ms": 1000 * (st_e - st_p),
           "lag_at_prior_edge": bool(abs(lag0 - LAG_CENTER) > LAG_HALF - 0.03),
           "seg_lag_iqr_ms": 1000 * float(np.subtract(*np.percentile(seg_lags, [75, 25]))),
           "hr_bpm": 60 * len(r) / dur, "matched_share": len(rm) / max(len(r), 1),
           "valid_blocks": len(v), "valid_block_share": len(v) / max(len(b), 1)}
    if len(v) >= 3:
        slope, _, lo, hi = theilslopes(v.delay_ms, v.t_min)
        row |= {"delay_ms": v.delay_ms.median(), "delay_iqr_ms": float(np.subtract(*np.percentile(v.delay_ms, [75, 25]))),
                "block_sd_ms": v.delay_ms.std(),
                "block_step_sd_ms": float(np.diff(v.delay_ms).std() / np.sqrt(2)),  # block-to-block noise, trend removed
                "beat_jitter_ms": v.jitter_ms.median(),
                "slope_ms_per_min": slope, "slope_lo": lo, "slope_hi": hi,
                "drift_total_ms": slope * (v.t_min.max() - v.t_min.min()),
                # ~0 if the right upstroke is matched; +-1 if a neighbouring beat is (delay would follow RR)
                "delay_vs_rr_slope": float(np.polyfit(v.rr_ms, v.delay_ms, 1)[0]) if v.rr_ms.std() > 20 else np.nan}
    # usable 4 s windows: inside a valid block, no missing samples, RR rules of exp08, every R matched
    ok_win = total_win = 0
    valid_blocks = set(np.floor(v.t_min * 60 / BLOCK).astype(int))
    matched = set(np.round(rm * 1000).astype(int))
    for t0 in np.arange(0, dur - WIN, WIN):
        total_win += 1
        if int(t0 // BLOCK) not in valid_blocks or int((t0 + WIN) // BLOCK) not in valid_blocks | {int(dur // BLOCK)}:
            continue
        if bad[int(t0 * fs):int((t0 + WIN) * fs)].any():
            continue
        inside = r[(r >= t0) & (r < t0 + WIN)]
        near = r[(r >= t0 - 1) & (r < t0 + WIN + 1)]
        if len(inside) < 2 or len(near) < 3:
            continue
        rr = np.diff(near)
        if not (RR_RANGE[0] <= rr.min() and rr.max() <= RR_RANGE[1] and rr.max() / rr.min() <= RR_RATIO):
            continue
        if all(int(round(t * 1000)) in matched for t in inside):
            ok_win += 1
    row |= {"usable_win_share": ok_win / max(total_win, 1), "usable_hours": ok_win * WIN / 3600}
    flags = []
    if "delay_ms" not in row:
        flags.append("too_few_blocks")
    else:
        if not PLAUSIBLE[0] * 1000 <= row["delay_ms"] <= PLAUSIBLE[1] * 1000:
            flags.append("implausible_delay")
        if row["lag_at_prior_edge"] or abs(row.get("delay_vs_rr_slope", 0) or 0) > 0.5:
            flags.append("beat_ambiguous")
        if abs(row["drift_total_ms"]) > MAX_DRIFT_MS:
            flags.append("drift")
        if row["block_sd_ms"] > MAX_BLOCK_SD_MS:
            flags.append("unstable")
    if row["valid_block_share"] < MIN_VALID_BLOCKS:
        flags.append("low_quality")
    row["flags"] = ",".join(flags)
    return row, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.data).glob("[0-9]*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")][: a.limit or None]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(check, files))
    s = pd.DataFrame([r for r, _ in res])
    blocks = pd.concat([b for _, b in res if b is not None], ignore_index=True)
    cases = Path(a.data) / "cases.csv"
    if cases.exists():
        s = s.merge(pd.read_csv(cases)[["caseid", "subjectid", "age", "sex", "department", "optype", "ane_type"]],
                    on="caseid", how="left")
    s.to_csv(out / "summary.csv", index=False)
    blocks.to_csv(out / "blocks.csv", index=False)

    if "flags" not in s:
        s["flags"] = ""
    s["flags"] = s["flags"].fillna("").astype(str)
    s.loc[s.get("error", pd.Series(index=s.index, dtype=object)).notna(), "flags"] = "error"
    ok = s[s["flags"] == ""]
    q = lambda c, d=s: f"{d[c].median():.1f} [{d[c].quantile(.25):.1f}, {d[c].quantile(.75):.1f}]"
    print(f"cases {len(s)}, without flags {len(ok)}; flags: {s['flags'].str.split(',').explode().value_counts().drop('', errors='ignore').to_dict()}")
    for c in ["delay_ms", "block_sd_ms", "block_step_sd_ms", "beat_jitter_ms", "slope_ms_per_min", "drift_total_ms", "delay_vs_rr_slope", "hr_bpm",
              "matched_share", "valid_block_share", "usable_win_share", "seg_lag_iqr_ms", "missing_frac"]:
        if c in s:
            print(f"  {c:20s} median [IQR] all: {q(c)}   unflagged: {q(c, ok) if len(ok) else '-'}")
    print(f"  usable hours: {s.usable_hours.sum():.1f} of {s.dur_min.sum() / 60:.1f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for cid, g in blocks[blocks.valid].groupby("caseid"):
        ax[0].plot(g.t_min, g.delay_ms - g.delay_ms.median(), lw=0.7, alpha=0.7)
    ax[0].set(xlabel="time in case, min", ylabel="block delay - case median, ms", ylim=(-80, 80),
              title="R -> upstroke delay per 60 s block")
    ax[1].hist(s.delay_ms.dropna(), bins=20)
    ax[1].set(xlabel="case median delay, ms", ylabel="cases", title="Delay across cases")
    ax[2].scatter(s.slope_ms_per_min, s.block_sd_ms, c=s.usable_win_share, cmap="viridis", vmin=0, vmax=1)
    ax[2].set(xlabel="drift, ms/min (Theil-Sen)", ylabel="SD of block medians, ms", title="Stability (colour: usable share)")
    fig.tight_layout()
    fig.savefig(out / "sync.png", dpi=120)
    print(f"-> {out}/summary.csv, blocks.csv, sync.png")


if __name__ == "__main__":
    main()
