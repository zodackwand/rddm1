# Exp 07, clock check (points 0-3 of the revised task), on the compact data of extract.py. Runs on the laptop.
#   python clock.py --data <extract dir> --subjects S1 S2 S3 --out <dir>
# Lag convention everywhere: L such that the wrist / PPG event happens at chest / ECG time + L.
# From beats L = clock offset + physiological delay R -> PPG front (~0.2-0.3 s at the wrist); from accelerometers L = clock offset.
import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

SEED = 31
ENV_FS = 10
TAP_FS_CHEST, TAP_FS_WRIST = 100, 32

# Accelerometer lag: windows, search range and the acceptance rule
ACC_WIN, ACC_STEP, ACC_MAX = 180, 60, 10.0
ACC_MIN_PEAK, ACC_MIN_GAP = 0.5, 0.15        # peak correlation, and its lead over the best peak >= 1 s away
ACC_PERIODIC = 0.5                           # highest secondary peak of the chest envelope autocorrelation (0.5-5 s): above = periodic motion

# Beat lag: windows, lag grid, quality = share of R-peaks with a PPG front within +-TOL of R + L
BEAT_WIN, BEAT_STEP, BEAT_MAX, GRID, TOL = 120, 60, 5.0, 0.01, 0.05
REST = {"sitting", "working", "sit", "baseline", "meditation"}  # DaLiA, PTT-PPG, WESAD

# Tracker: piecewise-linear lag with rare jumps (dynamic programming over windows).
# Cost of a step d between neighbouring windows: SLOPE_COST * |d| if |d| <= DRIFT_MAX, else JUMP_COST.
TRACKER = {"DRIFT_MAX": 0.05, "SLOPE_COST": 1.0, "JUMP_COST": 0.6}
LAGS = np.round(np.arange(-BEAT_MAX, BEAT_MAX + GRID / 2, GRID), 4)


# ---------------------------------------------------------------- beats
def quality_curve(r, p):
    """Share of R-peaks that have a PPG front within +-TOL of R + L, for every L on the grid."""
    if len(r) == 0:
        return np.zeros(len(LAGS))
    hits = np.zeros(len(LAGS))
    k = int(round(TOL / GRID))
    for x in r:
        d = p[(p > x - BEAT_MAX - TOL) & (p < x + BEAT_MAX + TOL)] - x
        if len(d) == 0:
            continue
        idx = np.round((d + BEAT_MAX) / GRID).astype(int)
        mark = np.zeros(len(LAGS) + 2 * k + 1, bool)
        for i in idx:
            mark[max(i, 0):i + 2 * k + 1] = True  # the R-peak counts once per lag even with two PPG fronts nearby
        hits += mark[k:k + len(LAGS)]
    return hits / len(r)


def beat_windows(r, p, dur, activity=None):
    rows = []
    for s0 in np.arange(0, max(dur - BEAT_WIN, 0) + 1e-9, BEAT_STEP):
        rb = r[(r >= s0) & (r < s0 + BEAT_WIN)]
        q = quality_curve(rb, p)
        rr = float(np.median(np.diff(rb))) if len(rb) > 2 else np.nan
        top = int(np.argmax(q))
        act = None
        if activity is not None:
            a = activity[int(s0):int(s0 + BEAT_WIN)]
            act = pd.Series(a).mode().iat[0] if len(a) else None
        rows.append({"t0": s0, "t_mid": s0 + BEAT_WIN / 2, "q": q, "rr": rr, "best_lag": LAGS[top], "best_q": q[top],
                     "neighbour_q": [float(q[np.argmin(np.abs(LAGS - (LAGS[top] + sgn * rr)))]) if np.isfinite(rr) else np.nan
                                     for sgn in (-1, 1)],
                     "activity": act})
    return rows


def track(Q, cfg=TRACKER):
    """Q: windows x lags quality. Maximise sum(Q) - transition costs; returns the lag index per window."""
    n = len(Q)
    D = np.abs(LAGS[:, None] - LAGS[None, :])
    T = np.where(D <= cfg["DRIFT_MAX"] + 1e-9, cfg["SLOPE_COST"] * D, cfg["JUMP_COST"])
    score, back = Q[0].copy(), np.zeros(Q.shape, int)
    for i in range(1, n):
        tot = score[None, :] - T
        back[i] = tot.argmax(1)
        score = Q[i] + tot.max(1)
    path = [int(score.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    return np.array(path[::-1])


def matched_share(r, p, lag_at):
    # Share of R-peaks with a PPG front within +-TOL of R + lag(R)
    if len(r) == 0 or len(p) == 0:
        return np.nan
    target = r + lag_at(r)
    idx = np.clip(np.searchsorted(p, target), 1, len(p) - 1)
    near = np.minimum(np.abs(p[idx - 1] - target), np.abs(p[idx] - target))
    return float(np.mean(near <= TOL))


def run_tracker(r, p, dur, activity=None, cfg=TRACKER):
    wins = beat_windows(r, p, dur, activity)
    Q = np.array([w["q"] for w in wins])
    path = track(Q, cfg)
    lags = LAGS[path]
    mids = np.array([w["t_mid"] for w in wins])
    lag_at = lambda t: np.interp(t, mids, lags)
    return wins, lags, mids, lag_at


# ---------------------------------------------------------------- accelerometers
def acc_lags(env_c, env_w):
    n = min(len(env_c), len(env_w))
    c, w = env_c[:n], env_w[:n]
    maxk = int(ACC_MAX * ENV_FS)
    rows = []
    for s0 in range(0, n - ACC_WIN * ENV_FS, ACC_STEP * ENV_FS):
        a = c[s0:s0 + ACC_WIN * ENV_FS]
        if a.std() < 1e-6:
            continue
        a = (a - a.mean()) / a.std()
        curve = []
        for k in range(-maxk, maxk + 1):
            lo, hi = s0 + k, s0 + k + ACC_WIN * ENV_FS
            if lo < 0 or hi > n:
                curve.append(np.nan)
                continue
            b = w[lo:hi]
            curve.append(float(np.mean(a * (b - b.mean()) / (b.std() + 1e-9))))
        curve = np.array(curve)
        if np.all(np.isnan(curve)):
            continue
        top = int(np.nanargmax(curve))
        far = np.abs(np.arange(-maxk, maxk + 1) - (top - maxk)) >= ENV_FS  # >= 1 s away from the top
        second = float(np.nanmax(np.where(far, curve, np.nan)))
        # Periodicity: a smooth envelope always has a high autocorrelation at short lags, so only real secondary peaks count
        ac = np.correlate(a, a, "full")[len(a) - 1:] / len(a)
        seg = ac[:int(5 * ENV_FS) + 1]
        pk, _ = find_peaks(seg)
        pk = pk[pk >= int(0.5 * ENV_FS)]
        periodic = float(seg[pk].max()) if len(pk) else 0.0
        ok = curve[top] >= ACC_MIN_PEAK and curve[top] - second >= ACC_MIN_GAP and periodic <= ACC_PERIODIC
        rows.append({"t_mid": (s0 + ACC_WIN * ENV_FS / 2) / ENV_FS, "lag": (top - maxk) / ENV_FS, "peak": float(curve[top]),
                     "gap": float(curve[top] - second), "periodic": periodic, "accepted": bool(ok)})
    return pd.DataFrame(rows)


def double_tap(x, fs):
    """Two sharp spikes 0.15-1.5 s apart with the largest combined height; returns the time of the first, heights."""
    x = np.abs(x)
    thr = np.percentile(x, 99.5)
    pk, props = find_peaks(x, height=thr, distance=int(0.1 * fs))
    best = None
    for i in range(len(pk) - 1):
        for j in range(i + 1, len(pk)):
            gap = (pk[j] - pk[i]) / fs
            if gap > 1.5:
                break
            if gap >= 0.15:
                h = props["peak_heights"][i] + props["peak_heights"][j]
                if best is None or h > best[2]:
                    best = (pk[i] / fs, gap, h)
    if best is None:
        return None
    return {"t": best[0], "gap": best[1], "height_over_p995": best[2] / (2 * thr)}


# ---------------------------------------------------------------- controls
def controls(r, p, dur, other_p, activity, cfg=TRACKER, shift_known=1.3, cyclic=420):
    out = {}
    _, lags, mids, lag_at = run_tracker(r, p, dur, activity, cfg)
    out["real"] = matched_share(r, p, lag_at)
    if other_p is not None:
        _, _, _, la = run_tracker(r, other_p, dur, None, cfg)
        out["false_pair"] = matched_share(r, other_p, la)
    pc = np.sort(np.where(p + cyclic < dur, p + cyclic, p + cyclic - dur))
    _, _, _, la = run_tracker(r, pc, dur, None, cfg)
    out["cyclic_shift"] = matched_share(r, pc, la)
    _, lags_k, _, la = run_tracker(r, p + shift_known, dur, None, cfg)
    out["known_shift_recovered_median_err"] = float(np.median(np.abs(lags_k - lags - shift_known)))
    out["known_shift_share_within_50ms"] = float(np.mean(np.abs(lags_k - lags - shift_known) <= 0.05))
    return out, lags, mids


# ---------------------------------------------------------------- synthetic test on PTT-PPG
def synthetic_ptt(data, cfg, rng, n_cases=3):
    # Per subject, sit + walk + run beat times one after another (24 min), PPG fronts moved by a known drift plus one jump
    files = sorted(glob.glob(str(Path(data) / "PTT_s*_*.npz")))
    subjects = sorted({os.path.basename(f).split("_")[1] for f in files}, key=lambda s: int(s[1:]))
    rows = []
    for s in subjects:
        r_all, p_all, t = [], [], 0.0
        for act in ["sit", "walk", "run"]:
            f = Path(data) / f"PTT_{s}_{act}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            r_all.append(d["r"] + t)
            p_all.append(d["ppg_neg"] + t)
            t += float(d["dur"])
        if not r_all:
            continue
        r, p, dur = np.concatenate(r_all), np.concatenate(p_all), t
        _, base_lags, mids, _ = run_tracker(r, p, dur, None, cfg)
        for case in range(n_cases):
            offset = rng.uniform(-3, 3)
            slope = rng.uniform(-0.02, 0.02) / 60            # s per s (up to 20 ms per minute)
            t_jump, jump = rng.uniform(0.3, 0.7) * dur, rng.choice([-1, 1]) * rng.uniform(0.3, 1.5)
            f_true = lambda x: offset + slope * x + jump * (x >= t_jump)
            _, lags, mids2, _ = run_tracker(r, p + f_true(p), dur, None, cfg)
            err = lags - base_lags - f_true(mids2)
            rows.append({"subject": s, "case": case, "offset": offset, "slope_ms_min": slope * 60000, "jump": jump,
                         "median_abs_err_ms": 1000 * float(np.median(np.abs(err))),
                         "share_within_50ms": float(np.mean(np.abs(err) <= 0.05))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def figure_subject(s, d, wins, lags, mids, acc, taps, path, args_dataset="DaLiA"):
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    ax = axes[0]
    acts = d["activity_1hz"]
    for i0 in range(0, len(acts), 60):
        if acts[i0] in REST:
            ax.axvspan(i0 / 60, (i0 + 60) / 60, color="0.92", lw=0)
    best = np.array([w["best_lag"] for w in wins])
    ax.plot(mids / 60, best, ".", color="0.6", ms=4, label="beats: best lag in window")
    ax.plot(mids / 60, lags, "-", color="C0", lw=1.5, label="beats: tracker")
    if len(acc):
        a = acc[acc["accepted"]]
        ax.plot(a["t_mid"] / 60, a["lag"], "o", color="C3", ms=4, label="ACC: accepted windows")
        a = acc[~acc["accepted"]]
        ax.plot(a["t_mid"] / 60, a["lag"], "o", mfc="none", color="C3", ms=3, alpha=0.4, label="ACC: rejected")
    for k, (t, lag) in taps.items():
        if lag is not None:
            ax.plot(t / 60, lag, "k*", ms=14, label=f"double tap ({k})")
    ax.set_ylabel("lag, s (wrist/PPG later than chest/ECG)")
    ax.set_ylim(-5.5, 5.5)
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.set_title(f"{args_dataset} {s}: clock lag from accelerometers and from beats (grey = rest: sitting, working)")
    Q = np.array([w["q"] for w in wins]).T
    axes[1].imshow(Q, aspect="auto", origin="lower", extent=[mids[0] / 60, mids[-1] / 60, LAGS[0], LAGS[-1]], cmap="viridis")
    axes[1].plot(mids / 60, lags, "w-", lw=0.8)
    axes[1].set_ylabel("lag, s")
    axes[1].set_xlabel("minutes")
    axes[1].set_title("beat quality curve per 2 min window: share of R-peaks with a PPG front within 50 ms of R + lag (white = tracker)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--subjects", nargs="*", default=["S1", "S2", "S3"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--dataset", default="DaLiA", help="DaLiA or WESAD (file prefix of extract.py)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    syn = synthetic_ptt(args.data, TRACKER, rng)
    syn.to_csv(out / "synthetic_ptt.csv", index=False)
    print("synthetic PTT-PPG:", syn[["median_abs_err_ms", "share_within_50ms"]].describe().round(3).to_string(), flush=True)

    # PTT-PPG controls, per record
    ptt_rows = []
    files = sorted(glob.glob(str(Path(args.data) / "PTT_s*_*.npz")))
    for i, f in enumerate(files):
        d = np.load(f)
        other = np.load(files[(i + 3) % len(files)])["ppg_neg"]  # another subject's record
        c, lags, _ = controls(d["r"], d["ppg_neg"], float(d["dur"]), other, None, cyclic=180)
        ptt_rows.append({"record": os.path.basename(f)[4:-4], "lag_median": float(np.median(lags)), **c})
    ptt = pd.DataFrame(ptt_rows)
    ptt.to_csv(out / "controls_ptt.csv", index=False)
    if args.synthetic_only:
        print(ptt.round(3).to_string())
        return

    info = json.load(open(Path(args.data) / "extract_info.json"))
    dal_rows, summary = [], {}
    loaded = {s: np.load(Path(args.data) / f"{args.dataset}_{s}.npz") for s in args.subjects}
    for i, s in enumerate(args.subjects):
        d = loaded[s]
        r, p, dur = d["r"], d["ppg_pos"], float(d["dur"])
        other = loaded[args.subjects[(i + 1) % len(args.subjects)]]["ppg_pos"]
        wins, lags, mids, lag_at = run_tracker(r, p, dur, d["activity_1hz"])
        c, _, _ = controls(r, p, dur, other, d["activity_1hz"])
        rest_r = np.array([x for x in r if str(d["activity_1hz"][min(int(x), len(d["activity_1hz"]) - 1)]) in REST])
        c["real_rest"] = matched_share(rest_r, p, lag_at)
        acc = acc_lags(d["env_chest"], d["env_wrist"])
        acc.to_csv(out / f"acc_lags_{s}.csv", index=False)
        taps = {}
        for end in ["start", "end"]:
            tc = double_tap(d[f"tap_chest_{end}"], TAP_FS_CHEST)
            tw = double_tap(d[f"tap_wrist_{end}"], TAP_FS_WRIST)
            t0c = 0.0 if end == "start" else float(d["tap_chest_end_t0"])
            t0w = 0.0 if end == "start" else float(d["tap_wrist_end_t0"])
            lag = (tw["t"] + t0w) - (tc["t"] + t0c) if tc and tw else None
            taps[end] = ((tc["t"] + t0c) if tc else 0.0, lag)
            summary.setdefault(s, {})[f"tap_{end}"] = {"chest": tc, "wrist": tw, "lag_s": lag}
        pd.DataFrame([{"t_mid": w["t_mid"], "best_lag": w["best_lag"], "best_q": w["best_q"], "rr": w["rr"],
                       "q_minus_rr": w["neighbour_q"][0], "q_plus_rr": w["neighbour_q"][1], "activity": w["activity"],
                       "tracker_lag": l} for w, l in zip(wins, lags)]).to_csv(out / f"beat_lags_{s}.csv", index=False)
        np.save(out / f"quality_{s}.npy", np.array([w["q"] for w in wins], dtype=np.float32))
        figure_subject(s, d, wins, lags, mids, acc, taps, out / f"fig_clock_{s}.png", args.dataset)
        a = acc[acc["accepted"]]
        if len(a) >= 3:
            al = np.interp(mids, a["t_mid"], a["lag"])
            inside = (mids > a["t_mid"].min()) & (mids < a["t_mid"].max())
            diff = lags[inside] - al[inside]
            rr = np.array([w["rr"] for w in wins])[inside]
            summary[s]["beat_minus_acc"] = {"median": float(np.median(diff)), "q25": float(np.percentile(diff, 25)),
                                            "q75": float(np.percentile(diff, 75)),
                                            "corr_beat_acc": float(np.corrcoef(lags[inside], al[inside])[0, 1]),
                                            "corr_diff_rr": float(np.corrcoef(diff, rr)[0, 1])}
        summary[s] |= {"extract": info.get(f"{args.dataset}_{s}", info.get(s)), "acc_windows": len(acc), "acc_accepted": int(len(a)),
                       "acc_lag_median": float(a["lag"].median()) if len(a) else None,
                       "beat_tracker_lag_median": float(np.median(lags)),
                       "beat_tracker_lag_range": [float(lags.min()), float(lags.max())]}
        dal_rows.append({"subject": s, **c})
    dal = pd.DataFrame(dal_rows)
    dal.to_csv(out / "controls_dalia.csv", index=False)
    with open(out / "clock_summary.json", "w") as f:
        json.dump({"tracker": TRACKER, "summary": summary}, f, indent=2, default=str)
    print(dal.round(3).to_string())
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
