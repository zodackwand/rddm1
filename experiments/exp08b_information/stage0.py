# Exp 08b stage 0: the ruler on synthetic PPG-ECG pairs with known information about time and shape (CPU).
#   python stage0.py --out results/stage0          full run (~minutes on a laptop CPU)
#   python stage0.py --out /tmp/s0 --quick         small, to test the code
# Generator (per window, 4 s at 128 Hz, RR = 1 s for everyone so that the window std does not depend on the phase):
#   phase phi ~ U(0, 1) on the 128-sample lattice; R at t_mid - phi + k.
#   ECG beat = fixed template + sum_j s_j b_j, s ~ N(0, I_9) (person mean N(0, 0.5 I) + window N(0, 0.5 I)),
#     3 basis bumps per region (P, QRS, ST-T), orthogonal to the template inside their region; white noise 0.01.
#   PPG pulse at R + delay_person + eps_window: delay_person ~ N(0.25, 10 ms), eps ~ N(0, sig_t); all beats of a
#     window share eps. With probability miss the whole PPG is shifted by U(0, 1 s) instead (beat lost, looks normal).
#   PPG pulse shape = template + sum_j c_j g_j with c = s + n, n ~ N(0, 1/snr) per region.
# Truth: time  I = -h((1 - miss) WrappedNormal(sqrt(sig_t^2 + tau^2)) + miss U) on the unit circle;
#        shape I(z_region; c), z = PCA scores of the z-scored beat, exact Gaussian formula with the fitted PCA.
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infolib import (BEAT, BITS_COLS, FS, HALF0, LN2, N, REGIONS, T_MID, WIN, RegionPCA, central_beat, fit_time, pulse_at, time_x,  # noqa: E402
                     gauss_shape, merge_bits, mmg_bits, people_ci, phase_of, region_cols, time_bits, train_mmg, zs)
from exp07 import ppg_upstrokes  # noqa: E402
from infolib import N_PC as N_PC_, wrap  # noqa: E402
from scipy import stats  # noqa: E402

RR = 1.0
DELAY, TAU = 0.25, 0.010
SIG_E, SIG_P = 0.01, 0.005
PAD = 1.0                          # s of signal on both sides, for the upstroke detector
N_PPG_PC = 12
# name, sig_t (s), miss, snr per region (P, QRS, ST-T), PPG independent of ECG, shuffled pairs
SCEN = [("A", 0.015, 0.0, (4, 8, 2), False, False),
        ("B", 0.030, 0.1, (1, 2, 0.5), False, False),
        ("C", 0.060, 0.0, (0.25, 0.5, 0.12), False, False),
        ("D", 0.120, 0.2, (2, 4, 1), False, False),
        ("E_indep", 0.030, 0.0, (4, 8, 2), True, False),
        ("F_shuffled", 0.015, 0.0, (4, 8, 2), False, True)]


def g(t, m, s):
    return np.exp(-0.5 * ((t - m) / s) ** 2)


FINE = np.arange(-0.6, 0.9, 1 / 2048)  # beat time grid for the basis functions (s from R)


def ecg_parts():
    base = 0.15 * g(FINE, -0.16, 0.025) + g(FINE, 0, 0.010) - 0.15 * g(FINE, 0.025, 0.008) + 0.3 * g(FINE, 0.25, 0.045)
    bumps = {"P": [(-0.21, 0.015), (-0.16, 0.015), (-0.11, 0.015)],
             "QRS": [(-0.02, 0.008), (0.0, 0.008), (0.02, 0.008)],
             "STT": [(0.13, 0.035), (0.25, 0.035), (0.36, 0.035)]}
    basis = []
    for k, (a, b) in REGIONS.items():
        lo, hi = (a - HALF0) / FS, (b - HALF0) / FS
        ind = ((FINE >= lo) & (FINE < hi)).astype(float)
        Q = np.linalg.qr(np.c_[base * ind, ind])[0]
        for m, s in bumps[k]:
            v = g(FINE, m, s) * ind
            v -= Q @ (Q.T @ v)
            basis.append(0.05 * v / np.abs(v).max())
    return base, np.array(basis)


def ppg_parts():
    up = 1 / (1 + np.exp(-FINE / 0.03)) * np.exp(-np.clip(FINE, 0, None) / 0.4)
    basis = np.array([0.04 * g(FINE, m, 0.012) for m in np.linspace(0.2, 0.58, 9)])  # after the systolic peak: does not move the upstroke detector
    return up, basis


def at(fun_grid, tau):
    return np.interp(tau, FINE, fun_grid, left=0.0, right=0.0)


def make(sc, people, wpp, rng):
    name, sig_t, miss, snr, indep, _ = sc
    base, B = ecg_parts()
    pbase, G = ppg_parts()
    snr9 = np.repeat(snr, 3)
    t = np.arange(int((WIN + 2 * PAD) * FS)) / FS - PAD
    rows, ecgs, ppgs = [], [], []
    for p in people:
        d_p = DELAY + TAU * rng.standard_normal()
        m_p = np.sqrt(0.5) * rng.standard_normal(9)
        for w in range(wpp):
            phi = rng.random()  # continuous; the ECG is drawn at R rounded to the 128 Hz lattice, the PPG at the exact R
            s = m_p + np.sqrt(0.5) * rng.standard_normal(9)
            c = (rng.standard_normal(9) if indep else s) + rng.standard_normal(9) / np.sqrt(snr9)
            r = T_MID - phi + RR * np.arange(-4, 6)
            r = r[(r > -PAD - 0.5) & (r < WIN + PAD + 0.5)]
            r_lat = np.round(r * FS) / FS
            lost = rng.random() < miss
            if indep:
                shift = rng.uniform(0, RR)
            elif lost:
                shift = rng.uniform(0, RR)
            else:
                shift = d_p + sig_t * rng.standard_normal()
            ecg = np.zeros_like(t); ppg = np.zeros_like(t)
            shape_e = base + s @ B
            shape_p = pbase + c @ G
            for b in r_lat:
                ecg += at(shape_e, t - b)
            for b in (r if not (indep or lost) else r - d_p) + shift:
                ppg += at(shape_p, t - b)
            ecg += SIG_E * rng.standard_normal(len(t))
            ppg += SIG_P * rng.standard_normal(len(t))
            o = shift if not (indep or lost) else shift - d_p   # pulse time - R
            rows.append({"subject": p, "phi": phi, "lost": lost, "r": r, "r_lat": r_lat, "c": c, "s": s, "o": o})
            ecgs.append(ecg); ppgs.append(ppg)
    return rows, np.array(ecgs), np.array(ppgs), t


def features(rows, ecgs, ppgs, t):
    """Per window: true targets from the ECG window, PPG features (B2 phase, aligned mean pulse) from the PPG window."""
    i0 = int(PAD * FS)
    out = []
    for row, ecg_l, ppg_l in zip(rows, ecgs, ppgs):
        ecg = zs(ecg_l[i0:i0 + N])
        r, rl = row["r"], row["r_lat"]
        beat, _ = central_beat(ecg, rl[(rl >= 0) & (rl < WIN)])
        phi, rr = phase_of(r)
        up = ppg_upstrokes(ppg_l, FS) - PAD
        up = up[(up >= -0.5) & (up < WIN + 0.5)]
        ppg = zs(ppg_l[i0:i0 + N])
        pulses = [pulse_at(ppg, u) for u in up if u - 0.1 >= 0 and u + 0.6 <= WIN]
        out.append({"subject": row["subject"], "phi": phi, "o": row["o"], "c": row["c"], "rr": rr, "beat": beat, "up": up, "ecg_std": ecg_l[i0:i0 + N].std(),
                    "pulse": np.mean(pulses, 0) if pulses else np.zeros(90)})
    return out


def time_truth(sig, miss):
    e = np.linspace(-0.5, 0.5, 200001)[:-1]
    p = sum(np.exp(-0.5 * ((e + k) / sig) ** 2) for k in range(-3, 4)) / (sig * math.sqrt(2 * math.pi))
    p = (1 - miss) * p + miss
    return float(np.mean(p * np.log2(p)))


def shape_model(pca, snr, std0):
    """z_k = P_k (B_k s + e) / std0 (beat on the 128 Hz lattice), c = s + n, s ~ N(0, I):
    returns per region A_k, noise cov R_k and K = (I + Sigma_n)^-1 (E[s | c] = K c)."""
    _, Bf = ecg_parts()
    lat = (np.arange(BEAT) - HALF0) / FS
    Bs = np.array([np.interp(lat, FINE, b) for b in Bf]).T / std0
    K = np.linalg.inv(np.eye(9) + np.diag(1 / np.repeat(snr, 3)))
    return {k: (pca.parts[k][1] @ Bs[a:b], (SIG_E / std0) ** 2 * np.eye(N_PC_)) for k, (a, b) in REGIONS.items()}, K


def realized_truth(X, sc, pca, std0, mz):
    """The true log2 p(target | PPG) / p(target) under the generator, on the test windows themselves (removes the
    sampling noise of the test set from the comparison)."""
    name, sig_t, miss, snr, indep, shuffled = sc
    n = len(X["phi"])
    if indep or shuffled:
        return {k: np.zeros(n) for k in ["time", *REGIONS]}
    sig = math.hypot(sig_t, TAU)
    e = wrap(X["o"] - DELAY)
    wn = sum(np.exp(-0.5 * ((e + k) / sig) ** 2) for k in range(-3, 4)) / (sig * math.sqrt(2 * math.pi))
    out = {"time": np.log2((1 - miss) * wn + miss)}
    parts, K = shape_model(pca, snr, std0)
    for k, (A, R) in parts.items():
        z = X["Z"][:, region_cols(k)] - mz[region_cols(k)]
        lc = stats.multivariate_normal(np.zeros(len(A)), A @ (np.eye(9) - K) @ A.T + R).logpdf(z - X["c"] @ K.T @ A.T)
        l0 = stats.multivariate_normal(np.zeros(len(A)), A @ A.T + R).logpdf(z)
        out[k] = (lc - l0) / LN2
    return out


def shape_truth(pca, snr, std0, indep):
    """I(z_k; c) for z_k = P_k (B_k s + e) / std0 (beat on the 128 Hz lattice), c = s + n."""
    if indep:
        return {k: 0.0 for k in REGIONS}
    _, Bf = ecg_parts()
    lat = (np.arange(BEAT) - HALF0) / FS
    Bs = np.array([np.interp(lat, FINE, b) for b in Bf]).T / std0   # (90, 9)
    Sn = np.diag(1 / np.repeat(snr, 3))
    post = np.eye(9) - np.linalg.inv(np.eye(9) + Sn)
    out = {}
    for k, (a, b) in REGIONS.items():
        A = pca.parts[k][1] @ Bs[a:b]
        R = (SIG_E / std0) ** 2 * np.eye(len(A))
        out[k] = float(0.5 * np.log2(np.linalg.det(A @ A.T + R) / np.linalg.det(A @ post @ A.T + R)))
    return out


def table(feats, pop):
    """Arrays for one split: phase target, B2 prediction, PPG feature vector, beats."""
    phi = np.array([f["phi"] for f in feats])
    ph, rh = [], []
    for f in feats:
        a, b = phase_of(f["up"] - pop)
        ph.append(a); rh.append(b)
    ph, rh = np.array(ph), np.array(rh)
    return phi, ph, rh


def run(sc, a, rng, dev):
    name, sig_t, miss, snr, indep, shuffled = sc
    n_tr, n_va, n_te, wpp = (60, 20, 60, 20) if a.quick else (200, 50, 200, 30)
    people = {"train": [f"tr{i}" for i in range(n_tr)], "val": [f"va{i}" for i in range(n_va)], "test": [f"te{i}" for i in range(n_te)]}
    D = {}
    for sp, pp in people.items():
        rows, e, p, t = make(sc, pp, wpp, rng)
        D[sp] = features(rows, e, p, t)
    # population delay from training people: the generator's 0.25 s corrected by the median B2 error on training
    # windows (absorbs the upstroke detector's own offset)
    errs = []
    for f in D["train"]:
        phi_hat, _ = phase_of(f["up"] - DELAY)
        if np.isfinite(phi_hat):
            errs.append(((f["phi"] - phi_hat + 0.5) % 1 - 0.5) * RR)
    pop = DELAY - float(np.median(errs))  # = DELAY + median offset: estimated on training people only
    pca = RegionPCA().fit(np.array([f["beat"] for f in D["train"]]))
    ppg_mu = np.mean([f["pulse"] for f in D["train"]], 0)
    _, _, vt = np.linalg.svd(np.array([f["pulse"] for f in D["train"]]) - ppg_mu, full_matrices=False)
    X = {}
    for sp, feats in D.items():
        phi, ph, rh = table(feats, pop)
        Z = pca.transform(np.array([f["beat"] for f in feats]))
        P = (np.array([f["pulse"] for f in feats]) - ppg_mu) @ vt[:N_PPG_PC].T
        ok = np.isfinite(ph)
        Fv = np.c_[np.where(ok, np.cos(2 * np.pi * np.nan_to_num(ph)), 0), np.where(ok, np.sin(2 * np.pi * np.nan_to_num(ph)), 0),
                   np.nan_to_num(rh), P]
        Xt = time_x(phi, rng)
        subj = np.array([f["subject"] for f in feats])
        if shuffled:  # break the PPG-ECG pairs inside every split, in training too
            perm = rng.permutation(len(feats))
            ph, rh, Fv = ph[perm], rh[perm], Fv[perm]
        X[sp] = dict(phi=phi, ph=ph, rh=rh, Z=Z, F=Fv, Xt=Xt, subj=subj, o=np.array([f["o"] for f in feats]),
                     c=np.array([f["c"] for f in feats]))
    std0 = float(np.mean([f["ecg_std"] for f in D["train"]]))
    truth = {"time": time_truth(math.hypot(sig_t, TAU), miss if not indep else 1.0) if not shuffled else 0.0}
    truth |= shape_truth(pca, snr, std0, indep or shuffled)
    theory = math.log2(RR / (4.13 * math.hypot(sig_t, TAU))) if not (indep or shuffled) else 0.0
    te = X["test"]
    real = realized_truth(te, sc, pca, std0, X["train"]["Z"].mean(0))
    res = []

    def add(target, est, bits, note=""):
        df = pd.DataFrame({"subject": te["subj"], "b": bits, "t": real[target]})
        tr_ = people_ci(df, "t")
        res.append({"truth_sample": tr_["bits_mean"], "stage": 0, "dataset": "synthetic", "condition": name, "activity": "", "sd_ms": round(sig_t * 1000),
                    "target": target, "estimator": est, "n_windows": len(bits), **people_ci(df, "b"),
                    "truth": truth[target], "theory": theory if target == "time" else np.nan, "note": note})

    # (a) time: B2 + Gaussian + uniform, parameters fitted on training people
    tp = fit_time(X["train"]["phi"], X["train"]["ph"], X["train"]["rh"])
    add("time", "gauss", time_bits(te["phi"], te["ph"], te["rh"], tp),
        f"mu={tp['mu']*1000:.1f}ms sigma={tp['sigma']*1000:.1f}ms pi={tp['pi']:.3f}")
    # (a) shape: ridge + Gaussian per region
    for k in REGIONS:
        cs = region_cols(k)
        b, al = gauss_shape(X["train"]["F"], X["train"]["Z"][:, cs], X["val"]["F"], X["val"]["Z"][:, cs], te["F"], te["Z"][:, cs])
        add(k, "gauss", b, f"alpha={al:g}")
    # (b) MMG on the same PPG feature vector
    it = 1500 if a.quick else a.iters
    for k in ["time", *REGIONS]:
        tgt = "Xt" if k == "time" else "Z"
        sl = slice(None) if k == "time" else region_cols(k)
        net = train_mmg(X["train"][tgt][:, sl], X["train"]["F"], X["val"][tgt][:, sl], X["val"]["F"], "vec", iters=it, dev=dev, seed=0)
        ld, orth = mmg_bits(net, te[tgt][:, sl], te["F"], K=48 if a.quick else 64, M=4 if a.quick else 8, dev=dev)
        add(k, "mmg_lossdiff", ld, f"best_val_iter={min(net.hist, key=lambda h: h[2])[0]}")
        add(k, "mmg_orth", orth)
    print(pd.DataFrame(res)[["condition", "target", "estimator", "bits_mean", "ci_lo", "ci_hi", "truth_sample", "truth"]].round(3).to_string(index=False), flush=True)
    return res, {"scenario": name, "pop_delay": pop, "std0": std0, "pca_explained": pca.explained(), "time_fit": tp}


def fig1(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ests = [("gauss", "(a) Gaussian", "#1f77b4", "o"), ("mmg_lossdiff", "(b) MMG, loss difference", "#d62728", "s"),
            ("mmg_orth", "(b') MMG, orthogonal", "#7f7f7f", "^")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (tgts, title) in zip(axes, [(["time"], "time (phase)"), (list(REGIONS), "shape: P, QRS, ST-T")]):
        sub = df[df.target.isin(tgts)]
        hi = max(sub.truth_sample.max(), sub.bits_mean.max()) + 0.4
        ax.fill_between([-0.5, hi], [-0.7, hi - 0.2], [-0.3, hi + 0.2], color="0.9", label="±0.2 bit")
        ax.plot([-0.5, hi], [-0.5, hi], color="0.5", lw=0.8)
        for k, (e, lab, col, mk) in enumerate(ests):
            s = sub[sub.estimator == e]
            ax.errorbar(s.truth_sample + (k - 1) * 0.03, s.bits_mean, yerr=[s.bits_mean - s.ci_lo, s.ci_hi - s.bits_mean], fmt=mk,
                        color=col, ms=5, lw=1, label=lab)
        ax.set_xlabel("truth on the same test windows, bits"); ax.set_ylabel("measured, bits (mean over test people, 95% CI)")
        ax.set_title(title); ax.set_xlim(-0.3, hi); ax.set_ylim(-0.6, hi)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Fig. 1. Stage 0: measured vs true information, synthetic PPG-ECG (E, F: no information)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results/stage0"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--only", default="", help="comma-separated scenario names")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, meta = [], []
    for k, sc in enumerate(SCEN):
        if a.only and sc[0] not in a.only.split(","):
            continue
        r, m = run(sc, a, np.random.default_rng(100 + k), dev)
        rows += r; meta.append(m)
    df = pd.DataFrame(rows).reindex(columns=BITS_COLS)
    df["error"] = df.bits_mean - df.truth_sample          # estimator error on the same windows (criterion)
    df["error_vs_expected"] = df.bits_mean - df.truth     # includes the sampling noise of the test set
    df.to_csv(out / "bits.csv", index=False)
    pd.DataFrame(meta).to_json(out / "meta.json", orient="records", indent=1)
    fig1(df, out / "fig1_synthetic.png")
    main_est = df[df.estimator.isin(["gauss", "mmg_lossdiff"])]
    bad = main_est[main_est.error.abs() > 0.2]
    print("\nmax |error| vs truth on the same windows:", main_est.groupby("estimator").error.apply(lambda e: e.abs().max()).round(3).to_dict())
    print("max |error| vs expected truth:", main_est.groupby("estimator").error_vs_expected.apply(lambda e: e.abs().max()).round(3).to_dict())
    print("controls (E, F):", df[df.condition.isin(["E_indep", "F_shuffled"])].groupby("estimator").bits_mean.apply(lambda e: e.abs().max()).round(3).to_dict())
    print("STAGE 0:", "PASS" if bad.empty else "FAIL\n" + bad[["condition", "target", "estimator", "bits_mean", "truth_sample", "error"]].round(3).to_string(index=False))
    if out.parent.name == "results":
        merge_bits(out.parent)


if __name__ == "__main__":
    main()
