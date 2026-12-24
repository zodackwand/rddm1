# Exp 08b stage 3 (CPU): bits about beat time and shape recovered from generator samples.
#   python stage3.py --work ../exp08_flow_uncertainty/work --windows-only --out results/stage3
#       writes windows_to_sample.csv: the validation and test windows the generators must sample (50 samples each)
#   python stage3.py --work ... --samples a.npz,b.npz --out results/stage3
# Sample file (.npz), one per model x steps:
#   samples (W, S, 512) float16/32: generated ECG windows (4 s, 128 Hz), S = 50
#   rec (W,), t0 (W,), role (W,) 'val'/'test': rows of windows_to_sample.csv (subject optional, checked if given)
#   shift_k (W,) optional: PPG shift used (samples); the ECG truth is always at t0
#   model (str), steps (int): labels
# Per window: time = phase of the window centre in the RR interval of each sample's detected R-peaks -> wrapped
# Gaussian KDE (bandwidth h) + uniform share eps; shape = beat cut at the sample's detected R nearest the true central R
# (within 150 ms, else at the true R), PCA (training people) per region -> Gaussian KDE (bandwidth b x training
# covariance) mixed with the prior (eps). Prior for shape: KDE of training-people targets (bandwidth on validation).
# h, b, eps are chosen on the validation windows of the same file; test people only for the final numbers.
# Next to the bits: F1 at 50 / 150 ms, r, HR error (mean over the first 5 samples), steps.
import argparse
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infolib import (BITS_COLS, BEAT, LN2, N, REGIONS, WIN, RegionPCA, all_windows, beat_at, detect_generated,  # noqa: E402
                     ecg_window, merge_bits, people_ci, phase_of, region_cols, window_metrics, window_targets, wrap, zs)

PAIR_TOL = 0.15
H_GRID = np.geomspace(0.003, 0.3, 15)
B_GRID = np.geomspace(0.03, 2.0, 14)
EPS_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.6, 0.9, 1.0]  # 1.0 = ignore the samples (0 bits)
N_METRIC = 5
N_PRIOR = 3000


def per_window(args):
    """Detect beats in every sample; phase and beat scores' raw material; metrics on the first samples."""
    samples, ecg, r = args
    rin = r[(r >= 0) & (r < WIN)]
    c_true = rin[np.argmin(np.abs(rin - WIN / 2))]
    ph, bts, mets = [], [], []
    for k, y in enumerate(samples):
        y = zs(y.astype(float))
        det = detect_generated(y) if y.std() > 0 else np.zeros(0)
        ph.append(phase_of(det)[0])
        near = det[np.abs(det - c_true) <= PAIR_TOL] if len(det) else det
        b = near[np.argmin(np.abs(near - c_true))] if len(near) else c_true
        bt = beat_at(y, b)
        bts.append(bt if bt is not None else beat_at(y, c_true))
        if k < N_METRIC:
            mets.append(window_metrics(y, ecg, rin)[0])
    return np.array(ph), np.array(bts), pd.DataFrame(mets).mean().to_dict()


def time_logp(phi, ph_s, h, eps):
    """log2 density at the true phase; samples without a phase count as uniform."""
    out = np.zeros(len(phi))
    for i, (p, s) in enumerate(zip(phi, ph_s)):
        s = s[np.isfinite(s)]
        share = len(s) / max(len(ph_s[i]), 1)
        kde = 0.0
        if len(s):
            d = wrap(p - s)
            kde = np.mean(sum(np.exp(-0.5 * ((d + k) / h) ** 2) for k in range(-2, 3)) / (h * np.sqrt(2 * np.pi)))
        out[i] = np.log2((1 - eps) * (share * kde + (1 - share)) + eps)
    return out


def kde_logpdf(z, pts, cov):
    """log density of a Gaussian KDE with kernel covariance cov; z (n, d), pts (n, S, d) per window or (S, d) shared."""
    L = np.linalg.cholesky(cov)
    Li = np.linalg.inv(L)
    d = z.shape[-1]
    diff = (z[:, None, :] - (pts if pts.ndim == 3 else pts[None])) @ Li.T
    lp = -0.5 * (diff ** 2).sum(-1) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)
    return logsumexp(lp, axis=1) - np.log(lp.shape[1])


def shape_bits(z, zs_, prior_lp, cov, b, eps):
    lk = kde_logpdf(z, zs_, b ** 2 * cov)
    return (np.logaddexp(np.log1p(-eps) + lk, np.log(eps) + prior_lp) - prior_lp) / LN2


def load_samples(path, W):
    f = np.load(path, allow_pickle=True)
    df = pd.DataFrame({"rec": f["rec"].astype(int), "t0": f["t0"].astype(float), "role": f["role"].astype(str)})
    m = df.merge(W, on=["rec", "t0"], how="left", suffixes=("", "_w"))
    assert m.subject.notna().all(), f"{path}: windows not in windows_to_sample.csv"
    assert (m.role == m.role_w).all(), f"{path}: role mismatch"
    if "subject" in f:
        assert (m.subject.to_numpy() == f["subject"].astype(str)).all(), f"{path}: subject mismatch"
    label = f"{f['model']}" if "model" in f else Path(path).stem
    steps = int(f["steps"]) if "steps" in f else -1
    return f["samples"], m, label, steps


def fake_files(records, W, out, seed=0, S=50):
    """Local test only: 'shift20' = true ECG moved by N(0, 20 ms) per sample + noise; 'prior' = other people's ECG."""
    rng = np.random.default_rng(seed)
    rows = W[W.role.isin(["val", "test"])].reset_index(drop=True)
    pool = W[W.role == "train"].sample(500, random_state=seed)
    paths = []
    for name in ("shift20", "prior"):
        smp = np.zeros((len(rows), S, N), np.float16)
        for i, w in enumerate(rows.itertuples()):
            ecg, _ = ecg_window(records[w.rec], w.t0)
            for s in range(S):
                if name == "shift20":
                    y = np.roll(ecg, int(round(rng.normal(0, 0.02) * 128))) * rng.uniform(0.8, 1.2) + 0.1 * rng.standard_normal(N)
                else:
                    p = pool.iloc[rng.integers(len(pool))]
                    y, _ = ecg_window(records[p.rec], p.t0)
                smp[i, s] = y
        p = Path(out) / f"fake_{name}.npz"
        np.savez(p, samples=smp, rec=rows.rec.to_numpy(), t0=rows.t0.to_numpy(), role=rows.role.to_numpy(),
                 subject=rows.subject.to_numpy(), model=name, steps=0)
        paths.append(str(p))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--samples", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows-only", action="store_true")
    ap.add_argument("--fake", action="store_true", help="local test: make two fake sample files and score them")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    records = pickle.load(open(Path(a.work) / "records.pkl", "rb"))["records"]
    W = all_windows(records, a.work)
    W[W.role.isin(["val", "test"])].to_csv(out / "windows_to_sample.csv", index=False)
    if a.windows_only:
        print(f"{out / 'windows_to_sample.csv'}: {W.role.value_counts().to_dict()}")
        return
    files = fake_files(records, W, out) if a.fake else a.samples.split(",")

    # Training-people PCA (same table and rule as stage 2) and the shape prior
    tr = W[W.role == "train"]
    phi_tr, _, beats_tr, ok_tr = window_targets(records, tr)
    pca = RegionPCA().fit(beats_tr[ok_tr])
    Ztr = pca.transform(beats_tr[ok_tr])
    prior_pts = Ztr[np.random.default_rng(3).choice(len(Ztr), min(N_PRIOR, len(Ztr)), replace=False)]
    covs = {k: np.cov(Ztr[:, region_cols(k)].T) for k in REGIONS}

    rows, mets = [], []
    for path in files:
        smp, m, label, steps = load_samples(path, W)
        phi, _, beats, ok = window_targets(records, m)
        Z = pca.transform(beats)
        jobs = [(smp[i], *ecg_window(records[w.rec], w.t0)) for i, w in enumerate(m.itertuples())]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(per_window, jobs, chunksize=8))
        ph_s = [r[0] for r in res]
        Zs = np.stack([pca.transform(r[1]) for r in res])      # (W, S, 9)
        met = pd.DataFrame([r[2] for r in res])
        va, te = (m.role == "val").to_numpy() & ok, (m.role == "test").to_numpy() & ok
        # time: h, eps on validation
        grid = [(np.mean(time_logp(phi[va], [ph_s[i] for i in np.where(va)[0]], h, e)), h, e) for h in H_GRID for e in EPS_GRID]
        _, h, e = max(grid)
        res_t = {"time": (time_logp(phi[te], [ph_s[i] for i in np.where(te)[0]], h, e), f"h={h:.4f} eps={e:g}")}
        for k in REGIONS:
            cs = region_cols(k)
            plp = {}
            b0 = max(B_GRID, key=lambda b: np.mean(kde_logpdf(Z[va][:, cs], prior_pts[:, cs], b ** 2 * covs[k])))
            for nm, mask in (("va", va), ("te", te)):
                plp[nm] = kde_logpdf(Z[mask][:, cs], prior_pts[:, cs], b0 ** 2 * covs[k])
            grid = [(np.mean(shape_bits(Z[va][:, cs], Zs[va][:, :, cs], plp["va"], covs[k], b, e)), b, e) for b in B_GRID for e in EPS_GRID]
            _, b, e = max(grid)
            res_t[k] = (shape_bits(Z[te][:, cs], Zs[te][:, :, cs], plp["te"], covs[k], b, e), f"b={b:.3f} eps={e:g} prior_b={b0:.3f}")
        mt = m[te].reset_index(drop=True)
        for t, (bits, note) in res_t.items():
            g = mt.assign(bits=bits)
            for ds, gg in [("all", g)] + list(g.groupby("dataset")):
                rows.append({"stage": 3, "dataset": ds, "condition": label, "activity": "all", "sd_ms": np.nan, "target": t,
                             "estimator": "samples_kde", "n_windows": len(gg), **people_ci(gg, "bits"), "note": f"steps={steps} {note}"})
        mm = met[te].assign(subject=m.subject[te].to_numpy())
        mets.append({"condition": label, "steps": steps,
                     **{c: people_ci(mm, c)["bits_mean"] for c in ("f1_50ms", "f1_150ms", "pearson", "hr_err")}})
        print(label, {t: round(float(v[0].mean()), 3) for t, v in res_t.items()}, mets[-1], flush=True)
    pd.DataFrame(rows).reindex(columns=BITS_COLS).to_csv(out / "bits.csv", index=False)
    pd.DataFrame(mets).to_csv(out / "metrics.csv", index=False)
    if out.parent.name == "results":
        merge_bits(out.parent)


if __name__ == "__main__":
    main()
