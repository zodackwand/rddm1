# Exp 08b shared pieces: split, targets (phase, beat shape), estimators (Gaussian, MMG), people statistics.
# Nothing here is tuned on the test people.
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
EXP08 = HERE.parent / "exp08_flow_uncertainty"
sys.path.insert(0, str(EXP08))
from common import FS, N, TEMPLATE, WIN, zs, window_metrics  # noqa: E402,F401
from exp07 import detect_generated  # noqa: E402,F401

T_MID = WIN / 2                       # s, the window centre
HALF0 = int(round(-TEMPLATE[0] * FS))  # 32 samples before R
BEAT = int(round((TEMPLATE[1] - TEMPLATE[0]) * FS))  # 90 samples, R at index 32
REGIONS = {"P": (0, 24), "QRS": (24, 40), "STT": (40, 90)}  # samples of the beat: -0.25..-0.06, -0.06..0.06, 0.06..0.45 s
N_PC = 3
VAL_PEOPLE = {"PTT-PPG": 3, "CAPNO": 6}  # = exp08 train.py, seed 7
LN2 = math.log(2)


# ------------------------------------------------------------------ split
def val_people(records):
    """The exp08 train.py rule: per dataset, k people from the sorted training people, np.random.default_rng(7).
    The min() only matters for tiny synthetic sets; on the real data k < number of people."""
    rng7 = np.random.default_rng(7)
    out = set()
    for ds, k in VAL_PEOPLE.items():
        people = sorted({r["subject"] for r in records if r["split"] == "train" and r["dataset"] == ds})
        if people:
            out |= set(rng7.choice(people, size=min(k, len(people) - 1), replace=False))
    return out


def role(rec, val):
    return "test" if rec["split"] == "test" else ("val" if rec["subject"] in val else "train")


DATASETS = ["PTT-PPG", "CAPNO"]  # BIDMC (training only in exp08) is left out here: other ECG lead, our own R-peaks


def activity(rec):
    return rec["record"].split("_")[1] if "_" in rec["record"] else "rest"


def train_windows(records, val, seed=5):
    """Non-overlapping 4 s windows from the valid starts (exp08 prep) of training records (roles train / val), with a
    fixed shift z per window (clipped at 3 SD) for the shift-SD experiments. Test windows come from test_windows.csv."""
    from common import SHIFT_CLIP, SHIFT_SDS
    rng = np.random.default_rng(seed)
    out = []
    for i, rec in enumerate(records):
        if rec["dataset"] not in DATASETS or rec["split"] != "train":
            continue
        last = -np.inf
        for t0 in rec["starts"]:
            if t0 >= last + WIN:
                last = t0
                out.append({"rec": i, "subject": rec["subject"], "dataset": rec["dataset"], "activity": activity(rec),
                            "role": role(rec, val), "t0": float(t0), "z": float(np.clip(rng.standard_normal(), -SHIFT_CLIP, SHIFT_CLIP))})
    df = pd.DataFrame(out)
    for sd in SHIFT_SDS:
        df[f"shift_k_{sd}"] = np.round(df.z * sd / 1000 * FS).astype(int)
    return df


def all_windows(records, work):
    """Train / val windows (train_windows) + the exp08 test windows, SD 0. Same table for stages 2 and 3."""
    val = val_people(records)
    tr = train_windows(records, val)
    te = pd.read_csv(Path(work) / "test_windows.csv")
    te = te[te.dataset.isin(DATASETS)].assign(role="test")
    cols = ["role", "rec", "subject", "dataset", "activity", "t0"]
    return pd.concat([tr[cols], te[cols + ["window"]]], ignore_index=True)


def ecg_window(rec, t0):
    i0 = int(round(t0 * FS))
    return zs(rec["ecg"][i0:i0 + N].astype(float)), rec["r"][(rec["r"] >= t0 - 2) & (rec["r"] < t0 + WIN + 2)] - t0


def ppg_window(rec, t0, length=N, shift_k=0):
    """PPG (z-scored) of `length` samples centred on the 4 s window centre; zero-padded outside the record."""
    c = int(round((t0 + T_MID) * FS)) + shift_k
    lo = c - length // 2
    x = rec["ppg"].astype(float)
    seg = np.zeros(length)
    a, b = max(lo, 0), min(lo + length, len(x))
    seg[a - lo:b - lo] = x[a:b]
    return zs(seg)


def window_targets(records, W):
    """Phase and central beat (cut at the true R nearest the centre) for every window of the table."""
    phi, rr, beats, ok = [], [], [], []
    for w in W.itertuples():
        ecg, r = ecg_window(records[w.rec], w.t0)
        a, b = phase_of(r)
        bt, _ = central_beat(ecg, r[(r >= 0) & (r < WIN)])
        phi.append(a); rr.append(b)
        ok.append(bt is not None and np.isfinite(a))
        beats.append(bt if bt is not None else np.zeros(BEAT))
    return np.array(phi), np.array(rr), np.array(beats), np.array(ok)


# ------------------------------------------------------------------ targets
def phase_of(beats, t=T_MID):
    """Phase of t inside the RR interval around it (0 = at the R before t), and that RR."""
    beats = np.sort(np.asarray(beats, float))
    k = np.searchsorted(beats, t, side="right") - 1
    if k < 0 or k + 1 >= len(beats):
        return np.nan, np.nan
    rr = beats[k + 1] - beats[k]
    return (t - beats[k]) / rr, rr


def beat_at(ecg, b):
    """ECG beat (90 samples, R at index 32) cut at time b (s from the window start), or None."""
    lo = int(round(b * FS)) - HALF0
    return ecg[lo:lo + BEAT] if lo >= 0 and lo + BEAT <= len(ecg) else None


def central_beat(ecg, beats, t=T_MID):
    beats = np.asarray(beats, float)
    if not len(beats):
        return None, np.nan
    b = beats[np.argmin(np.abs(beats - t))]
    return beat_at(ecg, b), b


PULSE_OFFS = np.arange(-13, 77) / FS  # PPG pulse -0.1..0.6 s around its upstroke, 90 samples


def pulse_at(ppg, u):
    """PPG pulse at the upstroke u (s), by linear interpolation: whole-sample cutting would add alignment jitter."""
    return np.interp(u + PULSE_OFFS, np.arange(len(ppg)) / FS, ppg)


def time_x(phi, rng):
    """Phase -> 2-D target for MMG: rho (cos, sin), rho ~ U(0.5, 1.5) independent of everything. I(x; PPG) = I(phi; PPG)
    exactly, but x has a 2-D density; on the bare circle gamma * mmse does not vanish at high SNR and small relative
    errors of the learned denoisers integrate to large biases."""
    rho = rng.uniform(0.5, 1.5, len(phi))
    return np.c_[rho * np.cos(2 * np.pi * phi), rho * np.sin(2 * np.pi * phi)]


class RegionPCA:
    """PCA per region (P, QRS, ST-T) of the beat, fitted on training beats only. Scores: (n, 3 regions x N_PC)."""

    def fit(self, beats):
        self.parts = {}
        for k, (a, b) in REGIONS.items():
            x = beats[:, a:b]
            mu = x.mean(0)
            _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
            self.parts[k] = (mu, vt[:N_PC], (s[:N_PC] ** 2 / (s ** 2).sum()))
        return self

    def transform(self, beats):
        return np.concatenate([(beats[:, a:b] - self.parts[k][0]) @ self.parts[k][1].T for k, (a, b) in REGIONS.items()], 1)

    def explained(self):
        return {k: float(v[2].sum()) for k, v in self.parts.items()}


def region_cols(k):
    i = list(REGIONS).index(k)
    return slice(i * N_PC, (i + 1) * N_PC)


# ------------------------------------------------------------------ (a) time: B2 + Gaussian + uniform for missed beats
def wrap(d):
    return (np.asarray(d) + 0.5) % 1.0 - 0.5


def time_density(phi, phi_hat, rr_hat, mu, sigma, pi):
    """Density on the unit phase circle (uniform = 1). Error in seconds ~ N(mu, sigma), wrapped; with probability pi
    the beat was missed and the phase is uniform. No prediction (phi_hat nan) -> density 1 (0 bits)."""
    phi_hat = np.asarray(phi_hat, float)
    ok = np.isfinite(phi_hat)
    out = np.ones(len(phi_hat))
    d = wrap(np.asarray(phi)[ok] - phi_hat[ok])
    rr = np.asarray(rr_hat)[ok]
    g = sum(stats.norm.pdf((d + k) * rr, mu, sigma) * rr for k in range(-3, 4))
    out[ok] = (1 - pi) * g + pi
    return out


def fit_time(phi, phi_hat, rr_hat):
    ok = np.isfinite(phi_hat) & np.isfinite(phi)
    phi, phi_hat, rr_hat = np.asarray(phi)[ok], np.asarray(phi_hat)[ok], np.asarray(rr_hat)[ok]
    e = wrap(phi - phi_hat) * rr_hat
    mad = 1.4826 * np.median(np.abs(e - np.median(e)))

    def nll(th):
        mu, ls, lp = th
        return -np.mean(np.log(time_density(phi, phi_hat, rr_hat, mu, math.exp(ls), 1 / (1 + math.exp(-lp)))))

    best = min((optimize.minimize(nll, [np.median(e), math.log(max(mad, 1e-3) * f), lp0], method="Nelder-Mead",
                                  options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 4000})
                for f in (0.5, 1, 2) for lp0 in (-3, -1)), key=lambda r: r.fun)
    mu, ls, lp = best.x
    return {"mu": float(mu), "sigma": float(math.exp(ls)), "pi": float(1 / (1 + math.exp(-lp))), "n_fit": int(ok.sum())}


def time_bits(phi, phi_hat, rr_hat, p):
    return np.log2(time_density(phi, phi_hat, rr_hat, p["mu"], p["sigma"], p["pi"]))


# ------------------------------------------------------------------ (a) shape: ridge + Gaussian residual vs Gaussian prior
def _logn(z, m, cov):
    return stats.multivariate_normal(mean=np.zeros(z.shape[1]), cov=cov, allow_singular=False).logpdf(z - m)


def gauss_shape(Ftr, Ztr, Fva, Zva, Fte, Zte, alphas=(1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)):
    """Linear-Gaussian predictive density. Ridge alpha chosen on validation people (residual covariance from train
    for that choice); final residual covariance from validation residuals (train residuals are optimistic).
    Prior: Gaussian of the training targets. Returns per-window bits on test and the chosen alpha."""
    mf, sf = Ftr.mean(0), Ftr.std(0) + 1e-8
    A, B, C = [(x - mf) / sf for x in (Ftr, Fva, Fte)]
    mz = Ztr.mean(0)
    A1 = np.c_[A, np.ones(len(A))]

    def fit(al):
        reg = al * np.eye(A1.shape[1]); reg[-1, -1] = 0
        return np.linalg.solve(A1.T @ A1 + reg, A1.T @ (Ztr - mz))

    def pred(W, X):
        return np.c_[X, np.ones(len(X))] @ W + mz

    scores = []
    for al in alphas:
        W = fit(al)
        r = Ztr - pred(W, A)
        scores.append(np.mean(_logn(Zva, pred(W, B), np.cov(r.T) + 1e-9 * np.eye(Ztr.shape[1]))))
    al = alphas[int(np.argmax(scores))]
    W = fit(al)
    cov_r = np.cov((Zva - pred(W, B)).T) + 1e-9 * np.eye(Ztr.shape[1])
    cov_0 = np.cov(Ztr.T) + 1e-9 * np.eye(Ztr.shape[1])
    bits = (_logn(Zte, pred(W, C), cov_r) - _logn(Zte, mz, cov_0)) / LN2
    return bits, float(al)


# ------------------------------------------------------------------ (b) MMG: I = 1/2 int dgamma (mmse_x - mmse_x|y)
# Flow path z_t = (1 - t) x + t e (t = 1 is noise, as in exp08); SNR gamma = ((1 - t) / t)^2, lambda = log gamma.
# Velocity loss ||v_hat - v||^2 = ||x_hat - x||^2 / t^2, so the MMG integral in flow terms is
#   I = int_0^1 (1 - t) / t * (L_flow_uncond(t) - L_flow_cond(t)) dt = 1/2 int dlambda gamma (mmse_u - mmse_c).
# We integrate over lambda on a fixed grid (midpoint rule) instead of importance sampling (paper eq. 9);
# "lossdiff" uses the two losses (can be < 0: false confidence on new people), "orth" uses ||x_c - x_u||^2 (eq. 12).
LAM = (-8.0, 14.0)


class CondHead(nn.Module):
    """The same small head for every condition. kind: 'vec' (B, m), 'seq' (B, C, T) feature sequences,
    'raw' (B, 1, L) PPG with a small conv encoder in front of the 'seq' head."""

    def __init__(self, kind, in_dim, emb=128):
        super().__init__()
        self.kind = kind
        self.enc = None
        if kind == "raw":
            self.enc = nn.Sequential(nn.Conv1d(1, 32, 7, 2, 3), nn.SiLU(), nn.Conv1d(32, 64, 5, 2, 2), nn.SiLU(),
                                     nn.Conv1d(64, 64, 5, 2, 2), nn.SiLU(), nn.Conv1d(64, 64, 5, 2, 2), nn.SiLU())
            in_dim = 64
        if kind in ("seq", "raw"):
            self.proj = nn.Sequential(nn.Conv1d(in_dim, 64, 1), nn.SiLU())
            self.lin = nn.Linear(64 * 8, emb)
        else:
            self.lin = nn.Linear(in_dim, emb)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(emb, emb))

    def forward(self, f):
        if self.kind == "vec":
            return self.out(self.lin(f))
        if self.enc is not None:
            f = self.enc(f)
        h = F.adaptive_avg_pool1d(self.proj(f), 8)  # keeps coarse position: pooling to 1 would erase beat timing
        return self.out(self.lin(h.flatten(1)))


class MMGNet(nn.Module):
    """ctx: variables given to both the conditional and the unconditional denoiser (e.g. dataset one-hot), so the
    estimate is I(x; y | ctx)."""

    def __init__(self, d, head, emb=128, hidden=256, ctx_dim=0):
        super().__init__()
        self.head, self.ctx_dim = head, ctx_dim
        self.null = nn.Parameter(torch.zeros(emb))
        self.register_buffer("freqs", torch.exp(torch.linspace(math.log(0.05), math.log(3.0), 8)))
        self.mlp = nn.Sequential(nn.Linear(d + 16 + emb + ctx_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, d))

    def denoise(self, z, lam, e, ctx=None):
        """x_hat from z_t; preconditioned so that F has unit scale at every SNR (x standardised: sigma_data = 1)."""
        t = torch.sigmoid(-lam / 2)[:, None]
        a = 1 - t
        v = a ** 2 + t ** 2
        c_in, c_skip, c_out = v.rsqrt(), a / v, t * v.rsqrt()
        le = lam[:, None] * self.freqs
        parts = [c_in * z, torch.sin(le), torch.cos(le), e] + ([ctx] if self.ctx_dim else [])
        out = self.mlp(torch.cat(parts, 1))
        return c_skip * z + c_out * out, c_out


def _to_t(x, dev):
    return torch.as_tensor(np.asarray(x, np.float32), device=dev)


def _embed(net, f, drop, dev):
    e = net.head(_to_t(f, dev))
    return torch.where(drop[:, None], net.null.expand_as(e), e)


def train_mmg(Xtr, Ftr, Xva, Fva, kind, iters=4000, batch=512, lr=1e-3, seed=0, dev="cpu", p_drop=0.5, Ctr=None, Cva=None):
    """One net, condition dropped with p = 0.5 (MMG paper). Best checkpoint by validation loss (validation people)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr_s, Xva_s = (Xtr - mx) / sx, (Xva - mx) / sx
    in_dim = Ftr.shape[1]
    ctx_dim = 0 if Ctr is None else Ctr.shape[1]
    net = MMGNet(Xtr.shape[1], CondHead(kind, in_dim), ctx_dim=ctx_dim).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.05)
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    nv = min(len(Xva_s), 4096)
    vi = rng.choice(len(Xva_s), nv, replace=False)
    v_lam = torch.rand(nv, generator=g) * (LAM[1] - LAM[0]) + LAM[0]
    v_eps = torch.randn(nv, Xtr.shape[1], generator=g)
    v_drop = torch.arange(nv) % 2 == 0

    def loss_on(x, f, lam, eps, drop, cx=None):
        x = _to_t(x, dev)
        cx = None if cx is None else _to_t(cx, dev)
        lam, eps, drop = lam.to(dev), eps.to(dev), drop.to(dev)
        t = torch.sigmoid(-lam / 2)[:, None]
        z = (1 - t) * x + t * eps
        xh, c_out = net.denoise(z, lam, _embed(net, f, drop, dev), cx)
        return (((xh - x) / c_out) ** 2).sum(1).mean()

    best, best_state, hist = np.inf, None, []
    for it in range(iters):
        idx = rng.integers(0, len(Xtr_s), batch)
        lam = torch.rand(batch, generator=g) * (LAM[1] - LAM[0]) + LAM[0]
        loss = loss_on(Xtr_s[idx], Ftr[idx], lam, torch.randn(batch, Xtr.shape[1], generator=g), torch.rand(batch, generator=g) < p_drop,
                       None if Ctr is None else Ctr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if (it + 1) % 250 == 0 or it == iters - 1:
            net.eval()
            with torch.no_grad():
                vl = float(np.mean([float(loss_on(Xva_s[vi[i:i + 1024]], Fva[vi[i:i + 1024]], v_lam[i:i + 1024],
                                                  v_eps[i:i + 1024], v_drop[i:i + 1024],
                                                  None if Cva is None else Cva[vi[i:i + 1024]])) for i in range(0, nv, 1024)]))
            net.train()
            hist.append((it + 1, float(loss), vl))
            if vl < best:
                best, best_state = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    net.xstats = (mx, sx)
    net.hist = hist
    return net


@torch.no_grad()
def mmg_bits(net, X, Fc, K=64, M=8, seed=123, dev="cpu", bs=1024, C=None):
    """Per-window MMG bits on the given windows: 'lossdiff' (eq. 8/9 with the learned denoisers) and 'orth' (eq. 12)."""
    mx, sx = net.xstats
    Xs = (X - mx) / sx
    edges = np.linspace(LAM[0], LAM[1], K + 1)
    lams = (edges[:-1] + edges[1:]) / 2
    dl = edges[1] - edges[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    ld, orth = np.zeros(len(X)), np.zeros(len(X))
    for i in range(0, len(X), bs):
        x = _to_t(Xs[i:i + bs], dev)
        n = len(x)
        ec = net.head(_to_t(Fc[i:i + bs], dev))
        eu = net.null.expand_as(ec)
        cx = None if C is None else _to_t(C[i:i + bs], dev)
        a_ld, a_or = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        for lam_v in lams:
            lam = torch.full((n,), float(lam_v), device=dev)
            gam = math.exp(lam_v)
            t = torch.sigmoid(-lam / 2)[:, None]
            for _ in range(M):
                eps = torch.randn(n, X.shape[1], generator=g).to(dev)
                z = (1 - t) * x + t * eps
                xc, _ = net.denoise(z, lam, ec, cx)
                xu, _ = net.denoise(z, lam, eu, cx)
                a_ld += gam * (((x - xu) ** 2).sum(1) - ((x - xc) ** 2).sum(1))
                a_or += gam * ((xc - xu) ** 2).sum(1)
        ld[i:i + n] = (0.5 * dl * a_ld / M / LN2).cpu().numpy()
        orth[i:i + n] = (0.5 * dl * a_or / M / LN2).cpu().numpy()
    return ld, orth


# ------------------------------------------------------------------ people statistics
def people_ci(df, value, person="subject"):
    """Mean over people of the per-person mean, and the 95% t-interval over people."""
    m = df.groupby(person)[value].mean().dropna()
    n = len(m)
    if n == 0:
        return {"n_people": 0, "bits_mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    mu = float(m.mean())
    h = float(stats.t.ppf(0.975, n - 1) * m.std(ddof=1) / math.sqrt(n)) if n > 1 else np.nan
    return {"n_people": n, "bits_mean": mu, "ci_lo": mu - h, "ci_hi": mu + h}


BITS_COLS = ["stage", "dataset", "condition", "activity", "sd_ms", "target", "estimator", "n_people", "n_windows",
             "bits_mean", "ci_lo", "ci_hi", "truth", "truth_sample", "theory", "note"]


def merge_bits(results):
    """results/bits.csv = all results/stage*/bits.csv, one table."""
    parts = [pd.read_csv(p) for p in sorted(Path(results).glob("stage*/bits.csv"))]
    if parts:
        pd.concat(parts, ignore_index=True).reindex(columns=BITS_COLS).to_csv(Path(results) / "bits.csv", index=False)
