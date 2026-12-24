# Exp 08 shared pieces: constants, signals, metrics, the network. Nothing here is tuned on the test people.
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP = Path(__file__).resolve().parent
sys.path.append(str(EXP.parents[1]))  # appended: the repo root has its own train.py
sys.path.append(str(EXP.parent / "exp07_baselines_clock"))
from exp07 import f1, detect_generated, hr_of  # noqa: E402
sys.path.insert(0, str(EXP))  # exp07 puts the repo root first; "train" must be this experiment's train.py

FS = 128
WIN = 4                      # s
N = WIN * FS                 # samples per window
CALIB = 120                  # s, start of every test record: B3 calibration, never tested
SHIFT_SDS = [0, 30, 60, 120]  # ms, random PPG shift per window, unknown to the model
SHIFT_CLIP = 3.0             # shifts clipped at 3 SD
MARGIN = 0.5                 # s, room for the shift at both ends of a record
RR_RANGE = (0.3, 2.0)
DELAY_RANGE = (0.05, 0.5)    # s, R -> PPG upstroke on one device
TEMPLATE = (-0.25, 0.45)     # s around R
TOLS = [0.05, 0.15]
PAIR_TOL = 0.15              # s, a generated beat within this of a true R is "its" beat
N_SAMPLES = 20               # samples per window for the R-time spread
SPREAD_WINDOWS = 40          # per test person, windows that get the 20 samples
FM_STEPS = [1, 2, 5, 10, 25]
MF_STEPS = [1, 2]


def zs(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x - x.mean()


# ------------------------------------------------------------------ metrics
def qrs_shape(y, i):
    """Height above the window median and full width at half height (ms) of the peak at sample i."""
    base = np.median(y)
    h = y[i] - base
    if h <= 0:
        return np.nan, np.nan
    half = base + h / 2
    lo = i
    while lo > 0 and y[lo] > half:
        lo -= 1
    hi = i
    while hi < len(y) - 1 and y[hi] > half:
        hi += 1
    if y[lo] > half or y[hi] > half:
        return h, np.nan
    left = lo + (half - y[lo]) / (y[lo + 1] - y[lo])
    right = hi - (half - y[hi]) / (y[hi - 1] - y[hi])
    return h, 1000 * (right - left) / FS


def pairs(det, ref, tol=PAIR_TOL):
    cand = sorted((abs(d - r), i, j) for i, d in enumerate(det) for j, r in enumerate(ref) if abs(d - r) <= tol)
    ui, uj, out = set(), set(), []
    for _, i, j in cand:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); out.append((i, j))
    return out


def window_metrics(y, truth, ref):
    """ref: true R times (s) inside the window. Returns metrics and signed timing errors (ms) of paired beats."""
    m = {"rmse": float(np.sqrt(np.mean((y - truth) ** 2)))}
    m["pearson"] = float(np.corrcoef(y, truth)[0, 1]) if y.std() > 0 else np.nan
    det = detect_generated(zs(y)) if y.std() > 0 else np.zeros(0)
    m["hr_err"] = float(abs(hr_of(det) - hr_of(ref))) if len(det) >= 2 and len(ref) >= 2 else np.nan
    for tol in TOLS:
        m[f"f1_{int(tol * 1000)}ms"] = f1(det, ref, tol)
    amp, wid, err = [], [], []
    for i, j in pairs(det, ref):
        gi, ti = int(round(det[i] * FS)), int(round(ref[j] * FS))
        hg, wg = qrs_shape(y, min(gi, N - 1))
        ht, wt = qrs_shape(truth, min(ti, N - 1))
        if np.isfinite(hg) and np.isfinite(ht) and ht > 0:
            amp.append(hg / ht)
        if np.isfinite(wg) and np.isfinite(wt) and wt > 0:
            wid.append(wg / wt)
        err.append(1000 * (det[i] - ref[j]))
    m["qrs_amp_ratio"] = float(np.median(amp)) if amp else np.nan
    m["qrs_width_ratio"] = float(np.median(wid)) if wid else np.nan
    return m, err


def r_spread(samples, ref):
    """samples: (S, N). For every true R, SD (ms) over samples of the nearest generated beat within PAIR_TOL."""
    dets = [detect_generated(zs(y)) if y.std() > 0 else np.zeros(0) for y in samples]
    out = []
    for r in ref:
        t = [d[np.argmin(np.abs(d - r))] for d in dets if len(d) and np.min(np.abs(d - r)) <= PAIR_TOL]
        if len(t) >= len(samples) // 2:
            out.append((1000 * np.std(t), 1000 * (np.mean(t) - r), len(t) / len(samples)))
    return out


def synth(beats, tpl):
    y = np.full(N, (tpl[0] + tpl[-1]) / 2)
    half0 = int(round(-TEMPLATE[0] * FS))
    beats = np.sort(beats)
    for i, b in enumerate(beats):
        c = int(round(b * FS))
        lo = (beats[i - 1] + b) / 2 if i > 0 else -np.inf
        hi = (b + beats[i + 1]) / 2 if i < len(beats) - 1 else np.inf
        for j, v in enumerate(tpl):
            s = c - half0 + j
            if 0 <= s < N and lo <= s / FS < hi:
                y[s] = v
    return y


# ------------------------------------------------------------------ the network (same for all models)
def time_embedding(t, dim=128):
    half = dim // 2
    freqs = torch.exp(-np.log(10000.0) * torch.arange(half, device=t.device) / half)
    a = 1000.0 * t[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 3, padding=1)
        self.film = nn.Linear(emb, 2 * cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 3, padding=1)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(e)[:, :, None].chunk(2, dim=1)
        h = self.c2(F.silu(self.n2(h) * (1 + s) + b))
        return h + self.skip(x)


class UNet1D(nn.Module):
    """Input: noisy ECG z and the condition c (PPG, or ECG for the autoencoder), both (B, 1, N); times r <= t.
    Times enter as sinusoids of t and t - r through one MLP: regression uses r = t = 0, flow matching r = t,
    MeanFlow any r <= t. The parameter count is the same for all models."""

    def __init__(self, ch=(64, 128, 128, 256, 256), emb=256):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(256, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inc = nn.Conv1d(2, ch[0], 3, padding=1)
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = ch[0]
        skips = [c]
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([ResBlock(c, co, emb), ResBlock(co, co, emb)]))
            c = co
            skips.append(c)
            if i < len(ch) - 1:
                self.pool.append(nn.Conv1d(c, c, 3, stride=2, padding=1))
        self.mid = nn.ModuleList([ResBlock(c, c, emb), ResBlock(c, c, emb)])
        self.up, self.unpool = nn.ModuleList(), nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            self.up.append(nn.ModuleList([ResBlock(c + skips.pop(), co, emb), ResBlock(co, co, emb)]))
            c = co
            if i > 0:
                self.unpool.append(nn.Conv1d(c, c, 3, padding=1))
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, 1, 3, padding=1))

    def forward(self, z, c, r, t):
        e = self.emb(torch.cat([time_embedding(t), time_embedding(t - r)], dim=-1))
        x = self.inc(torch.cat([z, c], dim=1))
        hs = [x]
        for i, (b1, b2) in enumerate(self.down):
            x = b2(b1(x, e), e)
            hs.append(x)
            if i < len(self.pool):
                x = self.pool[i](x)
        for b in self.mid:
            x = b(x, e)
        for i, (b1, b2) in enumerate(self.up):
            x = b2(b1(torch.cat([x, hs.pop()], dim=1), e), e)
            if i < len(self.unpool):
                x = self.unpool[i](F.interpolate(x, scale_factor=2, mode="nearest"))
        return self.out(x)
