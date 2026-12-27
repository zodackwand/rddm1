# Exp 11: why does MeanFlow miss on the toy of exp08, and does a latent space cure it? Rules in README.md.
#   python toy11.py signal --variant mfU --seeds 1 2 3      GPU: the net and data of exp08/toy.py, one process per seed
#   python toy11.py latent --workers 16                     CPU: every latent run
#   python toy11.py summary --results results               laptop
# The answer is known: a pulse of height 1 at N(q, 6) for a cue at q. Every sample (height, position) is saved.
# fm    flow matching               mf    MeanFlow as in exp08 (logit-normal times)
# mfU   half of the times uniform: long jumps are trained 100+ times more often
# mfI   the tangent of the JVP is the net's own velocity, not one noisy sample (the idea of improved MeanFlow, 2512.02012)
# mfUI  both                        mfL   mf with twice the iterations
# Latents: `coord` the position itself; `ae` 4 numbers of an autoencoder trained on pulses, which nobody told about the position.
import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp08_flow_uncertainty"))
from common import UNet1D  # noqa: E402
from fast import pick_backend  # noqa: E402
from toy import EVAL_Q, L, SIGMA, W, W_COND, batch, peak, pulses  # noqa: E402
from train import BATCH, EMA, LR, MF_C, MF_DIFF, NETS, WARMUP, logit_normal  # noqa: E402

VARIANTS = ("fm", "mf", "mfU", "mfI", "mfUI", "mfL")
LAT_VARIANTS = ("fm", "mf", "mfU")
SEEDS, ITERS, LAT_ITERS, LAT_BATCH = (1, 2, 3), 20000, 20000, 512
N_CUES, N_SAMP = 1000, 20
HEIGHT, SPREAD = (0.9, 1.1), (5.4, 6.6)
MISS_H, MISS_D = 0.5, 3.5 * SIGMA          # a miss: no clear pulse, or a pulse where the truth has < 0.05% of its mass


def times(variant, n, dev):
    """(t, r) with r <= t; r = t for 75% of the pairs, as in exp08."""
    a, b = logit_normal(n, dev), logit_normal(n, dev)
    if "U" in variant:
        u = torch.rand(n, device=dev) < 0.5
        a, b = torch.where(u, torch.rand(n, device=dev), a), torch.where(u, torch.rand(n, device=dev), b)
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    return t, torch.where(torch.rand(n, device=dev) >= MF_DIFF, t, r)


def loss_of(variant, net, x, c):
    """net(z, c, r, t); works for signals (B, 1, L) and latents (B, D)."""
    n, dev, e = len(x), x.device, torch.randn_like(x)
    k = lambda s: s.view(n, *[1] * (x.dim() - 1))
    if variant == "fm":
        t = logit_normal(n, dev)
        return ((net((1 - k(t)) * x + k(t) * e, c, t, t) - (e - x)) ** 2).mean()
    t, r = times(variant, n, dev)
    z, v = (1 - k(t)) * x + k(t) * e, e - x
    w = v
    if "I" in variant:
        with torch.no_grad():
            w = net(z, c, t, t)
    u, du = torch.func.jvp(lambda z_, r_, t_: net(z_, c, r_, t_), (z, r, t), (w, torch.zeros_like(r), torch.ones_like(t)))
    d = ((u + k(t - r) * du.detach() - v) ** 2).flatten(1).mean(1)
    return (d / (d.detach() + MF_C)).mean()


@torch.no_grad()
def sample(variant, net, c, steps, z):
    ts = torch.linspace(1, 0, steps + 1, device=z.device)
    for a, b in zip(ts[:-1], ts[1:]):
        t = a.expand(len(z))
        z = z - (a - b) * net(z, c, t if variant == "fm" else b.expand(len(z)), t)
    return z


def train(variant, net, ema, draw, iters, lr, at=(), after=None):
    ema.load_state_dict(net.state_dict()); ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, iters) / iters))))
    t0 = time.time()
    for it in range(1, iters + 1):
        loss = loss_of(variant, net, *draw())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - EMA)
        if it % 1000 == 0:
            print(f"{variant} it {it} loss {float(loss):.4f} {time.time() - t0:.0f}s", flush=True)
        if after and it in at:
            after(it)
    return time.time() - t0


def cues(dev, n=N_CUES):
    g = torch.Generator(device=dev).manual_seed(1234)
    return EVAL_Q[0] + (EVAL_Q[1] - EVAL_Q[0]) * torch.rand(n, device=dev, generator=g), g


def save(path, H, P, q, **info):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, height=H.cpu().numpy().astype(np.float32), pos=P.cpu().numpy().astype(np.float32), q=q.cpu().numpy(), **info)


def signal_run(a):
    variant, seed, out, iters, need_gpu, n_cues = a
    if (out / f"signal_{variant}_s{seed}_it{iters}.npz").exists():
        return print(f"{variant} seed {seed}: done already", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if need_gpu and dev != "cuda":
        raise SystemExit("no GPU")
    ch, emb = NETS["small"]
    new = lambda: UNet1D(ch, emb).to(dev)
    probe = new()
    pick_backend(lambda: loss_of(variant, probe, *batch(BATCH, dev)[:2]).backward())
    torch.manual_seed(seed)
    net, ema = new(), new()
    q, g = cues(dev, n_cues)
    c, noise = pulses(q, W_COND), torch.randn(N_SAMP, n_cues, 1, L, device=dev, generator=g)

    def score(it):
        for steps in ((1, 2, 5, 25) if variant == "fm" else (1, 2)):
            hp = [peak(sample(variant, ema, c, steps, noise[k])[:, 0]) for k in range(N_SAMP)]
            H.append(torch.stack([h for h, _ in hp])); P.append(torch.stack([p for _, p in hp])); S.append(steps)
        save(out / f"signal_{variant}_s{seed}_it{it}.npz", torch.stack(H), torch.stack(P), q, steps=S)
        H.clear(); P.clear(); S.clear()
    H, P, S = [], [], []
    s = train(variant, net, ema, lambda: batch(BATCH, dev)[:2], iters, LR, (iters // 2, iters), score)
    print(f"{variant} seed {seed}: {s / 60:.0f} min on {dev}", flush=True)


class MLP(nn.Module):
    """Latent velocity net: latent, cue signal, times."""
    def __init__(self, d, h=384):
        super().__init__()
        self.c = nn.Sequential(nn.Linear(L, h), nn.SiLU(), nn.Linear(h, 64))
        self.f = nn.Sequential(nn.Linear(d + 64 + 18, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
        self.register_buffer("k", torch.arange(1, 5) * 1.5)

    def forward(self, z, c, r, t):
        e = [r[:, None], t[:, None]] + [g(s[:, None] * self.k) for s in (r, t) for g in (torch.sin, torch.cos)]
        return self.f(torch.cat([z, self.c(c[:, 0]), *e], 1))


class AE(nn.Module):
    def __init__(self, d=4, h=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(L, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
        self.dec = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, L))


def latent_run(a):
    space, variant, seed, out, iters, n_cues = a
    f = out / f"{space}_{variant}_s{seed}_it{iters}.npz"
    if f.exists():
        return f"{f.stem}: done already"
    torch.set_num_threads(2); torch.manual_seed(seed)
    if space == "ae":
        ae = AE(); opt = torch.optim.Adam(ae.parameters(), 1e-3); n = max(iters // 2, 1)
        for i in range(n):
            for g in opt.param_groups:
                g["lr"] = 1e-3 * (1 - i / n) + 1e-5
            x = batch(LAT_BATCH, "cpu")[0][:, 0]
            z = ae.enc(x)
            l = ((ae.dec(z + 0.02 * torch.randn_like(z)) - x) ** 2).mean() + 1e-5 * (z ** 2).mean()
            opt.zero_grad(); l.backward(); opt.step()
        ae.requires_grad_(False)
        z = ae.enc(batch(4096, "cpu")[0][:, 0]); m, s = z.mean(0), z.std(0) + 1e-6
        enc, dec, d = (lambda x, p: (ae.enc(x[:, 0]) - m) / s), (lambda z: ae.dec(z * s + m)), 4
    else:
        m, s, d = 64.0, 23.0, 1
        enc, dec = (lambda x, p: (p[:, None] - m) / s), (lambda z: pulses(z[:, 0] * s + m, W)[:, 0])

    def draw():
        x, c, p, _ = batch(LAT_BATCH, "cpu")
        return enc(x, p), c
    x, _, p, _ = batch(2000, "cpu")
    h, pos = peak(dec(enc(x, p)))                       # what the latent itself loses
    rec = float((pos - p).abs().median())
    net, ema = MLP(d), MLP(d)
    sec = train(variant, net, ema, draw, iters, 1e-3)
    q, g = cues("cpu", n_cues)
    c = pulses(q, W_COND)
    steps = [1, 2, 5, 25] if variant == "fm" else [1, 2]
    noise = torch.randn(N_SAMP, n_cues, d, generator=g)
    R = [[peak(dec(sample(variant, ema, c, st, noise[k]))) for k in range(N_SAMP)] for st in steps]
    save(f, torch.stack([torch.stack([h for h, _ in r]) for r in R]), torch.stack([torch.stack([p for _, p in r]) for r in R]), q, steps=steps,
         rec_height=float(h.mean()), rec_pos=rec)
    return f"{f.stem}: {sec / 60:.1f} min, autoencoder height {h.mean():.2f}, position error {rec:.2f}"


def describe(H, P, q):
    """H, P: (samples, cues). spread: SD of the position; core: the same from the quartiles, blind to a few misses."""
    e = P - q
    miss = (H < MISS_H) | (np.abs(e) > MISS_D)
    core = np.subtract(*np.percentile(e, [75, 25])) / 1.349
    return {"height": H.mean(), "spread": P.std(0, ddof=1).mean(), "core": core, "misses": miss.mean(), "bias": np.median(e)}


def ok(r, spread="spread"):
    return HEIGHT[0] <= r["height"] <= HEIGHT[1] and SPREAD[0] <= r[spread] <= SPREAD[1]


def verdicts(d):
    """d: rows space, variant, seed, steps, last, height, spread, core, misses. README rules."""
    d = d[d["last"]]
    get = lambda sp, v, st: [r for _, r in d[(d.space == sp) & (d.variant == v) & (d.steps == st)].drop_duplicates("seed").iterrows()]
    full = lambda x, col="spread": len(x) == len(SEEDS) and all(ok(r, col) for r in x)
    out = {}
    m = [r for v in ("mf", "mfL") for st in (1, 2) for r in get("signal", v, st)]
    bad = [r for r in m if not SPREAD[0] <= r["spread"] <= SPREAD[1]]
    if len(m) < 4 * len(SEEDS):
        out["1 what spoils the spread"] = "incomplete"
    elif not bad:
        out["1 what spoils the spread"] = "nothing: the spread is right"
    else:
        cured = sum(SPREAD[0] <= r["core"] <= SPREAD[1] for r in bad)
        out["1 what spoils the spread"] = f"{'rare misses' if cured > len(bad) / 2 else 'the whole distribution'} (right without misses in {cured} of {len(bad)} wrong cases)"
    for st in (1, 2):
        p = [v for v in VARIANTS[1:] if full(get("signal", v, st))]
        miss = [v for v in VARIANTS[1:] if len(get("signal", v, st)) < len(SEEDS)]
        out[f"2 which training cures it in signal space, {st} step"] = ", ".join(p) or (f"incomplete: {miss}" if miss else "none")
    lat = {sp: [v for v in LAT_VARIANTS[1:] if full(get(sp, v, 1))] for sp in ("coord", "ae")}
    if any(len(get(sp, v, 1)) < len(SEEDS) for sp in lat for v in LAT_VARIANTS[1:]):
        out["3 does a latent cure one step"] = "incomplete"
    else:
        out["3 does a latent cure one step"] = (f"yes, a learned latent is enough ({lat['ae']})" if lat["ae"] else
                                                f"only when the position is its own coordinate ({lat['coord']})" if lat["coord"] else
                                                "no: the trouble is in the method, not in the space")
    return out


def summary(res):
    rows = []
    for f in sorted(Path(res).glob("*_s*_it*.npz")):
        space_v, s, it = f.stem.rsplit("_", 2)
        space, variant = space_v.split("_")
        z = np.load(f)
        for i, st in enumerate(z["steps"]):
            rows.append({"space": space, "variant": variant, "seed": int(s[1:]), "iters": int(it[2:]), "steps": int(st), **describe(z["height"][i], z["pos"][i], z["q"])})
    if not rows:
        return print("no results")
    d = pd.DataFrame(rows)
    d["last"] = d.iters == d.groupby(["space", "variant"]).iters.transform("max")
    d.to_csv(Path(res) / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("true: height 1, spread 6; one column per seed")
    print(d[d["last"]].pivot_table(index=["space", "variant", "steps"], columns="seed", values=["height", "spread", "core", "misses"])[["height", "spread", "core", "misses"]].round(3).to_string())
    print("\nhalf of the training against all of it, mean over seeds")
    print(d[(d.space == "signal")].pivot_table(index=["variant", "steps"], columns="last", values=["height", "spread", "misses"]).round(3).to_string())
    for k, v in verdicts(d).items():
        print(f"VERDICT {k}: {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["signal", "latent", "summary"])
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--cues", type=int, default=N_CUES)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--need-gpu", action="store_true")
    a = ap.parse_args()
    out = Path(a.results)
    if a.cmd == "summary":
        return summary(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = torch.multiprocessing.get_context("spawn")
    if a.cmd == "signal":
        it = a.iters * (2 if a.variant == "mfL" else 1)
        with ProcessPoolExecutor(len(a.seeds), mp_context=ctx) as ex:
            list(ex.map(signal_run, [(a.variant, s, out, it, a.need_gpu, a.cues) for s in a.seeds]))
    else:
        jobs = [(sp, v, s, out, a.iters, a.cues) for s in a.seeds for sp in ("coord", "ae") for v in LAT_VARIANTS]
        with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
            for m in ex.map(latent_run, jobs):
                print(m, flush=True)


if __name__ == "__main__":
    main()
