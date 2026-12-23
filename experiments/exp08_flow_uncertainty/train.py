# Exp 08: train one model at one shift SD and seed, then evaluate it on the fixed test windows (GPU).
#   python train.py --model fm --sd 60 --seed 0      models: reg (MSE), fm (flow matching), mf (MeanFlow),
#                                                    ae (regression from the true ECG: ceiling of net + metrics)
import argparse
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import (EXP, FM_STEPS, FS, MF_STEPS, N, N_SAMPLES, SHIFT_CLIP, SPREAD_WINDOWS, UNet1D, r_spread,
                    window_metrics, zs)

NOISE_SEED = 1234      # the same noise for every model and seed at evaluation
LR, WARMUP, BATCH, EMA = 2e-4, 1000, 256, 0.999
T_MU, T_SIGMA = -0.4, 1.0   # logit-normal time, as in MeanFlow; used for fm too
MF_DIFF = 0.25              # MeanFlow: share of samples with r != t
MF_C = 1e-3                 # MeanFlow adaptive weight 1 / (loss + c)


class Sampler:
    """Random training windows: record weighted by its valid starts, start, and the PPG shift ~ N(0, sd)."""

    def __init__(self, records, sd_ms, rng):
        self.recs = [r for r in records if r["split"] == "train" and len(r["starts"])]
        self.w = np.array([len(r["starts"]) for r in self.recs], float)
        self.w /= self.w.sum()
        self.sd, self.rng = sd_ms / 1000, rng

    def batch(self, n):
        idx = self.rng.choice(len(self.recs), size=n, p=self.w)
        ecg, ppg, cond_ecg = np.empty((n, N), np.float32), np.empty((n, N), np.float32), None
        for b, i in enumerate(idx):
            rec = self.recs[i]
            t0 = rec["starts"][self.rng.integers(len(rec["starts"]))]
            k = int(round(np.clip(self.rng.standard_normal(), -SHIFT_CLIP, SHIFT_CLIP) * self.sd * FS))
            i0 = int(round(t0 * FS))
            ecg[b] = zs(rec["ecg"][i0:i0 + N].astype(np.float64))
            ppg[b] = zs(rec["ppg"][i0 + k:i0 + k + N].astype(np.float64))
        return torch.from_numpy(ecg)[:, None], torch.from_numpy(ppg)[:, None]


def logit_normal(n, dev, g=None):
    return torch.sigmoid(T_MU + T_SIGMA * torch.randn(n, device=dev, generator=g))


def loss_fn(model, net, x, c):
    n, dev = len(x), x.device
    if model in ("reg", "ae"):
        z0 = torch.zeros(n, device=dev)
        l = ((net(torch.zeros_like(x), c, z0, z0) - x) ** 2).mean()
        return l, l.detach()
    e = torch.randn_like(x)
    if model == "fm":
        t = logit_normal(n, dev)
        z = (1 - t)[:, None, None] * x + t[:, None, None] * e
        l = ((net(z, c, t, t) - (e - x)) ** 2).mean()
        return l, l.detach()
    # MeanFlow (Geng et al. 2025): u(z_t, r, t) average velocity, target v - (t - r) du/dt along the path
    a, b = logit_normal(n, dev), logit_normal(n, dev)
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    same = torch.rand(n, device=dev) >= MF_DIFF
    r = torch.where(same, t, r)
    z = (1 - t)[:, None, None] * x + t[:, None, None] * e
    v = e - x
    u, dudt = torch.func.jvp(lambda z_, r_, t_: net(z_, c, r_, t_), (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
    target = (v - (t - r)[:, None, None] * dudt).detach()
    d = ((u - target) ** 2).mean(dim=(1, 2))
    return (d / (d.detach() + MF_C)).mean(), d.detach().mean()


@torch.no_grad()
def generate(model, net, c, steps, noise, track=False):
    """Returns x (B, 1, N); with track, also the straightness of the flow path (fm only)."""
    n, dev = len(c), c.device
    if model in ("reg", "ae"):
        z0 = torch.zeros(n, device=dev)
        return net(torch.zeros_like(c), c, z0, z0), None
    z, vs = noise, []
    ts = torch.linspace(1, 0, steps + 1, device=dev)
    for i in range(steps):
        t, r = ts[i].expand(n), ts[i + 1].expand(n)
        if model == "fm":
            v = net(z, c, t, t)
        else:
            v = net(z, c, r, t)
        vs.append(v)
        z = z - (ts[i] - ts[i + 1]) * v
    curv = None
    if track:
        disp = noise - z  # straight line from the noise to the result
        curv = (torch.stack([((v - disp) ** 2).mean(dim=(1, 2)) for v in vs]).mean(0) / (disp ** 2).mean(dim=(1, 2))).cpu().numpy()
    return z, curv


def metrics_job(args):
    y, truth, ref = args
    return window_metrics(y.astype(float), truth.astype(float), ref)


def spread_job(args):
    samples, ref = args
    return r_spread(samples.astype(float), ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["reg", "fm", "mf", "ae"])
    ap.add_argument("--sd", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--work", default=str(EXP / "work"))
    ap.add_argument("--out", default=str(EXP / "results/runs"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    ap.add_argument("--eval-batch", type=int, default=512)
    a = ap.parse_args()
    name = f"{a.model}_sd{a.sd}_s{a.seed}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    data = pickle.load(open(Path(a.work) / "records.pkl", "rb"))
    records = data["records"]
    sampler = Sampler(records, a.sd, np.random.default_rng(1000 + a.seed))

    net = UNet1D().to(dev)
    ema = UNet1D().to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / a.iters))))
    log, t_start = [], time.time()
    for it in range(a.iters):
        ecg, ppg = sampler.batch(BATCH)
        x, c = ecg.to(dev), (ecg if a.model == "ae" else ppg).to(dev)
        loss, raw = loss_fn(a.model, net, x, c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - EMA)
        if it % 200 == 0 or it == a.iters - 1:
            log.append({"iter": it, "loss": float(raw), "weighted_loss": float(loss), "grad_norm": float(gn), "s": time.time() - t_start})
            print(f"{name} it {it} mse {float(raw):.4f} loss {float(loss):.4f} gn {float(gn):.2f} {time.time() - t_start:.0f}s", flush=True)
    pd.DataFrame(log).to_csv(out / "loss.csv", index=False)
    torch.save(ema.state_dict(), out / "ema.pt")
    train_s = time.time() - t_start

    # ---------------------------------------------------------------- evaluation on the fixed test windows
    from prep import window  # noqa: E402
    test = pd.read_csv(Path(a.work) / "test_windows.csv")
    truth, cond, refs = [], [], []
    for w in test.itertuples():
        e, p, r = window(records[w.rec], w.t0, getattr(w, f"shift_k_{a.sd}"))
        truth.append(e); cond.append(e if a.model == "ae" else p); refs.append(r)
    truth, cond = np.array(truth, np.float32), np.array(cond, np.float32)
    spread_idx = np.concatenate([g.window.to_numpy()[np.linspace(0, len(g) - 1, min(SPREAD_WINDOWS, len(g))).astype(int)]
                                 for _, g in test.groupby("subject")])
    steps_list = {"reg": [0], "ae": [0], "fm": FM_STEPS, "mf": MF_STEPS}[a.model]
    g = torch.Generator(device=dev).manual_seed(NOISE_SEED)
    noise_all = torch.randn(len(test), 1, N, generator=g, device=dev)
    noise_spread = torch.randn(len(spread_idx), N_SAMPLES, 1, N, generator=g, device=dev)
    c_all = torch.from_numpy(cond)[:, None].to(dev)
    rows, timing, spread, curv_rows, examples = [], [], [], [], {"truth": truth[:8], "cond": cond[:8], "window": test.window[:8].to_numpy()}
    ex = ProcessPoolExecutor(a.workers)
    for steps in steps_list:
        ys, cv = [], []
        for i in range(0, len(test), a.eval_batch):
            y, cu = generate(a.model, ema, c_all[i:i + a.eval_batch], steps, noise_all[i:i + a.eval_batch], track=a.model == "fm")
            ys.append(y[:, 0].cpu().numpy())
            if cu is not None:
                cv.append(cu)
        ys = np.concatenate(ys)
        examples[f"y_steps{steps}"] = ys[:8]
        if cv:
            cv = np.concatenate(cv)
            curv_rows.append({"steps": steps, "straightness_mean": float(cv.mean()), "straightness_median": float(np.median(cv))})
        for w, (m, err) in zip(test.window, ex.map(metrics_job, zip(ys, truth, refs), chunksize=32)):
            rows.append({"model": a.model, "steps": steps, "sd": a.sd, "seed": a.seed, "window": int(w), **m})
            timing += [(steps, int(w), e) for e in err]
        if a.model in ("fm", "mf"):
            samp = []
            for k in range(N_SAMPLES):
                for i in range(0, len(spread_idx), a.eval_batch):
                    sl = spread_idx[i:i + a.eval_batch]
                    y, _ = generate(a.model, ema, c_all[sl], steps, noise_spread[i:i + a.eval_batch, k])
                    samp.append((k, i, y[:, 0].cpu().numpy()))
            S = np.zeros((len(spread_idx), N_SAMPLES, N), np.float32)
            for k, i, y in samp:
                S[i:i + len(y), k] = y
            for w, res in zip(spread_idx, ex.map(spread_job, [(S[j], refs[w]) for j, w in enumerate(spread_idx)], chunksize=4)):
                spread += [{"steps": steps, "window": int(w), "sd_ms": s, "bias_ms": b, "found": f} for s, b, f in res]
    ex.shutdown()
    pd.DataFrame(rows).to_csv(out / "windows.csv.gz", index=False)
    pd.DataFrame(timing, columns=["steps", "window", "err_ms"]).to_csv(out / "timing.csv.gz", index=False)
    if spread:
        pd.DataFrame(spread).to_csv(out / "spread.csv.gz", index=False)
    np.savez_compressed(out / "examples.npz", **examples)
    meta = {"name": name, "model": a.model, "sd": a.sd, "seed": a.seed, "iters": a.iters, "batch": BATCH,
            "params": sum(p.numel() for p in net.parameters()), "train_s": train_s, "eval_s": time.time() - t_start - train_s,
            "final_loss": float(np.mean([l["loss"] for l in log[-5:]])), "curvature": curv_rows, "device": dev}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
