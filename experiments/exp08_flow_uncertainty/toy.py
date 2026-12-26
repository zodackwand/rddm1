# Exp 08 toy: one pulse at a random place, the answer known. The target is a narrow pulse (height 1) at p;
# the condition is a broad bump at q = p + N(0, SIGMA). The ideal sampler puts a pulse of height 1 at p ~ N(q, SIGMA);
# regression must give the mean, a low wide bump of height W / sqrt(W^2 + SIGMA^2).
#   python toy.py --out results/toy        reg, fm, mf, mfi on the same small net (GPU, ~1 h)
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import EXP, UNet1D
from train import BATCH, EMA, LR, NETS, WARMUP, generate, loss_fn

L, W, W_COND, SIGMA = 128, 2.0, 6.0, 6.0   # samples
P_RANGE = (24, 104)
EVAL_Q = (44, 84)                          # cues far from the edges: the posterior is N(q, SIGMA) there
STEPS = {"reg": [0], "fm": [1, 2, 5, 25], "mf": [1, 2], "mfi": [1, 2], "mfp": [1, 2]}


def pulses(pos, width):
    t = torch.arange(L, dtype=torch.float32, device=pos.device)
    return torch.exp(-0.5 * ((t[None] - pos[:, None]) / width) ** 2)[:, None]


def batch(n, dev, g=None):
    p = P_RANGE[0] + (P_RANGE[1] - P_RANGE[0]) * torch.rand(n, device=dev, generator=g)
    q = p + SIGMA * torch.randn(n, device=dev, generator=g)
    return pulses(p, W), pulses(q, W_COND), p, q


def peak(y):
    """Height and sub-sample position of the maximum of each row."""
    i = y.argmax(1)
    h = y.gather(1, i[:, None])[:, 0]
    a = y.gather(1, (i - 1).clamp(0, L - 1)[:, None])[:, 0]
    c = y.gather(1, (i + 1).clamp(0, L - 1)[:, None])[:, 0]
    den = a - 2 * h + c
    off = torch.where(den.abs() > 1e-8, 0.5 * (a - c) / den, torch.zeros_like(den)).clamp(-1, 1)
    return h, i.float() + off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "results/toy"))
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--models", nargs="+", default=["reg", "fm", "mf", "mfi"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--need-gpu", action="store_true", help="stop at once if the job has no GPU")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}, torch {torch.__version__}, cuda {torch.version.cuda}, threads {torch.get_num_threads()}", flush=True)
    if a.need_gpu and dev != "cuda":
        raise SystemExit("no GPU")
    rows = []
    for model in a.models:
        torch.manual_seed(a.seed)
        ch, emb = NETS["small"]
        net, ema = UNet1D(ch, emb).to(dev), UNet1D(ch, emb).to(dev)
        ema.load_state_dict(net.state_dict()); ema.requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=LR)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / a.iters))))
        t0 = time.time()
        for it in range(a.iters):
            x, c, _, _ = batch(BATCH, dev)
            loss, raw = loss_fn(model, net, x, c)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1 - EMA)
            if it % 2000 == 0:
                print(f"toy {model} it {it} mse {float(raw):.4f} {time.time() - t0:.0f}s", flush=True)
        # evaluation: 1000 cues away from the edges, 20 samples each, the same noise for every model
        g = torch.Generator(device=dev).manual_seed(1234)
        n, S = 1000, 20
        q = EVAL_Q[0] + (EVAL_Q[1] - EVAL_Q[0]) * torch.rand(n, device=dev, generator=g)
        c = pulses(q, W_COND)
        noise = torch.randn(S, n, 1, L, device=dev, generator=g)
        for steps in STEPS[model]:
            H, P = [], []
            for k in range(S if model != "reg" else 1):
                y, _ = generate(model, ema, c, steps, noise[k])
                h, pos = peak(y[:, 0])
                H.append(h); P.append(pos)
            H, P = torch.stack(H), torch.stack(P)          # (samples, cues)
            row = {"model": model, "steps": steps, "height_mean": float(H.mean()), "height_p10": float(H.quantile(0.1)),
                   "bias": float((P - q).mean()),
                   "spread_within_cue": float(P.std(0).mean()) if len(P) > 1 else 0.0,  # ideal: SIGMA
                   "spread_total": float((P - q).std()),                                # ideal: SIGMA
                   "ideal_spread": SIGMA, "regression_height": W / math.sqrt(W ** 2 + SIGMA ** 2),
                   "train_min": (time.time() - t0) / 60}
            rows.append(row)
            print(json.dumps(row), flush=True)
        if model != "reg":
            np.savez_compressed(out / f"examples_{model}.npz", cue=c[:4, 0].cpu().numpy(), q=q[:4].cpu().numpy(),
                                **{f"steps{st}": generate(model, ema, c[:4], st, noise[:4, :4].reshape(4, 1, L) if False else noise[0, :4])[0][:, 0].cpu().numpy()
                                   for st in STEPS[model]})
        pd.DataFrame([r for r in rows if r["model"] == model]).to_csv(out / f"toy_results_{model}.csv", index=False)
    pd.DataFrame(rows).to_csv(out / f"toy_results_{'_'.join(a.models)}.csv", index=False)


if __name__ == "__main__":
    main()
