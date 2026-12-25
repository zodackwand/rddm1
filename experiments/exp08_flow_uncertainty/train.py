# Exp 08: train one model at one shift SD and seed, then evaluate it on the fixed test windows (GPU).
#   python train.py --model fm --sd 60 --seed 0      models: reg (MSE), fm (flow matching), mf (MeanFlow),
#                                                    mfi (MeanFlow + Isthmus pairs), mfp (MeanFlow, plain MSE), ae (regression from the true ECG),
#                                                    beat (no ECG: intensity of R-peaks over time, small net; table.py)
# Protocol v2 (--val): validation people held out, checkpoint chosen by validation loss, records with < 30% matched
# beats left out of training. Options: --net small (1.4 M), --train-sd (train at another SD than the test SD),
# --people-frac (nested subsets of training people), --datasets (add BIDMC to training).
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
ISTHMUS = 0.05              # mfi: share of pairs on the data edge, r = 0, t ~ U(0, 1) (Isthmus, arXiv 2611.23616,
                            # their t=1 is data; mapped to our convention where t = 1 is noise)
NETS = {"big": ((64, 128, 128, 256, 256), 256), "small": ((24, 48, 64, 96, 96), 128)}
VAL_PEOPLE = {"PTT-PPG": 3, "CAPNO": 6}   # held out of the training people, seed 7
MIN_MATCHED = 0.3           # protocol v2: records with fewer matched R -> PPG beats are not trained on
VAL_EVERY = 1000
VAL_WINDOWS = 2000


class Sampler:
    """Random training windows: record weighted by its valid starts, start, and the PPG shift ~ N(0, sd)."""

    def __init__(self, records, sd_ms, rng, keep=lambda r: True):
        self.recs = [r for r in records if r["split"] == "train" and len(r["starts"]) and keep(r)]
        self.w = np.array([len(r["starts"]) for r in self.recs], float)
        self.w /= self.w.sum()
        self.sd, self.rng = sd_ms / 1000, rng

    def batch(self, n, r_map=False):
        """(ECG, PPG); with r_map the first is instead the number of R-peaks at every sample (target of `beat`)."""
        idx = self.rng.choice(len(self.recs), size=n, p=self.w)
        ecg, ppg, cond_ecg = np.empty((n, N), np.float32), np.empty((n, N), np.float32), None
        for b, i in enumerate(idx):
            rec = self.recs[i]
            t0 = rec["starts"][self.rng.integers(len(rec["starts"]))]
            k = int(round(np.clip(self.rng.standard_normal(), -SHIFT_CLIP, SHIFT_CLIP) * self.sd * FS))
            i0 = int(round(t0 * FS))
            if r_map:
                j = np.round(rec["r"] * FS).astype(int) - i0
                ecg[b] = np.bincount(j[(j >= 0) & (j < N)], minlength=N)
            else:
                ecg[b] = zs(rec["ecg"][i0:i0 + N].astype(np.float64))
            ppg[b] = zs(rec["ppg"][i0 + k:i0 + k + N].astype(np.float64))
        return torch.from_numpy(ecg)[:, None], torch.from_numpy(ppg)[:, None]


def logit_normal(n, dev, g=None):
    return torch.sigmoid(T_MU + T_SIGMA * torch.randn(n, device=dev, generator=g))


def log_intensity(net, c):
    """log of the expected number of R-peaks at every sample, (B, 1, N)."""
    z0 = torch.zeros(len(c), device=c.device)
    return (net(torch.zeros_like(c), c, z0, z0) - 4).clamp(-14, 3)  # -4: about 5 beats per 512 samples at the start


def beat_nll(net, r_map, c):
    """Poisson point process: a proper score, so the width of the intensity learns the spread of the beat time."""
    l = log_intensity(net, c)
    return (l.exp() - r_map * l).sum(dim=(1, 2))


def loss_fn(model, net, x, c):
    n, dev = len(x), x.device
    if model in ("reg", "ae"):
        z0 = torch.zeros(n, device=dev)
        l = ((net(torch.zeros_like(x), c, z0, z0) - x) ** 2).mean()
        return l, l.detach()
    if model == "beat":
        l = beat_nll(net, x, c).mean()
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
    if model == "mfi":
        isth = torch.rand(n, device=dev) < ISTHMUS
        t = torch.where(isth, torch.rand(n, device=dev), t)
        r = torch.where(isth, torch.zeros_like(r), r)
    z = (1 - t)[:, None, None] * x + t[:, None, None] * e
    v = e - x
    u, dudt = torch.func.jvp(lambda z_, r_, t_: net(z_, c, r_, t_), (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
    target = (v - (t - r)[:, None, None] * dudt).detach()
    d = ((u - target) ** 2).mean(dim=(1, 2))
    if model == "mfp":  # plain MSE: the adaptive weight favours samples with a small error and shrinks the spread
        return d.mean(), d.detach().mean()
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
            v = net(z, c, t, t)  # mf and mfi: average velocity over [r, t]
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
    ap.add_argument("--model", required=True, choices=["reg", "fm", "mf", "mfi", "mfp", "ae", "beat"])
    ap.add_argument("--sd", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--work", default=str(EXP / "work"))
    ap.add_argument("--out", default=str(EXP / "results/runs"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--results", default=str(EXP / "results/runs"), help="small files are copied here; a run found here is skipped")
    ap.add_argument("--val", action="store_true", help="protocol v2: validation people, best checkpoint")
    ap.add_argument("--net", default="big", choices=list(NETS))
    ap.add_argument("--train-sd", type=int, help="shift SD in training (default: --sd)")
    ap.add_argument("--people-frac", type=float, default=1.0)
    ap.add_argument("--datasets", default="PTT-PPG,CAPNO", help="training datasets; test is always PTT-PPG + CAPNO")
    a = ap.parse_args()
    if a.model == "beat":
        a.net = "small"
    train_sd = a.sd if a.train_sd is None else a.train_sd
    name = f"{a.model}_sd{a.sd}_s{a.seed}"
    if a.val:
        name += "_v2" + (f"_{a.net}" if a.net != "big" else "") + (f"_tr{train_sd}" if train_sd != a.sd else "") \
            + (f"_p{a.people_frac:g}" if a.people_frac < 1 else "") + ("_bidmc" if "BIDMC" in a.datasets else "")
    if (Path(a.results) / name / "meta.json").exists():
        print(f"{name}: done already, skipped")
        return
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    data = pickle.load(open(Path(a.work) / "records.pkl", "rb"))
    records = data["records"]
    datasets = a.datasets.split(",")
    val_subjects, train_subjects = set(), None
    if a.val:
        rng7 = np.random.default_rng(7)
        for ds, k in VAL_PEOPLE.items():
            people = sorted({r["subject"] for r in records if r["split"] == "train" and r["dataset"] == ds})
            val_subjects |= set(rng7.choice(people, size=min(k, max(len(people) - 1, 0)), replace=False))  # min: tiny synthetic sets
        if a.people_frac < 1:  # nested subsets: one fixed order of people per dataset, the first share is kept
            rng8, train_subjects = np.random.default_rng(8), set()
            for ds in datasets:
                people = [p for p in sorted({r["subject"] for r in records if r["split"] == "train" and r["dataset"] == ds})
                          if p not in val_subjects]
                order = rng8.permutation(people)
                train_subjects |= set(order[:max(1, int(round(a.people_frac * len(order))))])
    keep = lambda r: (r["dataset"] in datasets and r["subject"] not in val_subjects
                      and (not a.val or r["matched_share"] >= MIN_MATCHED)
                      and (train_subjects is None or r["subject"] in train_subjects))
    sampler = Sampler(records, train_sd, np.random.default_rng(1000 + a.seed), keep)
    n_people = len({r["subject"] for r in sampler.recs})
    print(f"{name}: {n_people} training people, {len(sampler.recs)} records, validation people {sorted(val_subjects)}", flush=True)

    val_batches = None
    if a.val:  # fixed validation windows, shifts at the training SD, fixed noise and times
        vrng = np.random.default_rng(99)
        vs = Sampler([r for r in records if r["subject"] in val_subjects], train_sd, vrng)
        ve, vp = vs.batch(VAL_WINDOWS, r_map=a.model == "beat")
        gv = torch.Generator().manual_seed(99)
        val_batches = (ve, vp, torch.randn(ve.shape, generator=gv), torch.rand(VAL_WINDOWS, generator=gv) * 0.98 + 0.01)

    def val_loss(m):
        ve, vp, vn, vt = val_batches
        tot = 0.0
        with torch.no_grad():
            for i in range(0, VAL_WINDOWS, 500):
                x, c = ve[i:i + 500].to(dev), (ve if a.model == "ae" else vp)[i:i + 500].to(dev)
                if a.model in ("reg", "ae"):
                    z0 = torch.zeros(len(x), device=dev)
                    tot += float(((m(torch.zeros_like(x), c, z0, z0) - x) ** 2).sum())
                elif a.model == "beat":
                    tot += float(beat_nll(m, x, c).sum())
                else:  # instantaneous velocity (r = t) at fixed times and noise: the same for fm, mf, mfi
                    e, t = vn[i:i + 500].to(dev), vt[i:i + 500].to(dev)
                    z = (1 - t)[:, None, None] * x + t[:, None, None] * e
                    tot += float(((m(z, c, t, t) - (e - x)) ** 2).sum())
        return tot / ve.numel()

    ch, emb = NETS[a.net]
    net = UNet1D(ch, emb).to(dev)
    ema = UNet1D(ch, emb).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / a.iters))))
    log, vlog, best, t_start = [], [], (np.inf, -1), time.time()
    for it in range(a.iters):
        ecg, ppg = sampler.batch(BATCH, r_map=a.model == "beat")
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
        if val_batches is not None and ((it + 1) % VAL_EVERY == 0 or it == a.iters - 1):
            v = val_loss(ema)
            vlog.append({"iter": it + 1, "val_loss": v})
            print(f"{name} it {it + 1} val {v:.4f}", flush=True)
            if v < best[0]:
                best = (v, it + 1)
                torch.save(ema.state_dict(), out / "ema.pt")
    pd.DataFrame(log).to_csv(out / "loss.csv", index=False)
    if val_batches is None:
        torch.save(ema.state_dict(), out / "ema.pt")
    else:
        pd.DataFrame(vlog).to_csv(out / "val.csv", index=False)
        ema.load_state_dict(torch.load(out / "ema.pt", map_location=dev))
    train_s = time.time() - t_start

    if a.model == "beat":  # no ECG to score here: table.py turns the intensity into beats
        meta = {"name": name, "model": a.model, "variant": name[len(f"{a.model}_sd{a.sd}_s{a.seed}"):], "train_sd": train_sd, "net": a.net,
                "datasets": datasets, "train_people": n_people, "val_people": sorted(val_subjects), "best_iter": best[1],
                "sd": a.sd, "seed": a.seed, "iters": a.iters, "params": sum(p.numel() for p in net.parameters()),
                "train_s": train_s, "eval_s": 0.0, "final_loss": float(np.mean([l["loss"] for l in log[-5:]])), "device": dev}
        dst = Path(a.results) / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("loss.csv", "val.csv"):
            if (out / f).exists():
                (dst / f).write_bytes((out / f).read_bytes())
        for d in (out, dst):
            json.dump(meta, open(d / "meta.json", "w"), indent=1)
        return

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
    steps_list = {"reg": [0], "ae": [0], "fm": FM_STEPS, "mf": MF_STEPS, "mfi": MF_STEPS, "mfp": MF_STEPS}[a.model]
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
        np.save(out / f"y_steps{steps}.npy", ys.astype(np.float16))  # all outputs: metrics can be recomputed without a GPU
        examples[f"y_steps{steps}"] = ys[:8]
        if cv:
            cv = np.concatenate(cv)
            curv_rows.append({"steps": steps, "straightness_mean": float(cv.mean()), "straightness_median": float(np.median(cv))})
        for w, (m, err) in zip(test.window, ex.map(metrics_job, zip(ys, truth, refs), chunksize=32)):
            rows.append({"model": a.model + (name[len(f"{a.model}_sd{a.sd}_s{a.seed}"):] if a.val else ""), "steps": steps, "sd": a.sd, "seed": a.seed, "window": int(w), **m})
            timing += [(steps, int(w), e) for e in err]
        if a.model in ("fm", "mf", "mfi", "mfp"):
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
    meta = {"name": name, "model": a.model, "variant": name[len(f"{a.model}_sd{a.sd}_s{a.seed}"):], "train_sd": train_sd,
            "net": a.net, "datasets": datasets, "people_frac": a.people_frac, "train_people": n_people,
            "val_people": sorted(val_subjects), "best_iter": best[1], "best_val": best[0] if np.isfinite(best[0]) else None,
            "sd": a.sd, "seed": a.seed, "iters": a.iters, "batch": BATCH,
            "params": sum(p.numel() for p in net.parameters()), "train_s": train_s, "eval_s": time.time() - t_start - train_s,
            "final_loss": float(np.mean([l["loss"] for l in log[-5:]])), "curvature": curv_rows, "device": dev}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))
    import shutil
    dst = Path(a.results) / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in [*[f"y_steps{st}.npy" for st in steps_list], "windows.csv.gz", "timing.csv.gz", "spread.csv.gz", "loss.csv", "val.csv", "examples.npz", "meta.json"]:
        if (out / f).exists():
            shutil.copy(out / f, dst / f)


if __name__ == "__main__":
    main()
