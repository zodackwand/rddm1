# Exp 09, stage 2 (GPU): predict the delay of the minute from 10 s of PPG of a new person.
#   python fit.py fit  --work work --results results     trains; choices on the validation people
#   python fit.py test --work work --results results     opens the test people, once (refuses to run twice)
#   python fit.py verdict --results results              laptop
# median       constant, the training people's median                     demo      age, sex, height, weight (analysis)
# hr           boosted trees on the pulse interval of the 10 s            wave      pulse interval + shape of the mean beat
# net          1-D residual network on the raw segment, mean of 3 seeds
import argparse
import os
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp07_baselines_clock"))
from exp07 import ppg_upstrokes  # noqa: E402

FS, CROP, STARTS = 128, 1024, (0, 128, 256)
SEEDS, EPOCHS, PATIENCE, BATCH, LR = 3, 60, 8, 256, 1e-3
GRID = [dict(max_leaf_nodes=l, learning_rate=r) for l in (7, 31) for r in (0.03, 0.1)]
MODELS = ("median", "hr", "wave", "net", "demo")
YES, SURE = 0.20, 0.10               # reduction of the mean absolute error against the median
N_BOOT = 5000


def features(x):
    """[median pulse interval, its spread, 50 samples of the mean beat from -0.1 s to 0.68 s around the upstroke]."""
    warnings.filterwarnings("ignore")
    f = np.full(52, np.nan)
    try:
        up = ppg_upstrokes(x.astype(float), FS)
    except Exception:
        return f
    if len(up) < 4:
        return f
    ibi = np.diff(up)
    f[0], f[1] = np.median(ibi), np.subtract(*np.percentile(ibi, [75, 25]))
    g = np.arange(50) * 2 / FS - 0.1
    b = np.array([np.interp(u + g, np.arange(len(x)) / FS, x) for u in up if u >= 0.1 and u + g[-1] < len(x) / FS])
    if len(b) >= 2:
        m = np.median(b, axis=0)
        f[2:] = (m - m.min()) / (np.ptp(m) + 1e-9)
    return f


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(a, b, 9, stride, 4), nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(0.1), nn.Conv1d(b, b, 9, 1, 4), nn.BatchNorm1d(b))
        self.s = nn.Conv1d(a, b, 1, stride)

    def forward(self, x):
        return torch.relu(self.f(x) + self.s(x))


class Net(nn.Module):
    def __init__(self, ch=(32, 48, 64, 96, 128)):
        super().__init__()
        c = (1, *ch)
        self.f = nn.Sequential(*[Block(a, b, 2) for a, b in zip(c[:-1], c[1:])])
        self.h = nn.Linear(2 * ch[-1], 1)

    def forward(self, x):
        z = self.f(x[:, None])
        return self.h(torch.cat([z.mean(2), z.amax(2)], 1))[:, 0]


def net_predict(net, x, dev):
    net.eval()
    with torch.no_grad():
        return np.mean([np.concatenate([net(torch.from_numpy(x[i:i + 1024, s:s + CROP]).to(dev)).cpu().numpy() for i in range(0, len(x), 1024)])
                        for s in STARTS], axis=0)


def person_mae(b, pred):
    return (b.delay_ms - pred).abs().groupby(b.caseid).mean()


def train_net(xt, yt, xv, bv, scale, seed, dev, epochs):
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-2)
    best, state, wait = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        idx = rng.permutation(len(xt))
        for i in range(0, len(idx), BATCH):
            j = idx[i:i + BATCH]
            if len(j) < 8:
                continue
            s = rng.integers(0, xt.shape[1] - CROP + 1, len(j))
            xb = torch.from_numpy(np.stack([xt[k, a:a + CROP] for k, a in zip(j, s)])).to(dev)
            loss = nn.functional.smooth_l1_loss(net(xb), torch.from_numpy(yt[j]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        v = float(person_mae(bv, net_predict(net, xv, dev) * scale[1] + scale[0]).mean())
        print(f"net seed {seed} epoch {ep} train {float(loss):.3f} val MAE {v:.2f} ms", flush=True)
        if v < best:
            best, state, wait = v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait == PATIENCE:
                break
    return state, best


def columns(b, F):
    d = np.column_stack([b.age, (b.sex == "M").astype(float), b.height, b.weight]).astype(float)
    return {"hr": F[:, :1], "wave": F, "demo": d}


def load(work, split, workers):
    b = pd.read_csv(work / f"blocks_{split}.csv")
    x = np.load(work / f"segments_{split}.npz")["x"]
    with ProcessPoolExecutor(workers) as ex:
        F = np.array(list(ex.map(features, x, chunksize=64)))
    return b, x, F


def predict(M, b, x, F, dev):
    out = {"median": np.full(len(b), M["scale"][0])}
    for k, X in columns(b, F).items():
        out[k] = M[k].predict(X)
    P = []
    for st in M["net"]:
        net = Net().to(dev); net.load_state_dict(st)
        P.append(net_predict(net, x, dev) * M["scale"][1] + M["scale"][0])
    out["net"] = np.mean(P, axis=0)
    return b[["caseid", "t_min", "delay_ms"]].assign(**out)


def fit(a, dev):
    from sklearn.ensemble import HistGradientBoostingRegressor
    work = Path(a.work)
    bt, xt, Ft = load(work, "train", a.workers)
    bv, xv, Fv = load(work, "val", a.workers)
    print(f"train {bt.caseid.nunique()} people {len(bt)} minutes, val {bv.caseid.nunique()} people {len(bv)} minutes, "
          f"no features in {np.isnan(Ft[:, 0]).mean():.1%}", flush=True)
    med = float(bt.groupby("caseid").delay_ms.median().median())
    sd = float((bt.delay_ms - med).abs().median() * 1.4826)
    M = {"scale": (med, sd)}
    ct, cv = columns(bt, Ft), columns(bv, Fv)
    w = 1 / bt.groupby("caseid").caseid.transform("size").to_numpy()      # every person counts the same
    for k in ct:
        best = np.inf
        for p in GRID:
            m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, min_samples_leaf=40, l2_regularization=1.0,
                                              early_stopping=False, random_state=0, **p).fit(ct[k], bt.delay_ms, sample_weight=w)
            stages = [person_mae(bv, q).mean() for q in m.staged_predict(cv[k])]
            i = int(np.argmin(stages))
            if stages[i] < best:
                best, keep = stages[i], (p, i + 1)
        M[k] = HistGradientBoostingRegressor(loss="absolute_error", max_iter=keep[1], min_samples_leaf=40, l2_regularization=1.0,
                                             early_stopping=False, random_state=0, **keep[0]).fit(ct[k], bt.delay_ms, sample_weight=w)
        print(f"{k}: val MAE {best:.2f} ms, {keep}", flush=True)
    y = np.clip((bt.delay_ms.to_numpy() - med) / sd, -5, 5).astype(np.float32)
    M["net"] = [train_net(xt, y, xv, bv, (med, sd), s, dev, a.epochs)[0] for s in range(SEEDS)]
    pickle.dump(M, open(work / "models.pkl", "wb"))
    predict(M, bv, xv, Fv, dev).to_csv(Path(a.results) / "pred_val.csv", index=False)
    print("validation people (used for the choices, so optimistic):")
    report(pd.read_csv(Path(a.results) / "pred_val.csv"))


def test(a, dev):
    f = Path(a.results) / "pred_test.csv"
    if f.exists():
        sys.exit(f"{f} exists: the test people were opened already")
    M = pickle.load(open(Path(a.work) / "models.pkl", "rb"))
    predict(M, *load(Path(a.work), "test", a.workers), dev).to_csv(f, index=False)
    report(pd.read_csv(f))


def report(p, rng=None):
    """Reduction of the MAE against the median, 95% bootstrap CI over people, and the verdicts of the README."""
    rng = rng or np.random.default_rng(31)
    E = pd.DataFrame({m: person_mae(p, p[m]) for m in MODELS})
    i = rng.integers(0, len(E), (N_BOOT, len(E)))
    B = {m: E[m].to_numpy()[i].mean(1) for m in MODELS}
    rows = []
    for m in MODELS:
        red = 1 - B[m] / B["median"]
        rows.append({"model": m, "MAE_ms": E[m].mean(), "reduction": 1 - E[m].mean() / E["median"].mean(),
                     "lo": np.percentile(red, 2.5), "hi": np.percentile(red, 97.5),
                     "r": np.corrcoef(p[m], p.delay_ms)[0, 1] if p[m].std() > 0 else np.nan})
    t = pd.DataFrame(rows).set_index("model")
    n = t.loc["net"]
    v = "yes" if n.reduction >= YES and n.lo > SURE else "no" if n.hi < SURE else "weak or undecided"
    d = B["hr"] - B["net"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{len(E)} people, {len(p)} minutes"); print(t.round(3).to_string())
    print(f"VERDICT is the delay visible in the PPG: {v}")
    print(f"VERDICT is the shape needed (MAE hr - net): {'yes' if lo > 0 else 'not shown'}, {E.hr.mean() - E.net.mean():.2f} ms [{lo:.2f}, {hi:.2f}]")
    return v, lo > 0, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "test", "verdict"])
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "verdict":
        report(pd.read_csv(Path(a.results) / "pred_test.csv"))
    else:
        {"fit": fit, "test": test}[a.cmd](a, dev)


if __name__ == "__main__":
    main()
