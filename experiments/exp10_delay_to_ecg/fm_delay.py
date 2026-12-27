# Exp 10, side question: do frozen foundation-model features (PaPaGei, AnyPPG) show the delay better than our small net?
#   python fm_delay.py run        GPU       python fm_delay.py summary --results results      laptop
# Same people, minutes and 10 s of PPG as Exp 09. The head (small network, 3 seeds) is chosen on the validation people.
# Both models were pretrained on VitalDB and may have seen our test people: a win here is only a hint, a loss is a real loss.
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp08b_information"))
import features as F  # noqa: E402
import e10  # noqa: E402
from e10 import e9  # noqa: E402

FMS = {"papagei": F.papagei, "anyppg": F.anyppg}
GAIN, N_BOOT = 0.05, 5000


def embed(run, x, dev):
    x = resample_poly(x, 125, 128, axis=1).astype(np.float32)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)
    with torch.inference_mode():
        return np.concatenate([run(torch.from_numpy(x[i:i + 256, None]).to(dev))[0].float().cpu().numpy() for i in range(0, len(x), 256)])


def head(xt, yt, xv, bv, scale, dev, epochs=40, patience=6):
    """Mean of 3 small networks on frozen features; dropout and stopping on the validation people."""
    m, s = xt.mean(0), xt.std(0) + 1e-6
    t = lambda x: torch.from_numpy(((x - m) / s).astype(np.float32)).to(dev)
    A, V, y, nets, maes = t(xt), t(xv), torch.from_numpy(yt).to(dev), [], []
    for seed in range(3):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Dropout(0.3), nn.Linear(A.shape[1], 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 1)).to(dev)
        opt, best, wait = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-2), np.inf, 0
        for _ in range(epochs):
            net.train()
            for j in torch.randperm(len(A), device=dev).split(256):
                l = nn.functional.smooth_l1_loss(net(A[j])[:, 0], y[j]); opt.zero_grad(); l.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                v = e9.person_mae(bv, net(V)[:, 0].cpu().numpy() * scale[1] + scale[0]).mean()
            if v < best:
                best, state, wait = v, {k: p.clone() for k, p in net.state_dict().items()}, 0
            else:
                wait += 1
                if wait == patience:
                    break
        net.load_state_dict(state); nets.append(net); maes.append(best)

    def f(x):
        with torch.no_grad():
            return np.mean([n(t(x))[:, 0].cpu().numpy() for n in nets], axis=0) * scale[1] + scale[0]
    return f, maes


def run(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w9, res = Path(a.work9), Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    M = pickle.load(open(w9 / "models.pkl", "rb"))
    B = {s: pd.read_csv(w9 / f"blocks_{s}.csv") for s in ("train", "val", "test")}
    X = {s: np.load(w9 / f"segments_{s}.npz")["x"] for s in B}
    if Path(a.records).exists():
        X["old"], B["old"] = e10.old_segments(pickle.load(open(a.records, "rb"))["records"])
    nets = []
    for st in M["net"]:
        n = e9.Net().to(dev); n.load_state_dict(st); nets.append(n)
    out = {s: B[s].assign(net=np.mean([e9.net_predict(n, X[s], dev) for n in nets], axis=0) * M["scale"][1] + M["scale"][0]) for s in X if s != "train"}
    y = np.clip((B["train"].delay_ms.to_numpy() - M["scale"][0]) / M["scale"][1], -5, 5).astype(np.float32)
    for name in FMS:
        run_ = FMS[name](Path(a.fm), dev)
        E = {s: embed(run_, X[s], dev) for s in X}
        f, maes = head(E["train"], y, E["val"], B["val"], M["scale"], dev)
        print(f"{name}: features {E['train'].shape}, val MAE per seed {np.round(maes, 2)}", flush=True)
        for s in out:
            out[s][name] = f(E[s])
        # share of the foundation model in the mean of the two predictions, from the validation people
        w = min(np.linspace(0, 1, 11), key=lambda k: e9.person_mae(B["val"], k * out["val"][name] + (1 - k) * out["val"]["net"]).mean())
        print(f"net + {name}: weight {w:.1f}", flush=True)
        for s in out:
            out[s][f"net+{name}"] = w * out[s][name] + (1 - w) * out[s]["net"]
    med = M["scale"][0]
    for s, d in out.items():
        d.assign(median=med).to_csv(res / f"fm_pred_{s}.csv", index=False)
    summary(a)


def table(p):
    """MAE per model, and the reduction against our net with a 95% bootstrap CI over people."""
    E = pd.DataFrame({m: e9.person_mae(p, p[m]) for m in ("median", "net", *FMS, *(f"net+{k}" for k in FMS)) if m in p})
    i = np.random.default_rng(31).integers(0, len(E), (N_BOOT, len(E)))
    n = E["net"].to_numpy()
    rows = []
    for m in E:
        r = 1 - E[m].to_numpy()[i].mean(1) / n[i].mean(1)
        rows.append({"model": m, "MAE_ms": E[m].mean(), "better_than_net": 1 - E[m].mean() / n.mean(), "lo": np.percentile(r, 2.5), "hi": np.percentile(r, 97.5)})
    return pd.DataFrame(rows).set_index("model")


def verdict(t, chosen):
    r = t.loc[chosen]
    return "yes (check on people outside the pretraining)" if r.lo > 0 and r.better_than_net >= GAIN else "no" if r.hi < GAIN else "undecided"


def summary(a):
    res = Path(a.results)
    v, t = (table(pd.read_csv(res / f"fm_pred_{s}.csv")) for s in ("val", "test"))
    print("validation people\n", v.round(3).to_string(), "\ntest people\n", t.round(3).to_string(), sep="")
    alone = v.loc[list(FMS)].MAE_ms.idxmin(); both = v.loc[[f"net+{k}" for k in FMS]].MAE_ms.idxmin()
    print(f"VERDICT is {alone} better than our net: {verdict(t, alone)}")
    print(f"VERDICT does it add to our net ({both}): {verdict(t, both)}")
    if (res / "fm_pred_old.csv").exists():
        d = pd.read_csv(res / "fm_pred_old.csv")
        for ds, q in d.groupby("dataset"):
            for m in ("net", *FMS):
                r, lo, hi, n = e10.person_corr(q, m)
                print(f"other device, {ds}, {m}: r over {n} people {r:.2f} [{lo:.2f}, {hi:.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--fm", default=str(HERE.parent / "exp08b_information/work/fm"))
    ap.add_argument("--work9", default=str(HERE.parent / "exp09_delay_vitaldb/work"))
    ap.add_argument("--records", default=str(HERE.parent / "exp08_flow_uncertainty/work/records.pkl"))
    ap.add_argument("--results", default=str(HERE / "results"))
    a = ap.parse_args()
    {"run": run, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
