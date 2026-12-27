"""Exp 11: verdicts on made-up samples with a known answer; the losses agree with exp08; one latent run learns."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

X = Path(__file__).resolve().parents[1] / "exp11_meanflow_why"
sys.path.insert(0, str(X))
import toy11 as T  # noqa: E402


def samples(core=6.0, miss=0.0, height=1.0, seed=0):
    r = np.random.default_rng(seed)
    q = r.uniform(44, 84, 1000)
    P, H = q + core * r.standard_normal((20, 1000)), np.full((20, 1000), height)
    m = r.random((20, 1000)) < miss
    return np.where(m, r.uniform(0, 128, m.shape), P), np.where(m, 0.3, H), q


def test_describe_separates_misses_from_the_core():
    P, H, q = samples()
    d = T.describe(H, P, q)
    assert d["spread"] == pytest.approx(5.92, abs=0.1) and d["core"] == pytest.approx(6, abs=0.1) and d["misses"] < 0.002
    P, H, q = samples(miss=0.08)
    d = T.describe(H, P, q)
    assert d["spread"] > 8 and 5.4 < d["core"] < 6.9 and d["misses"] == pytest.approx(0.08, abs=0.01)


def rows(good=(), core=4.0, spread=9.0):
    out = []
    for sp, vs in (("signal", T.VARIANTS), ("coord", T.LAT_VARIANTS), ("ae", T.LAT_VARIANTS)):
        for v in vs:
            for s in T.SEEDS:
                for st in (1, 2):
                    g = (sp, v) in good
                    out.append(dict(space=sp, variant=v, seed=s, steps=st, last=True, height=1.0 if g else 0.8, spread=6.0 if g else spread, core=6.0 if g else core, misses=0))
    return pd.DataFrame(out)


def test_verdicts():
    k1, k2, k3 = "1 what spoils the spread", "2 which training cures it in signal space, 1 step", "3 does a latent cure one step"
    v = T.verdicts(rows())
    assert v[k1].startswith("the whole") and v[k2] == "none" and v[k3].startswith("no:")
    v = T.verdicts(rows({("signal", "mfU"), ("coord", "mf")}, core=6.0))
    assert v[k1].startswith("rare misses") and v[k2] == "mfU" and v[k3].startswith("only when")
    v = T.verdicts(rows({("ae", "mfU"), ("signal", "mf"), ("signal", "mfL")}))
    assert v[k1].startswith("nothing") and v[k3].startswith("yes")
    d = rows({("signal", "mfU"), ("ae", "mf")})
    v = T.verdicts(d[~((d.variant == "mfU") & (d.seed == 3))])
    assert "mfU" in v[k2] and v[k2].startswith("incomplete") and v[k3] == "incomplete"


def test_losses_match_exp08():
    from train import loss_fn
    net = T.UNet1D(*T.NETS["small"])
    x, c, _, _ = T.batch(16, "cpu")
    for v in ("fm", "mf"):
        torch.manual_seed(5); a = T.loss_of(v, net, x, c)
        torch.manual_seed(5); b = loss_fn(v, net, x, c)[0]
        assert float(a) == pytest.approx(float(b), rel=1e-4)


def test_long_jumps_are_trained_more():
    torch.manual_seed(0)
    gap = {v: float(((lambda t, r: t - r)(*T.times(v, 400000, "cpu")) > 0.9).float().mean()) for v in ("mf", "mfU")}
    assert gap["mfU"] > 50 * max(gap["mf"], 1e-6)


def test_latent_flow_learns(tmp_path):
    T.latent_run(("coord", "fm", 1, tmp_path, 2500, 200))
    z = np.load(next(tmp_path.glob("*.npz")))
    d = T.describe(z["height"][3], z["pos"][3], z["q"])
    assert d["height"] > 0.95 and 4.8 < d["spread"] < 7.2
