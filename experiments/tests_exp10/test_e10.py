"""Exp 10: verdicts on made-up tables with a known answer, the shift of the PPG, foundation-model verdict and transfer."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

X = Path(__file__).resolve().parents[1] / "exp10_delay_to_ecg"
sys.path.insert(0, str(X))
import e10  # noqa: E402
import fm_delay  # noqa: E402

FS = e10.FS


def per(pop, pred, none, true=0.95, n=200, sd=0.05):
    r, rows = np.random.default_rng(0), []
    base = 0.1 * r.standard_normal(n)
    for arm, how, m in (("align", "pop", pop), ("align", "pred", pred), ("align", "true", true), ("none", "none", none)):
        f = m + base + sd * r.standard_normal(n)
        rows.append(pd.DataFrame({"model": "fm", "arm": arm, "delay": how, "n": 10, "subject": range(n), "f1_25ms": f, "f1_50ms": f, "pearson": f, "es": -f}))
    return pd.concat(rows).set_index(["model", "arm", "delay", "n", "subject"])


@pytest.mark.parametrize("pop,pred,none,want", [(0.6, 0.7, 0.62, ("yes", "yes")), (0.6, 0.7, 0.71, ("yes", "no")), (0.6, 0.61, 0.55, ("no", "yes")),
                                                (0.6, 0.65, 0.63, ("undecided", "yes")), (0.6, 0.7, 0.685, ("yes", "yes"))])
def test_verdicts(pop, pred, none, want):
    _, v = e10.verdicts(per(pop, pred, none))
    assert tuple(v.values()) == want


def piece(delay, lag0=0.7):
    """One pulse per beat: a narrow ECG peak at R, a wave whose maximum is at R + delay."""
    r = np.arange(0.4, 20, 0.8)
    t, tp = np.arange(e10.NCH) / FS, (np.arange(e10.NCH + 2 * e10.NPAD) - e10.NPAD) / FS + lag0
    e = np.exp(-0.5 * ((t[:, None] - r) / 0.015) ** 2).sum(1)
    p = np.exp(-0.5 * ((tp[:, None] - np.arange(-2, 30) * 0.8 - 0.4 - delay) / 0.1) ** 2).sum(1)
    return {"lag0": lag0, "ecg": e[None].astype(np.float16), "ppg": p[None].astype(np.float16), "meta": [{"delay_ms": 1000 * delay, "r": r, "caseid": 1}]}


@pytest.mark.parametrize("delay", [0.62, 0.7, 0.81])
def test_align_puts_the_wave_on_the_r_peak(delay):
    D = piece(delay)
    lag = lambda arm: np.argmax([np.dot(e, np.roll(p, -k)) for k in range(-30, 31)]) - 30
    e, p = e10.cut(D, 0, 200, e10.extra_of(D, 0, "align"))
    assert lag("align") == 0
    e, p = e10.cut(D, 0, 200, e10.extra_of(D, 0, "none"))
    assert lag("none") == pytest.approx((delay - 0.7) * FS, abs=1)


def test_f1_at_25_ms_is_scored():
    D = piece(0.7)
    y = e10.zs(D["ecg"][0].astype(float))[:e10.N]
    r = D["meta"][0]["r"]
    m, _ = e10.window_metrics(np.roll(y, 5), y, r[r < 4])          # 39 ms late
    assert m["f1_25ms"] == 0 and m["f1_50ms"] > 0.8


def test_person_corr_and_transfer():
    r = np.random.default_rng(1)
    d = pd.DataFrame({"subject": np.repeat(np.arange(15), 10), "dataset": "A", "delay_ms": np.repeat(200 + 20 * r.standard_normal(15), 10)})
    d["net"] = 700 + 0.5 * (d.delay_ms - 200) + 5 * r.standard_normal(150)
    assert e10.show_transfer(d)["A"]
    d["net"] = 700 + 5 * r.standard_normal(150)
    assert not e10.show_transfer(d)["A"]


@pytest.mark.parametrize("k,want", [(0.8, "yes"), (1.0, "undecided"), (1.3, "no")])
def test_foundation_verdict(k, want):
    r, n = np.random.default_rng(2), 300
    y, e = 715 + 25 * r.standard_normal(n * 5), 18 * r.standard_normal(n * 5)
    p = pd.DataFrame({"caseid": np.repeat(np.arange(n), 5), "delay_ms": y, "median": 715.0, "net": y + e, "papagei": y + k * r.permutation(e), "anyppg": y + 2 * e})
    assert fm_delay.verdict(fm_delay.table(p), "papagei").startswith(want)
