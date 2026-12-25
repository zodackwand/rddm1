"""align.py: folds, shifts, conditions."""
import numpy as np
import pytest

import align
from common import FS, N, WIN
from prep import window


def rec(subject="s1", record="s1_sit", ds="PTT-PPG", delay=0.25, split="train"):
    n = 200 * FS
    r = np.arange(1.0, 198.0, 0.8)
    t = np.arange(n) / FS
    ecg = np.exp(-0.5 * (((t[:, None] - r[None]) / 0.012) ** 2)).sum(1).astype(np.float32)
    ppg = np.tanh((((t[:, None] - r[None] - delay) / 0.04))).sum(1).astype(np.float32)  # steepest at r + delay
    return {"dataset": ds, "subject": subject, "record": record, "split": split, "dur": n / FS, "ecg": ecg, "ppg": ppg, "r": r,
            "up": r + delay, "delay": delay, "delay_calib": delay, "matched_share": 1.0, "starts": np.arange(1.0, 190.0)}


def test_folds_cover_training_people_once():
    rs = [rec(f"s{i}", f"s{i}_{a}") for i in range(15) for a in ("sit", "run")] + [rec(f"{i:04d}", f"{i:04d}", "CAPNO") for i in range(33)]
    rs.append(rec("s99", "s99_sit", split="test"))
    f = align.split_folds(rs)
    assert len(f) == 48 and "s99" not in f
    assert [sum(v == k for s, v in f.items() if s[0] == "s") for k in range(3)] == [5, 5, 5]
    assert [sum(v == k for s, v in f.items() if s[0] != "s") for k in range(3)] == [11, 11, 11]


@pytest.mark.parametrize("delay", [0.1, 0.25, 0.4])
def test_aligned_record_has_upstrokes_on_r(delay):
    r = align.shifted(rec(delay=delay), align.to_k(delay))
    assert np.allclose(r["up"], r["r"], atol=0.5 / FS)
    _, p, ref = window(r, 20.0)
    d = np.gradient(p)
    for q in ref[(ref > 0.2) & (ref < WIN - 0.2)]:
        i = int(round(q * FS))
        assert abs(np.argmax(d[i - 12:i + 13]) - 12) <= 1
    # moving the record or moving the window is the same input
    assert np.allclose(p, window(rec(delay=delay), 20.0, align.to_k(delay))[1])


def test_conditions_use_only_what_they_may():
    sit, run = rec(delay=0.25), rec(record="s1_run", delay=0.18)
    run["delay_calib"] = 0.19
    pop, rest = {"PTT-PPG": 0.22}, align.rest_delays([run, sit])
    assert align.delay_for({"dataset": "PTT-PPG"}, "pop", pop, rest, 130.0) == 0.22
    assert align.delay_for(run, "calib", pop, rest, 130.0) == 0.19
    assert align.delay_for(run, "calib1", pop, rest, 130.0) == 0.25
    assert align.delay_for(run, "oracle", pop, rest, 130.0) == pytest.approx(0.18)
    run["delay_calib"] = np.nan
    assert align.delay_for(run, "calib", pop, rest, 130.0) == 0.22


def test_plain_mse_meanflow_is_unweighted():
    import torch
    from train import loss_fn
    net = lambda z, c, r, t: 0 * z
    x = torch.randn(8, 1, N)
    torch.manual_seed(0); a = loss_fn("mfp", net, x, x)
    torch.manual_seed(0); b = loss_fn("mf", net, x, x)
    assert float(a[0]) == pytest.approx(float(b[1])) and float(b[0]) == pytest.approx(1.0, abs=0.01)


def test_implied_delay():
    import pandas as pd
    base = {"arm": "none", "delay": "none", "n": 1, "matched_share": 1.0, "dataset": "CAPNO", "pop_delay_ms": 280.0, "f1_50ms": 0.9}
    true = [200.0, 300.0, 400.0]
    d = pd.DataFrame([{**base, "model": m, "subject": str(i), "record": str(i), "true_delay_ms": t, "err_ms": e(t)}
                      for i, t in enumerate(true) for m, e in (("fm", lambda t: 10.0), ("reg", lambda t: t - 280.0))])
    g, out = align.implied_delay(d)
    assert out.loc[("fm", "CAPNO"), "mae_net"] == 10 and out.loc[("fm", "CAPNO"), "r"] == pytest.approx(1)
    assert out.loc[("reg", "CAPNO"), "mae_net"] == pytest.approx(out.loc[("reg", "CAPNO"), "mae_pop"])  # median delay = no knowledge
