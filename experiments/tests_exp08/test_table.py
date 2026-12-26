"""table.py: beat-time network decoding, energy score, calibration ratio."""
import numpy as np
import pytest
import torch

import table
from common import FS, N
from train import beat_nll


def intensity(beats, sd, mass=1.0):
    t = np.arange(N) / FS
    lam = np.zeros(N)
    for b in beats:
        g = np.exp(-0.5 * ((t - b) / sd) ** 2)
        lam += mass * g / g.sum()
    return lam


BEATS = np.array([0.5, 1.3, 2.0, 2.9, 3.6])


@pytest.mark.parametrize("sd", [0.01, 0.03, 0.06])
def test_decode_point_and_spread(sd):
    lam = intensity(BEATS, sd)
    assert np.allclose(table.beat_point(lam), BEATS, atol=0.012)
    S = table.beat_samples(lam, 4000, np.random.default_rng(0))
    x = np.array([s for s in S if len(s) == 5])
    assert len(x) > 3900
    assert np.allclose(x.std(0), sd, rtol=0.12)


def test_unsure_beats():
    lam = intensity(BEATS[:4], 0.02) + intensity(BEATS[4:], 0.02, mass=0.3)
    assert len(table.beat_point(lam)) == 4
    n = np.mean([len(s) for s in table.beat_samples(lam, 4000, np.random.default_rng(0))])
    assert abs(n - 4.3) < 0.05
    assert table.blobs(np.zeros(N)) == [] and len(table.beat_point(np.zeros(N))) == 0


def test_nll_is_lowest_at_the_true_spread():
    rng = np.random.default_rng(0)
    r = np.zeros((4000, N), np.float32)
    r[np.arange(4000), np.round((2 + 0.05 * rng.standard_normal(4000)) * FS).astype(int)] = 1
    def nll(sd):
        l = torch.log(torch.tensor(intensity([2.0], sd), dtype=torch.float32) + 1e-6)
        net = lambda z, c, a, b: (l + 4).expand(len(c), 1, N)
        return float(beat_nll(net, torch.tensor(r)[:, None], torch.zeros(4000, 1, N)).mean())
    v = {sd: nll(sd) for sd in (0.02, 0.035, 0.05, 0.07, 0.1)}
    assert min(v, key=v.get) == 0.05


def test_energy_score_prefers_the_true_distribution():
    rng = np.random.default_rng(0)
    base = np.zeros(64)
    es = {}
    for s in (0.3, 1.0, 2.0):
        es[s] = np.mean([table.energy_score(base + s * rng.standard_normal((10, 1)), rng.standard_normal() + base) for _ in range(4000)])
    assert min(es, key=es.get) == 1.0
    S, y = rng.standard_normal((1, 64)), rng.standard_normal(64)
    assert table.energy_score(S, y) == pytest.approx(np.sqrt(((S[0] - y) ** 2).mean()))


@pytest.mark.parametrize("n", [4, 20])
@pytest.mark.parametrize("claimed,expect", [(0.03, 1.0), (0.015, 0.5)])
def test_calibration_ratio(n, claimed, expect):
    """Truth ~ N(0, 30 ms) around the centre; samples with the claimed spread: C = claimed / 30, for any n."""
    rng, num, den = np.random.default_rng(1), 0, 0
    for _ in range(4000):
        t = 2 + 0.03 * rng.standard_normal()
        c = table.calibration_sums([np.array([2 + claimed * rng.standard_normal()]) for _ in range(n)], np.array([t]))
        num += c["cal_num"]; den += c["cal_den"]
    C = np.sqrt(num / den)
    want = 1.0 if expect == 1.0 else np.sqrt(claimed ** 2 * (1 + 1 / n) / (0.03 ** 2 + claimed ** 2 / n))
    assert C == pytest.approx(want, rel=0.05)


def test_budgets():
    assert table.sizes(1) == [1, 10, 50, 100] and table.sizes(5) == [1, 2, 10, 20] and table.sizes(25) == [1, 2, 4, 10]


@pytest.mark.slow
def test_beat_network_learns_time_and_spread():
    """PPG bump = beat + N(0, 40 ms) common shift, Sampler and loss as in training: beats found, spread about 40 ms."""
    from common import UNet1D
    from train import Sampler, log_intensity, loss_fn
    torch.manual_seed(0)
    n, r = 60 * FS, np.arange(1.0, 58.0, 0.8)
    r = r + 0.1 * np.random.default_rng(0).standard_normal(len(r))
    t = np.arange(n) / FS
    ppg = np.exp(-0.5 * ((t[:, None] - r[None]) / 0.06) ** 2).sum(1)
    rec = {"split": "train", "starts": np.arange(2.0, 52.0, 0.5), "r": r, "ecg": ppg, "ppg": ppg}
    net = UNet1D((16, 24, 32, 32, 32), 32)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    s = Sampler([rec], 40, np.random.default_rng(1))
    for _ in range(250):
        x, c = s.batch(24, r_map=True)
        loss, _ = loss_fn("beat", net, x, c)
        opt.zero_grad(); loss.backward(); opt.step()
    err, sd, extra = [], [], 0
    zero = Sampler([rec], 0, np.random.default_rng(2))
    x, c = zero.batch(40, r_map=True)
    with torch.no_grad():
        lam = log_intensity(net, c).exp()[:, 0].numpy().astype(float)
    for l, m in zip(lam, x[:, 0].numpy()):
        ref = np.flatnonzero(m) / FS
        ref = ref[(ref > 0.4) & (ref < 3.6)]
        got = table.beat_point(l)
        err += [np.min(np.abs(got - q)) if len(got) else 1 for q in ref]
        smp = table.beat_samples(l, 100, np.random.default_rng(0))
        sd += [np.std([b[np.argmin(np.abs(b - q))] for b in smp if len(b) and np.min(np.abs(b - q)) < 0.2]) for q in ref]
    print(f"median error {1000 * np.median(err):.0f} ms, spread {1000 * np.median(sd):.0f} ms (ideal 40)")
    assert np.median(err) < 0.02
    assert 0.03 < np.median(sd) < 0.055


def test_run_label():
    f = table.run_label
    assert [f(r) for r in ("fm_sd0_s0", "beat_sd0_s0", "beat_sd0_s0_v2_small", "fm_sd0_s0_v2", "fm_sd0_s0_v2_tr30", "fm_sd0_s0_v2_small")] \
        == ["fm", "beat", "beat_v", "fm_v", "fm_v_tr30", "fm_v_small"]
