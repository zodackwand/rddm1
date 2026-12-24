# exp08b infolib (phase, wrapped-Gaussian + uniform density, Gaussian shape bits, people CI, MMG shuffled control)
# and exp07 clock (beat-lag quality curve and tracker).
import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

import infolib as il


# ------------------------------------------------------------------ phase and windows
class TestPhase:
    def test_phase_of(self):
        assert il.phase_of([1.0, 3.0], 1.5) == (pytest.approx(0.25), pytest.approx(2.0))
        assert il.phase_of([3.0, 1.0, 5.0], 2.0) == (pytest.approx(0.5), pytest.approx(2.0))  # unsorted input
        assert il.phase_of([1.0, 3.0], 1.0)[0] == 0.0             # at the R before: phase 0
        assert np.isnan(il.phase_of([1.0, 3.0], 3.0)[0])          # at the last R: no RR around t
        assert np.isnan(il.phase_of([2.5], 2.0)[0]) and np.isnan(il.phase_of([], 2.0)[0])
        assert il.phase_of(np.array([0.5, 1.5, 2.6]))[0] == pytest.approx(0.5 / 1.1)  # default t = window centre (2 s)

    def test_wrap(self):
        assert il.wrap(0.7) == pytest.approx(-0.3)
        assert il.wrap(-0.7) == pytest.approx(0.3)
        assert il.wrap(0.25) == pytest.approx(0.25)
        assert il.wrap(0.5) == pytest.approx(-0.5) and il.wrap(-0.5) == pytest.approx(-0.5)
        assert np.allclose(il.wrap(np.array([1.1, -2.1])), [0.1, -0.1])

    def test_time_x_circle(self):
        phi = np.random.default_rng(0).random(1000)
        x = il.time_x(phi, np.random.default_rng(1))
        ang = np.arctan2(x[:, 1], x[:, 0]) / (2 * np.pi) % 1
        assert np.allclose(ang, phi)
        rho = np.hypot(x[:, 0], x[:, 1])
        assert rho.min() >= 0.5 and rho.max() <= 1.5

    def test_beat_cut_and_central_beat(self):
        ecg = np.arange(il.N, dtype=float)
        b = il.beat_at(ecg, 1.0)
        assert len(b) == il.BEAT == 90 and b[il.HALF0] == 128.0   # R at index 32
        assert il.beat_at(ecg, 0.1) is None and il.beat_at(ecg, 3.8) is None
        beat, t = il.central_beat(ecg, np.array([0.7, 1.9, 2.6]))
        assert t == 1.9 and beat[32] == round(1.9 * 128)

    def test_ppg_window_centre_shift_and_padding(self):
        n = 200 * il.FS
        rec = {"ppg": np.zeros(n)}
        T = 101.0
        rec["ppg"][int(T * il.FS)] = 1.0
        for k in (-8, 0, 8):
            p = il.ppg_window(rec, 99.0, length=il.N, shift_k=k)  # centre at 101 s + k samples
            assert np.argmax(p) == il.N // 2 - k
        p = il.ppg_window({"ppg": np.ones(100) + np.arange(100)}, 0.0, length=il.N)  # mostly outside: zero padded
        assert len(p) == il.N and np.isfinite(p).all()

    def test_pulse_at_interpolates(self):
        ppg = np.arange(il.N, dtype=float)
        pl = il.pulse_at(ppg, 1.0 + 0.5 / il.FS)
        assert len(pl) == 90 and pl[13] == pytest.approx(128.5)


# ------------------------------------------------------------------ time density
class TestTimeDensity:
    @pytest.mark.parametrize("mu,sigma,pi,rr", [(0.0, 0.02, 0.0, 1.0), (0.03, 0.06, 0.1, 0.7), (-0.05, 0.12, 0.3, 1.2),
                                                (0.0, 0.25, 0.0, 0.8)])
    def test_normalised_on_circle(self, mu, sigma, pi, rr):
        f = lambda ph: il.time_density(np.array([ph]), np.array([0.3]), np.array([rr]), mu, sigma, pi)[0]
        tot, _ = integrate.quad(f, 0, 1, limit=400, points=[0.3, (0.3 + mu / rr) % 1])
        assert tot == pytest.approx(1.0, abs=1e-4)

    def test_no_prediction_is_zero_bits(self):
        d = il.time_density(np.array([0.1, 0.5]), np.array([np.nan, 0.5]), np.array([1.0, 1.0]), 0, 0.02, 0.0)
        assert d[0] == 1.0 and d[1] > 10

    def test_fit_time_recovers_parameters_and_bits(self):
        rng = np.random.default_rng(0)
        n = 6000
        rr = rng.uniform(0.7, 1.1, n)
        phi = rng.random(n)
        err = rng.normal(0.02, 0.03, n)                    # s
        miss = rng.random(n) < 0.15
        phi_hat = np.where(miss, rng.random(n), (phi - err / rr) % 1)
        p = il.fit_time(phi, phi_hat, rr)
        assert p["mu"] == pytest.approx(0.02, abs=0.003) and p["sigma"] == pytest.approx(0.03, abs=0.003)
        assert p["pi"] == pytest.approx(0.15, abs=0.03)
        bits = il.time_bits(phi, phi_hat, rr, p).mean()
        assert bits > 1.5  # ~ log2(rr / (sqrt(2 pi e) 0.03)) diluted by misses

    def test_shuffled_control_zero_bits(self):
        """Fit on shuffled pairs, evaluate on other shuffled pairs: ~0 bits (slightly negative is fine)."""
        rng = np.random.default_rng(1)
        n = 4000
        rr = np.full(n, 0.9)
        phi = rng.random(n)
        phi_hat = (phi - rng.normal(0, 0.02, n) / 0.9) % 1
        perm_tr, perm_te = rng.permutation(n // 2), rng.permutation(n // 2)
        tr, te = slice(0, n // 2), slice(n // 2, n)
        p = il.fit_time(phi[tr], phi_hat[tr][perm_tr], rr[tr])
        bits = il.time_bits(phi[te], phi_hat[te][perm_te], rr[te], p)
        assert abs(bits.mean()) < 0.05
        p2 = il.fit_time(phi[tr], phi_hat[tr], rr[tr])  # unshuffled: close to the Gaussian theory
        theory = math.log2(0.9 / (math.sqrt(2 * math.pi * math.e) * 0.02))
        assert il.time_bits(phi[te], phi_hat[te], rr[te], p2).mean() == pytest.approx(theory, abs=0.15)


# ------------------------------------------------------------------ Gaussian shape estimator
class TestGaussShape:
    def make(self, n, rho, rng, shuffle=False):
        F = rng.standard_normal((n, 4))
        Z = rho * F[:, :3] + math.sqrt(1 - rho ** 2) * rng.standard_normal((n, 3))
        if shuffle:
            F = F[rng.permutation(n)]
        return F, Z

    def test_known_information(self):
        rng = np.random.default_rng(0)
        rho = 0.8
        tr, va, te = (self.make(n, rho, rng) for n in (4000, 2000, 4000))
        bits, al = il.gauss_shape(*tr, *va, *te)
        truth = -3 * 0.5 * math.log2(1 - rho ** 2)  # 3 independent coordinates
        assert bits.mean() == pytest.approx(truth, abs=0.1)

    def test_shuffled_zero(self):
        rng = np.random.default_rng(1)
        tr, va, te = (self.make(n, 0.8, rng, shuffle=True) for n in (4000, 2000, 4000))
        bits, _ = il.gauss_shape(*tr, *va, *te)
        assert abs(bits.mean()) < 0.03


# ------------------------------------------------------------------ people CI, split rule
def test_people_ci():
    df = pd.DataFrame({"subject": ["a", "a", "b", "b", "c"], "v": [1.0, 3.0, 4.0, 4.0, 7.0]})
    r = il.people_ci(df, "v")
    assert r["n_people"] == 3 and r["bits_mean"] == pytest.approx(13 / 3)  # person means 2, 4, 7
    from scipy import stats
    h = stats.t.ppf(0.975, 2) * np.std([2, 4, 7], ddof=1) / math.sqrt(3)
    assert r["ci_lo"] == pytest.approx(13 / 3 - h) and r["ci_hi"] == pytest.approx(13 / 3 + h)
    assert np.isnan(il.people_ci(df.iloc[:2], "v")["ci_lo"])


def test_val_people_same_rule_as_train():
    """infolib.val_people must give exactly exp08 train.py's validation people."""
    records = [{"subject": f"{ds[0]}{i}", "split": "train", "dataset": ds} for ds in ("PTT-PPG", "CAPNO") for i in range(20)]
    records += [{"subject": "t1", "split": "test", "dataset": "CAPNO"}]
    rng7 = np.random.default_rng(7)
    expect = set()
    for ds, k in il.VAL_PEOPLE.items():  # train.py lines with rng7 (copied rule)
        people = sorted({r["subject"] for r in records if r["split"] == "train" and r["dataset"] == ds})
        expect |= set(rng7.choice(people, size=min(k, max(len(people) - 1, 0)), replace=False))
    import train
    assert train.VAL_PEOPLE == il.VAL_PEOPLE
    assert il.val_people(records) == expect


# ------------------------------------------------------------------ MMG: quick shuffled control
@pytest.mark.slow
def test_mmg_shuffled_and_informative_quick():
    """x in 2-D, condition = x + noise (I = 2 * 0.5 log2(1 + snr) bits) vs. shuffled condition (0 bits)."""
    import torch
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    snr = 4.0
    truth = 2 * 0.5 * math.log2(1 + snr)

    def make(n, shuffle):
        X = rng.standard_normal((n, 2))
        Fc = X + rng.standard_normal((n, 2)) / math.sqrt(snr)
        return X, (Fc[rng.permutation(n)] if shuffle else Fc)

    res = {}
    for shuffle in (True, False):
        (Xtr, Ftr), (Xva, Fva), (Xte, Fte) = make(6000, shuffle), make(2000, shuffle), make(1000, shuffle)
        net = il.train_mmg(Xtr, Ftr, Xva, Fva, "vec", iters=1500, seed=0)
        ld, orth = il.mmg_bits(net, Xte, Fte, K=32, M=2)
        res[shuffle] = (ld.mean(), orth.mean())
    assert abs(res[True][0]) < 0.25, res
    assert res[True][1] >= 0 and res[True][1] < 0.3, res
    assert res[False][0] == pytest.approx(truth, abs=0.4), (res, truth)


# ------------------------------------------------------------------ exp07 clock: lag quality and tracker
class TestClock:
    def test_quality_curve_true_lag_on_plateau(self):
        import clock
        r = np.arange(0, 120, 0.83)
        p = r + 0.27
        q = clock.quality_curve(r, p)
        assert q.max() == 1.0
        assert q[np.argmin(np.abs(clock.LAGS - 0.27))] == 1.0
        plateau = clock.LAGS[q == 1.0]
        assert plateau.min() == pytest.approx(0.27 - clock.TOL) and plateau.max() == pytest.approx(0.27 + clock.TOL)
        assert q[np.argmin(np.abs(clock.LAGS - (0.27 + 0.83 / 2)))] < 0.1

    @pytest.mark.xfail(strict=True, reason="SUSPICIOUS: best_lag = LAGS[argmax(q)] takes the LEFT edge of the +-TOL "
                                            "plateau, i.e. biased by up to -TOL (-50 ms) for jitter-free fronts")
    def test_best_lag_is_plateau_centre(self):
        import clock
        r = np.arange(0, 200, 0.83)
        p = r + 0.27
        rows = clock.beat_windows(r, p, 200.0)
        assert all(abs(w["best_lag"] - 0.27) <= clock.GRID for w in rows)

    def test_tracker_follows_drift_and_matched_share(self):
        import clock
        rng = np.random.default_rng(0)
        r = np.cumsum(rng.uniform(0.7, 1.0, 1500))
        dur = r[-1]
        lag = lambda t: 0.2 + 0.0002 * t   # slow drift, 0.2 -> ~0.45 s
        p = np.sort(r + lag(r) + rng.normal(0, 0.005, len(r)))
        wins, lags, mids, lag_at = clock.run_tracker(r, p, dur)
        assert np.max(np.abs(lags - lag(mids))) <= clock.TOL + clock.GRID  # anywhere on the +-TOL plateau
        assert clock.matched_share(r, p, lag_at) > 0.95
        assert clock.matched_share(r, p, lambda t: np.zeros_like(t)) < 0.2
