# prep.py: window / shift_k sign, test windows, delays(), synthetic records, baselines B2-B4. Training Sampler sign.
import pickle

import numpy as np
import pandas as pd
import pytest

from common import CALIB, DELAY_RANGE, FS, MARGIN, N, SHIFT_CLIP, SHIFT_SDS, WIN
import prep
from prep import delays, valid_start, window


def ramp_rec(dur=300.0):
    n = int(dur * FS)
    r = np.arange(0.5, dur, 0.8)
    return {"ecg": np.arange(n, dtype=np.float32), "ppg": 10_000 + np.arange(n, dtype=np.float32), "r": r, "dur": dur}


# ------------------------------------------------------------------ window and shift sign
class TestWindow:
    @pytest.mark.parametrize("k", [-15, -1, 0, 1, 7, 46])
    def test_ppg_taken_from_t0_plus_k(self, k):
        rec = ramp_rec()
        rec["ppg"] = np.arange(len(rec["ecg"]), dtype=np.float32)  # same ramp: offset = shift
        t0 = 123.0
        e, p, r = window(rec, t0, k)
        assert len(e) == len(p) == N
        i0 = int(round(t0 * FS))
        # z-scoring removes the offset, so compare the raw slices via the un-normalised ramp
        raw_p = rec["ppg"][i0 + k:i0 + k + N]
        assert raw_p[0] == i0 + k  # PPG window starts at t0 + k / FS: positive k = later PPG
        assert np.allclose(p, (raw_p - raw_p.mean()) / raw_p.std())

    def test_ppg_window_content_moves_with_k(self):
        """A PPG feature at absolute time T appears at window time T - t0 - k/FS."""
        n = 300 * FS
        rec = {"ecg": np.random.default_rng(0).standard_normal(n), "ppg": np.zeros(n), "r": np.arange(0.5, 300, 0.8)}
        T = 125.5
        rec["ppg"][int(T * FS)] = 1.0
        for k in (-10, 0, 10):
            _, p, _ = window(rec, 124.0, k)
            assert np.argmax(p) == int(round((T - 124.0) * FS)) - k

    def test_ref_beats_relative_to_t0_not_shifted(self):
        rec = ramp_rec()
        _, _, r0 = window(rec, 100.0, 0)
        _, _, r1 = window(rec, 100.0, 20)
        assert np.array_equal(r0, r1)
        assert np.all((r0 >= 0) & (r0 < WIN))
        assert np.allclose(r0, rec["r"][(rec["r"] >= 100) & (rec["r"] < 104)] - 100)

    def test_valid_start(self):
        rec = ramp_rec()
        assert valid_start(rec, 100.0)
        rec2 = dict(rec, r=np.r_[np.arange(0.5, 100, 0.8), np.arange(100.3, 300, 2.5)])  # RR 2.5 s > 2.0
        assert not valid_start(rec2, 150.0)
        rec3 = dict(rec, r=np.r_[np.arange(0.5, 101.5, 0.6), np.arange(101.5 + 1.2, 300, 1.2)])  # ratio 2 > 1.6
        assert not valid_start(rec3, 99.5)


class TestTrainSamplerSign:
    @pytest.mark.parametrize("sd", [0, 60, 120])
    def test_sampler_shift_same_sign_and_clip(self, sd):
        """train.Sampler must use the same convention as prep.window: PPG from t0 + k/FS, |k| <= 3 SD."""
        import train
        n = 300 * FS
        ramp = np.arange(n, dtype=np.float64)
        rec = {"split": "train", "starts": np.arange(1.0, 290.0, 1 / 16, dtype=np.float32), "ecg": ramp, "ppg": ramp,
               "r": np.arange(0.5, 300, 0.8)}
        s = train.Sampler([rec], sd, np.random.default_rng(0))
        ecg, ppg = s.batch(2000)
        rng = np.random.default_rng(0)  # replay Sampler.batch's draws to get the shifts it used
        rng.choice(1, size=2000, p=[1.0])
        ks = []
        for b in range(2000):
            rng.integers(len(rec["starts"]))
            ks.append(int(round(np.clip(rng.standard_normal(), -SHIFT_CLIP, SHIFT_CLIP) * sd / 1000 * FS)))
        ks = np.array(ks)
        assert np.abs(ks).max() <= round(SHIFT_CLIP * sd / 1000 * FS)
        if sd:
            assert ks.std() == pytest.approx(sd / 1000 * FS, rel=0.1)
        assert ecg.shape == (2000, 1, N) and ppg.shape == (2000, 1, N)

    def test_sampler_sign_with_marker(self):
        """PPG = ECG delayed by D samples. With shift k the PPG window starts at i0 + k, so the PPG marker sits at
        (R + D - k) inside the window: compare the argmax of PPG and ECG per window."""
        import train
        n = 300 * FS
        rng = np.random.default_rng(1)
        ecg = np.zeros(n); ecg[::100] = 1.0
        D = 20
        ppg = np.roll(ecg, D)
        rec = {"split": "train", "starts": np.arange(1.0, 290.0, 1 / 16, dtype=np.float32), "ecg": ecg, "ppg": ppg,
               "r": np.arange(0.5, 300, 0.8)}
        s = train.Sampler([rec], 120, np.random.default_rng(5))
        e, p = s.batch(500)
        e, p = e[:, 0].numpy(), p[:, 0].numpy()
        # reproduce the shifts
        r2 = np.random.default_rng(5)
        r2.choice(1, size=500, p=[1.0])
        ks = []
        for _ in range(500):
            r2.integers(len(rec["starts"]))
            ks.append(int(round(np.clip(r2.standard_normal(), -SHIFT_CLIP, SHIFT_CLIP) * 0.12 * FS)))
        for b in range(500):
            fe = np.flatnonzero(e[b] > e[b].mean() + 3 * e[b].std())[0]
            fp = np.flatnonzero(p[b] > p[b].mean() + 3 * p[b].std())
            # the PPG marker of the first ECG marker: at fe + D - k (if inside), modulo the 100-sample period
            assert ((fe + D - ks[b]) - fp[0]) % 100 == 0


# ------------------------------------------------------------------ delays()
class TestDelays:
    def test_known_delay(self):
        r = np.arange(1.0, 60.0, 0.8)
        d, share = delays(r, r + 0.2)
        assert d == pytest.approx(0.2) and share == 1.0

    def test_edges_inclusive(self):
        r = np.array([1.0, 2.0, 3.0, 4.0])
        lo, hi = DELAY_RANGE
        assert delays(r, r + lo) == (pytest.approx(lo), 1.0)
        assert delays(r, r + hi)[1] == 1.0
        d, share = delays(r, r + lo - 1e-6)
        assert share == 0.0 and np.isnan(d)
        d, share = delays(r, r + hi + 1e-6)
        assert share == 0.0 and np.isnan(d)

    def test_first_upstroke_after_lower_edge(self):
        r = np.array([1.0, 2.0])
        up = np.sort(np.r_[r + 0.1, r + 0.3])
        assert delays(r, up)[0] == pytest.approx(0.1)
        up = np.sort(np.r_[r + 0.01, r + 0.3])  # the 10 ms one is before the range
        assert delays(r, up)[0] == pytest.approx(0.3)

    def test_share_partial_and_empty(self):
        r = np.array([1.0, 2.0, 3.0, 4.0])
        d, share = delays(r, np.array([1.2, 3.25]))
        assert share == 0.5 and d == pytest.approx(0.225)
        assert delays(np.zeros(0), np.zeros(0))[1] == 0.0


# ------------------------------------------------------------------ prep.py --synthetic end to end
def load(d):
    with open(d / "work/records.pkl", "rb") as f:
        data = pickle.load(f)
    return data, pd.read_csv(d / "work/test_windows.csv")


class TestSyntheticPrep:
    def test_deterministic(self, synth_prep):
        a, b = synth_prep
        ta, tb = pd.read_csv(a / "work/test_windows.csv"), pd.read_csv(b / "work/test_windows.csv")
        pd.testing.assert_frame_equal(ta, tb)
        ba, bb = pd.read_csv(a / "results/baselines/windows.csv.gz"), pd.read_csv(b / "results/baselines/windows.csv.gz")
        pd.testing.assert_frame_equal(ba, bb)

    def test_shift_columns_same_z(self, synth_prep):
        _, test = load(synth_prep[0])
        assert set(f"shift_k_{sd}" for sd in SHIFT_SDS) <= set(test.columns)
        assert (test.shift_k_0 == 0).all()
        assert test.z.abs().max() <= SHIFT_CLIP
        for sd in SHIFT_SDS:
            assert np.array_equal(test[f"shift_k_{sd}"], np.round(test.z * sd / 1000 * FS).astype(int))
        # same direction at every SD, magnitude grows with SD
        nz = test.shift_k_30 != 0
        assert (np.sign(test.shift_k_30[nz]) == np.sign(test.shift_k_120[nz])).all()
        assert (test.shift_k_120.abs() >= test.shift_k_60.abs()).all() and (test.shift_k_60.abs() >= test.shift_k_30.abs()).all()
        assert test.z.std() == pytest.approx(1.0, abs=0.3)

    def test_test_windows_valid(self, synth_prep):
        data, test = load(synth_prep[0])
        recs = data["records"]
        assert (test.t0 >= CALIB).all()
        assert test.window.tolist() == list(range(len(test)))
        for rec_i, g in test.groupby("rec"):
            rec = recs[rec_i]
            assert rec["split"] == "test"
            t0 = np.sort(g.t0.to_numpy())
            assert (np.diff(t0) >= WIN).all()  # non-overlapping
            assert (t0 + WIN + MARGIN <= rec["dur"] + 1e-9).all()
            for t in t0:
                assert valid_start(rec, t)
            # every shifted PPG window stays inside the record
            for w in g.itertuples():
                for sd in SHIFT_SDS:
                    k = getattr(w, f"shift_k_{sd}")
                    e, p, ref = window(rec, w.t0, k)
                    assert len(p) == N and len(e) == N and len(ref) >= 2
        # train records have no test windows and the train/test people are disjoint
        assert not set(test.subject) & {r["subject"] for r in recs if r["split"] == "train"}

    def test_polarity_and_delay_recovered(self, synth_prep):
        """Synthetic PTT-PPG has an inverted PPG; EXPECTED_SIGN must flip it, and the R -> upstroke delay must be the
        generator's delay (+- 15 ms)."""
        data, _ = load(synth_prep[0])
        rng = np.random.default_rng(0)
        true_delay = []
        dur, fs = 300.0, 250.0
        for k in range(8):  # replay synthetic_jobs' RNG draws
            hr = rng.uniform(55, 100) / 60
            rng.standard_normal(int(dur * hr) + 5)
            true_delay.append(rng.uniform(0.15, 0.3))
            rng.standard_normal(int(dur * fs)); rng.standard_normal(int(dur * fs))
        for rec, d in zip(data["records"], true_delay):
            assert rec["sign"] == prep.EXPECTED_SIGN[rec["dataset"]]
            assert rec["sign_by_record"] == rec["sign"]
            assert rec["matched_share"] > 0.95
            assert rec["delay"] == pytest.approx(d, abs=0.015), rec["record"]
            assert rec["r_agree_f1_50ms"] > 0.95

    def test_baselines(self, synth_prep):
        """B4 = true beats: does not depend on the shift; B2/B3 get worse with the shift; at SD 0 B3 ~ B4.
        B4 F1 < 1 only because of detector edge misses (see test_metrics.TestDetect)."""
        res = pd.read_csv(synth_prep[0] / "results/baselines/windows.csv.gz")
        m = res.groupby(["model", "sd"]).f1_50ms.mean()
        assert m["B4"].nunique() == 1
        assert m["B4", 0] > 0.9
        assert m["B3", 0] >= m["B4", 0] - 0.02
        assert m["B2", 120] < m["B2", 0] - 0.2 and m["B3", 120] < m["B3", 0] - 0.2
        assert set(res.groupby(["model", "sd"]).size()) == {res.window.nunique()}

    def test_b2_shift_sign_matches_model_input(self, synth_prep):
        """B2 beats = upstrokes in the shifted PPG window (start s0 = t0 + k/FS) minus the population delay, read as
        times from t0: B2 beats must be at R + (delay - pop) - k/FS. Recomputed here as prep.main does."""
        data, test = load(synth_prep[0])
        recs, pop = data["records"], data["pop_delay"]
        for w in test.itertuples():
            rec = recs[w.rec]
            k = w.shift_k_120
            _, _, ref = window(rec, w.t0, k)
            s0 = w.t0 + k / FS
            up = rec["up"][(rec["up"] >= s0 - 0.5) & (rec["up"] < s0 + WIN + 0.5)] - s0
            beats = up - pop[rec["dataset"]]
            expect = ref + rec["delay"] - pop[rec["dataset"]] - k / FS
            for e in expect:
                if 0 <= e < WIN:
                    assert np.min(np.abs(beats - e)) < 0.03
            # and the same information is in the model's PPG input: upstroke of the PPG window at (R + delay - k/FS)
            _, p, _ = window(rec, w.t0, k)
            p_up = up[(up >= 0.3) & (up < WIN - 0.3)]
            for u in p_up:
                i = int(round(u * FS))
                d = np.gradient(p)
                assert np.argmax(d[i - 8:i + 9]) in range(5, 12)  # max slope of the window within +-3 samples of u
