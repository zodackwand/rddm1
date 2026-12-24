# Known-answer tests: f1, pairs, qrs_shape, synth + window_metrics, r_spread, detect_generated.
import numpy as np
import pytest

import common
from common import FS, N, PAIR_TOL, pairs, qrs_shape, r_spread, synth, window_metrics, zs
from conftest import gauss_ecg, gauss_template
from exp07 import detect_generated, f1, hr_of

# Binary fractions so that tolerance edges are exact in floating point
T = 0.0625  # = 8 samples at 128 Hz


# ------------------------------------------------------------------ f1 (exp07)
class TestF1:
    def test_empty(self):
        assert f1(np.zeros(0), np.zeros(0), 0.05) == 1.0
        assert f1(np.array([1.0]), np.zeros(0), 0.05) == 0.0
        assert f1(np.zeros(0), np.array([1.0]), 0.05) == 0.0

    def test_exact_counts(self):
        ref = np.array([0.5, 1.25, 2.0, 2.75])
        det = np.array([0.5, 1.25 + 0.03125, 2.0 + 0.125, 3.5])  # 2 hits at 50 ms, 3 at 150 ms
        assert f1(det, ref, 0.05) == pytest.approx(2 * 2 / 8)
        assert f1(det, ref, 0.15) == pytest.approx(2 * 3 / 8)

    def test_tolerance_edge_inclusive(self):
        ref = np.array([1.0])
        assert f1(np.array([1.0 + T]), ref, T) == 1.0
        assert f1(np.array([1.0 - T]), ref, T) == 1.0
        assert f1(np.array([1.0 + T + 2 ** -10]), ref, T) == 0.0

    def test_duplicates_count_once(self):
        ref = np.array([1.0, 2.0])
        det = np.array([1.0, 1.0078125, 2.0])  # two detections on the first R
        assert f1(det, ref, 0.05) == pytest.approx(2 * 2 / 5)

    def test_symmetric_in_simple_case(self):
        ref = np.array([0.5, 1.5, 2.5])
        det = np.array([0.5, 1.5])
        assert f1(det, ref, 0.05) == f1(ref, det, 0.05) == pytest.approx(0.8)

    def test_greedy_not_optimal_when_refs_closer_than_2tol(self):
        """Documents: f1 matches each detection to its *nearest* reference only, in detection order. With two
        references closer than 2*tol it can miss a feasible pair. Harmless for exp08 (RR >= 0.3 s > 2 * 0.15 s)."""
        ref = np.array([1.0, 1.0625])
        det = np.array([1.015625, 1.03125])  # both nearest to ref[0]; det[1] is within 50 ms of ref[1]
        assert f1(det, ref, 0.05) == pytest.approx(0.5)  # optimal matching would give 1.0
        assert len(pairs(det, ref, 0.05)) == 2  # pairs() (distance-sorted) finds both

    def test_hr_of(self):
        assert hr_of(np.array([0.0, 1.0, 2.0])) == pytest.approx(60.0)
        assert np.isnan(hr_of(np.array([1.0])))


# ------------------------------------------------------------------ pairs (exp08 common)
class TestPairs:
    def test_one_to_one_nearest_first(self):
        assert pairs([0.9, 1.0], [1.0], 0.15) == [(1, 0)]
        assert pairs([1.0], [0.9, 1.0], 0.15) == [(0, 1)]

    def test_counts_and_indices(self):
        det = [0.5, 1.3, 2.0, 3.9]
        ref = [0.5, 1.25, 2.2, 3.0]
        out = sorted(pairs(det, ref, 0.15))
        assert out == [(0, 0), (1, 1)]
        assert sorted(pairs(det, ref, 0.25)) == [(0, 0), (1, 1), (2, 2)]

    def test_edge_and_duplicates(self):
        assert pairs([1.0 + T], [1.0], T) == [(0, 0)]
        assert pairs([1.0 + T + 2 ** -10], [1.0], T) == []
        assert pairs([1.0, 1.0], [1.0], 0.1) in ([(0, 0)], [(1, 0)])
        assert pairs([], [1.0]) == [] and pairs([1.0], []) == []

    def test_default_tol(self):
        assert PAIR_TOL == 0.15
        assert pairs([1.14], [1.0]) == [(0, 0)] and pairs([1.16], [1.0]) == []


# ------------------------------------------------------------------ qrs_shape
class TestQrsShape:
    @pytest.mark.parametrize("sigma_samples", [2.0, 3.0, 5.0])
    @pytest.mark.parametrize("amp", [0.7, 2.5])
    def test_gaussian_height_and_fwhm(self, sigma_samples, amp):
        i = 200
        y = amp * np.exp(-0.5 * ((np.arange(N) - i) / sigma_samples) ** 2) + 0.3  # baseline 0.3 = median
        h, w = qrs_shape(y, i)
        assert h == pytest.approx(amp, rel=1e-6)
        fwhm_ms = 2 * np.sqrt(2 * np.log(2)) * sigma_samples * 1000 / FS
        assert w == pytest.approx(fwhm_ms, rel=0.03)  # linear interpolation between samples

    def test_subsample_peak(self):
        y = np.exp(-0.5 * ((np.arange(N) - 200.4) / 3.0) ** 2)
        h, w = qrs_shape(y, 200)
        assert h == pytest.approx(y[200])  # height at the given sample, not the true maximum
        assert np.isfinite(w)

    def test_negative_peak_is_nan(self):
        y = -np.exp(-0.5 * ((np.arange(N) - 200) / 3.0) ** 2)
        h, w = qrs_shape(y, 200)
        assert np.isnan(h) and np.isnan(w)

    def test_window_edges(self):
        g = lambda c: np.exp(-0.5 * ((np.arange(N) - c) / 3.0) ** 2)
        h, w = qrs_shape(g(0), 0)       # half of the peak outside the window: height ok, width unknown
        assert h == pytest.approx(1.0) and np.isnan(w)
        h, w = qrs_shape(g(N - 1), N - 1)
        assert h == pytest.approx(1.0) and np.isnan(w)
        h, w = qrs_shape(g(6), 6)       # half-height crossing still inside
        assert np.isfinite(w)

    def test_width_in_ms_scales_with_fs(self):
        y = np.exp(-0.5 * ((np.arange(N) - 256) / 4.0) ** 2)
        _, w = qrs_shape(y, 256)
        assert w == pytest.approx(2.3548 * 4 / FS * 1000, rel=0.02)


# ------------------------------------------------------------------ synth + window_metrics
INTERIOR = np.round(np.array([0.5, 1.3, 2.1, 2.9, 3.6]) * FS) / FS  # on the sample grid, away from the edges


class TestSynthWindowMetrics:
    def test_synth_places_template_peak_at_beat(self):
        tpl = gauss_template()
        y = synth(INTERIOR, tpl)
        assert len(y) == N
        for b in INTERIOR:
            c = int(round(b * FS))
            assert np.argmax(y[c - 10:c + 10]) == 10
            assert y[c] == pytest.approx(tpl.max())

    def test_synth_baseline_and_no_overlap(self):
        tpl = gauss_template()
        y = synth(np.array([]), tpl)
        assert np.allclose(y, (tpl[0] + tpl[-1]) / 2)
        y = synth(np.array([1.0, 1.25]), tpl)  # closer than the template: split at the midpoint
        assert y[int(1.0 * FS)] == pytest.approx(tpl.max()) and y[int(1.25 * FS)] == pytest.approx(tpl.max())

    def test_perfect_prediction(self):
        tpl = gauss_template()
        truth = synth(INTERIOR, tpl)
        m, err = window_metrics(truth.copy(), truth, INTERIOR)
        assert m["rmse"] == 0 and m["pearson"] == pytest.approx(1.0)
        assert m["f1_50ms"] == 1.0 and m["f1_150ms"] == 1.0
        assert m["hr_err"] == pytest.approx(0.0, abs=0.5)
        assert m["qrs_amp_ratio"] == pytest.approx(1.0) and m["qrs_width_ratio"] == pytest.approx(1.0)
        assert np.max(np.abs(err)) <= 1000 / FS + 1e-9

    @pytest.mark.parametrize("k,f50,f150", [(5, 1.0, 1.0), (-5, 1.0, 1.0), (8, 0.0, 1.0), (-8, 0.0, 1.0),
                                            (18, 0.0, 1.0), (21, 0.0, 0.0)])
    def test_shift_by_k_samples(self, k, f50, f150):
        """Generated = template at R + k/FS. 5 samples = 39 ms, 8 = 62.5 ms, 18 = 141 ms, 21 = 164 ms."""
        tpl = gauss_template()
        truth = synth(INTERIOR, tpl)
        y = synth(INTERIOR + k / FS, tpl)
        m, err = window_metrics(y, truth, INTERIOR)
        assert m["f1_50ms"] == f50
        assert m["f1_150ms"] == f150
        if f150:
            assert np.allclose(err, 1000 * k / FS, atol=1000 / FS)  # signed: generated - true
        if k:
            assert m["pearson"] < 0.9

    def test_missing_and_extra_beat(self):
        tpl = gauss_template()
        truth = synth(INTERIOR, tpl)
        y = synth(np.r_[INTERIOR[:-1]], tpl)  # last beat missing
        m, _ = window_metrics(y, truth, INTERIOR)
        assert m["f1_50ms"] == pytest.approx(2 * 4 / 9)

    def test_constant_output(self):
        truth = synth(INTERIOR, gauss_template())
        m, err = window_metrics(np.zeros(N), truth, INTERIOR)
        assert np.isnan(m["pearson"]) and m["f1_50ms"] == 0.0 and err == []

    def test_scaled_output_amp_ratio(self):
        tpl = gauss_template()
        truth = synth(INTERIOR, tpl)
        m, _ = window_metrics(2 * truth, truth, INTERIOR)
        assert m["qrs_amp_ratio"] == pytest.approx(2.0, rel=1e-3)
        assert m["qrs_width_ratio"] == pytest.approx(1.0, rel=1e-3)


# ------------------------------------------------------------------ r_spread
class TestRSpread:
    def test_known_spread_and_bias(self):
        tpl = gauss_template()
        offs = np.array([-3, -1, 0, 1, 3, 2, -2, 0]) / FS
        samples = np.array([synth(INTERIOR + o, tpl) for o in offs])
        out = r_spread(samples, INTERIOR)
        assert len(out) == len(INTERIOR)
        for sd, bias, found in out:
            assert sd == pytest.approx(1000 * offs.std(), abs=1.0)
            assert bias == pytest.approx(1000 * offs.mean(), abs=1.0)
            assert found == 1.0

    def test_beats_found_in_less_than_half_are_dropped(self):
        tpl = gauss_template()
        samples = np.array([synth(INTERIOR, tpl)] * 3 + [synth(INTERIOR[:2], tpl)] * 5)
        out = r_spread(samples, INTERIOR)
        assert len(out) == 2  # beats 3..5 found in 3/8 < half


# ------------------------------------------------------------------ detect_generated (exp07)
class TestDetect:
    def test_long_clean_ecg(self):
        rng = np.random.default_rng(1)
        beats = np.cumsum(0.8 + 0.05 * rng.standard_normal(70)) + 0.5
        beats = beats[beats < 59]
        y = gauss_ecg(beats, n=60 * FS)
        det = detect_generated(zs(y))
        assert len(det) == len(beats)
        assert np.max(np.abs(det - beats)) <= 1 / FS + 1e-9

    def test_interior_beats_in_4s_windows(self):
        """Every beat at >= 0.4 s from the start and <= 3.9 s is found within 1 sample (clean + mild noise)."""
        rng = np.random.default_rng(2)
        bad = 0
        for w in range(200):
            rr = rng.uniform(0.6, 1.4)
            beats = rng.uniform(0, rr) + np.arange(0, 5, rr)
            beats = beats[beats < 4 - 1 / FS]
            y = gauss_ecg(beats, noise=0.03, rng=rng)
            det = detect_generated(zs(y))
            inner = beats[(beats >= 0.4) & (beats <= 3.9)]
            for b in inner:
                if not len(det) or np.min(np.abs(det - b)) > 1 / FS + 1e-9:
                    bad += 1
        assert bad == 0

    def test_edge_miss_rate_report(self, capsys):
        """How often a true beat is missed, by position in a z-scored 4 s window with 2-6 beats (clean ECG)."""
        rng = np.random.default_rng(3)
        hit = {"<0.35s": [], "0.35-3.9s": [], ">3.9s": []}
        f1s = []
        for w in range(300):
            rr = rng.uniform(0.6, 1.6)  # 2-6 beats per window
            beats = rng.uniform(0, rr) + np.arange(0, 5, rr)
            beats = beats[beats < 4 - 1 / FS]
            det = detect_generated(zs(gauss_ecg(beats)))
            f1s.append(f1(det, beats, 0.05))
            for b in beats:
                k = "<0.35s" if b < 0.35 else (">3.9s" if b > 3.9 else "0.35-3.9s")
                hit[k].append(len(det) > 0 and np.min(np.abs(det - b)) <= 1 / FS + 1e-9)
        with capsys.disabled():
            print("\n[detect_generated on clean 4 s windows] miss rate by position: "
                  + ", ".join(f"{k}: {1 - np.mean(v):.2f} (n={len(v)})" for k, v in hit.items())
                  + f"; mean F1@50 of the TRUE beats vs themselves = {np.mean(f1s):.3f}")
        assert np.mean(hit["0.35-3.9s"]) == 1.0

    @pytest.mark.xfail(strict=True, reason="BUG/limitation: neurokit misses R-peaks in the first ~0.35 s of a 4 s window "
                                            "(and the last ~40 ms) -> F1 ceiling < 1 for every model, incl. B4")
    def test_edge_beats_found(self):
        for first in (0.05, 0.15, 0.25, 0.3):
            beats = first + np.arange(0, 4 - first, 0.8)
            det = detect_generated(zs(gauss_ecg(beats)))
            assert len(det) and np.min(np.abs(det - first)) <= 1 / FS, f"beat at {first} s missed"

    def test_b4_ceiling_below_one_with_edge_beat(self):
        """Consequence: B4 (template at the true R) cannot reach F1 = 1 when a beat is near the window start."""
        tpl = gauss_template()
        ref = np.array([0.15, 0.95, 1.75, 2.55, 3.35])
        truth = synth(ref, tpl)
        m, _ = window_metrics(truth, truth, ref)
        assert m["f1_50ms"] == pytest.approx(2 * 4 / 9)
