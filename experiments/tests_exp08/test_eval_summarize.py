# eval_extra (medoid, beat-set distance, windows_for) and summarize (person tables, paired CI vs B2).
import json
import sys

import numpy as np
import pandas as pd
import pytest

from common import FS, N, PAIR_TOL, synth, window_metrics
from conftest import TMP, gauss_template

BEATS = np.round(np.array([0.5, 1.3, 2.1, 2.9, 3.6]) * FS) / FS


# ------------------------------------------------------------------ eval_extra
class TestEvalExtra:
    def test_beat_set_distance(self):
        from eval_extra import CAP, beat_set_distance
        a = np.array([1.0, 2.0])
        assert beat_set_distance(a, a) == 0.0
        assert beat_set_distance(a, a + 0.01) == pytest.approx(0.01)
        assert beat_set_distance(a, np.zeros(0)) == CAP == PAIR_TOL
        assert beat_set_distance(a, np.array([1.0])) == pytest.approx(0.5 * (0.5 * CAP + 0.0))  # capped miss
        b = np.array([1.0, 2.0, 3.0])
        assert beat_set_distance(a, b) == beat_set_distance(b, a)

    @staticmethod
    def samples(offsets_samples):
        tpl = gauss_template()
        return np.array([synth(BEATS + k / FS, tpl) for k in offsets_samples])

    def _medoid_index(self, out, samples, truth, ref):
        """Which sample analyse() called the medoid: match its metrics to every sample's own metrics."""
        hits = []
        for k, y in enumerate(samples):
            m, _ = window_metrics(y.astype(float), truth, ref)
            if all((np.isnan(m[c]) and np.isnan(out["medoid"][c])) or m[c] == out["medoid"][c] for c in m):
                hits.append(k)
        return hits

    def test_medoid_is_central_sample(self):
        from eval_extra import analyse
        offs = [-6, 9, -3, 0, 3, 6, -9, 12]   # sample 3 (offset 0) is the centre of the R-time cloud
        S = self.samples(offs)
        truth = synth(BEATS, gauss_template())
        out, beats = analyse((S, S[0], S[1], truth, BEATS))
        assert 3 in self._medoid_index(out, S, truth, BEATS)
        assert out["medoid"]["f1_50ms"] == 1.0
        assert len(beats) == len(BEATS)
        for b in beats:
            assert b["found"] == 1.0
            assert b["medoid_err_ms"] == pytest.approx(0.0, abs=1000 / FS)
            assert b["spread_ms"] == pytest.approx(1000 * np.std(offs) / FS, abs=1.0)
            assert b["bias_ms"] == pytest.approx(1000 * np.mean(offs) / FS, abs=1.0)

    def test_medoid_does_not_use_truth(self):
        """Moving the truth onto another sample must not change the choice."""
        from eval_extra import analyse
        offs = [-6, 9, -3, 0, 3, 6, -9, 12]
        S = self.samples(offs)
        tpl = gauss_template()
        picks = []
        for k_truth in (0, 12, -9):
            ref = BEATS + k_truth / FS
            truth = synth(ref, tpl)
            out, beats = analyse((S, S[0], S[1], truth, ref))
            picks.append(tuple(self._medoid_index(out, S, truth, ref)))
            assert [b["medoid_err_ms"] for b in beats] == pytest.approx([-1000 * k_truth / FS] * len(beats), abs=1000 / FS)
        assert all(3 in p for p in picks)

    def test_sample_reg_b2_slots(self):
        from eval_extra import analyse
        S = self.samples([0, 0, 0, 0])
        truth = synth(BEATS, gauss_template())
        reg = np.zeros(N)
        b2 = synth(BEATS + 10 / FS, gauss_template())
        out, _ = analyse((S, reg, b2, truth, BEATS))
        assert out["sample"]["f1_50ms"] == 1.0 and out["reg"]["f1_50ms"] == 0.0 and out["B2"]["f1_50ms"] == 0.0
        assert out["B2"]["f1_150ms"] == 1.0

    def test_windows_for_test_matches_train_spread_windows(self, synth_prep):
        """eval_extra's test windows must be train.py's spread windows (same per-person linspace) and shifts."""
        import pickle
        from common import SPREAD_WINDOWS
        from eval_extra import windows_for
        data = pickle.load(open(synth_prep[0] / "work/records.pkl", "rb"))
        test = pd.read_csv(synth_prep[0] / "work/test_windows.csv")
        rows = windows_for(data["records"], test, "test", 60)
        spread_idx = np.concatenate([g.window.to_numpy()[np.linspace(0, len(g) - 1, min(SPREAD_WINDOWS, len(g))).astype(int)]
                                     for _, g in test.groupby("subject")])
        t = test.set_index("window")
        assert [(r[0], r[3], r[4]) for r in rows] == [(t.rec[w], t.t0[w], t.shift_k_60[w]) for w in spread_idx]
        tr = windows_for(data["records"], test, "train", 60)
        assert tr and all(data["records"][r[0]]["split"] == "train" for r in tr)
        assert tr == windows_for(data["records"], test, "train", 60)  # deterministic


# ------------------------------------------------------------------ summarize
def write_results(root, per_person_b2, diffs, seeds=(0, 1), windows_per_person=4, sd=0, extra_label=None):
    """Window-level results with known per-person means. B2 has person effects; the model = B2 + diff[person]."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "baselines").mkdir(exist_ok=True)
    rows_t, rows_b, rows_m = [], [], []
    w = 0
    rng = np.random.default_rng(0)
    for p, (b, d) in enumerate(zip(per_person_b2, diffs)):
        noise = rng.normal(0, 0.05, windows_per_person)
        noise -= noise.mean()  # per-person means exactly b and b + d
        for j in range(windows_per_person):
            rows_t.append({"window": w, "subject": f"p{p}", "dataset": "PTT-PPG" if p % 2 else "CAPNO", "activity": "rest"})
            base = {"rmse": 1.0, "hr_err": 1.0, "rmse": 1.0, "qrs_amp_ratio": 1.0, "qrs_width_ratio": 1.0}
            for name in ("B2", "B3", "B4"):
                rows_b.append({"model": name, "steps": 0, "sd": sd, "seed": 0, "window": w, **base,
                               "f1_50ms": b + noise[j], "f1_150ms": b, "pearson": b + noise[j]})
            for s in seeds:
                rows_m.append({"model": "reg", "steps": 0, "sd": sd, "seed": s, "window": w, **base,
                               "f1_50ms": b + d + noise[j] + (0.01 if s else -0.01), "f1_150ms": b, "pearson": b + d + noise[j]})
            w += 1
    pd.DataFrame(rows_t).to_csv(root / "test_windows.csv", index=False)
    pd.DataFrame(rows_b).to_csv(root / "baselines/windows.csv.gz", index=False)
    (root / "runs/reg_sd0_s0").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_m).to_csv(root / "runs/reg_sd0_s0/windows.csv.gz", index=False)
    return pd.DataFrame(rows_t)


def run_summarize(root, monkeypatch):
    import summarize
    monkeypatch.setattr(sys, "argv", ["summarize.py", "--results", str(root)])
    summarize.main()
    return pd.read_csv(root / "paired_vs_B2.csv"), pd.read_csv(root / "summary.csv")


class TestSummarize:
    def test_paired_ci_better(self, monkeypatch):
        rng = np.random.default_rng(1)
        b2 = rng.uniform(0.2, 0.9, 12)              # large person effects
        diffs = 0.05 + rng.normal(0, 0.01, 12)      # small, consistent improvement
        root = TMP / "summ_better"
        write_results(root, b2, diffs)
        pair, summ = run_summarize(root, monkeypatch)
        r = pair[(pair.label == "reg") & (pair.metric == "f1_50ms")].iloc[0]
        assert r.minus_B2 == pytest.approx(diffs.mean(), abs=1e-9)
        assert r.lo > 0 and r.hi > r.lo and r.lo < diffs.mean() < r.hi
        assert r.hi - r.lo < 0.03                    # paired: the person effects (spread ~0.2) cancel
        assert bool(r.mean_ge_0) and bool(r.ci_above_0)
        s = summ.set_index("label")
        assert s.loc["B2", "f1_50ms"] == pytest.approx(b2.mean())
        assert s.loc["reg", "f1_50ms"] == pytest.approx((b2 + diffs).mean())
        assert s.loc["reg", "people"] == 12

    def test_paired_ci_worse(self, monkeypatch):
        rng = np.random.default_rng(2)
        b2 = rng.uniform(0.2, 0.9, 10)
        diffs = -0.04 + rng.normal(0, 0.01, 10)
        root = TMP / "summ_worse"
        write_results(root, b2, diffs)
        pair, _ = run_summarize(root, monkeypatch)
        r = pair[(pair.label == "reg") & (pair.metric == "pearson")].iloc[0]
        assert r.minus_B2 == pytest.approx(diffs.mean(), abs=1e-9)
        assert r.hi < 0 and not bool(r.mean_ge_0)

    def test_bootstrap_ci_matches_percentile_bootstrap(self, monkeypatch):
        """CI width against an independent bootstrap of the same per-person differences."""
        rng = np.random.default_rng(3)
        b2 = rng.uniform(0.3, 0.8, 15)
        diffs = rng.normal(0.0, 0.05, 15)
        root = TMP / "summ_ci"
        write_results(root, b2, diffs)
        pair, _ = run_summarize(root, monkeypatch)
        r = pair[(pair.label == "reg") & (pair.metric == "pearson")].iloc[0]
        bs = diffs[np.random.default_rng(9).integers(0, 15, (20000, 15))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        assert r.lo == pytest.approx(lo, abs=0.006) and r.hi == pytest.approx(hi, abs=0.006)
