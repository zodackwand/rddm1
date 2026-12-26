"""Exp 09: every verdict on made-up results with a known answer, the variance split, the split of people, the learners."""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

X = Path(__file__).resolve().parents[1] / "exp09_delay_vitaldb"
sys.path.insert(0, str(X))
sys.modules.setdefault("vitaldb", types.SimpleNamespace(dataset=types.SimpleNamespace(DATASET_VERSION="v")))  # only needed to download
import fit  # noqa: E402
import get  # noqa: E402
import stage01  # noqa: E402

RNG = lambda s=0: np.random.default_rng(s)


def test_people_split():
    c = pd.DataFrame({"caseid": range(3000), "subjectid": range(3000), "age": [10 if i % 100 == 0 else 50 for i in range(3000)]})
    p = get.plan(c)
    assert p.split.value_counts().to_dict() == {"train": 1200, "test": 500, "val": 300, "child": 30}
    assert (p[p.split == "child"].age < 18).all() and (p[p.split != "child"].age >= 18).all()
    assert get.plan(c, 1500).set_index("caseid").split.equals(p.set_index("caseid").split.loc[get.plan(c, 1500).caseid])


def blocks(n, between, within, noise, split="train", mean=715, start=0, seed=0):
    r, k = RNG(seed), 20
    d = mean + between * r.standard_normal((n, 1)) + within * r.standard_normal((n, k))
    o, e = (d + noise * np.sqrt(2) * r.standard_normal((n, k)) for _ in range(2))
    return pd.DataFrame({"caseid": np.repeat(np.arange(n) + start, k), "split": split, "age": 50, "rr_ms": 800, "delay_ms": ((o + e) / 2).ravel(),
                         "odd_ms": o.ravel(), "even_ms": e.ravel()})


@pytest.mark.parametrize("shift,want", [(-120, "age"), (0, "not age (the device is left)"), (-45, "undecided")])
def test_stage0(shift, want):
    b = pd.concat([blocks(300, 20, 10, 2), blocks(36, 20, 10, 2, "child", 715 + shift, 1000, 1)])
    assert stage01.stage0(b)[0]["verdict"] == want


def test_stage1_recovers_parts():
    v, t = stage01.stage1(pd.concat([blocks(700, 20, 12, 5), blocks(50, 300, 0, 0, "child", start=5000)]))
    t = t.set_index("part").sd_ms
    assert t["between people"] == pytest.approx(20, abs=2.5) and t["within a person"] == pytest.approx(12, abs=1.5)
    assert t["measurement error"] == pytest.approx(5, abs=0.5) and v["verdict"].startswith("go on")
    v, _ = stage01.stage1(blocks(700, 8, 5, 20))   # much noise, little that is real
    assert v["verdict"].startswith("nothing")


def preds(skill_net, skill_hr=0.0, n=400, seed=0):
    r = RNG(seed)
    y = np.repeat(21 * r.standard_normal(n), 10) + 8 * r.standard_normal(n * 10)
    q = {m: 715 + s * y for m, s in (("median", 0), ("hr", skill_hr), ("wave", skill_net), ("net", skill_net), ("demo", 0.0))}
    return pd.DataFrame({"caseid": np.repeat(np.arange(n), 10), "t_min": 0, "delay_ms": 715 + y, **q})


@pytest.mark.parametrize("net,hr,want,shape", [(0.4, 0.0, "yes", True), (0.03, 0.03, "no", False), (0.14, 0.0, "weak or undecided", True), (0.4, 0.4, "yes", False)])
def test_stage2_verdicts(net, hr, want, shape):
    v, s, t = fit.report(preds(net, hr))
    assert v == want and s == shape
    assert t.loc["net", "reduction"] == pytest.approx(net, abs=1e-6)


def ppg(period, width, phase, n=1280):
    t = np.arange(n) / 128
    c = np.arange(-2, 40) * period + phase
    x = np.exp(-0.5 * ((t[:, None] - c[None]) / np.where(t[:, None] < c[None], 0.08, width)) ** 2).sum(1)
    return ((x - x.mean()) / x.std()).astype(np.float32)


def test_features_pulse_interval():
    f = fit.features(ppg(0.8, 0.2, 0.3))
    assert f[0] == pytest.approx(0.8, abs=0.01) and np.isfinite(f).all()
    assert np.isnan(fit.features(np.zeros(1280, np.float32))[0])


def test_network_learns_shape_not_phase():
    """Delay follows the width of the wave; phase and pulse interval are random."""
    r = RNG(3)
    w = r.uniform(0.12, 0.28, 700)
    x = np.array([ppg(r.uniform(0.7, 1.0), a, r.uniform(0, 1)) for a in w])
    y = ((w - 0.2) / 0.046).astype(np.float32)
    bv = pd.DataFrame({"caseid": np.arange(100), "delay_ms": 715 + 20 * y[600:]})
    torch.set_num_threads(4)
    _, best = fit.train_net(x[:600], y[:600], x[600:], bv, (715, 20), 0, "cpu", 12)
    assert best < 0.5 * np.abs(20 * y[600:]).mean()


def test_test_people_open_once(tmp_path):
    (tmp_path / "pred_test.csv").write_text("x")
    with pytest.raises(SystemExit):
        fit.test(types.SimpleNamespace(results=tmp_path, work=tmp_path, workers=1), "cpu")


def test_hidden_test_delays():
    import prep
    s = pd.DataFrame({"split": ["train", "test"], "delay_ms": [1.0, 2.0], "lag_at_prior_edge": [True, False], "lag0_ms": [1.0, 2.0],
                      "block_sd_ms": [1.0, 2.0], "hr_bpm": [60, 70], "flags": ["", "drift"]})
    h = prep.hide_test(s)
    assert h.loc[1, ["delay_ms", "lag_at_prior_edge", "lag0_ms", "block_sd_ms"]].isna().all()
    assert h.loc[0].notna().all() and h.loc[1, "hr_bpm"] == 70 and s.delay_ms.notna().all()


def test_raw_copy_complete_files_only(tmp_path, monkeypatch):
    import io
    raw = tmp_path / "raw"; raw.mkdir()

    class R(io.BytesIO):
        headers = {"Content-Length": "10"}
    monkeypatch.setattr(get.time, "sleep", lambda s: None)
    monkeypatch.setattr(get, "urlopen", lambda *a, **k: R(b"x" * 7))
    assert "incomplete" in get.get_raw(5, tmp_path, raw)[1] and not (raw / "5.vital").exists()
    monkeypatch.setattr(get, "urlopen", lambda *a, **k: R(b"x" * 10))
    assert get.get_raw(5, tmp_path, raw)[1] == "ok" and get.get_raw(5, tmp_path, raw)[1] == "exists"


def test_failed_unpack_keeps_the_file(tmp_path, monkeypatch):
    raw = tmp_path / "raw"; raw.mkdir()
    for c in (1, 2):
        (raw / f"{c}.vital").write_text("x")
    monkeypatch.setattr(get, "fetch", lambda c, *a, **k: (c, "ok" if c == 1 else "broken", 1.0))
    get.unpack_one((1, tmp_path, 0)); get.unpack_one((2, tmp_path, 0))
    assert [f.name for f in raw.iterdir()] == ["2.vital"]
