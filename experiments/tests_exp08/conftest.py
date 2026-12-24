# Shared setup for the exp07 / exp08 / exp08b known-answer tests. Synthetic data only.
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
EXP08 = EXPS / "exp08_flow_uncertainty"
EXP07 = EXPS / "exp07_baselines_clock"
EXP08B = EXPS / "exp08b_information"
TMP = HERE / ".tmp"
TMP.mkdir(exist_ok=True)

# Same order as the experiment scripts: exp08 first, so `train` / `common` are exp08's
sys.path.insert(0, str(EXP08))
import common  # noqa: E402,F401  (sets up the remaining paths: repo root, exp07)
sys.path.insert(0, str(EXP08))
sys.path.append(str(EXP08B))

FS = common.FS
N = common.N


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: trains a small net on CPU (~10-60 s)")


def gauss_ecg(beats, n=N, fs=FS, sigma=0.012, t_wave=True, noise=0.0, rng=None):
    """Clean synthetic ECG: narrow Gaussian R (sigma s), optional negative wide T-like wave (prep.synthetic_jobs shape)."""
    t = np.arange(n) / fs
    y = np.zeros(n)
    for b in beats:
        y += np.exp(-0.5 * ((t - b) / sigma) ** 2)
        if t_wave:
            y -= 0.15 * np.exp(-0.5 * ((t - b - 0.25) / 0.04) ** 2)
    if noise:
        y += noise * (rng or np.random.default_rng(0)).standard_normal(n)
    return y


def gauss_template(sigma=0.012):
    """Template on the exp08 TEMPLATE grid (-0.25..+0.45 s, R at index 32)."""
    half0 = int(round(-common.TEMPLATE[0] * FS))
    half1 = int(round(common.TEMPLATE[1] * FS))
    tt = (np.arange(half0 + half1) - half0) / FS
    return np.exp(-0.5 * (tt / sigma) ** 2) - 0.15 * np.exp(-0.5 * ((tt - 0.25) / 0.04) ** 2)


def _run_prep(out):
    out = Path(out)
    if (out / "work/records.pkl").exists() and (out / "results/baselines/windows.csv.gz").exists():
        return None
    cmd = [sys.executable, "-W", "ignore", str(EXP08 / "prep.py"), "--synthetic", "--out", str(out / "work"),
           "--results", str(out / "results"), "--workers", "2"]
    return subprocess.Popen(cmd, cwd=str(EXP08), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


@pytest.fixture(scope="session")
def synth_prep():
    """prep.py --synthetic run twice in fresh dirs under .tmp/ (determinism check). EXP08_TEST_REUSE=1 keeps the
    outputs of the previous session (faster, but stale if the code changed)."""
    dirs = [TMP / "prep_a", TMP / "prep_b"]
    if not os.environ.get("EXP08_TEST_REUSE"):
        import shutil
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
    procs = [_run_prep(d) for d in dirs]
    for p in procs:
        if p is not None:
            out, _ = p.communicate(timeout=900)
            assert p.returncode == 0, out[-3000:]
    return dirs
