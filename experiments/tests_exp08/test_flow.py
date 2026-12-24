# Flow matching / MeanFlow: losses and samplers against a Gaussian toy with analytic velocities.
# Convention (train.py): z_t = (1 - t) x + t e, t = 1 noise; v = e - x; MeanFlow u(z, r, t) = (z_t - z_r) / (t - r).
# Data x ~ N(m, s^2) per coordinate, independent of the condition. The marginal flow maps the noise linearly:
#   z_t = (1 - t) m + sig(t) xi,  sig(t) = sqrt((1 - t)^2 s^2 + t^2),  xi ~ N(0, 1) fixed along a path.
import math

import numpy as np
import pytest
import torch

import train
from common import UNet1D

torch.set_default_dtype(torch.float32)
M, S = 0.7, 0.3


def sig(t):
    return torch.sqrt((1 - t) ** 2 * S ** 2 + t ** 2)


def dsig(t):
    return (-(1 - t) * S ** 2 + t) / sig(t)


def u_exact(z, r, t):
    """Average velocity over [r, t] of the marginal Gaussian flow; r = t gives the instantaneous velocity."""
    r_, t_ = r[:, None, None], t[:, None, None]
    gap = t_ - r_
    safe = torch.where(gap > 1e-6, gap, torch.ones_like(gap))
    k = torch.where(gap > 1e-6, (sig(t_) - sig(r_)) / safe / sig(t_), dsig(t_) / sig(t_))
    return -M + k * (z - (1 - t_) * M)


def v_exact(z, t):
    return u_exact(z, t, t)


class Analytic(torch.nn.Module):
    """'Network' with the analytic answer plus a scalar parameter theta times a probe direction (theta = 0)."""

    def __init__(self, fn, probe=None):
        super().__init__()
        self.fn, self.probe = fn, probe
        self.theta = torch.nn.Parameter(torch.zeros(()))

    def forward(self, z, c, r, t):
        out = self.fn(z, r, t)
        if self.probe is not None:
            out = out + self.theta * self.probe(z, r, t)
        return out


def data(n, L=4, seed=12345):
    """Own generator, seeded apart from the global one (loss_fn draws e from the global RNG)."""
    g = torch.Generator().manual_seed(seed)
    x = M + S * torch.randn(n, 1, L, generator=g)
    return x, torch.zeros_like(x)


# ------------------------------------------------------------------ sanity of the analytic toy itself
def test_analytic_u_is_mean_of_v_along_path():
    xi = torch.randn(64, 1, 4, dtype=torch.float64)
    r = torch.full((64,), 0.2, dtype=torch.float64)
    t = torch.full((64,), 0.9, dtype=torch.float64)
    z_t = (1 - t[:, None, None]) * M + sig(t[:, None, None]) * xi
    z_r = (1 - r[:, None, None]) * M + sig(r[:, None, None]) * xi
    assert torch.allclose(u_exact(z_t, r, t), (z_t - z_r) / 0.7, atol=1e-10)
    # instantaneous velocity = E[e - x | z] by Gaussian conditioning
    tt = t[:, None, None]
    cov_vz = -(1 - tt) * S ** 2 + tt  # Cov(e - x, z)
    v_cond = (-M) + cov_vz / sig(tt) ** 2 * (z_t - (1 - tt) * M)
    assert torch.allclose(v_exact(z_t, t), v_cond, atol=1e-10)


# ------------------------------------------------------------------ MeanFlow loss target
def capture_jvp(monkeypatch):
    rec = []
    real = torch.func.jvp

    def spy(f, primals, tangents, *a, **k):
        rec.append(([p.detach().clone() for p in primals], [q.detach().clone() for q in tangents]))
        return real(f, primals, tangents, *a, **k)

    monkeypatch.setattr(torch.func, "jvp", spy)
    return rec


@pytest.mark.parametrize("model", ["mf", "mfi"])
def test_meanflow_inputs_and_target_vs_finite_differences(monkeypatch, model):
    """The z, r, t and tangents that loss_fn feeds to jvp follow the convention, and its reported MSE equals
    mean((u - target)^2) with target = v - (t - r) du/dt computed independently by finite differences."""
    rec = capture_jvp(monkeypatch)
    torch.manual_seed(0)
    x, c = data(4096)
    net = Analytic(u_exact)
    _, raw = train.loss_fn(model, net, x, c)
    (z, r, t), (tz, tr, tt) = rec[0]
    assert torch.all(r <= t) and torch.all(r >= 0) and torch.all(t <= 1)
    assert torch.all(tr == 0) and torch.all(tt == 1)
    # tangent of z must be v = e - x = (z - x) / t on the path z = (1 - t) x + t e
    ok = t > 0.05  # float32: (z - x) / t is ill-conditioned for t -> 0 (Isthmus t ~ U(0, 1))
    assert torch.allclose(tz[ok], ((z - x) / t[:, None, None])[ok], atol=1e-4, rtol=1e-4)
    frac_diff = (r < t).float().mean().item()
    expect = train.MF_DIFF if model == "mf" else train.MF_DIFF * (1 - train.ISTHMUS) + train.ISTHMUS
    assert frac_diff == pytest.approx(expect, abs=0.03)
    # independent target: du/dt along (dz, dr, dt) = (v, 0, 1) by central differences in float64
    zd, rd, td, vd = z.double(), r.double(), t.double(), tz.double()
    h = 1e-5
    tp, tm = torch.clamp(td + h, max=1.0), td - h
    dudt = (u_exact(zd + (tp - td)[:, None, None] * vd, rd, tp) - u_exact(zd + (tm - td)[:, None, None] * vd, rd, tm)) \
        / (tp - tm)[:, None, None]
    u = u_exact(zd, rd, td)
    target = vd - (td - rd)[:, None, None] * dudt
    mine = ((u - target) ** 2).mean(dim=(1, 2)).mean()
    assert float(raw) == pytest.approx(float(mine), rel=1e-3)


def test_meanflow_target_unbiased_for_exact_u():
    """E[target | z] = u for the exact average velocity -> the loss gradient along any probe vanishes (statistically),
    while the instantaneous velocity used as if it were the average velocity gives a clearly non-zero gradient."""
    probe = lambda z, r, t: (t - r)[:, None, None] * (z - (1 - t[:, None, None]) * M)
    grads = {}
    for name, fn in [("exact_u", u_exact), ("inst_v", lambda z, r, t: v_exact(z, t))]:
        gs = []
        for seed in range(6):
            torch.manual_seed(seed)
            x, c = data(20000, seed=100 + seed)
            net = Analytic(fn, probe)
            loss, _ = train.loss_fn("mf", net, x, c)
            loss.backward()
            gs.append(float(net.theta.grad))
        grads[name] = np.array(gs)
    se = grads["exact_u"].std(ddof=1) / math.sqrt(len(grads["exact_u"]))
    assert abs(grads["exact_u"].mean()) < 4 * se + 1e-3, grads
    assert abs(grads["inst_v"].mean()) > 10 * max(se, abs(grads["exact_u"].mean())), grads


def test_fm_loss_target():
    """fm: target e - x at z_t = (1 - t) x + t e; with v_exact the loss equals E Var(e - x | z) (no bias term)."""
    torch.manual_seed(0)
    x, c = data(200000, L=1)
    net = Analytic(lambda z, r, t: v_exact(z, t))
    loss, _ = train.loss_fn("fm", net, x, c)
    # analytic: Var(e - x | z_t) = Var(e - x) - Cov^2 / Var(z) ; averaged over the logit-normal t
    torch.manual_seed(0)
    t = train.logit_normal(200000, "cpu").double()
    var_v = 1 + S ** 2
    cov = -(1 - t) * S ** 2 + t
    expect = (var_v - cov ** 2 / sig(t) ** 2).mean()
    assert float(loss) == pytest.approx(float(expect), rel=0.03)


def test_isthmus_pairs(monkeypatch):
    rec = capture_jvp(monkeypatch)
    torch.manual_seed(1)
    x, c = data(40000, L=1)
    train.loss_fn("mfi", Analytic(u_exact), x, c)
    (z, r, t), _ = rec[0]
    isth = r == 0
    assert isth.float().mean().item() == pytest.approx(train.ISTHMUS, abs=0.006)
    tt = t[isth].numpy()
    from scipy import stats
    assert stats.kstest(tt, "uniform").pvalue > 1e-3  # t ~ U(0, 1) on the Isthmus pairs
    # plain mf never has r = 0 exactly
    rec.clear()
    torch.manual_seed(1)
    train.loss_fn("mf", Analytic(u_exact), x, c)
    (_, r2, _), _ = rec[0]
    assert (r2 == 0).sum() == 0


def test_logit_normal_times():
    torch.manual_seed(0)
    t = train.logit_normal(100000, "cpu")
    lt = torch.log(t / (1 - t))
    assert float(lt.mean()) == pytest.approx(train.T_MU, abs=0.02)
    assert float(lt.std()) == pytest.approx(train.T_SIGMA, abs=0.02)


# ------------------------------------------------------------------ samplers
def noise(n=512, L=4, seed=3):
    return torch.randn(n, 1, L, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("model", ["mf", "mfi"])
@pytest.mark.parametrize("steps", [1, 2, 3])
def test_meanflow_generate_exact(model, steps):
    """With the exact average velocity, 1 and 2 steps land on the exact transport x = m + s * noise."""
    e = noise()
    y, curv = train.generate(model, Analytic(u_exact), torch.zeros_like(e), steps, e)
    assert curv is None
    assert torch.allclose(y, M + S * e, atol=1e-5)


def test_meanflow_one_step_formula():
    e = noise()
    net = Analytic(u_exact)
    y, _ = train.generate("mf", net, torch.zeros_like(e), 1, e)
    n = len(e)
    assert torch.allclose(y, e - u_exact(e, torch.zeros(n), torch.ones(n)), atol=1e-6)


def test_fm_generate_converges_to_exact():
    """Euler with the exact instantaneous velocity: error falls ~1/steps, and is tiny at 200 steps."""
    e = noise()
    net = Analytic(lambda z, r, t: v_exact(z, t))
    errs = []
    for steps in (5, 25, 200):
        y, curv = train.generate("fm", net, torch.zeros_like(e), steps, e, track=True)
        errs.append(float((y - (M + S * e)).abs().max()))
        assert curv.shape == (len(e),) and np.all(np.isfinite(curv))
    assert errs[2] < 0.02 and errs[1] < errs[0] / 3 and errs[2] < errs[1] / 4, errs


def test_fm_straight_path_zero_curvature():
    """Deterministic data x = m: the flow is straight, Euler is exact at any step count, straightness = 0."""
    e = noise()
    net = Analytic(lambda z, r, t: (z - M) / t[:, None, None])
    for steps in (1, 2, 5):
        y, curv = train.generate("fm", net, torch.zeros_like(e), steps, e, track=True)
        assert torch.allclose(y, torch.full_like(y, M), atol=1e-5)
        assert np.allclose(curv, 0, atol=1e-8)


def test_fm_generate_uses_r_equals_t_and_mf_uses_interval():
    calls = []

    class Spy(torch.nn.Module):
        def forward(self, z, c, r, t):
            calls.append((r.clone(), t.clone()))
            return torch.zeros_like(z)

    e = noise(8)
    train.generate("fm", Spy(), torch.zeros_like(e), 4, e)
    assert all(torch.equal(r, t) for r, t in calls)
    assert [float(t[0]) for _, t in calls] == pytest.approx([1.0, 0.75, 0.5, 0.25])
    calls.clear()
    train.generate("mf", Spy(), torch.zeros_like(e), 2, e)
    assert [float(r[0]) for r, _ in calls] == pytest.approx([0.5, 0.0])
    assert [float(t[0]) for _, t in calls] == pytest.approx([1.0, 0.5])


def test_reg_generate_and_loss():
    class Lin(torch.nn.Module):
        def forward(self, z, c, r, t):
            assert torch.all(r == 0) and torch.all(t == 0) and torch.all(z == 0)
            return 2 * c

    c = noise(16)
    y, _ = train.generate("reg", Lin(), c, 0, None)
    assert torch.equal(y, 2 * c)
    l, raw = train.loss_fn("reg", Lin(), 2 * c, c)
    assert float(l) == 0.0


def test_unet_shapes_and_mf_jvp_runs():
    """The real network: shapes, and one MeanFlow loss + backward on the small net (catches jvp/GroupNorm issues)."""
    ch, emb = train.NETS["small"]
    net = UNet1D(ch, emb)
    x = torch.randn(4, 1, 512); c = torch.randn(4, 1, 512)
    torch.manual_seed(0)
    for model in ("reg", "fm", "mf", "mfi"):
        loss, raw = train.loss_fn(model, net, x, c)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(raw)
    y, _ = train.generate("mf", net, c, 2, torch.randn_like(c))
    assert y.shape == (4, 1, 512)


# ------------------------------------------------------------------ toy.py known answers
def test_toy_peak_and_regression_height():
    import toy
    pos = torch.tensor([40.3, 64.0, 90.75])
    y = toy.pulses(pos, toy.W)[:, 0]
    h, p = toy.peak(y)
    assert torch.allclose(p, pos, atol=0.05)
    assert torch.all(h > 0.97)
    # the MSE-optimal answer is the posterior mean: E over p ~ N(q, SIGMA) of a pulse of width W
    q = torch.full((40000,), 64.0)
    p_s = q + toy.SIGMA * torch.randn(40000, generator=torch.Generator().manual_seed(0))
    mean_pulse = toy.pulses(p_s, toy.W)[:, 0].mean(0)
    assert float(mean_pulse.max()) == pytest.approx(toy.W / math.sqrt(toy.W ** 2 + toy.SIGMA ** 2), rel=0.02)
    x, c, p_, q_ = toy.batch(5000, "cpu", torch.Generator().manual_seed(1))
    assert float((q_ - p_).std()) == pytest.approx(toy.SIGMA, rel=0.05)
    assert x.shape == (5000, 1, toy.L) and c.shape == (5000, 1, toy.L)
