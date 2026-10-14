"""Guards for the cheap on-manifold test (glp_plm/eval/mahalanobis.py).

The trust-region solver is the load-bearing part: it is a closed-form quadratic root, so
a sign error would not crash — it would silently shrink every edit to nothing (steering
looks ineffective) or never shrink any (the region does nothing and the arm is mislabelled
as constrained). Both failures look like a *result*, which is why they are tested against
a brute-force scan rather than against themselves.
"""
import numpy as np
import pytest
import torch

from glp_plm.eval.mahalanobis import MahalanobisModel


def _correlated_sample(n=4000, d=8, seed=0):
    """A sample with genuine off-diagonal covariance — the case where Mahalanobis and a
    per-dimension z-score differ, i.e. the only case that tests anything."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, d, generator=g)
    cov = a @ a.T / d + torch.eye(d) * 0.5
    mean = torch.arange(d, dtype=torch.float) * 0.3
    chol = torch.linalg.cholesky(cov.double())
    z = torch.randn(n, d, generator=g).double()
    return (mean.double() + z @ chol.T), mean.double(), cov.double()


def test_distance_recovers_the_known_whitening():
    x, mean, cov = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    # against the textbook definition, computed independently via an explicit inverse
    inv = torch.linalg.inv(m.cov)
    q = x[:50] - m.mean
    expected = torch.sqrt(torch.einsum("ni,ij,nj->n", q, inv, q))
    assert torch.allclose(m.distance(x[:50]), expected, atol=1e-8)


def test_typical_distance_is_sqrt_d_not_zero():
    """A real activation sits at d_M ~ sqrt(d), so an absolute tau is meaningless across
    model widths and must be quoted as a quantile."""
    for d in (8, 32):
        x, _, _ = _correlated_sample(n=6000, d=d, seed=d)
        m = MahalanobisModel.fit(x, shrinkage=0.0)
        med = float(m.distance(x).median())
        assert med == pytest.approx(np.sqrt(d), rel=0.15)


def test_mahalanobis_is_not_a_per_dimension_zscore():
    """If these agreed there would be no reason to fit a covariance at all."""
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    z = ((x - x.mean(0)) / x.std(0)).norm(dim=-1)
    assert not torch.allclose(m.distance(x), z, rtol=0.05)


def test_shrinkage_is_scale_free_in_the_covariance_units():
    """The shrinkage target is the identity scaled to Sigma's own mean variance, so the
    same parameter must mean the same thing after rescaling the activations."""
    x, _, _ = _correlated_sample()
    a = MahalanobisModel.fit(x, shrinkage=1e-2)
    b = MahalanobisModel.fit(x * 10.0, shrinkage=1e-2)
    assert torch.allclose(a.distance(x), b.distance(x * 10.0), rtol=1e-6)


def test_fit_refuses_a_singular_covariance():
    with pytest.raises(ValueError, match="more activations than dimensions"):
        MahalanobisModel.fit(torch.randn(5, 8).double(), shrinkage=0.0)


# --------------------------------------------------------------------------- #
#  The trust region
# --------------------------------------------------------------------------- #
def _brute_force_scale(m, base, edited, tau, steps=20001):
    """Largest s on a dense grid whose point is inside — the independent reference."""
    ss = torch.linspace(0.0, 1.0, steps, dtype=torch.double)
    pts = base.unsqueeze(0) + ss.unsqueeze(-1) * (edited - base).unsqueeze(0)
    ok = m.distance(pts) <= tau
    return float(ss[ok].max()) if bool(ok.any()) else 0.0


def test_trust_region_matches_a_brute_force_scan():
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    tau = float(m.distance(x).median())
    g = torch.Generator().manual_seed(1)

    checked = 0
    for i in range(40):
        base = x[i]
        if float(m.distance(base)) >= tau:
            continue                                  # s=0 case, covered separately
        edited = base + torch.randn(base.shape, generator=g).double() * 3.0
        s = float(m.trust_region_scale(base, edited, tau))
        assert s == pytest.approx(_brute_force_scale(m, base, edited, tau), abs=1e-3)
        checked += 1
    assert checked > 10, "the sample produced too few inside-the-region starts to test"


def test_projected_point_lands_exactly_on_the_boundary_when_it_binds():
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    tau = float(m.distance(x).quantile(0.5))
    base = x[int(torch.argmin(m.distance(x)))]        # well inside
    edited = base + (base - m.mean) * 50.0            # far outside, so it must bind
    assert float(m.distance(edited)) > tau
    s = float(m.trust_region_scale(base, edited, tau))
    assert 0.0 < s < 1.0
    assert float(m.distance(m.project(base, edited, tau))) == pytest.approx(tau, rel=1e-6)


def test_an_edit_already_inside_the_region_is_left_alone():
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    tau = float(m.distance(x).quantile(0.99))
    base = x[int(torch.argmin(m.distance(x)))]
    edited = base * 1.0 + (m.mean - base) * 0.01      # a tiny step toward the mean
    assert float(m.trust_region_scale(base, edited, tau)) == pytest.approx(1.0)
    assert torch.allclose(m.project(base, edited, tau), edited)


def test_a_base_already_outside_drops_the_edit_instead_of_pulling_it_inward():
    """Pulling an atypical activation toward the mean would be a second, hidden
    intervention — the alpha=0 drift failure mode. s must be 0, not 'whatever reaches
    tau'."""
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    tau = float(m.distance(x).quantile(0.10))
    base = x[int(torch.argmax(m.distance(x)))]        # outside a p10 region
    assert float(m.distance(base)) > tau
    edited = base + torch.ones_like(base) * 0.5
    assert float(m.trust_region_scale(base, edited, tau)) == 0.0
    assert torch.allclose(m.project(base, edited, tau), base)


def test_trust_region_is_batched_rowwise():
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    tau = float(m.distance(x).median())
    base, edited = x[:16], x[:16] + torch.randn(16, x.shape[1]).double()
    batched = m.trust_region_scale(base, edited, tau)
    assert batched.shape == (16,)
    for i in range(16):
        assert float(batched[i]) == pytest.approx(
            float(m.trust_region_scale(base[i], edited[i], tau)), abs=1e-9)


# --------------------------------------------------------------------------- #
#  Calibration
# --------------------------------------------------------------------------- #
def test_resolve_tau_accepts_a_quantile_name_and_refuses_an_uncalibrated_one():
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    m.set_quantiles(m.distance(x))
    assert m.resolve_tau("p95") == pytest.approx(m.quantiles["p95"])
    assert m.resolve_tau(3.5) == pytest.approx(3.5)
    assert m.resolve_tau("3.5") == pytest.approx(3.5)
    with pytest.raises(KeyError, match="not calibrated"):
        m.resolve_tau("p42")


def test_quantiles_are_monotone_and_bracket_the_sample():
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    q = m.set_quantiles(m.distance(x))
    vals = [q[k] for k in ("p50", "p90", "p95", "p99", "p99.9")]
    assert vals == sorted(vals)
    frac_inside = float((m.distance(x) <= q["p95"]).double().mean())
    assert frac_inside == pytest.approx(0.95, abs=0.02)


def test_save_load_roundtrip_preserves_distances(tmp_path):
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=1e-3)
    m.set_quantiles(m.distance(x))
    p = tmp_path / "mahalanobis.pt"
    m.save(p)
    back = MahalanobisModel.load(p)
    assert torch.allclose(back.distance(x[:100]), m.distance(x[:100]), atol=1e-10)
    assert back.quantiles == m.quantiles
    assert back.n_fit == m.n_fit


# --------------------------------------------------------------------------- #
#  Device handling
# --------------------------------------------------------------------------- #
def test_whiten_follows_the_input_device():
    """The fit is loaded onto CPU; the trust region runs on CUDA activations inside the
    generation loop. That mismatch cost a four-minute job (47299922,
    "Expected all tensors to be on the same device") and no CPU-only test could see it,
    so this one is explicit about the contract even when it can only check the CPU half."""
    x, _, _ = _correlated_sample()
    m = MahalanobisModel.fit(x, shrinkage=0.0)
    assert m.distance(x[:4]).device == x.device
    if not torch.cuda.is_available():
        pytest.skip("no CUDA here; the CPU half of the contract is asserted above")
    xc = x[:4].cuda()
    d_gpu, d_cpu = m.distance(xc), m.distance(x[:4])
    assert d_gpu.device.type == "cuda"
    assert torch.allclose(d_gpu.cpu(), d_cpu, atol=1e-8)
    # and the trust region, which is what actually crashed
    base, edited = xc, xc + torch.randn_like(xc)
    s = m.trust_region_scale(base, edited, float(d_cpu.median()))
    assert s.device.type == "cuda"
    assert m.project(base, edited, float(d_cpu.median())).device.type == "cuda"
