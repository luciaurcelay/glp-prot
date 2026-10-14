"""Guards for in-integrator steering (glp_plm/diffusion/sampler.sample_on_manifold_guided).

Two failure modes this is built to catch, both of which would look like a result rather
than a bug:

- guidance silently not applied (wrong sign, autograd disabled, scale swallowed) — the
  arm then reproduces plain SDEdit and the experiment reports "guidance does nothing".
- guidance applied at `guidance_scale=0` — the control arm is then not a control, which
  is exactly the mistake the measured alpha=0 drift (docs/steering_history.md §13) cost us
  once already.
"""
import pytest
import torch

from glp_plm.diffusion.sampler import sample_on_manifold, sample_on_manifold_guided


def _linear_denoiser(direction: torch.Tensor):
    """A constant velocity field, for which the Euler integrator is exact at any step
    count (see the module docstring of sampler.py)."""
    def denoiser(z, t):
        return direction.expand_as(z)
    return denoiser


def _project_target(v: torch.Tensor):
    """Increase the projection onto `v` — the differentiable stand-in for a diff-of-means
    property direction."""
    def target_fn(z, t):
        return (z * v.to(z.device)).sum(dim=-1)
    return target_fn


def test_zero_guidance_reproduces_plain_sdedit_bit_for_bit():
    """The control arm must differ from the treated one ONLY by the guidance term."""
    d = 16
    z0 = torch.randn(8, d, generator=torch.Generator().manual_seed(0))
    den = _linear_denoiser(torch.full((d,), 0.1))
    v = torch.randn(d, generator=torch.Generator().manual_seed(1))

    plain = sample_on_manifold(den, z0, num_steps=10, t_start=0.7,
                               generator=torch.Generator().manual_seed(7))
    guided = sample_on_manifold_guided(den, z0, _project_target(v), num_steps=10,
                                       t_start=0.7, guidance_scale=0.0,
                                       generator=torch.Generator().manual_seed(7))
    assert torch.allclose(plain, guided, atol=0.0)


def test_guidance_moves_the_target_and_scales_monotonically_with_it():
    d = 16
    z0 = torch.randn(8, d, generator=torch.Generator().manual_seed(0))
    den = _linear_denoiser(torch.zeros(d))
    v = torch.randn(d, generator=torch.Generator().manual_seed(1))
    v = v / v.norm()

    def proj(scale):
        out = sample_on_manifold_guided(
            den, z0, _project_target(v), num_steps=10, t_start=0.7,
            guidance_scale=scale, generator=torch.Generator().manual_seed(7))
        return float((out * v).sum(dim=-1).mean())

    base = proj(0.0)
    vals = [proj(s) for s in (1.0, 5.0, 20.0)]
    assert all(x > base for x in vals), (base, vals)
    assert vals == sorted(vals), vals


def test_negating_the_target_reverses_the_push():
    """There is no `direction` flag: steering down is passing the negated objective, so a
    sign error here is a silent one."""
    d = 16
    z0 = torch.randn(8, d, generator=torch.Generator().manual_seed(0))
    den = _linear_denoiser(torch.zeros(d))
    v = torch.randn(d, generator=torch.Generator().manual_seed(1))

    def run(sign):
        def target_fn(z, t):
            return sign * (z * v).sum(dim=-1)
        return sample_on_manifold_guided(den, z0, target_fn, num_steps=10, t_start=0.7,
                                         guidance_scale=5.0,
                                         generator=torch.Generator().manual_seed(7))

    up = float((run(+1.0) * v).sum(dim=-1).mean())
    down = float((run(-1.0) * v).sum(dim=-1).mean())
    neutral = float((sample_on_manifold_guided(
        den, z0, _project_target(v), num_steps=10, t_start=0.7, guidance_scale=0.0,
        generator=torch.Generator().manual_seed(7)) * v).sum(dim=-1).mean())
    assert up > neutral > down


def test_guidance_under_no_grad_raises_instead_of_silently_doing_nothing():
    d = 8
    z0 = torch.randn(4, d)
    den = _linear_denoiser(torch.zeros(d))
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="needs autograd"):
            sample_on_manifold_guided(den, z0, _project_target(torch.ones(d)),
                                      num_steps=3, t_start=0.7, guidance_scale=1.0)
        # ... but the control arm is still allowed under no_grad, since it needs no grad
        sample_on_manifold_guided(den, z0, _project_target(torch.ones(d)),
                                  num_steps=3, t_start=0.7, guidance_scale=0.0)


def test_the_step_is_direction_normalized_so_target_magnitude_is_irrelevant():
    """`guidance_scale` must mean the same thing whatever the target's own scale is —
    otherwise a shared grid is a different perturbation per property, the exact failure
    `--alpha-mode relative` exists to fix for the clamp."""
    d = 16
    z0 = torch.randn(8, d, generator=torch.Generator().manual_seed(0))
    den = _linear_denoiser(torch.zeros(d))
    v = torch.randn(d, generator=torch.Generator().manual_seed(1))

    small = sample_on_manifold_guided(den, z0, _project_target(v), num_steps=10,
                                      t_start=0.7, guidance_scale=5.0,
                                      generator=torch.Generator().manual_seed(7))
    huge = sample_on_manifold_guided(den, z0, _project_target(v * 1000.0), num_steps=10,
                                     t_start=0.7, guidance_scale=5.0,
                                     generator=torch.Generator().manual_seed(7))
    assert torch.allclose(small, huge, rtol=1e-5, atol=1e-6)
