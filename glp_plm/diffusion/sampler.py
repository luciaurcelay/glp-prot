"""Reverse-integration sampler for flow matching (PLAN §6.3; docs/INTERPLM_MAP.md).

Euler integration of dz/dt = û_theta(z, t) from t_start down to 0:
    for consecutive times t_cur -> t_next (t_next < t_cur):
        z <- z + (t_next - t_cur) * û_theta(z, t_cur)

- `sample`:            t_start=1  -> generate from noise (z_start ~ N(0,I))
- `sample_on_manifold`: t_start<1 -> SDEdit cleanup of an edited activation
- `sample_on_manifold_guided`:    -> the same, with a per-step gradient push on a target,
  i.e. steering applied INSIDE the integration instead of as an edit the denoiser then
  has to repair

For a CONSTANT velocity field û = eps - z0 this integrator is EXACT regardless of
`num_steps`, because z(t) = z0 + t*(eps - z0) is linear in t (docs/INTERPLM_MAP.md). That is
what the flow-matching round-trip test relies on.

`denoiser` is any callable (z, t) -> velocity of matching shape; t is a scalar
tensor. GLPDenoiser satisfies this signature directly.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

Velocity = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _timesteps(t_start: float, num_steps: int, device) -> torch.Tensor:
    return torch.linspace(t_start, 0.0, num_steps + 1, device=device)


@torch.no_grad()
def sample(
    denoiser: Velocity,
    z_start: torch.Tensor,
    num_steps: int = 20,
    t_start: float = 1.0,
) -> torch.Tensor:
    """Integrate from t_start to 0. With t_start=1 and z_start~N(0,I): gen-from-noise."""
    z = z_start
    ts = _timesteps(t_start, num_steps, z.device)
    for i in range(num_steps):
        t_cur, t_next = ts[i], ts[i + 1]
        v = denoiser(z, t_cur)
        z = z + (t_next - t_cur) * v
    return z


@torch.no_grad()
def sample_on_manifold(
    denoiser: Velocity,
    z_edit: torch.Tensor,
    num_steps: int = 20,
    t_start: float = 0.5,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """SDEdit: noise `z_edit` to t_start, then reverse-integrate to 0 (PLAN §6.6).

    z_edit is expected standardized. Caller de-standardizes the result.
    """
    eps = torch.randn(z_edit.shape, device=z_edit.device, dtype=z_edit.dtype, generator=generator)
    z_noisy = (1.0 - t_start) * z_edit + t_start * eps
    return sample(denoiser, z_noisy, num_steps=num_steps, t_start=t_start)


def sample_on_manifold_guided(
    denoiser: Velocity,
    z_edit: torch.Tensor,
    target_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    num_steps: int = 20,
    t_start: float = 0.7,
    guidance_scale: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """SDEdit with a per-step gradient push on `target_fn` — steering INSIDE the integrator.

    The difference from `sample_on_manifold` composed with an external edit is where the
    property enters. An external clamp moves the activation off the data manifold in one
    jump and leaves the denoiser to repair it; here every state the trajectory passes
    through is produced by a denoiser step, so the push is spread across the integration
    and no intermediate state is ever an out-of-distribution point that something has to
    undo afterwards.

    `target_fn(z_t, t) -> (...)` is a differentiable scalar-per-sample objective to
    INCREASE (pass the negated objective to decrease it). It is called on standardized
    `z`, so a target defined in raw activation units has to de-standardize inside it.

    The step is direction-normalized — `grad/||grad||`, then scaled by
    `guidance_scale * dt * ||z|| / sqrt(d)` — so `guidance_scale` is in units of "fraction
    of the current state's norm per unit time" and the target's own magnitude does not
    matter, only its direction. That is what makes one `guidance_scale` grid comparable
    across properties, unlike raw alpha on a clamp (see run_steering's `--alpha-mode`).

    Shares `sample_on_manifold`'s noising, so `guidance_scale=0` reproduces it exactly
    given the same generator — which is the control arm this function has to be compared
    against, not the un-noised activation.
    """
    if guidance_scale != 0.0 and not torch.is_grad_enabled():
        raise RuntimeError(
            "sample_on_manifold_guided needs autograd for the guidance term, but it was "
            "called under torch.no_grad(); guidance would be silently skipped")

    eps = torch.randn(z_edit.shape, device=z_edit.device, dtype=z_edit.dtype,
                      generator=generator)
    z = (1.0 - t_start) * z_edit + t_start * eps
    ts = _timesteps(t_start, num_steps, z.device)
    for i in range(num_steps):
        t_cur, t_next = ts[i], ts[i + 1]
        with torch.no_grad():
            z = z + (t_next - t_cur) * denoiser(z, t_cur)
        if guidance_scale == 0.0:
            continue
        z = z.detach().requires_grad_(True)
        grad = torch.autograd.grad(target_fn(z, t_cur).sum(), z)[0]
        with torch.no_grad():
            gnorm = grad.flatten(-1).norm(dim=-1, keepdim=True).clamp_min(1e-8)
            znorm = z.flatten(-1).norm(dim=-1, keepdim=True)
            dt = (t_cur - t_next).abs()
            z = (z + guidance_scale * dt * znorm / z.shape[-1] ** 0.5
                 * grad / gnorm).detach()
    return z.detach()
