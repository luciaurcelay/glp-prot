"""Flow-matching objective (PLAN §2.1/§6.3; verified in docs/INTERPLM_MAP.md).

Convention (matches GLP reference up to notation): t in [0,1],
    z_t    = (1 - t) * z0 + t * eps          # t=1 pure noise, t=0 clean
    target = eps - z0   (the velocity u)
    loss   = MSE(û_theta(z_t, t), target)

The GLP reference implements the identical thing via diffusers'
FlowMatchEulerDiscreteScheduler, where sigma plays the role of t
(flow_matching.py:32-35). We keep a stdlib-only version so training/tests
have no diffusers dependency; sigma-spacing only matters for reproducing
their published FD magnitudes (docs/INTERPLM_MAP.md).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def sample_t(batch: int, device=None, generator: Optional[torch.Generator] = None,
             t_start: float = 0.0, t_end: float = 1.0) -> torch.Tensor:
    """t ~ U(t_start, t_end), shape (batch,). Defaults recover U(0, 1)."""
    u = torch.rand(batch, device=device, generator=generator)
    return t_start + (t_end - t_start) * u


def shift_t(t: torch.Tensor, alpha: float) -> torch.Tensor:
    """SD3 / Representation-Autoencoder-style timestep shift:
        t -> alpha * t / (1 + (alpha - 1) * t)
    Monotonic bijection [0,1] -> [0,1] (endpoints fixed for any alpha);
    alpha=1 is the identity; alpha>1 moves sampling mass toward t=1 (more
    high-noise training samples).
    NOTE the PLUS sign in the denominator: the "1 - (alpha-1)t" form is singular
    at alpha=2 (denominator 0 at t=1) and fixes neither endpoint — the RAE/SD3
    shift uses "+", which is what makes it a valid reparameterization.
    """
    if alpha == 1.0:
        return t
    return alpha * t / (1.0 + (alpha - 1.0) * t)


def interpolate(z0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """z_t = (1 - t) z0 + t eps. `t` broadcasts over the last dim(s)."""
    t = _broadcast_t(t, z0.ndim)
    return (1.0 - t) * z0 + t * eps


def velocity_target(z0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """u = eps - z0."""
    return eps - z0


def _broadcast_t(t: torch.Tensor, ndim: int) -> torch.Tensor:
    # (N,) -> (N, 1, ... ) so it broadcasts against (N, ..., d)
    while t.ndim < ndim:
        t = t.unsqueeze(-1)
    return t


def flow_matching_loss(
    denoiser,
    z0: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    t: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, dict]:
    """Sample eps, t; form z_t; MSE(û, eps - z0).

    z0 is expected already standardized (see diffusion.scaler). Returns
    (loss, aux) where aux carries tensors useful for logging/debugging.
    """
    device = z0.device
    n = z0.shape[0]
    if t is None:
        t = sample_t(n, device=device, generator=generator)
    eps = torch.randn(z0.shape, device=device, generator=generator, dtype=z0.dtype)
    z_t = interpolate(z0, eps, t)
    target = velocity_target(z0, eps)
    pred = denoiser(z_t, t)
    loss = torch.nn.functional.mse_loss(pred, target)
    return loss, {"z_t": z_t, "eps": eps, "t": t, "target": target, "pred": pred}


@torch.no_grad()
def per_sample_loss(model, scaler, acts_raw: torch.Tensor, n_repeats: int = 4,
                    device: str = "cpu", generator: Optional[torch.Generator] = None,
                    shared_t: bool = False) -> torch.Tensor:
    """Per-sample flow-matching loss, averaged over `n_repeats` random (t, eps) draws.
    `acts_raw` is RAW (un-standardized); `scaler` is applied internally. Same primitives
    as `flow_matching_loss` above, just with reduction='none' + repeat-averaging — used
    both by the steering off-manifold diagnostic (PLAN §11 Part 0) and by manifold-region
    Step 3b's path-plausibility check (glp_plm.eval.manifold_regions.path_plausibility).

    Promoted from scripts/run_steering.py's `diffusion_loss` (identical body) so both
    call sites share one implementation.

    `shared_t` draws ONE timestep per repeat and broadcasts it over the batch instead of
    one per position (docs/steering_history.md §72/§72.1). When this loss is used to RANK
    the positions of a single protein, a per-position t scores each position at a different
    point of the loss surface and the between-position signal is swamped: measured ICC 0.32
    at the production `n_repeats=4`, with only ~0.20 of the selected set reproducible
    (normalised top-k at the operating budget). One shared t removes that term -- the
    positions are then compared at the SAME point of the surface -- and takes the
    reproducible fraction to 0.34 (8M) / 0.54 (650M) for free, with Spearman +0.938 between
    the two estimators' 160-draw means confirming it is the same ranking at lower variance
    rather than a different one.

    Only meaningful when the batch is one protein's positions, which is the selector's case;
    it is NOT appropriate for averaging a loss over unrelated samples, so the default is
    unchanged. The default path consumes `generator` exactly as before, so existing runs
    reproduce byte-for-byte (`tests/test_shared_t_identity.py` guards this).
    """
    z0 = scaler.standardize(acts_raw.float().to(device))
    losses = []
    for _ in range(n_repeats):
        t = (sample_t(1, device=device, generator=generator).expand(z0.shape[0])
             if shared_t else sample_t(z0.shape[0], device=device, generator=generator))
        eps = torch.randn(z0.shape, device=device, generator=generator, dtype=z0.dtype)
        losses.append(_loss_at(model, z0, t, eps))
    return torch.stack(losses).mean(0).cpu()


def _loss_at(model, z0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """One (t, eps) draw's per-sample loss on already-standardized `z0`. Factored out so
    `per_sample_loss` and `paired_loss_delta` cannot drift apart: the paired estimator is
    only valid if each of its two terms is the same statistic the unpaired one reports."""
    z_t = interpolate(z0, eps, t)
    target = velocity_target(z0, eps)
    pred = model(z_t, t)
    return F.mse_loss(pred, target, reduction="none").mean(-1)


@torch.no_grad()
def paired_loss_delta(model, scaler, acts_raw: torch.Tensor, acts_raw_edit: torch.Tensor,
                      n_repeats: int = 4, device: str = "cpu",
                      generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """`L(acts_raw_edit) - L(acts_raw)` per sample, with COMMON RANDOM NUMBERS.

    Both terms use the SAME (t, eps) draw, which is the whole point: the caller wants the
    SIGN of a difference between two nearby points, and two independent `per_sample_loss`
    calls differ by ~sqrt(2) x the MC standard error of an `n_repeats`-draw estimate — at
    the measured magnitudes (mean dL ~0.03 at alpha=0.25) that noise decides the sign
    outright. Sharing the draw cancels it exactly, since the noise enters both terms
    identically. `scripts/adhoc_dl_sign.py` reports what the unpaired version does instead
    of arguing it (`--independent-noise`).

    Both inputs are RAW (un-standardized) and must have the same shape; the scaler is
    applied internally to each. Returns one value per sample, on CPU.
    """
    if acts_raw.shape != acts_raw_edit.shape:
        raise ValueError(f"paired_loss_delta needs matching shapes, got {tuple(acts_raw.shape)} "
                         f"and {tuple(acts_raw_edit.shape)}")
    z0 = scaler.standardize(acts_raw.float().to(device))
    z1 = scaler.standardize(acts_raw_edit.float().to(device))
    deltas = []
    for _ in range(n_repeats):
        t = sample_t(z0.shape[0], device=device, generator=generator)
        eps = torch.randn(z0.shape, device=device, generator=generator, dtype=z0.dtype)
        deltas.append(_loss_at(model, z1, t, eps) - _loss_at(model, z0, t, eps))
    return torch.stack(deltas).mean(0).cpu()
