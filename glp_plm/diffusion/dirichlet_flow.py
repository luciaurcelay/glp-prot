"""Dirichlet flow-matching probability path for categorical annotations.

The condOT path in flow_matching.py lives in R^d with a Gaussian prior. Annotations
are categorical, so their natural space is the simplex: a tokenized annotation is a
one-hot distribution x0 of shape (B, S, K) (K = vocab), noised toward a Dirichlet
prior instead of Gaussian noise:

    g   ~ Dirichlet(alpha * 1_K)          # i.i.d. per (B, S) position
    x_t = (1 - t) x0 + t g                # stays on the simplex
    v   = g - x0                          # transport target (loss2's job to score)

This is the simplex analogue of the condOT construction in flow_matching.py; the
exact conditional vector field of Dirichlet FM (Vaufreydaz et al.) can be dropped in
later without touching the trainer.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from glp_plm.diffusion.flow_matching import sample_t


def one_hot_simplex(tokens: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Token IDs (B, S) -> one-hot float tensor (B, S, vocab_size) on the simplex."""
    return F.one_hot(tokens.long(), num_classes=vocab_size).float()


def sample_dirichlet_prior(
    shape: Tuple[int, ...],
    alpha: float = 1.0,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dirichlet(alpha * 1_K) samples of shape (..., K): i.i.d. Gamma draws, normalized."""
    gamma = torch.distributions.Dirichlet(
        torch.full(shape, alpha, device=device, dtype=dtype)
    ).sample()
    return gamma


def dirichlet_path(
    x0: torch.Tensor,
    alpha: float = 1.0,
    t: Optional[torch.Tensor] = None,
    t_start: float = 0.0,
    t_end: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample g ~ Dirichlet, form x_t = (1 - t) x0 + t g. Returns (x_t, target, t).

    x0 is the one-hot simplex tensor (B, S, K) from one_hot_simplex; t is (B,)
    and broadcasts per-sequence over positions. When t is not given it is drawn
    independently from U(t_start, t_end) — the caller samples its own t for the
    continuous path, so the two modalities are never locked to the same t.
    """
    device = x0.device
    n = x0.shape[0]
    if t is None:
        t = sample_t(n, device=device, t_start=t_start, t_end=t_end)
    g = sample_dirichlet_prior(x0.shape, alpha=alpha, device=device, dtype=x0.dtype)
    t_b = t
    while t_b.ndim < x0.ndim:
        t_b = t_b.unsqueeze(-1)
    x_t = (1.0 - t_b) * x0 + t_b * g
    return x_t, g - x0, t
