"""Mahalanobis distance to the real-activation distribution — the CHEAP on-manifold test.

This is deliberately the weak baseline, not a rival to the GLP. Zhang et al.
(arXiv:2608.18597 App. F) train a GLP as the expensive on-manifoldness reference and
price it at ~90x the cost of a Mahalanobis check; the experiment this module exists for
is that comparison, run on our own activations. A Gaussian fit cannot represent a curved
manifold — if it could, there would be no reason to train a diffusion prior at all — so
the hypothesis under test is that d_M is cheap and partially right, and that the GLP buys
something real for its cost. A result where d_M matches the GLP is a negative result about
the GLP, and must be reported as one rather than explained away.

Two uses, deliberately separable (see `scripts/run_steering.py`):

1. **Trust region, inside the generation loop.** `trust_region_scale` shrinks a steering
   edit along the straight segment from the unedited activation to the edited one until
   the result sits at distance `tau`. It is steering-method-agnostic by construction: it
   takes the two endpoints, never the steering vector, so it composes with the SAE clamp
   and with `diffmean_clamp`'s renormalization without knowing about either.

2. **Rejection/ranking filter, on finished sequences.** `distance` on re-embedded
   activations scores how typical a generation's own activations are.

Fitting notes that matter for the numbers:

- Σ is estimated in RAW activation space and shrunk toward a scaled identity
  (`shrinkage`), because the store is fp16 and a handful of near-degenerate directions
  otherwise dominate the inverse — an activation can then look catastrophically
  off-manifold for moving in a direction the sample simply never resolved.
- d_M is reported in RAW units, not standardized ones. The per-dimension `Scaler` divides
  by std only; Mahalanobis additionally whitens the *correlations between* dimensions,
  which is the whole difference between it and a per-dimension z-score, so applying it on
  top of the Scaler would double-count the diagonal.
- Under a Gaussian in d dimensions d_M^2 ~ chi^2_d, so a typical real activation sits at
  d_M ~ sqrt(d), NOT near 0. Calibrate `tau` from `quantiles` on held-out real
  activations and quote it as a quantile; an absolute threshold means nothing across
  models of different width.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch


class MahalanobisModel:
    """Mean, covariance and a whitening factor for the real-activation distribution.

    `L` is the lower Cholesky factor of Sigma, so whitening solves `L y = x - mu` and
    d_M = ||y||. Storing L rather than Sigma^-1 keeps the distance a triangular solve
    (stable) instead of a product with an explicitly inverted, possibly ill-conditioned
    matrix.
    """

    def __init__(self, mean: torch.Tensor, cov: torch.Tensor, shrinkage: float,
                 n_fit: int, quantiles: Optional[Dict[str, float]] = None):
        self.mean = mean.double()
        self.cov = cov.double()
        self.shrinkage = float(shrinkage)
        self.n_fit = int(n_fit)
        self.quantiles = dict(quantiles or {})
        self._chol = torch.linalg.cholesky(self.cov)
        #: (mean, chol) per device. The fit lives on CPU — it is loaded from disk — but the
        #: trust region is called from inside the generation loop on CUDA activations, so
        #: `whiten` has to meet its input's device. Cached rather than moved per call
        #: because it runs once per masked position per round.
        self._by_device = {self.mean.device: (self.mean, self._chol)}

    @property
    def d(self) -> int:
        return int(self.mean.shape[-1])

    # ------------------------------------------------------------------ fit / io
    @classmethod
    def fit(cls, x: torch.Tensor, shrinkage: float = 1e-3) -> "MahalanobisModel":
        """Fit on `(N, d)` real activations.

        `shrinkage` mixes Sigma toward (tr Sigma / d) * I, which is the identity scaled to
        Sigma's own average variance — a shrinkage target in the same units, so the
        parameter means the same thing for a 320-wide and a 1280-wide model.
        """
        x = x.reshape(-1, x.shape[-1]).double()
        if x.shape[0] <= x.shape[1]:
            raise ValueError(
                f"need more activations than dimensions to fit a covariance, got "
                f"N={x.shape[0]} <= d={x.shape[1]}; Sigma would be singular")
        mean = x.mean(dim=0)
        xc = x - mean
        cov = (xc.T @ xc) / (x.shape[0] - 1)
        if shrinkage > 0:
            target = torch.eye(cov.shape[0], dtype=cov.dtype) * (torch.trace(cov) / cov.shape[0])
            cov = (1.0 - shrinkage) * cov + shrinkage * target
        return cls(mean=mean, cov=cov, shrinkage=shrinkage, n_fit=int(x.shape[0]))

    def save(self, path: str | Path) -> None:
        torch.save({"mean": self.mean, "cov": self.cov, "shrinkage": self.shrinkage,
                    "n_fit": self.n_fit, "quantiles": self.quantiles}, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "MahalanobisModel":
        d = torch.load(str(path), map_location="cpu")
        return cls(mean=d["mean"], cov=d["cov"], shrinkage=d["shrinkage"],
                   n_fit=d["n_fit"], quantiles=d.get("quantiles"))

    # ------------------------------------------------------------------ distance
    def _on(self, device) -> tuple:
        """(mean, chol) on `device`, cached. See `_by_device`."""
        if device not in self._by_device:
            self._by_device[device] = (self.mean.to(device), self._chol.to(device))
        return self._by_device[device]

    def whiten(self, x: torch.Tensor) -> torch.Tensor:
        """`(..., d) -> (..., d)` whitened residuals; d_M is their Euclidean norm.

        Follows `x`'s device rather than requiring the caller to move anything: the fit is
        loaded onto CPU but the trust region runs on CUDA activations inside the
        generation loop, and a mismatch there is a crash four minutes into a job.
        """
        mean, chol = self._on(x.device)
        flat = x.reshape(-1, self.d).double() - mean
        y = torch.linalg.solve_triangular(chol, flat.T, upper=False).T
        return y.reshape(x.shape)

    def distance(self, x: torch.Tensor) -> torch.Tensor:
        """Mahalanobis distance per row. `(..., d) -> (...)`."""
        return self.whiten(x).reshape(-1, self.d).norm(dim=-1).reshape(x.shape[:-1])

    def set_quantiles(self, dist: torch.Tensor,
                      levels: tuple = (50, 90, 95, 99, 99.9)) -> Dict[str, float]:
        d = dist.double().reshape(-1)
        self.quantiles = {f"p{lv:g}": float(torch.quantile(d, lv / 100.0)) for lv in levels}
        return self.quantiles

    def resolve_tau(self, tau: str | float) -> float:
        """Accept either an absolute distance or a calibrated quantile name like `p95`."""
        if isinstance(tau, str):
            key = tau.strip()
            if key.startswith("p"):
                if key not in self.quantiles:
                    raise KeyError(
                        f"{key} is not calibrated on this fit (have "
                        f"{sorted(self.quantiles) or 'none'}); refit with held-out real "
                        "activations or pass an absolute distance")
                return float(self.quantiles[key])
            return float(key)
        return float(tau)

    # ------------------------------------------------------------------ trust region
    def trust_region_scale(self, base: torch.Tensor, edited: torch.Tensor,
                           tau: float) -> torch.Tensor:
        """Largest `s` in [0, 1] with d_M(base + s*(edited - base)) <= tau, per row.

        Exact, not a search: in whitened coordinates u = W(base - mu) and
        w = W(edited - base), the constraint ||u + s*w||^2 = tau^2 is a quadratic in s,
        so `s` is its positive root clipped to [0, 1].

        Rows already outside the region at s=0 get s=0 — the edit is dropped rather than
        made to point inward. Pulling an already-atypical activation toward the mean would
        be a second, hidden intervention, and the measured alpha=0 drift (docs/
        steering_history.md §13) is exactly what happens when an operator moves the
        concept on its own: it makes every effect unattributable.
        """
        u = self.whiten(base).reshape(-1, self.d)
        w = (self.whiten(edited) - self.whiten(base)).reshape(-1, self.d)
        a = (w * w).sum(-1)
        b = 2.0 * (u * w).sum(-1)
        c = (u * u).sum(-1) - float(tau) ** 2

        # c < 0 whenever `base` is strictly inside, and then -4ac > 0, so the positive
        # root exists and is unique. The clamps only guard the degenerate rows that the
        # `where`s below overwrite anyway.
        disc = (b * b - 4 * a * c).clamp_min(0.0)
        root = ((-b + torch.sqrt(disc)) / (2 * a.clamp_min(1e-30))).clamp(0.0, 1.0)

        s = torch.where((a + b + c) <= 0, torch.ones_like(a), root)
        s = torch.where(a <= 1e-30, torch.ones_like(s), s)    # no edit to scale
        s = torch.where(c >= 0, torch.zeros_like(s), s)       # base already outside
        return s.reshape(base.shape[:-1])

    def project(self, base: torch.Tensor, edited: torch.Tensor, tau: float) -> torch.Tensor:
        """`edited`, shrunk toward `base` until it is inside the region (see above)."""
        s = self.trust_region_scale(base, edited, tau).unsqueeze(-1).to(base.dtype)
        return base + s * (edited - base)


def fit_from_store(store, max_sample: int = 500_000, seed: int = 0,
                   shrinkage: float = 1e-3, holdout: int = 100_000
                   ) -> "MahalanobisModel":
    """Fit on a random row sample of an `ActivationStore`, calibrating on held-out rows.

    The quantiles come from rows NOT used to fit Sigma. Calibrating on the fitting sample
    would put tau inside the sample it was estimated from and make the region look tighter
    than it is on anything new — the same in-sample trap as reporting a threshold on
    training data.
    """
    mm = store.memmap("r")
    n = mm.shape[0]
    rng = np.random.default_rng(seed)
    take = min(n, max_sample + holdout)
    idx = np.sort(rng.choice(n, size=take, replace=False)) if take < n else np.arange(n)
    rows = torch.from_numpy(np.asarray(mm[idx], dtype=np.float32))

    n_hold = min(holdout, max(0, rows.shape[0] - rows.shape[1] * 4))
    fit_rows = rows[: rows.shape[0] - n_hold]
    model = MahalanobisModel.fit(fit_rows, shrinkage=shrinkage)
    if n_hold > 0:
        model.set_quantiles(model.distance(rows[rows.shape[0] - n_hold:]))
    else:
        print("[mahalanobis] WARNING: store too small to hold out a calibration split; "
              "quantiles are IN-SAMPLE and tau will be optimistic")
        model.set_quantiles(model.distance(fit_rows))
    return model
