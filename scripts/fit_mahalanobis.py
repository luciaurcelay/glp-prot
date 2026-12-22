#!/usr/bin/env python
"""Fit the cheap on-manifold reference: mean + covariance of real activations.

Writes `<checkpoints>/mahalanobis.pt` (mean, covariance, shrinkage, calibrated distance
quantiles) for `run_steering.py --mahalanobis` to load. Minutes on CPU — the covariance is
d x d (320 at 8M, 1280 at 650M), so the cost is one pass over a row sample of the store,
not anything model-sized. That cheapness is the point: this is the ~90x-cheaper reference
Zhang et al. (arXiv:2608.18597 App. F) price a GLP against, and the experiment is whether
the GLP earns its cost over it.

The quantiles are calibrated on rows held out from the covariance fit, so `--tau p95`
means "95% of UNSEEN real activations are inside", not 95% of the ones that defined the
region.

Usage:
  python scripts/fit_mahalanobis.py --config configs/esm8m_h100.yaml
  python scripts/fit_mahalanobis.py --config ... --store-dir <dir> --out <path>
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from glp_plm.config import load_config
from glp_plm.data.activation_store import ActivationStore
from glp_plm.eval.mahalanobis import fit_from_store
from glp_plm.utils import resolve_config_data_dir, resolve_storage_dir, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store-dir", help="ActivationStore dir (default: <output_dir>/train_store)")
    ap.add_argument("--out", help="output .pt (default <output_dir>/checkpoints/mahalanobis.pt)")
    ap.add_argument("--max-sample", type=int, default=500_000,
                    help="rows used to fit the covariance (default 500k)")
    ap.add_argument("--holdout", type=int, default=100_000,
                    help="additional rows held out to calibrate the quantiles (default 100k)")
    ap.add_argument("--shrinkage", type=float, default=1e-3,
                    help="mix Sigma toward (tr Sigma / d) * I; guards the fp16 store's "
                         "near-degenerate directions (default 1e-3)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    out = Path(cfg.output_dir)

    if args.store_dir:
        store_dir = Path(args.store_dir)
    elif cfg.data.store_dir:
        store_dir = resolve_config_data_dir(cfg.data.store_dir)
    else:
        store_dir = resolve_storage_dir(out, "train_store", "GLP_DATA_ROOT", symlink=False)
    store = ActivationStore(store_dir, d=cfg.model.activation_dim,
                            dtype=cfg.data.activation_dtype)
    print(f"[mahalanobis] store {store_dir} ({len(store):,} activations, d={store.d})")

    model = fit_from_store(store, max_sample=args.max_sample, seed=cfg.seed,
                           shrinkage=args.shrinkage, holdout=args.holdout)

    out_path = Path(args.out) if args.out else \
        resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False) / "mahalanobis.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)

    cond = float(torch.linalg.cond(model.cov))
    print(f"[mahalanobis] fitted on {model.n_fit:,} rows, d={model.d}, "
          f"shrinkage={model.shrinkage:g}, cond(Sigma)={cond:.3e}")
    print(f"[mahalanobis] sqrt(d) = {model.d ** 0.5:.2f}  <- where a Gaussian would put a "
          "typical activation")
    for k, v in model.quantiles.items():
        print(f"[mahalanobis]   {k:>7s} = {v:.3f}")
    print(f"[mahalanobis] wrote {out_path}")

    # A fat tail relative to the Gaussian expectation is the honest warning that this
    # reference is crude: chi^2_d would put p99/p50 at ~1.1 for any realistic d.
    ratio = model.quantiles["p99"] / model.quantiles["p50"]
    print(f"[mahalanobis] p99/p50 = {ratio:.2f} (a Gaussian gives ~1.1; higher means the "
          "activation distribution is heavier-tailed than the fit assumes, i.e. d_M is a "
          "cruder on-manifold test than its own calibration suggests)")

    (out_path.parent / "mahalanobis_fit.json").write_text(json.dumps(
        {"n_fit": model.n_fit, "d": model.d, "shrinkage": model.shrinkage,
         "cond": cond, "sqrt_d": model.d ** 0.5, "quantiles": model.quantiles,
         "p99_over_p50": ratio, "store_dir": str(store_dir)}, indent=2))


if __name__ == "__main__":
    main()
