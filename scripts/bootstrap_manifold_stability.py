#!/usr/bin/env python
"""Manifold Region Discovery Step 3 — bootstrap stability of a chosen HDBSCAN
clustering (pick min_cluster_size/min_samples from Step 2's grid first).

Resamples PROTEINS with replacement (~200x default), reruns HDBSCAN each time, and
reports per-cluster membership recovery (see glp_plm/eval/manifold_regions.py's
`bootstrap_stability` docstring for exactly what "recovery" means and the caveat
about the paper's Appendix A.8/D not being machine-readable here). Clusters below
`--min-mean-recovery` are flagged unstable and must not be interpreted (Step 4).

`--group-by` controls what a "resample" resamples:
  protein  (default) — the extraction's own protein_id column; correct whenever rows
                        are residues from the same protein or protein-pooled rows.
  row      — every row is its own group (only valid if rows are already independent,
             e.g. one row per protein with no shared structure to preserve).
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from glp_plm.eval import manifold_regions as mr
from glp_plm.experiments import RunLogger


def _int_or_none(s):
    if s is None:
        return None
    s = str(s).strip()
    return None if s.lower() in ("none", "") else int(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="manifold_regions_<tag>.npz")
    ap.add_argument("--min-cluster-size", type=int, required=True)
    ap.add_argument("--min-samples")
    ap.add_argument("--metric", default="euclidean")
    ap.add_argument("--group-by", choices=["protein", "row"], default="protein")
    ap.add_argument("--n-resamples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-mean-recovery", type=float, default=0.5,
                    help="clusters below this mean bootstrap recovery are flagged unstable")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    X = np.load(args.features)["X"]
    meta_path = Path(str(args.features).replace(".npz", "_meta.csv"))
    meta = pd.read_csv(meta_path)
    assert len(meta) == X.shape[0], f"{meta_path} / {args.features} row-count mismatch"

    if args.group_by == "protein":
        group_ids = meta["protein_id"].to_numpy()
    else:
        group_ids = np.arange(len(X))

    ms = _int_or_none(args.min_samples)
    print(f"[bootstrap_manifold_stability] X={X.shape}, {len(np.unique(group_ids))} groups, "
          f"min_cluster_size={args.min_cluster_size} min_samples={ms} "
          f"n_resamples={args.n_resamples}", flush=True)

    report = mr.bootstrap_stability(X, group_ids, args.min_cluster_size, ms,
                                     n_resamples=args.n_resamples, seed=args.seed,
                                     metric=args.metric)
    stable = mr.stable_cluster_ids(report, min_mean_recovery=args.min_mean_recovery)
    report["min_mean_recovery_threshold"] = args.min_mean_recovery
    report["stable_cluster_ids"] = stable
    report["features"] = args.features
    report["group_by"] = args.group_by

    for c, s in sorted(report["per_cluster"].items()):
        flag = "STABLE" if int(c) in stable else "unstable"
        print(f"[bootstrap_manifold_stability] cluster {c} (n={s['canonical_size']}): "
              f"mean_recovery={s['mean_recovery']:.3f} -> {flag}", flush=True)

    run = RunLogger(Path(args.out_dir))
    tag = Path(args.features).stem.replace("manifold_regions_", "")
    cfg_tag = f"{tag}_mcs{args.min_cluster_size}_ms{ms}"
    out_path = run.metrics_dir / f"manifold_stability_{cfg_tag}.json"
    out_path.write_text(json.dumps(report, indent=2))
    run.log_summary(**{f"manifold_stability_{cfg_tag}": {
        "n_canonical_clusters": report["n_canonical_clusters"],
        "n_stable_clusters": len(stable), "stable_cluster_ids": stable,
    }})
    print(f"[bootstrap_manifold_stability] {len(stable)}/{report['n_canonical_clusters']} "
          f"clusters stable -> wrote {out_path}")


if __name__ == "__main__":
    main()
