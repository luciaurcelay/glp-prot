#!/usr/bin/env python
"""Manifold Region Discovery Step 2 — cluster NEURONS (columns of the matrix
extract_manifold_regions.py produced), not proteins/residues (rows), via their
CONDITIONAL co-activation graph, not raw marginal correlation/distance. This
proposes candidate SUBSPACES; the manifold itself is only characterized in Step 3b
(project_and_fit_manifold.py) by projecting proteins into a subspace a neuron
cluster defines.

Pipeline: column-standardize -> fit_conditional_graph (Gaussian graphical model,
i.e. the pairwise maximum-entropy model over neurons) -> graph_embedding (Laplacian
eigenmap on |partial correlation|) -> HDBSCAN over that embedding.

Run once per arm — point `--features` at a `glp`, `sae`, or `rawh` extraction (Step
2b: same procedure, different activation source) to get that arm's own neuron
clusters for the 3-way comparison in compare_manifold_methods.py / Step 3b.

Two modes:
  --grid-only (default when only grids are given): sweep
    (--min-cluster-size-grid x --min-samples-grid) over the embedding and report
    cluster count / sizes / noise fraction per config, for picking a config in
    Step 3 (bootstrap stability) — NOT for picking by cluster count/size alone.
  --min-cluster-size / --min-samples (single values): also write final neuron-cluster
    assignments, membership lists (neuron indices), and the noise/unassigned set for
    that one config.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from glp_plm.eval import manifold_regions as mr
from glp_plm.experiments import RunLogger


def _int_or_none(s: str):
    s = s.strip()
    return None if s.lower() in ("none", "") else int(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="manifold_regions_<tag>.npz from extract step")
    ap.add_argument("--min-cluster-size-grid", default="3,5,10,20",
                    help="comma-separated min_cluster_size values to sweep (over NEURONS, "
                         "a much smaller universe than proteins — e.g. 320-1280 neurons)")
    ap.add_argument("--min-samples-grid", default="none,3,5",
                    help="comma-separated min_samples values ('none' = HDBSCAN default = min_cluster_size)")
    ap.add_argument("--embedding-dim", type=int, default=10,
                    help="graph_embedding's n_components (Laplacian eigenmap dims)")
    ap.add_argument("--alpha", type=float, nargs="*",
                    help="one value: skip CV, fit at this fixed alpha directly (fast — use "
                         "this for anything that refits repeatedly, e.g. reusing a value "
                         "from a prior canonical run). Multiple values: CV over this exact "
                         "grid instead of sklearn's own 4-point default. None: CV, default grid.")
    ap.add_argument("--metric", default="euclidean", help="metric for HDBSCAN over the embedding")
    ap.add_argument("--min-cluster-size", type=int, help="also cluster+save at this single config")
    ap.add_argument("--min-samples", help="single config's min_samples ('none' allowed)")
    ap.add_argument("--out-dir", required=True, help="run dir (metrics/ written under it)")
    args = ap.parse_args()

    X = np.load(args.features)["X"]
    print(f"[cluster_manifold_regions] X={X.shape} (rows=items, cols=neurons) from {args.features}",
          flush=True)

    run = RunLogger(Path(args.out_dir))
    tag = Path(args.features).stem.replace("manifold_regions_", "")

    alpha_fixed = args.alpha[0] if args.alpha and len(args.alpha) == 1 else None
    alpha_grid = args.alpha if args.alpha and len(args.alpha) > 1 else None
    print("[cluster_manifold_regions] fitting conditional co-activation graph "
          f"({'fixed alpha=' + str(alpha_fixed) if alpha_fixed is not None else 'GraphicalLassoCV'} "
          "over z-scored neuron columns)...", flush=True)
    _, partial_corr, alpha_used = mr.fit_conditional_graph(X, alpha=alpha_fixed, alpha_grid=alpha_grid)
    embedding = mr.graph_embedding(partial_corr, n_components=args.embedding_dim)
    print(f"[cluster_manifold_regions] graph embedding={embedding.shape} alpha_used={alpha_used}",
          flush=True)

    mcs_grid = [int(s) for s in args.min_cluster_size_grid.split(",") if s.strip()]
    ms_grid = [_int_or_none(s) for s in args.min_samples_grid.split(",") if s.strip()]
    grid = mr.grid_search(embedding, mcs_grid, ms_grid, metric=args.metric)
    for row in grid:
        print(f"[cluster_manifold_regions] mcs={row['min_cluster_size']} "
              f"ms={row['min_samples']}: {row['n_clusters']} neuron clusters, "
              f"noise={row['noise_fraction']:.3f}, sizes={row['sizes']}", flush=True)
    grid_path = run.metrics_dir / f"manifold_neuron_clustering_grid_{tag}.json"
    grid_path.write_text(json.dumps({"features": args.features, "metric": args.metric,
                                      "embedding_dim": embedding.shape[1], "alpha_used": alpha_used,
                                      "grid": grid}, indent=2))
    print(f"[cluster_manifold_regions] wrote {grid_path}")

    if args.min_cluster_size is not None:
        ms = _int_or_none(args.min_samples) if args.min_samples is not None else None
        res = mr.run_hdbscan(embedding, args.min_cluster_size, ms, metric=args.metric)
        neuron_ids = list(range(X.shape[1]))
        membership = mr.membership_lists(res.labels, neuron_ids)
        cfg_tag = f"{tag}_mcs{args.min_cluster_size}_ms{ms}"
        clusters_path = run.metrics_dir / f"manifold_neuron_clusters_{cfg_tag}.json"
        clusters_path.write_text(json.dumps({
            "features": args.features, "min_cluster_size": args.min_cluster_size,
            "min_samples": ms, "metric": args.metric, "embedding_dim": embedding.shape[1],
            "alpha_used": alpha_used, **res.to_summary(), "membership": membership,
        }, indent=2))
        print(f"[cluster_manifold_regions] {res.n_clusters} neuron clusters, "
              f"noise={res.noise_fraction:.3f} -> wrote {clusters_path}")


if __name__ == "__main__":
    main()
