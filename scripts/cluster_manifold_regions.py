#!/usr/bin/env python
"""Manifold Region Discovery Step 2 — HDBSCAN clustering on a matrix produced by
extract_manifold_regions.py (raw meta-neuron activation vectors, no PCA/UMAP
pre-reduction — the paper's falsification test shows concept information is often
combinatorial across units, so reducing before clustering would throw that away).

Two modes:
  --grid-only (default when only grids are given): sweep
    (--min-cluster-size-grid x --min-samples-grid) and report cluster count / sizes /
    noise fraction per config, for picking a config in Step 3 (bootstrap stability) —
    NOT for picking by cluster count/size alone.
  --min-cluster-size / --min-samples (single values): also write final cluster
    assignments, membership lists, and the noise/unassigned set for that one config.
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
    ap.add_argument("--min-cluster-size-grid", default="10,25,50,100",
                    help="comma-separated min_cluster_size values to sweep")
    ap.add_argument("--min-samples-grid", default="none,5,10",
                    help="comma-separated min_samples values ('none' = HDBSCAN default = min_cluster_size)")
    ap.add_argument("--metric", default="euclidean")
    ap.add_argument("--min-cluster-size", type=int, help="also cluster+save at this single config")
    ap.add_argument("--min-samples", help="single config's min_samples ('none' allowed)")
    ap.add_argument("--out-dir", required=True, help="run dir (metrics/ written under it)")
    args = ap.parse_args()

    X = np.load(args.features)["X"]
    print(f"[cluster_manifold_regions] X={X.shape} from {args.features}", flush=True)

    run = RunLogger(Path(args.out_dir))
    tag = Path(args.features).stem.replace("manifold_regions_", "")

    mcs_grid = [int(s) for s in args.min_cluster_size_grid.split(",") if s.strip()]
    ms_grid = [_int_or_none(s) for s in args.min_samples_grid.split(",") if s.strip()]
    grid = mr.grid_search(X, mcs_grid, ms_grid, metric=args.metric)
    for row in grid:
        print(f"[cluster_manifold_regions] mcs={row['min_cluster_size']} "
              f"ms={row['min_samples']}: {row['n_clusters']} clusters, "
              f"noise={row['noise_fraction']:.3f}, sizes={row['sizes']}", flush=True)
    grid_path = run.metrics_dir / f"manifold_clustering_grid_{tag}.json"
    grid_path.write_text(json.dumps({"features": args.features, "metric": args.metric,
                                      "grid": grid}, indent=2))
    print(f"[cluster_manifold_regions] wrote {grid_path}")

    if args.min_cluster_size is not None:
        ms = _int_or_none(args.min_samples) if args.min_samples is not None else None
        res = mr.run_hdbscan(X, args.min_cluster_size, ms, metric=args.metric)
        import pandas as pd
        meta_path = Path(str(args.features).replace(".npz", "_meta.csv"))
        ids = pd.read_csv(meta_path).to_dict("records") if meta_path.exists() else list(range(len(X)))
        membership = mr.membership_lists(res.labels, ids)
        cfg_tag = f"{tag}_mcs{args.min_cluster_size}_ms{ms}"
        clusters_path = run.metrics_dir / f"manifold_clusters_{cfg_tag}.json"
        clusters_path.write_text(json.dumps({
            "features": args.features, "min_cluster_size": args.min_cluster_size,
            "min_samples": ms, "metric": args.metric, **res.to_summary(),
            "membership": membership,
        }, indent=2))
        print(f"[cluster_manifold_regions] {res.n_clusters} clusters, "
              f"noise={res.noise_fraction:.3f} -> wrote {clusters_path}")


if __name__ == "__main__":
    main()
