#!/usr/bin/env python
"""Manifold Region Discovery Step 3 — the rest of the validation battery beyond
bootstrap stability (bootstrap_manifold_stability.py): linear/PCA baseline,
shuffled-label control, and held-out generalization. Bootstrap alone is not enough —
a cluster can look stable and still be a baseline-explicable artifact; drop/flag any
region that doesn't survive this full battery, don't interpret regions that only
pass the bootstrap check.

Reuses the neuron-cluster config (min_cluster_size/min_samples/embedding_dim/metric)
recorded in `--neuron-clusters` (cluster_manifold_regions.py's single-config JSON
output) so this script never re-specifies clustering hyperparameters separately from
the config that actually produced the clusters being validated.

Checks:
  - PCA baseline (`glp_plm.eval.manifold_regions.pca_subspace_overlap`): mean canonical
    correlation between each stable cluster's own subspace and a matched-budget PCA
    subspace of the full activation matrix. High overlap => not evidence of real
    combinatorial structure.
  - Shuffled-label control (`shuffle_columns_independent` + a full graph+cluster
    rerun): if the shuffled null produces comparably many/stable clusters, the real
    result is generic activation density, not real conditional structure.
  - Held-out generalization (`--heldout-features`, optional): rerun the full pipeline
    on a disjoint protein split (e.g. `--split valid` vs `--split test` extraction of
    the SAME (u, block, unit, source) config) and report per-cluster recovery.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from glp_plm.eval import manifold_regions as mr
from glp_plm.experiments import RunLogger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="manifold_regions_<tag>.npz")
    ap.add_argument("--neuron-clusters", required=True,
                    help="manifold_neuron_clusters_<cfg_tag>.json (cluster_manifold_regions.py)")
    ap.add_argument("--stability", required=True,
                    help="manifold_stability_<cfg_tag>.json (bootstrap_manifold_stability.py) "
                         "— restricts validation to stable clusters")
    ap.add_argument("--min-mean-recovery", type=float,
                    help="override the stability json's own threshold")
    ap.add_argument("--heldout-features", help="optional: a disjoint-split extraction "
                     "npz of the same (source, u, block, unit) config, for held-out generalization")
    ap.add_argument("--shuffle-seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    X = np.load(args.features)["X"]
    neuron_clusters = json.loads(Path(args.neuron_clusters).read_text())
    mcs, ms = neuron_clusters["min_cluster_size"], neuron_clusters["min_samples"]
    embedding_dim, metric = neuron_clusters["embedding_dim"], neuron_clusters["metric"]
    membership = neuron_clusters["membership"]
    # Reuse the SAME fixed alpha the real clustering used (recorded by
    # cluster_manifold_regions.py) rather than letting a fresh CV fit pick a
    # different one for the shuffled null / held-out refit — otherwise a difference
    # in found structure could just reflect a difference in regularization strength,
    # not a real signal vs. null gap.
    alpha_fixed = neuron_clusters.get("alpha_used")

    stability = json.loads(Path(args.stability).read_text())
    threshold = args.min_mean_recovery if args.min_mean_recovery is not None \
        else stability.get("min_mean_recovery_threshold", 0.5)
    stable = mr.stable_cluster_ids(stability, min_mean_recovery=threshold)
    print(f"[validate_manifold_regions] {len(stable)} stable clusters "
          f"(threshold={threshold}): {stable}", flush=True)

    def cluster_fn(X_subset: np.ndarray) -> np.ndarray:
        _, partial_corr, _ = mr.fit_conditional_graph(X_subset, alpha=alpha_fixed)
        embedding = mr.graph_embedding(partial_corr, n_components=embedding_dim)
        return mr.run_hdbscan(embedding, mcs, ms, metric=metric).labels

    # ---- 1. PCA / linear baseline, per stable cluster ----
    pca_results = {}
    for c in stable:
        idx = membership[str(c)]
        pca_results[c] = mr.pca_subspace_overlap(X, idx)
        print(f"[validate_manifold_regions] cluster {c} (n={len(idx)}): "
              f"PCA overlap mean|canon corr|={pca_results[c]['mean_abs_canonical_correlation']:.3f}",
              flush=True)

    # ---- 2. Shuffled-label control (unsupervised null) ----
    print("[validate_manifold_regions] running shuffled-column null...", flush=True)
    X_shuffled = mr.shuffle_columns_independent(X, seed=args.shuffle_seed)
    shuffled_labels = cluster_fn(X_shuffled)
    shuffled_clusters = sorted(int(c) for c in np.unique(shuffled_labels) if c != -1)
    shuffled_summary = {
        "n_clusters": len(shuffled_clusters),
        "sizes": {c: int((shuffled_labels == c).sum()) for c in shuffled_clusters},
        "noise_fraction": float((shuffled_labels == -1).mean()),
    }
    real_n_clusters = neuron_clusters["n_clusters"]
    print(f"[validate_manifold_regions] real={real_n_clusters} clusters vs "
          f"shuffled-null={shuffled_summary['n_clusters']} clusters "
          f"(noise real={neuron_clusters['noise_fraction']:.3f} "
          f"shuffled={shuffled_summary['noise_fraction']:.3f})", flush=True)

    # ---- 3. Held-out generalization (optional) ----
    heldout_result = None
    if args.heldout_features:
        X_heldout = np.load(args.heldout_features)["X"]
        print(f"[validate_manifold_regions] held-out generalization vs "
              f"{args.heldout_features} ({X_heldout.shape})...", flush=True)
        heldout_result = mr.held_out_generalization(X, X_heldout, cluster_fn)
        for c, s in sorted(heldout_result["per_cluster"].items()):
            print(f"[validate_manifold_regions] cluster {c}: held-out recovery={s['recovery']:.3f}",
                  flush=True)

    run = RunLogger(Path(args.out_dir))
    cfg_tag = Path(args.stability).stem.replace("manifold_stability_", "")
    out_path = run.metrics_dir / f"manifold_validation_{cfg_tag}.json"
    out_path.write_text(json.dumps({
        "features": args.features, "neuron_clusters": args.neuron_clusters,
        "stability": args.stability, "stable_cluster_ids": stable,
        "pca_baseline": pca_results,
        "shuffled_control": {"real": {"n_clusters": real_n_clusters,
                                       "noise_fraction": neuron_clusters["noise_fraction"]},
                              "shuffled": shuffled_summary, "shuffle_seed": args.shuffle_seed},
        "held_out_generalization": heldout_result,
    }, indent=2))
    print(f"[validate_manifold_regions] wrote {out_path}")


if __name__ == "__main__":
    main()
