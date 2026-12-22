#!/usr/bin/env python
"""Manifold Region Discovery Step 2b — compare two independently-derived neuron-
cluster structures over the SAME proteins (e.g. GLP vs SAE, or either vs raw-h):
convergence (the same grouping recovered by two unrelated methods) is much stronger
evidence of real structure than either method alone passing Step 3's battery.
Divergence is also informative — flags which concepts only one method recovers.

For every (cluster_A, cluster_B) pair, correlates `subspace_score` on each arm's own
feature matrix, row-aligned by protein_id (+ residue_index for residue-unit rows),
over their COMMON rows only (the two extractions need not have sampled the same
proteins). Reports the full matrix plus a best one-to-one matching (Hungarian
assignment on -|correlation|) and flags unmatched clusters (below
`--match-threshold`) as method-specific.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from glp_plm.eval import manifold_regions as mr


def _load_arm(features_path: str, stability_path: str, min_mean_recovery):
    X = np.load(features_path)["X"]
    meta = pd.read_csv(str(features_path).replace(".npz", "_meta.csv"))
    stability = json.loads(Path(stability_path).read_text())
    labels = np.asarray(stability["canonical_labels"])
    threshold = min_mean_recovery if min_mean_recovery is not None \
        else stability.get("min_mean_recovery_threshold", 0.5)
    stable = mr.stable_cluster_ids(stability, min_mean_recovery=threshold)
    key = meta["protein_id"].astype(str)
    if "residue_index" in meta.columns:
        key = key + "_" + meta["residue_index"].astype(str)
    return X, labels, stable, key.to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-a", required=True)
    ap.add_argument("--stability-a", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--features-b", required=True)
    ap.add_argument("--stability-b", required=True)
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--min-mean-recovery", type=float)
    ap.add_argument("--match-threshold", type=float, default=0.3)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    Xa, labels_a, stable_a, key_a = _load_arm(args.features_a, args.stability_a, args.min_mean_recovery)
    Xb, labels_b, stable_b, key_b = _load_arm(args.features_b, args.stability_b, args.min_mean_recovery)

    common = np.intersect1d(key_a, key_b)
    if len(common) == 0:
        raise SystemExit(f"[compare_manifold_methods] no common rows between {args.label_a} "
                          f"and {args.label_b} (check protein_id/residue_index alignment)")
    idx_a = {k: i for i, k in enumerate(key_a)}
    idx_b = {k: i for i, k in enumerate(key_b)}
    rows_a = np.array([idx_a[k] for k in common])
    rows_b = np.array([idx_b[k] for k in common])
    print(f"[compare_manifold_methods] {len(common)} common rows "
          f"({args.label_a}: {len(stable_a)} stable clusters, "
          f"{args.label_b}: {len(stable_b)} stable clusters)", flush=True)

    scores_a = {c: mr.subspace_score(Xa, np.where(labels_a == c)[0])[rows_a] for c in stable_a}
    scores_b = {c: mr.subspace_score(Xb, np.where(labels_b == c)[0])[rows_b] for c in stable_b}

    corr = np.zeros((len(stable_a), len(stable_b)))
    for i, ca in enumerate(stable_a):
        for j, cb in enumerate(stable_b):
            corr[i, j] = np.corrcoef(scores_a[ca], scores_b[cb])[0, 1]

    matches = []
    if len(stable_a) and len(stable_b):
        row_ind, col_ind = linear_sum_assignment(-np.abs(corr))
        for r, c in zip(row_ind, col_ind):
            matches.append({"cluster_a": stable_a[r], "cluster_b": stable_b[c],
                             "correlation": float(corr[r, c]),
                             "matched": bool(abs(corr[r, c]) >= args.match_threshold)})

    matched_a = {m["cluster_a"] for m in matches if m["matched"]}
    matched_b = {m["cluster_b"] for m in matches if m["matched"]}
    unmatched_a = [c for c in stable_a if c not in matched_a]
    unmatched_b = [c for c in stable_b if c not in matched_b]

    for m in matches:
        flag = "MATCH" if m["matched"] else "no match"
        print(f"[compare_manifold_methods] {args.label_a} cluster {m['cluster_a']} <-> "
              f"{args.label_b} cluster {m['cluster_b']}: corr={m['correlation']:.3f} ({flag})", flush=True)
    print(f"[compare_manifold_methods] {args.label_a}-only clusters (no match >= "
          f"{args.match_threshold}): {unmatched_a}", flush=True)
    print(f"[compare_manifold_methods] {args.label_b}-only clusters: {unmatched_b}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag_a = Path(args.stability_a).stem.replace("manifold_stability_", "")
    tag_b = Path(args.stability_b).stem.replace("manifold_stability_", "")
    out_path = out_dir / f"manifold_compare_{tag_a}_vs_{tag_b}.json"
    out_path.write_text(json.dumps({
        "features_a": args.features_a, "stability_a": args.stability_a, "label_a": args.label_a,
        "features_b": args.features_b, "stability_b": args.stability_b, "label_b": args.label_b,
        "n_common_rows": int(len(common)), "match_threshold": args.match_threshold,
        "matrix": {"clusters_a": stable_a, "clusters_b": stable_b, "correlation": corr.tolist()},
        "matches": matches, "unmatched_a": unmatched_a, "unmatched_b": unmatched_b,
    }, indent=2))
    print(f"[compare_manifold_methods] wrote {out_path}")


if __name__ == "__main__":
    main()
