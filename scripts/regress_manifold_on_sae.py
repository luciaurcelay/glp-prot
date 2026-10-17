#!/usr/bin/env python
"""Manifold Region Discovery Step 4, method 3 (secondary cross-check) —
"InterPLM-as-intermediate": for each stable NEURON-CLUSTER subspace, regress its
activation-score onto InterPLM's FULL SAE feature dictionary and report held-out R^2.
Mirrors the paper's falsification-test regression (glp_plm/eval/falsification.py) but
the target here is a whole subspace's projection score
(`manifold_regions.subspace_score`, equal-weighted over the cluster's member
neurons), not one meta-neuron.

High R^2 -> the SAE dictionary already spans this cluster's direction; low R^2 ->
something the SAE's linear span doesn't capture. Per the spec this is a secondary
cross-check against methods 1/2, capped by the SAE's own expressiveness — not a
replacement for the autointerp description, and a poor-R^2 cluster is itself a
signal worth logging, not a failure.

We do NOT need any InterPLM feature LABELS for this (we don't have them) — only the
released SAE encoder weights (`load_sae_from_hf`), which are already a project
dependency (CLAUDE.md: "do not retrain SAEs").
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch

from glp_plm.data import swissprot_labels as sl
from glp_plm.eval import baselines as bl
from glp_plm.eval import falsification as fals
from glp_plm.eval import manifold_regions as mr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="manifold_regions_<tag>.npz")
    ap.add_argument("--stability", required=True, help="manifold_stability_<cfg_tag>.json")
    ap.add_argument("--eval-dir", required=True, help="…/swissprot/processed")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--model-name", default="facebook/esm2_t6_8M_UR50D")
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--min-mean-recovery", type=float)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protein-batch-size", type=int, default=16)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    X = np.load(args.features)["X"]
    meta = pd.read_csv(str(args.features).replace(".npz", "_meta.csv"))
    assert len(meta) == X.shape[0]
    unit = "residue" if "residue_index" in meta.columns else "protein"

    stability = json.loads(Path(args.stability).read_text())
    labels = np.asarray(stability["canonical_labels"])  # one label per NEURON, not per row
    assert len(labels) == X.shape[1], "stability report doesn't match this feature matrix's neuron axis"
    threshold = args.min_mean_recovery if args.min_mean_recovery is not None \
        else stability.get("min_mean_recovery_threshold", 0.5)
    stable = mr.stable_cluster_ids(stability, min_mean_recovery=threshold)
    print(f"[regress_on_sae] {len(stable)} stable clusters: {stable}")
    if not stable:
        print("[regress_on_sae] no stable clusters — nothing to regress, stopping.")
        return

    processed = Path(args.eval_dir)
    A, _, _ = sl.load_split(processed, args.split, args.layer)
    spans = sl.protein_spans(processed, args.split)
    span_by_acc = {r.accession: (int(r.start), int(r.end)) for r in spans.itertuples()}

    from interplm.sae.inference import load_sae_from_hf
    plm = "esm2-8m" if "8M" in args.model_name else "esm2-650m"
    sae = load_sae_from_hf(plm, args.layer)

    # ---- raw ESM activations for exactly the rows X was built from (row-for-row) ----
    if unit == "residue":
        global_rows = np.array([span_by_acc[acc][0] + int(ri)
                                 for acc, ri in zip(meta["protein_id"], meta["residue_index"])])
        raw = A[global_rows]
        sae_feats = bl.sae_bank(sae, raw).numpy()
    else:
        pooled = []
        batch = args.protein_batch_size
        accs = meta["protein_id"].tolist()
        for i in range(0, len(accs), batch):
            chunk_accs = accs[i:i + batch]
            pieces = [A[span_by_acc[acc][0]:span_by_acc[acc][1]] for acc in chunk_accs]
            lens = [p.shape[0] for p in pieces]
            cat = torch.cat(pieces, dim=0)
            feats = bl.sae_bank(sae, cat)
            off = 0
            for L in lens:
                pooled.append(feats[off:off + L].mean(dim=0).numpy())
                off += L
        sae_feats = np.stack(pooled)
    assert sae_feats.shape[0] == X.shape[0], "SAE feature / meta-neuron row mismatch"

    rng = np.random.default_rng(args.seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_test = int(n * args.test_frac)
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    results = []
    for c in stable:
        neuron_idx = np.where(labels == c)[0]
        target = mr.subspace_score(X, neuron_idx)
        r2 = fals.regress_on_sae_dict(sae_feats[train_idx], target[train_idx],
                                       sae_feats[test_idx], target[test_idx])
        print(f"[regress_on_sae] cluster {c} (n={int((labels == c).sum())}): "
              f"held-out R^2 vs full SAE dict = {r2:.3f}", flush=True)
        results.append({"cluster_id": int(c), "n_neurons": int((labels == c).sum()),
                        "r2_vs_sae_dict": r2, "n_train": len(train_idx), "n_test": len(test_idx)})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_tag = Path(args.stability).stem.replace("manifold_stability_", "")
    out_path = out_dir / f"manifold_sae_regression_{cfg_tag}.json"
    out_path.write_text(json.dumps({
        "features": args.features, "stability": args.stability, "unit": unit,
        "test_frac": args.test_frac, "seed": args.seed, "results": results,
    }, indent=2))
    print(f"[regress_on_sae] wrote {out_path}")


if __name__ == "__main__":
    main()
