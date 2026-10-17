#!/usr/bin/env python
"""Manifold Region Discovery Step 3b — project proteins into a validated neuron-
cluster subspace, then fit and validate an intrinsic coordinate, then classify its
geometric shape. This is where the manifold itself gets characterized — Step 2/2b
only proposed candidate subspaces, Step 3 only checked those subspaces aren't
baseline-explicable artifacts.

Run once per (arm, stable cluster) — `--features` can point at a `glp`, `sae`, or
`rawh` extraction (the 3-arm comparison the spec asks for: if GLP and InterPLM agree
with each other but neither agrees with the raw-h baseline, that's a different
finding than all three agreeing).

Shape (pick by which target args are given; `--shape` just labels the choice in the
output for provenance):
  curve      (default) — `--target-property {gravy,charge,instability}` (protein
             unit only) fits a supervised spline via glp_plm.eval.manifold_shape;
             with no target, falls back to an UNSUPERVISED first-PC coordinate and
             reports its correlation against every registered property instead of a
             held-out fit (spec: "use unsupervised coordinates ... and inspect what
             they track").
  loop       (`--periodic`) — unsupervised circular fit + wraparound test; an
             optional `--target-property` is only used to report what the fitted
             angle correlates with, same spirit as the curve fallback.
  simplex    (`--target-concepts c1,c2,c3`, residue unit only) — one Swiss-Prot
             concept column per class; a residue counted only if EXACTLY one of the
             given concepts is positive there.
  hierarchy  (`--parent-concept P --child-concepts c1,c2`, residue unit only).

`--path-plausibility` (curve/loop only) additionally runs GLP's diffusion-loss
on-manifold check (`glp_plm.eval.manifold_regions.path_plausibility`) along the
fitted ordering, using ANY arm's ordering — GLP's density estimate is the oracle
regardless of which method produced the curve.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch

from glp_plm.eval import manifold_regions as mr
from glp_plm.eval import manifold_shape as ms
from glp_plm.eval import steering_properties as sp


def _load_points(features_path, stability_path, cluster_id, min_mean_recovery):
    X = np.load(features_path)["X"]
    meta = pd.read_csv(str(features_path).replace(".npz", "_meta.csv"))
    stability = json.loads(Path(stability_path).read_text())
    labels = np.asarray(stability["canonical_labels"])
    threshold = min_mean_recovery if min_mean_recovery is not None \
        else stability.get("min_mean_recovery_threshold", 0.5)
    stable = mr.stable_cluster_ids(stability, min_mean_recovery=threshold)
    if cluster_id not in stable:
        print(f"[project_and_fit_manifold] WARNING: cluster {cluster_id} is not in the "
              f"stable set {stable} — proceeding anyway since it was explicitly requested, "
              "but treat this fit with extra caution.", flush=True)
    neuron_idx = np.where(labels == cluster_id)[0]
    if len(neuron_idx) == 0:
        raise SystemExit(f"cluster {cluster_id} has no member neurons in {stability_path}")
    points = X[:, neuron_idx]
    return points, meta, neuron_idx


def _protein_targets(meta, eval_dir, split, property_key):
    from glp_plm.data import swissprot_labels as sl
    spans = sl.protein_spans(Path(eval_dir), split)
    seq_of = dict(zip(spans["accession"], spans["sequence"]))
    prop = sp.get_property(property_key)
    return np.array([prop.score(seq_of.get(acc, "")) for acc in meta["protein_id"]])


def _residue_class_rows(meta, eval_dir, layer, split, concept_cols):
    """For --unit residue rows: global row index + which of `concept_cols` is
    exactly-positive there (None if zero or more-than-one are positive)."""
    from glp_plm.data import swissprot_labels as sl
    processed = Path(eval_dir)
    _, labels_df, _ = sl.load_split(processed, split, layer)
    spans = sl.protein_spans(processed, split)
    span_by_acc = {r.accession: int(r.start) for r in spans.itertuples()}
    global_rows = np.array([span_by_acc[acc] + int(ri)
                             for acc, ri in zip(meta["protein_id"], meta["residue_index"])])
    Y = labels_df[concept_cols].to_numpy()[global_rows]
    n_pos = Y.sum(axis=1)
    assigned = np.full(len(meta), -1)
    exactly_one = n_pos == 1
    assigned[exactly_one] = Y[exactly_one].argmax(axis=1)
    return assigned  # -1 = excluded, else index into concept_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="manifold_regions_<tag>.npz (fit split)")
    ap.add_argument("--stability", required=True, help="manifold_stability_<cfg_tag>.json")
    ap.add_argument("--cluster-id", type=int, required=True)
    ap.add_argument("--min-mean-recovery", type=float)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])

    ap.add_argument("--shape", choices=["auto", "curve", "loop", "simplex", "hierarchy"], default="auto")
    ap.add_argument("--target-property", choices=sorted(sp.PROPERTIES))
    ap.add_argument("--periodic", action="store_true")
    ap.add_argument("--target-concepts", help="comma-separated class concept columns (simplex)")
    ap.add_argument("--parent-concept")
    ap.add_argument("--child-concepts", help="comma-separated child concept columns (hierarchy)")

    ap.add_argument("--heldout-features", help="disjoint-split extraction npz, same (arm, u, "
                     "block, unit) config, for held-out validation (curve/loop only)")

    ap.add_argument("--path-plausibility", action="store_true",
                     help="also run GLP's diffusion-loss path-plausibility check (curve/loop only)")
    ap.add_argument("--config", help="required with --path-plausibility (GLP model config)")
    ap.add_argument("--ckpt")
    ap.add_argument("--scaler")
    ap.add_argument("--n-interp", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=4)

    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    if args.parent_concept:
        shape = "hierarchy"
    elif args.target_concepts:
        shape = "simplex"
    elif args.periodic:
        shape = "loop"
    else:
        shape = "curve"
    if args.shape != "auto" and args.shape != shape:
        print(f"[project_and_fit_manifold] --shape {args.shape} given but target args imply "
              f"{shape} — using {shape} (the target args, not the label, decide behavior)", flush=True)

    points, meta, neuron_idx = _load_points(args.features, args.stability, args.cluster_id,
                                             args.min_mean_recovery)
    unit = "residue" if "residue_index" in meta.columns else "protein"
    print(f"[project_and_fit_manifold] shape={shape} unit={unit} points={points.shape} "
          f"({len(neuron_idx)} neurons)", flush=True)

    result = {"features": args.features, "stability": args.stability, "cluster_id": args.cluster_id,
              "n_neurons": int(len(neuron_idx)), "shape": shape, "unit": unit,
              "n_points": int(points.shape[0])}

    ordered_protein_ids = None  # filled for curve/loop, used by --path-plausibility

    if shape in ("curve", "loop"):
        if unit != "protein":
            raise SystemExit(f"--shape {shape} needs --unit protein extractions "
                              "(continuous properties are computed per-protein)")
        t = _protein_targets(meta, args.eval_dir, args.split, args.target_property) \
            if args.target_property else None

        if shape == "curve":
            if t is None:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=1, random_state=0).fit(points)
                t = pca.transform(points)[:, 0]
                result["coordinate"] = "unsupervised_pc1"
                result["tracks"] = {
                    key: float(np.corrcoef(t, _protein_targets(meta, args.eval_dir, args.split, key))[0, 1])
                    for key in sp.PROPERTIES
                }
            else:
                result["coordinate"] = f"supervised_{args.target_property}"
            order = np.argsort(t)
            fit = ms.fit_open_curve(points, t)
            result["fit_knots"] = len(fit["knot_t"])
            if args.heldout_features and t is not None:
                Xh = np.load(args.heldout_features)["X"][:, neuron_idx]
                metah = pd.read_csv(str(args.heldout_features).replace(".npz", "_meta.csv"))
                th = _protein_targets(metah, args.eval_dir, args.split, args.target_property)
                result["held_out_validation"] = ms.held_out_reconstruction_error(points, t, Xh, th)
            elif args.heldout_features:
                print("[project_and_fit_manifold] skipping held-out check for the unsupervised "
                      "coordinate — see docstring: its own-tracks correlations serve that role.",
                      flush=True)
        else:  # loop
            cfit = ms.fit_circular_coords(points)
            wrap = ms.wraparound_test(points, cfit["theta"])
            result["explained_variance_ratio"] = cfit["explained_variance_ratio"]
            result["wraparound"] = wrap
            order = np.argsort(cfit["theta"])
            if args.target_property:
                result["tracks_target"] = {
                    "property": args.target_property,
                    "corr_cos": float(np.corrcoef(np.cos(cfit["theta"]), t)[0, 1]),
                    "corr_sin": float(np.corrcoef(np.sin(cfit["theta"]), t)[0, 1]),
                }
            if args.heldout_features:
                Xh = np.load(args.heldout_features)["X"][:, neuron_idx]
                theta_h = ms.project_circular(cfit, Xh)
                result["held_out_wraparound"] = ms.wraparound_test(Xh, theta_h)

        ordered_protein_ids = meta["protein_id"].to_numpy()[order]

    elif shape == "simplex":
        if unit != "residue":
            raise SystemExit("--shape simplex needs --unit residue extractions")
        concepts = [c.strip() for c in args.target_concepts.split(",")]
        assigned = _residue_class_rows(meta, args.eval_dir, args.layer, args.split, concepts)
        centroids = np.stack([points[assigned == i].mean(axis=0) for i in range(len(concepts))])
        sizes = {concepts[i]: int((assigned == i).sum()) for i in range(len(concepts))}
        print(f"[project_and_fit_manifold] class sizes: {sizes}", flush=True)
        result["concepts"] = concepts
        result["class_sizes"] = sizes
        result["n_excluded_ambiguous"] = int((assigned == -1).sum())
        result["simplex_fit"] = ms.simplex_fit_score(centroids)

    else:  # hierarchy
        if unit != "residue":
            raise SystemExit("--shape hierarchy needs --unit residue extractions")
        children = [c.strip() for c in args.child_concepts.split(",")]
        all_concepts = [args.parent_concept] + children
        assigned_parent = _residue_class_rows(meta, args.eval_dir, args.layer, args.split,
                                               [args.parent_concept])
        parent_mean = points[assigned_parent == 0].mean(axis=0)
        child_means = []
        for c in children:
            a = _residue_class_rows(meta, args.eval_dir, args.layer, args.split, [c])
            child_means.append(points[a == 0].mean(axis=0))
        result["parent_concept"] = args.parent_concept
        result["child_concepts"] = children
        result["hierarchy_fit"] = ms.hierarchical_orthogonality_test(parent_mean, np.stack(child_means))
        print("[project_and_fit_manifold] NOTE: held-out reproduction for simplex/hierarchy "
              "isn't automated here — rerun against the held-out split's own extraction with "
              "the same --target-concepts/--parent-concept/--child-concepts and compare by hand.",
              flush=True)

    if args.path_plausibility:
        if shape not in ("curve", "loop"):
            print("[project_and_fit_manifold] --path-plausibility only applies to curve/loop "
                  "shapes (no natural path for simplex/hierarchy) — skipping.", flush=True)
        else:
            if not (args.config and args.ckpt):
                raise SystemExit("--path-plausibility needs --config and --ckpt")
            from glp_plm.config import load_config
            from glp_plm.data import swissprot_labels as sl
            from glp_plm.diffusion.scaler import Scaler
            from glp_plm.model import GLPDenoiser
            from glp_plm.utils import get_device

            cfg = load_config(args.config)
            device = get_device(cfg.device)
            scaler = Scaler.load(args.scaler) if args.scaler else Scaler.load(
                Path(args.ckpt).parent / "rep_statistics.pt")
            scaler = scaler.to(device)
            model = GLPDenoiser(cfg.model).to(device).eval()
            model.load_state_dict(torch.load(args.ckpt, map_location=device))

            processed = Path(args.eval_dir)
            A, _, _ = sl.load_split(processed, args.split, args.layer)
            spans = sl.protein_spans(processed, args.split)
            span_by_acc = {r.accession: (int(r.start), int(r.end)) for r in spans.itertuples()}
            ordered_raw = torch.stack([
                A[span_by_acc[acc][0]:span_by_acc[acc][1]].float().mean(dim=0)
                for acc in ordered_protein_ids
            ])
            print(f"[project_and_fit_manifold] running path-plausibility over "
                  f"{len(ordered_protein_ids)} ordered real proteins...", flush=True)
            result["path_plausibility"] = mr.path_plausibility(
                model, scaler, ordered_raw, n_interp=args.n_interp, n_repeats=args.n_repeats,
                device=device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_tag = Path(args.stability).stem.replace("manifold_stability_", "")
    target_tag = args.target_property or args.target_concepts or args.parent_concept or "unsupervised"
    out_path = out_dir / f"manifold_subspace_fit_{cfg_tag}_c{args.cluster_id}_{shape}_{target_tag}.json"
    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"[project_and_fit_manifold] wrote {out_path}")


if __name__ == "__main__":
    main()
