#!/usr/bin/env python
"""Manifold Region Discovery Step 4, method 1 (primary) — data prep for LLM
autointerp (Bills et al.-style) on every STABLE cluster from Step 3.

This script does NOT call an LLM API itself (MN5 compute nodes have no internet —
scripts/launchers/README.md — so an API-calling pipeline can't run inside the SLURM
job that has the activations/checkpoint loaded anyway). Instead it writes, per
stable cluster, the top-k activating examples (sequence context, not just IDs, per
the spec) as both a machine-readable JSON and a ready-to-read Markdown digest, plus
a filled-in prompt per cluster (glp_plm.eval.manifold_regions.AUTOINTERP_PROMPT_TEMPLATE).
Hand `manifold_autointerp_<cfg_tag>.md` to any LLM (including feeding it back into
this coding session) to actually produce the descriptions.

Swiss-Prot ground-truth annotations at each example position are included as a
SEPARATE `ground_truth_context` field, explicitly for post-hoc consistency checking
(spec Step 4.4's "confidence/consistency signal") — never shown as part of the
example the interpreter is asked to describe from, since that would hand it the
answer and defeat the point of blind interpretation. This is not InterPLM's own
feature labels (we don't have those, and don't need them here) — it's the underlying
Swiss-Prot annotation both InterPLM and GLP already consume.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from glp_plm.data import swissprot_labels as sl
from glp_plm.eval import manifold_regions as mr


def _protein_names(processed: Path, shard_ids) -> dict:
    out = {}
    for i in shard_ids:
        tsv = processed / f"shard_{i}" / "protein_data.tsv"
        if not tsv.exists():
            continue
        df = pd.read_csv(tsv, sep="\t")
        acc_col = next(c for c in df.columns if c.lower() in ("entry", "accession"))
        name_col = next((c for c in df.columns if c.lower() == "protein names"), None)
        if name_col is None:
            continue
        for acc, name in zip(df[acc_col], df[name_col]):
            out[acc] = name
    return out


def _window(seq: str, pos: int, half: int = 12) -> str:
    lo, hi = max(0, pos - half), min(len(seq), pos + half + 1)
    left = seq[lo:pos]
    center = seq[pos] if pos < len(seq) else ""
    right = seq[pos + 1:hi]
    return f"{left}[{center}]{right}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="manifold_regions_<tag>.npz")
    ap.add_argument("--stability", required=True, help="manifold_stability_<cfg_tag>.json (Step 3)")
    ap.add_argument("--eval-dir", required=True, help="…/swissprot/processed")
    ap.add_argument("--layer", type=int, required=True, help="hooked ESM layer (cfg.data.layer)")
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--k", type=int, default=20, help="top-k activating examples per cluster")
    ap.add_argument("--min-mean-recovery", type=float,
                    help="override the stability json's own threshold")
    ap.add_argument("--concepts", help="comma-separated Swiss-Prot concept columns to score "
                     "stable clusters against for the compact_capture/shattering/dilution "
                     "reporting frame (--unit residue only), or 'all' for every concept")
    ap.add_argument("--capture-auc-threshold", type=float, default=0.75)
    ap.add_argument("--capture-overlap-threshold", type=float, default=0.2)
    ap.add_argument("--capture-small-frac", type=float, default=0.1)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    X = np.load(args.features)["X"]
    meta = pd.read_csv(str(args.features).replace(".npz", "_meta.csv"))
    assert len(meta) == X.shape[0]
    stability = json.loads(Path(args.stability).read_text())
    labels = np.asarray(stability["canonical_labels"])  # one label per NEURON, not per row
    assert len(labels) == X.shape[1], "stability report doesn't match this feature matrix's neuron axis"
    threshold = args.min_mean_recovery if args.min_mean_recovery is not None \
        else stability.get("min_mean_recovery_threshold", 0.5)
    stable = mr.stable_cluster_ids(stability, min_mean_recovery=threshold)
    print(f"[prep_autointerp] {len(stable)} stable clusters (threshold={threshold}): {stable}")
    if not stable:
        print("[prep_autointerp] no stable clusters — nothing to interpret, stopping.")
        return

    processed = Path(args.eval_dir)
    unit = "residue" if "residue_index" in meta.columns else "protein"
    spans = sl.protein_spans(processed, args.split)
    seq_of = dict(zip(spans["accession"], spans["sequence"]))
    shard_ids = sorted(spans["shard"].unique())
    names = _protein_names(processed, shard_ids)

    labels_df = concept_names = span_by_acc = None
    if unit == "residue":
        _, labels_df, concept_names = sl.load_split(processed, args.split, args.layer)
        span_by_acc = {r.accession: (int(r.start), int(r.end))
                       for r in spans.itertuples()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_tag = Path(args.stability).stem.replace("manifold_stability_", "")
    md_lines = [f"# Manifold autointerp examples — {cfg_tag} ({len(stable)} stable clusters)\n"]
    all_clusters = {}
    neuron_idx_by_cluster = {}

    for c in stable:
        neuron_idx = np.where(labels == c)[0]
        neuron_idx_by_cluster[c] = neuron_idx
        idx, scores = mr.top_k_activating(X, neuron_idx, k=args.k)
        examples = []
        for row_i, score in zip(idx, scores):
            row = meta.iloc[int(row_i)]
            acc = row["protein_id"]
            seq = seq_of.get(acc, "")
            ex = {"protein_id": acc, "protein_name": names.get(acc, "unknown"),
                  "activation_score": float(score)}
            if unit == "residue":
                pos = int(row["residue_index"])
                ex["residue_index"] = pos
                ex["sequence_context"] = _window(seq, pos)
                if span_by_acc and acc in span_by_acc and labels_df is not None:
                    start, end = span_by_acc[acc]
                    global_row = start + pos
                    if global_row < end:
                        positive = [cn for cn in concept_names
                                    if labels_df[cn].iloc[global_row] > 0]
                        ex["ground_truth_context"] = positive
            else:
                ex["sequence"] = seq[:500] + ("..." if len(seq) > 500 else "")
            examples.append(ex)

        examples_block = "\n".join(
            f"{i + 1}. {e['protein_id']} ({e['protein_name']}), "
            f"score={e['activation_score']:.3f} — "
            + (f"residue {e.get('residue_index')}: {e.get('sequence_context')}"
               if unit == "residue" else e.get("sequence", ""))
            for i, e in enumerate(examples)
        )
        prompt = mr.AUTOINTERP_PROMPT_TEMPLATE.format(k=args.k, examples_block=examples_block)

        all_clusters[str(c)] = {"cluster_id": c, "n_neurons": int(len(neuron_idx)),
                                 "unit": unit, "examples": examples, "prompt": prompt}
        md_lines.append(f"\n## Cluster {c} (n={int((labels == c).sum())})\n")
        md_lines.append(examples_block)
        md_lines.append("")

    capture_patterns = {}
    if args.concepts:
        if unit != "residue":
            raise SystemExit("--concepts requires --unit residue (Swiss-Prot labels are per-residue)")
        from glp_plm.eval.probing_1d import fast_auc_matrix

        concepts = concept_names if args.concepts == "all" else \
            [c.strip() for c in args.concepts.split(",")]
        global_rows = np.array([span_by_acc[acc][0] + int(ri)
                                 for acc, ri in zip(meta["protein_id"], meta["residue_index"])])
        Y = labels_df[concepts].to_numpy()[global_rows].astype(np.float64)

        auc_by_cluster = {}
        for c in stable:
            full_scores = mr.subspace_score(X, neuron_idx_by_cluster[c])
            auc_by_cluster[c] = dict(zip(concepts, fast_auc_matrix(full_scores.reshape(-1, 1), Y)[:, 0]))

        for concept in concepts:
            cluster_scores = {c: {"auc": float(auc_by_cluster[c][concept]),
                                   "neuron_idx": set(neuron_idx_by_cluster[c].tolist())}
                               for c in stable}
            pattern = mr.classify_capture_pattern(
                cluster_scores, threshold=args.capture_auc_threshold,
                overlap_threshold=args.capture_overlap_threshold,
                small_frac=args.capture_small_frac, d_total=X.shape[1])
            best_c = max(stable, key=lambda c: cluster_scores[c]["auc"])
            capture_patterns[concept] = {
                "pattern": pattern, "best_cluster": int(best_c),
                "best_auc": cluster_scores[best_c]["auc"],
                "per_cluster_auc": {int(c): cluster_scores[c]["auc"] for c in stable},
            }
            print(f"[prep_autointerp] concept={concept}: pattern={pattern} "
                  f"best_cluster={best_c} best_auc={cluster_scores[best_c]['auc']:.3f}", flush=True)

    json_path = out_dir / f"manifold_autointerp_{cfg_tag}.json"
    json_path.write_text(json.dumps({"features": args.features, "stability": args.stability,
                                      "k": args.k, "unit": unit, "clusters": all_clusters,
                                      "capture_patterns": capture_patterns},
                                     indent=2))
    md_path = out_dir / f"manifold_autointerp_{cfg_tag}.md"
    md_path.write_text("\n".join(md_lines))
    print(f"[prep_autointerp] wrote {json_path}, {md_path}")


if __name__ == "__main__":
    main()
