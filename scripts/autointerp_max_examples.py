#!/usr/bin/env python
"""Maximally activating proteins per GLP meta-neuron — a port of Luo et al. §5.3 / Table 5.

What this is. Luo et al. inspect their meta-neurons by taking the ones 1-D probing has
already localized to a concept, then pulling the top-3 maximally activating documents
from a corpus and marking the top tokens, to eyeball whether the unit's activation
pattern is consistent with the concept it won. No LLM, no simulator, no correlation:
their Table 5 is an illustration, not a measurement, and so is this. It is also the
input any autointerp loop needs first, which is why it comes before one.

The protein port. Documents -> Swiss-Prot proteins; tokens -> residues. For each
(concept, best GLP meta-neuron) pair from the probing run, we report the top-N proteins
by that unit's maximum per-residue activation, and within each the top-k residues with
their 1-indexed sequence positions and amino-acid identities. Swiss-Prot's per-protein
annotation columns are carried along so the unit's hits can be read against what the
database says is there -- that is the InterPLM autointerp prompt's input, assembled.

Three things that differ from the LLM case and must not be silently papered over:

1. `u` is per-unit, not global. A meta-neuron includes the time factor
   (`glp_plm/eval/meta_neurons.py` header), so the unit that wins a concept at u=0.5
   is a different function from the same index read at u=0.9. The probing rows record
   which `u` found each unit and we read each one at its own; mixing them would report
   a unit nobody probed. Units are therefore grouped by `u` and the bank is built once
   per group.

2. Meta-neuron activations are STOCHASTIC. `meta_neuron_bank` noises the input once per
   call, so "the top protein for unit N" is a draw, not a fact. `--draws` averages the
   per-residue value over independent draws and we report the between-draw SD of each
   reported maximum, so a table whose ordering is noise is visible as such. Luo et al.
   have no analogue of this; their meta-neurons are read at a fixed noise draw too, but
   nothing downstream of their Table 5 depends on the ordering.

3. Meta-neurons are SIGNED. They are `SiLU(gate·time)·up_proj`, so unlike a ReLU SAE
   feature or a post-ReLU neuron they take both signs. We follow Luo et al. and rank
   on the RAW value -- "maximally activating" means the largest positive activation,
   with no per-unit orientation. Their released code's only sign handling is in the
   probe's unit prefilter (`glp/script_probe.py:73`, `torch.abs(X_train_diff)`), which
   is sign-agnostic about *which* unit wins and says nothing about how to read one; and
   the probe itself does not care either way (logistic regression absorbs the sign). A
   unit whose concept lives in its negative tail will therefore produce an
   uninformative table rather than a flipped one, so both corpus tails
   (`corpus_percentile_99_9`, `corpus_percentile_0_1`) are recorded per unit: if a
   table reads as noise, check whether the lower tail is the larger one.

Usage (needs a GPU -- 24 blocks at d_mlp 5120 over ~1.3M residues):
    python scripts/autointerp_max_examples.py \
      --config configs/esm650m_100m_4096_d24.yaml \
      --eval-dir /gpfs/scratch/.../esm650m_pilot_l18/swissprot/processed \
      --probing  $GLP_RUNS_ROOT/esm650m_100m_4096_d24/metrics/probing_partial_frozen110.jsonl \
      --n-shards 1 --draws 3 --out docs/autointerp/650m_frozen110
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402

import pandas as pd  # noqa: E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data import swissprot_labels as sl  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.eval.meta_neurons import meta_neuron_bank  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402

# Swiss-Prot columns worth showing beside a hit. Deliberately NOT the whole tsv: the
# sequence is reported separately (windowed) and the rest is provenance, not evidence.
META_COLS = ["Protein names", "Length", "EC number", "Active site", "Binding site",
             "Cofactor", "Disulfide bond", "Glycosylation", "Lipidation",
             "Modified residue", "Signal peptide", "Transit peptide", "Helix", "Turn",
             "Beta strand", "Coiled coil", "Domain [CC]", "Compositional bias",
             "Domain [FT]", "Motif", "Region", "Zinc finger"]


def best_glp_units(probing_jsonl: Path) -> pd.DataFrame:
    """One row per concept: the GLP meta-neuron that won it, and the `u` that found it.

    Selection is by `val_auc`, never `test_auc` -- the same rule the probe itself uses
    (`glp_plm/eval/probing_1d.py` step 3). Reading the winner off test here would make
    the reported test AUC a selected quantity.
    """
    rows = [json.loads(l) for l in probing_jsonl.read_text().splitlines() if l.strip()]
    glp = [r for r in rows if r["method"] == "glp"]
    if not glp:
        sys.exit(f"no method=glp rows in {probing_jsonl}")
    best: dict[str, dict] = {}
    for r in glp:
        c = r["concept"]
        if c not in best or r["val_auc"] > best[c]["val_auc"]:
            best[c] = r
    df = pd.DataFrame(best.values())
    if df["u"].isna().any():
        sys.exit("some probing rows have u=null -- cannot read a meta-neuron without "
                 "its probing timestep (see this file's docstring, point 1)")
    return df[["concept", "feature_index", "u", "val_auc", "test_auc"]]


def orientation(v: np.ndarray, y: np.ndarray) -> int:
    """+1 if the unit is higher on the concept's residues than elsewhere, else -1.

    The probe absorbs the sign, so it records none; this recovers it from the labels of
    the split being shown. One bit read off the eval split -- harmless for an
    illustration, and the raw-ranked table is kept beside it as the Luo-faithful one.
    """
    if y.all() or not y.any():
        return 1
    return 1 if v[y].mean() >= v[~y].mean() else -1


def top_proteins(v: np.ndarray, y: np.ndarray, spans: pd.DataFrame, meta: pd.DataFrame,
                 sd: np.ndarray, n_top: int, n_res_top: int, window: int) -> list[dict]:
    """Top-`n_top` proteins by max of `v`, each checked against the concept labels `y`.

    `carries_concept`: the protein has at least one labelled residue -- what "the top
    document is about the concept" means here. `peak_on_concept` / `top_residues_on_concept`
    ask the stricter residue-level version: does the unit fire ON the annotated residues.
    """
    pmax = np.array([v[s:e].max() for s, e in zip(spans.start, spans.end)])
    tops = []
    for pi in np.argsort(-pmax)[:n_top]:
        s, e = int(spans.start.iloc[pi]), int(spans.end.iloc[pi])
        seq = str(spans.sequence.iloc[pi])
        loc, yl = v[s:e], y[s:e]
        idx = np.argsort(-loc)[:min(n_res_top, len(loc))]
        peak = int(idx[0])
        half = window // 2
        w0, w1 = max(0, peak - half), min(len(seq), peak + half + 1)
        tops.append({
            "accession": str(meta["Entry"].iloc[pi]),
            "max_activation": float(loc[peak]),
            "max_activation_sd_across_draws": float(sd[s + peak]),
            "peak_position_1idx": peak + 1,
            "peak_residue": seq[peak] if peak < len(seq) else "?",
            "carries_concept": bool(yl.any()),
            "peak_on_concept": bool(yl[peak]),
            "top_residues_on_concept": int(yl[idx].sum()),
            "top_residues": [
                {"position_1idx": int(p) + 1,
                 "residue": seq[int(p)] if int(p) < len(seq) else "?",
                 "activation": float(loc[int(p)]),
                 "on_concept": bool(yl[int(p)])} for p in idx],
            "window": {"start_1idx": w0 + 1, "sequence": seq[w0:w1]},
            "metadata": {c: (None if c not in meta.columns or pd.isna(meta[c].iloc[pi])
                             else str(meta[c].iloc[pi])) for c in META_COLS},
        })
    return tops


def unit_columns(model, z0: torch.Tensor, units: np.ndarray, u: float, draws: int,
                 device: str, batch_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-residue activations of `units` at timestep `u`, averaged over `draws`.

    Returns (mean, sd) each (n_residues, n_units). The full bank is materialized one
    batch at a time and sliced immediately -- holding (N, n_blocks*d_mlp) for a whole
    shard would be ~600 GB.
    """
    cols = torch.as_tensor(units, dtype=torch.long)
    acc = np.zeros((z0.shape[0], len(units), draws), dtype=np.float32)
    for d in range(draws):
        gen = torch.Generator(device=device).manual_seed(seed + d)
        for i in range(0, z0.shape[0], batch_size):
            chunk = z0[i:i + batch_size]
            b = meta_neuron_bank(model, chunk, u, batch_size=batch_size,
                                 device=device, generator=gen)
            acc[i:i + chunk.shape[0], :, d] = b[:, cols].numpy()
        print(f"[maxex] u={u} draw {d + 1}/{draws} done", flush=True)
    return acc.mean(axis=2), acc.std(axis=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-dir", required=True, help=".../swissprot/processed")
    ap.add_argument("--probing", required=True, help="probing_partial*.jsonl with method=glp rows")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scaler", default=None)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--n-shards", type=int, default=1,
                    help="shards of the split to use as the corpus (1 ~ 1.3M residues, "
                         "comparable to Luo et al.'s 1M tokens)")
    ap.add_argument("--top-proteins", type=int, default=3, help="Luo et al. show top-3")
    ap.add_argument("--top-residues", type=int, default=8,
                    help="residues marked within each reported protein")
    ap.add_argument("--window", type=int, default=31,
                    help="sequence window centred on the peak residue, odd")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-units", type=int, default=0, help="0 = all (smoke-test knob)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=["glp", "sae"], default="glp",
                    help="sae = the InterPLM SAE feature that won each concept")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processed = Path(args.eval_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.arm == "sae":
        # lazy: autointerp_localization imports from this module at top level
        from autointerp_localization import best_sae_units, sae_unit_bank
        sel = best_sae_units(Path(args.probing), u_label=0.0)
    else:
        sel = best_glp_units(Path(args.probing))
    if args.max_units:
        sel = sel.sort_values("test_auc", ascending=False).head(args.max_units)
    print(f"[maxex] {len(sel)} concepts, {sel.feature_index.nunique()} unique units, "
          f"u values {sorted(sel.u.unique())}", flush=True)

    # ---- corpus: residue activations + the protein each residue belongs to ----------
    acts, labels_df, _ = sl.load_split(processed, args.split, cfg.data.layer,
                                       n_shards=args.n_shards, binarize=True)
    spans = sl.protein_spans(processed, args.split, args.n_shards)
    n_res = int(spans["end"].iloc[-1])
    acts = acts[:n_res]
    missing = sorted(set(sel.concept) - set(labels_df.columns))
    if missing:
        sys.exit(f"probing concepts with no label column: {missing[:5]}")
    labels_df = labels_df[sorted(set(sel.concept))].iloc[:n_res]
    print(f"[maxex] corpus: {len(spans)} proteins, {n_res} residues "
          f"({args.split}, {args.n_shards} shard(s))", flush=True)

    # Swiss-Prot metadata, in the SAME order protein_spans builds (shard, then tsv row),
    # so a positional join to `spans` is the alignment contract, not a guess.
    meta = pd.concat(
        [pd.read_csv(processed / f"shard_{i}" / "protein_data.tsv", sep="\t")
         for i in sl.split_shards(processed, args.split, args.n_shards)],
        ignore_index=True)
    assert len(meta) == len(spans), f"metadata/spans mismatch: {len(meta)} vs {len(spans)}"

    if args.arm == "sae":
        from interplm.sae.inference import load_sae_from_hf
        plm = "esm2-8m" if "8M" in cfg.data.model_name else "esm2-650m"
        sae = load_sae_from_hf(plm, cfg.data.layer).to(device).eval()
        z0 = acts          # the SAE reads RAW activations, as in probing
    else:
        ckpt_dir = Path(cfg.output_dir) / "checkpoints"
        if os.environ.get("GLP_RUNS_ROOT"):
            ckpt_dir = (Path(os.environ["GLP_RUNS_ROOT"]) / Path(cfg.output_dir).name
                        / "checkpoints")
        scaler = Scaler.load(args.scaler or ckpt_dir / "rep_statistics.pt")
        model = GLPDenoiser(cfg.model).to(device).eval()
        model.load_state_dict(torch.load(args.ckpt or ckpt_dir / "glp_final.pt",
                                         map_location=device))
        z0 = scaler.standardize(acts.float())
        del acts

    # ---- per-unit activations, one pass per distinct probing timestep ---------------
    records: list[dict] = []
    for u in sorted(sel.u.unique()):
        grp = sel[sel.u == u]
        units = np.array(sorted(grp.feature_index.unique()), dtype=np.int64)
        print(f"[maxex] u={u}: {len(units)} units, {len(grp)} concepts", flush=True)
        if args.arm == "sae":   # deterministic: no draws, sd is exactly zero
            mean = sae_unit_bank(sae, z0, units, device, args.batch_size).astype(np.float32)
            sd = np.zeros_like(mean)
        else:
            mean, sd = unit_columns(model, z0, units, float(u), args.draws, device,
                                    args.batch_size, args.seed)
        col_of = {int(v): j for j, v in enumerate(units)}

        for row in grp.itertuples():
            j = col_of[int(row.feature_index)]
            v = mean[:, j]
            y = labels_df[row.concept].to_numpy().astype(bool)
            sign = orientation(v, y)
            kw = dict(spans=spans, meta=meta, sd=sd[:, j], n_top=args.top_proteins,
                      n_res_top=args.top_residues, window=args.window)
            tops = top_proteins(v, y, **kw)                       # Luo-faithful: raw value
            tops_or = top_proteins(sign * v, y, **kw) if sign < 0 else tops
            base = float(np.mean([y[s:e].any() for s, e in zip(spans.start, spans.end)]))
            records.append({
                "concept": row.concept,
                "probe_val_auc": float(row.val_auc),
                "probe_test_auc": float(row.test_auc),
                "u": float(u),
                "unit_index": int(row.feature_index),
                "block": (None if args.arm == "sae"
                          else int(row.feature_index) // cfg.model.d_mlp),
                "neuron_in_block": (None if args.arm == "sae"
                                    else int(row.feature_index) % cfg.model.d_mlp),
                "corpus_percentile_99_9": float(np.percentile(v, 99.9)),
                "corpus_percentile_0_1": float(np.percentile(v, 0.1)),
                "corpus_median": float(np.median(v)),
                "orientation": sign,
                "protein_base_rate": base,
                "top_proteins": tops,
                "top_proteins_oriented": tops_or,
            })
        del mean, sd

    payload = {
        "config": args.config, "arm": args.arm, "split": args.split,
        "n_shards": args.n_shards,
        "n_proteins": int(len(spans)), "n_residues": n_res, "draws": args.draws,
        "seed": args.seed, "probing": args.probing,
        "note": ("Illustrative, as in Luo et al. Table 5 -- not a measurement. "
                 "Activations are signed and ranked on the raw value, as in Luo et "
                 "al. (`top_proteins`); `top_proteins_oriented` re-ranks negative-"
                 "orientation units on the negated value, the sign read off this "
                 "split's labels. See scripts/autointerp_max_examples.py docstring "
                 "point 3."),
        "units": records,
    }
    (out / "max_examples.json").write_text(json.dumps(payload, indent=1))

    # ---- markdown, Luo et al. Table 5 shape ----------------------------------------
    unit_kind = "SAE feature" if args.arm == "sae" else "GLP meta-neuron"
    lines = [f"# Maximally activating proteins per {unit_kind} ({args.split}, "
             f"{len(spans)} proteins, {n_res} residues, {args.draws} draws)", "",
             "Illustrative, as in Luo et al. Table 5. Marked residues are the top "
             f"{args.top_residues} by the unit's activation within that protein (`*` = "
             "labelled with the concept); the window is centred on the peak.", ""]

    def frac(key, field):
        xs = [t[field] for r in records for t in r[key]]
        return float(np.mean(xs)) if xs else float("nan")

    base = float(np.mean([r["protein_base_rate"] for r in records]))
    n_neg = sum(r["orientation"] < 0 for r in records)
    lines += ["## Summary", "",
              f"Over {len(records)} concepts x top-{args.top_proteins} proteins. "
              f"`carries` = the protein has >= 1 residue labelled with the unit's concept; "
              f"chance is the mean per-concept share of proteins that carry it "
              f"(**{base:.3f}**). {n_neg}/{len(records)} units are higher OFF the concept "
              "(negative orientation), so their raw-ranked table cannot show it.", "",
              "| ranking | carries concept | peak residue on concept |",
              "|---|---|---|",
              f"| raw (Luo et al.) | {frac('top_proteins', 'carries_concept'):.3f} | "
              f"{frac('top_proteins', 'peak_on_concept'):.3f} |",
              f"| oriented | {frac('top_proteins_oriented', 'carries_concept'):.3f} | "
              f"{frac('top_proteins_oriented', 'peak_on_concept'):.3f} |", ""]

    for r in sorted(records, key=lambda r: -r["probe_test_auc"]):
        lines += [f"## {r['concept']}", "",
                  f"- probe test AUC **{r['probe_test_auc']:.3f}** (val "
                  f"{r['probe_val_auc']:.3f}), u={r['u']}",
                  f"- unit {r['unit_index']} = block {r['block']}, neuron "
                  f"{r['neuron_in_block']}; corpus tails "
                  f"{r['corpus_percentile_0_1']:+.2f} / {r['corpus_median']:+.2f} / "
                  f"{r['corpus_percentile_99_9']:+.2f} (p0.1 / median / p99.9)",
                  f"- orientation {r['orientation']:+d}; {r['protein_base_rate']:.1%} of "
                  "proteins carry the concept", ""]
        shown = r["top_proteins_oriented"]
        if r["orientation"] < 0:
            lines += ["  (ranked on the NEGATED value; raw-ranked top: "
                      + ", ".join(f"{t['accession']} carries={'yes' if t['carries_concept'] else 'no'}"
                                  for t in r["top_proteins"]) + ")", ""]
        for t in shown:
            marks = " ".join(f"{d['residue']}{d['position_1idx']}{'*' if d['on_concept'] else ''}"
                             for d in t["top_residues"])
            lines += [f"  - **{t['accession']}** max {t['max_activation']:.3f} "
                      f"(±{t['max_activation_sd_across_draws']:.3f} across draws) "
                      f"at {t['peak_residue']}{t['peak_position_1idx']} — carries concept: "
                      f"**{'yes' if t['carries_concept'] else 'no'}**, "
                      f"{t['top_residues_on_concept']}/{len(t['top_residues'])} top residues on it",
                      f"    - top residues: {marks}",
                      f"    - window @{t['window']['start_1idx']}: "
                      f"`{t['window']['sequence']}`",
                      f"    - {t['metadata'].get('Protein names')}"]
        lines.append("")
    (out / "max_examples.md").write_text("\n".join(lines))
    print(f"[maxex] wrote {out / 'max_examples.json'} and {out / 'max_examples.md'}")


if __name__ == "__main__":
    main()
