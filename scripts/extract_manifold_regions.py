#!/usr/bin/env python
"""Manifold Region Discovery Step 1 (+ Step 2b's activation source) — extract
per-protein/residue features for the held-out Swiss-Prot eval split, from ONE of
three arms (`--source`):

  glp   (default) — GLP meta-neuron activations at ONE fixed GLP block and ONE fixed
        noise level `u` (never mixed into one matrix — run once per (block, u)),
        averaged over `--n-noise` independent noise draws (or one fixed-seed draw
        with `--n-noise 1`). See glp_plm.eval.manifold_regions.average_meta_neuron_bank.
  sae   — InterPLM SAE features for the SAME rows (Step 2b: parallel validation on
        SAE features, no InterPLM labels needed — only the released encoder weights,
        `load_sae_from_hf`, same call `regress_manifold_on_sae.py` already uses).
  rawh  — raw ESM-2 hidden-state activations, no transform at all (Step 3b's
        raw-`h` baseline arm; this npz doubles as the "real ambient activation"
        source project_and_fit_manifold.py's path-plausibility check needs, since
        it's the one arm that stores un-standardized, untransformed activations).

Output (under <out-dir>/metrics/): a compressed (n_rows, d) float32 matrix, a
row-metadata CSV (protein_id [+ residue_index for --unit residue]), and a manifest
JSON recording every choice made so a downstream clustering/bootstrap run can't
silently drift from what was actually extracted. Tags are source-prefixed
(`manifold_regions_glp_...` / `_sae_...` / `_rawh_...`) so all three arms coexist
under one run dir.

Never trains on eval proteins — this only READS the already-built, already-leakage-
checked Swiss-Prot eval store (`sl.load_split`); no new leakage surface here.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch

from glp_plm.config import load_config
from glp_plm.data import swissprot_labels as sl
from glp_plm.eval.manifold_regions import average_meta_neuron_bank
from glp_plm.experiments import RunLogger
from glp_plm.utils import get_device, resolve_config_data_dir, resolve_storage_dir, set_seed


def _sample_proteins(spans, max_n: int, seed: int):
    if len(spans) <= max_n:
        return spans.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(spans), max_n, replace=False))
    return spans.iloc[idx].reset_index(drop=True)


def tag_for(source: str, u, block, unit: str, n_noise: int) -> str:
    if source == "glp":
        return f"glp_u{u}_block{block}_{unit}_n{n_noise}"
    return f"{source}_{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--source", choices=["glp", "sae", "rawh"], default="glp",
                    help="glp: meta-neuron bank (default, Step 1). sae: InterPLM SAE "
                         "features (Step 2b). rawh: raw ESM hidden state, no transform "
                         "(Step 3b's raw-h baseline arm)")
    ap.add_argument("--eval-dir")
    ap.add_argument("--ckpt")
    ap.add_argument("--scaler")
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--u", type=float, help="required for --source glp: one schedule "
                    "fraction per run (spec: do NOT mix u levels)")
    ap.add_argument("--block", type=int, help="required for --source glp: single GLP "
                    "block index to extract (0-based) — sweep it across runs, don't concatenate")
    ap.add_argument("--unit", choices=["residue", "protein"], default="protein",
                    help="residue-level rows for discrete/domain concepts; "
                         "protein-level mean-pooled rows for continuous properties")
    ap.add_argument("--n-noise", type=int, default=8,
                    help="(--source glp only) noise draws averaged per row (1 = "
                         "fixed-seed single draw); spec: check sensitivity of N=1 vs N=8 first")
    ap.add_argument("--model-name", default="facebook/esm2_t6_8M_UR50D",
                    help="(--source sae only) picks which released SAE to load "
                         "(esm2-8m vs esm2-650m, matched on '8M' substring)")
    ap.add_argument("--seed", type=int, help="default: cfg.seed")
    ap.add_argument("--max-proteins", type=int, default=2000)
    ap.add_argument("--max-residues-per-protein", type=int,
                    help="(--unit residue) keep at most this many residues per protein, "
                         "sampled per protein from (seed, protein position) so every arm "
                         "extracted with the same seed/max-proteins keeps the SAME rows; "
                         "stops long proteins dominating residue-level statistics")
    ap.add_argument("--protein-batch-size", type=int, default=16)
    ap.add_argument("--n-shards", type=int, help="bound the eval split (debug)")
    ap.add_argument("--out-dir")
    args = ap.parse_args()

    if args.source == "glp" and (args.u is None or args.block is None):
        ap.error("--source glp requires --u and --block")

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    device = get_device(cfg.device)
    out = Path(cfg.output_dir)
    out_dir = Path(args.out_dir) if args.out_dir else out
    run = RunLogger(out_dir)
    ckpt_dir = resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False)

    if args.eval_dir:
        processed = Path(args.eval_dir)
    elif cfg.data.eval_dir:
        processed = resolve_config_data_dir(cfg.data.eval_dir)
    else:
        processed = resolve_storage_dir(out, "swissprot", "GLP_DATA_ROOT", symlink=False) / "processed"

    if args.source == "glp" and not (0 <= args.block < cfg.model.n_blocks):
        raise ValueError(f"--block {args.block} out of range for n_blocks={cfg.model.n_blocks}")

    A, _, _ = sl.load_split(processed, args.split, cfg.data.layer, n_shards=args.n_shards)
    spans_full = sl.protein_spans(processed, args.split, args.n_shards)
    assert int(spans_full["end"].iloc[-1]) == A.shape[0], "span/activation row mismatch"
    spans = _sample_proteins(spans_full, args.max_proteins, seed=seed)
    print(f"[manifold_regions] {len(spans)}/{len(spans_full)} {args.split} proteins, "
          f"source={args.source} unit={args.unit} seed={seed}", flush=True)

    model = scaler = sae = None
    if args.source == "glp":
        print(f"[manifold_regions] u={args.u} block={args.block} n_noise={args.n_noise}", flush=True)
        from glp_plm.diffusion.scaler import Scaler
        from glp_plm.model import GLPDenoiser
        scaler = Scaler.load(args.scaler or ckpt_dir / "rep_statistics.pt")
        model = GLPDenoiser(cfg.model).to(device).eval()
        model.load_state_dict(torch.load(args.ckpt or ckpt_dir / "glp_final.pt", map_location=device))
    elif args.source == "sae":
        from interplm.sae.inference import load_sae_from_hf
        plm = "esm2-8m" if "8M" in args.model_name else "esm2-650m"
        sae = load_sae_from_hf(plm, cfg.data.layer)
        print(f"[manifold_regions] loaded SAE {plm} layer {cfg.data.layer}", flush=True)

    rows_meta = []
    feats = []
    batch = args.protein_batch_size
    for i in range(0, len(spans), batch):
        chunk = spans.iloc[i:i + batch]
        pieces = [A[int(r.start):int(r.end)] for r in chunk.itertuples()]
        lens = [p.shape[0] for p in pieces]
        cat = torch.cat(pieces, dim=0)

        if args.source == "glp":
            z0 = scaler.standardize(cat.float())
            bank = average_meta_neuron_bank(model, z0, args.u, args.block, n_noise=args.n_noise,
                                             seed=seed, device=device)  # (sum(lens), d_mlp)
        elif args.source == "sae":
            from glp_plm.eval import baselines as bl
            bank = bl.sae_bank(sae, cat)  # (sum(lens), dict_size), RAW activation in
        else:  # rawh — no transform at all
            bank = cat.float()  # (sum(lens), d_model)

        off = 0
        for r, L in zip(chunk.itertuples(), lens):
            piece = bank[off:off + L]
            if args.unit == "protein":
                feats.append(piece.mean(dim=0).numpy())
                rows_meta.append({"protein_id": r.accession, "n_residues": L})
            else:
                keep = np.arange(L)
                cap = args.max_residues_per_protein
                if cap and L > cap:
                    prng = np.random.default_rng([seed, int(r.Index)])
                    keep = np.sort(prng.choice(L, cap, replace=False))
                feats.append(piece.numpy()[keep])
                for res_i in keep:
                    rows_meta.append({"protein_id": r.accession, "residue_index": int(res_i)})
            off += L
        del cat, bank
        print(f"[manifold_regions] {min(i + batch, len(spans))}/{len(spans)} proteins", flush=True)

    X = np.stack(feats).astype(np.float32) if args.unit == "protein" \
        else np.concatenate(feats, axis=0).astype(np.float32)
    meta_df = pd.DataFrame(rows_meta)
    assert len(meta_df) == X.shape[0], "row-metadata / feature-matrix length mismatch"

    tag = tag_for(args.source, args.u, args.block, args.unit, args.n_noise)
    if args.max_residues_per_protein and args.unit == "residue":
        tag += f"_p{len(spans)}_r{args.max_residues_per_protein}"
    npz_path = run.metrics_dir / f"manifold_regions_{tag}.npz"
    np.savez_compressed(npz_path, X=X)
    meta_path = run.metrics_dir / f"manifold_regions_{tag}_meta.csv"
    meta_df.to_csv(meta_path, index=False)

    manifest = {
        "tag": tag, "source": args.source, "u": args.u, "block": args.block, "unit": args.unit,
        "n_noise": args.n_noise, "seed": seed, "split": args.split,
        "max_residues_per_protein": args.max_residues_per_protein,
        "n_rows": int(X.shape[0]), "d": int(X.shape[1]), "n_proteins": len(spans),
        "n_proteins_total_in_split": len(spans_full), "eval_dir": str(processed),
        "ckpt": str(args.ckpt or ckpt_dir / "glp_final.pt") if args.source == "glp" else None,
        "model_name": args.model_name if args.source == "sae" else None,
        "layer": cfg.data.layer, "features_path": str(npz_path), "meta_path": str(meta_path),
    }
    manifest_path = run.metrics_dir / f"manifold_regions_{tag}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    run.log_summary(**{f"manifold_regions_{tag}": manifest})
    print(f"[manifold_regions] wrote {npz_path} {X.shape}, {meta_path}, {manifest_path}")


if __name__ == "__main__":
    main()
