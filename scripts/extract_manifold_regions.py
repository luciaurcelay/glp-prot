#!/usr/bin/env python
"""Manifold Region Discovery Step 1 — extract GLP meta-neuron activations for the
held-out Swiss-Prot eval split, at ONE fixed GLP block and ONE fixed noise level `u`
(run once per (block, u) you want to study — never mixed into one matrix).

For each protein (or residue, `--unit residue`) this averages `--n-noise` independent
noise draws (or uses one fixed-seed draw with `--n-noise 1`) before anything
downstream sees the activation — see glp_plm/eval/manifold_regions.py's
`average_meta_neuron_bank` docstring for exactly what "fixed seed" means here.

Output (under <out-dir>/metrics/): a compressed (n_rows, d_mlp) float32 matrix, a
row-metadata CSV (protein_id [+ residue_index for --unit residue]), and a manifest
JSON recording every choice made (u, block, unit, n_noise, seed) so a downstream
clustering/bootstrap run can't silently drift from what was actually extracted.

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
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device, resolve_config_data_dir, resolve_storage_dir, set_seed


def _sample_proteins(spans, max_n: int, seed: int):
    if len(spans) <= max_n:
        return spans.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(spans), max_n, replace=False))
    return spans.iloc[idx].reset_index(drop=True)


def tag_for(u: float, block: int, unit: str, n_noise: int) -> str:
    return f"u{u}_block{block}_{unit}_n{n_noise}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-dir")
    ap.add_argument("--ckpt")
    ap.add_argument("--scaler")
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--u", type=float, required=True,
                    help="one schedule fraction per run (spec: do NOT mix u levels)")
    ap.add_argument("--block", type=int, required=True,
                    help="single GLP block index to extract (0-based) — a fixed MLP "
                         "block per the spec; sweep it across runs, don't concatenate")
    ap.add_argument("--unit", choices=["residue", "protein"], default="protein",
                    help="residue-level rows for discrete/domain concepts; "
                         "protein-level mean-pooled rows for continuous properties")
    ap.add_argument("--n-noise", type=int, default=8,
                    help="noise draws averaged per row (1 = fixed-seed single draw); "
                         "spec: check sensitivity of N=1 vs N=8 on a small subset first")
    ap.add_argument("--seed", type=int, help="default: cfg.seed")
    ap.add_argument("--max-proteins", type=int, default=2000)
    ap.add_argument("--protein-batch-size", type=int, default=16)
    ap.add_argument("--n-shards", type=int, help="bound the eval split (debug)")
    ap.add_argument("--out-dir")
    args = ap.parse_args()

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

    if not (0 <= args.block < cfg.model.n_blocks):
        raise ValueError(f"--block {args.block} out of range for n_blocks={cfg.model.n_blocks}")

    A, _, _ = sl.load_split(processed, args.split, cfg.data.layer, n_shards=args.n_shards)
    spans_full = sl.protein_spans(processed, args.split, args.n_shards)
    assert int(spans_full["end"].iloc[-1]) == A.shape[0], "span/activation row mismatch"
    spans = _sample_proteins(spans_full, args.max_proteins, seed=seed)
    print(f"[manifold_regions] {len(spans)}/{len(spans_full)} {args.split} proteins, "
          f"u={args.u} block={args.block} unit={args.unit} n_noise={args.n_noise} seed={seed}",
          flush=True)

    from glp_plm.diffusion.scaler import Scaler
    scaler = Scaler.load(args.scaler or ckpt_dir / "rep_statistics.pt")
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt or ckpt_dir / "glp_final.pt", map_location=device))

    rows_meta = []
    feats = []
    batch = args.protein_batch_size
    for i in range(0, len(spans), batch):
        chunk = spans.iloc[i:i + batch]
        pieces = [A[int(r.start):int(r.end)] for r in chunk.itertuples()]
        lens = [p.shape[0] for p in pieces]
        cat = torch.cat(pieces, dim=0)
        z0 = scaler.standardize(cat.float())
        bank = average_meta_neuron_bank(model, z0, args.u, args.block, n_noise=args.n_noise,
                                         seed=seed, device=device)  # (sum(lens), d_mlp)
        off = 0
        for r, L in zip(chunk.itertuples(), lens):
            piece = bank[off:off + L]
            if args.unit == "protein":
                feats.append(piece.mean(dim=0).numpy())
                rows_meta.append({"protein_id": r.accession, "n_residues": L})
            else:
                feats.append(piece.numpy())
                for res_i in range(L):
                    rows_meta.append({"protein_id": r.accession, "residue_index": res_i})
            off += L
        del cat, z0, bank
        print(f"[manifold_regions] {min(i + batch, len(spans))}/{len(spans)} proteins", flush=True)

    X = np.stack(feats).astype(np.float32) if args.unit == "protein" \
        else np.concatenate(feats, axis=0).astype(np.float32)
    meta_df = pd.DataFrame(rows_meta)
    assert len(meta_df) == X.shape[0], "row-metadata / feature-matrix length mismatch"

    tag = tag_for(args.u, args.block, args.unit, args.n_noise)
    npz_path = run.metrics_dir / f"manifold_regions_{tag}.npz"
    np.savez_compressed(npz_path, X=X)
    meta_path = run.metrics_dir / f"manifold_regions_{tag}_meta.csv"
    meta_df.to_csv(meta_path, index=False)

    manifest = {
        "tag": tag, "u": args.u, "block": args.block, "unit": args.unit,
        "n_noise": args.n_noise, "seed": seed, "split": args.split,
        "n_rows": int(X.shape[0]), "d_mlp": int(X.shape[1]), "n_proteins": len(spans),
        "n_proteins_total_in_split": len(spans_full), "eval_dir": str(processed),
        "ckpt": str(args.ckpt or ckpt_dir / "glp_final.pt"), "features_path": str(npz_path),
        "meta_path": str(meta_path),
    }
    manifest_path = run.metrics_dir / f"manifold_regions_{tag}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    run.log_summary(**{f"manifold_regions_{tag}": manifest})
    print(f"[manifold_regions] wrote {npz_path} {X.shape}, {meta_path}, {manifest_path}")


if __name__ == "__main__":
    main()
