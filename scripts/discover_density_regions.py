#!/usr/bin/env python
"""Manifold Region Discovery Step 0 — density-driven discovery (unsupervised,
GLP-native). Independent of Step 2's neuron co-activation graph: proposes candidate
regions directly from GLP's own density estimate (diffusion loss) instead of a
co-activation criterion — the one signal InterPLM's SAE and the raw-h baseline
cannot provide at all, since neither has a density estimate. Candidates from here
still need Step 3/3b's validation before being interpreted; this script only
proposes them.

Three modes (`--mode`):
  ridges    Density ridges/modes with NO co-activation criterion proposing them in
            advance: score real rows' diffusion loss (needs the matching `rawh`
            extraction, row-aligned to `--features` by protein_id[+residue_index]),
            keep the lowest-loss fraction (`--low-loss-quantile`), and HDBSCAN-
            cluster that typical-band subset directly in the ambient meta-neuron
            space `--features` provides
            (glp_plm.eval.manifold_regions.density_ridge_clusters).
  boundary  Boundary-of-typicality scoring: report every row's (or every synthetic
            sample's) diffusion loss and flag the intermediate band
            (glp_plm.eval.manifold_regions.boundary_of_typicality_mask) — neither
            trivially typical (very low loss) nor off-manifold junk (very high loss;
            PLAN §11 Part 0 showed loss rises monotonically with distance from the
            manifold, so "novel" and "unrealistic" are opposite ends, not the same
            end). `--n-synthetic` switches to sampling directly from GLP
            (`sampler.sample`, t_start=1, from pure noise) with NO real data at all;
            otherwise uses `--features`'s matching `--rawh-features`. `--cluster-band`
            additionally HDBSCANs the flagged band directly (same spirit as `ridges`,
            different selection rule).
  topology  Persistent homology (H0/H1) under the loss-barrier metric
            (glp_plm.eval.manifold_regions.loss_barrier_distance +
            topological_signature) vs. a plain-Euclidean null, over a random
            `--max-points` SUBSAMPLE of real rows (quadratic in point count — this is
            deliberately not a full-extraction analysis).

Needs the GLP model + scaler for all three modes (diffusion loss is GLP's own
quantity; `--mode boundary --n-synthetic` needs the model for generation too, not
just scoring).
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch

from glp_plm.config import load_config
from glp_plm.diffusion import flow_matching as fm
from glp_plm.diffusion import sampler as smp
from glp_plm.diffusion.scaler import Scaler
from glp_plm.eval import manifold_regions as mr
from glp_plm.experiments import RunLogger
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device


def _int_or_none(s):
    return None if s is None or str(s).lower() == "none" else int(s)


def _load_model(config: str, ckpt: str, scaler_path, device: str):
    cfg = load_config(config)
    scaler = Scaler.load(scaler_path or Path(ckpt).parent / "rep_statistics.pt").to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return cfg, model, scaler


def _row_key(df: pd.DataFrame) -> np.ndarray:
    key = df["protein_id"].astype(str)
    if "residue_index" in df.columns:
        key = key + "_" + df["residue_index"].astype(str)
    return key.to_numpy()


def _align(features_path: str, rawh_path: str):
    """Row-align a meta-neuron features npz to a matching rawh extraction's raw
    activations, by protein_id[+residue_index] — same convention as
    compare_manifold_methods.py's `_load_arm`."""
    X = np.load(features_path)["X"]
    meta = pd.read_csv(str(features_path).replace(".npz", "_meta.csv"))
    A = np.load(rawh_path)["X"]
    meta_raw = pd.read_csv(str(rawh_path).replace(".npz", "_meta.csv"))

    k1, k2 = _row_key(meta), _row_key(meta_raw)
    common = np.intersect1d(k1, k2)
    if len(common) == 0:
        raise SystemExit("[discover_density_regions] no common rows between --features and "
                          "--rawh-features (check protein_id/residue_index alignment)")
    idx1 = {k: i for i, k in enumerate(k1)}
    idx2 = {k: i for i, k in enumerate(k2)}
    rows1 = np.array([idx1[k] for k in common])
    rows2 = np.array([idx2[k] for k in common])
    return X[rows1], A[rows2], meta.iloc[rows1].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ridges", "boundary", "topology"], required=True)
    ap.add_argument("--features", help="manifold_regions_<tag>.npz (meta-neuron space to search in)")
    ap.add_argument("--rawh-features", help="matching manifold_regions_rawh_*.npz (raw acts, for "
                     "diffusion loss) — required for ridges/topology and for boundary on real data")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler")
    ap.add_argument("--n-repeats", type=int, default=4, help="per_sample_loss (t, eps) repeat-averages")
    ap.add_argument("--seed", type=int, default=0)

    # ridges
    ap.add_argument("--min-cluster-size", type=int, default=5)
    ap.add_argument("--min-samples")
    ap.add_argument("--low-loss-quantile", type=float, default=0.5)
    ap.add_argument("--metric", default="euclidean")

    # boundary
    ap.add_argument("--low-q", type=float, default=0.4)
    ap.add_argument("--high-q", type=float, default=0.9)
    ap.add_argument("--n-synthetic", type=int, help="sample this many activations from GLP instead "
                     "of using real data (no --features/--rawh-features needed)")
    ap.add_argument("--u", type=float, default=0.9, help="(--n-synthetic only) schedule fraction for "
                     "the meta-neuron bank read off each synthetic sample")
    ap.add_argument("--block", type=int, help="(--n-synthetic only, or with --cluster-band) GLP "
                     "block for the meta-neuron bank read off each synthetic sample")
    ap.add_argument("--num-steps", type=int, default=20, help="(--n-synthetic only) sampler steps")
    ap.add_argument("--cluster-band", action="store_true",
                     help="also HDBSCAN the flagged intermediate-band subset directly")

    # topology
    ap.add_argument("--max-points", type=int, default=100)
    ap.add_argument("--n-interp", type=int, default=3)

    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cfg, model, scaler = _load_model(args.config, args.ckpt, args.scaler, "cpu")
    device = get_device(cfg.device)
    model, scaler = model.to(device), scaler.to(device)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    run = RunLogger(Path(args.out_dir))
    out_dir = run.metrics_dir

    if args.mode == "ridges":
        if not (args.features and args.rawh_features):
            raise SystemExit("--mode ridges needs --features and --rawh-features")
        X, raw, meta = _align(args.features, args.rawh_features)
        print(f"[discover_density_regions] ridges: {X.shape[0]} aligned rows, "
              f"scoring diffusion loss...", flush=True)
        losses = fm.per_sample_loss(model, scaler, torch.from_numpy(raw), n_repeats=args.n_repeats,
                                     device=device, generator=gen).numpy()
        ms = _int_or_none(args.min_samples)
        result = mr.density_ridge_clusters(X, losses, args.min_cluster_size, ms,
                                            low_loss_quantile=args.low_loss_quantile,
                                            metric=args.metric)
        print(f"[discover_density_regions] {result['n_clusters']} density-ridge clusters in the "
              f"typical band ({result['n_typical']}/{result['n_total']} rows, "
              f"loss<={result['loss_threshold']:.4f})", flush=True)
        tag = Path(args.features).stem.replace("manifold_regions_", "")
        out_path = out_dir / f"manifold_density_ridges_{tag}.json"
        out_path.write_text(json.dumps({
            "features": args.features, "rawh_features": args.rawh_features,
            "min_cluster_size": args.min_cluster_size, "min_samples": ms,
            "low_loss_quantile": args.low_loss_quantile,
            "protein_ids": meta["protein_id"].tolist(), **result}, indent=2))
        print(f"[discover_density_regions] wrote {out_path}")

    elif args.mode == "boundary":
        if args.n_synthetic:
            print(f"[discover_density_regions] boundary: sampling {args.n_synthetic} synthetic "
                  "activations from GLP (no real data)...", flush=True)
            z_start = torch.randn(args.n_synthetic, model.cfg.activation_dim, device=device,
                                   generator=gen)
            z0 = smp.sample(model, z_start, num_steps=args.num_steps, t_start=1.0)
            raw = scaler.destandardize(z0)
            losses = fm.per_sample_loss(model, scaler, raw, n_repeats=args.n_repeats,
                                         device=device, generator=gen).numpy()
            X = mr.average_meta_neuron_bank(model, z0, args.u, args.block, n_noise=1,
                                             seed=args.seed, device=device).cpu().numpy() \
                if args.block is not None else None
            protein_ids = [f"synthetic_{i}" for i in range(args.n_synthetic)]
            source = "synthetic"
        else:
            if not args.rawh_features:
                raise SystemExit("--mode boundary needs --rawh-features (or --n-synthetic)")
            if args.features:
                X, raw, meta = _align(args.features, args.rawh_features)
                protein_ids = meta["protein_id"].tolist()
            else:
                X = None
                raw = np.load(args.rawh_features)["X"]
                meta = pd.read_csv(str(args.rawh_features).replace(".npz", "_meta.csv"))
                protein_ids = meta["protein_id"].tolist()
                raw = torch.from_numpy(raw)
            print(f"[discover_density_regions] boundary: {len(protein_ids)} real rows, "
                  "scoring diffusion loss...", flush=True)
            losses = fm.per_sample_loss(model, scaler, torch.as_tensor(raw), n_repeats=args.n_repeats,
                                         device=device, generator=gen).numpy()
            source = "real"

        band = mr.boundary_of_typicality_mask(losses, args.low_q, args.high_q)
        print(f"[discover_density_regions] boundary band ({args.low_q}-{args.high_q} quantile): "
              f"{int(band.sum())}/{len(losses)} rows", flush=True)

        result = {"source": source, "n_total": int(len(losses)), "low_q": args.low_q,
                  "high_q": args.high_q, "n_in_band": int(band.sum()),
                  "loss_min": float(losses.min()), "loss_max": float(losses.max()),
                  "loss_median": float(np.median(losses)),
                  "losses": losses.tolist(), "in_band": band.tolist(),
                  "protein_ids": protein_ids}

        if args.cluster_band:
            if X is None:
                raise SystemExit("--cluster-band needs --features (real) or --block (synthetic)")
            ms = _int_or_none(args.min_samples)
            if band.sum() >= max(args.min_cluster_size, 2):
                band_res = mr.run_hdbscan(X[band], args.min_cluster_size, ms, metric=args.metric)
                print(f"[discover_density_regions] {band_res.n_clusters} clusters within the "
                      f"boundary band, noise={band_res.noise_fraction:.3f}", flush=True)
                result["band_clustering"] = band_res.to_summary()
            else:
                print("[discover_density_regions] boundary band too small to cluster", flush=True)

        tag = source if source == "synthetic" else Path(args.rawh_features).stem.replace(
            "manifold_regions_", "")
        out_path = out_dir / f"manifold_boundary_typicality_{tag}.json"
        out_path.write_text(json.dumps(result, indent=2))
        print(f"[discover_density_regions] wrote {out_path}")

    else:  # topology
        if not (args.features and args.rawh_features):
            raise SystemExit("--mode topology needs --features and --rawh-features")
        X, raw, meta = _align(args.features, args.rawh_features)
        rng = np.random.default_rng(args.seed)
        n = min(args.max_points, X.shape[0])
        idx = rng.choice(X.shape[0], size=n, replace=False)
        Xs = X[idx]
        raws = torch.from_numpy(raw[idx])
        print(f"[discover_density_regions] topology: {n} subsampled points, building the "
              f"loss-barrier distance matrix ({n * (n - 1) // 2} pairs, {args.n_interp} interior "
              "points each)...", flush=True)
        D = mr.loss_barrier_distance(model, scaler, raws, n_interp=args.n_interp,
                                      n_repeats=args.n_repeats, device=device, generator=gen)
        result = mr.topological_signature(Xs, D)
        h1_loss = result["loss_metric"]["summary"][1] if len(result["loss_metric"]["summary"]) > 1 \
            else None
        h1_null = result["euclidean_null"]["summary"][1] \
            if len(result["euclidean_null"]["summary"]) > 1 else None
        if h1_loss and h1_null:
            print(f"[discover_density_regions] H1 max persistence: loss-metric="
                  f"{h1_loss['max_persistence']:.4f} vs euclidean-null={h1_null['max_persistence']:.4f}",
                  flush=True)
        tag = Path(args.features).stem.replace("manifold_regions_", "")
        out_path = out_dir / f"manifold_topology_{tag}.json"
        out_path.write_text(json.dumps({
            "features": args.features, "rawh_features": args.rawh_features,
            "n_points": n, "n_interp": args.n_interp,
            "protein_ids": meta["protein_id"].iloc[idx].tolist(), **result}, indent=2))
        print(f"[discover_density_regions] wrote {out_path}")


if __name__ == "__main__":
    main()
