#!/usr/bin/env python
"""Step 1 of the §72 follow-up: do two replicates of the score pick the SAME positions?

§72 measured replicate agreement as Spearman rho over all L residues. `off_manifold` does
not use all L: it masks the T **highest-loss** ones. A score can rank acceptably overall
and still have an unstable tail -- the loss is most compressed exactly there -- so the
global rho does not license anything about the selected set. This computes the set-level
version, on the tail the rule actually selects, at the k the rule actually operates at
(T=4 of L~134 is ~3%, and the budget sweep runs T in {1, 2.5, 5, 10}%).

Three things it is careful about, each of which would inflate the answer:

  * the HIGH-loss tail, which is what `--mask-selection off_manifold` masks
    (`run_steering.py:790`, `keys = -dens`), not whichever end a sort happens to start at;
  * overlap computed WITHIN each protein, then averaged across proteins -- pooling all
    residues would let both replicates agree that protein A scores above protein B, which
    is information the rule never uses, since selection is within-protein;
  * normalised as (observed - chance) / (1 - chance) with chance = T/L, so k's are
    comparable (raw overlap rises with k for free).

It also computes the SET-level version of §72's estimator-agreement guard: the +0.938 rho
between the two estimators' 160-draw means says they RANK alike; a selection rule needs
them to CHOOSE alike, which is the same computation at the same k grid.

Scope: reliability only -- whether the rule's choice is reproducible, not whether it is
good. §28/§49 measure the latter.

Usage (GPU, ~1 min):
  python scripts/adhoc_selector_topk_overlap.py --config ... --ckpt ... --scaler ... \
      --contrast ... --host 8m --csv docs/data/topk_overlap_reliability.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data.activation_extractor import ActivationExtractor  # noqa: E402
from glp_plm.diffusion import flow_matching as fm  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402
from adhoc_selector_snr import draw_losses  # noqa: E402  (one definition per thing)

K_GRID = [1.0, 2.5, 5.0, 10.0, 20.0]
ESTIMATORS = ["per_position_t", "shared_t"]


def top_set(score: np.ndarray, T: int) -> set:
    """The T positions `off_manifold` would mask: the HIGHEST loss (least typical)."""
    return set(np.argsort(-score)[:T].tolist())


def overlap_for(reps: np.ndarray, T: int) -> float:
    """Mean |A n B| / T over disjoint replicate pairs, within ONE protein."""
    K = reps.shape[0]
    vals = [len(top_set(reps[a], T) & top_set(reps[a + 1], T)) / T
            for a in range(0, K - 1, 2)]
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--host", required=True, help="label for the CSV, e.g. 8m / 650m")
    ap.add_argument("--n-seqs", type=int, default=20)
    ap.add_argument("--n-draws", type=int, default=160)
    ap.add_argument("--n-repeats", type=int, default=4, help="production replicate size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default="docs/data/topk_overlap_reliability.csv")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    extractor = ActivationExtractor(model_name=cfg.data.model_name, layer=cfg.data.layer,
                                    device=device)

    gd = json.loads(Path(args.contrast).read_text())
    pool = list(gd["heldout"]) + list(gd.get("heldout_high") or [])
    # Same draw as adhoc_selector_snr.py at the same --seed, so this is the SAME 20
    # proteins §72 reports on.
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(pool))[:args.n_seqs]
    seqs = [pool[i] for i in idx]

    print(f"[topk] host={args.host} device={device} n_seqs={len(seqs)} "
          f"n_draws={args.n_draws} R={args.n_repeats} k={K_GRID}", flush=True)

    # per_protein[estimator][k] -> list of overlaps; cross[k] -> estimator-agreement
    per_protein = {e: {k: [] for k in K_GRID} for e in ESTIMATORS}
    cross = {k: [] for k in K_GRID}
    chances = {k: [] for k in K_GRID}
    lengths = []

    for n, rec in enumerate(seqs):
        seq = rec["sequence"] if isinstance(rec, dict) else rec
        acts = torch.from_numpy(extractor.extract_single(seq)).float().to(device)
        z0 = scaler.standardize(acts)
        L = z0.shape[0]
        lengths.append(L)

        reps_by_est, mean_by_est = {}, {}
        for est in ESTIMATORS:
            g = torch.Generator(device=device)
            g.manual_seed(args.seed * 1000 + n * 2 + int(est == "shared_t"))
            draws = draw_losses(model, z0, args.n_draws, est == "shared_t", g)
            K = args.n_draws // args.n_repeats
            reps_by_est[est] = (draws[:K * args.n_repeats]
                               .reshape(K, args.n_repeats, L).mean(axis=1))
            mean_by_est[est] = draws.mean(axis=0)

        for k in K_GRID:
            T = max(1, int(round(k / 100.0 * L)))
            chances[k].append(T / L)
            for est in ESTIMATORS:
                per_protein[est][k].append(overlap_for(reps_by_est[est], T))
            # set-level estimator guard: same residues, not merely similar ranks
            a = top_set(mean_by_est["per_position_t"], T)
            b = top_set(mean_by_est["shared_t"], T)
            cross[k].append(len(a & b) / T)

        print(f"  [{n + 1}/{len(seqs)}] L={L:3d} "
              + " ".join(f"k={k}%:" + "/".join(f"{per_protein[e][k][-1]:.2f}"
                                               for e in ESTIMATORS)
                         for k in (2.5, 10.0)), flush=True)

    # ---- report + CSV -------------------------------------------------------------
    def norm(obs: float, ch: float) -> float:
        return (obs - ch) / (1.0 - ch)

    rows = []
    for est in ESTIMATORS + ["cross_estimator"]:
        for k in K_GRID:
            vals = np.array(cross[k] if est == "cross_estimator" else per_protein[est][k])
            ch = float(np.mean(chances[k]))
            # normalise per protein, then average: chance differs slightly by L
            nvals = np.array([norm(v, c) for v, c in zip(vals, chances[k])])
            rows.append({"host": args.host, "estimator": est, "k_pct": k,
                         "overlap": round(float(vals.mean()), 4),
                         "chance": round(ch, 4),
                         "normalized": round(float(nvals.mean()), 4),
                         "n_proteins": len(vals),
                         "sd_across_proteins": round(float(nvals.std(ddof=1)), 4)})

    print(f"\n==== top-k set overlap, within-protein, mean over {len(seqs)} proteins "
          f"(median L={int(np.median(lengths))}) ====")
    print(f"{'estimator':>16} {'k%':>5} {'T(median)':>9} {'overlap':>8} {'chance':>7} "
          f"{'normalized':>11} {'sd':>6}")
    for r in rows:
        T_med = int(round(r["k_pct"] / 100.0 * np.median(lengths)))
        print(f"{r['estimator']:>16} {r['k_pct']:5.1f} {max(1, T_med):9d} "
              f"{r['overlap']:8.3f} {r['chance']:7.3f} {r['normalized']:11.3f} "
              f"{r['sd_across_proteins']:6.3f}")

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["host", "estimator", "k_pct", "overlap", "chance", "normalized",
              "n_proteins", "sd_across_proteins"]
    existing = []
    if out.exists():
        with open(out) as fh:
            existing = [r for r in csv.DictReader(fh) if r["host"] != args.host]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in existing + rows:
            w.writerow({k: r[k] for k in fields})
    print(f"\n[topk] wrote {out}")


if __name__ == "__main__":
    main()
