#!/usr/bin/env python
"""Task 0: is the `off_manifold` site ranking reading the prior, or its own noise?

`--mask-selection off_manifold` ranks the L residues of a natural protein by
`per_sample_loss(h_p)` and masks the top T. That score is not a quantity, it is an
ESTIMATE: `--n-repeats` draws of (t, eps), four by default, and -- the part that matters
for a RANKING -- `sample_t` draws an independent t PER POSITION, so two residues are
compared at two different points of the flow. The loss' dependence on t is enormous next
to its dependence on which residue it is, so a ranking built this way can be mostly a
ranking of t draws.

That is measurable without any new modelling, and this measures it, on natural held-out
proteins (the ones Exp B starts from), with the production selector settings:

  * variance components -- within-position (re-estimate the SAME residue with a fresh
    draw) against between-position (the signal the rule wants to read). Reported as a
    reliability ICC = between / (between + within), i.e. the fraction of the variance in
    one production score that is residue and not dice.
  * the decision-relevant version -- Spearman between two independent replicates of the
    whole score vector, and the overlap of their top-T sets against the T^2/L a pair of
    uniform random draws would give. `off_manifold` only differs from `random` through
    that top-T set, so if two replicates disagree about it, the rule is partly `random`
    wearing the prior's name.
  * both of the above on a grid of --n-repeats, by grouping the same draws, which says
    how many repeats a target reliability costs instead of guessing.
  * the same thing again with ONE t shared across all positions of a protein (common
    random numbers across the ranking, exactly the trick `paired_loss_delta` already uses
    across two states). This costs nothing and is the obvious fix IF the t draw is where
    the noise lives; if the shared-t variant is no more reliable, the noise is eps and
    repeats are the only lever.

Scope: this says nothing about whether the prior's ranking is USEFUL once measured
cleanly (§28/§49 measure that). It bounds how much of the measured ranking is real.

Usage (GPU, ~minutes):
  python scripts/adhoc_selector_snr.py --config configs/esm8m_1b_stream_d24_steer.yaml \
      --ckpt <run>/checkpoints/glp_final.pt --scaler <run>/checkpoints/rep_statistics.pt \
      --contrast <cell>/gravy_contrast.json --out <dir>
"""
from __future__ import annotations

import argparse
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


def draw_losses(model, z0: torch.Tensor, n_draws: int, shared_t: bool,
                generator: torch.Generator) -> np.ndarray:
    """(n_draws, L) per-position losses, one independent (t, eps) draw per row.

    `fm._loss_at` is called directly rather than reimplemented so what this measures is
    byte-for-byte the statistic the selector ranks by (CLAUDE.md: one definition per
    thing). `shared_t` is the only deviation: one scalar t broadcast to every position,
    instead of `sample_t`'s independent per-position draw.
    """
    L = z0.shape[0]
    out = np.empty((n_draws, L), dtype=np.float64)
    with torch.no_grad():
        for d in range(n_draws):
            if shared_t:
                t = torch.rand((1,), device=z0.device, generator=generator).expand(L)
            else:
                t = fm.sample_t(L, device=z0.device, generator=generator)
            eps = torch.randn(z0.shape, device=z0.device, generator=generator,
                              dtype=z0.dtype)
            out[d] = fm._loss_at(model, z0, t, eps).double().cpu().numpy()
    return out


def components(draws: np.ndarray, n_repeats: int) -> dict:
    """Variance components and replicate agreement for an n_repeats-averaged score.

    `draws` is (D, L); consecutive blocks of `n_repeats` rows become independent
    replicates of the production score, so one sweep of draws answers the whole grid.
    """
    D, L = draws.shape
    K = D // n_repeats
    if K < 2:
        raise ValueError(f"need >= 2 replicates, got {K} at n_repeats={n_repeats}")
    reps = draws[:K * n_repeats].reshape(K, n_repeats, L).mean(axis=1)  # (K, L)

    within = reps.var(axis=0, ddof=1).mean()          # variance of ONE production score
    obs_between = reps.mean(axis=0).var(ddof=1)       # inflated by within/K
    between = max(obs_between - within / K, 0.0)      # unbiased-ish, floored at 0
    icc = between / (between + within) if (between + within) > 0 else float("nan")

    # Replicate agreement on disjoint pairs (independent draws on both sides).
    from scipy.stats import spearmanr
    rhos, overlaps = [], []
    T = max(1, int(round(0.10 * L)))
    for a in range(0, K - 1, 2):
        x, y = reps[a], reps[a + 1]
        rhos.append(spearmanr(x, y).statistic)
        top_x = set(np.argsort(-x)[:T].tolist())
        top_y = set(np.argsort(-y)[:T].tolist())
        overlaps.append(len(top_x & top_y) / T)
    # Spearman of one replicate against the mean of all the others: how much of the
    # (estimated) true ranking a single production score recovers.
    recov = []
    for a in range(K):
        others = np.delete(reps, a, axis=0).mean(axis=0)
        recov.append(spearmanr(reps[a], others).statistic)

    return {
        "n_repeats": n_repeats, "n_replicates": K, "L": L, "T_10pct": T,
        "within_sd": float(np.sqrt(within)), "between_sd": float(np.sqrt(between)),
        "icc": float(icc),
        "spearman_rep_rep": float(np.mean(rhos)),
        "topT_overlap": float(np.mean(overlaps)),
        "topT_overlap_null": T / L,          # E|A n B|/T for two uniform T-subsets
        "spearman_vs_mean": float(np.mean(recov)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True,
                    help="property contrast JSON; its `heldout`(+`heldout_high`) are the "
                         "natural proteins Exp B starts from")
    ap.add_argument("--n-seqs", type=int, default=20)
    ap.add_argument("--n-draws", type=int, default=160,
                    help="independent (t, eps) draws per position; grouped into "
                         "replicates of each --repeats-grid size")
    ap.add_argument("--repeats-grid", default="1,2,4,8,16",
                    help="4 is production (run_steering.py --n-repeats)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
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
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(pool))[:args.n_seqs]
    seqs = [pool[i] for i in idx]
    grid = [int(x) for x in args.repeats_grid.split(",")]

    print(f"[snr] device={device} host={cfg.data.model_name} layer={cfg.data.layer} "
          f"n_seqs={len(seqs)} n_draws={args.n_draws} grid={grid}")

    rows = []
    for n, rec in enumerate(seqs):
        seq = rec["sequence"] if isinstance(rec, dict) else rec
        sid = rec.get("id", f"seq{n}") if isinstance(rec, dict) else f"seq{n}"
        acts = torch.from_numpy(extractor.extract_single(seq)).float().to(device)
        z0 = scaler.standardize(acts)
        means = {}
        for shared in (False, True):
            key = "shared_t" if shared else "per_position_t"
            g = torch.Generator(device=device)
            g.manual_seed(args.seed * 1000 + n * 2 + int(shared))
            draws = draw_losses(model, z0, args.n_draws, shared, g)
            means[key] = draws.mean(axis=0)
            for R in grid:
                row = components(draws, R)
                row.update({"seq": n, "seq_id": sid, "variant": key,
                            "mean_loss": float(draws.mean())})
                rows.append(row)
        # Guard: shared t must estimate the SAME quantity, only with the noise made common
        # across positions. If the two variants' n_draws-averaged rankings disagree, CRN
        # would be buying agreement by measuring something else.
        from scipy.stats import spearmanr
        agree = float(spearmanr(means["per_position_t"], means["shared_t"]).statistic)
        for r in rows:
            if r["seq"] == n:
                r["variant_agreement"] = agree
        p = [r for r in rows if r["seq"] == n and r["n_repeats"] == 4]
        print(f"  [{n + 1}/{len(seqs)}] {sid} L={p[0]['L']:3d} agree={agree:+.3f} "
              + "  ".join(f"{r['variant']}: ICC={r['icc']:.3f} rho={r['spearman_rep_rep']:+.3f} "
                          f"top{r['T_10pct']}={r['topT_overlap']:.2f}" for r in p), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selector_snr_rows.json").write_text(json.dumps(rows, indent=2))

    # ---- aggregate ----------------------------------------------------------------
    print("\n==== per-residue score reliability, averaged over proteins "
          f"(n={len(seqs)}) ====")
    print(f"{'variant':>16} {'R':>3} {'within_sd':>9} {'between_sd':>10} {'ICC':>6} "
          f"{'rho(rep,rep)':>12} {'rho(rep,mean)':>13} {'top10%':>7} {'null':>6}")
    summary = {}
    for variant in ("per_position_t", "shared_t"):
        for R in grid:
            sel = [r for r in rows if r["variant"] == variant and r["n_repeats"] == R]
            agg = {k: float(np.mean([r[k] for r in sel]))
                   for k in ("within_sd", "between_sd", "icc", "spearman_rep_rep",
                             "spearman_vs_mean", "topT_overlap", "topT_overlap_null")}
            summary[f"{variant}/R{R}"] = agg
            print(f"{variant:>16} {R:>3} {agg['within_sd']:9.4f} {agg['between_sd']:10.4f} "
                  f"{agg['icc']:6.3f} {agg['spearman_rep_rep']:12.3f} "
                  f"{agg['spearman_vs_mean']:13.3f} {agg['topT_overlap']:7.3f} "
                  f"{agg['topT_overlap_null']:6.3f}")

    # Repeats needed for ICC >= 0.9, from the R=1 components (within scales as 1/R).
    agr = [r["variant_agreement"] for r in rows if r["n_repeats"] == grid[0]
           and r["variant"] == "shared_t"]
    print(f"\nshared-t vs per-position-t, both averaged over all {args.n_draws} draws: "
          f"Spearman {np.mean(agr):+.3f} (min {np.min(agr):+.3f}) -- the same ranking, "
          f"or CRN is measuring something else")

    print("\n---- repeats needed for ICC >= 0.9 (within_sd^2 scales as 1/R) ----")
    need = {}
    for variant in ("per_position_t", "shared_t"):
        one = summary[f"{variant}/R1"]
        w1, b = one["within_sd"] ** 2, one["between_sd"] ** 2
        need[variant] = 9.0 * w1 / b if b > 0 else float("inf")
        print(f"{variant:>16}: R* = {need[variant]:.1f}   (production is 4)")
    (out / "selector_snr_summary.json").write_text(
        json.dumps({"summary": summary, "repeats_for_icc90": need,
                    "variant_agreement_mean": float(np.mean(agr)),
                    "n_seqs": len(seqs), "n_draws": args.n_draws,
                    "config": args.config, "ckpt": args.ckpt,
                    "contrast": args.contrast}, indent=2))
    print(f"\n[snr] wrote {out}/selector_snr_summary.json")


if __name__ == "__main__":
    main()
