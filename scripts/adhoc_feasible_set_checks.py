#!/usr/bin/env python
"""Free checks 4a and 4c for the feasible-set method (threshold on edit price + stop).

The method prices every candidate edit under the prior,

    d_p = || C(E(h_p)) - E(h_p) ||        E = push by alpha*sigma*v, C = SDEdit correction

keeps `eligible = {p : d_p < theta}`, orders the eligible by Huang's own site score
`s_p = cos(h_p, sigma*v)` (lowest first), and stops when the eligible set empties. Two
things have to be true before any of that is worth a GPU cell:

**4a -- one definition or two?** If `d_p` is just `L(h_p)` (the §28 `off_manifold` score)
by another route, the floor adds no information and the method is one statistic used
twice. Measured as Spearman(L, d) **per protein** -- pooled over proteins it would also
pick up "protein A scores above protein B", which no within-protein rule ever uses (the
§72 ICC point). Reported against the 160-draw L, so the correlation is not attenuated by
§72's noise, with the production R=4 estimate beside it for what it looks like in practice.
`s_p` is thrown in: if the floor and the ordering are correlated, the feasible set is not
buying an independent axis.

**4c -- is `d_p` reliable?** §72 found L(h_p) is ~1/4 signal at the operating k. `d_p` is a
norm from a full integration, so its noise comes from the SDEdit epsilon draw, not from a
sampled timestep. Same analysis, right noise source, plus the CRN variant that matches
§72's shared-t: **one epsilon row shared across the L positions** of a protein. Production
computes `d_p` from ONE draw, so R=1 is the production setting here, not R=4.

The reliability tail that matters for THIS method is the **high-`d_p` end** -- that is the
set theta declares ineligible -- so top-k is taken there, at the k's theta would plausibly
be calibrated to (10-20%) as well as at the T-budget k's for comparability with §72.1.

Scope: reliability and redundancy only. Nothing here says the feasible set helps.

Usage (GPU, minutes):
  python scripts/adhoc_feasible_set_checks.py --config ... --ckpt ... --scaler ... \
      --contrast ... --host 8m --alpha 5.0 --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data.activation_extractor import ActivationExtractor  # noqa: E402
from glp_plm.diffusion import flow_matching as fm  # noqa: E402
from glp_plm.diffusion import sampler as smp  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402
from adhoc_selector_snr import draw_losses  # noqa: E402  (§72's estimator, unchanged)
from run_steering import diffmean_clamp  # noqa: E402  (the production push)

K_GRID = [3.0, 5.0, 10.0, 20.0]


@torch.no_grad()
def displacement(model, scaler, pushed_raw: torch.Tensor, eps: torch.Tensor,
                 t_start: float, num_steps: int) -> np.ndarray:
    """|| C(pushed) - pushed || per position, with the SDEdit noise supplied.

    Same path as `run_steering.glp_correct` (standardize -> noise to t_start ->
    `sampler.sample` -> destandardize); the only change is that epsilon is passed in, so
    the shared-epsilon variant can share it across positions. The norm is taken in RAW
    activation units, which is what an edit's price means.
    """
    z = scaler.standardize(pushed_raw)
    z_noisy = (1.0 - t_start) * z + t_start * eps
    corrected = scaler.destandardize(smp.sample(model, z_noisy, num_steps=num_steps,
                                                t_start=t_start))
    return (corrected - pushed_raw).norm(dim=-1).double().cpu().numpy()


def draw_displacements(model, scaler, pushed_raw: torch.Tensor, n_draws: int,
                       shared_eps: bool, t_start: float, num_steps: int,
                       generator: torch.Generator) -> np.ndarray:
    """(n_draws, L) displacements, one independent SDEdit draw per row."""
    L, d = pushed_raw.shape
    out = np.empty((n_draws, L), dtype=np.float64)
    for i in range(n_draws):
        shape = (1, d) if shared_eps else (L, d)
        eps = torch.randn(shape, device=pushed_raw.device, generator=generator,
                          dtype=pushed_raw.dtype)
        if shared_eps:
            eps = eps.expand(L, d)
        out[i] = displacement(model, scaler, pushed_raw, eps, t_start, num_steps)
    return out


def top_set(score: np.ndarray, T: int, high: bool = True) -> set:
    order = np.argsort(-score if high else score)
    return set(order[:T].tolist())


def reliability(draws: np.ndarray, R: int) -> dict:
    """§72's components plus top-k on the HIGH tail (the end theta declares ineligible)."""
    D, L = draws.shape
    K = D // R
    reps = draws[:K * R].reshape(K, R, L).mean(axis=1)
    within = reps.var(axis=0, ddof=1).mean()
    between = max(reps.mean(axis=0).var(ddof=1) - within / K, 0.0)
    out = {"R": R, "n_replicates": K, "within_sd": float(np.sqrt(within)),
           "between_sd": float(np.sqrt(between)),
           "icc": float(between / (between + within)) if between + within > 0 else np.nan,
           "spearman_rep_rep": float(np.mean(
               [spearmanr(reps[a], reps[a + 1]).statistic for a in range(0, K - 1, 2)]))}
    for k in K_GRID:
        T = max(1, int(round(k / 100.0 * L)))
        ov = float(np.mean([len(top_set(reps[a], T) & top_set(reps[a + 1], T)) / T
                            for a in range(0, K - 1, 2)]))
        ch = T / L
        out[f"overlap_k{k}"] = ov
        out[f"norm_overlap_k{k}"] = (ov - ch) / (1.0 - ch)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--alpha", type=float, default=5.0,
                    help="the production top alpha; the scoring push must use the same "
                         "alpha as the real edit or d_p does not price it")
    ap.add_argument("--sigma", type=float, default=1.0, help="+1 up, -1 down")
    ap.add_argument("--t-start", type=float, default=0.7, help="Exp B's value")
    ap.add_argument("--num-steps", type=int, default=20)
    ap.add_argument("--n-seqs", type=int, default=20)
    ap.add_argument("--n-draws", type=int, default=32, help="SDEdit draws per position")
    ap.add_argument("--loss-draws", type=int, default=160,
                    help="draws for the §72 reference L(h_p)")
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
    v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
    pool = list(gd["heldout"]) + list(gd.get("heldout_high") or [])
    rng = np.random.default_rng(args.seed)   # same 20 proteins as §72 / §72.1
    seqs = [pool[i] for i in rng.permutation(len(pool))[:args.n_seqs]]

    print(f"[feas] host={args.host} device={device} alpha={args.alpha} sigma={args.sigma} "
          f"t_start={args.t_start} n_seqs={len(seqs)} n_draws={args.n_draws}", flush=True)
    if v.shape[-1] != cfg.model.activation_dim:
        raise SystemExit(f"contrast vector is d={v.shape[-1]}, host is "
                         f"d={cfg.model.activation_dim} -- wrong contrast file")

    rows_4a, rel_rows = [], []
    for n, rec in enumerate(seqs):
        seq = rec["sequence"] if isinstance(rec, dict) else rec
        h = torch.from_numpy(extractor.extract_single(seq)).float().to(device)
        L = h.shape[0]
        sv = (args.sigma * v)
        s_p = F.cosine_similarity(h, sv.expand_as(h), dim=-1).double().cpu().numpy()
        pushed = diffmean_clamp(v, h, args.alpha * args.sigma)

        # L(h_p): §72's shared-t estimator, many draws (the un-attenuated reference) and
        # one production-setting estimate (per-position t, R=4) beside it.
        g = torch.Generator(device=device); g.manual_seed(args.seed * 7919 + n)
        loss_draws = draw_losses(model, scaler.standardize(h), args.loss_draws, True, g)
        L_clean = loss_draws.mean(axis=0)
        g2 = torch.Generator(device=device); g2.manual_seed(args.seed * 104729 + n)
        L_prod = draw_losses(model, scaler.standardize(h), 4, False, g2).mean(axis=0)

        d_by_var = {}
        for shared in (False, True):
            gg = torch.Generator(device=device)
            gg.manual_seed(args.seed * 31337 + n * 2 + int(shared))
            draws = draw_displacements(model, scaler, pushed, args.n_draws, shared,
                                       args.t_start, args.num_steps, gg)
            d_by_var["shared_eps" if shared else "per_position_eps"] = draws
            for R in (1, 4):
                if args.n_draws // R >= 2:
                    r = reliability(draws, R)
                    r.update({"host": args.host, "seq": n, "L": L,
                              "variant": "shared_eps" if shared else "per_position_eps"})
                    rel_rows.append(r)

        d_clean = d_by_var["per_position_eps"].mean(axis=0)
        d_prod = d_by_var["per_position_eps"][0]        # what one production round sees
        rows_4a.append({
            "host": args.host, "seq": n, "L": L,
            "rho_L_d_clean": float(spearmanr(L_clean, d_clean).statistic),
            "rho_L_d_production": float(spearmanr(L_prod, d_prod).statistic),
            "rho_d_s": float(spearmanr(d_clean, s_p).statistic),
            "rho_L_s": float(spearmanr(L_clean, s_p).statistic),
            "d_mean": float(d_clean.mean()), "d_cv": float(d_clean.std() / d_clean.mean()),
            "h_norm_mean": float(h.norm(dim=-1).mean()),
        })
        print(f"  [{n + 1}/{len(seqs)}] L={L:3d} rho(L,d)={rows_4a[-1]['rho_L_d_clean']:+.3f} "
              f"(prod {rows_4a[-1]['rho_L_d_production']:+.3f})  "
              f"rho(d,s)={rows_4a[-1]['rho_d_s']:+.3f}  "
              f"d/||h||={d_clean.mean() / rows_4a[-1]['h_norm_mean']:.3f}", flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"check4a_{args.host}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_4a[0])); w.writeheader()
        w.writerows(rows_4a)
    with open(out / f"check4c_{args.host}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rel_rows[0])); w.writeheader()
        w.writerows(rel_rows)

    # ---- 4a ------------------------------------------------------------------------
    def dist(key):
        a = np.array([r[key] for r in rows_4a])
        return a.mean(), a.std(ddof=1), a.min(), a.max()

    print(f"\n==== 4a: one definition or two? per-protein Spearman, n={len(rows_4a)} ====")
    print(f"{'pair':>28} {'mean':>7} {'sd':>6} {'min':>7} {'max':>7}")
    for key, label in [("rho_L_d_clean", "L(h) vs d  (clean)"),
                       ("rho_L_d_production", "L(h) vs d  (production)"),
                       ("rho_d_s", "d vs s_p  (floor vs order)"),
                       ("rho_L_s", "L(h) vs s_p")]:
        m, s, lo, hi = dist(key)
        print(f"{label:>28} {m:+7.3f} {s:6.3f} {lo:+7.3f} {hi:+7.3f}")

    # ---- 4c ------------------------------------------------------------------------
    print(f"\n==== 4c: reliability of d_p (R=1 is production) ====")
    print(f"{'variant':>20} {'R':>2} {'within_sd':>9} {'between_sd':>10} {'ICC':>6} "
          f"{'rho':>6} " + " ".join(f"{'nk' + str(k):>7}" for k in K_GRID))
    summary4c = {}
    for var in ("per_position_eps", "shared_eps"):
        for R in (1, 4):
            sel = [r for r in rel_rows if r["variant"] == var and r["R"] == R]
            if not sel:
                continue
            agg = {k: float(np.mean([r[k] for r in sel]))
                   for k in sel[0] if isinstance(sel[0][k], float)}
            summary4c[f"{var}/R{R}"] = agg
            print(f"{var:>20} {R:>2} {agg['within_sd']:9.4f} {agg['between_sd']:10.4f} "
                  f"{agg['icc']:6.3f} {agg['spearman_rep_rep']:6.3f} "
                  + " ".join(f"{agg['norm_overlap_k' + str(k)]:7.3f}" for k in K_GRID))
    print("   nk<k> = normalised top-k overlap on the HIGH-d tail (the ineligible end)")

    (out / f"summary_{args.host}.json").write_text(json.dumps(
        {"host": args.host, "alpha": args.alpha, "sigma": args.sigma,
         "t_start": args.t_start, "n_seqs": len(seqs), "n_draws": args.n_draws,
         "check4a": {k: dist(k)[0] for k in ("rho_L_d_clean", "rho_L_d_production",
                                             "rho_d_s", "rho_L_s")},
         "check4c": summary4c}, indent=2))
    print(f"\n[feas] wrote {out}/summary_{args.host}.json")


if __name__ == "__main__":
    main()
