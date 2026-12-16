#!/usr/bin/env python
"""Feasibility check for GPS-BY-ACCEPTANCE (§80): is there a per-position acceptance score?

The candidate: push alpha*v at ALL L positions, correct all of them, decode all L, and
**accept the rewrite only at the m positions that came out most on-manifold**, reverting
the rest. Selection moves from before the edit to after it -- the prior is used as a
post-hoc ranker over edits that have already happened, which is the one mode this branch's
record supports (§31: the prior ranks, it does not act).

This script answers only whether the acceptance score EXISTS. Three hazards, each with its
own measured precedent, and the check is built so that each produces a number rather than
an argument:

  **H1 -- no between-position spread.** §73.2 measured the corrector displacing every
  position by about half its norm with a between-position **CV of 3.8%**: after correction,
  all positions are about equally on-manifold, so ranking by the corrector's displacement
  is ranking a near-constant. The alternative is to score the **re-embedded** activation of
  the rewritten sequence, which is a different quantity and has never been measured per
  position. Both are computed here; the displacement is included precisely so that its
  failure is on the record rather than assumed.

  **H2 -- a likelihood-based acceptance kills efficacy.** §52: the beam accepts by `dPLL`,
  which vetoes the extreme substitutions the pushed marginals propose, and steers ~9x less
  than Gibbs. The design's answer is to take the energy from the prior rather than the host.

  **H3 -- the prior may carry the same veto as the host** (added 2026-12-16 from §79, which
  the design predates). §79 measured, on exactly this score type -- the loss of a
  re-embedded edited sequence -- that the prior ranks the substitutions the steering wants
  as MORE off-manifold (rho(loss, property gain) = +0.259 at 650M, 72% of sites) and that it
  AGREES mildly with `dPLL` (rho = -0.22/-0.31). If that carries from ranking substitutions
  to ranking positions, accepting the m most on-manifold rewrites discards the successfully
  steered ones, and H2's failure mode arrives through the prior instead of the host. So this
  script also reports **rho(acceptance score, property gain actually achieved at that
  position)**, which is free: the rewrite names the substitution, and
  `substitution_weights` gives its exact contribution.

**Two definitions of "decode all L", both measured, because the choice is not obvious and
a wrong guess would fail the check for a reason that is not its own:**

  `maskall` -- mask every interior position and resample them all from ONE forward. This is
      the cheap version and the one the arms would run, but the LM head then reads no
      residue context at all, only the steered+corrected activations.
  `indep`   -- each position masked on its own, as if it were the only edit this round
      (`_steered_marginal_matrix`, the beam's own machinery: two batched forwards of L
      variants). Each position's rewrite is the one it would get, at L times the cost.
  `indep_nocorr` -- the same, with the push but **no correction before decoding**: steer
      each position, assemble the fully steered sequence, and let the correction (and the
      acceptance) act afterwards. `indep` corrects inside the marginal matrix, which is the
      production operator; this one asks whether an acceptance score exists at all when the
      corrector has not already flattened the positions it would rank (H1's mechanism).
      The pair is the measurement: same rewrite machinery, correction before vs after.

Scores per position p, all under the production push + correction:

    d_p    = ||C(E(h_p)) - E(h_p)||            the §73 price (expected to fail H1)
    L_new  = L(h'_p)                           prior loss on the REWRITTEN sequence's
                                               re-embedded activation at p
    dL     = L(h'_p) - L(h_p)                  the change at the same position, CRN

Reported per protein, never pooled (§72's ICC point; §73.2 measured between-protein SD
exceeding within-protein SD, so a pooled spread is partly "protein A above protein B").
Reliability follows §72 with **shared-t** -- the per-position-t loss ranking is ~1/4 signal
(§72.1), so a check on the production estimator would fail for the estimator's reason, not
the candidate's -- and the top-k overlap is taken on the **LOW** tail, because acceptance
keeps the most on-manifold positions. That is the opposite end from §73's theta, which cut
the high tail, and getting it backwards would silently measure the wrong set.

Benchmarks the decision rule names: L shared-t at k=10% = 0.34 (8M) / 0.54 (650M);
L production = 0.231 / 0.202; `delta_d` production = 0.130 / 0.098; the CV to beat is 3.8%.

Scope: spread, reliability, and the H3 correlation. Nothing here says the method works, and
no arm follows automatically. Usage (GPU, minutes):

  python scripts/adhoc_acceptance_spread.py --config ... --ckpt ... --scaler ... \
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
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data.activation_extractor import ActivationExtractor  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402
from glp_plm.eval.steering_properties import substitution_weights  # noqa: E402
from adhoc_selector_snr import draw_losses  # noqa: E402  (§72's estimator, unchanged)
from adhoc_feasible_set_checks import displacement  # noqa: E402  (§73's price, unchanged)
from run_steering import (AA20, ESMSteerer, _sample_positions,  # noqa: E402
                          _steered_marginal_matrix, diffmean_clamp, glp_correct,
                          seq_to_init_tokens)

#: Acceptance fractions m/L to report overlap at. 10% is the one §72.1's benchmarks are
#: quoted at; the rest bracket the T/L of the existing cells (2.5-10%).
K_GRID = (2.5, 5.0, 10.0, 20.0)


@torch.no_grad()
def rewrite_maskall(steerer, tokens, steer_fn, correct_fn, device, generator, temperature):
    """Mask every interior position, push+correct all L, resample all of them at once."""
    L = tokens.shape[1] - 2
    pos = torch.arange(1, L + 1, device=device)
    masked = tokens.clone().to(device)
    masked[0, pos] = steerer.tokenizer.mask_token_id
    attn = torch.ones_like(masked)
    _, hidden = steerer.forward(masked, attn, override=None)
    acts = hidden[0, pos, :]
    corrected = correct_fn(steer_fn(acts.to(device)).to(hidden.dtype).to(device))
    override = hidden.clone()
    override[0, pos, :] = corrected.to(hidden.dtype).to(device)
    logits, _ = steerer.forward(masked, attn, override=override)
    new = _sample_positions(logits[0, pos].detach().cpu(), steerer.valid_aa_ids,
                            "sample", temperature, generator)
    ids = steerer.tokenizer.convert_ids_to_tokens(new.tolist())
    return "".join(ids)


@torch.no_grad()
def rewrite_indep(steerer, tokens, steer_fn, correct_fn, device, generator, temperature):
    """Each position masked on its own; every position takes the rewrite it would get."""
    A = _steered_marginal_matrix(steerer, tokens, steer_fn, correct_fn, device).cpu()
    if temperature <= 0:
        idx = A.argmax(dim=-1)
    else:
        probs = torch.softmax(A / temperature, dim=-1)
        idx = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    return "".join(AA20[int(j)] for j in idx)


def spread(x: np.ndarray) -> dict:
    """Between-position spread of one score within one protein. CV is against §73.2's 3.8%."""
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    return {"mean": m, "sd": sd, "cv": sd / abs(m) if abs(m) > 1e-12 else float("nan")}


def low_tail_overlap(reps: np.ndarray, k_pct: float) -> float:
    """Normalised top-k overlap on the LOW tail -- the positions acceptance would KEEP."""
    K, L = reps.shape
    T = max(1, int(round(k_pct / 100.0 * L)))
    ov = []
    for a in range(0, K - 1, 2):
        s1 = set(np.argsort(reps[a])[:T].tolist())
        s2 = set(np.argsort(reps[a + 1])[:T].tolist())
        ov.append(len(s1 & s2) / T)
    chance = T / L
    return (float(np.mean(ov)) - chance) / (1.0 - chance)


def reliability(draws: np.ndarray, R: int) -> dict:
    """§72's components at an R-averaged score, with the low-tail overlap grid."""
    D, L = draws.shape
    K = D // R
    reps = draws[:K * R].reshape(K, R, L).mean(axis=1)
    within = reps.var(axis=0, ddof=1).mean()
    between = max(reps.mean(axis=0).var(ddof=1) - within / K, 0.0)
    out = {"R": R, "n_replicates": K,
           "within_sd": float(np.sqrt(within)), "between_sd": float(np.sqrt(between)),
           "icc": float(between / (between + within)) if between + within > 0 else np.nan,
           "spearman_rep_rep": float(np.mean(
               [spearmanr(reps[a], reps[a + 1]).statistic for a in range(0, K - 1, 2)]))}
    for k in K_GRID:
        out[f"norm_overlap_low_k{k}"] = low_tail_overlap(reps, k)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--sigma", type=float, default=1.0, help="+1 up, -1 down")
    ap.add_argument("--t-start", type=float, default=0.7)
    ap.add_argument("--num-steps", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="decode temperature for the rewrite; 1.0 is Exp B's")
    ap.add_argument("--n-seqs", type=int, default=20)
    ap.add_argument("--n-draws", type=int, default=32,
                    help="loss draws per position (shared-t); 32 gives 16 R=2 replicates")
    ap.add_argument("--n-price-draws", type=int, default=8,
                    help="SDEdit draws for the §73 price, which needs a full integration")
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
    steerer = ESMSteerer(cfg.data.model_name, cfg.data.layer, device)

    gd = json.loads(Path(args.contrast).read_text())
    v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
    if v.shape[-1] != cfg.model.activation_dim:
        raise SystemExit(f"contrast vector is d={v.shape[-1]}, host is "
                         f"d={cfg.model.activation_dim} -- wrong contrast file")
    pool = list(gd["heldout"]) + list(gd.get("heldout_high") or [])
    rng = np.random.default_rng(args.seed)      # the same 20 proteins as §72/§73/§79
    seqs = [pool[i] for i in rng.permutation(len(pool))[:args.n_seqs]]

    w = substitution_weights(args.property)
    steer_fn = (lambda a: diffmean_clamp(v, a, args.alpha * args.sigma))
    correct_fn = (lambda a: glp_correct(model, scaler, a, t_start=args.t_start,
                                        num_steps=args.num_steps, device=device).to(device))

    print(f"[acc-spread] host={args.host} device={device} alpha={args.alpha} "
          f"sigma={args.sigma} T={args.temperature} n_seqs={len(seqs)} "
          f"n_draws={args.n_draws}", flush=True)

    rows, rel_rows = [], []
    for n, rec in enumerate(seqs):
        seq = rec["sequence"] if isinstance(rec, dict) else rec
        L = len(seq)
        tokens = seq_to_init_tokens(steerer.tokenizer, seq).to(device)
        h = torch.from_numpy(extractor.extract_single(seq)).float().to(device)

        # --- H1's own score: the §73 price, averaged over a few SDEdit draws ------------
        pushed = diffmean_clamp(v, h, args.alpha * args.sigma)
        gp = torch.Generator(device=device); gp.manual_seed(args.seed * 31337 + n)
        price = np.mean([displacement(model, scaler, pushed,
                                      torch.randn(pushed.shape, device=device,
                                                  generator=gp, dtype=pushed.dtype),
                                      args.t_start, args.num_steps)
                         for _ in range(args.n_price_draws)], axis=0)

        # --- the reference loss at each position BEFORE the rewrite --------------------
        g0 = torch.Generator(device=device); g0.manual_seed(args.seed * 7919 + n)
        L_old = draw_losses(model, scaler.standardize(h), args.n_draws, True, g0)

        # `indep_nocorr` passes the IDENTITY as the correction, so the push reaches the
        # decoder uncorrected and the correction is left to act after assembly -- the
        # variant where the corrector has not already flattened what the score would rank.
        modes = (("maskall", rewrite_maskall, correct_fn),
                 ("indep", rewrite_indep, correct_fn),
                 ("indep_nocorr", rewrite_indep, (lambda a: a)))
        for mi, (mode, fn, corr) in enumerate(modes):
            gr = torch.Generator(); gr.manual_seed(args.seed * 104729 + n * 7 + mi)
            new_seq = fn(steerer, tokens, steer_fn, corr, device, gr,
                         args.temperature)
            if len(new_seq) != L:
                raise SystemExit(f"rewrite changed length ({len(new_seq)} vs {L})")
            h_new = torch.from_numpy(extractor.extract_single(new_seq)).float().to(device)

            # CRN: the SAME (t, eps) rows score the rewritten and the original activation,
            # so `dL` is a paired difference at each position rather than two noisy norms.
            g1 = torch.Generator(device=device); g1.manual_seed(args.seed * 7919 + n)
            L_new = draw_losses(model, scaler.standardize(h_new), args.n_draws, True, g1)
            dL = L_new - L_old

            # what the rewrite actually bought at each position, exactly
            gain = np.array([args.sigma * (w.get(new_seq[p], np.nan)
                                           - w.get(seq[p], np.nan)) for p in range(L)])
            changed = np.array([new_seq[p] != seq[p] for p in range(L)])

            row = {"host": args.host, "seq": n, "L": L, "mode": mode,
                   "frac_changed": float(changed.mean()),
                   "gain_total": float(np.nansum(gain) / L)}
            scores = {"price": price, "L_new": L_new.mean(axis=0), "dL": dL.mean(axis=0)}
            for name, s in scores.items():
                row.update({f"{name}_{k}": val for k, val in spread(s).items()})
                # H3: does the acceptance score rank the achieved gain? Positive rho means
                # keeping the most on-manifold positions DISCARDS the steering's wins.
                ok = np.isfinite(gain)
                row[f"rho_{name}_gain"] = float(spearmanr(s[ok], gain[ok]).statistic)
                row[f"rho_{name}_gain_changed"] = (
                    float(spearmanr(s[ok & changed], gain[ok & changed]).statistic)
                    if int((ok & changed).sum()) > 5 else float("nan"))
            row["rho_price_Lnew"] = float(spearmanr(price, L_new.mean(axis=0)).statistic)
            row["rho_Lnew_dL"] = float(spearmanr(L_new.mean(axis=0),
                                                 dL.mean(axis=0)).statistic)
            rows.append(row)

            for name, draws in (("L_new", L_new), ("dL", dL)):
                for R in (1, 4):
                    if args.n_draws // R >= 4:
                        r = reliability(draws, R)
                        r.update({"host": args.host, "seq": n, "L": L, "mode": mode,
                                  "score": name})
                        rel_rows.append(r)

            print(f"  [{n + 1}/{len(seqs)}] {mode:>7} L={L:3d} "
                  f"changed={row['frac_changed']:.2f} "
                  f"cv(price)={row['price_cv']:.3f} cv(L_new)={row['L_new_cv']:.3f} "
                  f"cv(dL)={row['dL_cv']:7.3f} "
                  f"rho(L_new,gain)={row['rho_L_new_gain']:+.3f} "
                  f"rho(dL,gain)={row['rho_dL_gain']:+.3f}", flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"acceptance_spread_{args.host}.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0])); wtr.writeheader()
        wtr.writerows(rows)
    with open(out / f"acceptance_reliability_{args.host}.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rel_rows[0])); wtr.writeheader()
        wtr.writerows(rel_rows)

    # ---- the gates, printed as gates --------------------------------------------------
    def sel(mode, key, src=None):
        src = src or rows
        return np.array([r[key] for r in src
                         if r["mode"] == mode and r[key] is not None
                         and np.isfinite(r[key])], dtype=float)

    print(f"\n{'=' * 92}\n==== {args.host} alpha={args.alpha}: acceptance-score "
          f"feasibility, {len(seqs)} proteins\n{'=' * 92}")
    for mode in ("maskall", "indep", "indep_nocorr"):
        print(f"\n---- rewrite = {mode}  (changed {sel(mode, 'frac_changed').mean():.2f} "
              f"of positions, gain/residue {sel(mode, 'gain_total').mean():+.3f})")
        print(f"{'score':>8} {'mean':>10} {'sd':>9} {'CV':>8} {'rho(.,gain)':>12} "
              f"{'rho on changed':>15}")
        for name in ("price", "L_new", "dL"):
            print(f"{name:>8} {sel(mode, name + '_mean').mean():10.4f} "
                  f"{sel(mode, name + '_sd').mean():9.4f} "
                  f"{sel(mode, name + '_cv').mean():8.3f} "
                  f"{sel(mode, f'rho_{name}_gain').mean():+12.3f} "
                  f"{sel(mode, f'rho_{name}_gain_changed').mean():+15.3f}")
        print(f"{'':>8} rho(price, L_new) = {sel(mode, 'rho_price_Lnew').mean():+.3f}   "
              f"rho(L_new, dL) = {sel(mode, 'rho_Lnew_dL').mean():+.3f}")
        print(f"\n{'score':>8} {'R':>3} {'ICC':>7} {'rho(rep,rep)':>13} "
              + " ".join(f"{'nk' + str(k) + '%':>8}" for k in K_GRID))
        for name in ("L_new", "dL"):
            for R in (1, 4):
                sub = [r for r in rel_rows
                       if r["mode"] == mode and r["score"] == name and r["R"] == R]
                if not sub:
                    continue
                print(f"{name:>8} {R:>3} {np.mean([r['icc'] for r in sub]):7.3f} "
                      f"{np.mean([r['spearman_rep_rep'] for r in sub]):13.3f} "
                      + " ".join(f"{np.mean([r[f'norm_overlap_low_k{k}'] for r in sub]):8.3f}"
                                 for k in K_GRID))

    print(f"\n  DECISION RULE (§80, fixed before the run):")
    print(f"    no score clears CV 3.8% (§73.2) and L's shared-t reliability "
          f"(nk10 = 0.34 at 8M / 0.54 at 650M)  -> H1 holds, the candidate does not exist")
    print(f"    spread AND reliability near those numbers                      "
          f"  -> build the acceptance step and run arms A-D")
    print(f"    spread but poor reliability                                    "
          f" -> the `delta_d` failure again (nk10 0.130/0.098); spend no cell")
    print(f"    H3 (added from §79): a POSITIVE rho(score, gain) means accepting the most "
          f"on-manifold positions discards the steering's own wins -- a pass on H1 with a "
          f"positive rho here is not a pass.")
    print(f"\n  overlap is on the LOW tail (the positions acceptance KEEPS), the opposite "
          f"end from §73's theta. Reliability uses shared-t (§72.1), not production.")
    print(f"\n[acc-spread] wrote {out}/acceptance_spread_{args.host}.csv")


if __name__ == "__main__":
    main()
