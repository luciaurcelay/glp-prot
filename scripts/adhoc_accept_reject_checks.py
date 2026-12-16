#!/usr/bin/env python
"""Free checks for ACCEPT/REJECT: can the prior rank edits that have already been made?

Every rule on this branch's selection axis predicts WHERE to edit, and that axis is
saturated (§42.1/§45: fifteen rules on one cell; §49: `gain` null at every round count;
§76: a 1.7-2.4x more reliable `off_manifold` lands in the same place). Accept/reject is
the one candidate that does not live on that axis: it does not propose a site, it scores
a substitution **after** it has been made, by re-embedding the edited sequence and reading
the prior's loss on it. The decoder proposes; the prior accepts or rejects.

Why this is worth a scoring pass rather than another selector cell. §52 located the beam
decoder's efficacy ceiling in its **acceptance**: edits are accepted by `ΔPLL`, which
vetoes exactly the extreme substitutions the pushed marginals propose, which is why the
beam steers ~9x less than Gibbs. Its preregistered unblocking condition (b) was "a beam
whose acceptance is not `ΔPLL` alone, since that objective is what caps the efficacy".
Accepting by the prior instead of by the host IS that condition. So the two live
candidates -- the acceptance rule and the feasible set -- converge here.

Three gates, written before the numbers, in the shape §73 used (which is the shape that
killed the feasible set honestly rather than after an arm had burned a week):

  **A1 -- is there anything to accept ON?** Between-candidate spread of the prior's score
  at one site, in units of the measurement noise. This is §72's concentration argument
  moved from positions to candidates, and the move is not cosmetic: the candidates at a
  site are the SAME protein at the SAME length, so one (t, eps) row scores all of them
  (common random numbers). The noise that made `off_manifold` ~0.20 signal at production
  (§72.1) and `d_p` 0.087 (§73.2) is *shared* here and cancels in the contrast. PASS if
  the between-candidate SD exceeds the CRN-paired noise SD; the naive unpaired SD is
  printed beside it to show how much the pairing buys.

  **A2 -- is it the host again?** Per-site Spearman(prior loss, `ΔPLL`) over the
  candidates. §21.5 measured -0.589 between loss and pseudo-perplexity at the SEQUENCE
  level, so near-redundancy is the thing to rule out, not a remote risk. An acceptance
  that reproduces `ΔPLL`'s ranking cannot lift `ΔPLL`'s ceiling by construction.

  **A3 -- does it admit what `ΔPLL` vetoes?** The mechanism §52 names, measured directly:
  among the candidates `ΔPLL` puts in its bottom half, how many does the prior accept
  (its own top-k by lowest loss), and what property gain does the prior's accept set carry
  against `ΔPLL`'s? `sigma*(w[a] - w[x_k])` from the registry's own `substitution_weights`,
  so the property term is exact and free. PASS needs the prior's accept set to differ from
  `ΔPLL`'s AND to carry more of the steering's preferred substitutions.

  The null A3 has to clear as well: **rho(loss, property gain)**. If the prior simply
  prefers the hydrophobic residues, "accept by the prior" is "accept by the property" and
  the prior is decorative -- §53's warning about mu, in a new place.

Scope: dispersion, redundancy and disagreement only. Nothing here says accept/reject
helps, and no arm is launched by it. A1 failing is the stop condition.

Usage (GPU, minutes):
  python scripts/adhoc_accept_reject_checks.py --config ... --ckpt ... --scaler ... \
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
from glp_plm.diffusion import flow_matching as fm  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402
from glp_plm.eval.steering_properties import substitution_weights  # noqa: E402
from run_steering import (AA20, ESMSteerer, _steered_marginal_matrix,  # noqa: E402
                          diffmean_clamp, glp_correct, seq_to_init_tokens)

#: Size of the accept set, as a fraction of the 19 candidates at a site. The beam keeps
#: one substitution per edit from the whole (L, 20) landscape, so there is no production
#: k to inherit; 5/19 is the order of "a shortlist", and A3 is reported at 3 and 8 too so
#: the verdict is not an artifact of one cut.
K_ACCEPT = (3, 5, 8)


@torch.no_grad()
def candidate_losses(model, scaler, acts: torch.Tensor, site: int, n_draws: int,
                     shared_t: bool, generator: torch.Generator) -> tuple:
    """(n_draws, C) loss at `site` and mean over positions, under COMMON RANDOM NUMBERS.

    `acts` is (C, L, d) raw activations of the C candidate sequences -- same protein, same
    length, one substitution apart -- so a single (t, eps) row of shape (L, d) applies to
    all of them. That is the estimator the comparison wants: every candidate is scored
    against the same draw, so the draw's contribution to a candidate-minus-candidate
    difference is not noise but zero.

    `fm._loss_at` is called directly (one definition per thing), and the C candidates are
    stacked along the sample axis, which is exact because `GLPDenoiser` acts per position
    -- it flattens (N, L, d) to (N*L, d) and has no cross-position mixing.
    """
    C, L, _ = acts.shape
    z = scaler.standardize(acts)                                    # (C, L, d)
    site_out = np.empty((n_draws, C), dtype=np.float64)
    mean_out = np.empty((n_draws, C), dtype=np.float64)
    for i in range(n_draws):
        if shared_t:
            t_row = torch.rand((1,), device=z.device, generator=generator).expand(L)
        else:
            t_row = fm.sample_t(L, device=z.device, generator=generator)
        eps_row = torch.randn((L, z.shape[-1]), device=z.device, generator=generator,
                              dtype=z.dtype)
        t = t_row.repeat(C)                                         # (C*L,)
        eps = eps_row.unsqueeze(0).expand(C, L, z.shape[-1]).reshape(C * L, -1)
        loss = fm._loss_at(model, z.reshape(C * L, -1), t, eps).double().cpu().numpy()
        loss = loss.reshape(C, L)
        site_out[i] = loss[:, site]
        mean_out[i] = loss.mean(axis=1)
    return site_out, mean_out


def dispersion(draws: np.ndarray) -> dict:
    """A1 on one site's (n_draws, C) scores: spread between candidates vs the noise.

    Three numbers, because the pairing is the point:
      * `between_sd`   -- SD across candidates of the draw-averaged score (the signal a
                          threshold or a top-k would act on).
      * `noise_sd`     -- SD across draws of one candidate's score (what ONE draw costs,
                          the production setting, unpaired).
      * `paired_sd`    -- SD across draws of (candidate - site mean), i.e. what survives
                          CRN. This is the error bar on a candidate-vs-candidate contrast
                          and is the one A1's verdict uses.
    """
    mean_by_cand = draws.mean(axis=0)
    centred = draws - draws.mean(axis=1, keepdims=True)
    return {"between_sd": float(mean_by_cand.std(ddof=1)),
            "noise_sd": float(draws.std(axis=0, ddof=1).mean()),
            "paired_sd": float(centred.std(axis=0, ddof=1).mean()),
            "score_mean": float(mean_by_cand.mean())}


def accept_overlap(loss: np.ndarray, dpll: np.ndarray, gain: np.ndarray, k: int) -> dict:
    """A3 at one accept-set size: who gets in, and what they carry."""
    prior_set = set(np.argsort(loss)[:k].tolist())          # lowest loss = most on-manifold
    host_set = set(np.argsort(-dpll)[:k].tolist())          # highest dPLL = the host's pick
    C = len(loss)
    vetoed = set(np.argsort(dpll)[:C // 2].tolist())        # the host's bottom half
    chance = k / C
    return {f"overlap_k{k}": len(prior_set & host_set) / k,
            f"norm_overlap_k{k}": (len(prior_set & host_set) / k - chance) / (1 - chance),
            f"prior_from_vetoed_k{k}": len(prior_set & vetoed) / k,
            f"gain_prior_k{k}": float(np.mean([gain[i] for i in prior_set])),
            f"gain_host_k{k}": float(np.mean([gain[i] for i in host_set])),
            f"gain_all_k{k}": float(np.mean(gain))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--property", default="gravy",
                    help="must be compositional: the per-substitution weight is exact "
                         "only then (instability is a dipeptide sum and is refused)")
    ap.add_argument("--alpha", type=float, default=5.0,
                    help="the production top alpha; the marginal matrix must be built "
                         "under the SAME push the real decoder uses or dPLL is not the "
                         "acceptance this check is about")
    ap.add_argument("--sigma", type=float, default=1.0, help="+1 up, -1 down")
    ap.add_argument("--t-start", type=float, default=0.7)
    ap.add_argument("--num-steps", type=int, default=20)
    ap.add_argument("--n-seqs", type=int, default=20)
    ap.add_argument("--n-sites", type=int, default=8,
                    help="interior positions sampled per protein. Sampled UNIFORMLY on "
                         "purpose: accept/reject is not a site rule, and drawing the "
                         "sites from a selector would entangle the two axes this check "
                         "exists to keep apart")
    ap.add_argument("--n-draws", type=int, default=16)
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
    rng = np.random.default_rng(args.seed)       # the same 20 proteins as §72 / §73
    seqs = [pool[i] for i in rng.permutation(len(pool))[:args.n_seqs]]

    w = substitution_weights(args.property)      # exact, derived from the registry
    w_vec = np.array([w[a] for a in AA20], dtype=np.float64)

    # production operator: push by alpha*sigma*v, then the SDEdit correction
    steer_fn = (lambda a: diffmean_clamp(v, a, args.alpha * args.sigma))
    correct_fn = (lambda a: glp_correct(model, scaler, a, t_start=args.t_start,
                                        num_steps=args.num_steps, device=device).to(device))

    print(f"[acc] host={args.host} device={device} prop={args.property} "
          f"alpha={args.alpha} sigma={args.sigma} n_seqs={len(seqs)} "
          f"n_sites={args.n_sites} n_draws={args.n_draws}", flush=True)

    rows = []
    for n, rec in enumerate(seqs):
        seq = rec["sequence"] if isinstance(rec, dict) else rec
        L = len(seq)
        tokens = seq_to_init_tokens(steerer.tokenizer, seq).to(device)
        A = _steered_marginal_matrix(steerer, tokens, steer_fn, correct_fn,
                                     device).cpu().numpy()          # (L, 20) log-probs
        site_rng = np.random.default_rng(args.seed * 65537 + n)
        sites = site_rng.permutation(L)[:min(args.n_sites, L)]

        for site in sites:
            site = int(site)
            cur = seq[site]
            if cur not in AA20:
                continue
            cur_j = AA20.index(cur)
            cand_j = [j for j in range(20) if j != cur_j]
            dpll = np.array([A[site, j] - A[site, cur_j] for j in cand_j])
            gain = np.array([args.sigma * (w_vec[j] - w_vec[cur_j]) for j in cand_j])

            acts = torch.stack([
                torch.from_numpy(extractor.extract_single(
                    seq[:site] + AA20[j] + seq[site + 1:])).float().to(device)
                for j in cand_j])                                    # (19, L, d)

            row = {"host": args.host, "seq": n, "L": L, "site": site, "cur": cur,
                   "n_cand": len(cand_j),
                   "rho_dpll_gain": float(spearmanr(dpll, gain).statistic)}
            for shared_t in (True, False):
                var = "sharedt" if shared_t else "perpos"
                g = torch.Generator(device=device)
                g.manual_seed(args.seed * 7919 + n * 131 + site * 17 + int(shared_t))
                d_site, d_mean = candidate_losses(model, scaler, acts, site,
                                                  args.n_draws, shared_t, g)
                for tag, draws in (("site", d_site), ("mean", d_mean)):
                    loss = draws.mean(axis=0)
                    pre = f"{var}_{tag}_"
                    row.update({pre + k: val for k, val in dispersion(draws).items()})
                    row[pre + "snr"] = (row[pre + "between_sd"]
                                        / max(row[pre + "paired_sd"], 1e-12))
                    row[pre + "rho_dpll"] = float(spearmanr(loss, dpll).statistic)
                    row[pre + "rho_gain"] = float(spearmanr(loss, gain).statistic)
                    for k in K_ACCEPT:
                        row.update({pre + kk: vv for kk, vv
                                    in accept_overlap(loss, dpll, gain, k).items()})
            rows.append(row)
            print(f"  [{n + 1}/{len(seqs)}] site={site:3d} {cur} "
                  f"snr(site,sharedt)={row['sharedt_site_snr']:5.2f} "
                  f"snr(mean,sharedt)={row['sharedt_mean_snr']:5.2f} "
                  f"rho(L,dPLL)={row['sharedt_site_rho_dpll']:+.3f} "
                  f"rho(L,gain)={row['sharedt_site_rho_gain']:+.3f} "
                  f"nov5={row['sharedt_site_norm_overlap_k5']:+.3f} "
                  f"vetoed5={row['sharedt_site_prior_from_vetoed_k5']:.3f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"accept_reject_{args.host}.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)

    # ---- the three gates, printed as gates --------------------------------------------
    def col(name: str) -> np.ndarray:
        return np.array([r[name] for r in rows if r.get(name) is not None], dtype=float)

    print(f"\n{'=' * 78}\n==== {args.host}: accept/reject free checks, "
          f"{len(rows)} sites on {len(seqs)} proteins\n{'=' * 78}")
    print(f"{'variant':>16} {'between':>8} {'paired':>8} {'unpaired':>9} {'SNR':>6} "
          f"{'rho(L,dPLL)':>12} {'rho(L,gain)':>12} {'nov@5':>7} {'vetoed@5':>9}")
    for var in ("sharedt", "perpos"):
        for tag in ("site", "mean"):
            p = f"{var}_{tag}_"
            print(f"{var + '/' + tag:>16} {col(p + 'between_sd').mean():8.4f} "
                  f"{col(p + 'paired_sd').mean():8.4f} "
                  f"{col(p + 'noise_sd').mean():9.4f} "
                  f"{col(p + 'snr').mean():6.2f} "
                  f"{col(p + 'rho_dpll').mean():+12.3f} "
                  f"{col(p + 'rho_gain').mean():+12.3f} "
                  f"{col(p + 'norm_overlap_k5').mean():+7.3f} "
                  f"{col(p + 'prior_from_vetoed_k5').mean():9.3f}")
    print(f"\n  A1 (anything to accept on?): PASS needs SNR = between/paired > 1.")
    print(f"  A2 (not the host again?):    PASS needs |rho(L,dPLL)| well under §21.5's "
          f"-0.589 sequence-level value.")
    print(f"  A3 (admits what dPLL vetoes?): needs norm_overlap near 0 (a DIFFERENT set) "
          f"AND gain_prior > gain_host.")
    for k in K_ACCEPT:
        gp = col(f"sharedt_site_gain_prior_k{k}").mean()
        gh = col(f"sharedt_site_gain_host_k{k}").mean()
        ga = col(f"sharedt_site_gain_all_k{k}").mean()
        print(f"    k={k}: property gain  prior {gp:+.3f}  host {gh:+.3f}  "
              f"all candidates {ga:+.3f}  -> prior-host {gp - gh:+.3f}")
    print(f"\n  rho(dPLL, gain) = {col('rho_dpll_gain').mean():+.3f} -- §52's claim that "
          f"the host vetoes what the push wants, in this cell's own numbers.")
    print(f"  note: the accept set is the LOWEST loss. Absolute loss remains banned as a "
          f"quality metric (§19.3); this is a within-site paired ranking, which is the "
          f"one use that ban leaves open.")
    print(f"\n[acc] wrote {out}/accept_reject_{args.host}.csv")


if __name__ == "__main__":
    main()
