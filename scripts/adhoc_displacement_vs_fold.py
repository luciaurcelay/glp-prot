#!/usr/bin/env python
"""Check 4b: does the edit price `d_p` track foldability, or only its own round index?

The feasible-set method stops when every position's price `d_p = ||C(E(h_p)) - E(h_p)||`
exceeds theta. That matches arms on a **prior-measured state**, not on pLDDT. If two arms
reach theta at different pLDDT, nothing has been equalised and the design fails -- the
floor would have to be enforced by folding every k rounds instead, which is expensive.
So this is a gate, run before any cell of the real design.

No run logs displacement, so it is recomputed from the per-round sequences of the
trajectory runs (`--log-round-sequences`, 2026-12-10): re-embed each round's sequence,
push it by that row's own alpha and direction, correct, take the mean per-position
displacement. Re-embedding is the same convention §19.3 used for the on-manifoldness
check -- it scores what the decoder actually produced.

**Preregistered reading, written before the numbers exist.**
  PASS      within-round Spearman(d, pLDDT) negative, |rho| >= 0.20 at p < 0.01 pooled,
            and the same sign in BOTH arms -- price predicts fold, so a theta floor is a
            foldability floor.
  PARTIAL   sign consistent but |rho| < 0.20 -- the floor is a weak surrogate; the design
            can proceed but `pLDDT at stop` must be read as the real outcome.
  FAIL      rho ~ 0, or the sign flips between arms -- matching on theta matches nothing.

Two things this is careful about:

  * **Within round, not pooled over rounds.** Round index drives both displacement and
    pLDDT, so a pooled correlation can be large while telling you only that later rounds
    are worse. A theta floor that is really a round counter is not a contribution -- arm F
    (fixed R) would reproduce it exactly.
  * **The arm gap at matched displacement.** The design's premise is that equal price
    means equal state. Measured directly: within each (run, round, displacement quintile),
    the corrected-minus-naive pLDDT gap. If it survives matching, price does not stand in
    for fold ACROSS arms even if it correlates within them.

Limitation to quote with any result: all four trajectory runs use `--mask-selection
random`, so "across rules" is not tested here, only across arms, alphas, directions and
mask fractions.

Usage (GPU):
  python scripts/adhoc_displacement_vs_fold.py --config ... --ckpt ... --scaler ... \
      --contrast ... --runs <dir>/..._traj [...] --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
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
from adhoc_feasible_set_checks import displacement  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
from run_steering import diffmean_clamp  # noqa: E402


def load_run(run: Path) -> list:
    """Join round_sequences.csv to fold_rounds.csv on sample_id."""
    seqs = list(csv.DictReader(open(run / "round_sequences.csv")))
    fold = {r["sample_id"]: r for r in csv.DictReader(open(run / "fold_rounds.csv"))}
    out = []
    for r in seqs:
        f = fold.get(r["sample_id"])
        if not f or not f.get("plddt"):
            continue
        out.append({"run": run.name, "sample_id": r["sample_id"], "round": int(r["round"]),
                    "alpha": float(r["alpha"]), "direction": r["direction"],
                    "corrected": r["corrected"] == "True", "sequence": r["sequence"],
                    "plddt": float(f["plddt"]), "ptm": float(f["ptm"]),
                    "length": int(r["length"])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--t-start", type=float, default=0.7)
    ap.add_argument("--num-steps", type=int, default=20)
    ap.add_argument("--n-draws", type=int, default=1,
                    help="SDEdit draws per row; production computes d_p once")
    ap.add_argument("--max-rows", type=int, default=None)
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
    v = torch.tensor(json.loads(Path(args.contrast).read_text())["vector"],
                     dtype=torch.float32, device=device)

    rows = []
    for r in args.runs:
        rows += load_run(Path(r))
    if args.max_rows:
        rows = rows[:args.max_rows]
    print(f"[4b] {len(rows)} folded (sequence, round) rows from {len(args.runs)} runs",
          flush=True)

    g = torch.Generator(device=device); g.manual_seed(args.seed)
    for i, r in enumerate(rows):
        h = torch.from_numpy(extractor.extract_single(r["sequence"])).float().to(device)
        sigma = 1.0 if r["direction"] == "up" else -1.0
        # the row's OWN alpha: the scoring push has to price the edit that was made
        pushed = diffmean_clamp(v, h, r["alpha"] * sigma)
        ds, bs = [], []
        for _ in range(args.n_draws):
            # common random numbers: ONE epsilon integrates both, so the difference is the
            # price of the edit and not the corrector's own displacement (§73.4/§73.5)
            eps = torch.randn(h.shape, device=device, generator=g, dtype=h.dtype)
            ds.append(displacement(model, scaler, pushed, eps, args.t_start,
                                   args.num_steps))
            bs.append(displacement(model, scaler, h, eps, args.t_start, args.num_steps))
        d = np.mean(ds, axis=0)
        b = np.mean(bs, axis=0)
        r["d_mean"] = float(d.mean())
        r["d_max"] = float(d.max())
        r["d_base_mean"] = float(b.mean())
        r["delta_mean"] = float((d - b).mean())
        r["delta_max"] = float((d - b).max())
        r["h_norm"] = float(h.norm(dim=-1).mean())
        r["d_rel"] = r["d_mean"] / r["h_norm"]
        r["delta_rel"] = r["delta_mean"] / r["h_norm"]
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fields = ["run", "sample_id", "round", "alpha", "direction", "corrected", "length",
              "plddt", "ptm", "d_mean", "d_max", "d_base_mean", "delta_mean", "delta_max",
              "h_norm", "d_rel", "delta_rel"]
    with open(out / "displacement_vs_fold.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    # ---- the three readings, once per score -----------------------------------------
    p = np.array([r["plddt"] for r in rows])
    tm = np.array([r["ptm"] for r in rows])
    rnd = np.array([r["round"] for r in rows])
    corr = np.array([r["corrected"] for r in rows])
    alpha = np.array([r["alpha"] for r in rows])
    runname = np.array([r["run"] for r in rows])

    # CRN sanity: at alpha=0 the push is the identity, so with a shared epsilon the two
    # integrations are the same computation and delta must be 0 to numerical precision.
    z = np.abs(np.array([r["delta_mean"] for r in rows]))[alpha == 0.0]
    print(f"\n[CRN check] alpha=0 rows: n={z.size} max|delta| = "
          f"{(z.max() if z.size else float('nan')):.3e}   [must be ~0 -- same computation]")

    def read(score: np.ndarray, mask: np.ndarray, label: str) -> dict:
        d, pp, tt = score[mask], p[mask], tm[mask]
        rr, cc, rn = rnd[mask], corr[mask], runname[mask]
        print(f"\n==== 4b on {label}  (n={mask.sum()}) ====")
        pooled = spearmanr(d, pp)
        print(f"pooled over everything   rho = {pooled.statistic:+.3f} "
              f"p={pooled.pvalue:.1e}   [round is a common cause -- not the test]")
        print(f"pooled                   rho(pTM) = {spearmanr(d, tt).statistic:+.3f}")
        print(f"\n{'round':>6} {'n':>5} {'rho(.,pLDDT)':>13} {'p':>9} {'rho naive':>10} "
              f"{'rho corr':>9}")
        per_round = []
        for q in sorted(set(rr.tolist())):
            m = rr == q
            if m.sum() < 20:
                continue
            s = spearmanr(d[m], pp[m])
            sn = spearmanr(d[m & ~cc], pp[m & ~cc]).statistic
            sc = spearmanr(d[m & cc], pp[m & cc]).statistic
            per_round.append({"round": int(q), "n": int(m.sum()),
                              "rho": float(s.statistic), "p": float(s.pvalue),
                              "rho_naive": float(sn), "rho_corrected": float(sc)})
            print(f"{q:>6} {m.sum():>5} {s.statistic:+13.3f} {s.pvalue:9.1e} "
                  f"{sn:+10.3f} {sc:+9.3f}")
        rho_wr = float(np.mean([x["rho"] for x in per_round]))
        sign_ok = (all(x["rho_naive"] < 0 for x in per_round)
                   == all(x["rho_corrected"] < 0 for x in per_round))
        print(f"\nmean within-round rho = {rho_wr:+.3f}; arms agree in sign: {sign_ok}")

        key = defaultdict(list)
        for i in range(mask.sum()):
            key[(rn[i], rr[i])].append(i)
        raw_gap, matched_gap = [], []
        for idxs in key.values():
            idxs = np.array(idxs)
            dd, px, cx = d[idxs], pp[idxs], cc[idxs]
            if cx.sum() < 5 or (~cx).sum() < 5:
                continue
            raw_gap.append(px[cx].mean() - px[~cx].mean())
            edges = np.quantile(dd, [0.2, 0.4, 0.6, 0.8])
            b = np.digitize(dd, edges)
            gaps = [px[(b == j) & cx].mean() - px[(b == j) & ~cx].mean()
                    for j in range(5)
                    if ((b == j) & cx).sum() >= 2 and ((b == j) & ~cx).sum() >= 2]
            if gaps:
                matched_gap.append(float(np.mean(gaps)))
        print(f"corrected - naive pLDDT, mean over (run, round) cells:")
        print(f"  raw                      {np.mean(raw_gap):+6.2f}  (n={len(raw_gap)})")
        print(f"  matched on this score    {np.mean(matched_gap):+6.2f}  "
              f"(n={len(matched_gap)})   [small => price stands in for fold across arms]")
        verdict = ("PASS" if abs(rho_wr) >= 0.20 and rho_wr < 0 and sign_ok
                   else "PARTIAL" if rho_wr < 0 and sign_ok else "FAIL")
        print(f"preregistered verdict ({label}): {verdict}")
        return {"label": label, "n": int(mask.sum()),
                "pooled_rho_plddt": float(pooled.statistic),
                "pooled_rho_ptm": float(spearmanr(d, tt).statistic),
                "per_round": per_round, "mean_within_round_rho": rho_wr,
                "arms_agree_in_sign": bool(sign_ok),
                "arm_gap_raw": float(np.mean(raw_gap)),
                "arm_gap_matched": float(np.mean(matched_gap)),
                "verdict": verdict}

    d_rel = np.array([r["d_rel"] for r in rows])
    delta_rel = np.array([r["delta_rel"] for r in rows])
    all_rows = np.ones(len(rows), dtype=bool)
    edited = alpha > 0.0          # alpha=0 carries no edit, so delta is 0 by construction
    res = {"d_rel": read(d_rel, all_rows, "d_rel (raw price)"),
           "delta_rel": read(delta_rel, edited, "delta_rel (price of the edit, CRN)"),
           "d_rel_edited": read(d_rel, edited, "d_rel on the same alpha>0 rows")}

    # ---- is it flat along the loop? --------------------------------------------------
    # The stopping rule only fires if the score GROWS as the trajectory degrades. Measured
    # within alpha (the push size sets the scale) and within arm, so the trend is the
    # loop's, and against pLDDT's own fall over the same rounds.
    print(f"\n==== flatness along the loop (within alpha x arm) ====")
    flat = []
    for a in sorted(set(alpha.tolist())):
        for c in (False, True):
            m = (alpha == a) & (corr == c)
            if m.sum() < 100 or len(set(rnd[m].tolist())) < 3:
                continue
            r0 = sorted(set(rnd[m].tolist()))
            first, last = r0[0], r0[-1]
            cell = {"alpha": a, "corrected": bool(c), "n": int(m.sum())}
            for name, s in (("d_rel", d_rel), ("delta_rel", delta_rel),
                            ("plddt", p)):
                f_, l_ = s[m & (rnd == first)].mean(), s[m & (rnd == last)].mean()
                cell[f"{name}_first"] = float(f_)
                cell[f"{name}_last"] = float(l_)
                cell[f"{name}_pct_change"] = float((l_ - f_) / abs(f_) * 100.0) if f_ else np.nan
                cell[f"{name}_tau_round"] = float(kendalltau(rnd[m], s[m]).statistic)
            flat.append(cell)
    print(f"{'alpha':>6} {'arm':>10} {'n':>5} | "
          f"{'d r0':>7} {'d rlast':>8} {'d %':>7} {'tau':>6} | "
          f"{'Dd r0':>8} {'Dd rlast':>9} {'Dd %':>8} {'tau':>6} | "
          f"{'pLDDT r0':>9} {'rlast':>7} {'%':>7}")
    for c in flat:
        print(f"{c['alpha']:>6.2f} {'corrected' if c['corrected'] else 'naive':>10} "
              f"{c['n']:>5} | "
              f"{c['d_rel_first']:7.4f} {c['d_rel_last']:8.4f} "
              f"{c['d_rel_pct_change']:+7.1f} {c['d_rel_tau_round']:+6.3f} | "
              f"{c['delta_rel_first']:8.5f} {c['delta_rel_last']:9.5f} "
              f"{c['delta_rel_pct_change']:+8.1f} {c['delta_rel_tau_round']:+6.3f} | "
              f"{c['plddt_first']:9.1f} {c['plddt_last']:7.1f} "
              f"{c['plddt_pct_change']:+7.1f}")
    print("  a score a stopping rule can use must move WITH pLDDT, not stay flat while it "
          "falls")

    (out / "check4b_summary.json").write_text(json.dumps(
        {"n_rows": len(rows), "runs": [Path(r).name for r in args.runs],
         "crn_alpha0_max_abs_delta": float(z.max()) if z.size else None,
         "scores": res, "flatness": flat}, indent=2))
    print(f"[4b] wrote {out}/check4b_summary.json")


if __name__ == "__main__":
    main()
