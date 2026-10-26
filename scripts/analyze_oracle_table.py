"""Screen the whole site-selection family offline, against the outcomes it proxies for.

Consumes `build_oracle_table.py`'s per-residue table and answers three questions in one
pass, none of which needs a generation or a folding job:

**1. Is the trade-off real at the residue level?** Every selection rule is a reallocation
of a fixed edit budget, so if the property a residue buys (`gain`) and the plausibility
rewriting it gives up (`cost`) are positively coupled across residues, no rule can improve
both axes -- it can only slide along a frontier, and a method that wins both has to change
the operator or the decoder instead. If they are uncoupled, a high-gain/low-cost quadrant
exists and selection alone can reach it. This is the one measurement that tells the two
apart, and it has never been made: §28-§39 compared rules to each other end-to-end, never
to the quantities they stand in for.

**2. Do the two existing proxies see either outcome?** `cos` (relatedness) and `dens`
(off_manifold) are reported against `gain` and `cost` side by side. The 2026-10-23 n=42
run measured `cos`-vs-gain (rho=-0.361) and `dens`-vs-gain (-0.038, null) but nothing
against cost, so "off_manifold picks cheap residues" -- the entire rationale for the rule
that wins +4.27 pLDDT -- is still an inference from the outcome rather than a measurement.

**3. Which rule would win, at matched budget?** For each rule, take its top-k per protein
and sum the REALISED gain and cost of exactly those positions. `gain` is already per-
residue-of-the-whole-protein (the 1/L is applied in the table), so a sum over k positions
is directly the expected whole-protein property change from editing them, comparable
across proteins of different length and across rules at the same k.

Reading the screen, and its one load-bearing limitation: it predicts the FIRST round's
edit, exactly, and nothing after it. Both decoders re-score after every edit -- gibbs
re-masks and re-forwards each round, beam rebuilds A for each beam member -- so a rule's
real trajectory is k sequential decisions on a changing protein, while this table is one
snapshot of the unedited one. That makes the screen a ranking device for which rules
deserve a GPU, not a predictor of their end-to-end numbers; a rule that looks good here
can still fail in the loop (and `relatedness` is the warning: it re-selects the same
handful of residues every round, 4 unique positions out of 130 at R4xT4, which is a
property of the loop that no single-snapshot table can show).

Correlations are computed WITHIN protein and then averaged over proteins, with a
bootstrap CI over proteins. Pooling residues across proteins instead would let
between-protein differences in length and mean steerability masquerade as a within-protein
association between the columns.

Usage:
    python scripts/analyze_oracle_table.py --tables oracle_gravy_a5_up.tsv,...  [--k-frac 0.1]
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import spearmanr, wilcoxon

#: Columns the rules rank on, and the outcome columns they are screened against.
PROXIES = ["cos", "dens", "conf"]
OUTCOMES = ["gain", "cost", "gain_vs_cur"]


def load(paths: List[Path]) -> Dict[str, Dict[str, np.ndarray]]:
    """-> {protein_key: {column: array}}. Keyed on (direction, init_id) because the two
    held-out sets number from 0 each, so `init_id` alone would merge an up protein with an
    unrelated down one."""
    per: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for p in paths:
        with open(p) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                key = f"{row['direction']}_{row['init_id']}"
                # Gain is re-signed TOWARD THE TARGET, so positive always means "this edit
                # moves the property the way this run is steering it". The table stores it
                # in raw Kyte-Doolittle, and `build_oracle_table` flips the steering vector
                # for `down` -- so down-steering buys NEGATIVE raw gain, and a rule that
                # maximises raw gain would pick the most counterproductive residues in
                # exactly half the data. Same convention as the project's `divergence`,
                # which lets the two directions pool. `cos` needs no flip (it is already
                # scored against the flipped vector) and `cost`/`dens` are direction-free.
                flip = -1.0 if row["direction"] == "down" else 1.0
                for c in PROXIES + OUTCOMES:
                    v = float(row[c])
                    per[key][c].append(v * flip if c in ("gain", "gain_vs_cur") else v)
    return {k: {c: np.asarray(v) for c, v in cols.items()} for k, cols in per.items()}


def boot_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple:
    """Percentile bootstrap over PROTEINS (the independent unit), not residues."""
    rng = np.random.default_rng(seed)
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    draws = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def rules(cols: Dict[str, np.ndarray], k: int, mu_grid: List[float],
          nu_grid: List[float]) -> Dict[str, np.ndarray]:
    """Each rule -> the indices of the k residues it would edit, on this protein.

    Sign conventions follow `run_steering.py` exactly: `relatedness` masks the LOWEST
    cosine (:738), `off_manifold` the HIGHEST GLP loss (:818), `confidence` the LOWEST
    p(current) (:762). `composite` is the normalised-rank sum with 1.0 = highest priority
    (:813-815), so it is reproduced here from the same orientation rather than re-derived.
    """
    n = len(cols["gain"])
    k = max(1, min(k, n))
    rank = lambda x: np.argsort(np.argsort(x)) / max(1, n - 1)   # 0..1, ascending
    prio_prop = 1.0 - rank(cols["cos"])      # most opposed to the target first
    prio_dens = rank(cols["dens"])           # least typical first
    out = {
        "relatedness": np.argsort(cols["cos"])[:k],
        "off_manifold": np.argsort(-cols["dens"])[:k],
        "confidence": np.argsort(cols["conf"])[:k],
        "composite_l1": np.argsort(-(prio_prop + 1.0 * prio_dens))[:k],
        # The proposed rules. `gain_max` is the pure version: edit where the steering
        # actually buys property, ignoring what it costs. `gain_minus_cost` prices the
        # damage in interpretable units -- mu is nats of pseudo-log-likelihood per unit of
        # GRAVY, unlike composite's dimensionless rank weight, which is why a mu sweep
        # means something and a lambda sweep did not.
        "gain_max": np.argsort(-cols["gain"])[:k],
        # The conjunctive rule: a two-threshold corner no lambda can reach, because the
        # rank-sum's level sets are straight lines and at lambda=1 they run parallel to
        # the data's principal axis. Falls back to pure gain when the corner is too thin
        # to fill the budget, so a thin corner shows up as "identical to gain_max"
        # instead of as a crash.
        "conjunctive": _conjunctive(cols, k),
    }
    for mu in mu_grid:
        out[f"gain-{mu:g}cost"] = np.argsort(-(cols["gain"] - mu * cols["cost"]))[:k]
    # The same trade against `dens` instead of `cost`. Needed because `cost` is nearly a
    # monotone function of `conf` (rho=+0.92 on the 2-protein smoke -- it is log p(current)
    # plus the entropy, so it almost IS the `confidence` score), and `confidence` is the
    # one rule measured to collapse into junk (§17.2). Cheap-by-pseudo-likelihood and
    # cheap-for-the-fold are not the same axis, and `dens` is the only damage proxy with
    # an end-to-end foldability win behind it (+4.27 pLDDT, §38.3).
    #
    # Blended on within-protein z-scores, not raw values: GLP loss and GRAVY-per-residue
    # have no common unit, so a raw weight would be an arbitrary scale and the grid would
    # not be comparable across proteins. In z units `nu` reads as "SD of property given up
    # per SD of typicality bought". High `dens` is the editable end (off_manifold masks the
    # highest loss), so it enters with a PLUS.
    z = lambda x: (x - x.mean()) / (x.std() + 1e-12)
    zg, zd = z(cols["gain"]), z(cols["dens"])
    for nu in nu_grid:
        out[f"zgain+{nu:g}zdens"] = np.argsort(-(zg + nu * zd))[:k]
    out["conjunctive_dens"] = _conjunctive_dens(cols, k)
    return out


def _conjunctive_dens(cols: Dict[str, np.ndarray], k: int) -> np.ndarray:
    """Two-threshold corner on (gain, dens): buys property AND sits where the prior says
    the residue is already atypical. Same fallback as `_conjunctive`, so a corner too thin
    to fill the budget reports as "identical to gain_max" rather than crashing."""
    gain, dens = cols["gain"], cols["dens"]
    ok = (gain >= np.quantile(gain, 2 / 3)) & (dens >= np.quantile(dens, 2 / 3))
    idx = np.flatnonzero(ok)
    if len(idx) >= k:
        return idx[np.argsort(-gain[idx])][:k]
    rest = np.setdiff1d(np.argsort(-gain), idx, assume_unique=False)
    return np.concatenate([idx, rest[: k - len(idx)]])


def _conjunctive(cols: Dict[str, np.ndarray], k: int) -> np.ndarray:
    gain, cost = cols["gain"], cols["cost"]
    gain_ok = gain >= np.quantile(gain, 2 / 3)
    cost_ok = cost <= np.quantile(cost, 1 / 3)
    idx = np.flatnonzero(gain_ok & cost_ok)
    if len(idx) >= k:
        return idx[np.argsort(-gain[idx])][:k]
    rest = np.setdiff1d(np.argsort(-gain), idx, assume_unique=False)
    return np.concatenate([idx, rest[: k - len(idx)]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True, help="comma-separated oracle TSVs")
    ap.add_argument("--k-abs", default="2,4,8",
                    help="edit budget as an ABSOLUTE number of sites, screened at each "
                         "value. This is T, the live grid's budget axis: the R x T cells "
                         "`plot_two_levers.CELLS` reads are R in {4,8,16} rounds of T in "
                         "{2,4,8} sites, and T is a count, not a fraction, so it cannot be "
                         "expressed as one across proteins of different length.")
    ap.add_argument("--k-frac", type=float, default=None,
                    help="budget as a fraction of L instead -- the SUPERSEDED 30x10% "
                         "regime's mask_fraction. Kept only for reading old cells; a value "
                         "here replaces the --k-abs grid.")
    ap.add_argument("--mu-grid", default="0,0.001,0.003,0.01,0.03",
                    help="gain_minus_cost's price on plausibility, in GRAVY per nat, as a "
                         "grid: one screened rule per value. mu=0 is gain_max by "
                         "construction and is kept in the grid as that identity check.")
    ap.add_argument("--nu-grid", default="0,0.25,0.5,1,2,4",
                    help="the (gain, dens) blend's weight, in SD of typicality bought per "
                         "SD of property given up. A SEPARATE grid from --mu-grid because "
                         "that one is in raw GRAVY-per-nat and these are z-scores: reusing "
                         "mu's 0.001-0.03 range here leaves the gain ranking untouched and "
                         "every row of the family reads as a duplicate of gain_max.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = [Path(p) for p in args.tables.split(",") if p.strip()]
    per = load(paths)
    keys = sorted(per)
    print(f"{len(keys)} proteins, {sum(len(c['gain']) for c in per.values())} residues\n")

    # --- 1 & 2: the proxies and the outcomes, within protein -------------------------
    print("Spearman, computed within protein then averaged (95% CI bootstrapped over proteins)")
    print(f"{'pair':<28} {'rho':>8}  {'95% CI':>18}  {'n>0':>6}")
    for a in PROXIES + ["gain"]:
        for b in OUTCOMES:
            if a == b:
                continue
            if a in OUTCOMES and OUTCOMES.index(a) >= OUTCOMES.index(b):
                continue                       # one direction per outcome-outcome pair
            rhos = np.array([spearmanr(per[k][a], per[k][b]).statistic for k in keys])
            rhos = rhos[np.isfinite(rhos)]
            lo, hi = boot_ci(rhos, seed=args.seed)
            star = "" if (lo <= 0 <= hi) else "  *"
            print(f"{a + ' vs ' + b:<28} {rhos.mean():>+8.3f}  [{lo:>+7.3f},{hi:>+7.3f}]  "
                  f"{(rhos > 0).sum():>3}/{len(rhos):<3}{star}")

    # --- quadrant occupancy ----------------------------------------------------------
    print("\nQuadrant occupancy (top-tercile gain AND bottom-tercile cost; 11.1% = independence)")
    occ = np.array([
        float(np.mean((c["gain"] >= np.quantile(c["gain"], 2 / 3))
                      & (c["cost"] <= np.quantile(c["cost"], 1 / 3))))
        for c in (per[k] for k in keys)])
    lo, hi = boot_ci(occ, seed=args.seed)
    print(f"  {occ.mean() * 100:.1f}%  [{lo * 100:.1f}%, {hi * 100:.1f}%]   "
          f"-> {'enriched' if lo > 1 / 9 else 'depleted' if hi < 1 / 9 else 'at independence'}")

    # --- 3: offline rule screen ------------------------------------------------------
    mu_grid = [float(m) for m in args.mu_grid.split(",") if m.strip()]
    nu_grid = [float(m) for m in args.nu_grid.split(",") if m.strip()]
    budgets = ([("frac", args.k_frac)] if args.k_frac
               else [("abs", int(t)) for t in str(args.k_abs).split(",") if t.strip()])
    for kind, b in budgets:
        _screen(per, keys, kind, b, mu_grid, nu_grid, args.seed)

    print("\nThe screen ranks ONE round's picks -- the live cells run R in {4,8,16} rounds "
          "of T sites\nand both decoders re-score between rounds, so at T it predicts the "
          "first round exactly\nand says which rules deserve a GPU, not what they will "
          "score over all R.")


def _screen(per, keys, kind: str, b, mu_grid: List[float], nu_grid: List[float],
            seed: int) -> None:
    budget = f"T={b} sites (one round of the live grid)" if kind == "abs" else f"k={b:.0%} of L"
    print(f"\n=== Rule screen at matched budget, {budget}. Sums over the selected residues:\n"
          f"  gain = expected whole-protein property change from editing exactly those\n"
          f"  cost = pseudo-log-likelihood given up (nats); NEGATIVE = the model prefers "
          f"a rewrite")
    print("`gain_max` is the ceiling on sum gain BY CONSTRUCTION, so the last column reads "
          "as how\nmuch of the available property each rule captures -- not as a contest "
          "it could win.")
    print(f"\n{'rule':<18} {'sum gain':>10} {'95% CI':>20} {'sum cost':>10} {'vs gain_max':>20}")
    sel_gain, sel_cost = {}, {}
    for k_prot in keys:
        c = per[k_prot]
        kk = b if kind == "abs" else max(1, round(b * len(c["gain"])))
        for name, idx in rules(c, kk, mu_grid, nu_grid).items():
            sel_gain.setdefault(name, []).append(float(c["gain"][idx].sum()))
            sel_cost.setdefault(name, []).append(float(c["cost"][idx].sum()))
    ref = np.asarray(sel_gain["gain_max"])
    for name in sel_gain:
        g, co = np.asarray(sel_gain[name]), np.asarray(sel_cost[name])
        lo, hi = boot_ci(g, seed=seed)
        if name == "gain_max":
            tag = "--"
        else:
            # Paired across proteins: every rule picks from the same residue set, so the
            # unpaired comparison would carry each protein's steerability as noise.
            d = g - ref
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            tag = f"{d.mean():+.4f} p={p:.1e}"
        print(f"{name:<18} {g.mean():>+10.4f} [{lo:>+8.4f},{hi:>+8.4f}] {co.mean():>+10.2f} {tag:>20}")


if __name__ == "__main__":
    main()
