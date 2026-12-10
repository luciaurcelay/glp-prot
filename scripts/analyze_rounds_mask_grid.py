#!/usr/bin/env python
"""One table over a set of Exp B cells that differ only in rounds and/or mask fraction.

Reads the cells produced by `submit_rounds_ablation.sh` and `submit_mask_windows.sh`
alongside the anchor cells already on disk, and prints, per cell: the degeneracy rate, the
clean-row pLDDT/pTM, and the steering-attributable up-down divergence at each alpha.

Three conventions this script exists to keep (all of them CLAUDE.md rules that an ad-hoc
pandas snippet gets wrong):

  1. The degeneracy gate comes from `glp_plm.eval.steering_properties`, never a local copy
     -- the gate had seven copies once and one of them had drifted.
  2. Efficacy is `steering_attributable`: each row is differenced against ITS OWN arm's
     alpha=0 run on the same init, because the correction moves the property +1.15 ΔGRAVY
     with no steering at all. The raw corrected-vs-naive gap is not the quantity.
  3. pLDDT/pTM live in a separate `fold_confidence.csv` written by the fold stage, and the
     generation CSV's own plddt/ptm columns are EMPTY by design. Joining on
     (sample_id, direction, round(alpha,4), corrected) is mandatory; reading the generation
     CSV's columns silently yields zero rows (the SS21.2 trap).

Foldability is reported on clean rows only and the junk rate beside it, so a cell cannot
look good by having produced junk that the gate removed. `--natural` adds the folded
natural starting proteins as a reference row, which is what gives the pLDDT column a zero.

Usage:
    python scripts/analyze_rounds_mask_grid.py \
        --cell 1:0.10=runs/.../steering_diffmean_hydro_3a_random_gravy_r1_n20 \
        --cell 2:0.10=runs/.../steering_diffmean_hydro_kabl_random_gravy_r2_n20 \
        --natural runs/.../natural_starts_hydro
or let it find the standard gravy grid by convention:
    python scripts/analyze_rounds_mask_grid.py --auto
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import _bootstrap  # noqa: F401  (puts the repo root and InterPLM/ on sys.path)

from glp_plm.eval.steering_properties import is_degenerate_sequence

STEER_ROOT = Path("runs/uniref50_500m_4096_d24_steering")

#: (rounds, mask_fraction) -> run dir, for the cells that exist by convention. The anchors
#: come from SS28/step-3A and must NOT be regenerated; the others are written by
#: submit_rounds_ablation.sh and submit_mask_windows.sh.
AUTO_CELLS: Dict[Tuple[int, float], str] = {
    (1, 0.10): "steering_diffmean_hydro_3a_random_gravy_r1_n20",
    (10, 0.10): "steering_diffmean_hydro_3a_random_gravy_r10_n20",
    # r30 is the Exp B canon and was folded long before the grid existed, but it predates
    # the rounds-in-tag scheme so its leaf carries no `r30`. It was missing from this map,
    # which silently cut the rounds axis off at 10 -- the end of the axis where the
    # coverage law has to be checked for saturation (at 30x10% coverage is already 96%).
    (30, 0.10): "steering_diffmean_hydro_3a_random_gravy_n20",
    **{(k, 0.10): f"steering_diffmean_hydro_kabl_random_gravy_r{k}_n20"
       for k in (2, 3, 5, 7)},
    # The rest of the rectangle, filled by submit_mask_rectangle.sh. The fraction's TEXT
    # form is what the run directory carries (m025 / m05 / m20), so it is written out
    # rather than formatted from the float -- 0.20 tags m20 and 0.2 would tag m2.
    **{(k, frac): f"steering_diffmean_hydro_mwin_random_gravy_r{k}_{tag}_n20"
       for frac, tag in ((0.025, "m025"), (0.05, "m05"), (0.20, "m20"))
       for k in (1, 2, 3, 5, 7, 10, 30)},
    (20, 0.05): "steering_diffmean_hydro_mwin_random_gravy_r20_m05_n20",
}


def fold_key(row: dict) -> Tuple[str, str, float, str]:
    return (row["sample_id"], row.get("direction") or "up",
            round(float(row["alpha"]), 4), str(row["corrected"]))


def load_cell(run_dir: Path) -> List[dict]:
    """Generation rows with pLDDT/pTM joined in from the fold sidecar."""
    gen_csvs = sorted(run_dir.glob("expB_diffmean_*.csv")) or sorted(
        run_dir.glob("natural_starts.csv"))
    if not gen_csvs:
        raise SystemExit(f"{run_dir}: no generation CSV")
    rows = list(csv.DictReader(gen_csvs[0].open()))

    sidecar = run_dir / "fold_confidence.csv"
    conf = {}
    if sidecar.exists():
        for r in csv.DictReader(sidecar.open()):
            conf[fold_key(r)] = r
    for r in rows:
        hit = conf.get(fold_key(r))
        r["_plddt"] = hit.get("plddt") if hit else ""
        r["_ptm"] = hit.get("ptm") if hit else ""
    return rows


def mean(xs: List[float]) -> Optional[float]:
    return statistics.fmean(xs) if xs else None


def truthy(v) -> bool:
    return str(v) in ("True", "true", "1")


def attributable(rows: List[dict], prop_col: str) -> Dict[Tuple[float, bool], float]:
    """Per-(alpha, arm) up-down divergence, each row differenced against its own arm's
    alpha=0 run on the same init. Returns {} for a cell with no alpha grid (natural starts).
    """
    if not rows or prop_col not in rows[0]:
        return {}
    base = {(r["init_sequence_id"], r["direction"], truthy(r["corrected"])): float(r[prop_col])
            for r in rows if float(r["alpha"]) == 0.0}
    out: Dict[Tuple[float, bool], float] = {}
    alphas = sorted({float(r["alpha"]) for r in rows} - {0.0})
    for alpha in alphas:
        for arm in (False, True):
            per: Dict[str, List[float]] = {}
            for r in rows:
                if float(r["alpha"]) != alpha or truthy(r["corrected"]) != arm:
                    continue
                key = (r["init_sequence_id"], r["direction"], arm)
                if key not in base:
                    continue
                per.setdefault(r["direction"], []).append(float(r[prop_col]) - base[key])
            if "up" in per and "down" in per:
                out[(alpha, arm)] = mean(per["up"]) - mean(per["down"])
    return out


def fold_by_arm(clean: List[dict]) -> Dict[Tuple[bool, float], dict]:
    """{(corrected, alpha): {plddt, ptm, n}} over clean rows.

    Pooling the two arms' foldability hides the only thing the corrector can be charged
    for. SS19.2 is the reason this has to be per (arm, alpha) and not per arm: the
    correction's pLDDT cost is -0.012 pTM (p=0.43) at 30 rounds and -8.4 pLDDT
    (p=1.8e-35) at 5 rounds/T=0.5, and both are right -- at 30 rounds BOTH arms are on
    the decoder's floor, so there is nothing left for the correction to cost. A grid is
    the only way to see where between those points the cost appears, and an alpha=0 cell
    separates what the operator costs from what the steering costs.
    """
    out: Dict[Tuple[bool, float], dict] = {}
    for arm in (False, True):
        for alpha in sorted({float(r["alpha"]) for r in clean}):
            sel = [r for r in clean
                   if truthy(r["corrected"]) == arm and float(r["alpha"]) == alpha]
            pl = [float(r["_plddt"]) for r in sel if r["_plddt"]]
            pt = [float(r["_ptm"]) for r in sel if r["_ptm"]]
            if pl or pt:
                out[(arm, alpha)] = {"plddt": mean(pl), "ptm": mean(pt), "n": len(pl)}
    return out


def paired_fold_diff(clean: List[dict], alpha: float = 0.0,
                     metric: str = "_plddt", min_pairs: int = 6) -> Optional[dict]:
    """Corrected minus naive on `metric`, PAIRED on (init, direction), at one alpha.

    The general form of `corrector_cost` below, which is this at alpha=0 on pLDDT and is
    kept as the named entry point because that cell is the one SS19.2 argues about. Pulled
    out so the alpha axis can be plotted without a second copy of the pairing: SS51 found
    the sign of this quantity FLIPS with alpha (negative at alpha=0, positive at the top of
    the grid, pLDDT only -- pTM does not replicate it), so pooling over alpha cancels it
    and any figure that shows the cost has to show it per alpha.

    Returns mean, bootstrap 95% CI and a Wilcoxon p, or None under `min_pairs` pairs.
    """
    pairs: Dict[tuple, dict] = {}
    for r in clean:
        if float(r["alpha"]) != alpha or not r.get(metric):
            continue
        pairs.setdefault((r["init_sequence_id"], r["direction"]), {})[
            truthy(r["corrected"])] = float(r[metric])
    both = [(v[False], v[True]) for v in pairs.values() if True in v and False in v]
    if len(both) < min_pairs:
        return None
    import numpy as np
    from scipy.stats import wilcoxon
    d = np.array([b - a for a, b in both])
    rng = np.random.default_rng(0)
    boot = [float(rng.choice(d, d.size).mean()) for _ in range(5000)]
    return {"n": int(d.size), "mean": float(d.mean()),
            "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
            "p": float(wilcoxon(d).pvalue)}


def corrector_cost(clean: List[dict]) -> Optional[dict]:
    """The operator's clean-row pLDDT cost at alpha=0, PAIRED on (init, direction).

    Paired and at alpha=0 for two separate reasons. Paired because the arms are run on the
    same starting proteins and an unpaired difference of means throws that away; at alpha=0
    because the correction's drift exists with no steering at all (SS14.5/SS19.2), so a cost
    measured at alpha>0 silently bills the operator for what the steering did.

    Returns the mean, a bootstrap 95% CI and a Wilcoxon p, because the cost in this regime
    turns out to be smaller than its own noise -- and a point estimate alone invites a
    gain/cost ratio whose denominator is noise. An earlier version of this table printed
    exactly that ratio and made r2 look 7x better than r10 off a -0.1 pLDDT denominator.
    """
    return paired_fold_diff(clean, alpha=0.0, metric="_plddt")


def loss_by_arm(clean: List[dict]) -> Dict[Tuple[bool, float], Optional[float]]:
    """{(corrected, alpha): paired mean GLP diffusion loss, corrected minus naive}.

    PAIRED and differenced on purpose. SS19.3 bans absolute diffusion loss as a quality
    metric -- both arms score BELOW the real-activation baseline, so a low number does not
    mean "more protein-like" -- and SS30 extends that ban to within-trajectory monitoring.
    What survives is the within-alpha paired comparison, as an operator diagnostic: it says
    whether the correction moved the final activation toward the prior's own notion of
    typical, and nothing about whether that made a better protein.

    Keyed by (True, alpha) for the difference and (False, alpha) for the naive arm's own
    mean, so a caller can plot either and the difference is the one with a defined zero.
    """
    out: Dict[Tuple[bool, float], Optional[float]] = {}
    for alpha in sorted({float(r["alpha"]) for r in clean}):
        pairs: Dict[tuple, dict] = {}
        for r in clean:
            if float(r["alpha"]) != alpha or not r.get("diffusion_loss"):
                continue
            try:
                v = float(r["diffusion_loss"])
            except ValueError:
                continue
            pairs.setdefault((r["init_sequence_id"], r["direction"]), {})[
                truthy(r["corrected"])] = v
        both = [(v[False], v[True]) for v in pairs.values() if True in v and False in v]
        if both:
            # ("gap", alpha): the paired difference, the only form SS19.3 permits as a
            # judgement. ("abs", arm, alpha): the raw means, kept because a caller may
            # want to SHOW that the absolute value disagrees with everything else -- which
            # is an argument for the ban, not a use of the metric.
            out[("gap", alpha)] = mean([b - a for a, b in both])
            out[("abs", False, alpha)] = mean([a for a, _ in both])
            out[("abs", True, alpha)] = mean([b for _, b in both])
    return out


def summarise(run_dir: Path, prop_col: str) -> dict:
    rows = load_cell(run_dir)
    clean = [r for r in rows if not is_degenerate_sequence(r["sequence"])]
    return {
        "n": len(rows),
        "junk": 100.0 * (len(rows) - len(clean)) / len(rows) if rows else None,
        "plddt": mean([float(r["_plddt"]) for r in clean if r["_plddt"]]),
        "ptm": mean([float(r["_ptm"]) for r in clean if r["_ptm"]]),
        "n_folded": sum(1 for r in clean if r["_plddt"]),
        "eff": attributable(rows, prop_col),
        "fold_arm": fold_by_arm(clean),
        "cost": corrector_cost(clean),
        "loss_arm": loss_by_arm(clean),
        # Mean composition distance (pp from the natural amino-acid distribution) per
        # (arm, alpha). This is the damage itself rather than a model's opinion of it,
        # which is why it is the one cost axis that strong steering cannot flatter.
        "comp_arm": {
            (arm, a): mean([float(r["composition_distance"]) for r in clean
                            if truthy(r["corrected"]) == arm
                            and float(r["alpha"]) == a
                            and r.get("composition_distance")])
            for arm in (False, True)
            for a in sorted({float(r["alpha"]) for r in clean})},
    }


def fmt(v, spec: str) -> str:
    return "--" if v is None else format(v, spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", default=[],
                    help="rounds:fraction=<run dir>, repeatable")
    ap.add_argument("--auto", action="store_true",
                    help="use the conventional gravy grid (skipping cells not on disk)")
    ap.add_argument("--natural", help="folded natural-starts dir, printed as the zero row")
    ap.add_argument("--property", default="gravy")
    args = ap.parse_args()

    prop_col = f"delta_{args.property}"
    cells: List[Tuple[int, float, Path]] = []
    if args.auto:
        for (k, frac), name in sorted(AUTO_CELLS.items()):
            path = STEER_ROOT / name
            if path.exists():
                cells.append((k, frac, path))
            else:
                print(f"[grid] skipping {k}x{frac:.3f}: {path} not on disk")
    for spec in args.cell:
        grid, _, path = spec.partition("=")
        k, _, frac = grid.partition(":")
        cells.append((int(k), float(frac), Path(path)))
    if not cells:
        raise SystemExit("nothing to do: pass --auto or --cell")

    alphas_seen: List[float] = []
    results = []
    for k, frac, path in sorted(cells):
        s = summarise(path, prop_col)
        s.update(k=k, frac=frac, path=path)
        results.append(s)
        for (alpha, _) in s["eff"]:
            if alpha not in alphas_seen:
                alphas_seen.append(alpha)
    alphas_seen.sort()

    head = (f"{'k':>3} {'mask':>6} {'budget':>7} {'cover':>6} {'junk%':>6} "
            f"{'pLDDT':>6} {'pTM':>6} {'nfold':>6}")
    for alpha in alphas_seen:
        head += f" {'a'+format(alpha,'g')+'nai':>8} {'a'+format(alpha,'g')+'cor':>8}"
    print()
    if args.natural:
        nat = summarise(Path(args.natural), prop_col)
        print(f"{'nat':>3} {'--':>6} {'--':>7} {'--':>6} {fmt(nat['junk'],'.1f'):>6} "
              f"{fmt(nat['plddt'],'.1f'):>6} {fmt(nat['ptm'],'.3f'):>6} "
              f"{nat['n_folded']:>6}   <- natural starting proteins (the zero)")
    print(head)
    for s in results:
        k, frac = s["k"], s["frac"]
        cover = 100.0 * (1.0 - (1.0 - frac) ** k)
        line = (f"{k:>3} {frac:>6.3f} {k*frac:>7.2f} {cover:>5.0f}% "
                f"{fmt(s['junk'],'.1f'):>6} {fmt(s['plddt'],'.1f'):>6} "
                f"{fmt(s['ptm'],'.3f'):>6} {s['n_folded']:>6}")
        for alpha in alphas_seen:
            line += (f" {fmt(s['eff'].get((alpha, False)),'+.3f'):>8}"
                     f" {fmt(s['eff'].get((alpha, True)),'+.3f'):>8}")
        print(line)
    # ---- the four surfaces, per cell ----
    #
    # The question this answers: is there an operating region where the density corrector
    # earns its cost? It cannot be read off the pooled table above, because that charges
    # the correction nothing (both arms averaged together) and because the property gain
    # and the foldability cost live in different columns at different alphas.
    #
    # Each row is ONE cell. `prop` is the steering-attributable up-down divergence at the
    # largest alpha; `pLDDT` is clean-row mean at alpha=0, i.e. the OPERATOR's cost with no
    # steering in it (SS19.2's point: the correction's drift is present at alpha=0, so a
    # cost measured at alpha=5 silently includes what the steering did). `gain/cost` is the
    # property the correction buys per pLDDT point it spends -- the only number that can
    # have an optimum, and meaningless where the cost is negative (the correction is free
    # there, which is itself the finding, not a divide-by-zero).
    amax = alphas_seen[-1] if alphas_seen else None
    if amax is not None:
        print("\n=== the four surfaces (property at alpha=%g, pLDDT at alpha=0)" % amax)
        print(f"{'k':>3} {'mask':>6} {'cover':>6} "
              f"{'propNai':>8} {'propCor':>8} {'dProp':>7} "
              f"{'plddtNai':>9} {'plddtCor':>9} {'dpLDDT':>7} {'95% CI':>16} {'p':>6}")
        for s in results:
            k, frac = s["k"], s["frac"]
            cover = 100.0 * (1.0 - (1.0 - frac) ** k)
            pn, pc = s["eff"].get((amax, False)), s["eff"].get((amax, True))
            fn = s["fold_arm"].get((False, 0.0), {}).get("plddt")
            fc = s["fold_arm"].get((True, 0.0), {}).get("plddt")
            dp = (pc - pn) if (pn is not None and pc is not None) else None
            c = s["cost"]
            ci = f"[{c['lo']:+.2f},{c['hi']:+.2f}]" if c else "--"
            tag = ""
            if c and c["lo"] <= 0.0 <= c["hi"]:
                tag = "  <- cost not distinguishable from 0"
            print(f"{k:>3} {frac:>6.3f} {cover:>5.0f}% "
                  f"{fmt(pn,'+.3f'):>8} {fmt(pc,'+.3f'):>8} {fmt(dp,'+.3f'):>7} "
                  f"{fmt(fn,'.1f'):>9} {fmt(fc,'.1f'):>9} "
                  f"{(format(c['mean'],'+.2f') if c else '--'):>7} {ci:>16} "
                  f"{(format(c['p'],'.3f') if c else '--'):>6}{tag}")
        print("\ndProp = corrected - naive property divergence (what the corrector buys).")
        print("dpLDDT = corrected - naive clean pLDDT at alpha=0, PAIRED on (init,direction):")
        print("  what the OPERATOR costs with no steering mixed in, with a bootstrap 95% CI")
        print("  and a Wilcoxon p. No gain/cost ratio is printed on purpose -- where the CI")
        print("  spans 0 the denominator is noise and any ratio is an artifact of it.")

    print("\nbudget = rounds x mask fraction (edits per residue); cover = 1-(1-f)^k, the "
          "expected fraction of positions touched at least once (masking is WITH "
          "replacement).\nEfficacy columns are steering-attributable up-down divergence in "
          f"Δ{args.property}, naive / corrected.\npLDDT and pTM are clean rows only; read "
          "them against the junk% beside them.")


if __name__ == "__main__":
    main()
