#!/usr/bin/env python
"""Is the property/foldability trade a straight line, or does it bend?

The question this answers, and the reason it runs before any new cell: every method in
this repo picks edits by BUDGET + RANKING RULE, and the trade-off between how much the
property moves and how badly the protein folds falls out wherever it falls. A price-based
heuristic (spend an edit only while its property gain beats its naturalness cost) is only
worth building if that trade has a KNEE -- a region where the exchange rate is cheap and
beyond which it turns expensive. If the frontier is straight, a price just slides along
the single curve §17.6 already mapped and buys nothing.

The axis is the one §17.5 identified as the lever: residues actually edited
(`sites_unique`, measured, not 1-(1-f)^k). Three columns per cell:

    edits    mean distinct residues rewritten, clean rows
    efficacy steering-attributable up-down divergence (per arm, vs its own alpha=0)
    fold     clean-row pLDDT and pTM

Linear vs log fits of fold on edits, and of efficacy on edits, decide the shape. The
diagnostic that matters for a price rule is the RATIO of the two marginal rates --
d(efficacy)/d(edit) over d(fold)/d(edit) -- as a function of how many edits have been
spent. A rising ratio means early edits are cheap and late ones are not, which is what a
stopping rule can exploit.

Conventions kept (all CLAUDE.md rules an ad-hoc snippet gets wrong): the gate comes from
`glp_plm.eval.steering_properties`; efficacy is steering-attributable; pLDDT/pTM come from
the fold sidecar, never the generation CSV's empty columns; cells with no fold are
reported, not silently dropped (§37).

Usage:
    python scripts/adhoc_edit_price_curve.py
    python scripts/adhoc_edit_price_curve.py --alpha 5 --arm corrected
"""
from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import _bootstrap  # noqa: F401

from analyze_rounds_mask_grid import (AUTO_CELLS, STEER_ROOT, attributable,
                                      load_cell, truthy)
from glp_plm.eval.steering_properties import is_degenerate_row


def norep_cells() -> Dict[Tuple[int, float], str]:
    """The without-replacement grid, imported rather than restated where possible."""
    try:
        from plot_matched_efficacy import NOREP_CELLS
        return dict(NOREP_CELLS)
    except Exception:
        return {}


def hre_cells() -> Dict[str, str]:
    """Huang-regime cells (R x T absolute sites) for the low-edit end of the axis.

    Keyed by the leaf's own (rule, R, T) as a string. An earlier version built a numeric
    key out of `hash(rule)`, which is salted per process: two rules could collide and
    silently drop up to 9 cells between runs of the same script (54 -> 45). The x axis is
    the MEASURED `sites_unique`, so no key is ever used arithmetically.
    """
    out = {}
    for rule in ("random", "off_manifold", "relatedness"):
        for k in (4, 8, 16):
            for t in (2, 4, 8):
                out[f"hre:{rule}:{k}:{t}"] = (
                    f"steering_diffmean_hydro_hre_{rule}_gravy_r{k}_t{t}_n20")
    return out


def cell_rows(path: Path) -> Optional[dict]:
    """One cell -> {edits, comp, by (alpha, arm): efficacy, fold}."""
    if not path.is_dir():
        return None
    try:
        rows = load_cell(path)
    except SystemExit:
        return None
    if not rows or "delta_gravy" not in rows[0]:
        return None
    eff = attributable(rows, "delta_gravy")
    clean = [r for r in rows if not is_degenerate_row(r)]
    out: Dict[Tuple[float, bool], dict] = {}
    for (alpha, arm), e in eff.items():
        sel = [r for r in clean
               if abs(float(r["alpha"]) - alpha) < 1e-9 and truthy(r["corrected"]) == arm]
        pl = [float(r["_plddt"]) for r in sel if r["_plddt"]]
        pt = [float(r["_ptm"]) for r in sel if r["_ptm"]]
        ed = [float(r["sites_unique"]) for r in sel if r.get("sites_unique")]
        if not pl or not ed:
            continue
        out[(alpha, arm)] = dict(
            efficacy=e, plddt=statistics.fmean(pl), ptm=statistics.fmean(pt) if pt else None,
            edits=statistics.fmean(ed), n=len(pl),
            comp=statistics.fmean([float(r["composition_distance"]) for r in sel
                                   if r.get("composition_distance")] or [float("nan")]))
    return out or None


def ols(x: List[float], y: List[float]) -> Tuple[float, float, float]:
    """(slope, intercept, r) by hand -- numpy is available but this is 2 columns."""
    n = len(x)
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    slope = sxy / sxx if sxx else float("nan")
    r = sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")
    return slope, my - slope * mx, r


def fit_pair(label: str, x: List[float], y: List[float]) -> None:
    lin = ols(x, y)
    log = ols([math.log(max(a, 0.5)) for a in x], y)
    better = "log" if abs(log[2]) > abs(lin[2]) else "linear"
    print(f"  {label:<22} linear r={lin[2]:+.3f}  log r={log[2]:+.3f}"
          f"   -> {better} fits better")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--arm", choices=("naive", "corrected"), default="corrected")
    args = ap.parse_args()
    arm = args.arm == "corrected"

    cells = {**{str(k): v for k, v in AUTO_CELLS.items()}, **{str(k): v for k, v in norep_cells().items()}, **hre_cells()}
    pts, missing = [], []
    for key, leaf in sorted(cells.items()):
        got = cell_rows(STEER_ROOT / leaf)
        if got is None:
            missing.append(leaf)
            continue
        hit = got.get((args.alpha, arm))
        if hit:
            pts.append((leaf, hit))

    print(f"alpha={args.alpha:g}  arm={args.arm}   cells with fold+efficacy: {len(pts)}"
          f"   (no usable data: {len(missing)})")
    if len(pts) < 8:
        print("too few cells to fit a shape")
        for leaf in missing[:10]:
            print("   missing:", leaf)
        return

    pts.sort(key=lambda p: p[1]["edits"])
    print(f"\n{'cell':<58} {'edits':>6} {'eff':>7} {'pLDDT':>7} {'pTM':>6} {'comp':>6} {'n':>4}")
    for leaf, d in pts:
        print(f"{leaf[-58:]:<58} {d['edits']:6.1f} {d['efficacy']:+7.3f} "
              f"{d['plddt']:7.1f} {(d['ptm'] or float('nan')):6.3f} {d['comp']:6.1f} {d['n']:4d}")

    E = [d["edits"] for _, d in pts]
    F = [d["efficacy"] for _, d in pts]
    P = [d["plddt"] for _, d in pts]
    T = [d["ptm"] for _, d in pts if d["ptm"] is not None]
    Et = [d["edits"] for _, d in pts if d["ptm"] is not None]

    print("\nshape of each axis against residues edited:")
    fit_pair("efficacy ~ edits", E, F)
    fit_pair("pLDDT ~ edits", E, P)
    if len(T) > 7:
        fit_pair("pTM ~ edits", Et, T)

    print("\nthe frontier itself (pLDDT against efficacy):")
    fit_pair("pLDDT ~ efficacy", F, P)

    print("\nexchange rate by edit-budget tercile"
          "  (efficacy gained per pLDDT lost, within-tercile slopes):")
    k = max(3, len(pts) // 3)
    for name, lo, hi in (("cheapest", 0, k), ("middle", k, 2 * k), ("dearest", 2 * k, len(pts))):
        sub = pts[lo:hi]
        if len(sub) < 3:
            continue
        e = [d["edits"] for _, d in sub]
        de = ols(e, [d["efficacy"] for _, d in sub])[0]
        dp = ols(e, [d["plddt"] for _, d in sub])[0]
        rate = de / -dp if dp < 0 else float("inf")
        print(f"  {name:<9} edits {min(e):5.0f}-{max(e):5.0f}"
              f"   d(eff)/d(edit)={de:+.5f}   d(pLDDT)/d(edit)={dp:+.4f}"
              f"   eff per pLDDT = {rate:+.4f}")


if __name__ == "__main__":
    main()
