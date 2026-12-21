#!/usr/bin/env python
"""4.2's figure: at matched property, which arm folds better?

The trade-off plane, one panel per host: x is the property gain the arm actually achieved,
y is how well its output folds, and each arm's points are its edit budgets (1 / 2.5 / 5 /
10 % of L per round x 10 rounds; 1% ran only for the two 1B-prior families, so the 8M/500M
panel has three points and the others four). Both axes use the statistic the rest of the
branch uses -- per-init, direction-signed, differenced against the arm's own alpha=0 row
for the property, degenerate rows gated, bootstrapped over the shared init proteins.

WHY THIS AND NOT A BUDGET-MATCHED BAR. The correction's effect IS efficacy, so at a matched
budget the two arms have not moved the same distance and their foldability is not
comparable (that is why 60.3's selector contrasts could be read budget-matched -- their
efficacy was null in every cell -- and this one cannot). The comparison has to be read
HORIZONTALLY: find where the baseline reaches the property the corrected arm reached, and
compare y there. The script prints that crossing and draws it.

WHAT WOULD MAKE IT A RESULT. The budget is what destroys structure (60.1: nine (R,T) cells
collapse onto one monotone curve per host). The corrected arm reaches a given property with
fewer edits, so IF foldability is a function of the budget alone, the saving should come
back as pLDDT and the corrected curve should sit ABOVE the baseline's at equal x. If the
two curves lie on top of each other, the decoding loop's fixed point ate the saving, which
is 13's finding 5 with a new measurement behind it.

THE BASELINE IS NOT MONOTONE IN PROPERTY AT 650M (+0.044 / +0.053 / +0.003 / +0.209 over
the four budgets), so a crossing is interpolated only between the two points that bracket
the target; outside that span the script refuses rather than extrapolating.

WHAT THE 1% CELL DID TO THIS FIGURE, because it changed every number without changing a
method. Two separate effects, and they are easy to conflate:
  1. It MOVED THE ANCHOR at 8M/1B, where the correction does out-steer the baseline at 1%.
     The tie is read off the arm's cheapest valid cell, so the correction went from +11.25
     (anchored 2.5%) to +13.90 (anchored 1%) and GPS-0 from +12.76 to +4.32. Same data,
     different anchor: `load_deltas` prints every anchor's number for exactly this reason.
     At 650M the 1% cell is INVALID as an anchor -- the correction reaches +0.033 there
     against the baseline's +0.044 at the same 13 edits (59.4: the correction is
     all-or-nothing in dose, and at 1% it has not switched on) -- so those two ties stay
     anchored at 2.5% and their point estimates are unchanged.
  2. It ADDED A POINT TO THE BASELINE CURVE, which widened every interval, anchor moved or
     not. 650M's correction tie is still +7.99 and its 99% CI went from [+1.89, +13.64] to
     [-1.16, +13.55]: with four non-monotone baseline points a bootstrap draw's crossing
     jumps between brackets far more often. NOTHING on this figure now excludes zero at
     99%, where three of five ties did before. That is the cheap baseline point making the
     crossing ambiguous, NOT a new measurement contradicting the old one.

Single seed per cell. 61 puts the between-run SD of the foldability contrast at 2.31 pLDDT,
drawn as a bar, because a vertical gap smaller than that is not a result.

Usage (CPU, no queue; needs fold_confidence.csv in every cell):
  python scripts/plots/plot_matched_property.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from glp_plm.experiments import style  # noqa: E402
from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_nu_tradeoff import bootstrap, ci  # noqa: E402
from plot_cell_tradeoff_by_alpha import per_init_at  # noqa: E402
from plot_alpha7_families import BASE, GPS_BASE, GPS_0  # noqa: E402
from plot_c1_property import ALPHA, CELLS as C1_CELLS, HOSTS_ALL, SEED_SD, _frame  # noqa: E402

#: C1's three budgets plus the 1% cell (chain_dose_f1.sh, 13.0 mean edits measured). Only
#: the two 1B-prior families ran 1%; the 8M/500M panel keeps its three cells, because
#: host_frames / cell_point skip a cell whose run dirs are absent. Extended here rather
#: than in C1's list so C1's published figure is untouched.
CELLS = [("1%", "r10_f1_n20", 13)] + list(C1_CELLS)

#: 61.1, foldability axis. The property axis's own SD is SEED_SD.
SEED_SD_PLDDT = 2.31

#: EVERY interval on this figure is a 99% CI, and every verdict on it is the 1% rule.
#: 29 preregistered p<0.01 for the selection axis, and this figure's own selection
#: contrast (GPS-0 minus the correction) was first read off 95% intervals and reported as
#: a budget-monotone effect that does NOT survive 1% -- all three of its intervals cross
#: zero at 99%, and Holm over the ten pLDDT cells passes none of them. Drawing 95% here
#: while judging at 1% elsewhere is how that happened, so the figure moved to the rule.
CI_Q = (0.5, 99.5)
CI_LABEL = "99%"
#: The level the verdicts use, stated wherever a verdict is printed.
ALPHA_LEVEL = 0.01

#: Which run-dir leaf each arm lives in. BASE and GPS_BASE share the `random` cell and
#: differ only by the `corrected` column inside it; GPS_0 is a DIFFERENT cell, because the
#: site rule is a generation-time flag. This mapping is the whole reason the figure could
#: not show GPS-0 before: `host_frames` and `load_plane` had "random" hardcoded in the
#: leaf, so the off_manifold cells were never opened.
#:
#: NAMING TRAP, kept explicit because it has misled a reading of this figure already:
#: `GPS_BASE` is NOT GPS-0. It is `random|corrected` -- the correction WITHOUT the density
#: site selection. GPS-0 (46) is the conjunction `off_manifold|corrected`.
ARM_RULE = {BASE: "random", GPS_BASE: "random", GPS_0: "off_manifold"}
#: The run-dir token naming the masking FAMILY, between the property and the site rule.
#: "hre" is the with-replacement dose family every figure published off this module uses,
#: so the default keeps those byte-identical. The no-replacement family -- the schedule
#: Huang et al. 4.1.1 actually specify, and the one SS5.1 reports -- is "mwin". Rebound
#: like CELLS and PROP; see plot_so3_matched_efficacy_8m.py --schedule.
RULE_TOKEN = "hre"
#: The arms every panel must have, or there is no matched-property read at all.
REQUIRED_ARMS = (BASE, GPS_BASE)
#: Drawn and tied against the BASE curve, in this order. GPS_0 is optional per host: the
#: 8M/500M family never ran an off_manifold dose grid, so that panel keeps two arms.
TARGET_ARMS = (GPS_BASE, GPS_0)
#: (arm, legend label, linestyle, marker).
ARM_STYLE = {BASE: ("baseline (random + naive)", ":", "D"),
             GPS_BASE: ("+ GLP correction (random sites)", "-", "o"),
             GPS_0: ("GPS-0 (+ density site selection)", "-", "s")}
#: Drawn at the end of each path, so an arm can be identified without matching a marker
#: shape against a legend.
SHORT = {BASE: "baseline", GPS_BASE: "correction", GPS_0: "GPS-0"}


#: WHICH PROPERTY THE LOADERS READ, as (run-dir property token, contrast/csv token, axis
#: label). The run dir is `steering_diffmean_<token>_hre_<rule>_<contrast>_<cell><tag>`
#: and the rows are `expB_diffmean_<contrast>.csv`; for hydrophobicity the two tokens
#: DIFFER (`hydro` names the steering run, `gravy` the contrast) which is why this is a
#: pair and not one string. Default is gravy, so every figure that was published off this
#: module is byte-identical; `plot_so3_matched_efficacy_2x3.py` rebinds it per column the
#: same way the SO3 script rebinds CELLS and HOSTS_ALL.
#:
#: The property axis itself needs no switch: `per_init_prop` reads `delta_prop`, the
#: column run_steering writes for whichever property was steered.
PROP = ["hydro", "gravy", "dGRAVY"]


def arm_frame(root: str, frag: str, tag: str, arm: str):
    """The per-init frame at ALPHA for one arm of one cell, or None if unusable."""
    run = (f"{root}/steering_diffmean_{PROP[0]}_{RULE_TOKEN}_{ARM_RULE[arm]}"
           f"_{PROP[1]}_{frag}{tag}")
    if not os.path.isdir(run):
        return None
    d = load_prop(run, PROP[1], arm != BASE)
    if d is None or ALPHA not in set(d["alpha"].astype(float)):
        return None
    pi = per_init_at(d, ALPHA)
    # A cell whose folds have not landed has an all-NaN plddt column; including it would
    # put a point at nan and silently drop the arm's whole line.
    if not len(pi) or not np.isfinite(pi["plddt"].to_numpy(float)).any():
        return None
    return pi


def host_frames(root: str, tag: str, arms=REQUIRED_ARMS):
    """{(cell label, arm): per-init frame at ALPHA} for every cell of one host with folds.

    A cell is included only if EVERY requested arm is usable in it, so the joint bootstrap
    below always resamples one shared set of init proteins across arms and cells.
    """
    frames, meta = {}, {}
    for clabel, frag, edits in CELLS:
        got = {}
        for arm in arms:
            pi = arm_frame(root, frag, tag, arm)
            if pi is None:
                got = {}
                break
            got[arm] = pi
        if len(got) == len(arms):
            for arm, pi in got.items():
                frames[(clabel, arm)] = pi
            meta[clabel] = edits
    return frames, meta


def joint_draws(frames: dict, n_boot: int, seed: int):
    """One coherent resample of the init proteins, applied to EVERY cell and arm.

    Each cell is bootstrapped separately elsewhere on this branch, which is fine for a
    within-cell contrast. The matched-property read spans cells -- it compares the
    corrected arm in one cell against an interpolation through the baseline in two others
    -- so its interval is only honest if all of them move together under one resample.
    """
    shared = None
    for d in frames.values():
        shared = d.index if shared is None else shared.intersection(d.index)
    shared = np.array(sorted(shared))
    cols = {k: v.loc[shared, ["eff", "plddt"]].to_numpy(float) for k, v in frames.items()}
    means = {k: np.nanmean(v, axis=0) for k, v in cols.items()}
    rng = np.random.default_rng(seed)
    draws = {k: np.empty((n_boot, 2)) for k in cols}
    for b in range(n_boot):
        idx = rng.integers(0, len(shared), len(shared))
        for k, v in cols.items():
            draws[k][b] = np.nanmean(v[idx], axis=0)
    return shared, means, draws


def anchor_cells(means, meta, target: str):
    """The cells, cheapest first, where a matched-property tie is DEFINED for `target`.

    A cell qualifies only if the arm's property gain there exceeds the BASELINE's gain in
    that same cell. Otherwise the arm steered less than the baseline did at equal budget,
    so there is no budget saving to cash in and the "crossing" lands at a budget cheaper
    than any cell that ran -- the tie would then be reading interpolation noise between
    two baseline points, not a saving. This is what the 1% cell forced: at 650M the
    correction reaches +0.033 where the baseline reaches +0.044 at the same 13 edits (59.4,
    the correction is all-or-nothing in dose -- at 1% it has not switched on), and
    anchoring there turned 650M's +7.99 into +0.35.

    The condition is read off the PROPERTY axis only, never off pLDDT: it is a validity
    check on the statistic, not a choice among outcomes. Every anchor's number is printed
    regardless, so the drawn one can be checked against the ones that were not drawn.
    """
    out = []
    for c in sorted(meta, key=lambda c: meta[c]):
        if (c, target) in means and means[(c, target)][0] > means[(c, BASE)][0]:
            out.append(c)
    return out


def matched_delta(means, draws, meta, n_boot: int, target: str = GPS_BASE, anchor=None):
    """(delta pLDDT at matched property, CI, edit ratio, n usable draws) or None.

    The target is `target`'s property at the `anchor` cell; the baseline is interpolated
    between the two of its cells that bracket that property. Draws with no bracketing pair
    are dropped and counted, never extrapolated.

    ANCHORING CAVEAT, and it bites GPS-0 at 650M. The anchor is the cheapest VALID cell
    (`anchor_cells`) because that is where the corrected arm's budget saving is largest.
    GPS-0's 650M foldability advantage, though, grows with the budget (-3.1 / -2.7 / +1.9
    pLDDT against `random|corrected` at 2.5 / 5 / 10%), so anchoring low reads GPS-0 at its
    worst there and its matched-property number collapses. That is a property of this
    statistic, not a second finding: quote it with the per-budget column beside it, and
    with the per-anchor column `load_deltas` prints.
    """
    cells = sorted(meta, key=lambda c: meta[c])
    if len(cells) < 2:
        return None
    lo = anchor if anchor is not None else cells[0]
    if lo not in meta:
        return None

    def cross(points, target):
        pts = sorted(points)
        for (x0, y0, e0), (x1, y1, e1) in zip(pts, pts[1:]):
            if x0 <= target <= x1 and x1 > x0:
                t = (target - x0) / (x1 - x0)
                return (y0 + t * (y1 - y0),
                        float(np.exp(np.log(e0) + t * (np.log(e1) - np.log(e0)))))
        return None

    pt = cross([(means[(c, BASE)][0], means[(c, BASE)][1], meta[c]) for c in cells],
               means[(lo, target)][0])
    if pt is None:
        return None
    delta = means[(lo, target)][1] - pt[0]
    ratio = pt[1] / meta[lo]

    ds = []
    for b in range(n_boot):
        q = cross([(draws[(c, BASE)][b, 0], draws[(c, BASE)][b, 1], meta[c]) for c in cells],
                  draws[(lo, target)][b, 0])
        if q is not None:
            ds.append(draws[(lo, target)][b, 1] - q[0])
    if len(ds) < 0.5 * n_boot:
        print(f"  WARNING: only {len(ds)}/{n_boot} draws bracket the target")
    lo_ci, hi_ci = (np.percentile(ds, list(CI_Q)) if ds else (np.nan, np.nan))
    return delta, (float(lo_ci), float(hi_ci)), ratio, len(ds)


def sel_contrast(a, b, col: str):
    """Paired (mean, p) for b-a over shared inits, by Wilcoxon signed-rank.

    Wilcoxon and not a t-test: n~39 per cell and the pLDDT differences are not symmetric
    (a degenerate generation lands far below, a good one cannot land as far above).
    """
    sh = sorted(set(a.index) & set(b.index))
    d = b.loc[sh, col].to_numpy(float) - a.loc[sh, col].to_numpy(float)
    d = d[np.isfinite(d)]
    if len(d) < 3 or not np.any(d != 0):
        return None
    return {"mean": float(np.mean(d)), "p": float(stats.wilcoxon(d).pvalue), "n": int(len(d))}


def cell_point(root: str, frag: str, tag: str, n_boot: int, seed: int):
    """((prop, plddt) means, their CIs, n) for every usable arm of one cell, or None.

    BASE and GPS_BASE are required -- without them the panel has no baseline curve and no
    correction to compare. GPS_0 is optional, because it lives in a SEPARATE run dir
    (`off_manifold`) that only the two 1B-prior families ran: the 8M/500M dose grid predates
    GPS-0 entirely, so that panel legitimately has two arms and must not be dropped for it.
    """
    cells = {}
    for arm in (BASE, GPS_BASE, GPS_0):
        pi = arm_frame(root, frag, tag, arm)
        if pi is not None:
            cells[arm] = pi
    if any(a not in cells for a in REQUIRED_ARMS):
        return None
    # One bootstrap over the arms that ARE present, so each cell's error bars come from a
    # single shared resample of its init proteins.
    shared, means, draws = bootstrap(cells, "plddt", n_boot, seed)
    out = {}
    for k, m in means.items():
        out[k] = {"prop": m[0], "fold": m[1],
                  "prop_ci": ci(draws[k][:, 0], CI_Q), "fold_ci": ci(draws[k][:, 1], CI_Q)}
    # The contrast the figure invites a reader to make BY EYE -- GPS-0's marker against
    # the correction's at the same budget -- tested rather than eyeballed, paired on the
    # init proteins and on the raw values, not on the bootstrap draws.
    if GPS_BASE in cells and GPS_0 in cells:
        out["_sel"] = sel_contrast(cells[GPS_BASE], cells[GPS_0], "plddt")
    return out, len(shared)


def load_deltas(n_boot: int, seed: int):
    """The 4.2 claim, one number per (host, corrected arm): delta pLDDT at matched property.

    Both corrected arms are tied against the SAME baseline curve (`random|naive`, the
    Huang-style default), so the two bars answer "what does this method buy over the
    published default" and are directly comparable to each other. The other question --
    what the site selection adds ON TOP of the correction -- is their difference, printed
    below but deliberately NOT drawn: 46 is explicit that the two components are a
    conjunction and do not stack, and a drawn arrow between two bars reads as a sum.
    """
    out = []
    for hlabel, root, tag, col in HOSTS_ALL:
        per_arm = {}
        for target in TARGET_ARMS:
            # Re-fit per target arm: a host that lacks GPS-0 must still get its GPS_BASE
            # read, and requiring all three arms everywhere would delete the 8M/500M panel.
            frames, meta = host_frames(root, tag, arms=(BASE, target))
            if len(meta) < 2:
                if target is GPS_BASE:
                    print(f"{hlabel}: {len(meta)} folded cell(s) -- no matched-property read")
                continue
            _sh, means, draws = joint_draws(frames, n_boot, seed)
            # EVERY cell's tie, printed, so the drawn one is checkable against the rest
            # and the statistic's anchor-sensitivity is on the record rather than inferred.
            valid = anchor_cells(means, meta, target)
            for c in sorted(meta, key=lambda c: meta[c]):
                g = matched_delta(means, draws, meta, n_boot, target=target, anchor=c)
                flag = ("DRAWN" if valid and c == valid[0]
                        else "valid" if c in valid
                        else "invalid: arm steers <= baseline at this budget")
                print(f"    [{hlabel} / {SHORT[target]}] anchor {c:>5}: "
                      + (f"{g[0]:+.2f} pLDDT [{g[1][0]:+.2f}, {g[1][1]:+.2f}]"
                         f" at {g[2]:.1f}x fewer edits" if g else "no bracketing pair")
                      + f"  ({flag})")
            if not valid:
                print(f"{hlabel} / {target}: no cell where this arm out-steers the"
                      " baseline at equal budget -- no matched-property read")
                continue
            got = matched_delta(means, draws, meta, n_boot, target=target, anchor=valid[0])
            if got is None:
                print(f"{hlabel} / {target}: no baseline pair brackets this arm's property")
                continue
            d, (lo, hi), ratio, nd = got
            per_arm[target] = (d, lo, hi, ratio, valid[0])
            # The ANCHOR CELL travels with its number. Without it a caller can only
            # re-pick an anchor by its own rule and silently draw a different cell's tie
            # beside this cell's ratio -- which so3_edit_saving did, labelling 650M 3.3x
            # over an arrow worth 1.5x.
            out.append((hlabel, col, target, d, lo, hi, ratio, valid[0]))
            print(f"{hlabel} / {ARM_STYLE[target][0]}: matched-property delta = "
                  f"{d:+.2f} pLDDT [{lo:+.2f}, {hi:+.2f}] at {ratio:.1f}x fewer edits "
                  f"(anchor {valid[0]}, {nd}/{n_boot} draws usable)")
        if GPS_BASE in per_arm and GPS_0 in per_arm:
            # The conjunction's increment, as a number only. Its two inputs are tied at
            # DIFFERENT anchor properties (each arm's own cheapest cell), so this is a
            # difference of two matched reads, not itself a matched read -- which is the
            # second reason it is not drawn.
            inc = per_arm[GPS_0][0] - per_arm[GPS_BASE][0]
            print(f"{hlabel}: GPS-0 minus correction-alone = {inc:+.2f} pLDDT "
                  f"(between-run SD {SEED_SD_PLDDT}; 46: conjunction, not synergy)")
    return out


def load_plane(n_boot: int, seed: int):
    panels = []
    for hlabel, root, tag, col in HOSTS_ALL:
        rows = []
        for clabel, frag, edits in CELLS:
            got = cell_point(root, frag, tag, n_boot, seed)
            if got is None:
                print(f"{hlabel}: {clabel} has no usable folded rows -- skipped")
                continue
            pt, n = got
            rows.append((clabel, edits, pt, n))
            bits = " | ".join(f"{ARM_STYLE[a][0]} prop={pt[a]['prop']:+.3f}"
                              f" pLDDT={pt[a]['fold']:.1f}"
                              for a in (BASE, GPS_BASE, GPS_0) if a in pt)
            print(f"{hlabel} {clabel} (~{edits} ed, n={n}): {bits}")
            if pt.get("_sel"):
                # The per-budget selection effect, WITH its paired p. Read as point
                # estimates these march upward with the budget at both hosts; at the 1%
                # rule not one of them clears, so the column exists to show that, not to
                # support the trend. Holm over the ten pLDDT cells (both grids) passes
                # none -- scripts/analyze_selection_contrast_1pct.py.
                sc = pt["_sel"]
                mark = "PASSES 1%" if sc["p"] < ALPHA_LEVEL else f"n.s. at 1%"
                print(f"    GPS-0 - correction at this budget: {sc['mean']:+.1f} pLDDT"
                      f"  p={sc['p']:.3f} ({mark}, unadjusted; n={sc['n']})")
        if rows:
            panels.append((hlabel, col, rows))
    return panels


def crossing(rows, target_prop: float):
    """Baseline pLDDT and edit budget where it reaches `target_prop`, or None.

    Linear in (property, pLDDT) and in (property, log edits) between the two baseline
    points that BRACKET the target. No extrapolation: the 650M baseline is not monotone in
    property, so a fit through all three points would invent a crossing.
    """
    pts = sorted(((r[2][BASE]["prop"], r[2][BASE]["fold"], r[1]) for r in rows))
    for (x0, y0, e0), (x1, y1, e1) in zip(pts, pts[1:]):
        if x0 <= target_prop <= x1 and x1 > x0:
            t = (target_prop - x0) / (x1 - x0)
            return y0 + t * (y1 - y0), float(np.exp(np.log(e0) + t * (np.log(e1) - np.log(e0))))
    return None


def fig_plane(panels, deltas, n_boot: int):
    # {host: best (smallest) selection-contrast p across its budgets}, for panel d's note.
    sel_summary = {}
    for hlabel, _col, rows in panels:
        ps = [r[2]["_sel"]["p"] for r in rows if r[2].get("_sel")]
        if ps:
            sel_summary[hlabel] = min(ps)

    ncol = len(panels) + (1 if deltas else 0)
    fig, axes = plt.subplots(1, ncol, figsize=(5.9 * len(panels) + (3.4 if deltas else 0),
                                               5.3),
                             gridspec_kw={"width_ratios": [1] * len(panels) + ([0.6] if deltas else [])})
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(style.SURFACE)

    # {(host, arm): (delta, lo, hi)} so a panel's box and panel d read ONE source. They
    # are the same numbers and were previously computed in two places, with the 1% verdict
    # attached in only one of them -- which is what made the rule look absent from b and c.
    delta_by = {(h, a): (d, lo, hi) for h, _c, a, d, lo, hi, *_ in deltas}

    for pi, (ax, (hlabel, col, rows)) in enumerate(zip(axes, panels)):
        _frame(ax)
        present = [a for a in (BASE, GPS_BASE, GPS_0)
                   if all(a in r[2] for r in rows)]
        for arm in present:
            mlabel, ls, mk = ARM_STYLE[arm]
            pts = sorted((r[2][arm]["prop"], r[2][arm]["fold"], r[0]) for r in rows)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=col, lw=1.6,
                    alpha=1.0 if arm != GPS_0 else 0.75, zorder=2)
            for r in rows:
                p = r[2][arm]
                ax.errorbar([p["prop"]], [p["fold"]],
                            xerr=[[p["prop"] - p["prop_ci"][0]], [p["prop_ci"][1] - p["prop"]]],
                            yerr=[[p["fold"] - p["fold_ci"][0]], [p["fold_ci"][1] - p["fold"]]],
                            fmt=mk, ms=6.5, color=col, mec=col,
                            # Hollow = no correction. Both corrected arms are filled, so
                            # the marker shape (o vs s) is what separates them.
                            mfc=style.SURFACE if arm == BASE else col,
                            ecolor=col, elinewidth=1.0, capsize=2, alpha=0.95,
                            label=mlabel if r is rows[0] else None, zorder=3)
                if arm == BASE:
                    # Budget labels once per cell, on the baseline only: three arms at the
                    # same budget sit close enough that three copies collide.
                    ax.annotate(r[0], (p["prop"], p["fold"]), textcoords="offset points",
                                xytext=(6, 5), fontsize=6.8, color=style.MUTED)
            # Name each path AT its end, not only in the legend. Three filled/hollow
            # marker shapes at ms=6.5 in a crowded plane is not a readable encoding: it
            # produced a confident inverted reading of which arm was which, and the legend
            # was right the whole time. The label is the fix; the legend stays as backup.
            end = max(pts, key=lambda q: q[0])
            ax.annotate(SHORT[arm], (end[0], end[1]), textcoords="offset points",
                        xytext=(9, -3), fontsize=7.4, color=col, fontweight="semibold",
                        ha="left", va="center", zorder=6)

        # The horizontal read, one tie per corrected arm, each at ITS OWN cheapest VALID
        # cell and each against the same baseline curve. Valid = the arm out-steers the
        # baseline at that same budget; `anchor_cells` has the reasoning, and this repeats
        # its rule on `rows` rather than importing the choice, so panel and bar must agree
        # by construction (they are the same condition on the same means).
        def anchor_row(arm):
            ok = [r for r in rows if r[2][arm]["prop"] > r[2][BASE]["prop"]]
            return min(ok, key=lambda r: r[1]) if ok else None

        ties = [a for a in TARGET_ARMS if a in present and anchor_row(a) is not None]
        # The two ties land at nearly the same property (each arm's cheapest cell steers
        # about equally), so labelling them in place overlaps them. The lines are drawn on
        # the plane; their NUMBERS go in one block in the corner, which also keeps the two
        # readable as a pair rather than as two unrelated annotations.
        notes = []
        for arm in ties:
            lo = anchor_row(arm)
            tgt = lo[2][arm]["prop"]
            cr = crossing(rows, tgt)
            if cr is None:
                continue
            ybase, ebase = cr
            ycorr = lo[2][arm]["fold"]
            solid = arm is GPS_0
            ax.plot([tgt, tgt], [ybase, ycorr], color=style.INK, lw=1.1,
                    ls="-" if solid else "--", alpha=0.9, zorder=4)
            ax.plot([tgt], [ybase], "x", color=style.INK, ms=7, mew=1.6, zorder=5)
            # The 1% verdict on THIS number, from the same bootstrap panel d uses.
            dd = delta_by.get((hlabel, arm))
            verdict = ""
            if dd is not None:
                _d, dlo, dhi = dd
                verdict = (f"  [{CI_LABEL} CI {dlo:+.1f}, {dhi:+.1f}"
                           f" -> 1%: {'passes' if (dlo > 0 or dhi < 0) else 'n.s.'}]")
            notes.append(f"{'GPS-0' if solid else 'correction'} (anchor {lo[0]}):"
                         f" {ycorr - ybase:+.1f} pLDDT at {ebase / lo[1]:.1f}x the edits"
                         + verdict)
        if not notes:
            ax.text(0.5, 0.04, "no bracketing baseline point for the matched-property read",
                    transform=ax.transAxes, ha="center", fontsize=7.2, color=style.MUTED)
        else:
            sels = [r[2]["_sel"] for r in rows if r[2].get("_sel")]
            if sels:
                # The eyeball contrast, stated so it cannot be read off the markers as a
                # result. Best = the smallest p across this host's budgets, unadjusted and
                # labelled as such; Holm over the full family passes nothing at all.
                best = min(sels, key=lambda z: z["p"])
                notes.append(f"GPS-0 vs correction, best budget: p={best['p']:.2f}"
                             + (" (1%: PASSES)" if best["p"] < ALPHA_LEVEL
                                else " (1%: n.s.)"))
            ax.text(0.975, 0.965, f"at matched property, vs the baseline curve"
                    f"  ({CI_LABEL} CI, 29's 1% rule)\n"
                    + "\n".join(notes)
                    + f"\n(between-run SD {SEED_SD_PLDDT} pLDDT)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.0,
                    color=style.INK, linespacing=1.45,
                    bbox=dict(boxstyle="round,pad=0.42", fc=style.SURFACE,
                              ec=style.BASELINE, lw=0.7, alpha=0.93), zorder=6)

        # Headroom for the note box. It is anchored at the top of the axes and the data
        # slopes down-right, so without this it sits ON the cheapest-budget points -- the
        # ones the matched-property read is anchored on, i.e. exactly the points a reader
        # needs to see. Expand the top rather than shrink the box.
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.42 * (y1 - y0))

        ns = sorted({r[3] for r in rows})
        ax.set_title(f"{chr(ord('a') + pi)}. {hlabel}\n"
                     f"n={ns[0] if len(ns) == 1 else ns} shared init proteins per"
                     " cell - labels are the mask fraction per round",
                     fontsize=8.8, color=style.SECONDARY, loc="left")
        ax.set_xlabel("property gain (steering-attributable dGRAVY)", fontsize=9,
                      color=style.SECONDARY)
        ax.set_ylabel("foldability (mean pLDDT)", fontsize=9, color=style.SECONDARY)
        ax.legend(fontsize=7.6, frameon=False, loc="lower left", labelcolor=style.SECONDARY)

    if deltas:
        ax = axes[-1]
        _frame(ax)
        # One bar per host: the dashed tie of that host's panel, read as a number. Each
        # bar IS the vertical gap the panel to its left draws, so the two must agree --
        # which is why the edit ratio is written on the bar rather than floated above it.
        # Two bars per host where GPS-0 ran: the correction alone (hatched) and GPS-0
        # (solid), both against the same baseline curve. Grouped by host and in the panel
        # order, so a bar lines up with the tie it restates.
        ys = np.arange(len(deltas))[::-1]        # first host at the top, as in the panels
        for y, (hlabel, col, arm, d, lo, hi, ratio) in zip(ys, deltas):
            ax.barh(y, d, height=0.62, color=col, alpha=0.85, zorder=2,
                    hatch=None if arm is GPS_0 else "///",
                    edgecolor=style.SURFACE, lw=0.0)
            ax.errorbar([d], [y], xerr=[[d - lo], [hi - d]], fmt="none", ecolor=style.INK,
                        elinewidth=1.2, capsize=3, zorder=4)
            # The number itself, past the CI's right cap so it never lands on the bar.
            ax.annotate(f"{d:+.1f}", (hi, y), textcoords="offset points",
                        xytext=(7, 3.5), fontsize=8.0, color=style.INK, ha="left",
                        va="center", zorder=5, fontweight="semibold")
            # THE VERDICT, on the bar it belongs to. The intervals are 99%, so "excludes
            # zero" IS the 1% rule for this contrast -- which is the whole reason the
            # figure moved to 99%, and it was previously stated only in a 6.6pt footer
            # and a corner note on two of the four panels. A reader quotes this panel.
            passes = lo > 0 or hi < 0
            ax.annotate(f"1%: {'passes' if passes else 'n.s.'}"
                        f"  ({ratio:.1f}x fewer edits)",
                        (hi, y), textcoords="offset points", xytext=(7, -7.5),
                        fontsize=6.4, color=style.INK if passes else style.MUTED,
                        ha="left", va="center", zorder=5)
        # The seed term, not a reference line: a band either side of zero. 61 measured it
        # between two runs of ONE configuration, so a bar that does not clear the band is
        # inside what re-running the same cell can produce.
        ax.axvspan(-SEED_SD_PLDDT, SEED_SD_PLDDT, color=style.BASELINE, alpha=0.3, lw=0,
                   zorder=1)
        ax.axvline(0, color=style.BASELINE, lw=0.9, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{h.replace(' - ', ' ')}\n{'GPS-0' if a is GPS_0 else 'correction only'}"
                            for h, _c, a, *_ in deltas], fontsize=6.8)
        ax.set_ylim(-0.6, len(deltas) - 0.4)
        ax.margins(x=0.46)
        ax.set_xlabel(f"delta pLDDT at matched property\n(arm - baseline curve; bar, {CI_LABEL} CI)",
                      fontsize=8.5, color=style.SECONDARY)
        # The selection contrast's verdict, named here because this panel is what gets
        # quoted and because GPS-0's two bars invite exactly that comparison by eye.
        sel_note = ""
        if sel_summary:
            best = min(sel_summary.values())
            sel_note = (f"\nGPS-0 vs correction (not a bar here): best p={best:.2f}"
                        f" -> {'passes' if best < ALPHA_LEVEL else 'n.s.'} at 1%")
        ax.set_title(f"{chr(ord('a') + len(panels))}. each panel's ties, as numbers"
                     f"\nhatched = correction only, solid = GPS-0"
                     f"\nverdicts are 29's 1% rule: does the {CI_LABEL} CI exclude zero"
                     f"\ngrey = +-1 between-run SD ({SEED_SD_PLDDT} pLDDT), NOT a threshold"
                     + sel_note,
                     fontsize=7.6, color=style.SECONDARY, loc="left")

    fig.suptitle("At matched property, does the correction's budget saving come back as"
                 " structure?", fontsize=10.5, color=style.INK, x=0.012, ha="left", y=0.992)
    fig.text(0.012, 0.012, "Each path is one arm over the edit budgets that ran (1 / 2.5 /"
             " 5 / 10 % of L per round; 1% only for the 1B-prior families), alpha=5 raw."
             " Read HORIZONTALLY: at equal property an arm that uses fewer edits lands"
             " further left on the baseline curve, and the tie is what that is worth in"
             " pLDDT. GPS-0 = the correction plus density site selection; it ran only for"
             f" the two 1B-prior families, so panel a has two arms.\n{n_boot} bootstrap"
             " draws over init proteins; single seed per cell. The grey band is the"
             " between-run SD of one configuration (61; 62 measured a three-seed RANGE of"
             " 2.9 pLDDT), not a significance threshold. Each tie is anchored on its own"
             " arm's cheapest VALID cell -- one where that arm out-steers the baseline at"
             " the same budget, which 1% is not at 650M (59.4) -- so the two bars per host"
             " are not a decomposition and do not sum, and the anchor is named on each.\n"
             f"ALL intervals are {CI_LABEL}, and verdicts use 29's preregistered 1% rule."
             " NO tie on this figure clears it, and neither does the GPS-0-vs-correction"
             " contrast in any cell of any grid, raw or Holm-adjusted. Three ties did"
             " exclude zero before the 1% cell existed; adding a fourth, cheap point to a"
             " non-monotone baseline curve widened the crossings, which is a change in what"
             " the figure can resolve, not a reversal. Per-anchor numbers: run the script.",
             fontsize=6.6, color=style.MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="docs/figures")
    args = ap.parse_args()

    panels = load_plane(args.n_boot, args.seed)
    deltas = load_deltas(args.n_boot, args.seed)
    if not panels:
        raise SystemExit("no folded dose cells on disk yet")
    out = Path(args.outdir) / "c2_matched_property.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = fig_plane(panels, deltas, args.n_boot)
    fig.savefig(out, dpi=200, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
