#!/usr/bin/env python
"""Which masking rule folds better at the SAME property change, in Huang et al.'s regime.

The question this figure exists for: their Algorithm 1 ranks sites by cosine similarity to
the steering vector (`relatedness`); ours ranks them by the prior's own per-position
diffusion loss (`off_manifold`). Until now the two had never been compared to each other --
SS28/SS29 measured ours against uniform random only, and the negative verdicts on theirs
(SS13.7, SS17.3) were all measured at 3-12x their published edit budget. This plots them on
one axis at their budget: R x T = {4,8,16} x {2,4,8} sites, where R=8 x T=4 is the cell
their paper uses for thermostability.

Reading it: a rule is better if its curve sits HIGHER at the same x. x is the
steering-attributable up-down divergence at alpha=5 (each row differenced against its own
arm's alpha=0 run, per CLAUDE.md finding 1 -- never the raw corrected-vs-naive gap), y is
clean-row pLDDT, and degenerate rows are excluded by the shared gate, never by a local
copy of it.

`--arms both` (the default) draws one panel per arm, naive beside corrected, on SHARED x
and y, with the other arm's curves ghosted in grey behind each so the arm displacement
stays inside one frame. `--overlay` restores the pre-2026-10-22 single axis where dash
carried the arm; it is kept because it is what the committed captions describe, but at
four rules x two arms it is eight braided curves and was unreadable. `--line frontier`
joins only each rule's non-dominated cells (and only those at or under the composition
cut) instead of walking all nine in efficacy order; every cell stays a marker in both
modes, so the modes differ in what the LINE claims, never in what is shown. Both panels
are differenced within their own arm, so the naive panel is a selection-rule comparison
with the corrector switched off -- it is NOT the alpha=0 drift of SS14.5, and the two
panels must never be read as a corrected-minus-naive gap (CLAUDE.md finding 1). What the
pair is for: SS38.4 found selection and correction buy different things and do not add, so
a selection effect that only exists in one arm is a different claim from one present in
both. `--arms corrected` reproduces the committed single-panel `huang_regime.png`.

The grid's own same-T random control has now been run (`GLP_SELECTION=random
submit_huang_regime.sh`, generated 2026-10-21, folded 2026-10-22), so uniform random is a
RULE here like the other three, measured cell-for-cell at the same budget. The old
`mwin`/`kabl`/`3a` envelope stays available behind `--random` as a backdrop, but it is a
mask-FRACTION x rounds grid, so it supports a matched-EFFICACY comparison only and never
"same cell, different rule"; it is off by default now that the real control exists.

Why the fraction grid could not simply be re-indexed onto this one: unique site coverage
is not an independent knob, it is an OUTCOME of the selection rule. At R16xT8 the measured
`sites_coverage` is 62.5% for random but 42.7% / 50.5% / 45.7% for relatedness /
off-manifold / composite -- the rank-based rules re-score every token each round, so the
same positions stay top-ranked and get revisited instead of spreading out. Matching cells
on coverage would therefore hand random a different number of rounds and bake the
treatment into the matching variable, which is the pLDDT-filtering mistake of CLAUDE.md
finding 4 in another costume. Match on the nominal budget (R, T); report coverage as a
result.

What the figure does NOT say, and the caption must: pTM does not move between the two
rules (+0.003 at R8xT4, p=0.12), so the separation here is pLDDT-only, and those two
metrics have disagreed before in this project. Composition is printed to stdout beside
each cell for the same reason -- a rule that folds better by wrecking composition is the
known failure mode, not a result.

Usage:
    python scripts/plots/plot_huang_regime.py
    python scripts/plots/plot_huang_regime.py --line frontier --out docs/figures/huang_regime_frontier.png
    python scripts/plots/plot_huang_regime.py --arms corrected --out docs/figures/huang_regime.png
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
from glp_plm.eval.steering_properties import is_degenerate_row
# The random control's cell map and the fold-sidecar join are the grid analysis's, not
# re-derived here: AUTO_CELLS is where "which random cells exist" is defined, and a second
# copy would drift the way the degeneracy gate's seven copies did.
from analyze_rounds_mask_grid import AUTO_CELLS, load_cell, truthy

STEER_ROOT = Path("runs/uniref50_500m_4096_d24_steering")
CELLS = [(4, 2), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8), (16, 2), (16, 4), (16, 8)]
PUBLISHED = (8, 4)          # Huang et al. SS4.2.1, thermostability
#: Run-dir suffix, for hosts whose cells are name-tagged to keep RunLogger from keying
#: two hosts' metrics onto the same leaf (CLAUDE.md "steering runs need a unique
#: --exp-name"). Empty for the 8M grid these defaults describe; `--name-tag` sets it.
NAME_TAG = ""

#: Fixed hue per RULE, never per rank, so adding the composite cannot repaint the others.
#: Checked for separation rather than eyeballed: every pair clears the normal-vision floor
#: (16.8-26.5 OKLab dE x100) and deuteranope/protanope simulation (16.5-28.4). Marker shape
#: and the end-of-line label carry identity too, so the figure never relies on hue alone.
RULES = [
    ("relatedness", "relatedness (Huang)", style.ORANGE_MID, "o"),
    ("off_manifold", "off-manifold (prior)", style.PURPLE_DARK, "s"),
    ("composite", "composite", style.PURPLE_LIGHT, "^"),
    # The control keeps the reference grey rather than taking a brand hue: it is the
    # thing the three rules have to beat, not a fourth candidate. It IS on the same
    # budget axis now, so unlike the envelope below it is a curve, not a backdrop.
    ("random", "uniform random (same T)", style.MUTED, "D"),
]
#: The fraction-grid envelope is a different budget parameterisation (see the module
#: docstring), so it gets the lighter reference tone that anchors and thresholds use --
#: it must not be mistaken for the measured same-T control above.
RANDOM_COLOR = style.BASELINE
ARMS = {"naive": False, "corrected": True}
#: Dash, not hue, carries the arm: hue is already spent on the rule, and the comparison
#: the figure is for is rule-vs-rule within an arm, with the arm gap second.
ARM_STYLE = {"naive": (0, (3, 1.6)), "corrected": "-"}


def _stats(rows: List[dict], arm: bool, alpha: float = 5.0) -> Optional[Dict[str, float]]:
    """(efficacy, clean pLDDT, composition) for one cell and one arm, or None.

    Efficacy is differenced against THIS arm's own alpha=0 run on the same init, which is
    the only form CLAUDE.md finding 1 allows; pLDDT and composition are over clean rows
    only, gated by the shared `is_degenerate_row`.
    """
    prop = next((c for c in rows[0] if c.startswith("delta_")), None) if rows else None
    if prop is None:
        return None
    base = {(r["init_sequence_id"], r["direction"]): float(r[prop])
            for r in rows if float(r["alpha"]) == 0.0 and truthy(r["corrected"]) is arm}
    per: Dict[str, list] = {}
    plddt, comp = [], []
    for r in rows:
        if truthy(r["corrected"]) is not arm or float(r["alpha"]) != alpha:
            continue
        b = base.get((r["init_sequence_id"], r["direction"]))
        if b is not None:
            per.setdefault(r["direction"], []).append(float(r[prop]) - b)
        if is_degenerate_row(r):
            continue
        if r.get("_plddt"):
            plddt.append(float(r["_plddt"]))
            if r.get("composition_distance"):
                comp.append(float(r["composition_distance"]))
    if "up" not in per or "down" not in per or not plddt:
        return None
    return {"eff": statistics.fmean(per["up"]) - statistics.fmean(per["down"]),
            "plddt": statistics.fmean(plddt),
            "comp": statistics.fmean(comp) if comp else float("nan"),
            "n": len(plddt)}


def cell_stats(run_dir: Path, arm: bool) -> Optional[Dict[str, float]]:
    """`_stats` for a run directory, or None when the cell is absent or unfolded."""
    if not run_dir.is_dir():
        return None
    try:
        rows = load_cell(run_dir)
    except SystemExit:          # no generation CSV -- a cell that never ran
        return None
    return _stats(rows, arm)


def hre_dir(rule: str, k: int, t: int) -> Path:
    return STEER_ROOT / f"steering_diffmean_hydro_hre_{rule}_gravy_r{k}_t{t}_n20{NAME_TAG}"


def natural_plddt() -> Optional[float]:
    d = STEER_ROOT / "natural_starts_hydro"
    gen = next(iter(sorted(d.glob("natural_starts.csv"))), None)
    fold = d / "fold_confidence.csv"
    if not gen or not fold.exists():
        return None
    rows = list(csv.DictReader(gen.open()))
    conf = {r["sample_id"]: r for r in csv.DictReader(fold.open())}
    vals = [float(conf[r["sample_id"]]["plddt"]) for r in rows
            if r["sample_id"] in conf and conf[r["sample_id"]].get("plddt")
            and not is_degenerate_row(r)]
    return statistics.fmean(vals) if vals else None


def frontier(rnd: Dict[str, Dict[str, float]]) -> List[Tuple[str, Dict[str, float]]]:
    """The control's upper envelope: best pLDDT among random cells at >= each efficacy.

    The 29 random cells are a fraction x rounds grid, so joining them in efficacy order
    draws a line that crosses itself several times -- a texture, not a baseline. Two
    choices were available and this is the conservative one: the envelope is the BEST
    foldability uniform random reaches at or above a given property change, so a rule
    sitting above it beats every random cell in the grid, not merely the average one.
    It flatters the control (a max over 29 cells is a max over 29 draws of noise too),
    which is the right direction for a figure whose claim is that a rule beats it.
    """
    out: List[Tuple[str, Dict[str, float]]] = []
    best = float("-inf")
    for tag, s in sorted(rnd.items(), key=lambda kv: -kv[1]["eff"]):
        if s["plddt"] > best:
            best = s["plddt"]
            out.append((tag, s))
    return list(reversed(out))


def matched_random(rnd: Dict[str, Dict[str, float]], eff: float
                   ) -> Optional[Tuple[str, Dict[str, float]]]:
    """The random cell closest in efficacy -- the SS38.2 comparison, cell-free."""
    if not rnd:
        return None
    return min(rnd.items(), key=lambda kv: abs(kv[1]["eff"] - eff))


def pareto(pts):
    """The non-dominated cells: best pLDDT at or above each efficacy, left to right.

    Same estimator the control's `frontier` already uses, applied to a rule's own cells.
    Joining 9 cells of a 2-D (R, T) grid in efficacy order draws a path that crosses
    itself -- the module docstring says so about the random grid and then drew the rules
    that way anyway. The frontier is monotone by construction, so the lines cannot braid.
    It is a MAX over noisy cells and therefore biased upward, which is why the dominated
    cells stay on the figure as markers rather than being dropped.
    """
    out, best = [], float("-inf")
    for key, s in sorted(pts, key=lambda kv: -kv[1]["eff"]):
        if s["plddt"] > best:
            best = s["plddt"]
            out.append((key, s))
    return list(reversed(out))


def curve(ax, pts, col, marker, ls, cut, annotate: bool, lw: float = 1.6,
          line: str = "path", ghost: bool = False) -> None:
    """One (rule, arm) trajectory across the cells, ordered by efficacy.

    `line="frontier"` joins only the non-dominated cells (see `pareto`); every cell is
    still drawn as a marker either way, so the two modes differ in what the LINE claims,
    never in which data is shown. `ghost` is the non-focus arm in a split panel: the
    displacement between arms, with no marker or label of its own to compete for the eye.
    """
    xs = [s["eff"] for _, s in pts]
    ys = [s["plddt"] for _, s in pts]
    if ghost:
        # Grey, not the rule's hue: the ghost is there for the DISPLACEMENT between
        # arms, and four more coloured lines would be read as four more rules.
        ax.plot(xs, ys, color=style.BASELINE, lw=0.9, ls=ls, zorder=2, alpha=0.75)
        return
    # In frontier mode the line is a reachability claim ("the best foldability this rule
    # gets at or above that property change"), so cells over the composition cut are
    # kept out of it: pLDDT rewards compositionally skewed output, and letting one
    # anchor the line draws a long flat segment asserting a rule holds up where in fact
    # it broke composition. They stay on the figure as hollow markers. The path mode
    # makes no such claim and walks every cell.
    lp = pareto([p for p in pts if p[1]["comp"] <= cut]) or pts \
        if line == "frontier" else pts
    ax.plot([s["eff"] for _, s in lp], [s["plddt"] for _, s in lp],
            color=col, lw=lw, ls=ls, zorder=3, alpha=0.85)
    # A cell over the composition cut is drawn hollow. Without it the right-hand
    # upturn reads as a rule recovering its foldability, when it is the known
    # failure mode: pLDDT rewards compositionally skewed output, so the cells that
    # wreck composition score HIGH. This states which cells those are; whether the
    # upturn means anything is for the caption.
    filled = [i for i, (_, s) in enumerate(pts) if s["comp"] <= cut]
    hollow = [i for i, (_, s) in enumerate(pts) if not s["comp"] <= cut]
    if filled:
        ax.scatter([xs[i] for i in filled], [ys[i] for i in filled], s=22, color=col,
                   marker=marker, zorder=4, edgecolors=style.SURFACE, linewidths=1.0)
    if hollow:
        ax.scatter([xs[i] for i in hollow], [ys[i] for i in hollow], s=26,
                   facecolors=style.SURFACE, edgecolors=col, marker=marker,
                   linewidths=1.2, zorder=4)
    for key, s in pts:
        if key == PUBLISHED and annotate:
            ax.scatter([s["eff"]], [s["plddt"]], s=95, facecolors="none",
                       edgecolors=col, linewidths=1.4, zorder=5)


def place_labels(ax, labels, obstacles) -> None:
    """Annotate points with leader lines, each label put where it collides least.

    The published cell is ringed once per rule, so four labels land in one cluster and
    the hand-tuned "above-right if pLDDT > 64" rule put two of them on top of curves
    (it did, on the overlaid figure). Candidate offsets are scored in DISPLAY space
    against every plotted point and every label already placed, and the best is kept --
    deterministic, and it stays correct when the cells move.
    """
    # Half the label's width in display points, used both to centre the collision
    # estimate and to keep the box inside the panel. Approximate on purpose: measuring
    # the rendered text would need a draw pass, and being a few points out only moves a
    # label, it cannot put one off the panel the way the old 14 did.
    HALFW = 24.0
    cands = [(9, 10), (9, -14), (-42, 10), (-42, -14), (9, 24), (-42, 24), (0, -22),
             (9, 38), (-42, 38), (24, 0), (-56, 0)]
    obs = [ax.transData.transform(o) for o in obstacles]
    bbox = ax.get_window_extent()
    taken: List = []
    for (x, y, text, col) in labels:
        anchor = ax.transData.transform((x, y))
        best, best_score = cands[0], -1.0
        for dx, dy in cands:
            px, py = anchor[0] + dx + HALFW, anchor[1] + dy + 4   # label's centre
            score = min([((px - ox) ** 2 + (py - oy) ** 2) ** 0.5
                         for ox, oy in obs + taken] or [1e9])
            # A label that leaves the panel is clipped by the axes and unreadable
            # (it was, at the left edge). Penalise rather than forbid, so a cramped
            # corner still gets its least-bad placement instead of none.
            if not (bbox.x0 + HALFW < px < bbox.x1 - HALFW
                    and bbox.y0 + 6 < py < bbox.y1 - 6):
                score -= 1e4
            if score > best_score:
                best, best_score = (dx, dy), score
        taken.append((anchor[0] + best[0] + 14, anchor[1] + best[1] + 4))
        ax.annotate(text, (x, y), textcoords="offset points", xytext=best,
                    color=col, fontsize=6.5, fontweight="bold", zorder=6,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6,
                                    shrinkA=0.0, shrinkB=5.0, alpha=0.7))


def draw(ax, data, rnd, arms, cut, nat, focus: Optional[str] = None,
         line: str = "path") -> List[Tuple[float, float, str, str]]:
    """The (rule, arm) curves on one axis; returns the published cells to label.

    Hue is the rule. With `focus` set, this axis belongs to ONE arm and the others are
    drawn as faint ghosts of the same colour; without it, all arms share the axis and
    dash carries the arm.

    Why the ghost rather than the overlay the figure used to be: the arms differ in BOTH
    coordinates -- the correction buys efficacy (SS38.4), so its curve runs further right
    as well as up -- and that displacement is what "what does the corrector cost here"
    means, so it has to stay visible inside one panel. Eight curves in one frame made it
    unreadable instead. Panels that SHARE both axes answer the original objection (two
    separately-scaled eyes) while the ghost keeps the displacement in the same frame as
    the thing it displaces. The control stays a line: as a scatter of crosses it read as
    background texture rather than as the thing the rules have to beat.
    """
    ax.set_facecolor(style.SURFACE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(style.GRID)
    if nat:
        ax.axhline(nat, color=style.BASELINE, lw=1.0, ls="--", zorder=1)
        ax.text(0.01, nat - 1.2, f"natural starts ({nat:.0f})",
                color=style.SECONDARY, fontsize=6.5, va="top", ha="left",
                transform=ax.get_yaxis_transform())
    # Ghosts first, so the focused arm's markers are never drawn under them.
    order = ([a for a in arms if a != focus] + [focus]) if focus else list(arms)
    labels: List[Tuple[float, float, str, str]] = []
    for arm in order:
        ghost = focus is not None and arm != focus
        ls = "-" if focus else (ARM_STYLE[arm] if len(arms) > 1 else "-")
        if rnd.get(arm):
            # cut=inf: the composition gate's hollow convention is for the rules, whose
            # markers are judged against a cut computed from them. A hollow grey dot on
            # the control would read as the same statement about a cell that never
            # entered that median.
            curve(ax, frontier(rnd[arm]), RANDOM_COLOR, ".", ls, float("inf"),
                  annotate=False, lw=1.1, line=line, ghost=ghost)
        for rule, _, col, marker in RULES:
            pts = sorted(data[arm].get(rule, {}).items(), key=lambda kv: kv[1]["eff"])
            if not pts:
                continue
            # The published cell is ringed once per rule per panel, so the two rings of
            # one hue cannot be mistaken for two cells.
            ann = (arm == focus) if focus else (arm == arms[-1])
            curve(ax, pts, col, marker, ls, cut, annotate=ann, line=line, ghost=ghost)
            if ann:
                s = data[arm][rule].get(PUBLISHED)
                if s:
                    labels.append((s["eff"], s["plddt"],
                                   f"R{PUBLISHED[0]}$\\times$T{PUBLISHED[1]}", col))
    ax.tick_params(colors=style.MUTED, labelsize=7)

    if focus:
        # The panel title carries the arm, so the dash legend is gone and the hue
        # legend moves out of the data area in main(). Nothing is drawn here.
        ax.set_title(focus, color=style.SECONDARY, fontsize=8)
        return labels

    # Two legends, because the overlaid figure encodes two things: hue = rule, dash =
    # arm. One merged legend would need a row per (rule, arm) pair and read as six
    # methods.
    hue = [plt.Line2D([], [], color=col, lw=1.6, marker=marker, ms=3.6, label=label)
           for rule, label, col, marker in RULES if any(data[a].get(rule) for a in arms)]
    if any(rnd.get(a) for a in arms):
        hue.append(plt.Line2D([], [], color=RANDOM_COLOR, lw=1.1, marker=".", ms=5,
                              label="random (best of grid)"))
    first = ax.legend(handles=hue, frameon=False, fontsize=6.5,
                      labelcolor=style.SECONDARY, loc="upper right")
    if len(arms) > 1:
        ax.add_artist(first)
        ax.legend(handles=[plt.Line2D([], [], color=style.SECONDARY, lw=1.4,
                                      ls=ARM_STYLE[a], label=a) for a in arms],
                  frameon=False, fontsize=6.5, labelcolor=style.SECONDARY,
                  loc="lower left")
    return labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="both", choices=["both", "corrected", "naive"])
    ap.add_argument("--random", dest="random", action="store_true", default=None,
                    help="also draw the mask-FRACTION grid's envelope as a backdrop "
                         "(default: off -- the same-T random control is now a RULE, "
                         "measured cell-for-cell, and does not need a proxy)")
    ap.add_argument("--no-random", dest="random", action="store_false")
    ap.add_argument("--rules", default=None,
                    help="comma-separated subset of RULES to draw (default: all). For "
                         "leaving a rule out while its cells are still folding -- a "
                         "half-folded cell would otherwise enter as a point computed "
                         "from whatever rows had landed, with nothing on the figure "
                         "saying so.")
    ap.add_argument("--line", default="path", choices=["path", "frontier"],
                    help="what the LINE joins: 'path' walks every cell in efficacy "
                         "order (the original, which crosses itself), 'frontier' joins "
                         "only the non-dominated cells so the lines cannot braid. "
                         "Every cell is a marker either way.")
    ap.add_argument("--overlay", action="store_true",
                    help="put both arms on ONE axis with dash carrying the arm (the "
                         "pre-2026-10-22 figure). The default splits them into shared-"
                         "axis panels with the other arm ghosted.")
    ap.add_argument("--steer-root", default=None,
                    help="the host's steering tree (default: the 8M/500M one these "
                         "defaults describe). Set it, with --name-tag and --cells, to "
                         "draw the same plane for another host -- the figure's axes and "
                         "estimators are host-independent, only the run-dir names are not.")
    ap.add_argument("--name-tag", default="",
                    help="run-dir suffix, e.g. _650m (see NAME_TAG)")
    ap.add_argument("--cells", default=None,
                    help="comma-separated RxT subset, e.g. 4x8,8x4,16x2. For a host "
                         "where only part of the grid was generated: a cell left in but "
                         "absent is merely reported missing, while one left in and "
                         "HALF-FOLDED would silently enter as a point.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    global STEER_ROOT, NAME_TAG
    if args.steer_root:
        STEER_ROOT = Path(args.steer_root)
    NAME_TAG = args.name_tag
    if args.cells:
        try:
            want_cells = [tuple(int(v) for v in c.strip().lower().split("x"))
                          for c in args.cells.split(",")]
        except ValueError:
            raise SystemExit(f"--cells wants RxT pairs, got: {args.cells}")
        if any(len(c) != 2 for c in want_cells):
            raise SystemExit(f"--cells wants RxT pairs, got: {args.cells}")
        CELLS[:] = want_cells

    if args.rules:
        want = {r.strip() for r in args.rules.split(",")}
        unknown = want - {r for r, _, _, _ in RULES}
        if unknown:
            raise SystemExit(f"unknown rule(s): {', '.join(sorted(unknown))}")
        RULES[:] = [r for r in RULES if r[0] in want]

    arms = ["naive", "corrected"] if args.arms == "both" else [args.arms]
    want_random = bool(args.random)
    out = Path(args.out or ("docs/figures/huang_regime_arms.png" if args.arms == "both"
                            else "docs/figures/huang_regime.png"))

    # {arm: {rule: {(k, t): stats}}} and {arm: {tag: stats}} for the control.
    data: Dict[str, Dict[str, Dict[Tuple[int, int], Dict[str, float]]]] = {}
    rnd: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arm in arms:
        flag = ARMS[arm]
        data[arm] = {}
        for rule, _, _, _ in RULES:
            got = {(k, t): s for (k, t) in CELLS
                   if (s := cell_stats(hre_dir(rule, k, t), flag))}
            if got:
                data[arm][rule] = got
            missing = [f"R{k}xT{t}" for (k, t) in CELLS if (k, t) not in got]
            print(f"{arm:>9} {rule:>13}: {len(got)}/{len(CELLS)} cells"
                  + (f"   missing: {' '.join(missing)}" if missing else ""))
        rnd[arm] = {}
        if want_random:
            for (k, frac), leaf in sorted(AUTO_CELLS.items()):
                s = cell_stats(STEER_ROOT / leaf, flag)
                if s:
                    rnd[arm][f"{k}x{frac * 100:g}%"] = s
            fr = frontier(rnd[arm])
            print(f"{arm:>9} {'random':>13}: {len(rnd[arm])}/{len(AUTO_CELLS)} cells"
                  f" (fraction grid, matched on efficacy -- not on budget);"
                  f" envelope drawn through {len(fr)}: "
                  + " ".join(t for t, _ in fr))
    if not any(data.values()):
        raise SystemExit("no folded cells for any rule -- nothing to plot")

    for arm in arms:
        print(f"\n--- {arm} arm")
        print(f"{'rule':>13} {'cell':>7} {'eff':>8} {'pLDDT':>7} {'comp':>6} {'n':>5}"
              f"   {'matched random':>14} {'pLDDT':>7} {'delta':>7}")
        for rule, _, _, _ in RULES:
            for (k, t), s in sorted(data[arm].get(rule, {}).items(),
                                    key=lambda kv: kv[1]["eff"]):
                m = matched_random(rnd[arm], s["eff"])
                tail = (f"   {m[0]:>14} {m[1]['plddt']:7.1f} "
                        f"{s['plddt'] - m[1]['plddt']:+7.1f}" if m else "")
                mark = "  <- published cell" if (k, t) == PUBLISHED else ""
                print(f"{rule:>13} {f'R{k}xT{t}':>7} {s['eff']:+8.3f} {s['plddt']:7.1f} "
                      f"{s['comp']:6.1f} {s['n']:5d}{tail}{mark}")

    # The composition cut, from the loaded cells rather than a constant, so it cannot
    # drift away from the data it is drawn over. Same rule as matched_efficacy.png.
    # Taken over the rules only: the control is a different budget grid and would move a
    # cut that the rules' markers are then judged against.
    comps = [s["comp"] for a in data.values() for r in a.values() for s in r.values()
             if s["comp"] == s["comp"]]
    cut = statistics.median(comps) + 6.0
    print(f"\ncomposition cut = median + 6pp = {cut:.1f}pp; "
          f"{sum(c > cut for c in comps)} of {len(comps)} rule-cells over it "
          f"(drawn hollow)")

    style.apply_style()
    plt.rcParams.update({"font.size": 7.5})
    nat = natural_plddt()
    split = len(arms) > 1 and not args.overlay
    if split:
        # Shared x AND y: the objection to panels was that they compare two
        # separately-scaled eyes, and sharing both axes is what removes it.
        fig, axes = plt.subplots(1, len(arms), figsize=(6.4, 2.9),
                                 facecolor=style.SURFACE, sharex=True, sharey=True)
        panels = list(zip(axes, arms))
    else:
        fig, ax = plt.subplots(figsize=(3.4 if len(arms) == 1 else 4.6, 2.9),
                               facecolor=style.SURFACE)
        axes, panels = [ax], [(ax, None)]

    pending = []
    for ax, focus in panels:
        labels = draw(ax, data, rnd, arms, cut, nat, focus=focus, line=args.line)
        pending.append((ax, labels))

    if split:
        # One legend for the whole figure, outside the data area: on the overlaid
        # version it sat over the natural-starts line it was meant to leave visible.
        hue = [plt.Line2D([], [], color=col, lw=1.6, marker=marker, ms=3.6, label=label)
               for rule, label, col, marker in RULES
               if any(data[a].get(rule) for a in arms)]
        hue.append(plt.Line2D([], [], color=style.BASELINE, lw=0.9,
                              label="other arm (same rules)"))
        fig.legend(handles=hue, frameon=False, fontsize=6.5,
                   labelcolor=style.SECONDARY, loc="lower center",
                   ncol=len(hue), bbox_to_anchor=(0.5, -0.12))
        fig.supxlabel("property change  ($\\Delta$GRAVY, up $-$ down, "
                      "$\\alpha{=}5$)", color=style.INK, fontsize=7.5)
        axes[0].set_ylabel("fold confidence (pLDDT)", color=style.INK,
                           fontsize=7.5, labelpad=2)
    else:
        ax = axes[0]
        ax.set_xlabel("property change  ($\\Delta$GRAVY, up $-$ down, $\\alpha{=}5$)",
                      color=style.INK, fontsize=7.5, labelpad=3)
        ax.set_ylabel("fold confidence (pLDDT)", color=style.INK, fontsize=7.5,
                      labelpad=2)
    ax = axes[0]
    # x is held to the RULES' range. The control grid reaches 3.7 dGRAVY -- 5x the
    # published cell -- and letting it set the axis squeezes every cell this figure is
    # about into the left eighth. The cells that fall off are counted on stdout rather
    # than silently dropped, and they are off the RIGHT edge, i.e. more efficacy at less
    # foldability: beyond the regime, not hidden evidence against it.
    effs = [s["eff"] for a in data.values() for r in a.values() for s in r.values()]
    lo, hi = min(effs), max(effs)
    pad = 0.08 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    off = sum(not (lo - pad <= s["eff"] <= hi + pad)
              for a in rnd.values() for s in a.values())
    if off:
        print(f"{off} random cells outside the plotted efficacy range "
              f"[{lo - pad:+.2f}, {hi + pad:+.2f}] (all above it)")

    # After the limits, never before: the labels are placed by scoring candidate
    # offsets in display space, and the transform those use is only final now.
    for pax, labels in pending:
        obstacles = [(s["eff"], s["plddt"])
                     for a in arms for r in data[a].values() for s in r.values()]
        place_labels(pax, labels, obstacles)
    fig.tight_layout(pad=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400, facecolor=style.SURFACE, bbox_inches="tight")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
