#!/usr/bin/env python
"""Plot the rounds x mask grid: what the corrector buys, and what the decoder costs.

Three panels, because the two quantities have different units and a twin y-axis is the
single most common way to make a chart lie about which curve is "above" the other. The
left column shares its x axis (rounds at a fixed 10% mask) so the two panels read as one
figure; the right panel re-plots foldability against COVERAGE, which is what actually
governs it.

Panels:
  A  steering-attributable up-down property divergence vs rounds, naive and corrected
  B  clean-row pLDDT at alpha=0 vs rounds, naive and corrected (the operator's own cost,
     with no steering in it) plus the natural starting proteins as the zero
  C  clean-row pLDDT vs coverage over every folded cell, whatever (rounds, mask) produced
     it -- the test of whether coverage, not rounds, is the controlling variable

Colors are the first two slots of the reference categorical palette, in its fixed order
and unmodified (blue #2a78d6, orange #eb6834). The palette validator could not be run here
(no node on the login node), so no new color was invented: the documented-passing pair is
used as-is. Identity is never color-alone -- both panels carry a legend and the series are
direct-labeled at their right end.

Usage:
    GLP_RUNS_ROOT=runs python3 scripts/plots/plot_rounds_mask_grid.py \
        --natural runs/uniref50_500m_4096_d24_steering/natural_starts_hydro \
        --out docs/figures/rounds_mask_grid.png
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from analyze_rounds_mask_grid import AUTO_CELLS, STEER_ROOT, summarise

SERIES = {"naive": "#2a78d6", "corrected": "#eb6834"}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#fcfcfb"


def collect(root: Path, prop_col: str, require_fold: bool = True) -> list[dict]:
    out = []
    for (k, frac), leaf in sorted(AUTO_CELLS.items()):
        d = root / leaf
        if not d.is_dir():
            continue
        s = summarise(d, prop_col)
        if require_fold and not s["n_folded"]:
            continue                      # unfolded cells have no pLDDT to plot
        s["k"], s["frac"] = k, frac
        s["cover"] = 1.0 - (1.0 - frac) ** k
        out.append(s)
    return out



# Four mask fractions, in the palette's fixed order. Color encodes the fraction and
# NEVER its rank, so adding a fraction repaints nothing.
MASK_COLORS = {0.025: "#2a78d6", 0.05: "#eb6834", 0.10: "#1baf7a", 0.20: "#eda100"}


def shade(hex_color: str, toward_black: float = 0.0, toward_white: float = 0.0) -> str:
    """Darken or lighten a palette color without changing its hue.

    The arm (naive vs corrected) is encoded as lightness WITHIN each mask fraction's
    hue, so the eight lines in a panel read as four same-hue pairs instead of eight
    unrelated series. Mixing in a different hue per arm would need eight slots and
    break the rule that a fraction's color never changes.
    """
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    if toward_white:
        r, g, b = (int(c + (255 - c) * toward_white) for c in (r, g, b))
    if toward_black:
        r, g, b = (int(c * (1 - toward_black)) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


#: Lightness per arm. Corrected is the darker of each pair, as the one a reader is
#: meant to track; naive is the same hue washed out. The gap is kept wide enough to
#: survive grayscale printing, and the arm ALSO carries a marker-fill cue (hollow =
#: naive) so identity never rests on color alone.
#: Both numbers are deliberately modest. Lightening past ~0.45 makes the yellow series
#: vanish against the near-white surface (yellow is the lightest hue in the palette, so
#: it loses contrast first), and darkening past ~0.18 turns that same yellow brown --
#: far enough from its pale partner that the two stop reading as one pair, which is the
#: whole point of encoding the arm as lightness. The hollow marker and the thinner line
#: carry the rest of the distinction, so the lightness step does not have to be large.
ARM_STYLE = {
    False: dict(toward_white=0.42, filled=False, label="naive"),
    True: dict(toward_black=0.16, filled=True, label="corrected"),
}


def figure_two(cells: list[dict], alphas: list[float], nat: Optional[dict],
               out: Path) -> None:
    """Both arms, per mask fraction and alpha: what each one buys and what it costs.

    This panel used to plot only the difference (corrected minus naive). The reason was
    that both arms meant four colors times two LINESTYLES -- eight lines that did not
    group -- while the quantity a reader wants is the vertical distance within each
    pair. The cost of that choice was stated in the same breath and is the reason it is
    reversed here: the difference throws away the absolute level, and a +1 gain means
    something very different at pLDDT 70 than at 53.

    Encoding the arm as LIGHTNESS inside each fraction's own hue is what makes both arms
    affordable. The eight lines read as four same-hue pairs, the corrected arm is the
    darker and visually dominant one, and the vertical gap -- the old difference -- is
    still right there to be read off, now on top of a visible baseline. Marker fill
    doubles the cue (hollow = naive) so the arm is never color-alone.

    The difference itself is not lost from the figure set: figure_three keeps it as the
    two corrected-minus-naive heatmap panels, where a signed quantity with a meaningful
    zero gets a diverging ramp and a printed number per cell.

    Rows: what it buys (property divergence) and what it costs (clean pLDDT). Columns:
    one per alpha, because the corrector's value is not a constant -- at alpha=0 there
    is no off-manifold push to undo, so no grid measured at alpha=0 alone can find it.
    """
    alphas = [a for a in alphas if a > 0]
    fig, axes = plt.subplots(2, len(alphas), figsize=(5.2 * len(alphas), 6.0),
                             sharex=True, sharey="row", facecolor=SURFACE, squeeze=False)
    rounds_seen = [0] + sorted({c["k"] for c in cells})
    for j, alpha in enumerate(alphas):
        for i, row in enumerate(("property", "plddt")):
            ax = axes[i][j]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, lw=0.8, alpha=0.9)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=INK2, labelsize=9)
            # Row 0's zero means "no divergence"; row 1 has no meaningful zero, so it
            # gets the natural starting proteins as its reference instead of a 0 rule.
            if row == "property":
                ax.axhline(0, color=INK2, lw=1.1, zorder=2)
            elif nat and nat.get("plddt"):
                ax.axhline(nat["plddt"], color=INK2, lw=1.1, ls="--", zorder=2)
                if j == 0:
                    ax.text(0.2, nat["plddt"] + 0.6,
                            f"natural starts ({nat['plddt']:.1f})",
                            color=INK2, fontsize=8, va="bottom")
            for frac in sorted(MASK_COLORS):
                sel = sorted((c for c in cells if abs(c["frac"] - frac) < 1e-9),
                             key=lambda c: c["k"])
                for arm in (False, True):
                    spec = ARM_STYLE[arm]
                    pts = []
                    for c in sel:
                        if row == "property":
                            v = c["eff"].get((alpha, arm))
                        else:
                            v = c["fold_arm"].get((arm, alpha), {}).get("plddt")
                        if v is not None:
                            pts.append((c["k"], v))
                    if not pts:
                        continue
                    # 0 rounds: neither the loop nor the correction has run, so both arms
                    # are the same protein. For divergence that is exactly 0; for pLDDT it
                    # is the natural start. Construction, not a measurement, but it is the
                    # honest left end of every line -- and it is what makes the whole drop
                    # visible rather than starting the story at round 1.
                    anchor = 0.0 if row == "property" else (nat or {}).get("plddt")
                    xs = [k for k, _ in pts]
                    ys = [v for _, v in pts]
                    if anchor is not None:
                        xs, ys = [0] + xs, [anchor] + ys
                    color = shade(MASK_COLORS[frac],
                                  toward_black=spec.get("toward_black", 0.0),
                                  toward_white=spec.get("toward_white", 0.0))
                    style = dict(color=color, marker="o", ms=5.6, zorder=3 + int(arm),
                                 markerfacecolor=color if spec["filled"] else SURFACE,
                                 mec=color, mew=1.4)
                    if len(xs) == 1:
                        ax.plot(xs, ys, ls="none", **style)
                    else:
                        ax.plot(xs, ys, lw=2.2 if arm else 1.6, **style)
            if i == 0:
                ax.set_title(f"$\\alpha$={alpha:g}", color=INK, fontsize=10.5,
                             loc="left", pad=5)
            if j == 0:
                ax.set_ylabel("property bought\n($\\Delta$gravy divergence)" if i == 0
                              else "foldability\n(clean pLDDT)",
                              color=INK, fontsize=10)
            if i == 1:
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlim(left=-0.22)
                ax.set_xticks(rounds_seen)
                ax.set_xticklabels([str(k) for k in rounds_seen])
                ax.set_xlabel("rounds; 0 = the un-decoded start", color=INK, fontsize=10)
    # Two legends, because the panel encodes two things and one combined list of eight
    # entries would hide that: hue = mask fraction, lightness/fill = arm. They are built
    # by hand rather than collected from labels so each shows the encoding in isolation.
    from matplotlib.lines import Line2D
    hue_keys = [Line2D([], [], color=MASK_COLORS[f], lw=2.2, marker="o", ms=5.6,
                       mec=MASK_COLORS[f], label=f"{100*f:g}%")
                for f in sorted(MASK_COLORS)]
    grey = "#7a7975"
    arm_keys = [
        Line2D([], [], color=shade(grey, toward_white=ARM_STYLE[False]["toward_white"]),
               lw=1.6, marker="o", ms=5.6, mew=1.4,
               mec=shade(grey, toward_white=ARM_STYLE[False]["toward_white"]),
               markerfacecolor=SURFACE, label="naive (hollow, pale)"),
        Line2D([], [], color=shade(grey, toward_black=ARM_STYLE[True]["toward_black"]),
               lw=2.2, marker="o", ms=5.6, mew=1.4,
               mec=shade(grey, toward_black=ARM_STYLE[True]["toward_black"]),
               label="corrected (solid, dark)"),
    ]
    leg1 = axes[0][-1].legend(handles=hue_keys, frameon=False, fontsize=8.5,
                              labelcolor=INK2, loc="upper left",
                              title="masked per round",
                              title_fontproperties={"size": 8.5})
    axes[0][-1].add_artist(leg1)
    axes[0][-1].legend(handles=arm_keys, frameon=False, fontsize=8.5, labelcolor=INK2,
                       loc="upper left", bbox_to_anchor=(0.30, 1.0),
                       title="arm", title_fontproperties={"size": 8.5})
    fig.suptitle("Both arms, per mask fraction: what each buys (top) and what it costs "
                 "(bottom)\nthe vertical gap within a color pair is what the corrector "
                 "changes", color=INK, fontsize=10.5, x=0.012, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")



def figure_three(cells: list[dict], alpha: float, nat: Optional[dict], out: Path) -> None:
    """The grid as a grid: rounds x mask fraction, one heatmap per quantity.

    Lines were the wrong form once the second knob was real. Four mask fractions as four
    series over rounds is a 2-D field drawn as 1-D slices, and it makes an unmeasured cell
    indistinguishable from a cell between two markers. A heatmap puts one square per
    (rounds, fraction) and leaves the holes visibly empty, which is also the honest way to
    show a rectangle that is not yet full.

    Three panels, and the color job differs per panel, which is the whole reason not to use
    one ramp for all three:
      - property gained and pLDDT are MAGNITUDES -> one hue, light to dark (sequential)
      - corrected minus naive has a meaningful ZERO -> two hues with a neutral midpoint
        (diverging), symmetric about 0 so that the midpoint is the midpoint
    Every square is annotated with its value, so the reading never depends on judging a
    color, and the color carries the pattern.
    """
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm

    rounds = sorted({c["k"] for c in cells})
    fracs = sorted({c["frac"] for c in cells})
    idx = {(c["k"], c["frac"]): c for c in cells}

    def grid(fn):
        m = np.full((len(fracs), len(rounds)), np.nan)
        for i, f in enumerate(fracs):
            for j, k in enumerate(rounds):
                c = idx.get((k, f))
                if c is None:
                    continue
                v = fn(c)
                if v is not None:
                    m[i, j] = v
        return m

    prop = grid(lambda c: c["eff"].get((alpha, True)))
    pl = grid(lambda c: c["fold_arm"].get((True, alpha), {}).get("plddt"))
    gap = grid(lambda c: (lambda a_, b_: None if a_ is None or b_ is None else a_ - b_)(
        c["fold_arm"].get((True, alpha), {}).get("plddt"),
        c["fold_arm"].get((False, alpha), {}).get("plddt")))
    # GLP loss enters ONLY as the paired corrected-minus-naive difference. The absolute
    # value is banned as a quality metric (SS19.3): both arms sit below the
    # real-activation baseline, so "lower" does not mean "more protein-like". Negative
    # here = the correction moved the final activation toward the prior's own notion of
    # typical, which is a statement about the operator and not about the protein. It needs
    # no fold stage, so it is filled wherever the property panel is.
    loss = grid(lambda c: c["loss_arm"].get(("gap", alpha)))

    lim = float(np.nanmax(np.abs(gap))) if np.isfinite(gap).any() else 1.0
    llim = float(np.nanmax(np.abs(loss))) if np.isfinite(loss).any() else 1.0
    panels = [
        ("Property gained\n(corrected arm)", prop, "Greens", None, "{:.2f}"),
        ("Foldability\n(clean pLDDT, corrected)", pl, "Blues", None, "{:.0f}"),
        ("Corrector vs naive\n(pLDDT, 0 = no difference)", gap, "RdBu",
         TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), "{:+.1f}"),
        # Reversed ramp: for GLP loss LOWER is "nearer the prior's typical", so the cool
        # end has to mean the same direction as the cool end next door (corrector ahead).
        ("Corrector vs naive\n(GLP loss, operator diagnostic)", loss, "RdBu_r",
         TwoSlopeNorm(vmin=-llim, vcenter=0.0, vmax=llim), "{:+.3f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 3.5), facecolor=SURFACE)
    for ax, (title, m, cmap, norm, numfmt) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        im = ax.imshow(m, cmap=cmap, norm=norm, aspect="auto", origin="lower")
        ax.set_xticks(range(len(rounds)), [str(k) for k in rounds])
        ax.set_yticks(range(len(fracs)), [f"{100*f:g}%" for f in fracs])
        ax.set_xlabel("rounds", color=INK, fontsize=10)
        ax.set_ylabel("masked per round", color=INK, fontsize=10)
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=6)
        ax.tick_params(colors=INK2, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i in range(len(fracs)):
            for j in range(len(rounds)):
                if not np.isfinite(m[i, j]):
                    # an unrun cell, said rather than left to look like a gap in a line
                    ax.text(j, i, "·", ha="center", va="center", color=GRID, fontsize=14)
                    continue
                # ink on the light half of the ramp, paper on the dark half
                scale = (abs(norm.vmax) if norm is not None else np.nanmax(m))
                rel = abs(m[i, j]) / (scale if scale else 1.0)
                ax.text(j, i, numfmt.format(m[i, j]), ha="center", va="center",
                        fontsize=8, color=("#ffffff" if rel > 0.62 else INK))
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=INK2, labelsize=8)
    fig.suptitle(f"The grid as a grid, $\\alpha$={alpha:g}   "
                 f"(· = not run; natural starts fold at "
                 f"{nat['plddt']:.1f} pLDDT)" if nat and nat.get("plddt") else
                 f"The grid as a grid, $\\alpha$={alpha:g}   (· = not run)",
                 color=INK, fontsize=10.5, x=0.012, ha="left", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")



def figure_four(cells: list[dict], alpha: float, nat: Optional[dict], out: Path) -> None:
    """Property bought against the cost -- measured two ways, because they disagree.

    The GLP loss panel is included because the prior's own score is the natural thing to
    reach for and it must be seen failing rather than described as failing. SS19.3 bans
    the absolute diffusion loss as a quality metric -- both arms score BELOW the
    real-activation baseline, so low does not mean protein-like -- and per-sequence it
    tracks pLDDT (Spearman +0.405 within cell/alpha/arm) rather than the property
    (-0.117), with the WRONG sign: higher loss goes with higher pLDDT.

    The left panel pays in pLDDT, which is the obvious cost axis and the WRONG one here.
    pLDDT is gamed by exactly the composition shift strong steering produces: at 10x20%,
    alpha=5 the corrected arm's clean rows are 36.1% Leu+Val against ~16% in natural
    proteins, and pLDDT RISES from 46.4 to 62.1 as alpha goes 0 -> 5. Those rows pass the
    degeneracy gate (19 distinct amino acids), so the gate does not catch it either. A
    frontier drawn on pLDDT therefore recommends the most composition-damaged setting
    precisely because it is the most damaged.

    The right panel pays in composition distance -- how far the amino-acid distribution
    has moved from natural, in percentage points. It is the damage itself rather than a
    model's opinion of it, so the intervention cannot flatter it.

    Both are drawn, at the same scale of y, so the disagreement is the point. Where the
    two panels pick the same setting, the choice is safe; where they diverge, pLDDT is
    the one to distrust (CLAUDE.md finding 3: no naturalness metric is safe, and which one
    fails depends on the property steered).
    """
    nat_pl = nat["plddt"] if (nat and nat.get("plddt")) else None
    if nat_pl is None:
        return
    specs = [("foldability given up\n(pLDDT below the natural %.1f)" % nat_pl,
              lambda c: (lambda v: None if v is None else nat_pl - v)(
                  c["fold_arm"].get((True, alpha), {}).get("plddt")), "gamed by the steering"),
             ("composition moved\n(pp from the natural distribution)",
              lambda c: c["comp_arm"].get((True, alpha)), "the damage itself"),
             ("GLP diffusion loss\n(corrected arm, absolute)",
              lambda c: c["loss_arm"].get(("abs", True, alpha)),
              "banned as quality (§19.3) -- shown to see it disagree")]
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.2), sharey=True, facecolor=SURFACE)
    for ax, (xlab, costfn, note) in zip(axes, specs):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
        pts = []
        for c in cells:
            pr, co = c["eff"].get((alpha, True)), costfn(c)
            if pr is not None and co is not None:
                pts.append((co, pr, c["k"], c["frac"]))
        if not pts:
            continue
        front = [p for p in pts if not any(q[0] <= p[0] and q[1] > p[1] for q in pts)]
        front.sort()
        if len(front) > 1:
            ax.plot([p[0] for p in front], [p[1] for p in front], color=INK2, lw=1.4,
                    ls=(0, (6, 3)), zorder=2)
        for x, y, k, f in pts:
            on = (x, y, k, f) in front
            ax.plot(x, y, marker="o", ms=11 if on else 8,
                    color=MASK_COLORS.get(f, INK2), mec=INK if on else SURFACE,
                    mew=1.8 if on else 1.2, ls="none", zorder=4)
            ax.annotate(f"{k}$\\times${100*f:g}%", (x, y), xytext=(9, -3),
                        textcoords="offset points", color=INK if on else INK2,
                        fontsize=9 if on else 8.5,
                        fontweight="bold" if on else "normal")
        ax.set_xlabel(xlab, color=INK, fontsize=10)
        ax.set_title(note, color=INK2, fontsize=9.5, loc="left", pad=5)
    axes[0].set_ylabel("property gained ($\\Delta$gravy divergence)", color=INK, fontsize=10)
    fig.suptitle(f"What each setting buys, and what it costs -- three cost axes that "
                 f"disagree ($\\alpha$={alpha:g}, corrected)\n"
                 "up-left is better; outlined points are undominated on that axis",
                 color=INK, fontsize=10.5, x=0.012, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("GLP_RUNS_ROOT", "runs"))
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--natural", help="folded natural-starts dir (the pLDDT zero)")
    ap.add_argument("--alpha", type=float, default=5.0,
                    help="alpha the property panel is read at (default 5)")
    ap.add_argument("--out", default="docs/figures/rounds_mask_grid.png")
    ap.add_argument("--out4", default="docs/figures/rounds_mask_tradeoff.png",
                    help="fourth figure: property bought vs foldability given up")
    ap.add_argument("--out3", default="docs/figures/rounds_mask_heatmap.png",
                    help="third figure: the grid as a heatmap, at --alpha")
    ap.add_argument("--out2", default="docs/figures/rounds_mask_alpha.png",
                    help="second figure: efficacy vs coverage, per mask fraction and alpha")
    args = ap.parse_args()

    # same column the table uses -- the per-row signed property change
    prop_col = f"delta_{args.property}"
    root = Path(args.runs_root) / STEER_ROOT.name
    cells = collect(root, prop_col)
    if not cells:
        raise SystemExit("no folded cells found")

    axis = sorted([c for c in cells if abs(c["frac"] - 0.10) < 1e-9], key=lambda c: c["k"])
    nat = summarise(Path(args.natural), prop_col) if args.natural else None

    fig = plt.figure(figsize=(11.0, 5.4), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.92], hspace=0.16, wspace=0.26,
                          left=0.07, right=0.97, top=0.88, bottom=0.11)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[1, 0], sharex=axA)
    axC = fig.add_subplot(gs[:, 1])

    for ax in (axA, axB, axC):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)

    # Round 0 is the un-decoded starting protein: no generation has happened, so the
    # property has not moved (divergence 0 by construction, not measured) and the
    # foldability is the natural starts' own. Both arms share it -- the correction cannot
    # have run either. It anchors the axis: without it panel B's fall has no origin and
    # r1's 72.2 reads as a level rather than as a 3-point drop already taken.
    ks = [0] + [c["k"] for c in axis]
    nat_plddt = nat["plddt"] if (nat and nat["plddt"]) else None

    # ---- A: what the corrector buys
    for arm, label in ((False, "naive"), (True, "corrected")):
        y = [0.0] + [c["eff"].get((args.alpha, arm)) for c in axis]
        axA.plot(ks, y, color=SERIES[label], lw=2.0, marker="o", ms=5.5,
                 mec=SURFACE, mew=1.2, label=label, zorder=3)
    axA.set_ylabel(f"$\\Delta${args.property} divergence", color=INK, fontsize=10)
    axA.set_title(f"A  What the corrector buys (attributable, $\\alpha$={args.alpha:g})",
                  color=INK, fontsize=10.5, loc="left", pad=6)
    axA.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    plt.setp(axA.get_xticklabels(), visible=False)

    # ---- B: what the operator costs, at alpha=0 so no steering is in it
    for arm, label in ((False, "naive"), (True, "corrected")):
        y = [nat_plddt] + [c["fold_arm"].get((arm, 0.0), {}).get("plddt") for c in axis]
        axB.plot(ks, y, color=SERIES[label], lw=2.0, marker="o", ms=5.5,
                 mec=SURFACE, mew=1.2, label=label, zorder=3)
    if nat and nat["plddt"]:
        axB.axhline(nat["plddt"], color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=2)
        axB.annotate(f"natural starts ({nat['plddt']:.1f})",
                     (ks[-1], nat["plddt"]), xytext=(-4, -12),
                     textcoords="offset points", color=INK2, fontsize=8.5, ha="right")
    axB.set_xscale("symlog", linthresh=1)
    # symlog's linear stretch is symmetric about 0, so it reserves room for -1 that no
    # data can occupy; clip it or the axis opens with a quarter-panel of blank.
    axB.set_xlim(left=-0.22)
    axB.set_xticks(ks)
    axB.set_xticklabels([str(k) for k in ks])
    axB.set_xlabel("rounds (mask 10% per round); 0 = the un-decoded start", color=INK, fontsize=10)
    axB.set_ylabel("clean pLDDT at $\\alpha$=0", color=INK, fontsize=10)
    axB.set_title("B  What the decoding loop costs (both arms)", color=INK,
                  fontsize=10.5, loc="left", pad=6)
    axB.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left")

    # ---- C: coverage is the controlling variable
    marks = {0.025: "^", 0.05: "s", 0.10: "o", 0.20: "D"}
    for c in cells:
        pl = c["fold_arm"].get((False, 0.0), {}).get("plddt")
        if pl is None:
            continue
        axC.plot(100 * c["cover"], pl, marker=marks.get(c["frac"], "o"), ms=8,
                 color=SERIES["naive"], mec=SURFACE, mew=1.4, zorder=3, ls="none")
        x = 100 * c["cover"]
        left = x > 80                      # otherwise the label leaves the axes
        dy = {0.025: 7, 0.10: -3}.get(c["frac"], -3) if 20 < x < 30 else -3
        axC.annotate(f"{c['k']}$\\times${100*c['frac']:g}%", (x, pl),
                     xytext=(-7 if left else 7, dy), textcoords="offset points",
                     color=INK2, fontsize=8.5, ha="right" if left else "left")
    if nat and nat["plddt"]:
        axC.axhline(nat["plddt"], color=INK2, lw=1.2, ls=(0, (5, 4)), zorder=2)
        axC.annotate("natural starts", (2, nat["plddt"]), xytext=(2, 5),
                     textcoords="offset points", color=INK2, fontsize=8.5)
    axC.set_xlim(0, 104)
    axC.set_xlabel("coverage: distinct residues rewritten (%)", color=INK, fontsize=10)
    axC.set_ylabel("clean pLDDT at $\\alpha$=0, naive arm", color=INK, fontsize=10)
    axC.set_title("C  pLDDT vs coverage, every folded cell", color=INK,
                  fontsize=10.5, loc="left", pad=6)
    # Marks where the near-linear stretch ends. Stated as geometry, not as a claim about
    # what causes it -- the caption's job, not the panel's.
    axC.axvspan(65, 104, color=GRID, alpha=0.45, zorder=0, lw=0)
    # top of the band: the bottom is where the two highest-coverage cells sit
    axC.annotate("beyond 65% coverage\npLDDT stops falling", (84, 0.80),
                 xycoords=("data", "axes fraction"), color=INK2, fontsize=8.5,
                 ha="center", va="bottom")

    all_alphas = sorted({a for c in cells for (a, _) in c["eff"]})
    figure_two(collect(root, prop_col, require_fold=False), all_alphas, nat,
                   Path(args.out2))

    figure_three(collect(root, prop_col, require_fold=False), args.alpha, nat,
                 Path(args.out3))
    figure_four(cells, args.alpha, nat, Path(args.out4))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")
    print("\ncells plotted:")
    for c in cells:
        print(f"  {c['k']:>3} x {100*c['frac']:>5.1f}%  cover {100*c['cover']:>5.1f}%  "
              f"pLDDT nai {c['fold_arm'].get((False,0.0),{}).get('plddt')}")


if __name__ == "__main__":
    main()
