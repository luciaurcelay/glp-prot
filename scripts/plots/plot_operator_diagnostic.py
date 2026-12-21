#!/usr/bin/env python
"""What the correction operator does to an activation, across every condition we ran.

This is the GLP measured on its own terms, with no decoding loop in the way.
`off_manifold_diagnostic.csv` (written by run_steering.py's Part 0) scores the same
2000 held-out activations three times -- unsteered, steered, and after ONE correction
pass -- so the only thing that varies between the second and third is whether the
operator executed. No Gibbs iteration, no re-embedding, no folding.

It gets its own figure rather than a panel on the efficacy one, because it does not
live on that figure's axis. The diagnostic runs before any generation, so it is
identical in every cell of the decoding grid; plotted against a decoding setting it is
a flat line by construction. What it DOES vary over is the thing the operator is asked
to undo, and the runs happen to span that enormously:

    * two model scales            ESM-2 500M (baseline loss 0.869) and 650M (0.975)
    * two steering methods        difference-of-means property vectors, SAE feature clamps
    * many targets                GRAVY / charge / instability / thermostability;
                                  SAE features for helix, strand, coiled-coil, zinc
    * a perturbation range of     +0.002 to +872 in excess loss -- 5.6 orders of magnitude

Pooling all of it is the point. Each run alone shows a correction that works; together
they show WHAT KIND of operator it is, which is the part a single run cannot say.

The headline it draws: on the SAE arm the relationship between how far steering pushes
an activation off-manifold and how far it still is afterwards is a straight line on
log-log with slope ~1.03 over 3.6 decades. Slope one means the operator removes a fixed
FRACTION (~77%), not a fixed amount -- its behaviour is scale-free over the whole range
anyone has driven it. The difference-of-means arm sits higher (~92% removed) but across
a much narrower range, so it is drawn as points without a fit line: 19 points over half
a decade cannot support a law, and drawing one would claim a precision we do not have.

Two deliberate restraints, both of which the data punishes otherwise:

    1. "Fraction of the excess removed" is only plotted where the excess is big enough
       for the ratio to mean anything. At +0.005 of excess the arithmetic says "960%
       removed", which is a statement about dividing by nearly zero. run_steering.py
       guards the same ratio the same way (excess > 2% of baseline); the left panel,
       which plots the raw before/after, carries those points honestly instead.
    2. Below the operator's own floor nothing is claimed. At small perturbation the
       corrected activation lands ~0.04 BELOW the unsteered baseline -- a denser region
       than the protein started in. That is a real and repeatable property of the
       operator (it is why "136% of the excess" appears in the alpha=1 runs), so the
       floor is drawn as a reference line rather than explained away.

What this figure does NOT say, and the caption must not either: that any of this
survives decoding. SS19.3 measures that separately and finds ~5% of the activation-space
gap left after re-embedding. Both facts are reported; neither explains the other.

Usage:
    python scripts/plots/plot_operator_diagnostic.py
    python scripts/plots/plot_operator_diagnostic.py --runs-root runs --out docs/figures/operator.png
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from glp_plm.experiments import style

#: Excess below this is not allowed to produce a "fraction removed". Same rule as
#: run_steering.py: 2% of the unsteered baseline loss, which lands at ~0.017.
RATIO_FLOOR_FRAC = 0.02

#: Model scale per runs/<root>/, for the marker shape. Anything unlisted is skipped
#: rather than guessed -- a wrong scale label is worse than a missing point.
SCALE = {
    "uniref50_500m_4096_d24_steering": ("500M", "o"),
    "steering_crg": ("500M", "o"),
    "esm650m_100m_4096_d24_steer": ("650M", "^"),
}


def method_of(leaf: str) -> str | None:
    """Steering method from the run leaf. The two are not interchangeable: a clamp sets
    an SAE feature to a target value, a diff-of-means vector adds a direction."""
    if "_sae_" in leaf:
        return "SAE feature clamp"
    if "_diffmean_" in leaf:
        return "difference-of-means"
    return None


def load_one(path: Path):
    """[(alpha, n, mean pre-excess, mean post-excess)] for one diagnostic CSV.

    Excess is PAIRED per activation against that activation's own unsteered loss, so
    the spread of the 2000 proteins cancels instead of being carried into every number.
    Rows without both a steered and a corrected arm are dropped: the early runs wrote
    the steered arm only, and a missing corrector is not a corrector that did nothing.
    """
    by: dict = defaultdict(dict)
    with open(path) as f:
        rd = csv.DictReader(f)
        if "corrected" not in (rd.fieldnames or []):
            return None, None          # pre-correction-era schema
        for r in rd:
            by[(r["alpha"], r["corrected"] == "True")][int(r["sample_idx"])] = float(
                r["diffusion_loss"])
    base = by.get(("baseline", False))
    if not base:
        return None, None
    pts = []
    for a in sorted({a for a, _ in by if a != "baseline"}, key=float):
        pre, post = by.get((a, False), {}), by.get((a, True), {})
        idx = [i for i in pre if i in post and i in base]
        if not idx:
            continue
        pts.append((float(a), len(idx),
                    statistics.mean(pre[i] - base[i] for i in idx),
                    statistics.mean(post[i] - base[i] for i in idx)))
    return pts, statistics.mean(base.values())


def collect(runs_root: Path):
    """Every distinct condition, deduplicated.

    Deduplication is not cosmetic. The decoding-grid ablations wrote 79 run directories
    that share one steering vector and one activation set, so their diagnostics are
    byte-identical; plotted as 79 points they would outvote every other condition and
    turn a survey of the operator into a picture of which experiment we ran most often.
    Identical (root, alpha, pre, post) signatures collapse to one point.
    """
    seen, out = {}, []
    for path in sorted(runs_root.glob("*/*/off_manifold_diagnostic.csv")):
        root, leaf = path.parts[-3], path.parts[-2]
        meth, scale = method_of(leaf), SCALE.get(root)
        if meth is None or scale is None:
            continue
        pts, base = load_one(path)
        if not pts:
            continue
        key = (root, meth, tuple((a, round(x, 4), round(y, 4)) for a, _, x, y in pts))
        if key in seen:
            seen[key].append(leaf)
            continue
        seen[key] = [leaf]
        out.append({"root": root, "leaf": leaf, "method": meth, "scale": scale[0],
                    "marker": scale[1], "baseline": base, "points": pts})
    return out, sum(len(v) for v in seen.values())


def fit_loglog(xy):
    """OLS slope/intercept of log10(post) on log10(pre), plus r. Positive pairs only."""
    pairs = [(math.log10(x), math.log10(y)) for x, y in xy if x > 0 and y > 0]
    if len(pairs) < 3:
        return None
    lx = [p[0] for p in pairs]
    ly = [p[1] for p in pairs]
    mx, my = statistics.mean(lx), statistics.mean(ly)
    sxx = sum((a - mx) ** 2 for a in lx)
    sxy = sum((a - mx) * (b - my) for a, b in pairs)
    syy = sum((b - my) ** 2 for b in ly)
    slope = sxy / sxx
    return slope, my - slope * mx, sxy / math.sqrt(sxx * syy), len(pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="docs/figures/operator_diagnostic.png")
    ap.add_argument("--fit-method", default="SAE feature clamp",
                    help="the only arm whose range supports a fit line")
    args = ap.parse_args()

    conds, n_files = collect(Path(args.runs_root))
    if not conds:
        raise SystemExit(f"no usable diagnostics under {args.runs_root}/*/*/")

    methods = ["difference-of-means", "SAE feature clamp"]
    colors = {"difference-of-means": style.PURPLE_LIGHT,
              "SAE feature clamp": style.ORANGE_MID}
    floor = statistics.mean(c["baseline"] for c in conds) * RATIO_FLOOR_FRAC

    flat = [(c["method"], c["marker"], c["scale"], a, n, x, y)
            for c in conds for a, n, x, y in c["points"]]
    print(f"{len(conds)} distinct conditions from {n_files} run dirs, "
          f"{len(flat)} (condition, alpha) points")

    style.apply_style()
    plt.rcParams.update({"font.size": 7})
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(7.0, 2.9), facecolor=style.SURFACE,
        gridspec_kw={"wspace": 0.26, "width_ratios": [1.15, 1.0]})
    for ax in (axA, axB):
        ax.set_facecolor(style.SURFACE)
        ax.grid(False)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=6.2, length=0, pad=2)

    # ---- A: where it starts vs where it ends -------------------------------
    # Log-log, because the perturbation spans 5.6 decades and a linear axis would put
    # every property-steering run in one pixel at the origin. The y axis is symlog:
    # post-correction excess goes NEGATIVE at small perturbation and that sign is a
    # finding, not a rounding error, so the axis has to be able to show it.
    xs_all = [x for *_, x, _ in flat if x > 0]
    axA.set_xscale("log")
    axA.set_yscale("symlog", linthresh=0.05, linscale=0.45)
    lo, hi = min(xs_all) * 0.6, max(xs_all) * 1.8
    axA.plot([lo, hi], [lo, hi], color=style.BASELINE, lw=1.0, ls=(0, (3, 2.5)),
             zorder=1)
    axA.axhline(0.0, color=style.BASELINE, lw=0.9, zorder=1)

    for meth in methods:
        for marker in ("o", "^"):
            pts = [(x, y) for m, mk, _, _, _, x, y in flat if m == meth and mk == marker]
            if not pts:
                continue
            axA.scatter([p[0] for p in pts], [p[1] for p in pts], s=11,
                        marker=marker, color=colors[meth], alpha=0.75, lw=0,
                        zorder=4)

    fit = fit_loglog([(x, y) for m, *_, x, y in flat if m == args.fit_method])
    if fit:
        slope, icpt, r, n = fit
        fx = [p for p in (0.2, max(xs_all))]
        axA.plot(fx, [10 ** (icpt + slope * math.log10(v)) for v in fx],
                 color=colors[args.fit_method], lw=1.0, zorder=3)
        print(f"  {args.fit_method}: slope={slope:.3f} r={r:.4f} n={n} "
              f"(fixed fraction removed = {1 - 10 ** icpt:.1%} if slope==1)")
        # Anchored to the fit's own midpoint and pushed BELOW the line: above it the
        # text ran into the identity line's label, which is the one thing on this panel
        # it must not be confused with.
        mid = 10 ** (math.log10(fx[0]) + 0.62 * (math.log10(fx[1]) - math.log10(fx[0])))
        axA.annotate(f"slope {slope:.2f}, $r$={r:.2f}\n{1 - 10 ** icpt:.0%} removed "
                     "at every size", (mid, 10 ** (icpt + slope * math.log10(mid))),
                     textcoords="offset points", xytext=(6, -14), fontsize=6,
                     color=colors[args.fit_method], ha="left")

    axA.annotate("no correction", (hi * 0.5, hi * 0.5), textcoords="offset points",
                 xytext=(-3, 4), fontsize=6, color=style.MUTED, ha="right",
                 rotation=29, rotation_mode="anchor")
    # Right-hand end, not the left: at the left it sat on top of the y tick labels,
    # where symlog already crowds 0 against -10^-2.
    axA.annotate("fully restored", (hi * 0.9, 0.0), textcoords="offset points",
                 xytext=(0, 3), fontsize=6, color=style.MUTED, ha="right")
    axA.set_xlim(lo, hi)
    # Explicit ticks: symlog's own choice puts -10^-2 inside the linear zone, hard
    # against the 0 label, and the two collide at this size.
    axA.set_yticks([-0.1, 0, 1, 100])
    axA.set_yticklabels(["$-0.1$", "0", "1", "100"])
    axA.set_xlabel("how far steering pushed it off-manifold\n"
                   "(GLP loss above the unsteered activation)",
                   color=style.INK, fontsize=7, labelpad=2)
    axA.set_ylabel("how far it still is, after one pass", color=style.INK,
                   fontsize=7, labelpad=2)

    # ---- B: the fraction removed, where that ratio is meaningful -----------
    for meth in methods:
        for marker in ("o", "^"):
            pts = [(x, (x - y) / x) for m, mk, _, _, _, x, y in flat
                   if m == meth and mk == marker and x > floor]
            if not pts:
                continue
            axB.scatter([p[0] for p in pts], [p[1] * 100 for p in pts], s=11,
                        marker=marker, color=colors[meth], alpha=0.75, lw=0, zorder=4)
    axB.set_xscale("log")
    axB.axhline(100.0, color=style.BASELINE, lw=1.0, ls=(0, (3, 2.5)), zorder=1)
    axB.annotate("back to the unsteered activation", (max(xs_all), 100),
                 textcoords="offset points", xytext=(0, 3), fontsize=6,
                 color=style.MUTED, ha="right")
    for meth in methods:
        v = [(x - y) / x * 100 for m, *_, x, y in flat if m == meth and x > floor]
        if v:
            print(f"  {meth}: median {statistics.median(v):.1f}% removed "
                  f"over n={len(v)} (excess > {floor:.3f})")
    axB.set_ylim(30, 185)
    axB.set_xlabel("how far steering pushed it off-manifold\n"
                   "(GLP loss above the unsteered activation)",
                   color=style.INK, fontsize=7, labelpad=2)
    axB.set_ylabel("% of that distance removed", color=style.INK, fontsize=7,
                   labelpad=2)
    axB.text(0.02, 0.03, f"below {floor:.2f} excess the ratio is undefined;\n"
             "those points are on the left panel only", transform=axB.transAxes,
             fontsize=5.8, color=style.MUTED, va="bottom", ha="left")

    handles = [plt.Line2D([], [], ls="", marker="o", ms=3.4, color=colors[m], label=m)
               for m in methods]
    handles += [plt.Line2D([], [], ls="", marker=mk, ms=3.4, color=style.SECONDARY,
                           label=f"ESM-2 {s}") for s, mk in (("500M", "o"), ("650M", "^"))]
    leg = axA.legend(handles=handles, frameon=False, fontsize=6, loc="upper left",
                     handlelength=1.0, handletextpad=0.4, borderpad=0.0,
                     labelspacing=0.28)
    for t in leg.get_texts():
        t.set_color(style.INK)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=400, facecolor=style.SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
