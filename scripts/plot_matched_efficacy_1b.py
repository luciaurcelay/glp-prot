#!/usr/bin/env python
"""The six configurations of the 1B cell on the efficacy x foldability plane, per host.

Everything is PAIRED against one reference, `naive + random` -- Huang et al.'s own
generation procedure -- on the same init protein, and that reference sits at the origin.
Absolute pLDDT is printed beside each point but is not the axis: between-protein variance
on absolute pLDDT is ~5 points, which swamps a 5-point paired difference and draws six
overlapping intervals that say nothing about the comparison actually being made. ONE
reference, so one zero (CLAUDE.md's two-zeros trap is differencing each arm against its
OWN control, which is not what this does).

The companion to `plot_property_forest_1b.py`, which ranks the same six configurations on
the property axis alone and prints pLDDT at the margin. The forest cannot show the one
thing the GPS-0 claim rests on: that `corrected + off_manifold` and `corrected + random`
sit at the SAME efficacy and at different foldability. On a plane that is the vertical gap
between two points at one x, which is what this draws.

Same cell, same estimand, same resamples as the forest: R8xT4, gravy, the 1B prior, both
hosts, alpha=5 by default, 20 held-out starts a direction, each alpha row differenced
against its OWN arm's alpha=0 row on the SAME init protein, down sign-flipped. Both axes
carry a 95% interval from ONE coherent bootstrap of the shared inits, so the gap between
two points stays paired on proteins.

What the figure states, and what it does not. It plots where each configuration lands; it
does not label a winner. "At matched efficacy" is a claim about ONE pair whose efficacy
interval covers zero -- that pair is drawn with a connector and its two deltas printed.
Any other vertical comparison on this plane is NOT at matched efficacy and the x positions
say so.

Usage:
    python scripts/plot_matched_efficacy_1b.py
    python scripts/plot_matched_efficacy_1b.py --metric ptm --alpha 3 --ungated
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402
from glp_plm.experiments import style  # noqa: E402
from plot_property_forest_1b import HOSTS, RULES, ci, load, per_init  # noqa: E402

# (arm, rule, published name, marker, where the label sits relative to the point)
POINTS = [
    ("naive", "random", "AS (Huang)", "o", (0, -16)),
    ("naive", "relatedness", "ASPO (Huang)", "s", (0, -16)),
    ("naive", "off_manifold", None, "D", (0, -16)),
    ("corrected", "random", None, "o", (0, 12)),
    ("corrected", "relatedness", None, "s", (0, -16)),
    ("corrected", "off_manifold", "GPS-0", "D", (0, 12)),
]
# Colour encodes the RULE, lightness the arm: the two axes of the 2x3 design are the two
# channels, so a reader finds "the blue pair" or "the dark points" without the legend.
# `off_manifold` is shown as `density` -- it is the GLP's own density, and the flag name
# reads as a judgement it does not make. The flag is unchanged.
RULE_LABEL = {"random": "random", "relatedness": "relatedness", "off_manifold": "density"}
RULE_COLORS = {
    # ORANGE_DARK (#d63226) reads as red, not as dark orange, so the pair is ORANGE_MID
    # against a tint of it: unmistakably one hue at two lightnesses.
    "random": {"naive": "#f9c08c", "corrected": style.ORANGE_MID},
    "relatedness": {"naive": style.BLUE_LIGHT, "corrected": style.BLUE_DARK},
    "off_manifold": {"naive": style.PURPLE_LIGHT, "corrected": style.PURPLE_DARK},
}


def measure(host_dir: str, alpha: float, gated: bool, metric: str, n_boot: int, seed: int):
    """Mean + 95% CI on BOTH axes per configuration, from one coherent resample."""
    j = {"plddt": 1, "ptm": 2}[metric]
    arms = {}
    for rule in RULES:
        d = load(host_dir, rule, gated)
        for arm in ("naive", "corrected"):
            arms[f"{arm}+{rule}"] = per_init(d, arm == "corrected", alpha)
    shared = None
    for v in arms.values():
        shared = v.index if shared is None else shared.intersection(v.index)
    shared = np.array(sorted(shared))
    cols = {k: v.loc[shared, ["eff", "plddt", "ptm"]].to_numpy(float) for k, v in arms.items()}

    rng = np.random.default_rng(seed)
    draws = {k: np.empty((n_boot, 3)) for k in arms}
    for b in range(n_boot):
        idx = rng.integers(0, len(shared), len(shared))
        for k, v in cols.items():
            draws[k][b] = np.nanmean(v[idx], axis=0)

    ref = "naive+random"
    res = {}
    for k in arms:
        m = np.nanmean(cols[k], axis=0)
        mr = np.nanmean(cols[ref], axis=0)
        res[k] = dict(eff=m[0] - mr[0], y=m[j] - mr[j], y_abs=m[j],
                      eff_ci=ci(draws[k][:, 0] - draws[ref][:, 0]),
                      y_ci=ci(draws[k][:, j] - draws[ref][:, j]))
    res["_ref_abs"] = np.nanmean(cols[ref], axis=0)[j]

    def contrast(a: str, b: str, col: int):
        pt = np.nanmean(cols[a], axis=0)[col] - np.nanmean(cols[b], axis=0)[col]
        return (pt, *ci(draws[a][:, col] - draws[b][:, col]))

    res["_pair"] = {  # the matched-efficacy pair: GPS-0 against the correction alone
        "eff": contrast("corrected+off_manifold", "corrected+random", 0),
        "y": contrast("corrected+off_manifold", "corrected+random", j),
    }
    res["_n"] = len(shared)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/matched_efficacy_1b.png")
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--ungated", action="store_true",
                    help="skip the shared composition gate; quote alongside, never instead")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    gated = not args.ungated
    ylab = {"plddt": "pLDDT", "ptm": "pTM"}[args.metric]

    data = {h: measure(d, args.alpha, gated, args.metric, args.boot, args.seed)
            for h, d in HOSTS.items()}

    for host, res in data.items():
        print(f"\n--- {host}  alpha={args.alpha}  {'gated' if gated else 'UNGATED'}  "
              f"n={res['_n']} paired ---")
        for arm, rule, tag, _, _ in POINTS:
            r = res[f"{arm}+{rule}"]
            print(f"{arm}+{rule:<14}{'(' + tag + ')' if tag else '':<14}"
                  f"d-eff {r['eff']:+.3f} [{r['eff_ci'][0]:+.3f}, {r['eff_ci'][1]:+.3f}]   "
                  f"d-{ylab} {r['y']:+.2f} [{r['y_ci'][0]:+.2f}, {r['y_ci'][1]:+.2f}]   "
                  f"abs {r['y_abs']:.1f}")
        p = res["_pair"]
        print(f"  GPS-0 - corrected+random:  eff {p['eff'][0]:+.3f} "
              f"[{p['eff'][1]:+.3f}, {p['eff'][2]:+.3f}]   "
              f"{ylab} {p['y'][0]:+.2f} [{p['y'][1]:+.2f}, {p['y'][2]:+.2f}]")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.apply_style()
    # Label offsets are hand-placed per host: the six points sit in different places on
    # the two planes and auto-placement collides (the 650M naive cluster is three points
    # inside 0.02 efficacy).
    OFFSETS = {
        "ESM-2-8M": {"naive+random": (0, -26, "center"),
                     "naive+relatedness": (0, -30, "center"),
                     "naive+off_manifold": (-14, 10, "center"),
                     "corrected+random": (16, 4, "left"),
                     "corrected+relatedness": (12, -26, "left"),
                     "corrected+off_manifold": (0, 12, "center")},
        "ESM-2-650M": {"naive+random": (0, -26, "center"),
                       "naive+relatedness": (-6, 12, "center"),
                       "naive+off_manifold": (0, -58, "center"),
                       "corrected+random": (4, 14, "center"),
                       "corrected+relatedness": (20, -20, "left"),
                       "corrected+off_manifold": (0, -30, "center")},
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.8))
    for ax, (host, res) in zip(axes, data.items()):
        ax.axhline(0, color=style.BASELINE, lw=1, zorder=1)
        ax.axvline(0, color=style.BASELINE, lw=1, zorder=1)

        a, b = res["corrected+off_manifold"], res["corrected+random"]
        p = res["_pair"]
        ax.plot([a["eff"], b["eff"]], [a["y"], b["y"]], color=style.INK, lw=1.2,
                ls=(0, (4, 3)), zorder=2)
        # The box sits where that panel has room, with a leader back to the connector:
        # the two planes are not alike enough for one offset to clear both.
        box = dict(fc=style.SURFACE, ec=style.GRID, lw=0.8, pad=3)
        lead = dict(arrowstyle="-", color=style.BASELINE, lw=0.9,
                    shrinkA=2, shrinkB=2)
        text = (f"same efficacy ({p['eff'][0]:+.3f} "
                f"[{p['eff'][1]:+.3f}, {p['eff'][2]:+.3f}]),\n"
                f"{ylab} {p['y'][0]:+.1f} [{p['y'][1]:+.1f}, {p['y'][2]:+.1f}]")
        mid = ((a["eff"] + b["eff"]) / 2, (a["y"] + b["y"]) / 2)
        if host == "ESM-2-650M":
            ax.annotate(text, xy=mid, xytext=(24, -54), textcoords="offset points",
                        fontsize=8.5, color=style.INK, va="center", ha="left",
                        zorder=7, bbox=box)
        else:
            ax.annotate(text, xy=mid, xytext=(0.74, 0.90), textcoords="axes fraction",
                        fontsize=8.5, color=style.INK, va="center", ha="center",
                        zorder=7, bbox=box, arrowprops=lead)

        for arm, rule, tag, marker, _ in POINTS:
            key = f"{arm}+{rule}"
            r = res[key]
            c = RULE_COLORS[rule][arm]
            ax.plot(r["eff_ci"], [r["y"], r["y"]], color=c, lw=1.6, alpha=0.9,
                    solid_capstyle="round", zorder=3)
            ax.plot([r["eff"], r["eff"]], r["y_ci"], color=c, lw=1.6, alpha=0.9,
                    solid_capstyle="round", zorder=3)
            ax.plot([r["eff"]], [r["y"]], marker, ms=10, color=c, mec=style.SURFACE,
                    mew=1.2, zorder=5)
            # Every point names its arm AND its rule on the plane: three marker shapes
            # against a legend is what produced an inverted reading once (CLAUDE.md, §64).
            *off, ha = OFFSETS[host][key]
            label = f"{arm} + {RULE_LABEL[rule]}" + (f"\n{tag}" if tag else "")
            label += f"\n{ylab} {r['y_abs']:.1f}"
            ax.annotate(label, xy=(r["eff"], r["y"]), xytext=tuple(off),
                        textcoords="offset points", fontsize=8.3, ha=ha,
                        va="bottom" if off[1] > 0 else "top",
                        color=style.INK if tag else style.SECONDARY,
                        fontweight="bold" if tag else "normal", zorder=6,
                        linespacing=1.35)

        ax.set_title(f"{host}   (reference {ylab} {res['_ref_abs']:.1f})",
                     fontsize=11, color=style.INK, pad=10)
        ax.set_xlabel(r"efficacy vs the reference: $\Delta$(steering-attributable "
                      r"$\Delta$GRAVY)", fontsize=9.5)
        ax.set_ylabel(f"{ylab} vs the reference", fontsize=9.5)
        ax.grid(color=style.GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.30, y=0.30)

    handles = []
    for rule in ("random", "relatedness", "off_manifold"):
        marker = {"random": "o", "relatedness": "s", "off_manifold": "D"}[rule]
        for arm in ("naive", "corrected"):
            handles.append(
                Line2D([], [], color=RULE_COLORS[rule][arm], lw=0, marker=marker, ms=9,
                       mec=style.SURFACE, mew=1.2,
                       label=f"{RULE_LABEL[rule]} · {arm}"
                             + ("  (no prior)" if arm == "naive" else "  (GLP)")))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=3,
               frameon=False, fontsize=9, handletextpad=0.5, columnspacing=2.2,
               labelspacing=0.7)
    fig.suptitle(
        "Each configuration against naive + random (Huang et al.'s generation procedure), "
        f"paired on the same start protein; {'gated' if gated else 'UNGATED'}, alpha={args.alpha:g}, "
        f"R8xT4, 1B prior, n={data['ESM-2-8M']['_n']} starts; bars are 95% CI on both axes; "
        f"absolute {ylab} printed under each label",
        fontsize=8.8, color=style.MUTED, y=1.0)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
