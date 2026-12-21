#!/usr/bin/env python
"""Bidirectional steering effect, one panel per steered property.

The row set and the steering-attributable differencing come from analyze_cross_property.py, so
the panels are the numbers in its efficacy table (tab:steer-efficacy). The script also prints
those divergences, in property units and in SD units when `--contrasts` supplies the SDs.

Two things can be drawn:
  --mode directions   the up and down trajectories, each y axis in its property's own units
  --mode divergence   up - down directly, on one shared y axis in natural SD units, which is
                      what makes the panels comparable; needs --contrasts

`--compact W,H` renders at exactly that size in inches, for a figure placed at natural size in
a tight slot: small fonts, one-line labels, the legend at the side. It saves without
save_fig, whose tight_layout and bbox_inches="tight" would change the size.

The runs must share an `--alpha-mode relative` grid, or one x position means three different
perturbation sizes.

Usage:
  python scripts/plots/plot_divergence_three_properties.py \\
      --run-dirs <gravy>,<charge>,<instability> --out docs/figures/steer_fig_divergence.png \\
      [--mode divergence --contrasts gravy=<path>,charge=<path>,instability=<path>] \\
      [--compact 5.5,0.82]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from analyze_cross_property import cell, divergence, load

from glp_plm.eval.steering_properties import find_run_csv, run_property
from glp_plm.experiments import style

ARMS = ((False, "naive"), (True, "GLP-corrected"))
COMPACT_ARMS = ((False, "without GLP"), (True, "with GLP"))
COMPACT_TITLES = {"gravy": "hydrophobicity (GRAVY)", "charge": "charge / residue",
                  "instability": "instability index"}
DIRECTIONS = (("up", "-", "o"), ("down", "--", "s"))


def mean_sem(values):
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values)))


def draw_directions(ax, R, alphas, arms, marks, short=False):
    for corrected, arm in arms:
        for direction, ls, marker in DIRECTIONS:
            vals = [cell(R["clean"], direction, corrected, a) for a in alphas]
            keep = [i for i, v in enumerate(vals) if len(v) >= 2]
            stats = [mean_sem(vals[i]) for i in keep]
            ax.errorbar(keep, [s[0] for s in stats], yerr=[s[1] for s in stats],
                        color=style.steering_arm_color(corrected), linestyle=ls, marker=marker,
                        label=f"{arm}, {direction}" if short else f"{arm}, steered {direction}",
                        **marks)


def draw_divergence(ax, R, alphas, arms, marks):
    for corrected, arm in arms:
        xs, ys, es = [], [], []
        for i, a in enumerate(alphas):
            u = cell(R["clean"], "up", corrected, a)
            d = cell(R["clean"], "down", corrected, a)
            if len(u) < 2 or len(d) < 2:
                continue
            (mu, su), (md, sd) = mean_sem(u), mean_sem(d)
            xs.append(i)
            ys.append((mu - md) / R["pool_sd"])
            es.append(np.hypot(su, sd) / R["pool_sd"])
        ax.errorbar(xs, ys, yerr=es, color=style.steering_arm_color(corrected), linestyle="-",
                    marker="o", label=arm, **marks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dirs", required=True, help="comma-separated, one per property")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("directions", "divergence"), default="directions")
    ap.add_argument("--contrasts", default="", help="comma-separated <property>=<path>")
    ap.add_argument("--compact", default=None, help="exact figure size in inches, W,H")
    ap.add_argument("--legend", choices=("bottom", "side"), default="bottom",
                    help="legend position for --compact --mode directions")
    ap.add_argument("--neutral-alpha", type=float, default=0.0)
    args = ap.parse_args()

    overrides = dict(kv.split("=", 1) for kv in args.contrasts.split(",") if "=" in kv)
    runs = []
    for d in args.run_dirs.split(","):
        d = Path(d.strip())
        path = find_run_csv(d)
        key = run_property(list(csv.DictReader(open(path))), path).key
        runs.append(load(d, args.neutral_alpha, overrides.get(key)))
    if args.mode == "divergence" and not all(R["pool_sd"] for R in runs):
        raise SystemExit("--mode divergence plots SD units; pass --contrasts for every run")
    grids = {tuple(sorted({r["alpha"] for r in R["clean"]})) for R in runs}
    if len(grids) != 1:
        raise SystemExit(f"runs do not share an alpha grid: {sorted(grids)}")
    alphas = sorted(grids.pop())

    style.apply_style()
    import matplotlib.pyplot as plt

    compact = tuple(float(x) for x in args.compact.split(",")) if args.compact else None
    if compact:
        plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5,
                             "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                             "xtick.major.size": 1.5, "ytick.major.size": 1.5,
                             "xtick.major.pad": 1, "ytick.major.pad": 1,
                             "axes.linewidth": 0.6, "grid.linewidth": 0.4})
        marks = dict(ms=2, linewidth=0.9, capsize=1, elinewidth=0.5, capthick=0.5)
        if args.mode == "directions":
            # four curves per panel: small markers, or they hide the dashes that tell
            # the directions apart
            marks = dict(ms=1.6, linewidth=1.0, capsize=0.8, elinewidth=0.5, capthick=0.5)
    else:
        marks = dict(ms=5, linewidth=2, capsize=2.5, elinewidth=1)
    arms = COMPACT_ARMS if compact else ARMS
    size = compact or (5.0 * len(runs), 4.6)
    fig, axes = plt.subplots(1, len(runs), figsize=size, squeeze=False,
                             sharey=args.mode == "divergence")

    for i, (ax, R) in enumerate(zip(axes[0], runs)):
        prop = R["prop"]
        ax.axhline(0, color=style.BASELINE, linewidth=0.6 if compact else 1)
        if args.mode == "divergence":
            draw_divergence(ax, R, alphas, arms, marks)
        else:
            draw_directions(ax, R, alphas, arms, marks, short=bool(compact))
        ax.set_xticks(range(len(alphas)))
        if compact:
            # three decimals collide at this width
            # In directions mode the axis is named by its first tick label, "α=0": a full axis
            # label would need a row of its own, and being a tick label keeps it on the baseline
            zero = "α=0" if args.mode == "directions" else "0"
            ax.set_xticklabels([zero if a == 0 else f"{a:.2f}".lstrip("0") for a in alphas])
            name = COMPACT_TITLES.get(prop.key, prop.label)
            ax.set_title(name, fontweight="normal", pad=1.5)
            if args.mode == "divergence" and i == len(runs) // 2:
                ax.set_xlabel("steering strength α (units of ‖h‖)", labelpad=0.5)
            if i == 0:
                # each curve is differenced against the same start's own α=0 run
                ax.set_ylabel("up−down, SD" if args.mode == "divergence"
                              else "Δ property vs. α=0", labelpad=1)
        else:
            ax.set_xticklabels(["0" if a == 0 else f"{a:.3f}" for a in alphas], fontsize=9)
            ax.set_title(prop.label, loc="center", fontweight="normal")
            ax.set_xlabel("steering strength α (units of ‖h‖)")
            if args.mode == "divergence":
                if i == 0:
                    ax.set_ylabel("divergence, up − down (natural SD, ± SEM)")
            else:
                ax.set_ylabel(f"change in {prop.label}")

        print(f"\n{prop.key}" + (f"   (SD {R['pool_sd']:.4f})" if R["pool_sd"] else ""))
        for a in alphas:
            if a == args.neutral_alpha:
                continue
            bits = []
            for corrected, arm in ARMS:
                dv = divergence(R["clean"], a, corrected)
                if not dv:
                    bits.append(f"{arm} --")
                    continue
                sd = f" = {dv[0] / R['pool_sd']:+.2f} SD" if R["pool_sd"] else ""
                bits.append(f"{arm} {dv[0]:+.3f}{sd} (p={dv[1]:.1e}, n={dv[2]})")
            print(f"  {a:.3f}  " + "  ".join(bits))

    handles = axes[0][0].get_legend_handles_labels()
    out = Path(args.out)
    if compact:
        if args.mode == "directions":
            from matplotlib.lines import Line2D

            # colour and dash each carry one factor, so two pairs replace four combinations
            # and the legend fits one row under the panels, taking no width from them
            line = dict(linewidth=1.0)
            legend = [Line2D([], [], color=style.steering_arm_color(c), label=arm, **line)
                      for c, arm in arms]
            legend += [Line2D([], [], color=style.SECONDARY, linestyle=ls, marker=mk, ms=1.6,
                              label=f"steered {d}", **line) for d, ls, mk in DIRECTIONS]
            if args.legend == "side":
                # no legend row below, so that height goes to the panels instead
                fig.subplots_adjust(left=0.058, right=1 - 0.92 / size[0], top=0.87, bottom=0.15,
                                    wspace=0.22)
                fig.legend(handles=legend, loc="center right", bbox_to_anchor=(0.995, 0.51),
                           fontsize=5.5, frameon=False, borderaxespad=0, handlelength=2.6,
                           labelspacing=0.3)
            else:
                # margins in inches, matching the side layout at --compact 5.5,0.95, so at
                # --compact 4.6,1.07 the panels are that size and only the legend row is added
                w, h = size
                left, right = 0.319 / w, 1 - 0.02 / w
                fig.subplots_adjust(left=left, right=right, top=1 - 0.1235 / h,
                                    bottom=1 - 0.8075 / h, wspace=0.22)
                fig.legend(handles=legend, loc="lower center",
                           bbox_to_anchor=((left + right) / 2, 0.0), ncol=4, fontsize=6,
                           frameon=False, borderaxespad=0, handlelength=2.6, columnspacing=1.4)
        else:
            fig.subplots_adjust(left=0.055, right=1 - 0.78 / size[0], top=0.86, bottom=0.27,
                                wspace=0.07)
            fig.legend(*handles, loc="center right", bbox_to_anchor=(0.995, 0.55), fontsize=5.5,
                       frameon=False, borderaxespad=0, handlelength=2.2, labelspacing=0.3)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300)
        plt.close(fig)
    else:
        # below the figure, not in a reserved margin: save_fig re-runs tight_layout, which
        # would discard the margin, while its bbox_inches="tight" expands to include this
        fig.legend(*handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=10,
                   frameon=False)
        out = style.save_fig(fig, out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
