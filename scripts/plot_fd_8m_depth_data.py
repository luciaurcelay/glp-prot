#!/usr/bin/env python
"""ESM-2-8M GLP: FD vs depth, one curve per activation budget (100M / 500M / 1B).

Absolute FD is not comparable across rows here, because the three budgets were evaluated
against DIFFERENT reference stores (left panel), so the right panel plots the lower-bound
ratio FD@1000 / floor, which divides each point by its own reference's intrinsic floor.

The reference store is the FD caveat this figure exists to make visible:
  - 100M row  -> uniref50_100m_4096/train_store  (floor 0.9563) = its own training data
  - 500M row  -> uniref50_500m/train_store       (floor 1.0640) = its own training data
  - 1B  point -> uniref50_500m/train_store       (floor 1.0640) = NOT its own training
                 data (it trained on a separate streamed 5M-sequence UniRef50 pool)
The 1B d24 point is therefore the only one graded against a distribution it was not
trained on, and it is also the only off-trend point. Marked hollow for that reason.

Numbers read live from $GLP_RUNS_ROOT/*/metrics/summary.json. Saves
docs/figures/fd_8m_depth_data.png.
"""
import json
import os
from pathlib import Path

import _bootstrap  # noqa: F401  (puts repo root on sys.path)

from matplotlib.ticker import FixedLocator, ScalarFormatter

from glp_plm.experiments import style

RUNS = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))

# (budget label, floor, [(depth, run_name), ...], own_reference)
SERIES = [
    ("100M acts", [(3, "uniref50_100m_4096_b3"), (6, "uniref50_100m_4096_b6"),
                   (12, "uniref50_100m_4096_b12"), (24, "uniref50_100m_4096_b24")], True),
    ("500M acts", [(3, "uniref50_500m_4096_d3"), (6, "uniref50_500m_4096"),
                   (12, "uniref50_500m_4096_d12"), (24, "uniref50_500m_4096_d24")], True),
    ("1B acts", [(24, "esm8m_1b_stream_d24")], False),
]
DEPTHS = [3, 6, 12, 24]


def load(run: str) -> dict:
    d = json.loads((RUNS / run / "metrics" / "summary.json").read_text())
    return {"fd": d["fd_generated_vs_real"], "floor": d["fd_lower_bound"],
            "loss": d.get("final_loss"), "steps": d.get("fd_num_steps")}


def main() -> None:
    style.apply_style()
    import matplotlib.pyplot as plt

    data = [(label, [(dep, load(r)) for dep, r in pts], own) for label, pts, own in SERIES]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    for ax, key, ylab in [
        (axes[0], "fd", "FD @ 1000 sampler steps"),
        (axes[1], "ratio", "FD lower-bound ratio  (FD@1000 / floor)"),
    ]:
        for i, (label, pts, own) in enumerate(data):
            c = style.color(i)
            xs = [d for d, _ in pts]
            ys = [(m["fd"] if key == "fd" else m["fd"] / m["floor"]) for _, m in pts]
            # The 1B point is a single depth and a borrowed reference: hollow marker,
            # no connecting line to imply a trend that one point cannot carry.
            if own:
                ax.plot(xs, ys, "-o", color=c, lw=2.0, ms=8, mfc=c, mec=style.SURFACE,
                        mew=1.2, label=label, zorder=3, clip_on=False)
            else:
                ax.plot(xs, ys, "o", color=c, ms=11, mfc=style.SURFACE, mec=c, mew=2.2,
                        label=label + "  (borrowed reference)", zorder=4, clip_on=False)
                ax.annotate("1B acts\nborrowed ref", (xs[-1], ys[-1]), xytext=(-12, 16),
                            textcoords="offset points", ha="right", va="bottom", color=c,
                            fontsize=9, fontweight="bold", linespacing=1.3)
            if key == "fd":
                # each row's own floor, as a reference line in the neutral baseline colour
                ax.axhline(pts[0][1]["floor"], color=style.BASELINE, lw=1.0, ls=":", zorder=1)

        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(DEPTHS))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_xlim(2.7, 30)
        ax.set_xlabel("GLP depth (number of blocks)")
        ax.set_ylabel(ylab)
        ax.annotate("lower = closer to real", xy=(0.02, 0.04), xycoords="axes fraction",
                    fontsize=9, color=style.MUTED, style="italic")

    axes[0].annotate("dotted = each row's own FD floor", xy=(0.02, 0.11),
                     xycoords="axes fraction", fontsize=9, color=style.MUTED, style="italic")
    # One shared legend below the panels: an in-axes legend put the hollow 1B swatch
    # inside the plot area, where it read as a data point at depth ~10.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.22)
    out = style.save_fig(fig, "docs/figures/fd_8m_depth_data.png")
    print("saved", out)
    for label, pts, own in data:
        for dep, m in pts:
            print(f"  {label:<10} d{dep:<3} FD {m['fd']:7.4f}  floor {m['floor']:.4f}  "
                  f"ratio {m['fd']/m['floor']:.4f}  loss {m['loss']:.4f}  "
                  f"own_ref={own}")


if __name__ == "__main__":
    main()
