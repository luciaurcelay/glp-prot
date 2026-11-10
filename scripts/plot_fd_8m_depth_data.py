#!/usr/bin/env python
"""ESM-2-8M GLP: FD vs depth, one curve per activation budget (100M / 500M / 1B).

Absolute FD is not comparable across rows here, because the three budgets were evaluated
against DIFFERENT reference stores (left panel), so the right panel plots the lower-bound
ratio FD@1000 / floor, which divides each point by its own reference's intrinsic floor.

Every row is now graded against its own training distribution, per Luo et al. §3.1:
  - 100M row  -> uniref50_100m_4096/train_store        (floor 0.9563)
  - 500M row  -> uniref50_500m/train_store             (floor 1.0640)
  - 1B  point -> esm8m_1b_stream_d24/fd_ref_store      (floor 1.2340), built from that
                 run's own retained buffer shards by build_stream_fd_reference.py
The 1B point is read from the `esm8m_1b_stream_d24_fdown` eval run (same weights, own
reference); its `final_loss` comes from the training run itself, which that eval dir has
no copy of. It stays unconnected because one depth cannot carry a trend line.

Earlier revisions of this figure graded the 1B point against the 500M store, where it
landed at ratio 2.63 -- worse than 500M/d24's 2.42 and the only off-trend point in the
figure. Against its own reference it is 2.39. The anomaly was the borrowed reference.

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

# (budget label, [(depth, run_name, loss_run_or_None), ...], connected)
# `connected` draws the trend line; a single-depth row gets a lone marker instead.
# `loss_run` is only needed where FD and training loss live in different run dirs
# (the 1B row: an eval-only run dir carries no final_loss).
SERIES = [
    ("100M acts", [(3, "uniref50_100m_4096_b3", None), (6, "uniref50_100m_4096_b6", None),
                   (12, "uniref50_100m_4096_b12", None),
                   (24, "uniref50_100m_4096_b24", None)], True),
    ("500M acts", [(3, "uniref50_500m_4096_d3", None), (6, "uniref50_500m_4096", None),
                   (12, "uniref50_500m_4096_d12", None),
                   (24, "uniref50_500m_4096_d24", None)], True),
    ("1B acts", [(24, "esm8m_1b_stream_d24_fdown", "esm8m_1b_stream_d24")], False),
]
DEPTHS = [3, 6, 12, 24]


def _summary(run: str) -> dict:
    return json.loads((RUNS / run / "metrics" / "summary.json").read_text())


def load(run: str, loss_run: str | None = None) -> dict:
    d = _summary(run)
    loss = d.get("final_loss")
    if loss is None and loss_run is not None:
        loss = _summary(loss_run).get("final_loss")
    return {"fd": d["fd_generated_vs_real"], "floor": d["fd_lower_bound"],
            "loss": loss, "steps": d.get("fd_num_steps")}


def main() -> None:
    style.apply_style()
    import matplotlib.pyplot as plt

    data = [(label, [(dep, load(r, lr)) for dep, r, lr in pts], conn)
            for label, pts, conn in SERIES]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    for ax, key, ylab in [
        (axes[0], "fd", "FD @ 1000 sampler steps"),
        (axes[1], "ratio", "FD lower-bound ratio  (FD@1000 / floor)"),
    ]:
        for i, (label, pts, conn) in enumerate(data):
            c = style.color(i)
            xs = [d for d, _ in pts]
            ys = [(m["fd"] if key == "fd" else m["fd"] / m["floor"]) for _, m in pts]
            # The 1B row is a single depth: a lone marker, with no connecting line to
            # imply a depth trend that one point cannot carry.
            if conn:
                ax.plot(xs, ys, "-o", color=c, lw=2.0, ms=8, mfc=c, mec=style.SURFACE,
                        mew=1.2, label=label, zorder=3, clip_on=False)
            else:
                ax.plot(xs, ys, "o", color=c, ms=10, mfc=c, mec=style.SURFACE, mew=1.6,
                        label=label + "  (d24 only)", zorder=4, clip_on=False)
                # In the ratio panel this point nearly coincides with 500M/d24, so the
                # label needs a leader line and more clearance than in the FD panel.
                off = (-14, 18) if key == "fd" else (-30, 46)
                ax.annotate("1B acts\nd24 only", (xs[-1], ys[-1]), xytext=off,
                            textcoords="offset points", ha="right", va="bottom", color=c,
                            fontsize=9, fontweight="bold", linespacing=1.3, zorder=5,
                            arrowprops=None if key == "fd" else dict(
                                arrowstyle="-", color=c, lw=1.0,
                                shrinkA=2, shrinkB=7))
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
        # The FD panel's bottom-left is occupied by the three floor lines, so its
        # captions go in the clear band between the lowest curve and those floors.
        y0 = 0.34 if key == "fd" else 0.04
        ax.annotate("lower = closer to real", xy=(0.02, y0), xycoords="axes fraction",
                    fontsize=9, color=style.MUTED, style="italic")

    axes[0].annotate("dotted = each row's own FD floor", xy=(0.02, 0.41),
                     xycoords="axes fraction", fontsize=9, color=style.MUTED, style="italic")
    # One shared legend below the panels: an in-axes legend put the hollow 1B swatch
    # inside the plot area, where it read as a data point at depth ~10.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.22)
    out = style.save_fig(fig, "docs/figures/fd_8m_depth_data.png")
    print("saved", out)
    for label, pts, conn in data:
        for dep, m in pts:
            loss = f"{m['loss']:.4f}" if m["loss"] is not None else "   n/a"
            print(f"  {label:<10} d{dep:<3} FD {m['fd']:7.4f}  floor {m['floor']:.4f}  "
                  f"ratio {m['fd']/m['floor']:.4f}  loss {loss}  steps {m['steps']}")


if __name__ == "__main__":
    main()
