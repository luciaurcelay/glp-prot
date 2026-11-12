#!/usr/bin/env python
"""ESM-2-650M GLP, d24: FD vs sampler steps at 100M vs 1B activations.

Left panel is the apples-to-apples comparison: both models graded against the SAME
reference store (the 100M d24 train store, floor 317.91), so absolute FD is comparable.
  - 100M acts -> esm650m_100m_4096_d24        (its own training pool)
  - 1B  acts  -> esm650m_1b_stream_d24        (job 48947669, graded on the 100M pool)

Right panel adds the 1B model graded against its OWN 1B pool (the
esm650m_1b_stream_d24_fdown eval dir, floor 319.79, built by
build_stream_fd_reference.py). That is a different reference, so it may only be read as
the lower-bound ratio FD/floor, which divides each point by its own reference's
intrinsic floor — the same rule plot_fd_8m_depth_data.py follows.

Both panels sweep the sampler-step grid, because FD at 20 steps reports sampler error,
not model quality (CLAUDE.md: always quote FD with its step count).

Numbers read live from $GLP_RUNS_ROOT/*/metrics/fd_vs_steps.json. Saves
docs/figures/fd_650m_budget.png.
"""
import json
import os
from pathlib import Path

import _bootstrap  # noqa: F401  (puts repo root on sys.path)

from matplotlib.ticker import FixedLocator, ScalarFormatter

from glp_plm.experiments import style

RUNS = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))

# (label, run_name, in_left_panel, slot, dashed) — in_left_panel is False for the
# own-pool grading, which has a different floor and so is ratio-only.
# `slot` is the colour slot: the two 1B rows are the SAME model under two references,
# so they share a hue and differ by dash — colour follows the entity, not the row.
# That also keeps the figure to two hues; a third would have put style.color(2)'s dark
# purple adjacent to slot 0's dark orange in the ratio panel, a pair style.py records
# as failing the 15 dE normal-vision floor.
SERIES = [
    ("100M acts", "esm650m_100m_4096_d24", True, 0, False),
    ("1B acts", "esm650m_1b_stream_d24", True, 1, False),
    ("1B acts, graded on its own pool", "esm650m_1b_stream_d24_fdown", False, 1, True),
]


def load(run: str) -> dict:
    d = json.loads((RUNS / run / "metrics" / "fd_vs_steps.json").read_text())
    return {"floor": d["lower_bound"],
            "steps": [s["steps"] for s in d["sweep"]],
            "fd": [s["fd"] for s in d["sweep"]],
            "ratio": [s["fd"] / d["lower_bound"] for s in d["sweep"]]}


def main() -> None:
    style.apply_style()
    import matplotlib.pyplot as plt

    data = [(label, load(run), left, slot, dash)
            for label, run, left, slot, dash in SERIES]
    grid = data[0][1]["steps"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    for ax, key, ylab in [
        (axes[0], "fd", "FD vs real activations"),
        (axes[1], "ratio", "FD lower-bound ratio  (FD / floor)"),
    ]:
        for label, m, left, slot, dash in data:
            if key == "fd" and not left:
                continue  # different reference store: absolute FD is not comparable
            c = style.color(slot)
            # Dashed + hollow marker for the same model under a second reference.
            ax.plot(m["steps"], m[key], "o", color=c, lw=2.0, ms=8,
                    ls=(0, (5, 2)) if dash else "-",
                    mfc=style.SURFACE if dash else c, mec=c if dash else style.SURFACE,
                    mew=2.0 if dash else 1.2, label=label, zorder=3)
        if key == "fd":
            # The shared reference's intrinsic floor: FD of real-vs-real at this n.
            ax.axhline(data[0][1]["floor"], color=style.BASELINE, lw=1.0, ls=":", zorder=1)
            ax.annotate(f"shared FD floor ({data[0][1]['floor']:.0f})",
                        xy=(0.03, 0.06), xycoords="axes fraction", fontsize=9,
                        color=style.MUTED, style="italic")
        else:
            ax.axhline(1.0, color=style.BASELINE, lw=1.0, ls=":", zorder=1)
            ax.annotate("ratio 1.0 = each reference's own floor",
                        xy=(0.03, 0.06), xycoords="axes fraction", fontsize=9,
                        color=style.MUTED, style="italic")

        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(grid))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_xlim(17, 1250)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("sampler steps (Euler)")
        ax.set_ylabel(ylab)
        ax.annotate("lower = closer to real", xy=(0.03, 0.13),
                    xycoords="axes fraction", fontsize=9, color=style.MUTED,
                    style="italic")

    axes[0].set_title("graded on the shared 100M reference pool", fontsize=10,
                      color=style.MUTED)
    axes[1].set_title("each run on its own reference pool, floor divided out",
                      fontsize=10, color=style.MUTED)
    # One shared legend below the panels: the right panel carries a third series the
    # left one does not, so an in-axes legend would differ between them.
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.22)
    out = style.save_fig(fig, "docs/figures/fd_650m_budget.png")
    print("saved", out)
    for label, m, _, _s, _d in data:
        print(f"  {label:<20} floor {m['floor']:8.2f}  " + "  ".join(
            f"s{s}: {fd:7.1f} ({r:.3f})"
            for s, fd, r in zip(m["steps"], m["fd"], m["ratio"])))


if __name__ == "__main__":
    main()
