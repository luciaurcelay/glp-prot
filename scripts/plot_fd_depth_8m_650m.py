#!/usr/bin/env python
"""FD vs depth at ESM-2-8M and -650M, for the 100M and 1B activation budgets.

One panel per host, and **each panel is exactly one reference pool**, which is what makes
every number in it directly comparable with no normalisation at all:

  - 8M   -> uniref50_100m_4096/train_store   (floor 0.9563): the 3/6/12/24/42(/48) depth
            grid, plus the 1B d24 model graded on that same store (run
            esm8m_1b_stream_d24_fd100m, configs/esm8m_1b_stream_d24_fdref100m.yaml).
  - 650M -> esm650m_100m_l18/train_store     (floor 317.91): the 3/6/12/24 grid, plus the
            1B d24 model, which configs/esm650m_1b_stream_d24.yaml already grades on that
            same store.

FD is computed on raw (de-standardized) activations, so its scale is a property of the
pool -- hence two panels rather than one axis (8M ~ 3-4, 650M ~ 1000-1350), and hence the
rule that FDs from different pools are never put side by side. Do NOT reintroduce the
lower-bound ratio FD/floor to merge the panels: at 8M the floors disagree with the pool
variances by 29% (configs/esm8m_1b_stream_d24_fdref100m.yaml), which is what produced a
spurious -41% in an earlier figure. The floor is drawn as a horizontal line instead --
it is the FD between two disjoint real samples of the same pool, i.e. the finite-sample
value a perfect model would score, so the gap above it is what the model has left to give.

The 1B budget is a single marker, not a curve: only the 24-block cell was trained at 1B.

Quoted at fd_num_steps=1000 (a 20-step FD reports sampler error, not model quality).
Numbers read live from $GLP_RUNS_ROOT/<run>/metrics/fd_vs_steps.json; cells not graded yet
are skipped with a note on stderr, so the pending 48-block cell joins on the next render.

Saves docs/figures/fd_depth_8m_650m.png.
"""
import json
import os
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  (puts repo root on sys.path)

from matplotlib.ticker import FixedLocator, FuncFormatter

from glp_plm.experiments import style

RUNS = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
FD_STEPS = 1000

# (host, palette slot, marker, depth grid at 100M acts, the 1B d24 cell on the SAME pool)
HOSTS = [
    ("ESM-2-8M", 0, "o",
     [(3, "uniref50_100m_4096_b3"), (6, "uniref50_100m_4096_b6"),
      (12, "uniref50_100m_4096_b12"), (24, "uniref50_100m_4096_b24"),
      (42, "uniref50_100m_4096_b42"), (48, "uniref50_100m_4096_b48")],
     (24, "esm8m_1b_stream_d24_fdown")),
    ("ESM-2-650M", 1, "s",
     [(3, "esm650m_100m_4096_d3"), (6, "esm650m_100m_4096_d6"),
      (12, "esm650m_100m_4096_d12"), (24, "esm650m_100m_4096_d24")],
     (24, "esm650m_1b_stream_d24_fdown")),
]
DASH_100M = (0, (5, 2))   # budget is the dash, as in the other scaling figures


def _fd(run: str):
    p = RUNS / run / "metrics" / "fd_vs_steps.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    hit = [s for s in d["sweep"] if s["steps"] == FD_STEPS]
    return {"fd": hit[0]["fd"], "floor": d["lower_bound"]} if hit else None


def main() -> None:
    style.apply_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    for ax, (host, slot, marker, grid, (b1_depth, b1_run)) in zip(axes, HOSTS):
        c = style.color(slot)
        got = [(d, _fd(r)) for d, r in grid]
        missing = [d for (d, _), (_, m) in zip(grid, got) if m is None]
        got = [(d, m) for d, m in got if m is not None]
        if missing:
            print(f"[skip] {host}: depths {missing} not graded yet", file=sys.stderr)

        floors = {round(m["floor"], 4) for _, m in got}
        assert len(floors) == 1, f"{host}: panel mixes reference pools {floors}"
        floor = got[0][1]["floor"]

        b1 = _fd(b1_run)
        # Which side each label goes on at the shared depth: the 1B marker sits above the
        # curve at 8M and well below it at 650M, so a fixed side collides in one of them.
        same = dict(got).get(b1_depth)
        b1_above = bool(b1 and same and b1["fd"] > same["fd"])

        ax.plot([d for d, _ in got], [m["fd"] for _, m in got], color=c, lw=2,
                ls=DASH_100M, marker=marker, ms=8, zorder=3, label="100M acts")
        for d, m in got:
            # The 1B marker lands on the same depth, so that cell's value label goes
            # BELOW the curve to leave the space above for the 1B annotation.
            dy = 10 if (d != b1_depth or not b1_above) else -17
            ax.annotate(f"{m['fd']:.3f}", (d, m["fd"]), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=8.5, color=style.MUTED)

        if b1 is not None:
            if round(b1["floor"], 4) != round(floor, 4):
                # OWN-POOL grading by project convention (Luo et al. 3.1), so the 1B cell
                # carries its own reference and this panel mixes two. Printed every run
                # rather than asserted, because the mixing is now deliberate -- but it is
                # the whole content of the 8M comparison, where the floors are 29% apart
                # at equal pool variance. See plot_fd_budget_8m_650m.py's header.
                print(f"[mixed pools] {host}: depth scan floor {floor:.4f}, "
                      f"1B cell floor {b1['floor']:.4f} -- the 1B marker is NOT on the "
                      f"scan's reference", file=sys.stderr)
            ax.plot([b1_depth], [b1["fd"]], color=c, lw=2, marker=marker, ms=11,
                    mfc="white", mew=2.2, ls="none", zorder=4, label="1B acts")
            txt = f"{b1['fd']:.3f}"
            if same:
                # Two lines, centred above the marker: on one line to its right this
                # runs off the frame at 650M, where the numbers are four digits wide.
                #
                # The delta is RATIO vs RATIO, each cell against its own floor, because
                # under own-pool grading the two raw FDs are not on one scale. At 8M that
                # is the whole difference: raw gives -24.0% and floor-relative -41.1%,
                # and neither is a shared-pool measurement (that cell says +4.2%).
                d_ratio = (b1["fd"] / b1["floor"]) / (same["fd"] / floor) - 1
                txt += f"\n{100 * d_ratio:+.1f}% vs 100M acts (own floors)"
            ax.annotate(txt, (b1_depth, b1["fd"]), textcoords="offset points",
                        xytext=(0, 13 if b1_above else -15), ha="center",
                        va="bottom" if b1_above else "top", fontsize=9, color=c,
                        fontweight="bold")
        else:
            print(f"[skip] {host}: 1B cell {b1_run} not graded yet", file=sys.stderr)

        ax.axhline(floor, color=style.MUTED, lw=1, ls=":", zorder=1)
        ax.annotate(f"FD floor {floor:.4g}  (two disjoint real samples of this pool)",
                    (0.015, floor), xycoords=("axes fraction", "data"),
                    textcoords="offset points", xytext=(0, 5), fontsize=8.5,
                    color=style.MUTED)
        # The 1B cell is graded on its OWN reference, so the dotted line above is not its
        # baseline. Draw that one too, in the host's colour and only under the marker:
        # without it the hollow marker reads as a distance from a floor it was never
        # measured against -- at 8M its own floor is 29% higher, which is most of the gap.
        # Only when the two references actually differ enough to move a reading: at 650M
        # they are 0.6% apart, so a second line there is two dotted rules on top of each
        # other and two colliding labels for no information. At 8M they are 29% apart,
        # which is the entire 1B gap, and the line is the point.
        if b1 is not None and abs(b1["floor"] / floor - 1) > 0.02:
            ax.plot([b1_depth * 0.74, b1_depth * 1.35], [b1["floor"]] * 2, color=c,
                    lw=1.2, ls=":", alpha=0.9, zorder=2)
            ax.annotate(f"1B cell's own floor {b1['floor']:.4g}",
                        (b1_depth, b1["floor"]), textcoords="offset points",
                        xytext=(0, 5), ha="center", va="bottom", fontsize=7.6, color=c)

        ax.set_xscale("log")
        depths = sorted({d for d, _ in got} | ({b1_depth} if b1 else set()))
        ax.xaxis.set_major_locator(FixedLocator(depths))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        # Stagger a tick label that would land on its neighbour. On a log axis the deep
        # cells crowd (42 and 48 are 4.8% of the axis apart, against ~13% on a linear
        # one), and they rendered as one unreadable "4248". Dropping a tick would hide a
        # trained cell, so the label moves to a second row instead.
        import numpy as _np
        lg = _np.log10(depths)
        span = lg[-1] - lg[0] if len(lg) > 1 else 1.0
        for i, lab in enumerate(ax.get_xticklabels()):
            if i and (lg[i] - lg[i - 1]) / span < 0.09:
                lab.set_y(-0.045)
        ax.set_xlabel("GLP blocks")
        ax.set_ylabel(f"FD @ {FD_STEPS} sampler steps")
        ax.set_ylim(bottom=0)
        ax.margins(x=0.26, y=0.16)
        ax.set_title(host, loc="left")
        ax.legend(loc="lower left", fontsize=9, frameon=False, handlelength=3.4)

    fig.tight_layout()
    print("saved", style.save_fig(fig, "docs/figures/fd_depth_8m_650m.png"))


def one_panel() -> None:
    """The same data as a single panel, to pair with docs/figures/fd_budget_8m_650m.png.

    y is FD / that host's pool floor, exactly as in the budget figure. The ratio is legal
    here for the same reason it is legal there and for no other: **one pool per host**, so
    within a host it is a pure rescale and changes no comparison the panel invites. It is
    what puts 8M (FD ~4) and 650M (FD ~1200) on one axis. Never read a ratio ACROSS the
    two colours as "8M is closer to real than 650M" -- those are different pools, and that
    cross-pool reading is the error the budget figure's header documents.

    This is a CLOSE-UP: the y range is the data's, so ratio 1.0 (the floor) is below the
    frame and the axis does not start at a meaningful zero. Every vertical distance here
    is therefore a difference between models and never a distance from the floor. The
    two-panel `main()` figure is the one that shows the floor.

    No per-point value labels: with the frame this tight the markers separate on their
    own, and the numbers belong in the text that quotes them. The x axis is LINEAR here,
    not log as in main(), because that is what lets 42 and 48 carry their own tick labels
    on one row instead of being staggered.
    """
    style.apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    all_depths, all_y = set(), []
    for host, slot, marker, grid, (b1_depth, b1_run) in HOSTS:
        c = style.color(slot)
        got = [(d, m) for d, m in ((d, _fd(r)) for d, r in grid) if m is not None]
        if not got:
            continue
        floors = {round(m["floor"], 4) for _, m in got}
        assert len(floors) == 1, f"{host}: mixes reference pools {floors}"
        floor = got[0][1]["floor"]
        xs = [d for d, _ in got]
        ys = [m["fd"] / floor for _, m in got]
        all_depths |= set(xs)
        all_y += ys
        ax.plot(xs, ys, color=c, lw=2, ls=DASH_100M, marker=marker, ms=8, zorder=3,
                label=f"{host}  \u00b7  100M acts")

        b1 = _fd(b1_run)
        if b1 is None:
            continue
        if round(b1["floor"], 4) != round(floor, 4):
            print(f"[mixed pools] {host}: 1B cell on its own reference "
                  f"({b1['floor']:.4f}) against the scan's {floor:.4f}", file=sys.stderr)
        # Each point is divided by the floor of the pool IT was graded on -- the 1B cell
        # by its own, not by the depth scan's. Using the scan's floor here mixed one
        # pool's FD with another's reference and put the 8M 1B marker at 3.08 instead of
        # 2.391, a number belonging to neither convention.
        all_y.append(b1["fd"] / b1["floor"])
        ax.plot([b1_depth], [b1["fd"] / b1["floor"]], color=c, lw=2, marker=marker, ms=11,
                mfc="white", mew=2.2, ls="none", zorder=4,
                label=f"{host}  \u00b7  1B acts")

    ax.annotate("lower = closer to real",
                xy=(0.03, 0.028), xycoords="axes fraction", fontsize=9,
                color=style.MUTED, style="italic")

    depths = sorted(all_depths)
    ax.xaxis.set_major_locator(FixedLocator(depths))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("GLP blocks")
    ax.set_ylabel("FD lower-bound ratio  (FD / that host's pool floor)")
    # The "one pool per host" fact is what makes this panel's ratio legible at all; it
    # is off the plot by request and now lives in the y label, the docstring and the
    # caption. If the caption drops it too, the figure has no provenance on it.
    ax.set_title(f"GLP: FD @ {FD_STEPS} steps vs depth",
                 fontsize=11, color=style.SECONDARY)
    lo, hi = min(all_y), max(all_y)
    pad = 0.10 * (hi - lo)
    # Headroom at the top for the legend, which sits upper-right over the shallow cells'
    # plateau; the curves descend to the right, so that corner is the empty one.
    # Bottom pad is larger than the top's share because the lowest point drawn -- the
    # 650M 1B marker -- sat on the italic note at the default padding.
    ax.set_ylim(lo - 2.2 * pad, hi + 3.0 * pad)
    ax.margins(x=0.08)
    leg = ax.legend(loc="upper right", fontsize=9.5, handlelength=3.0,
                    labelspacing=0.55, borderpad=0.8, handletextpad=0.9,
                    frameon=True, facecolor=style.SURFACE, edgecolor=style.BASELINE,
                    framealpha=0.95)
    leg.get_frame().set_linewidth(0.7)
    fig.tight_layout()
    print("saved", style.save_fig(fig, "docs/figures/fd_depth_ratio_8m_650m.png"))


if __name__ == "__main__":
    if "--one-panel" in sys.argv:
        one_panel()
    else:
        main()
