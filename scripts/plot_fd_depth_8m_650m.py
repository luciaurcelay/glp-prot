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
     (24, "esm8m_1b_stream_d24_fd100m")),
    ("ESM-2-650M", 1, "s",
     [(3, "esm650m_100m_4096_d3"), (6, "esm650m_100m_4096_d6"),
      (12, "esm650m_100m_4096_d12"), (24, "esm650m_100m_4096_d24")],
     (24, "esm650m_1b_stream_d24")),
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
            assert round(b1["floor"], 4) == round(floor, 4), (
                f"{host}: the 1B cell was graded on a different pool "
                f"({b1['floor']:.4f} vs {floor:.4f}) -- it cannot go in this panel")
            ax.plot([b1_depth], [b1["fd"]], color=c, lw=2, marker=marker, ms=11,
                    mfc="white", mew=2.2, ls="none", zorder=4, label="1B acts")
            txt = f"{b1['fd']:.3f}"
            if same:
                # Two lines, centred above the marker: on one line to its right this
                # runs off the frame at 650M, where the numbers are four digits wide.
                txt += f"\n{100 * (b1['fd'] / same['fd'] - 1):+.1f}% vs 100M acts"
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
    """
    style.apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    all_depths, ends, all_y = set(), [], []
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
                label=f"{host} \u00b7 100M acts, depth scan")
        ends.append({"x": xs[-1], "y": ys[-1], "txt": f"{ys[-1]:.2f}", "c": c,
                     "series": dict(zip(xs, ys))})

        b1 = _fd(b1_run)
        if b1 is None:
            continue
        assert round(b1["floor"], 4) == round(floor, 4), (
            f"{host}: the 1B cell was graded on a different pool -- it cannot be drawn here")
        all_y.append(b1["fd"] / floor)
        ax.plot([b1_depth], [b1["fd"] / floor], color=c, lw=2, marker=marker, ms=11,
                mfc="white", mew=2.2, ls="none", zorder=4,
                label=f"{host} \u00b7 1B acts (24 blocks)")
        same = dict(got).get(b1_depth)
        if same:
            ax.annotate(f"{100 * (b1['fd'] / same['fd'] - 1):+.1f}% vs 100M acts",
                        (b1_depth, b1["fd"] / floor), textcoords="offset points",
                        xytext=(0, 13 if b1["fd"] > same["fd"] else -15), ha="center",
                        va="bottom" if b1["fd"] > same["fd"] else "top",
                        fontsize=9, color=c, fontweight="bold")

    # An end label sits beside its own last point, which at 650M is x=24 -- where the
    # OTHER host's curve also runs. Offset it away from the neighbour rather than
    # horizontally into it: "3.86" was landing on the 8M dashed line.
    for e in ends:
        # Compare against the other host's CURVE at this x, not against its end point:
        # 650M ends at 24 blocks while 8M merely passes through 24, which is what the
        # end-point-only version missed -- "3.86" stayed on the 8M dashed line.
        near = [o["series"][e["x"]] for o in ends
                if o is not e and e["x"] in o["series"]]
        dy = 0 if not near else (11 if e["y"] > max(near) else -11)
        ax.annotate(e["txt"], (e["x"], e["y"]), textcoords="offset points",
                    xytext=(9, dy), ha="left", va="center", fontsize=9.5,
                    color=e["c"], fontweight="bold")

    ax.axhline(1.0, color=style.MUTED, lw=1, ls=":", zorder=1)
    ax.annotate("ratio 1.0 = that pool's floor (two disjoint real samples)",
                xy=(0.03, 0.035), xycoords="axes fraction", fontsize=9,
                color=style.MUTED, style="italic")
    ax.annotate("lower = closer to real", xy=(0.03, 0.085), xycoords="axes fraction",
                fontsize=9, color=style.MUTED, style="italic")

    depths = sorted(all_depths)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(depths))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    import numpy as _np
    lg = _np.log10(depths)
    span = lg[-1] - lg[0] if len(lg) > 1 else 1.0
    for i, lab in enumerate(ax.get_xticklabels()):
        if i and (lg[i] - lg[i - 1]) / span < 0.09:
            lab.set_y(-0.045)
    ax.set_xlabel("GLP blocks")
    ax.set_ylabel("FD lower-bound ratio  (FD / that host's pool floor)")
    ax.set_title(f"GLP: FD @ {FD_STEPS} steps vs depth, each host on ONE pool",
                 fontsize=11, color=style.SECONDARY)
    # Start just BELOW the floor line, not at zero. The depth axis spans a narrow FD
    # band (3.2-4.5 against the budget figure's 2.4-12), so a zero-anchored axis put the
    # curves in the top quarter and left 70% of the frame empty -- it read as a different
    # kind of figure from fd_budget_8m_650m.png, which this is meant to pair with. The
    # floor stays on the plot, one line above the bottom spine, exactly as it sits there.
    # Top = the highest point DRAWN (the shallow cells and the 1B markers), not the
    # highest end label: the curves descend with depth, so an end-anchored top clipped
    # the 3- and 6-block points off the frame. The extra 9% is headroom for the "+x.x%
    # vs 100M acts" annotation that sits above the 8M 1B marker.
    ax.set_ylim(0.9, max(all_y) * 1.09)
    ax.margins(x=0.20)
    ax.legend(loc="lower left", fontsize=9, frameon=False, handlelength=3.4,
              bbox_to_anchor=(0.0, 0.12))
    fig.tight_layout()
    print("saved", style.save_fig(fig, "docs/figures/fd_depth_ratio_8m_650m.png"))


if __name__ == "__main__":
    if "--one-panel" in sys.argv:
        one_panel()
    else:
        main()
