#!/usr/bin/env python
"""FD vs depth at ESM-2-8M and -650M, for the 100M and 1B activation budgets.

One panel per host, raw FD, each panel's own lower bound drawn as a rule -- the layout
Luo et al. use in Table 1, where Llama1B (d=2048) and Llama8B (d=4096) are separate
blocks with a "Lower Bound" row each and no normalisation anywhere. FD carries the units
of the activations (8M ~ 3-4, 650M ~ 1000-1350), so the two panels never share an axis
and no ratio is formed to make them share one. An FD/floor version of this figure
existed and was wrong: the floor is a finite-sample noise level inflated by dimension
(floor/tr(Sigma) 0.00426 at 8M against 0.01304 at 650M), and dividing by it manufactured
a -41% that was a change of denominator, not of model.

  - 8M   -> depth grid 3/6/12/24/42(/48) on uniref50_100m_4096/train_store (floor 0.9563)
            + the 1B d24 cell on ITS OWN pool (esm8m_1b_stream_d24_fdown, floor 1.2340)
  - 650M -> depth grid 3/6/12/24 on esm650m_100m_l18/train_store (floor 317.91)
            + the 1B d24 cell on its own pool (esm650m_1b_stream_d24_fdown, floor 319.79)

So a panel is NOT one reference pool: the 1B marker is graded against the distribution
that run trained on, per Luo et al. 3.1 ("50k activations sampled from the dataset used
to train GLP"). The panel prints a mixed-pools warning on stderr every render to keep
that visible. Measured, the two 8M pools are 3.485 apart in FD against a within-pool
floor of ~1.08 -- as far from each other as a model is from either -- so the 1B marker's
height is not on the scan's scale, and the percentage against the 100M cell is printed
ONLY where both cells name the same store_dir. Today that is nowhere, by design; the
shared-pool cells (esm8m_1b_stream_d24_fd100m 4.042, esm650m_1b_stream_d24 1026.5) are
on disk for that reading.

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
     {"own": (24, "esm8m_1b_stream_d24_fdown"),
      "shared": (24, "esm8m_1b_stream_d24_fd100m")}),
    ("ESM-2-650M", 1, "s",
     [(3, "esm650m_100m_4096_d3"), (6, "esm650m_100m_4096_d6"),
      (12, "esm650m_100m_4096_d12"), (24, "esm650m_100m_4096_d24")],
     {"own": (24, "esm650m_1b_stream_d24_fdown"),
      "shared": (24, "esm650m_1b_stream_d24")}),
]
DASH_100M = (0, (5, 2))   # budget is the dash, as in the other scaling figures


def _fd(run: str):
    p = RUNS / run / "metrics" / "fd_vs_steps.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    hit = [s for s in d["sweep"] if s["steps"] == FD_STEPS]
    if not hit:
        return None
    # The reference store, read from the run's own config rather than assumed. Two cells
    # are only directly comparable when this string matches: similar FLOORS do not imply
    # the same pool (the two 8M pools have equal trace and floors within noise, yet FD
    # between them is 3.485), so the floor cannot stand in for this test.
    cfg = (RUNS / run / "config.yaml").read_text()
    store = next((ln.split(":", 1)[1].strip() for ln in cfg.splitlines()
                  if ln.strip().startswith("store_dir:")), None)
    return {"fd": hit[0]["fd"], "floor": d["lower_bound"], "store": store}


def main(grading: str = "own") -> None:
    """Draw the figure under one grading convention: "own" or "shared".

    "own" is Luo et al. 3.1 -- each run against the pool it trained on -- and is the
    default because it is what the paper prescribes. Its cost is that the 1B marker is a
    distance to a different target than the curve, so no percentage is printed.

    "shared" grades the 1B cell on the depth scan's own store, which the configs confirm
    (same store_dir, same floor to four decimals). Then every cell in a panel is a
    distance to ONE target, the percentage is a quantity, and the figure answers "does
    more data help" -- at the cost of grading the 1B model on a pool it never trained on,
    where the 100M models are at home. Neither convention is the honest one on its own;
    they bracket the answer, and the cell that would close the bracket (the 100M model on
    the 1B pool) has never been run.
    """
    assert grading in ("own", "shared"), grading
    style.apply_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    for ax, (host, slot, marker, grid, b1_cells) in zip(axes, HOSTS):
        b1_depth, b1_run = b1_cells[grading]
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
            # The raw FD alone, no percentage against the 100M cell: under own-pool
            # grading the two are distances to DIFFERENT pools (FD between the two 8M
            # pools is 3.485, as large as either model's own error), so a delta between
            # them is not a quantity. Luo et al. Table 1 likewise lists FDs and no ratios.
            txt = f"{b1['fd']:.3f}"
            if same and b1["store"] is not None and b1["store"] == same["store"]:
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
    name = ("docs/figures/fd_depth_8m_650m.png" if grading == "own"
            else "docs/figures/fd_depth_shared_8m_650m.png")
    print("saved", style.save_fig(fig, name))


if __name__ == "__main__":
    main("shared" if "--shared-pool" in sys.argv else "own")
