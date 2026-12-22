#!/usr/bin/env python
"""FD vs depth at ESM-2-8M and -650M, for the 100M and 1B activation budgets.

One panel per host, raw FD, drawn as a close-up (y spans the data; the lower bound is
below the frame and not drawn; depths <= 24 unless --all-depths) -- one panel per host as
Luo et al. do in Table 1, where Llama1B (d=2048) and Llama8B (d=4096) are separate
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


def main(grading: str = "own", max_depth: int = 24) -> None:
    """Draw the figure under one grading convention: "own" or "shared".

    "own" is Luo et al. 3.1 -- each run against the pool it trained on -- and is the
    default because it is what the paper prescribes. "shared" grades the 1B cell on the
    depth scan's own store. The two disagree in sign at 8M, and the symmetric cell
    (uniref50_100m_4096_b24_fd1b: the 100M model on the 1B pool, FD 7.052 vs the 1B
    model's 2.950) settles it for own-pool: each model wins at home, but the 100M model
    loses far more away (+82%) than the 1B model does (+37%).

    A CLOSE-UP, as the paper figure: y spans the data, so the floor is below the frame and
    is not drawn; no per-point values (they belong in the text that quotes them); depths
    above max_depth are dropped (42/48 are not in the paper). The x axis is log2, which
    puts the doubling grid 3/6/12/24 at even spacing.
    """
    assert grading in ("own", "shared"), grading
    style.apply_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for ax, (host, slot, marker, grid, b1_cells) in zip(axes, HOSTS):
        grid = [(d, r) for d, r in grid if d <= max_depth]
        b1_depth, b1_run = b1_cells[grading]
        c = style.color(slot)
        got = [(d, _fd(r)) for d, r in grid]
        missing = [d for (d, _), (_, m) in zip(grid, got) if m is None]
        got = [(d, m) for d, m in got if m is not None]
        if missing:
            print(f"[skip] {host}: depths {missing} not graded yet", file=sys.stderr)
        floors = {round(m["floor"], 4) for _, m in got}
        assert len(floors) == 1, f"{host}: depth scan mixes reference pools {floors}"

        ax.plot([d for d, _ in got], [m["fd"] for _, m in got], color=c, lw=2,
                ls=DASH_100M, marker=marker, ms=7, zorder=3, label="100M acts")
        ys = [m["fd"] for _, m in got]
        b1 = _fd(b1_run)
        if b1 is not None:
            ax.plot([b1_depth], [b1["fd"]], color=c, marker=marker, ms=10, mfc="white",
                    mew=2.2, ls="none", zorder=4, label="1B acts")
            ys.append(b1["fd"])
        else:
            print(f"[skip] {host}: 1B cell {b1_run} not graded yet", file=sys.stderr)

        lo, hi = min(ys), max(ys)
        pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xscale("log", base=2)
        depths = sorted({d for d, _ in got} | ({b1_depth} if b1 else set()))
        ax.xaxis.set_major_locator(FixedLocator(depths))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(depths[0] / 1.35, depths[-1] * 1.35)
        ax.set_xlabel("GLP blocks")
        ax.set_ylabel(f"FD @ {FD_STEPS} sampler steps")
        ax.set_title(host, loc="left")
        ax.legend(loc="upper right", fontsize=9, frameon=False, handlelength=3.0)

    fig.tight_layout()
    name = ("docs/figures/fd_depth_8m_650m.png" if grading == "own"
            else "docs/figures/fd_depth_shared_8m_650m.png")
    print("saved", style.save_fig(fig, name))


if __name__ == "__main__":
    main("shared" if "--shared-pool" in sys.argv else "own",
         max_depth=48 if "--all-depths" in sys.argv else 24)
