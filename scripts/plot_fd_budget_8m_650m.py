#!/usr/bin/env python
"""GLP d24: FD vs sampler steps at 100M vs 1B activations, for both ESM-2 hosts.

**OWN-POOL grading**, per Luo et al. §3.1: each run is scored against the distribution it
was trained to model, not against a borrowed reference.

  ESM-2-8M    100M acts -> uniref50_100m_4096_b24         | own store,  floor 0.9563
  ESM-2-8M    1B   acts -> esm8m_1b_stream_d24_fdown      | own buffer, floor 1.2340
  ESM-2-650M  100M acts -> esm650m_100m_4096_d24          | own store,  floor 317.91
  ESM-2-650M  1B   acts -> esm650m_1b_stream_d24_fdown    | own buffer, floor 319.79

A streamed run has no train_store, so the `*_fdown` dirs re-evaluate its weights against
a reference built from its own retained buffer shards (`build_stream_fd_reference.py`).

**WHAT THIS CONVENTION COSTS, and it is the reason the figure was briefly switched away
from it.** The y axis is the ratio FD / floor, and under own-pool grading the four curves
carry FOUR different references, so a vertical distance mixes the model with its pool.
Measured on the same 8M 1B weights: ratio **2.391** on its own pool, **2.631** on the
500M pool, **4.227** on the 100M pool. Against the 100M model's 4.058, that is a 41%
improvement or a 4.2% regression depending only on where it was scored — and at 8M the
two pools have equal variance (trace(cov) 223.64 vs 223.08) with floors 29% apart
(0.9563 vs 1.2340), so the floor is not absorbing a real difference in pool difficulty.
The −41% was reported from this figure before that was known; do not requote it as a
data-scaling result. At 650M the floors agree to 0.6% and both conventions give the same
sign (3.415 own vs 3.229 shared, against 3.861), so only the 8M half is sensitive.

Shared-pool cells are on disk if the other reading is wanted: `esm8m_1b_stream_d24_fd100m`
(4.227) and `esm650m_1b_stream_d24` (3.229), both already graded on the 100M-budget store
of their host.

The step sweep is kept because FD at 20 steps reports sampler error, not model quality
(CLAUDE.md: always quote FD with its step count).

Colour is the host, dash is the activation budget: the comparison the figure is for is
the 100M -> 1B move *within* a host, so each host reads as one pair. The two hues are
style slots 0 and 1, whose adjacency style.py records at 15.9 dE.

Numbers read live from $GLP_RUNS_ROOT/*/metrics/fd_vs_steps.json. Saves
docs/figures/fd_budget_8m_650m.png.
"""
import json
import os
from pathlib import Path

import _bootstrap  # noqa: F401  (puts repo root on sys.path)

from matplotlib.ticker import FixedLocator, ScalarFormatter

from glp_plm.experiments import style

RUNS = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))

# (host, colour slot, [(budget, run_name), ...]) — budgets ascending.
HOSTS = [
    ("ESM-2-8M", 0, [("100M acts", "uniref50_100m_4096_b24"),
                     ("1B acts", "esm8m_1b_stream_d24_fdown")]),
    ("ESM-2-650M", 1, [("100M acts", "esm650m_100m_4096_d24"),
                       ("1B acts", "esm650m_1b_stream_d24_fdown")]),
]
#: OWN-POOL grading, per Luo et al. 3.1: every run is scored against the distribution it
#: was trained to model. The *_fdown dirs hold the training run's weights re-evaluated
#: against a reference built from its own retained buffer shards
#: (build_stream_fd_reference.py), since a streamed run has no train_store.
#:
#: THE PRICE, so nobody rediscovers it from the figure: the same 8M 1B weights score
#: ratio 2.391 here, 2.631 on the 500M pool and 4.227 on the 100M pool. The curves a
#: reader compares within one host are therefore measured against DIFFERENT references,
#: and their vertical distance mixes the models with their pools. Shared-pool cells exist
#: on disk (esm8m_1b_stream_d24_fd100m, esm650m_1b_stream_d24) if that reading is wanted.
# 1B is the headline, so it gets the solid line and filled marker.
DASHED_BUDGET = "100M acts"


def load(run: str) -> dict:
    d = json.loads((RUNS / run / "metrics" / "fd_vs_steps.json").read_text())
    return {"floor": d["lower_bound"],
            "steps": [s["steps"] for s in d["sweep"]],
            "fd": [s["fd"] for s in d["sweep"]],
            "ratio": [s["fd"] / d["lower_bound"] for s in d["sweep"]]}


def main() -> None:
    style.apply_style()
    import matplotlib.pyplot as plt

    hosts = [(host, slot, [(b, load(r)) for b, r in rows]) for host, slot, rows in HOSTS]
    grid = hosts[0][2][0][1]["steps"]

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ends = []  # (y at 1000 steps, colour) for the direct labels
    for host, slot, rows in hosts:
        c = style.color(slot)
        for budget, m in rows:
            dash = budget == DASHED_BUDGET
            ax.plot(m["steps"], m["ratio"], "o", color=c, lw=2.0, ms=8,
                    ls=(0, (5, 2)) if dash else "-",
                    mfc=style.SURFACE if dash else c,
                    mec=c if dash else style.SURFACE,
                    mew=2.0 if dash else 1.2,
                    label=f"{host} · {budget}", zorder=3)
            ends.append((m["ratio"][-1], c))

    # Direct labels at the right end: the 1000-step value is the one to quote, and the
    # four curves converge too tightly there to read off the axis. Two of the four sit
    # ~0.2 apart, which overlaps at 9pt, so push labels apart to a minimum separation
    # and draw a leader where that moved one off its own point.
    ends.sort()
    min_sep = 0.42          # data units; ~9pt of text on this y-range
    x_lab = grid[-1] * 1.07  # just right of the last point (the x axis is log)
    ys = [y for y, _ in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_sep)
    for (y, c), y_lab in zip(ends, ys):
        moved = abs(y_lab - y) > 1e-9
        ax.annotate(f"{y:.2f}", xy=(grid[-1], y), xytext=(x_lab, y_lab),
                    textcoords="data", fontsize=9, color=style.SECONDARY,
                    va="center", ha="left", zorder=5, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=style.BASELINE, lw=0.8,
                                    shrinkA=0, shrinkB=4) if moved else None)

    ax.axhline(1.0, color=style.BASELINE, lw=1.0, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(grid))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(17, 1500)
    ax.set_ylim(0, None)
    ax.set_xlabel("sampler steps (Euler)")
    ax.set_ylabel("FD lower-bound ratio  (FD / own-pool floor)")
    ax.set_title("GLP d24: FD vs activation budget, each run on its own training pool",
                 fontsize=11, color=style.SECONDARY)
    y_line = 1.0 / ax.get_ylim()[1]
    ax.annotate("ratio 1.0 = each run's own reference floor", xy=(0.03, y_line + 0.03),
                xycoords="axes fraction", fontsize=9, color=style.MUTED, style="italic")
    ax.annotate("lower = closer to real", xy=(0.03, y_line + 0.10),
                xycoords="axes fraction", fontsize=9, color=style.MUTED, style="italic")
    # handlelength: at the default (2.0) the handle is one marker wide and the dash
    # pattern does not render, so all four entries looked identical and the budget was
    # carried by the hollow/filled marker alone.
    ax.legend(loc="upper right", fontsize=9, frameon=False, handlelength=3.6)

    out = style.save_fig(fig, "docs/figures/fd_budget_8m_650m.png")
    print("saved", out)
    for host, _, rows in hosts:
        for budget, m in rows:
            print(f"  {host:<11} {budget:<10} floor {m['floor']:8.4f}  " + "  ".join(
                f"s{s}: {fd:.3f} ({r:.3f})"
                for s, fd, r in zip(m["steps"], m["fd"], m["ratio"])))
        a, b = rows[0][1]["ratio"][-1], rows[1][1]["ratio"][-1]
        print(f"  {host:<11} 100M -> 1B @1000 steps: {a:.3f} -> {b:.3f} "
              f"({(b - a) / a * 100:+.1f}%)")


if __name__ == "__main__":
    main()
