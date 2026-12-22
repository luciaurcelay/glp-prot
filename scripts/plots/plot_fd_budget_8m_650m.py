#!/usr/bin/env python
"""GLP d24: FD vs sampler steps at 100M vs 1B activations, one panel per ESM-2 host.

LAID OUT THE WAY Luo et al. REPORT FD, which is the reason for every choice below.
Their Table 1 puts Llama1B (d=2048) and Llama8B (d=4096) in SEPARATE blocks, each with
its own "Lower Bound" row, quotes RAW FD, and normalises by nothing; their Figure 3e
plots raw FD against step count for one model. They never put two hosts on one axis.
That is not an oversight to improve on -- it is the only honest option, and this figure
was wrong on it twice before landing here:

  - FD / floor made the hosts look equally close to their data (4.06 vs 3.86). The floor
    is a finite-sample noise level inflated by dimension (floor/tr(Sigma) 0.00426 at 8M
    against 0.01304 at 650M, same 100M rows, same k=50,000), so dividing by it hands the
    650M model a factor of 3. It is also a ONE-DRAW estimate: re-measured over three
    seeds the same 8M pool gives 1.04-1.24, which spans both floors on record (0.9563,
    1.2340) -- they are one quantity measured twice, not two quantities.
  - FD / tr(Sigma) at least removes the units (the hosts' pools differ 108.6x in total
    variance while their raw FDs differ 316x), and it put 8M about 3x closer to its data.
    But it is a normaliser of our own invention, it disagreed with the floor version by
    that same factor of 3, and nothing established that a model's distance to a 1280-dim
    pool should scale with that pool's variance. Two panels need no such assumption.

OWN-POOL grading, per Luo et al. 3.1 ("50k activations sampled from the dataset used to
train GLP"):

  ESM-2-8M    100M acts -> uniref50_100m_4096_b24         | own store,  floor 0.9563
  ESM-2-8M    1B   acts -> esm8m_1b_stream_d24_fdown      | own buffer, floor 1.2340
  ESM-2-650M  100M acts -> esm650m_100m_4096_d24          | own store,  floor 317.91
  ESM-2-650M  1B   acts -> esm650m_1b_stream_d24_fdown    | own buffer, floor 319.79

A streamed run has no train_store, so the `*_fdown` dirs re-evaluate its weights against
a reference built from its own retained buffer shards (`build_stream_fd_reference.py`).

WHAT OWN-POOL COSTS, which no layout fixes: the pools are not the same distribution.
FD between the 8M 100M store and the 8M 1B stream pool is 3.485 (+-0.15 over three
seeds) against a within-pool floor of ~1.08 -- the two targets are as far from each other
as a model is from either. So the two curves in a panel are distances to DIFFERENT
targets. Read each as "how well does this model fit what it was trained on"; do not read
the gap as "more data helped by X%". The cell that would settle it -- the 100M model
graded on the 1B pool -- has never been run. Shared-pool cells are on disk if that
reading is wanted: esm8m_1b_stream_d24_fd100m (4.042) and esm650m_1b_stream_d24 (1026.5).

The step sweep is kept because FD at 20 steps reports sampler error, not model quality
(CLAUDE.md: always quote FD with its step count).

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

# (host, activation dim, colour slot, [(budget, run_name), ...]) — budgets ascending.
# The dim is printed in the panel title because it is why the two panels cannot share an
# axis, exactly as Luo et al. Table 1 writes "(d = 2048)" / "(d = 4096)".
HOSTS = [
    ("ESM-2-8M", 320, 0, [("100M acts", "uniref50_100m_4096_b24"),
                          ("1B acts", "esm8m_1b_stream_d24_fdown")]),
    ("ESM-2-650M", 1280, 1, [("100M acts", "esm650m_100m_4096_d24"),
                             ("1B acts", "esm650m_1b_stream_d24_fdown")]),
]
# 1B is the headline, so it gets the solid line and filled marker.
DASHED_BUDGET = "100M acts"


def load(run: str) -> dict:
    d = json.loads((RUNS / run / "metrics" / "fd_vs_steps.json").read_text())
    return {"floor": d["lower_bound"],
            "steps": [s["steps"] for s in d["sweep"]],
            "fd": [s["fd"] for s in d["sweep"]]}


def main() -> None:
    style.apply_style()
    import matplotlib.pyplot as plt

    hosts = [(h, d, slot, [(b, load(r)) for b, r in rows]) for h, d, slot, rows in HOSTS]
    grid = hosts[0][3][0][1]["steps"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    for ax, (host, dim, slot, rows) in zip(axes, hosts):
        c = style.color(slot)
        for budget, m in rows:
            dash = budget == DASHED_BUDGET
            ax.plot(m["steps"], m["fd"], "o", color=c, lw=2.0, ms=8,
                    ls=(0, (5, 2)) if dash else "-",
                    mfc=style.SURFACE if dash else c,
                    mec=c if dash else style.SURFACE,
                    mew=2.0 if dash else 1.2,
                    label=budget, zorder=3)

        # Each curve's own lower bound, drawn only when the two differ enough to move a
        # reading: at 650M they are 0.6% apart and a second rule is two dotted lines on
        # top of each other, at 8M they are 29% apart and that gap IS the comparison.
        fls = [m["floor"] for _b, m in rows]
        apart = max(fls) / min(fls) - 1 > 0.02
        shown = rows if apart else rows[:1]
        for budget, m in shown:
            label = f"Lower Bound {m['floor']:.4g}"
            if apart:
                label += f"  ({budget} pool)"
            # With two bounds shown they sit 0.28 apart at 8M, under a label's height,
            # so the lower one is labelled BELOW its rule and the higher one above.
            below = apart and m["floor"] == min(fls)
            ax.axhline(m["floor"], color=style.MUTED, lw=1.0, ls=":", zorder=1)
            ax.annotate(label, xy=(0.015, m["floor"]), xycoords=("axes fraction", "data"),
                        textcoords="offset points", xytext=(0, -4 if below else 3),
                        ha="left", va="top" if below else "bottom",
                        fontsize=7.8, color=style.MUTED)

        # The 1000-step value is the one to quote (CLAUDE.md), so label it directly.
        for budget, m in rows:
            ax.annotate(f"{m['fd'][-1]:.4g}", xy=(grid[-1], m["fd"][-1]),
                        textcoords="offset points", xytext=(6, 0), ha="left",
                        va="center", fontsize=9, color=c, fontweight="bold",
                        annotation_clip=False)

        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(grid))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_xlim(17, 1700)
        ax.set_ylim(0, None)
        ax.set_xlabel("sampler steps (Euler)")
        ax.set_ylabel("Frechet Distance")
        ax.set_title(f"{host}  (d = {dim})", fontsize=11, color=style.SECONDARY)
        ax.legend(loc="upper right", fontsize=9, frameon=False, handlelength=3.6)

    fig.suptitle("GLP d24: FD vs activation budget, each run on its own training pool",
                 fontsize=11.5, color=style.SECONDARY)
    # Separate axes, separate scales: the raw FDs differ 316x between hosts, almost all of
    # it units. Never read a height across the two panels.
    fig.text(0.5, 0.005, "separate axes: FD carries each host's units — not comparable "
             "across panels", ha="center", va="bottom", fontsize=8, color=style.MUTED,
             style="italic")

    out = style.save_fig(fig, "docs/figures/fd_budget_8m_650m.png")
    print("saved", out)
    for host, _d, _s, rows in hosts:
        for budget, m in rows:
            print(f"  {host:<11} {budget:<10} floor {m['floor']:8.4f}  " + "  ".join(
                f"s{s}: {fd:.3f}" for s, fd in zip(m["steps"], m["fd"])))
        a, b = rows[0][1]["fd"][-1], rows[1][1]["fd"][-1]
        print(f"  {host:<11} 100M -> 1B @1000 steps (raw, DIFFERENT pools): "
              f"{a:.3f} -> {b:.3f}")


if __name__ == "__main__":
    main()
