#!/usr/bin/env python
"""GLP d24: FD vs sampler steps at 100M vs 1B activations, for both ESM-2 hosts.

**ONE reference pool per host.** Both curves of a host are graded on the SAME store, so
the two points a reader compares differ only in the model:

  ESM-2-8M    100M acts -> uniref50_100m_4096_b24         | 100M store, floor 0.9563
  ESM-2-8M    1B   acts -> esm8m_1b_stream_d24_fd100m     | 100M store, floor 0.9563
  ESM-2-650M  100M acts -> esm650m_100m_4096_d24          | 650M store, floor 317.91
  ESM-2-650M  1B   acts -> esm650m_1b_stream_d24          | 650M store, floor 317.91

**This figure used to grade every run on its own pool, and that version was wrong.** A
streamed run has no train_store, so its FD was taken against a reference built from its
own retained buffer (`build_stream_fd_reference.py`, the `*_fdown` dirs). At 8M the two
pools have equal variance (trace(cov) 223.64 vs 223.08) while their floors disagree by
29% (0.9563 vs 1.2340), so dividing by the own floor flattered the 1B model: it scored
ratio **2.391** against the 100M model's **4.058** — a 41% improvement — where the same
weights on the shared 100M pool score **4.227**, i.e. **4.2% worse**. The −41% was
reported before this was found. At 650M the floors agree to 0.6% and the own-pool version
gave the same sign (3.415 vs 3.229), so only the 8M half was ever affected; both are
switched anyway, because a figure should not be right by luck on half its curves.

The y axis is the lower-bound RATIO, FD / floor. With one pool per host that is a pure
rescale *within* a host — it changes no comparison the figure invites — and it is what
puts the two hosts on one axis at all (8M FD ~4, 650M FD ~1200). It is NOT a way to
compare across pools; that is the error above.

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
                     ("1B acts", "esm8m_1b_stream_d24_fd100m")]),
    ("ESM-2-650M", 1, [("100M acts", "esm650m_100m_4096_d24"),
                       ("1B acts", "esm650m_1b_stream_d24")]),
]
#: The two 1B entries are each host's 1B model graded on the OTHER budget's pool, i.e.
#: one reference pool per host, NOT each run on its own. See the header: the own-pool
#: version of this figure reported the 8M 1B model at ratio 2.391 against the 100M
#: model's 4.058 -- a 41% improvement that does not exist. The same weights on the
#: shared 100M pool score 4.227, i.e. 4.2% WORSE. The retired own-pool runs are
#: esm8m_1b_stream_d24_fdown and esm650m_1b_stream_d24_fdown, kept on disk.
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
    ax.set_ylabel("FD lower-bound ratio  (FD / that host's pool floor)")
    ax.set_title("GLP d24: FD vs activation budget, both budgets of a host on ONE pool",
                 fontsize=11, color=style.SECONDARY)
    y_line = 1.0 / ax.get_ylim()[1]
    ax.annotate("ratio 1.0 = that pool's floor (two disjoint real samples)", xy=(0.03, y_line + 0.03),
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
