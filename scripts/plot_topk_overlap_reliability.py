#!/usr/bin/env python
"""Normalised top-k set overlap of two replicate `off_manifold` scores, vs k.

Plots `docs/data/topk_overlap_reliability.csv` (scripts/adhoc_selector_topk_overlap.py):
one line per estimator, one panel per host, the operating budget marked. The y axis is
(observed - chance) / (1 - chance), so 0 is a coin flip between two replicates and 1 is
the same T positions chosen twice.

What is plotted, not what it means: this is reliability of the rule's CHOICE -- whether
two independent draws of the same score select the same residues -- not whether those
residues are the right ones to mask. Interpretation goes in the §72 amendment.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.experiments import style  # noqa: E402

SERIES = [
    ("per_position_t", "per-position t (production)", style.ORANGE_MID, "o", "-"),
    ("shared_t", "shared t (CRN across positions)", style.PURPLE_DARK, "s", "-"),
    ("cross_estimator", "the two estimators' own means", style.MUTED, "^", ":"),
]
HOST_LABEL = {"8m": "ESM-2-8M  ($d$=320)", "650m": "ESM-2-650M  ($d$=1280)"}
OPERATING_K = 3.0   # T=4 of L~134, the main cell


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="docs/data/topk_overlap_reliability.csv")
    ap.add_argument("--out", default="docs/figures/topk_overlap_reliability.png")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    data = defaultdict(dict)       # host -> estimator -> (ks, vals, sds)
    for r in rows:
        data[r["host"]].setdefault(r["estimator"], []).append(
            (float(r["k_pct"]), float(r["normalized"]), float(r["sd_across_proteins"]),
             int(r["n_proteins"])))

    hosts = [h for h in ("8m", "650m") if h in data]
    style.apply_style()
    fig, axes = plt.subplots(1, len(hosts), figsize=(5.0 * len(hosts), 4.0), sharey=True)
    axes = [axes] if len(hosts) == 1 else list(axes)

    for ax, host in zip(axes, hosts):
        for est, label, col, mk, ls in SERIES:
            pts = sorted(data[host].get(est, []))
            if not pts:
                continue
            ks = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            # standard error across proteins
            ses = [p[2] / max(p[3], 1) ** 0.5 for p in pts]
            ax.errorbar(ks, ys, yerr=ses, color=col, marker=mk, ls=ls, lw=1.8,
                        ms=5, capsize=2.5, label=label)
        ax.axhline(0.0, color=style.MUTED, lw=0.9, ls="--")
        ax.axvline(OPERATING_K, color=style.INK, lw=0.9, ls=":")
        ax.annotate("operating budget\nT=4 of L$\\approx$134", xy=(OPERATING_K, 0.12),
                    xytext=(OPERATING_K * 1.12, 0.12), fontsize=8, color=style.SECONDARY,
                    va="bottom")
        ax.set_xscale("log")
        ax.set_xticks([1, 2.5, 5, 10, 20])
        ax.set_xticklabels(["1", "2.5", "5", "10", "20"])
        ax.set_xlabel("masked fraction $k$ (% of residues)")
        ax.set_title(HOST_LABEL.get(host, host), fontsize=10)
        ax.set_ylim(-0.05, 1.0)
    axes[0].set_ylabel("normalised top-$k$ overlap\n(observed $-$ chance) / (1 $-$ chance)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Do two independent replicates of the off-manifold score mask the same "
                 "residues?", fontsize=11)
    fig.tight_layout()
    p = style.save_fig(fig, args.out)
    print(f"[plot] wrote {p}")


if __name__ == "__main__":
    main()
