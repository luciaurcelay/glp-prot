#!/usr/bin/env python
"""Per-concept / per-property GLP-vs-SAE scatter (paper Fig. probingscatter).

Two panels: (a) discrete concepts, colored by Swiss-Prot category, (b) the ten
continuous properties, direct-labeled. Above the diagonal = GLP isolates it better.

The docs/figures/ copy used to be assembled by hand from the one-shard probing.json;
this regenerates it from whichever probing JSONs are passed, so the figure and the
table can be rebuilt from the same run. Defaults are the run Table~2 quotes (all four
eval shards, 110 concepts).

  python scripts/plot_probing_per_concept.py            # -> docs/figures/probing_per_concept.png
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from glp_plm.eval.concept_selection import categorize
from glp_plm.experiments import style

RUN = Path("runs/uniref50_500m_4096_d24_steering/metrics")


def _pairs(path: Path, key: str, name_key: str):
    rows = json.loads(path.read_text())
    rows = rows.get("results", rows) if isinstance(rows, dict) else rows
    glp = {r[name_key]: r[key] for r in rows if r["method"] == "glp"}
    sae = {r[name_key]: r[key] for r in rows if r["method"] == "sae"}
    shared = sorted(set(glp) & set(sae))
    return shared, [sae[c] for c in shared], [glp[c] for c in shared]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discrete", type=Path, default=RUN / "probing_full4shards.json")
    ap.add_argument("--continuous", type=Path, default=RUN / "probing_continuous.json")
    ap.add_argument("--out", type=Path, default=Path("docs/figures/probing_per_concept.png"))
    args = ap.parse_args()

    concepts, dx, dy = _pairs(args.discrete, "test_auc", "concept")
    props, cx, cy = _pairs(args.continuous, "test_spearman", "property")
    cats = [categorize(c) or "other" for c in concepts]

    style.apply_style()
    import matplotlib.pyplot as plt

    fig, (axd, axc) = plt.subplots(1, 2, figsize=(13.4, 5.6))

    lim = [min(0.5, min(dx + dy)) - 0.02, 1.005]
    axd.plot(lim, lim, color=style.BASELINE, lw=1.2, ls="--", zorder=1)
    present = sorted(set(cats), key=lambda c: (c == "other", c))
    for i, c in enumerate(present):
        idx = [j for j, cc in enumerate(cats) if cc == c]
        axd.scatter([dx[j] for j in idx], [dy[j] for j in idx], s=42,
                    color=style.color(i), alpha=0.8, edgecolors=style.SURFACE,
                    linewidths=1.2, zorder=2, label=c)
    axd.set_xlim(lim), axd.set_ylim(lim)
    axd.set_xlabel("SAE feature — test AUC")
    axd.set_ylabel("GLP meta-neuron — test AUC")
    n_win = sum(1 for a, b in zip(dx, dy) if b > a)
    axd.set_title(f"(a) discrete concepts: GLP vs SAE ({n_win}/{len(concepts)} above diagonal)")
    axd.legend(loc="lower right", fontsize=8, markerscale=1.2)

    # Zoomed to the data: the ten properties occupy rho 0.5-0.8, and on a 0-1 pair of
    # axes their labels pile up on each other.
    clim = [min(cx + cy) - 0.09, max(cx + cy) + 0.06]
    axc.plot(clim, clim, color=style.BASELINE, lw=1.2, ls="--", zorder=1)
    axc.scatter(cx, cy, s=42, color=style.color(1), alpha=0.85,
                edgecolors=style.SURFACE, linewidths=1.2, zorder=2)
    # Labels collide badly in the lower cluster (six properties inside 0.05 rho), so
    # fan them out: alternate side and stagger the vertical offset by rank.
    order = sorted(range(len(props)), key=lambda i: cy[i])
    for rank, i in enumerate(order):
        left = rank % 2 == 0
        dx_, dy_ = (-9, -3 - 6 * (rank % 2)) if left else (9, 2 + 6 * (rank % 2))
        axc.annotate(props[i].replace("_", " "), (cx[i], cy[i]),
                     textcoords="offset points", xytext=(dx_, dy_), fontsize=8,
                     color=style.SECONDARY, ha="right" if left else "left")
    axc.set_xlim(*clim), axc.set_ylim(*clim)
    axc.set_xlabel(r"SAE feature — test $\rho$")
    axc.set_ylabel(r"GLP meta-neuron — test $\rho$")
    n_winc = sum(1 for a, b in zip(cx, cy) if b > a)
    axc.set_title(f"(b) continuous properties: GLP vs SAE ({n_winc}/{len(props)} above diagonal)")

    fig.suptitle("Per-concept: GLP vs SAE, discrete concepts vs. continuous properties")
    print("saved", style.save_fig(fig, args.out))


if __name__ == "__main__":
    main()
