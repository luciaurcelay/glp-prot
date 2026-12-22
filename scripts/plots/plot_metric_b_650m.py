#!/usr/bin/env python
"""Metric-B figure: 1-D probing mean test AUC by method, ESM-2-8M vs ESM-2-650M.

Grouped bars — color = method identity (glp_plm.experiments.style.method_color), texture =
host (8M solid, 650M hatched). Error bars are 95% bootstrap CIs over concepts.

Numbers are READ FROM THE PROBING JSONs, not inlined: point either `--eight` or `--six` at
a newer run and the figure (and the table it prints) follow. They used to be hardcoded in
this file, which meant "regenerate with the new results" required hand-editing the script —
exactly the drift CLAUDE.md's "one definition per thing" warns about.

The two hosts must be probed on the SAME concepts for the columns to be comparable, so the
concept set is the INTERSECTION over both hosts and all four methods, and the count is
printed and shown in the legend rather than assumed to be 110. Bootstrap draws are shared
across methods and hosts (one resample of the concept axis), so the CIs are paired and a
visible gap between two bars means the same thing it would in a paired test.

  python scripts/plots/plot_metric_b_650m.py            # -> docs/figures/probing_auc_8m_vs_650m.png
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np

from glp_plm.experiments import style

# order matches paper_draft.tex Table 2 columns
METHODS = ["glp", "sae", "raw_mlp", "raw_layer"]
LABELS = {"glp": "GLP\nmeta-neurons", "sae": "SAE\n(InterPLM)",
          "raw_mlp": "ESM FFN\nneurons", "raw_layer": "Raw\nresidual"}

DEFAULT_8M = Path("runs/uniref50_500m_4096_d24_steering/metrics/probing_full4shards.json")
DEFAULT_650M = Path("runs/esm650m_100m_4096_d24/metrics/probing_frozen110.json")


def load_auc(path: Path) -> dict[str, dict[str, float]]:
    """{method: {concept: test_auc}} from a run_probing.py discrete JSON."""
    blob = json.loads(path.read_text())
    rows = blob.get("results", blob) if isinstance(blob, dict) else blob
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(r["method"], {})[r["concept"]] = float(r["test_auc"])
    missing = [m for m in METHODS if m not in out]
    if missing:
        raise SystemExit(f"{path}: no rows for method(s) {missing} (found {sorted(out)})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eight", type=Path, default=DEFAULT_8M, help="ESM-2-8M discrete probing JSON")
    ap.add_argument("--six", type=Path, default=DEFAULT_650M, help="ESM-2-650M discrete probing JSON")
    ap.add_argument("--out", type=Path, default=Path("docs/figures/probing_auc_8m_vs_650m.png"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    hosts = [("8M", load_auc(args.eight), args.eight), ("650M", load_auc(args.six), args.six)]

    # Same concepts at both hosts for every method, or the columns aren't comparable.
    shared = set.intersection(*[set(d[m]) for _, d, _ in hosts for m in METHODS])
    concepts = sorted(shared)
    if not concepts:
        raise SystemExit("no concept is present for all four methods at both hosts")
    for name, d, path in hosts:
        extra = len(set(d["glp"])) - len(concepts)
        print(f"[metric-b] {name:5s} {path}  ({len(d['glp'])} concepts"
              + (f", {extra} dropped by the intersection)" if extra else ")"))
    print(f"[metric-b] comparing on {len(concepts)} shared concepts")

    # One resample of the concept axis, reused everywhere -> paired CIs.
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(concepts), (args.n_boot, len(concepts)))

    stats: dict[str, dict[str, tuple[float, float, float]]] = {}
    for name, d, _ in hosts:
        stats[name] = {}
        for m in METHODS:
            v = np.array([d[m][c] for c in concepts])
            lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
            stats[name][m] = (float(v.mean()), float(lo), float(hi))
            print(f"[metric-b]   {name:5s} {m:10s} {v.mean():.3f} [{lo:.3f}, {hi:.3f}]")

    style.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    x = np.arange(len(METHODS))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    for (name, _, _), off, hatch in zip(hosts, (-w / 2, +w / 2), (None, "///")):
        data = stats[name]
        means = [data[m][0] for m in METHODS]
        lo = [data[m][0] - data[m][1] for m in METHODS]
        hi = [data[m][2] - data[m][0] for m in METHODS]
        bars = ax.bar(x + off, means, w, color=[style.method_color(m) for m in METHODS],
                      hatch=hatch, edgecolor=style.SURFACE, linewidth=0.0,
                      yerr=[lo, hi], capsize=4,
                      error_kw={"ecolor": style.SECONDARY, "lw": 1.2}, zorder=3)
        ax.bar_label(bars, fmt="%.3f", padding=6, fontsize=8, color=style.SECONDARY)

    ax.axhline(0.5, color=style.BASELINE, lw=1.2, ls="--", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in METHODS])
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("mean test AUC")

    # texture legend (host); color already carries method on the x-axis
    n = len(concepts)
    host_legend = [
        Patch(facecolor=style.MUTED, edgecolor=style.SURFACE, label=f"ESM-2-8M  ({n} concepts)"),
        Patch(facecolor=style.MUTED, edgecolor=style.SURFACE, hatch="///",
              label=f"ESM-2-650M  ({n} concepts)"),
    ]
    ax.legend(handles=host_legend, loc="upper right", fontsize=9)

    print("saved", style.save_fig(fig, args.out))


if __name__ == "__main__":
    main()
