#!/usr/bin/env python
"""The property axis of the selector landscape: all fifteen rules, as levels.

The companion to `plot_selector_forest.py`, on the OTHER axis and over the SAME arms,
the same cell and the same resamples. That script ranks the rules by how far each sits
above the fitted foldability~efficacy trade-off line, and its docstring says it
deliberately does not rank by efficacy. The efficacy was never missing -- it is the
landscape's x-axis -- it simply had no forest of its own. This is it.

Read the two together, in this order:
  - this figure says how much property each rule buys;
  - `selector_forest.png` says whether it folds better than its property gain alone
    would predict.
A rule high here and at zero there is not better, it is further along one line.

No residual-above-a-line analogue exists for property, and none is invented. The line is
fitted to foldability GIVEN efficacy, so efficacy is its predictor, not a residual of it.
Rows are therefore plotted as absolute levels against ONE shared zero.

Every arm here is the CORRECTED arm -- `plot_nu_tradeoff.load` keeps `corrected` rows and
drops the rest -- so there is exactly one zero on the axis and the two-zeros trap that
`plot_property_forest_1b.py` documents cannot arise. The arm is named in the title anyway.

Standing caveat, the same one `plot_selector_forest.py` carries: this grid is at the
RETIRED 500M prior (§83), at ESM-2-8M, R8xT4, alpha=5. The fifteen rules exist nowhere
else -- at the 1B prior only random / relatedness / off_manifold were ever run, at both
hosts, which is `plot_property_forest_1b.py`. So the fifteen-rule shape and the
quotable-prior numbers are two different figures, and neither substitutes for the other.

Usage:
    python scripts/plots/plot_property_forest_selectors.py
    python scripts/plots/plot_property_forest_selectors.py --metric ptm --boot 8000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402
from plot_nu_tradeoff import load, per_init, ci  # noqa: E402
from plot_selector_landscape import ARMS, FAMILY_STYLE, CELL  # noqa: E402
from glp_plm.experiments import style  # noqa: E402


def measure(arms: dict, names: list[str], metric: str, n_boot: int, seed: int):
    """Mean efficacy + metric per rule, from ONE coherent resample of the shared inits.

    Coherent means a single resample of the init ids is applied to every rule at once, so
    a difference between two rules stays paired on proteins -- the same construction
    `plot_selector_forest.residuals` uses, and the reason the two figures' intervals are
    comparable rather than merely similar.
    """
    shared = None
    for d in arms.values():
        shared = d.index if shared is None else shared.intersection(d.index)
    shared = np.array(sorted(shared))
    cols = {n: arms[n].loc[shared, ["eff", metric]].to_numpy(float) for n in names}
    rng = np.random.default_rng(seed)
    draws = {n: np.empty((n_boot, 2)) for n in names}
    for b in range(n_boot):
        idx = rng.integers(0, len(shared), len(shared))
        for n in names:
            draws[n][b] = np.nanmean(cols[n][idx], axis=0)
    return shared, cols, draws


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/property_forest_selectors.png")
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    arms, fams = {}, {}
    for label, run_dir, fam in ARMS:
        d = load(run_dir)
        if d is None:
            print(f"[prop-forest] MISSING {label}: {run_dir}")
            continue
        arms[label], fams[label] = per_init(d), fam
    names = list(arms)
    shared, cols, draws = measure(arms, names, args.metric, args.boot, args.seed)

    # `random` is the uniform-draw control; its contrast is what "beats a coin toss" means.
    ref = "random"
    rows = []
    for n in names:
        eff = float(np.nanmean(cols[n], axis=0)[0])
        lo, hi = ci(draws[n][:, 0])
        d_pt = eff - float(np.nanmean(cols[ref], axis=0)[0])
        d_lo, d_hi = ci(draws[n][:, 0] - draws[ref][:, 0])
        rows.append(dict(name=n, eff=eff, lo=lo, hi=hi, met=float(np.nanmean(cols[n], axis=0)[1]),
                         d=d_pt, d_lo=d_lo, d_hi=d_hi, fam=fams[n]))
    rows.sort(key=lambda r: r["eff"])

    print(f"\nESM-2-8M · 500M prior (RETIRED) · {CELL} · alpha=5 · corrected arm · "
          f"n={len(shared)} paired")
    print(f"{'rule':<24}{'efficacy':>9}{'  95% CI':>20}{'  vs random':>13}"
          f"{'  95% CI':>20}{args.metric:>8}")
    for r in reversed(rows):
        s = "*" if (r["d_lo"] > 0 or r["d_hi"] < 0) else " "
        print(f"{r['name']:<24}{r['eff']:>+9.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]"
              f"{r['d']:>+13.3f}  [{r['d_lo']:+.3f}, {r['d_hi']:+.3f}]{s}{r['met']:>7.1f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.apply_style()
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    ref_eff = float(np.nanmean(cols[ref], axis=0)[0])
    ax.axvline(ref_eff, color=style.BASELINE, lw=1.2, ls="--", zorder=1)
    ax.annotate("random (uniform draw)", xy=(ref_eff, -0.62), xytext=(5, 0),
                textcoords="offset points", fontsize=8.5, color=style.SECONDARY,
                va="center", ha="left", annotation_clip=False)
    for y, r in enumerate(rows):
        c, marker = FAMILY_STYLE[r["fam"]][0], FAMILY_STYLE[r["fam"]][1]
        beats = r["d_lo"] > 0 or r["d_hi"] < 0
        ax.plot([r["lo"], r["hi"]], [y, y], color=c, lw=2, solid_capstyle="round", zorder=3)
        ax.plot([r["eff"]], [y], marker, ms=8, color=c if beats else style.SURFACE,
                mec=c, mew=2, zorder=4)
        ax.text(1.02, y, f"{r['met']:.1f}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=9, color=style.SECONDARY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["name"] for r in rows], fontsize=9.5)
    ax.set_ylim(-1.0, len(rows) + 0.25)
    ax.set_xlabel(r"steering-attributable $\Delta$GRAVY   "
                  r"(per-protein, vs own $\alpha$=0)", fontsize=9.5)
    ax.text(1.02, len(rows) - 0.25, {"plddt": "pLDDT", "ptm": "pTM"}[args.metric],
            transform=ax.get_yaxis_transform(), fontsize=8.5, color=style.MUTED,
            ha="left", va="center")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=style.GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Property gain per selection rule  ·  ESM-2-8M, 500M prior, "
                 rf"{CELL}, $\alpha$=5  ·  corrected arm, n={len(shared)} paired",
                 fontsize=11, color=style.INK, pad=20)
    fig.text(0.5, -0.035,
             "Filled marker: the rule's gap to `random` excludes zero. Bars are the "
             "rule's own 95% CI.\nRight column is absolute "
             f"{args.metric} (verification, not the ranked axis). The 500M prior is "
             "retired — read the shape, not the levels.",
             ha="center", fontsize=8.5, color=style.MUTED)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor=style.SURFACE)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
