#!/usr/bin/env python
"""Property change against foldability, as a path over the alpha grid, one path per arm.

The 2x2 table (`adhoc_gps0_transfer.py`) reports each cell at the top alpha only, which
collapses the thing the two axes are for: whether an arm buys property change by spending
foldability, and at what rate. This draws the path instead -- one point per alpha, joined
in alpha order -- so the trade-off is read as a curve rather than inferred from two
endpoints.

Arms drawn (the GPS-0 decomposition, §38.4/§46):
  random + naive            the Huang-style default, the baseline both halves are measured against
  off_manifold + naive      the density site rule alone, no correction
  off_manifold + corrected  GPS-0
  random + corrected        the correction alone -- included because it is the BEST-folding
                            cell at 650M (§56), so leaving it out would hide the cell that
                            beat GPS-0 on that host

What the axes are:
  x  steering-attributable property change: each row differenced against ITS OWN arm's
     alpha=0 row on the same init protein, then direction-signed (CLAUDE.md finding 1 --
     the correction moves GRAVY +1.15 on its own, so a raw corrected-minus-naive gap is
     not a steering effect). alpha=0 therefore sits at x=0 BY CONSTRUCTION, for every
     arm: it is the origin of each path, not a measurement.
  y  mean pLDDT (or pTM) of the clean rows at that alpha. ABSOLUTE, at matched alpha --
     not matched efficacy. Two arms at the same x are comparable on y; two arms read at
     their own top alpha are not (§38.4 is a matched-efficacy result and needs the budget
     grid, which one cell cannot build).

Rows are gated by the shared degeneracy gate via `load_prop`, never a local copy
(CLAUDE.md "one definition per thing"). pLDDT is an OUTCOME here and is never used to
select rows -- a pLDDT cut keeps 87% of degenerate sequences and 12% of clean ones
(finding 4).

Intervals: a coherent bootstrap over the init proteins shared by every arm at every alpha
-- one resample of the init ids applied to all arms at once -- so the protein-to-protein
variance cancels out of an arm-minus-arm comparison instead of being counted twice. The
error bars shown are per-point (marginal) and so are WIDER than the paired differences
printed to stdout; read the printed contrasts, not the bar overlap, for significance.

Usage:
    # the 1B-activation 650M checkpoint
    python scripts/plots/plot_gps0_tradeoff.py \
      --runs-root runs/esm650m_1b_stream_d24_steer --name-tag _650m1b \
      --out docs/figures/gps0_tradeoff_650m1b.png
    # the 100M-activation one (§56), for the side-by-side
    python scripts/plots/plot_gps0_tradeoff.py \
      --runs-root runs/esm650m_100m_4096_d24_steer --name-tag _650m \
      --out docs/figures/gps0_tradeoff_650m.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402

from glp_plm.eval.steering_properties import load_prop  # noqa: E402  (shared gate + fold join)
from plot_nu_tradeoff import ci  # noqa: E402

from glp_plm.experiments import style  # noqa: E402

# (label, rule, corrected). Order fixes the colour slots and the legend order.
ARMS = [
    ("naive + random  (Huang-style default)", "random", False),
    ("naive + off-manifold", "off_manifold", False),
    ("corrected + off-manifold  (GPS-0)", "off_manifold", True),
    ("corrected + random", "random", True),
]


def per_init_at(d: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Per (direction, init) attributable property change at `alpha`, plus pLDDT/pTM.

    Generalises `adhoc_property_axis_hre.per_init_prop`, which hardcodes the top alpha.
    The differencing rule is identical: subtract that arm's OWN alpha=0 row for the same
    init and direction, then sign by direction so up and down pool into one effect.
    """
    out = []
    for direction, sign in (("up", 1.0), ("down", -1.0)):
        s = d[d["direction"] == direction]
        at = s[s["alpha"] == alpha].set_index("init_sequence_id")
        a0 = s[s["alpha"] == 0.0].set_index("init_sequence_id")
        for init in at.index.intersection(a0.index):
            out.append({"init": f"{direction}:{init}",
                        "eff": sign * (at.loc[init, "delta_prop"]
                                       - a0.loc[init, "delta_prop"]),
                        "plddt": at.loc[init, "plddt"],
                        "ptm": at.loc[init, "ptm"]})
    if not out:
        return pd.DataFrame(columns=["eff", "plddt", "ptm"]).set_index(
            pd.Index([], name="init"))
    return pd.DataFrame(out).set_index("init")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--cell", default="r8_t4_n20")
    ap.add_argument("--name-tag", default="")
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--infix", default="hydro", help="run-dir property leaf (gravy -> hydro)")
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/gps0_tradeoff.png")
    args = ap.parse_args()

    # --- load every (arm, alpha) cell -------------------------------------------------
    raw: dict[str, pd.DataFrame] = {}
    alphas: list[float] = []
    for label, rule, corrected in ARMS:
        run = (f"{args.runs_root}/steering_diffmean_{args.infix}_hre_{rule}_"
               f"{args.property}_{args.cell}{args.name_tag}")
        d = load_prop(run, args.property, corrected)
        if d is None:
            sys.exit(f"missing run (generation not finished?): {run}")
        if d["plddt"].isna().all():
            sys.exit(f"no folding joined for {run} -- run submit_fold_many.sh on it first")
        raw[label] = d
        alphas = sorted(set(alphas) | set(float(a) for a in d["alpha"].unique()))

    per: dict[tuple[str, float], pd.DataFrame] = {}
    for label, _, _ in ARMS:
        for a in alphas:
            per[(label, a)] = per_init_at(raw[label], a)

    # Inits present in EVERY arm at EVERY alpha, so one resample serves the whole figure.
    shared = None
    for key, p in per.items():
        shared = p.index if shared is None else shared.intersection(p.index)
    shared = np.array(sorted(shared))
    if len(shared) < 5:
        sys.exit(f"only {len(shared)} init proteins shared by all arms/alphas -- too few")

    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(shared), size=(args.boot, len(shared)))

    def resample(key) -> np.ndarray:
        """(n_boot, 2) of [efficacy, metric] under the SHARED init resamples."""
        p = per[key].loc[shared]
        eff = p["eff"].to_numpy(float)
        met = p[args.metric].to_numpy(float)
        return np.stack([eff[draws].mean(axis=1), np.nanmean(met[draws], axis=1)], axis=1)

    boot = {k: resample(k) for k in per}
    mean = {k: (per[k].loc[shared, "eff"].mean(),
                np.nanmean(per[k].loc[shared, args.metric].to_numpy(float))) for k in per}

    # --- stdout: the numbers the figure cannot carry ---------------------------------
    print(f"=== {args.property}, cell {args.cell}{args.name_tag}, root {args.runs_root}")
    print(f"    {len(shared)} init proteins shared by all {len(ARMS)} arms x "
          f"{len(alphas)} alphas, {args.boot} coherent resamples, degenerate rows gated")
    print(f"\n{'arm':>38} {'alpha':>6} {'efficacy':>9} {args.metric:>8}")
    for label, _, _ in ARMS:
        for a in alphas:
            e, m = mean[(label, a)]
            print(f"{label:>38} {a:>6g} {e:+9.3f} {m:8.2f}")

    top = max(alphas)
    base = ARMS[0][0]
    print(f"\npaired contrasts at alpha={top:g} against '{base}' "
          f"(95% CI from the shared resamples):")
    for label, _, _ in ARMS[1:]:
        for axis, col in (("efficacy", 0), (args.metric, 1)):
            d = boot[(label, top)][:, col] - boot[(base, top)][:, col]
            lo, hi = ci(d)
            print(f"  {label:>38} {axis:>8} {np.median(d):+8.3f} [{lo:+.3f}, {hi:+.3f}]"
                  f"{' *' if (lo > 0 or hi < 0) else ''}")

    # --- figure ----------------------------------------------------------------------
    style.apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    for i, (label, _, _) in enumerate(ARMS):
        c = style.color(i)
        xs = [mean[(label, a)][0] for a in alphas]
        ys = [mean[(label, a)][1] for a in alphas]
        # errorbar wants distances from the point, not absolute bounds.
        xlo = [mean[(label, a)][0] - ci(boot[(label, a)][:, 0])[0] for a in alphas]
        xhi = [ci(boot[(label, a)][:, 0])[1] - mean[(label, a)][0] for a in alphas]
        ylo = [mean[(label, a)][1] - ci(boot[(label, a)][:, 1])[0] for a in alphas]
        yhi = [ci(boot[(label, a)][:, 1])[1] - mean[(label, a)][1] for a in alphas]
        ax.errorbar(xs, ys, xerr=[xlo, xhi], yerr=[ylo, yhi], fmt="none",
                    ecolor=c, elinewidth=1.0, alpha=0.45, capsize=0, zorder=2)
        ax.plot(xs, ys, "-o", color=c, lw=1.8, ms=7, mfc=c, mec=style.SURFACE,
                mew=1.2, label=label, zorder=3)
        for a, x, y in zip(alphas, xs, ys):
            ax.annotate(rf"$\alpha$={a:g}", (x, y), xytext=(6, 5),
                        textcoords="offset points", fontsize=8, color=c)

    ax.axvline(0.0, color=style.MUTED, lw=0.8, ls=":", zorder=1)
    ax.set_xlabel(f"steering-attributable {args.property} change "
                  "(differenced per init against the same arm's $\\alpha$=0)")
    ax.set_ylabel(f"mean {args.metric} of clean rows  (at matched $\\alpha$)")
    ax.annotate("up and to the left = more property change at better foldability",
                xy=(0.02, 0.03), xycoords="axes fraction", fontsize=8,
                color=style.MUTED, style="italic")
    ax.legend(loc="best", fontsize=9, frameon=False)

    out = style.save_fig(fig, args.out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
