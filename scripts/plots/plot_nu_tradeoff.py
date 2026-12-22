#!/usr/bin/env python
"""Does blending density into the `gain` selector buy foldability, or only trade it?

`--mask-selection gain` ranks a site by what the edit buys on the property; `--selection-nu`
adds `nu * z(density)` to that score, so nu walks a one-parameter family from pure gain
(nu=0) to pure off-manifold ranking (nu -> inf). Both endpoints already exist as their own
rules, which is what makes the family testable rather than just another knob: the question
is not "is some nu good" but "is any nu BETTER THAN THE LINE BETWEEN THE TWO ENDS".

That is the whole figure. Each arm is one point in (property change, foldability); the two
endpoints are joined by a straight chord, and a nu that merely interpolates lands ON the
chord while a nu that genuinely buys foldability more cheaply than it costs property lands
ABOVE it. "Balanced" and "better" look identical in a table of means and are opposite
verdicts; only the chord separates them.

Three choices the reader has to know about:

  - Efficacy is per-arm steering-attributable and DIRECTION-SIGNED: each alpha=5 row is
    differenced against the same arm's own alpha=0 row on the same init protein (CLAUDE.md
    finding 1 -- the correction moves GRAVY by +1.15 on its own, so a raw delta is mostly
    operator drift), and the down direction is sign-flipped so both directions count
    success positively. Pooling them unsigned makes up and down cancel, which already
    produced one wrong "no difference" reading in this project.
  - Foldability is the ABSOLUTE pLDDT/pTM of the steered output, not a difference. The
    question the chord asks is "at this much property change, how well does the output
    fold", so the level is the quantity of interest. It is NOT a filter: degenerate rows
    leave via the shared composition gate, never via a pLDDT cut (CLAUDE.md finding 4).
  - Intervals come from a bootstrap over the held-out init proteins resampled COHERENTLY
    -- one resample of the init ids is applied to every arm at once -- so the
    above-the-chord quantity is paired on proteins and the large protein-to-protein
    variance cancels out of it instead of being counted twice in it.

The gate is `glp_plm.eval.steering_properties.is_degenerate_row` and nowhere else.

Usage:
    python scripts/plots/plot_nu_tradeoff.py
    python scripts/plots/plot_nu_tradeoff.py --out docs/figures/nu_tradeoff.png --boot 5000
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from glp_plm.eval.steering_properties import is_degenerate_row  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

RUNS = "runs/uniref50_500m_4096_d24_steering"
CELL = "r8_t4_n20"

# The nu family, in order along the axis. off_manifold is the nu -> inf endpoint and is
# drawn as the terminal point of the SAME path, not as a separate rule, because that is
# what it is: ranking by density alone.
NU_PATH = [
    (r"$\nu$=0", 0.0, f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}"),
    (r"$\nu$=0.25", 0.25, f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_nu025"),
    (r"$\nu$=0.5", 0.5, f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_nu05"),
    (r"$\nu$=1", 1.0, f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_nu1"),
    (r"$\nu$=2", 2.0, f"{RUNS}/steering_diffmean_hydro_hre_gain_gravy_{CELL}_nu2"),
    (r"$\nu\to\infty$", np.inf, f"{RUNS}/steering_diffmean_hydro_hre_off_manifold_gravy_{CELL}"),
]

# The rules that are not on the nu axis at all, as reference marks. Colors follow
# style.PALETTE's validated adjacency path (orange_dark -> purple_light -> purple_dark,
# 15.9 / 16.8 dE), NOT the dark-orange/dark-purple pairing style.py flags as failing.
REFERENCE = [
    ("relatedness", f"{RUNS}/steering_diffmean_hydro_hre_relatedness_gravy_{CELL}",
     style.PURPLE_LIGHT, "s"),
    ("random", f"{RUNS}/steering_diffmean_hydro_hre_random_gravy_{CELL}",
     style.PURPLE_DARK, "D"),
]

PATH_COLOR = style.ORANGE_DARK

# Hand-placed labels (dx, dy, ha). The nu path is NOT monotone in y -- that is the
# figure's actual finding -- so it doubles back and auto-placement collides.
LABEL_OFFSET = {
    r"$\nu$=0": (10, -4, "left"),
    r"$\nu$=0.25": (0, 12, "center"),
    r"$\nu$=0.5": (0, -19, "center"),
    r"$\nu$=1": (0, 12, "center"),
    r"$\nu$=2": (-10, -4, "right"),
    r"$\nu\to\infty$": (6, 10, "left"),
}


def load(run_dir: str) -> pd.DataFrame | None:
    """Clean, GLP-corrected rows of one run, with folding joined on sample_id."""
    csv = f"{run_dir}/expB_diffmean_gravy.csv"
    if not os.path.exists(csv):
        return None
    d = pd.read_csv(csv)
    fold = f"{run_dir}/fold_confidence.csv"
    if os.path.exists(fold):
        f = pd.read_csv(fold)[["sample_id", "plddt", "ptm"]]
        d = (d.drop(columns=["plddt", "ptm"])
              .merge(f.rename(columns={"plddt": "_pl", "ptm": "_pt"}), on="sample_id",
                     how="left")
              .rename(columns={"_pl": "plddt", "_pt": "ptm"}))
    d = d[~d.apply(is_degenerate_row, axis=1)]
    return d[d["corrected"]]


def per_init(d: pd.DataFrame, alpha: float = 5.0) -> pd.DataFrame:
    """One row per (direction, init): signed attributable efficacy + absolute pLDDT/pTM.

    `alpha` selects WHICH steered row is read; the alpha=0 row it is differenced against is
    fixed, because that is the arm's own anchor at every dose. The default 5.0 reproduces
    every figure and verdict that predates the argument byte-for-byte. It is a parameter
    because §51 measured the correction's foldability effect CHANGING SIGN with alpha, and
    rule 2 forbids pooling over it -- so an alpha=5 verdict is an alpha=5 verdict, and
    whether it holds at Huang et al.'s own default of 1.0 is a separate question with the
    data already on disk (§83 step 0).
    """
    out = []
    for direction, sign in (("up", 1.0), ("down", -1.0)):
        s = d[d["direction"] == direction]
        a5 = s[s["alpha"] == alpha].set_index("init_sequence_id")
        a0 = s[s["alpha"] == 0.0].set_index("init_sequence_id")
        for init in a5.index.intersection(a0.index):
            out.append({
                "init": f"{direction}:{init}",
                "eff": sign * (a5.loc[init, "delta_gravy"] - a0.loc[init, "delta_gravy"]),
                "plddt": a5.loc[init, "plddt"],
                "ptm": a5.loc[init, "ptm"],
            })
    return pd.DataFrame(out).set_index("init")


def bootstrap(arms: dict[str, pd.DataFrame], metric: str, n_boot: int, seed: int):
    """Coherent bootstrap over the init proteins shared by every arm.

    Returns (means, draws) where draws[name] is (n_boot, 2) of [efficacy, metric] so that
    any contrast between arms -- including the distance from the chord, which involves
    three arms at once -- can be read off the SAME resamples and stays paired.
    """
    shared = None
    for d in arms.values():
        shared = d.index if shared is None else shared.intersection(d.index)
    shared = np.array(sorted(shared))
    rng = np.random.default_rng(seed)

    cols = {n: arms[n].loc[shared, ["eff", metric]].to_numpy(float) for n in arms}
    means = {n: np.nanmean(v, axis=0) for n, v in cols.items()}
    draws = {n: np.empty((n_boot, 2)) for n in arms}
    for b in range(n_boot):
        idx = rng.integers(0, len(shared), len(shared))
        for n, v in cols.items():
            draws[n][b] = np.nanmean(v[idx], axis=0)
    return shared, means, draws


def chord_gap(draws: dict, means: dict, lo_name: str, hi_name: str,
              name: str) -> tuple[np.ndarray, float]:
    """Per-resample signed distance of `name` ABOVE the straight line lo->hi.

    Positive means the blend reaches a better metric than linear interpolation between the
    two endpoints would at that same efficacy -- the reading that distinguishes a real
    operating point from a compromise.

    The position along the chord is held FIXED at its point estimate instead of being
    resampled with everything else, and that is not a convenience. The chord's slope
    carries the endpoint efficacy span in a DENOMINATOR, and that span is itself only
    +0.097 with a paired interval straddling zero: resampling it puts near-zero values
    under the division, the implied slope explodes, and the interval blows out to
    [-2.7, +13.4] for a +1.9 effect -- an artefact of the ratio, not a statement about the
    blend. Holding the fraction fixed therefore quotes uncertainty in the METRIC at a
    fixed position along the trade-off, and it understates the x-direction uncertainty by
    construction. `span_flip` is the companion diagnostic: the share of resamples in which
    the two endpoints' efficacy ordering reverses outright. When it is large the chord has
    no well-determined direction and NO version of this test means anything -- read the
    paired dominance tests instead, which need no chord.
    """
    e0, m0 = means[lo_name][0], draws[lo_name][:, 1]
    e1, m1 = means[hi_name][0], draws[hi_name][:, 1]
    frac = (e0 - means[name][0]) / (e0 - e1)
    span_flip = float(np.mean((draws[lo_name][:, 0] - draws[hi_name][:, 0]) <= 0))
    return draws[name][:, 1] - (m0 + frac * (m1 - m0)), span_flip


def ci(x: np.ndarray, q=(2.5, 97.5)) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, q)) if len(x) else (np.nan, np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/nu_tradeoff.png")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    arms: dict[str, pd.DataFrame] = {}
    for label, _, run_dir in NU_PATH:
        d = load(run_dir)
        if d is None:
            print(f"[nu] MISSING {label}: {run_dir}")
            continue
        arms[label] = per_init(d)
    for label, run_dir, _, _ in REFERENCE:
        d = load(run_dir)
        if d is None:
            print(f"[nu] MISSING {label}: {run_dir}")
            continue
        arms[label] = per_init(d)

    path_labels = [lbl for lbl, _, _ in NU_PATH if lbl in arms]
    lo, hi = path_labels[0], path_labels[-1]

    style.apply_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, metric, ylab in ((axes[0], "plddt", "pLDDT of steered output"),
                             (axes[1], "ptm", "pTM of steered output")):
        shared, means, draws = bootstrap(arms, metric, args.boot, args.seed)

        # The chord first, so every mark sits on top of it.
        (x0, y0), (x1, y1) = means[lo], means[hi]
        ax.plot([x0, x1], [y0, y1], color=style.BASELINE, lw=1.2, ls="--", zorder=1)

        xs = [means[l][0] for l in path_labels]
        ys = [means[l][1] for l in path_labels]
        ax.plot(xs, ys, color=PATH_COLOR, lw=2.0, zorder=3,
                solid_capstyle="round", label=r"gain + $\nu\cdot$density")

        for lbl in path_labels:
            mx, my = means[lbl]
            ex, ey = ci(draws[lbl][:, 0]), ci(draws[lbl][:, 1])
            ax.plot([ex[0], ex[1]], [my, my], color=PATH_COLOR, lw=1.0, alpha=0.45, zorder=2)
            ax.plot([mx, mx], [ey[0], ey[1]], color=PATH_COLOR, lw=1.0, alpha=0.45, zorder=2)
            # The nu -> inf end is off_manifold, an existing rule: hollow, to say that the
            # path terminates in something already published rather than in a new point.
            term = lbl == hi
            ax.scatter([mx], [my], s=72, zorder=5, marker="o",
                       facecolor=style.SURFACE if term else PATH_COLOR,
                       edgecolor=PATH_COLOR, linewidth=1.8,
                       label="= off_manifold" if term else None)
            # The path doubles back in y, so the labels have to be placed by hand or they
            # collide; LABEL_OFFSET is keyed by name, never by plot order.
            dx, dy, ha = LABEL_OFFSET.get(lbl, (0, 11, "center"))
            ax.annotate(lbl, (mx, my), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, color=style.SECONDARY, fontsize=9)

        for lbl, _, col, marker in REFERENCE:
            if lbl not in arms:
                continue
            mx, my = means[lbl]
            ex, ey = ci(draws[lbl][:, 0]), ci(draws[lbl][:, 1])
            ax.plot([ex[0], ex[1]], [my, my], color=col, lw=1.0, alpha=0.45, zorder=2)
            ax.plot([mx, mx], [ey[0], ey[1]], color=col, lw=1.0, alpha=0.45, zorder=2)
            ax.scatter([mx], [my], s=66, color=col, marker=marker, zorder=5,
                       edgecolor=style.SURFACE, linewidth=1.2, label=lbl)
            ax.annotate(lbl, (mx, my), xytext=(0, -16), textcoords="offset points",
                        ha="center", color=col, fontsize=9)

        ax.set_xlabel("steering-attributable $\\Delta$GRAVY toward target")
        ax.set_ylabel(ylab)
        ax.set_title(f"{ylab.split()[0]} vs property change  (R=8 $\\times$ T=4, $\\alpha$=5, "
                     f"corrected, n={len(shared)})",
                     color=style.SECONDARY, fontsize=10, fontweight="normal")
        ax.legend(loc="lower left", labelspacing=0.35)

        print(f"\n=== {metric}: n={len(shared)} paired inits, {args.boot} coherent resamples")
        for lbl in path_labels + [l for l, _, _, _ in REFERENCE if l in arms]:
            mx, my = means[lbl]
            print(f"  {lbl:24s} eff={mx:+.4f} {ci(draws[lbl][:, 0])[0]:+.4f}..{ci(draws[lbl][:, 0])[1]:+.4f}"
                  f"   {metric}={my:7.3f} {ci(draws[lbl][:, 1])[0]:7.3f}..{ci(draws[lbl][:, 1])[1]:7.3f}")
        print(f"  --- above the {lo} -> {hi} chord, at fixed position along it"
              f" (positive = better than interpolation):")
        for lbl in path_labels[1:-1]:
            g, flip = chord_gap(draws, means, lo, hi, lbl)
            g = g[np.isfinite(g)]
            if not len(g):
                print(f"  {lbl:24s} not folded yet")
                continue
            c = ci(g)
            star = "  *" if (c[0] > 0 or c[1] < 0) else ""
            print(f"  {lbl:24s} {np.mean(g):+7.3f}  95% CI [{c[0]:+.3f}, {c[1]:+.3f}]"
                  f"  P(above)={np.mean(g > 0):.3f}{star}"
                  f"   [endpoint-span flips in {flip:.0%} of resamples]")

        # No chord, no ratio: the preregistered reading. A rule WINS only by being no worse
        # on either axis than each endpoint, so both differences are reported paired on the
        # same proteins and the verdict is the weaker of the two.
        print(f"  --- paired dominance (arm minus comparator, same proteins):")
        for lbl in path_labels[1:-1] + [l for l, _, _, _ in REFERENCE if l in arms]:
            for comp in (lo, hi):
                if lbl == comp:
                    continue
                de = draws[lbl][:, 0] - draws[comp][:, 0]
                dm = draws[lbl][:, 1] - draws[comp][:, 1]
                if not np.isfinite(dm).any():
                    continue
                ce, cm = ci(de), ci(dm[np.isfinite(dm)])
                print(f"  {lbl:18s} vs {comp:16s} eff {np.mean(de):+.4f} "
                      f"[{ce[0]:+.4f},{ce[1]:+.4f}]   {metric} {np.nanmean(dm):+7.3f} "
                      f"[{cm[0]:+.3f},{cm[1]:+.3f}]")

    out = style.save_fig(fig, args.out)
    print(f"\n[nu] wrote {out}")


if __name__ == "__main__":
    main()
