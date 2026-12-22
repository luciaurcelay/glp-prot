#!/usr/bin/env python
"""Property gain per site-selection rule, at ONE prior and ONE budget, on both hosts.

What this answers. `plot_selector_forest.py` ranks fifteen rules by how far they sit above
the foldability~efficacy trade-off line -- a FOLDABILITY verdict, and its docstring says it
deliberately does not rank by efficacy. This is the companion on the other axis: the
property gain itself, per rule, per arm. There is no "residual above a line" analogue for
property, so this plots the LEVEL.

The cell, and why it is this one. R8xT4 (Huang et al.'s own thermostability budget), gravy,
the 1B prior, alphas 0..5, both arms, both directions, 20 held-out starts. It is the only
cell on this branch where the SAME rules exist at BOTH hosts under the SAME prior, so it is
the only place a host comparison is not confounded. Three rules exist there and no more:

    random        -- uniform draw. With the naive arm this IS Huang et al.'s AS.
    relatedness   -- their Eq. 4, the T lowest signed cosine (§70 confirms our port is
                     not inverted). With the naive arm this IS their ASPO.
    off_manifold  -- the GLP's own density. With the corrected arm this is GPS-0.

The fifteen-rule families (`gain` nu, composite lambda, GPS-2/R/I/L) exist ONLY at 8M under
the retired 500M prior, so they cannot appear here. That is a coverage fact, not an
omission: a figure that mixed them in would be comparing across priors.

The estimand, and the trap it avoids. Each alpha row is differenced against the SAME arm's
own alpha=0 row on the SAME init protein -- steering-attributable efficacy (§13 finding 1:
the correction moves GRAVY by itself, so a raw delta is mostly operator drift) -- and the
down direction is sign-flipped so both directions count success positively.

Rows are then plotted as ABSOLUTE levels against ONE shared zero. They are deliberately NOT
each differenced against their own arm's `random`: that puts two different zeros on one
vertical line, and doing exactly that to this cell already produced a reader concluding the
naive arm out-steers the corrected one. It does not; its control is simply worse.

Foldability is printed per row as absolute pLDDT -- verification, per the preamble to §84's
estimand, never the ranked axis, and never a filter (CLAUDE.md finding 4: degenerate rows
leave via the shared composition gate alone). Quote `--ungated` alongside; they agree here
to ~0.01 efficacy.

Usage:
    python scripts/plots/plot_property_forest_1b.py
    python scripts/plots/plot_property_forest_1b.py --ungated --alpha 3 --out /tmp/f.png
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import _bootstrap  # noqa: F401,E402
from glp_plm.eval.steering_properties import is_degenerate_row  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

HOSTS = {"ESM-2-8M": "esm8m_1b_stream_d24_steer",
         "ESM-2-650M": "esm650m_1b_stream_d24_steer"}
RULES = ["random", "relatedness", "off_manifold"]
CELL = "r8_t4_n20"

# bottom-to-top; the two Huang configurations and GPS-0 carry their published names.
ROWS = [
    ("corrected", "off_manifold", "GPS-0"),
    ("corrected", "relatedness", None),
    ("corrected", "random", None),
    ("naive", "off_manifold", None),
    ("naive", "relatedness", "ASPO"),
    ("naive", "random", "AS"),
]


def load(host_dir: str, rule: str, gated: bool) -> pd.DataFrame:
    runs_root = os.environ.get("GLP_RUNS_ROOT", "runs")
    hits = glob.glob(f"{runs_root}/{host_dir}/*hre_{rule}_gravy_{CELL}_*a7"
                     "/expB_diffmean_gravy.csv")
    if len(hits) != 1:
        raise SystemExit(f"[prop-forest] expected 1 cell for {host_dir}/{rule}, got {hits}")
    run = os.path.dirname(hits[0])
    d = pd.read_csv(hits[0])
    fold = f"{run}/fold_confidence.csv"
    if os.path.exists(fold):
        f = pd.read_csv(fold)[["sample_id", "plddt", "ptm"]]
        d = (d.drop(columns=["plddt", "ptm"])
              .merge(f.rename(columns={"plddt": "_pl", "ptm": "_pt"}),
                     on="sample_id", how="left")
              .rename(columns={"_pl": "plddt", "_pt": "ptm"}))
    return d[~d.apply(is_degenerate_row, axis=1)] if gated else d


def per_init(d: pd.DataFrame, corrected: bool, alpha: float) -> pd.DataFrame:
    s = d[d["corrected"] == corrected]
    out = []
    for direction, sign in (("up", 1.0), ("down", -1.0)):
        t = s[s["direction"] == direction]
        a = t[t["alpha"] == alpha].set_index("init_sequence_id")
        z = t[t["alpha"] == 0.0].set_index("init_sequence_id")
        for i in a.index.intersection(z.index):
            out.append({"init": f"{direction}:{i}",
                        "eff": sign * (a.loc[i, "delta_gravy"] - z.loc[i, "delta_gravy"]),
                        "plddt": a.loc[i, "plddt"], "ptm": a.loc[i, "ptm"]})
    return pd.DataFrame(out).set_index("init")


def ci(x: np.ndarray, q=(2.5, 97.5)) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, q)) if len(x) else (np.nan, np.nan)


def measure(host_dir: str, alpha: float, gated: bool, n_boot: int, seed: int):
    """Per-configuration means + CIs, from ONE coherent resample of the shared inits."""
    arms = {}
    for rule in RULES:
        d = load(host_dir, rule, gated)
        for arm in ("naive", "corrected"):
            arms[f"{arm}+{rule}"] = per_init(d, arm == "corrected", alpha)
    shared = None
    for v in arms.values():
        shared = v.index if shared is None else shared.intersection(v.index)
    shared = np.array(sorted(shared))
    cols = {k: v.loc[shared, ["eff", "plddt", "ptm"]].to_numpy(float) for k, v in arms.items()}
    rng = np.random.default_rng(seed)
    draws = {k: np.empty((n_boot, 3)) for k in arms}
    for b in range(n_boot):
        idx = rng.integers(0, len(shared), len(shared))
        for k, v in cols.items():
            draws[k][b] = np.nanmean(v[idx], axis=0)
    res = {}
    for k in arms:
        m = np.nanmean(cols[k], axis=0)
        lo, hi = ci(draws[k][:, 0])
        res[k] = dict(eff=m[0], eff_lo=lo, eff_hi=hi, plddt=m[1], ptm=m[2])

    def contrast(a: str, b: str, j: int = 0):
        pt = np.nanmean(cols[a], axis=0)[j] - np.nanmean(cols[b], axis=0)[j]
        return (pt, *ci(draws[a][:, j] - draws[b][:, j]))

    res["_contrasts"] = {
        "ASPO - AS": contrast("naive+relatedness", "naive+random"),
        "GPS-0 - AS": contrast("corrected+off_manifold", "naive+random"),
        "GPS-0 - ASPO": contrast("corrected+off_manifold", "naive+relatedness"),
        "GPS-0 - corrected+random": contrast("corrected+off_manifold", "corrected+random"),
        "corrected+random - AS": contrast("corrected+random", "naive+random"),
    }
    res["_n"] = len(shared)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/property_forest_1b.png")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--ungated", action="store_true",
                    help="skip the shared composition gate; quote alongside, never instead")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    gated = not args.ungated

    data = {h: measure(d, args.alpha, gated, args.boot, args.seed) for h, d in HOSTS.items()}

    for host, res in data.items():
        print(f"\n--- {host}  alpha={args.alpha}  "
              f"{'gated' if gated else 'UNGATED'}  n={res['_n']} paired ---")
        print(f"{'configuration':<26}{'efficacy':>9}{'  95% CI':>20}{'pLDDT':>8}{'pTM':>7}")
        for arm, rule, tag in reversed(ROWS):
            r = res[f"{arm}+{rule}"]
            sig = "*" if (r["eff_lo"] > 0 or r["eff_hi"] < 0) else " "
            name = f"{arm}+{rule}" + (f" ({tag})" if tag else "")
            print(f"{name:<26}{r['eff']:>+9.3f}  [{r['eff_lo']:+.3f}, "
                  f"{r['eff_hi']:+.3f}]{sig}{r['plddt']:>7.1f}{r['ptm']:>7.3f}")
        print("  paired contrasts on efficacy:")
        for k, v in res["_contrasts"].items():
            sig = "*" if (v[1] > 0 or v[2] < 0) else " "
            print(f"    {k:<26}{v[0]:>+8.3f}  [{v[1]:+.3f}, {v[2]:+.3f}]{sig}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), sharex=True)
    for ax, (host, res) in zip(axes, data.items()):
        ax.axvline(0, color=style.BASELINE, lw=1, zorder=1)
        ax.axhspan(2.5, 5.5, color=style.GRID, alpha=0.45, lw=0, zorder=0)
        for y, (arm, rule, tag) in enumerate(ROWS):
            r = res[f"{arm}+{rule}"]
            c = style.steering_arm_color(arm == "corrected")
            sig = r["eff_lo"] > 0 or r["eff_hi"] < 0
            ax.plot([r["eff_lo"], r["eff_hi"]], [y, y], color=c, lw=2,
                    solid_capstyle="round", zorder=3)
            ax.plot([r["eff"]], [y], "o", ms=8, color=c if sig else style.SURFACE,
                    mec=c, mew=2, zorder=4)
            ax.text(1.02, y, f"{r['plddt']:.1f}", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=9, color=style.SECONDARY)
        # The arm is named on EVERY row, not carried by colour and a shaded band alone:
        # which rows have the correction is the first thing a reader needs, and a legend
        # makes them look it up.
        ax.set_yticks(range(len(ROWS)))
        ax.set_yticklabels([f"{arm} + {rule}" + (f"  ({tag})" if tag else "")
                            for arm, rule, tag in ROWS], fontsize=9.5)
        for t, (_, _, tag) in zip(ax.get_yticklabels(), ROWS):
            if tag:
                t.set_color(style.INK)
                t.set_fontweight("bold")
        ax.set_ylim(-0.7, len(ROWS) - 0.3)
        ax.set_title(host, fontsize=11, color=style.INK, pad=16)
        ax.text(1.02, 1.015, "pLDDT", transform=ax.transAxes, fontsize=8.5,
                color=style.MUTED, ha="left", va="bottom")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=style.GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel(r"steering-attributable $\Delta$GRAVY   "
                      r"(per-protein, vs own $\alpha$=0)", fontsize=9.5)

    handles = [
        Line2D([], [], color=style.STEERING_ARM_COLORS["naive"], lw=2, marker="o", ms=8,
               mec=style.STEERING_ARM_COLORS["naive"], mew=2,
               label="naive  —  no prior; Huang's AS / ASPO  (shaded band)"),
        Line2D([], [], color=style.STEERING_ARM_COLORS["corrected"], lw=2, marker="o", ms=8,
               mec=style.STEERING_ARM_COLORS["corrected"], mew=2,
               label="corrected  —  with the GLP correction"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.10),
               ncol=2, frameon=False, fontsize=9.5, handletextpad=0.6, columnspacing=2.4)
    n = data["ESM-2-8M"]["_n"]
    fig.suptitle(rf"Property gain per site-selection rule  ·  R8$\times$T4, 1B prior, "
                 rf"$\alpha$={args.alpha:g}, {'gated' if gated else 'ungated'}  ·  "
                 rf"n={n} paired", fontsize=11.5, y=1.0, color=style.INK)
    fig.text(0.5, -0.175,
             r"Filled marker: 95% CI excludes zero. Zero = that arm's own $\alpha$=0 "
             "anchor, so all six rows share one zero.\nRight column is absolute pLDDT of "
             "the steered output (verification, not the ranked axis); between-run SD is "
             "2.31.", ha="center", fontsize=8.5, color=style.MUTED)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor=style.SURFACE)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
