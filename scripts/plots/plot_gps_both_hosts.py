#!/usr/bin/env python
"""GPS against the base method, at both host sizes: property gained, foldability held.

ONE contrast, in every configuration measured: `corrected + random` minus
`naive + random`. That is GPS as §62 would define it -- steer, then correct every masked
position -- against the Huang-style default, with the site-selection axis dropped because
it is null on property everywhere (§38), host-inconsistent (§56, §60.3) and seed-unstable
(§61).

Left panel is the property axis, right panel foldability, same rows, shared ordering, and
the two hosts in separate blocks so "at both sizes" is read off the figure rather than
asserted. Rows are paired on the init proteins each configuration shares; the pooled rows
average the per-init effect across that host's cells and bootstrap over inits, so they are
a summary of the cells present, not an independent replication.

**What the figure does NOT show, and the caption must say.** Every cell is a SINGLE
generation seed. §61 measured two runs of one configuration differing by 5.4 pLDDT on a
derived contrast, so the foldability intervals here are conditional on the seed and the
right reading of the right panel is "no foldability change is detected at this
resolution", never "foldability is preserved". The property panel is not at risk: its
effects are larger than the between-run term §61 observed, and they replicate across the
two runs of that cell (+0.110\\* and +0.170\\*).

Usage:
    python scripts/plots/plot_gps_both_hosts.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402

from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_gps0_tradeoff import per_init_at  # noqa: E402

from glp_plm.experiments import style  # noqa: E402

#: (host block, row label, runs root, cell, name tag)
CONFIGS = [
    ("ESM-2-8M", "GLP-500M · r8×T4",
     "runs/uniref50_500m_4096_d24_steering", "r8_t4_n20", ""),
    ("ESM-2-8M", "GLP-1B · r8×T4",
     "runs/esm8m_1b_stream_d24_steer", "r8_t4_n20_8m1b_a7", ""),
    ("ESM-2-650M", "GLP-100M · r8×T4",
     "runs/esm650m_100m_4096_d24_steer", "r8_t4_n20", "_650m"),
    ("ESM-2-650M", "GLP-1B · r8×T4",
     "runs/esm650m_1b_stream_d24_steer", "r8_t4_n20_650m1b_a7", ""),
    ("ESM-2-650M", "GLP-1B · r10×10%",
     "runs/esm650m_1b_stream_d24_steer", "r10_f10_n20", "_650m1b"),
]
HOST_COLOR = {"ESM-2-8M": style.ORANGE_MID, "ESM-2-650M": style.PURPLE_DARK}


def per_init_delta(root: str, cell: str, tag: str, prop: str, alpha: float):
    """GPS minus base, per init protein: corrected vs naive at matched (random) sites."""
    runs = f"{root}/steering_diffmean_hydro_hre_random_{prop}_{cell}{tag}"
    a = load_prop(runs, prop, True)
    b = load_prop(runs, prop, False)
    if a is None or b is None:
        return None
    pa, pb = per_init_at(a, alpha), per_init_at(b, alpha)
    shared = sorted(set(pa.index) & set(pb.index))
    if len(shared) < 5:
        return None
    return {k: {i: float(pa.loc[i, k] - pb.loc[i, k]) for i in shared}
            for k in ("eff", "plddt")}


#: The two cells that exist TWICE under configurations that agree on every generation
#: field (verified against summary.json). The 8M pair is excluded: its two runs differ on
#: t_start, so they are not the same experiment. Each pair gives one |run A - run B| for
#: the GPS-vs-base contrast, and E[d^2] = 2*Var(run) turns those into a between-run SD.
#: Cell names here are COMPLETE leaves, so the tag argument is empty for both members --
#: passing the host tag as well would build `..._650m_650m` and silently find nothing.
SEED_PAIRS = [
    ("runs/esm650m_100m_4096_d24_steer", "r8_t4_n20_650m", "r8_t4_n20_650m_a7", "", ""),
    ("runs/esm650m_1b_stream_d24_steer", "r8_t4_n20_650m1b", "r8_t4_n20_650m1b_a7",
     "", ""),
]


def measure_seed_sd(prop: str, alpha: float):
    """Between-run SD of the GPS-minus-base contrast, per metric, from the pairs above.

    This is the term every paired bootstrap on this branch omits: the bootstrap resamples
    init proteins WITHIN one run and so conditions on the generation seed (§61). Two
    pairs is a very thin estimate -- quote it as an order of magnitude, not a number --
    and both pairs happen to have the plain run above the a7 run, which with n=2 is
    chance half the time but would mean something systematic if it held up.
    """
    out = {}
    for metric in ("eff", "plddt"):
        ds = []
        for root, cell_a, cell_b, tag_a, tag_b in SEED_PAIRS:
            vals = []
            for cell, tag in ((cell_a, tag_a), (cell_b, tag_b)):
                d = per_init_delta(root, cell, tag, prop, alpha)
                if d is None:
                    vals = []
                    break
                vals.append(float(np.nanmean(list(d[metric].values()))))
            if len(vals) == 2:
                ds.append(abs(vals[0] - vals[1]))
        out[metric] = float(np.sqrt(np.mean(np.square(ds)) / 2)) if ds else 0.0
        out[metric + "_n"] = len(ds)
    return out


def boot(vals: np.ndarray, n_boot: int, seed: int):
    vals = vals[np.isfinite(vals)]
    rng = np.random.default_rng(seed)
    dr = np.array([vals[rng.integers(0, len(vals), len(vals))].mean()
                   for _ in range(n_boot)])
    lo, hi = np.percentile(dr, (2.5, 97.5))
    return float(vals.mean()), float(lo), float(hi), len(vals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--boot", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/figures/gps_both_hosts.png")
    args = ap.parse_args()

    per = {}
    for host, label, root, cell, tag in CONFIGS:
        d = per_init_delta(root, cell, tag, args.property, args.alpha)
        if d is None:
            print(f"  SKIP {host} {label}")
            continue
        per[(host, label)] = d

    rows = []            # (indent label, host, dict-of-metric->array, is_pooled)
    for host in ("ESM-2-8M", "ESM-2-650M"):
        cells = [(h, l) for (h, l) in per if h == host]
        for key in cells:
            rows.append((key[1], host, per[key], False))
        if len(cells) > 1:
            shared = sorted(set.intersection(
                *[set(per[k]["eff"]) for k in cells]))
            pooled = {m: {i: float(np.mean([per[k][m][i] for k in cells]))
                          for i in shared} for m in ("eff", "plddt")}
            rows.append((f"pooled ({len(cells)} cells)", host, pooled, True))

    seed_sd = measure_seed_sd(args.property, args.alpha)
    print(f"between-run SD (from {seed_sd['plddt_n']} replicate pairs): "
          f"property {seed_sd['eff']:.3f}, pLDDT {seed_sd['plddt']:.2f}\n")

    style.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    ys = -np.arange(len(rows), dtype=float)
    # one blank line between the two host blocks
    block_break = next((i for i, r in enumerate(rows) if r[1] == "ESM-2-650M"), None)
    if block_break is not None:
        ys[block_break:] -= 0.8

    printed = []
    for ax, metric, xlabel, title in (
            (axes[0], "eff",
             f"Δ steering-attributable Δ{args.property}  (GPS − base)",
             "(a) property"),
            (axes[1], "plddt", "Δ pLDDT  (GPS − base)", "(b) foldability")):
        ax.axvline(0, color=style.BASELINE, lw=1.2, zorder=1)
        for y, (label, host, d, pooled) in zip(ys, rows):
            m, lo, hi, n = boot(np.array(list(d[metric].values())), args.boot,
                                args.seed)
            # Outer bar: the within-run SE and the between-run SD added in quadrature.
            # Pooled rows average independent RUNS, so their seed term shrinks by sqrt(k).
            k = sum(1 for r in rows if r[1] == host and not r[3]) if pooled else 1
            se_in = (hi - lo) / (2 * 1.96)
            se_tot = float(np.hypot(se_in, seed_sd[metric] / np.sqrt(k)))
            ax.errorbar(m, y, xerr=1.96 * se_tot, color=HOST_COLOR[host],
                        marker="none", capsize=0, lw=4.5, alpha=0.22, zorder=2)
            sig = not (m - 1.96 * se_tot <= 0 <= m + 1.96 * se_tot)
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], color=HOST_COLOR[host],
                        marker="D" if pooled else "o",
                        markersize=10 if pooled else 8, capsize=3,
                        lw=2.0 if pooled else 1.4,
                        markerfacecolor=HOST_COLOR[host] if sig else "none", zorder=3)
            if metric == "eff":
                printed.append((host, label, m, lo, hi, n))
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=11)

    # --- panel (c): effect measured in units of "rerun the experiment" ------------
    # Panels (a)/(b) are in gravy units and pLDDT units and cannot be compared by eye.
    # Dividing each effect by the BETWEEN-RUN SD of that same contrast puts both on one
    # axis and answers the only question that matters once §61 is known: is the effect
    # bigger than the wobble you get from just running it again? |ratio| < 1 means the
    # effect is smaller than a rerun's noise, i.e. not measurable at this sample size.
    axc = axes[2]
    axc.axvspan(-1, 1, color=style.GRID, alpha=0.7, zorder=0)
    axc.axvline(0, color=style.BASELINE, lw=1.2, zorder=1)
    for y, (label, host, d, pooled) in zip(ys, rows):
        k = sum(1 for r in rows if r[1] == host and not r[3]) if pooled else 1
        for metric, off, mk, face in (("eff", +0.17, "o", True),
                                      ("plddt", -0.17, "s", False)):
            sd = seed_sd[metric] / np.sqrt(k)
            if not sd:
                continue
            v = np.array(list(d[metric].values()), dtype=float)
            m = float(np.nanmean(v)) / sd
            axc.plot(m, y + off, marker=mk, markersize=9 if pooled else 7,
                     color=HOST_COLOR[host],
                     markerfacecolor=HOST_COLOR[host] if face else "white", zorder=3)
    axc.plot([], [], marker="o", color=style.MUTED, ls="none", label="property")
    axc.plot([], [], marker="s", color=style.MUTED, ls="none",
             markerfacecolor="white", label="foldability")
    axc.legend(frameon=False, fontsize=8, loc="lower right")
    axc.set_xlabel("effect ÷ between-run SD   (grey band: smaller than a rerun)")
    axc.set_title("(c) is it bigger than re-running?", loc="left", fontsize=11)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=9)
    for y, (label, host, _d, pooled) in zip(ys, rows):
        if pooled:
            axes[0].get_yticklabels()[list(ys).index(y)].set_fontweight("bold")
    for host, yy in (("ESM-2-8M", ys[0]), ("ESM-2-650M", ys[block_break or 0])):
        axes[0].text(-0.30, yy + 0.55, host, transform=axes[0].get_yaxis_transform(),
                     fontsize=10, fontweight="bold", color=HOST_COLOR[host],
                     ha="left", va="center")

    fig.suptitle(
        "GPS (steer + correct every masked position) minus the base method "
        "(naive + random), α=5 raw, gravy, gated, paired on inits.\n"
        "Thin bar: bootstrap over init proteins. Pale wide bar: that PLUS the measured "
        "between-run SD (§61), which is what the thin bar omits. Filled = wide bar "
        "excludes zero.",
        fontsize=9, y=0.995)
    fig.tight_layout(rect=(0.05, 0, 1, 0.93))
    style.save_fig(fig, args.out)
    print(f"wrote {args.out}\n")

    def dz(vals):
        v = np.asarray(vals, float); v = v[np.isfinite(v)]
        return v.mean() / v.std(ddof=1)

    print(f"{'host':<12s} {'cell':<22s} {'Δproperty':>26s} {'ΔpLDDT':>26s} "
          f"{'dz prop':>8s} {'dz fold':>8s}")
    for y, (label, host, d, pooled) in zip(ys, rows):
        e = boot(np.array(list(d["eff"].values())), args.boot, args.seed)
        p = boot(np.array(list(d["plddt"].values())), args.boot, args.seed)
        st = lambda v: "*" if not (v[1] <= 0 <= v[2]) else " "
        print(f"{host:<12s} {label:<22s} "
              f"{e[0]:>+8.3f} [{e[1]:+6.3f},{e[2]:+6.3f}]{st(e)} "
              f"{p[0]:>+8.2f} [{p[1]:+6.2f},{p[2]:+6.2f}]{st(p)} "
              f"{dz(list(d['eff'].values())):>+8.2f} "
              f"{dz(list(d['plddt'].values())):>+8.2f}")


if __name__ == "__main__":
    main()
