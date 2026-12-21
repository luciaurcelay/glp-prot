#!/usr/bin/env python
"""The foldability section's figures, off the matched-efficacy R x T campaign (1B prior).

Three figures, one claim each, all from the same 63 folded cells
(`chain_logs/chain_me_rt_1b.sh`: {4,8,16} rounds x {2,4,8} absolute sites, alphas 0/1/5,
two arms, two directions, 20 inits -- 240 rows a cell):

  so4_budget_law.png       foldability is set by the EDIT BUDGET R*T, not by the arm, not
                           by the steering strength, and not by the fraction of the protein
                           touched: panel B puts the two masking schedules at matched
                           coverage and they do not agree, while panel A puts them at
                           matched R*T and they do.
  so4_correction_cost.png  the correction's foldability effect, PAIRED on (init,direction)
                           within an alpha, per budget. SS51: the sign flips with alpha in
                           pLDDT and does not replicate in pTM -- which is why this is a
                           grid over alpha and a two-metric figure rather than one number.
  so4_tradeoff_plane.png   what the property costs: attributable divergence (pool SD)
                           against clean-row pLDDT, one point per (cell, arm) at the top of
                           the alpha grid, with the natural starting proteins as the
                           ceiling.

Conventions, all of them CLAUDE.md rules rather than taste: the degeneracy gate and the
`steering_attributable` estimand come from the shared aggregator (`analyze_rounds_mask_grid`
-> `glp_plm.eval.steering_properties`); foldability is clean-row only with the junk rate
plotted beside it, never a pLDDT filter; pLDDT/pTM are joined in from `fold_confidence.csv`.
Figures state what is plotted -- interpretation belongs in the caption.

Usage:
    python scripts/plots/plot_so4_foldability.py                  # all three, docs/figures/
    python scripts/plots/plot_so4_foldability.py --host 8m --cache /tmp/cells.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from analyze_rounds_mask_grid import (  # noqa: E402
    attributable, fold_by_arm, load_cell, paired_fold_diff,
)
from glp_plm.eval.steering_properties import is_degenerate_sequence  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

HOSTS = {"8m": ("esm8m_1b_stream_d24_steer", "me8m1b", "ESM-2-8M"),
         "650m": ("esm650m_1b_stream_d24_steer", "me650m1b", "ESM-2-650M")}
LEAF = {"gravy": "hydro", "charge": "charge", "instability": "instability"}
PROPS = ("gravy", "charge", "instability")
PROP_LABEL = {"gravy": "hydrophobicity (GRAVY)", "charge": "charge per residue",
              "instability": "instability index"}
#: Property SD across the natural proteins each contrast was built from, so the three
#: scales are comparable (the units Section 5.1 reports divergence in).
POOL_SD = {"gravy": 0.46, "charge": 0.060, "instability": 15.7}
CELLS = [(r, t) for r in (4, 8, 16) for t in (2, 4, 8)]
SCHEDULES = {"repl": "with replacement", "norep": "without replacement"}
#: Folded natural starting proteins: the ceiling every panel is read against. The hydro
#: start set is the only one folded on disk, so it is a reference row and not a per-panel
#: zero -- the charge and instability panels draw the same line and say so.
NATURAL = "runs/uniref50_500m_4096_d24_steering/natural_starts_hydro"

NAIVE = style.steering_arm_color(False)
CORR = style.steering_arm_color(True)
ARM_C = {"naive": NAIVE, "corrected": CORR}
SCHED_M = {"repl": "o", "norep": "s"}


# ---------------------------------------------------------------- data
def collect(runs_root: Path, hosts: list[str], min_folded: int = 220) -> list[dict]:
    """One record per (host, schedule, property, R, T, arm, alpha).

    A cell whose fold sidecar is short is DROPPED, not averaged: the campaign folds in
    batches, so a half-folded cell is a cell whose rows are a non-random subset (the fold
    stage walks the CSV in order), and it would land on these panels as a spurious point.
    """
    out: list[dict] = []
    for host in hosts:
        root, htag, _ = HOSTS[host]
        for sched in SCHEDULES:
            stag = "" if sched == "repl" else "_norep"
            for prop in PROPS:
                for (R, T) in CELLS:
                    d = (runs_root / root / f"steering_diffmean_{LEAF[prop]}_hre_random_"
                         f"{prop}_r{R}_t{T}_n20_{htag}{stag}")
                    if not d.is_dir():
                        continue
                    sidecar = d / "fold_confidence.csv"
                    n_fold = (sum(1 for _ in sidecar.open()) - 1) if sidecar.exists() else 0
                    if n_fold < min_folded:
                        print(f"  ! skip {d.name}: {n_fold} folded rows")
                        continue
                    rows = load_cell(d)
                    clean = [r for r in rows if not is_degenerate_sequence(r["sequence"])]
                    eff = attributable(rows, f"delta_{prop}")
                    fold = fold_by_arm(clean)
                    cov = statistics.fmean([float(r["sites_coverage"]) for r in rows
                                            if r.get("sites_coverage")])
                    for (arm_b, alpha), f in fold.items():
                        n_all = [r for r in rows if str(r["corrected"]) in
                                 ("True" if arm_b else "False",)
                                 and float(r["alpha"]) == alpha]
                        junk = [r for r in n_all if is_degenerate_sequence(r["sequence"])]
                        rec = {
                            "host": host, "sched": sched, "prop": prop, "R": R, "T": T,
                            "budget": R * T, "coverage": cov,
                            "arm": "corrected" if arm_b else "naive", "alpha": alpha,
                            "plddt": f["plddt"], "ptm": f["ptm"], "n_clean": f["n"],
                            "junk_pct": 100.0 * len(junk) / len(n_all) if n_all else None,
                            "eff": eff.get((alpha, arm_b)),
                        }
                        rec["eff_sd"] = (rec["eff"] / POOL_SD[prop]
                                         if rec["eff"] is not None else None)
                        out.append(rec)
                    # paired corrected-naive, per alpha, both metrics
                    for alpha in sorted({float(r["alpha"]) for r in clean}):
                        for metric, tag in (("_plddt", "plddt"), ("_ptm", "ptm")):
                            pd_ = paired_fold_diff(clean, alpha=alpha, metric=metric)
                            if not pd_:
                                continue
                            out.append({"host": host, "sched": sched, "prop": prop,
                                        "R": R, "T": T, "budget": R * T, "coverage": cov,
                                        "arm": "paired", "alpha": alpha,
                                        "metric": tag, **pd_})
                    print(f"  ok {d.name}")
    return out


def natural_ref(runs_root: Path) -> dict:
    d = runs_root.parent / NATURAL if not Path(NATURAL).is_dir() else Path(NATURAL)
    rows = load_cell(Path(NATURAL) if Path(NATURAL).is_dir() else d)
    clean = [r for r in rows if not is_degenerate_sequence(r["sequence"])]
    pl = [float(r["_plddt"]) for r in clean if r["_plddt"]]
    pt = [float(r["_ptm"]) for r in clean if r["_ptm"]]
    return {"plddt": statistics.fmean(pl), "ptm": statistics.fmean(pt), "n": len(pl)}


def sel(recs, **kw):
    return [r for r in recs
            if all(r.get(k) == v for k, v in kw.items()) and r.get("arm") != "paired"
            or (kw.get("arm") == "paired" and all(r.get(k) == v for k, v in kw.items()))]


def pick(recs, **kw):
    return [r for r in recs if all(r.get(k) == v for k, v in kw.items())]


def band(ax, y, label):
    ax.axhline(y, color=style.BASELINE, ls="--", lw=1.2, zorder=0)
    ax.annotate(label, xy=(0.98, y), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=7.5, color=style.SECONDARY)


# ---------------------------------------------------------------- figure 1
def fig_budget_law(recs, nat, out: Path, host: str) -> Path:
    """pLDDT/pTM against R*T and against measured coverage, both arms, both schedules."""
    rows = [r for r in recs if r["host"] == host and r["arm"] in ("naive", "corrected")]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    def agg(xs_key, metric, sched, arm):
        pts = {}
        for r in rows:
            if r["sched"] != sched or r["arm"] != arm or r[metric] is None:
                continue
            pts.setdefault(round(r[xs_key], 4), []).append(r[metric])
        xs = sorted(pts)
        ys = [statistics.fmean(pts[x]) for x in xs]
        se = [statistics.stdev(pts[x]) / len(pts[x]) ** 0.5 if len(pts[x]) > 1 else 0.0
              for x in xs]
        return np.array(xs), np.array(ys), np.array(se)

    for ax, (xkey, metric, xlabel, ylabel) in zip(axes, [
            ("budget", "plddt", "edit budget  $R\\times T$  (rewrites per protein)",
             "pLDDT, clean rows"),
            ("coverage", "plddt", "measured coverage (unique residues rewritten / $L$)",
             "pLDDT, clean rows"),
            ("budget", "ptm", "edit budget  $R\\times T$  (rewrites per protein)",
             "pTM, clean rows")]):
        for sched in SCHEDULES:
            for arm in ("naive", "corrected"):
                x, y, se = agg(xkey, metric, sched, arm)
                if not len(x):
                    continue
                ls = "none" if xkey == "coverage" else ("-" if sched == "norep" else ":")
                ax.errorbar(x, y, yerr=se, color=ARM_C[arm], marker=SCHED_M[sched],
                            ms=5, lw=1.6, ls=ls, capsize=2, zorder=3)
        band(ax, nat[metric], f"natural starting proteins ({nat[metric]:.3g})")
        if xkey == "budget":
            ax.set_xscale("log", base=2)
            ax.set_xticks([8, 16, 32, 64, 128])
            ax.set_xticklabels(["8", "16", "32", "64", "128"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, color=style.GRID, lw=0.6)
        ax.set_axisbelow(True)

    axes[0].set_title("A  cost vs edit budget", loc="left", fontsize=10)
    axes[1].set_title("B  same cells vs coverage", loc="left", fontsize=10)
    axes[2].set_title("C  pTM, same cells", loc="left", fontsize=10)
    handles = [Line2D([], [], color=ARM_C["naive"], marker="s", label="naive"),
               Line2D([], [], color=ARM_C["corrected"], marker="s", label="GLP-corrected"),
               Line2D([], [], color=style.MUTED, marker="s", ls="-",
                      label="without replacement"),
               Line2D([], [], color=style.MUTED, marker="o", ls=":",
                      label="with replacement")]
    axes[2].legend(handles=handles, fontsize=7.5, frameon=False, loc="upper right")
    n_cells = len({(r["sched"], r["prop"], r["R"], r["T"]) for r in rows})
    fig.suptitle(f"{HOSTS[host][2]}, 1B prior - mean over 3 properties x alphas 0/1/5, "
                 f"{n_cells} cells; error bars s.e. over cells", fontsize=9,
                 color=style.SECONDARY, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return style.save_fig(fig, out)


# ---------------------------------------------------------------- figure 2
def fig_correction_cost(recs, out: Path, host: str, sched: str) -> Path:
    """Paired corrected-naive pLDDT and pTM, per alpha, over the budget axis."""
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.4), sharex=True)
    alphas = sorted({r["alpha"] for r in recs if r["arm"] == "paired"})
    shades = {0.0: style.PURPLE_LIGHT, 1.0: style.PURPLE_MID, 5.0: style.PURPLE_DARK}
    for i, metric in enumerate(("plddt", "ptm")):
        for j, prop in enumerate(PROPS):
            ax = axes[i][j]
            any_pt = False
            order = sorted({(r["budget"], r["R"], r["T"]) for r in
                            pick(recs, host=host, sched=sched, prop=prop, arm="paired",
                                 metric=metric)})
            xpos = {(b, R, T): i for i, (b, R, T) in enumerate(order)}
            for alpha in alphas:
                pts = sorted(pick(recs, host=host, sched=sched, prop=prop, arm="paired",
                                  metric=metric, alpha=alpha),
                             key=lambda r: xpos[(r["budget"], r["R"], r["T"])])
                if not pts:
                    continue
                any_pt = True
                # Cells, not budgets, on x: 4x8, 8x4 and 16x2 are all R*T=32 and a
                # numeric budget axis joined them into a spike.
                x = np.array([xpos[(p["budget"], p["R"], p["T"])] for p in pts],
                             dtype=float) + 0.12 * (alphas.index(alpha) - 1)
                y = np.array([p["mean"] for p in pts])
                lo = np.array([p["lo"] for p in pts])
                hi = np.array([p["hi"] for p in pts])
                ax.errorbar(x, y, yerr=[y - lo, hi - y], color=shades.get(alpha, CORR),
                            marker="o", ms=4.5, lw=1.4, capsize=2,
                            label=f"$\\alpha={alpha:g}$", zorder=3)
            ax.axhline(0.0, color=style.BASELINE, lw=1.2, zorder=0)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([f"{R}$\\times${T}" for _, R, T in order],
                               fontsize=7.5, rotation=45)
            ax.grid(True, color=style.GRID, lw=0.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(PROP_LABEL[prop], fontsize=10)
            if i == 1:
                ax.set_xlabel("cell, $R\\times T$ sites (ordered by edit budget)")
            if j == 0:
                ax.set_ylabel("corrected $-$ naive, pLDDT" if metric == "plddt"
                              else "corrected $-$ naive, pTM")
            if not any_pt:
                ax.text(0.5, 0.5, "not on disk", ha="center", va="center",
                        transform=ax.transAxes, color=style.MUTED, fontsize=9)
    axes[0][0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(f"{HOSTS[host][2]}, 1B prior, masking {SCHEDULES[sched]} - paired on "
                 f"(start protein, direction) within each alpha; clean rows; "
                 f"bars 95% bootstrap CI", fontsize=9, color=style.SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return style.save_fig(fig, out)


# ---------------------------------------------------------------- figure 3
def fig_tradeoff_plane(recs, nat, out: Path, sched: str, alpha: float) -> Path:
    """Attributable divergence against clean-row pLDDT, one point per (cell, arm)."""
    # 650M only ran WITH replacement in this campaign (its norep blocks are queued), so
    # that panel carries its own schedule and says so in its title rather than coming up
    # empty under the figure-wide one.
    panels = [("8m", p, sched) for p in PROPS] + [("650m", "gravy", "repl")]
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.2))
    for ax, (host, prop, psched) in zip(axes, panels):
        for arm in ("naive", "corrected"):
            pts = [r for r in pick(recs, host=host, sched=psched, prop=prop, arm=arm,
                                   alpha=alpha)
                   if r["eff_sd"] is not None and r["plddt"] is not None]
            if not pts:
                ax.text(0.5, 0.5, "not on disk", ha="center", va="center",
                        transform=ax.transAxes, color=style.MUTED, fontsize=9)
                continue
            pts.sort(key=lambda r: r["budget"])
            ax.plot([p["eff_sd"] for p in pts], [p["plddt"] for p in pts],
                    color=ARM_C[arm], lw=1.0, alpha=0.5, zorder=2)
            sizes = [18 + 42 * (np.log2(p["budget"]) - 3) / 4 for p in pts]
            ax.scatter([p["eff_sd"] for p in pts], [p["plddt"] for p in pts],
                       s=sizes, color=ARM_C[arm], zorder=3)
            for p in pts:
                if p["budget"] == 128:
                    ax.annotate(f"$R{{\\times}}T={p['budget']}$",
                                (p["eff_sd"], p["plddt"]), textcoords="offset points",
                                xytext=(5, 4), fontsize=7, color=style.SECONDARY)
        band(ax, nat["plddt"], f"natural starts ({nat['plddt']:.1f})")
        ax.axvline(0.0, color=style.BASELINE, lw=1.0, zorder=0)
        ax.set_xlabel("attributable divergence (pool SD)")
        ax.set_title(f"{HOSTS[host][2]} - {PROP_LABEL[prop]}"
                     + ("" if psched == sched else f"\n(masking {SCHEDULES[psched]})"),
                     fontsize=10)
        ax.grid(True, color=style.GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("pLDDT, clean rows")
    handles = [Line2D([], [], color=ARM_C["naive"], marker="o", ls="-", label="naive"),
               Line2D([], [], color=ARM_C["corrected"], marker="o", ls="-",
                      label="GLP-corrected"),
               Line2D([], [], color=style.MUTED, marker="o", ls="", ms=3,
                      label="small marker = small budget")]
    axes[0].legend(handles=handles, fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle(f"$\\alpha={alpha:g}$, masking {SCHEDULES[sched]}, 1B prior; nine "
                 f"$R\\times T$ cells per arm, divergence differenced against each arm's "
                 f"own $\\alpha=0$ run", fontsize=9, color=style.SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return style.save_fig(fig, out)


def fig_tradeoff_plane_hosts(recs, nat, out: Path, prop: str, alpha: float) -> Path:
    """The trade-off plane across BOTH hosts and BOTH masking schedules, one property.

    `fig_tradeoff_plane` is three properties at one host and one schedule, with 650M
    pinned to `repl` because its norep blocks were queued when it was written. The
    campaign is complete, so this is the other cut of the same records: 2x2 over
    (host, schedule), which is what makes "does the corrected arm sit below the naive
    arm at the SAME divergence" answerable by eye rather than at matched budget.

    Each trace is one arm walked over the nine R x T budgets (small marker = small
    budget), so a point's x is what that cell bought and its y what it cost. The
    matched-divergence offset -- the corrected arm's pLDDT minus the naive trace
    interpolated at the corrected arm's own divergence -- is PRINTED, not drawn: it is
    the statistic the figure makes visible, and a number baked into a panel goes stale
    against it (CLAUDE.md).
    """
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.0), sharex=False)
    stats: list[str] = []
    for row, host in enumerate(("8m", "650m")):
        for col, sched in enumerate(("repl", "norep")):
            ax = axes[row][col]
            traces = {}
            for arm in ("naive", "corrected"):
                pts = [r for r in pick(recs, host=host, sched=sched, prop=prop, arm=arm,
                                       alpha=alpha)
                       if r["eff_sd"] is not None and r["plddt"] is not None]
                if not pts:
                    ax.text(0.5, 0.5, "not on disk", ha="center", va="center",
                            transform=ax.transAxes, color=style.MUTED, fontsize=9)
                    continue
                pts.sort(key=lambda r: r["budget"])
                traces[arm] = pts
                ax.plot([p["eff_sd"] for p in pts], [p["plddt"] for p in pts],
                        color=ARM_C[arm], lw=1.0, alpha=0.5, zorder=2)
                sizes = [18 + 42 * (np.log2(p["budget"]) - 3) / 4 for p in pts]
                ax.scatter([p["eff_sd"] for p in pts], [p["plddt"] for p in pts],
                           s=sizes, color=ARM_C[arm], zorder=3)
                # The two arms' endpoints land on top of each other at the small
                # budget, so each arm's labels go on its own side.
                off = (5, 5) if arm == "corrected" else (-6, -11)
                for p in pts:
                    if p["budget"] in (8, 128):
                        ax.annotate(f"$R{{\\times}}T={p['budget']}$",
                                    (p["eff_sd"], p["plddt"]), textcoords="offset points",
                                    xytext=off, fontsize=7, color=ARM_C[arm],
                                    ha="left" if arm == "corrected" else "right")
            if "naive" in traces and "corrected" in traces:
                nx = np.array([p["eff_sd"] for p in traces["naive"]])
                ny = np.array([p["plddt"] for p in traces["naive"]])
                o = np.argsort(nx)
                nx, ny = nx[o], ny[o]
                d = [(p["eff_sd"], p["plddt"] - float(np.interp(p["eff_sd"], nx, ny)))
                     for p in traces["corrected"]
                     if nx.min() <= p["eff_sd"] <= nx.max()]
                stats.append(
                    f"  {HOSTS[host][2]:>11} / {SCHEDULES[sched]:<20} "
                    + (f"matched-divergence offset {statistics.fmean([x[1] for x in d]):+6.2f} "
                       f"pLDDT over {len(d)}/9 in-range budgets "
                       f"({sum(1 for x in d if x[1] > 0)} positive)"
                       if d else
                       f"no in-range budget: the naive arm spans "
                       f"{nx.min():+.2f}..{nx.max():+.2f} pool SD and the corrected arm "
                       f"never lands inside it"))
            band(ax, nat["plddt"], f"natural starts ({nat['plddt']:.1f})")
            ax.axvline(0.0, color=style.BASELINE, lw=1.0, zorder=0)
            ax.set_title(f"{HOSTS[host][2]} - masking {SCHEDULES[sched]}", fontsize=10)
            ax.grid(True, color=style.GRID, lw=0.6)
            ax.set_axisbelow(True)
            if row == 1:
                ax.set_xlabel("attributable divergence (pool SD)")
            if col == 0:
                ax.set_ylabel("pLDDT, clean rows")
    handles = [Line2D([], [], color=ARM_C["naive"], marker="o", ls="-", label="naive"),
               Line2D([], [], color=ARM_C["corrected"], marker="o", ls="-",
                      label="GLP-corrected"),
               Line2D([], [], color=style.MUTED, marker="o", ls="", ms=3,
                      label="small marker = small budget")]
    axes[0][0].legend(handles=handles, fontsize=7.5, frameon=False, loc="lower left")
    fig.suptitle(f"{PROP_LABEL[prop]}, $\\alpha={alpha:g}$, 1B prior; nine $R\\times T$ "
                 f"budgets per arm, divergence differenced against each arm's own "
                 f"$\\alpha=0$ run", fontsize=9, color=style.SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    print(f"[so4] matched-divergence reading of {out.name} ({PROP_LABEL[prop]}):")
    for s in stats:
        print(s)
    return style.save_fig(fig, out)


# ---------------------------------------------------------------- section figure
#: Between-run SD of the corrected-vs-base pLDDT contrast, from the replicate pairs on
#: disk (docs/steering_paper_outline.md SS0). Drawn as a band on panel C so a gap is read
#: against the noise a re-run of the same cell carries, not against zero alone.
SEED_SD = 2.31


def fig_arms_together(recs, nat, out: Path, host: str) -> Path:
    """The section's figure: both arms fall with the edit budget, and fall together.

    A and B are the two foldability metrics over the budget axis, one line per arm,
    pooled over the three properties and the alpha grid (the pooling is the claim: the
    arm and the steering strength do not move these curves; the budget does). C is the
    same data as a PAIRED within-cell difference, which is the only form in which
    "together" is a measurement rather than two lines that happen to overlap.
    """
    rows = [r for r in recs if r["host"] == host and r["arm"] in ("naive", "corrected")]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    for ax, metric, ylabel in ((axes[0], "plddt", "pLDDT, clean rows"),
                               (axes[1], "ptm", "pTM, clean rows")):
        for arm in ("naive", "corrected"):
            pts = {}
            for r in rows:
                if r["arm"] != arm or r[metric] is None:
                    continue
                pts.setdefault(r["budget"], []).append(r[metric])
            xs = sorted(pts)
            ys = [statistics.fmean(pts[x]) for x in xs]
            se = [statistics.stdev(pts[x]) / len(pts[x]) ** 0.5 for x in xs]
            ax.errorbar(xs, ys, yerr=se, color=ARM_C[arm], marker="o", ms=5.5, lw=2.0,
                        capsize=3, zorder=3,
                        label="naive" if arm == "naive" else "GLP-corrected")
        band(ax, nat[metric], f"natural starting proteins ({nat[metric]:.3g})")
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64, 128])
        ax.set_xticklabels(["8", "16", "32", "64", "128"])
        ax.set_xlabel("edit budget  $R\\times T$  (rewrites per protein)")
        ax.set_ylabel(ylabel)
        ax.grid(True, color=style.GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=9, frameon=False, loc="lower left")
    axes[0].set_title("A  foldability falls with the budget", loc="left", fontsize=10)
    axes[1].set_title("B  the same in pTM", loc="left", fontsize=10)

    ax = axes[2]
    pair = [r for r in recs if r["host"] == host and r.get("arm") == "paired"
            and r.get("metric") == "plddt"]
    ax.axhspan(-SEED_SD, SEED_SD, color=style.BASELINE, alpha=0.3, lw=0, zorder=0)
    ax.annotate("between-run seed SD ($\\pm$2.31 pLDDT)", xy=(0.97, SEED_SD),
                xycoords=("axes fraction", "data"), ha="right", va="bottom",
                fontsize=7.5, color=style.SECONDARY)
    ax.axhline(0.0, color=style.SECONDARY, lw=1.0, zorder=1)
    jitter = np.random.default_rng(0).uniform(-0.06, 0.06, len(pair))
    ax.scatter([p["budget"] * 2 ** j for p, j in zip(pair, jitter)],
               [p["mean"] for p in pair], s=14, color=CORR, alpha=0.5, zorder=2,
               edgecolors="none")
    by_b = {}
    for p_ in pair:
        by_b.setdefault(p_["budget"], []).append(p_["mean"])
    xs = sorted(by_b)
    ax.plot(xs, [statistics.fmean(by_b[x]) for x in xs], color=style.PURPLE_DARK,
            lw=2.0, marker="o", ms=5.5, zorder=4)
    n_cov = sum(1 for p_ in pair if p_["lo"] <= 0.0 <= p_["hi"])
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 64, 128])
    ax.set_xticklabels(["8", "16", "32", "64", "128"])
    ax.set_xlabel("edit budget  $R\\times T$  (rewrites per protein)")
    ax.set_ylabel("corrected $-$ naive, pLDDT (paired)")
    ax.set_title("C  and they fall together", loc="left", fontsize=10)
    ax.grid(True, color=style.GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.annotate(f"{n_cov}/{len(pair)} cell$\\times\\alpha$ comparisons have a 95% CI\n"
                f"covering zero; one dot is one of them",
                xy=(0.03, 0.04), xycoords="axes fraction", fontsize=7.5,
                color=style.SECONDARY)

    n_cells = len({(r["sched"], r["prop"], r["R"], r["T"]) for r in rows})
    fig.suptitle(f"{HOSTS[host][2]}, 1B prior - {n_cells} $R\\times T$ cells, both "
                 f"masking schedules, three properties, alphas 0/1/5; A and B pooled "
                 f"over all of it, C paired within each cell", fontsize=9,
                 color=style.SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return style.save_fig(fig, out)


# ---------------------------------------------------------------- junk panel
def fig_junk(recs, out: Path, host: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for sched in SCHEDULES:
        for arm in ("naive", "corrected"):
            pts = {}
            for r in pick(recs, host=host, sched=sched, arm=arm):
                if r.get("junk_pct") is not None:
                    pts.setdefault(r["budget"], []).append(r["junk_pct"])
            if not pts:
                continue
            xs = sorted(pts)
            ax.plot(xs, [statistics.fmean(pts[x]) for x in xs], color=ARM_C[arm],
                    marker=SCHED_M[sched], ls="-" if sched == "norep" else ":", lw=1.5)
    ax.axhline(2.9, color=style.BASELINE, ls="--", lw=1.2)
    ax.annotate("real proteins rejected by the same gate (2.9%)", xy=(0.98, 2.9),
                xycoords=("axes fraction", "data"), ha="right", va="bottom",
                fontsize=7.5, color=style.SECONDARY)
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 64, 128])
    ax.set_xticklabels(["8", "16", "32", "64", "128"])
    ax.set_xlabel("edit budget  $R\\times T$")
    ax.set_ylabel("rows rejected by the degeneracy gate (%)")
    ax.set_title(f"{HOSTS[host][2]}, 1B prior - junk rate beside the pLDDT panels",
                 fontsize=10, loc="left")
    ax.grid(True, color=style.GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return style.save_fig(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=os_runs_root())
    ap.add_argument("--out-dir", default="docs/figures")
    ap.add_argument("--host", default="8m", choices=list(HOSTS))
    ap.add_argument("--sched", default="norep", choices=list(SCHEDULES))
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--property", default="gravy", choices=list(PROPS),
                    help="the property fig_tradeoff_plane_hosts draws (it is a 2x2 over "
                         "host x masking schedule, so the property is a single panel axis)")
    ap.add_argument("--cache", help="JSON to read the per-cell records from / write to")
    args = ap.parse_args()

    style.apply_style()
    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        recs = json.loads(cache.read_text())
        print(f"[so4] {len(recs)} records from {cache}")
    else:
        recs = collect(Path(args.runs_root), list(HOSTS))
        if cache:
            cache.write_text(json.dumps(recs))
    nat = natural_ref(Path(args.runs_root))
    print(f"[so4] natural reference: pLDDT {nat['plddt']:.1f}, pTM {nat['ptm']:.3f} "
          f"(n={nat['n']})")

    out = Path(args.out_dir)
    for p in (fig_arms_together(recs, nat, out / "so4_arms_together.png", args.host),
              fig_budget_law(recs, nat, out / "so4_budget_law.png", args.host),
              fig_correction_cost(recs, out / "so4_correction_cost.png", args.host,
                                  args.sched),
              fig_tradeoff_plane(recs, nat, out / "so4_tradeoff_plane.png", args.sched,
                                 args.alpha),
              fig_tradeoff_plane_hosts(recs, nat,
                                       out / f"so4_tradeoff_plane_hosts_{args.property}.png",
                                       args.property, args.alpha),
              fig_junk(recs, out / "so4_junk_rate.png", args.host)):
        print(f"[so4] wrote {p}")


def os_runs_root() -> str:
    import os
    return os.environ.get("GLP_RUNS_ROOT", "runs")


if __name__ == "__main__":
    main()
