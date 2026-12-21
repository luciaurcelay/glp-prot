#!/usr/bin/env python
"""`mask_grid_8m1b_norep`'s two rows with the ROUND INDEX on x -- inside a single r10 run.

The r10 x {1, 2.5, 5, 10}% family has one round count, so its rounds axis cannot come from
across cells. This reads it from INSIDE each run: `round_sequences.csv` holds the sequence
as it stood at the end of every round (`run_steering.py --log-round-sequences`) and
`fold_rounds.csv` is that file folded, keyed on the same composite sample_id. Written by
`chain_logs/chain_round_traj_1b.sh`.

Two rows, as in the mask grid: what the budget buys (steering-attributable up-down
divergence) and what it costs (clean pLDDT). One line per mask fraction, both arms.

THE ESTIMAND IS THE SAME AT EVERY ROUND, which is the only way the curve means anything:
at round k, each row's property is differenced against ITS OWN arm's alpha=0 run on the
same start AT THE SAME ROUND k, then up minus down. Differencing against the alpha=0 run's
FINAL round instead would mix the drift's own trajectory into the steering's.

The gate runs per round on that round's sequence, so a round's foldability is over its own
clean rows and the junk rate is a curve too, not a constant (it is printed per cell).

Note what a round-k point is and is not: the sequence at round k of a run that kept going.
It is the trajectory, not a run stopped at k -- for the latter see
`plot_rounds_grid_norep.py --family rxt1b`, where each point is its own run.

Usage:
  GLP_RUNS_ROOT=/path/to/runs python3 scripts/plots/plot_round_trajectory.py
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.eval.steering_properties import is_degenerate_sequence  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

MASKS = [(1.0, "m01"), (2.5, "m025"), (5.0, "m05"), (10.0, "m10")]
PROP_TOK = {"gravy": "hydro", "charge": "charge", "instability": "instability"}
PROP_UNIT = {"gravy": "$\\Delta$GRAVY", "charge": "$\\Delta$ charge per residue",
             "instability": "$\\Delta$ Guruprasad index"}
LEAF = ("steering_diffmean_{tok}_mwin_random_{prop}_r10_{m}_n{n}_norep{tag}")


def truthy(v) -> bool:
    return str(v) in ("True", "true", "1")


def load_cell(d: Path) -> list[dict]:
    """Trajectory rows with pLDDT joined in from the round fold sidecar.

    The join is on the composite `sample_id` the trajectory log writes, which is what the
    fold stage keyed its own rows on -- not on (base_sample_id, round), so a mismatch
    shows up as a missing pLDDT rather than as a silently wrong one.
    """
    traj = d / "round_sequences.csv"
    if not traj.exists():
        return []
    rows = list(csv.DictReader(traj.open()))
    conf = {}
    sidecar = d / "fold_rounds.csv"
    if sidecar.exists():
        conf = {r["sample_id"]: r for r in csv.DictReader(sidecar.open())}
    for r in rows:
        hit = conf.get(r["sample_id"])
        r["_plddt"] = hit.get("plddt") if hit else ""
        r["_round"] = int(r["round"])
    return rows


def per_round(rows: list[dict], alpha: float):
    """{(round, arm): (divergence, clean pLDDT, junk%)} at one alpha."""
    base = {(r["init_sequence_id"], r["direction"], truthy(r["corrected"]), r["_round"]):
            float(r["prop_current"]) for r in rows if float(r["alpha"]) == 0.0}
    out = {}
    for k in sorted({r["_round"] for r in rows}):
        for arm in (False, True):
            sel = [r for r in rows if r["_round"] == k and truthy(r["corrected"]) is arm
                   and float(r["alpha"]) == alpha]
            if not sel:
                continue
            per = {}
            for r in sel:
                key = (r["init_sequence_id"], r["direction"], arm, k)
                if key in base:
                    per.setdefault(r["direction"], []).append(
                        float(r["prop_current"]) - base[key])
            div = (statistics.fmean(per["up"]) - statistics.fmean(per["down"])
                   if "up" in per and "down" in per else None)
            clean = [r for r in sel if not is_degenerate_sequence(r["sequence"])]
            pl = [float(r["_plddt"]) for r in clean if r["_plddt"]]
            out[(k, arm)] = (div, statistics.fmean(pl) if pl else None,
                             100.0 * (len(sel) - len(clean)) / len(sel))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--property", default="gravy", choices=sorted(PROP_TOK))
    ap.add_argument("--tag", default="_8m1b_prior1b_traj")
    ap.add_argument("--nseq", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=5.0,
                    help="the alpha the curves are read at; alpha=0 is the reference every "
                         "row is differenced against and is never itself a curve")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root or (Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
                              / "esm8m_1b_stream_d24_steer"))
    series: dict = {}
    for pct, m in MASKS:
        d = root / LEAF.format(tok=PROP_TOK[args.property], prop=args.property, m=m,
                               n=args.nseq, tag=args.tag)
        rows = load_cell(d)
        if not rows:
            print(f"  {pct:>5}%: no trajectory log in {d.name}", file=sys.stderr)
            continue
        got = per_round(rows, args.alpha)
        nfold = sum(1 for r in rows if r["_plddt"])
        print(f"  {pct:>5}% ({len(rows)} trajectory rows, {nfold} folded):")
        for (k, arm), (div, pl, junk) in sorted(got.items()):
            series.setdefault((pct, arm), []).append((k, div, pl))
            if arm:
                naive = got.get((k, False), (None, None, None))
                print(f"     round {k:>2}: divergence naive "
                      f"{'--' if naive[0] is None else format(naive[0], '+6.3f')} / corr "
                      f"{'--' if div is None else format(div, '+6.3f')}  |  pLDDT "
                      f"{'--' if naive[1] is None else format(naive[1], '5.1f')} / "
                      f"{'--' if pl is None else format(pl, '5.1f')}  |  junk {junk:4.1f}%")
    if not series:
        raise SystemExit("no trajectory logs on disk -- run chain_logs/chain_round_traj_1b.sh")

    style.apply_style()
    cmap = plt.get_cmap("viridis")
    hue = {pct: cmap(0.08 + 0.74 * i / max(len(MASKS) - 1, 1))
           for i, (pct, _) in enumerate(MASKS)}
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 7.2), sharex=True,
                             facecolor=style.SURFACE)
    for ax in axes:
        ax.set_facecolor(style.SURFACE)
        ax.grid(True, color=style.GRID, lw=0.7, alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=9)

    for (pct, arm), v in sorted(series.items()):
        v.sort()
        col = hue[pct]
        ls = "-" if arm else (0, (4, 3))
        mfc = col if arm else style.SURFACE
        for ax, idx in ((axes[0], 1), (axes[1], 2)):
            pts = [(a, b if idx == 1 else c) for a, b, c in v]
            pts = [(k, y) for k, y in pts if y is not None]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.8, ls=ls,
                    marker="o", ms=5.0, mfc=mfc, mec=col, mew=1.4, zorder=3)

    axes[0].axhline(0, color=style.BASELINE, lw=1.0, zorder=1)
    axes[0].set_ylabel("what it buys: divergence, up $-$ down\n"
                       f"({PROP_UNIT[args.property]})", color=style.INK, fontsize=10)
    axes[1].set_ylabel("what it costs: clean pLDDT", color=style.INK, fontsize=10)
    axes[1].set_xlabel("round within one $R{=}10$ run (no replacement)",
                       color=style.INK, fontsize=10)
    axes[1].set_xticks(sorted({k for v in series.values() for k, _, _ in v}))

    h = [Line2D([], [], color=hue[p], lw=2.4, label=f"{p:g}% per round") for p, _ in MASKS]
    h += [Line2D([], [], color=style.MUTED, lw=1.8, ls=(0, (4, 3)), marker="o", ms=5,
                 mfc=style.SURFACE, mec=style.MUTED, label="naive (hollow, dashed)"),
          Line2D([], [], color=style.MUTED, lw=1.8, marker="o", ms=5,
                 label="GLP-corrected (filled, solid)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3,
               frameon=False, fontsize=8.5, labelcolor=style.INK, columnspacing=1.3)
    fig.suptitle(f"8M, 1B prior, $\\alpha={args.alpha:g}$ - within-trajectory, "
                 f"each round differenced against its own $\\alpha{{=}}0$ round",
                 fontsize=9, color=style.SECONDARY)
    fig.tight_layout(rect=(0, 0.085, 1, 0.96))
    out = Path(args.out or f"docs/figures/round_trajectory_8m1b_norep_{args.property}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
