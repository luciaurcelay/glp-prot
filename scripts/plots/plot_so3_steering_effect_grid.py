#!/usr/bin/env python
"""`so3_steering_effect` as a GRID: rows are (prior budget x masking schedule), columns the
three properties. The one-row published figure stays exactly as it was.

WHY A SECOND SCRIPT AND NOT A FLAG, again. `plot_so3_steering_effect.py` is the paper cut
(`docs/figures/so3_steering_effect.png`): one row, three panels, 8M at the 500M prior with
the with-replacement schedule, and its LaTeX caption states those conditions. Adding rows
changes the figure's shape and therefore its caption, so it gets its own output rather than
rewriting a published one. Everything that computes a number is IMPORTED from it and from
`analyze_cross_property` -- `panel`, `load`, `cell`, `ARMS`, `DIRECTIONS` -- so the
steering-attributable differencing and the degeneracy gate keep ONE definition
(CLAUDE.md: the gate had seven copies and one had drifted).

WHAT THE TWO NEW AXES ARE FOR.
  - PRIOR BUDGET (500M vs 1B activations). The published row's three runs are 8M at the
    500M prior; the 1B-prior family is what `chain_rel_n40_1b.sh` generates. Reading them
    as two rows is a clean prior-budget contrast at a matched host, because the contrast
    vector is a function of the HOST's activations and not of the prior (verified by
    ||v||: 3.7036 / 2.9446 / 3.3343 at 8M, identical between the two rows).
  - MASKING SCHEDULE (with vs without replacement). Huang et al. 4.1.1 mask "10% of the
    tokens without replacement"; `masked_gibbs_generate` drew from all L every round, so
    each position was rewritten ~3x over 30 rounds. Every number published so far used the
    deviating schedule.

A WARNING THE WITHOUT-REPLACEMENT ROWS MUST CARRY, and the reason they may stay empty.
Under `--mask-without-replacement` the loop stops once every position has been resampled,
so `n_rounds` above `1/mask_fraction` is INERT (run_steering.py:697). This family is
30 rounds at 10% of L, and 1/0.10 = 10, so a without-replacement run of it is a 10-round
run wearing an r30 name. Such a row is therefore NOT a schedule-only contrast against the
with-replacement row above it -- rounds move with the schedule. Draw it only beside a
with-replacement row at r10, or label it for what it is. This script does not decide that;
it refuses to invent the pairing, and prints the round count it found.

A MISSING PANEL IS DRAWN EMPTY and labelled with what is absent, never silently dropped,
exactly as `plot_so3_matched_efficacy_2x3.py` does: a grid with a hole is the honest
picture while a chain is still landing.

Usage (CPU, no queue):
  python scripts/plots/plot_so3_steering_effect_grid.py
  python scripts/plots/plot_so3_steering_effect_grid.py --rows 500m,1b     # skip the norep rows
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from analyze_cross_property import cell, load  # noqa: E402
from glp_plm.eval.steering_properties import find_run_csv, run_property  # noqa: E402
from glp_plm.experiments import style  # noqa: E402
from plot_so3_steering_effect import ARMS, DIRECTIONS, panel  # noqa: E402

RUNS_ROOT = os.environ.get("GLP_RUNS_ROOT", "runs")

#: (column key, panel title, y-axis unit). `leaf` is the run-dir fragment run_steering.py
#: builds, which is `hydro` for gravy and the property's own name otherwise.
COLS = [("gravy", "hydro", "Hydrophobicity", "GRAVY"),
        ("charge", "charge", "Net charge", "charge per residue"),
        ("instability", "instability", "Instability", "Guruprasad index")]

#: row key -> (row label, run root, name suffix after the `rel_<prop>_n40` stem).
#:
#: TWO FAMILIES LIVE HERE AND THEY MUST NOT BE MIXED IN ONE FIGURE.
#:  - `8m`/`8m_norep`/`650m`/`650m_norep` are the r10 schedule grid
#:    (chain_rel_r10_1b_sched.sh): all at the 1B prior, rows = host x masking schedule.
#:    This is the DEFAULT, and it is the only set where a with-vs-without-replacement
#:    contrast is legitimate -- at 10 rounds x 10% of L the norep loop makes exactly one
#:    full pass, so the two schedules rewrite the same number of positions and rounds do
#:    not move with the schedule (see run_steering.py:697 and the chain's header).
#:  - `500m`/`1b` are the r30 prior-budget pair, with replacement only. `500m` is the
#:    published figure's own runs. Their norep partners are deliberately absent: an r30
#:    norep run is an r10 run wearing an r30 name, so the row would not mean what its
#:    label says. Do not add them.
#: Mixing a row from each family puts rounds AND the axis under study in the same figure.
ROWS = {
    "8m": ("8M · with repl.",
           f"{RUNS_ROOT}/esm8m_1b_stream_d24_steer", "_r10_8m1b"),
    "8m_norep": ("8M · no repl.",
                 f"{RUNS_ROOT}/esm8m_1b_stream_d24_steer", "_r10_norep_8m1b"),
    "650m": ("650M · with repl.",
             f"{RUNS_ROOT}/esm650m_1b_stream_d24_steer", "_r10_650m1b"),
    "650m_norep": ("650M · no repl.",
                   f"{RUNS_ROOT}/esm650m_1b_stream_d24_steer", "_r10_norep_650m1b"),
    "500m": ("8M · prior 500M · r30 · with repl.",
             f"{RUNS_ROOT}/steering_crg", ""),
    "1b": ("8M · prior 1B · r30 · with repl.",
           f"{RUNS_ROOT}/esm8m_1b_stream_d24_steer", "_8m1b_prior1b"),
}
ROW_ORDER = ["8m", "8m_norep", "650m", "650m_norep"]


def run_dir(row_key: str, prop: str, leaf: str) -> Path:
    _lab, root, suffix = ROWS[row_key]
    return Path(root) / f"steering_diffmean_{leaf}_rel_{prop}_n40{suffix}"


def try_load(d: Path):
    """(payload, rounds, note). payload is None when the panel cannot be drawn."""
    if not d.is_dir():
        return None, None, "not generated"
    try:
        path = find_run_csv(d)
    except Exception:
        return None, None, "no generation CSV"
    raw = list(csv.DictReader(open(path)))
    if not raw:
        return None, None, "CSV empty"
    run_property(raw, path)                      # validates the property
    rounds = None
    for r in raw:
        v = r.get("n_rounds")
        if v not in (None, ""):
            rounds = v
            break
    R = load(d, 0.0, None)
    if not R.get("clean"):
        return None, rounds, "no rows survive the gate"
    return R, rounds, ""


def blank(ax, label: str, note: str) -> None:
    ax.set_facecolor(style.SURFACE)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, note, ha="center", va="center", fontsize=9,
            color=style.MUTED, transform=ax.transAxes)
    ax.set_title(label, fontsize=10.5, color=style.INK, loc="left", pad=7)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=",".join(ROW_ORDER),
                    help="comma-separated row keys: " + ",".join(ROW_ORDER))
    ap.add_argument("--outdir", default="docs/figures")
    ap.add_argument("--out", default="so3_steering_effect_grid.png")
    # Defaults reproduce the original figure byte-for-byte; both knobs exist because a
    # per-HOST cut wants the row label off the panel title (the title would then repeat
    # the host in all three columns) and the legend out of the way of a 2-row figure.
    ap.add_argument("--row-labels", choices=("title", "side", "none"), default="title",
                    help="title: append ' — <row label>' to the first column's title "
                         "(original). side: rotated label in the left margin, titles "
                         "carry the property alone. none: no row label at all.")
    ap.add_argument("--legend", choices=("top", "bottom"), default="top")
    args = ap.parse_args()

    rows = [r.strip() for r in args.rows.split(",") if r.strip()]
    for r in rows:
        if r not in ROWS:
            raise SystemExit(f"unknown row {r!r}; known: {','.join(ROW_ORDER)}")

    # Load everything first, so the shared alpha grid is checked over the panels that
    # EXIST. The one-row script refuses a run set that does not share a grid; here a row
    # that disagrees is reported and blanked rather than killing the whole figure, because
    # a half-landed chain is the normal state while this runs.
    loaded: dict = {}
    for rk in rows:
        for prop, leaf, _title, _unit in COLS:
            d = run_dir(rk, prop, leaf)
            loaded[(rk, prop)] = try_load(d) + (d,)

    grids = {}
    for key, (R, _rounds, _note, _d) in loaded.items():
        if R is not None:
            grids[key] = tuple(sorted({r["alpha"] for r in R["clean"]}))
    if not grids:
        raise SystemExit("no panel has data: nothing to draw")
    common = max(set(grids.values()), key=lambda g: sum(1 for v in grids.values() if v == g))
    alphas = sorted(common)
    for key, g in sorted(grids.items()):
        if g != common:
            print(f"  ! {key[0]}/{key[1]}: alpha grid {['%.3f' % a for a in g]} "
                  f"differs from the majority grid -- blanked")
            R, rounds, _note, d = loaded[key]
            loaded[key] = (None, rounds, "alpha grid differs", d)

    nr, nc = len(rows), len(COLS)
    fig, axes = plt.subplots(nr, nc, figsize=(10.6, 2.75 * nr), squeeze=False)
    fig.patch.set_facecolor(style.SURFACE)
    for i, rk in enumerate(rows):
        label = ROWS[rk][0]
        for j, (prop, _leaf, title, unit) in enumerate(COLS):
            ax = axes[i][j]
            R, rounds, note, d = loaded[(rk, prop)]
            head = f"{title}  —  {label}" if (j == 0 and args.row_labels == "title") else title
            if R is None:
                blank(ax, head, note)
                print(f"{label} / {title}: EMPTY ({note}) {d}")
                continue
            panel(ax, R, alphas, head, unit)
            n = max(len(cell(R["clean"], dd, True, alphas[-1])) for dd, _l, _m in DIRECTIONS)
            print(f"{label} / {title}: n={n} at top alpha, rounds={rounds}, "
                  f"grid={['%.3f' % a for a in alphas]}")

    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], color=c, lw=2.2, label=l) for _c, l, c in ARMS] + \
              [Line2D([], [], color=style.MUTED, lw=1.6, ls=ls, marker=mk, ms=4,
                      label=f"steered {dd}") for dd, ls, mk in DIRECTIONS]
    if args.legend == "bottom":
        fig.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, 0.003),
                   ncol=len(proxies), frameon=False, fontsize=8.5, handlelength=2.2,
                   columnspacing=1.6, labelcolor=style.INK)
        rect = (0, 0.085 / nr, 1, 1)
    else:
        fig.legend(handles=proxies, loc="upper center", bbox_to_anchor=(0.5, 0.997),
                   ncol=len(proxies), frameon=False, fontsize=8.5, handlelength=2.2,
                   columnspacing=1.6, labelcolor=style.INK)
        rect = (0, 0.0, 1, 1 - 0.095 / nr)
    fig.tight_layout(rect=rect)

    # Side labels go on AFTER tight_layout: they live in the left margin, and letting the
    # layout engine reserve space for them instead shrinks the axes asymmetrically.
    if args.row_labels == "side":
        # A per-host cut has the host in every row label ("8M · with repl.", "8M · no
        # repl."), which would print it twice down the margin and nowhere say it once.
        # When the selected rows share a leading "<prefix> · ", it is hoisted to a
        # suptitle and the margin carries only what distinguishes the rows. Without a
        # shared prefix nothing is hoisted and the full labels stay in the margin, so a
        # mixed selection never loses information.
        labels = [ROWS[rk][0] for rk in rows]
        heads = {l.split(" · ")[0] for l in labels if " · " in l}
        if len(labels) == 1:
            # ONE row: there is nothing for a margin label to distinguish, so the whole
            # label is the figure's subject and goes up as the title. A rotated label
            # beside a single row reads as an axis name, which it is not.
            fig.suptitle(labels[0], fontsize=12, color=style.INK, y=0.995)
            fig.subplots_adjust(top=fig.subplotpars.top - 0.055)
            labels = []
        elif len(heads) == 1:
            shared = heads.pop()
            labels = [l.split(" · ", 1)[1] for l in labels]
            fig.suptitle(shared, fontsize=12, color=style.INK, y=0.995)
            fig.subplots_adjust(top=fig.subplotpars.top - 0.055 / nr)
        for ax, lab in zip((axes[i][0] for i in range(nr)), labels):
            ax.annotate(lab, xy=(0, 0.5), xycoords=("figure fraction", "axes fraction"),
                        xytext=(12, 0), textcoords="offset points", rotation=90,
                        ha="left", va="center", fontsize=11, color=style.INK)
        fig.subplots_adjust(left=max(0.085, fig.subplotpars.left + 0.028))
    out = Path(args.outdir) / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
