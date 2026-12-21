#!/usr/bin/env python
"""Section 5.2's figure, on section 5.1's own prior and schedule.

Unlike the rounds x mask grid (500M prior, WITH replacement, gravy only), these runs
are the 1B prior, `--mask-without-replacement`, R=10 -- the same cell 5.1 reports --
swept over the mask fraction, which at R=10 without replacement is the whole budget
axis: 1/2.5/5/10% per round gives 7.7 / 23.1 / 46.2 / 100% of the protein rewritten,
measured (`sites_coverage`), not assumed.

One track per (budget, arm). Each track starts at its own alpha=0 -- no steering, so
property gain is zero by construction and the height is what the decoding loop costs
on its own -- and walks right through alpha=1 to alpha=5. Reading a track:

    how far right  = property bought
    how far down   = foldability paid for it
    where it starts= what the budget already cost before any steering

so a flat track is a budget where the correction's property came free, and the alpha=0
dots alone are the decoder's cost curve. Both arms of a budget share their starting
proteins, so the pair is comparable row by row.

Usage:
    GLP_RUNS_ROOT=/path/to/runs python3 scripts/plots/plot_so3_budget_1b.py \
        --host 8m --property gravy --out docs/figures/so3_budget_1b_5.2.png
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from analyze_rounds_mask_grid import attributable, fold_by_arm, summarise  # noqa: E402
from glp_plm.eval.steering_properties import is_degenerate_sequence  # noqa: E402
from glp_plm.experiments import style  # noqa: E402

NAIVE = style.steering_arm_color(False)
CORR = style.steering_arm_color(True)

#: mask fraction tag -> run-dir suffix. R=10 throughout, so coverage is 10 x the tag.
MASKS = ["01", "025", "05", "10"]
LEAF = ("steering_diffmean_{prop_tag}_mwin_random_{prop}_r10_m{m}_n20_norep_{host}")
HOSTS = {"8m": ("esm8m_1b_stream_d24_steer", "8m1b_prior1b"),
         "650m": ("esm650m_1b_stream_d24_steer", "650m1b")}
PROP_TAG = {"gravy": "hydro", "charge": "charge", "instability": "instability"}
PROP_LABEL = {"gravy": "$\\Delta$GRAVY divergence",
              "charge": "$\\Delta$charge per residue",
              "instability": "$\\Delta$Guruprasad index"}


def load(runs_root: Path, host: str, prop: str) -> list[dict]:
    root, tag = HOSTS[host]
    out = []
    for m in MASKS:
        d = runs_root / root / LEAF.format(prop_tag=PROP_TAG[prop], prop=prop,
                                           m=m, host=tag)
        if not d.is_dir():
            print(f"  ! missing {d.name}")
            continue
        s = summarise(d, f"delta_{prop}")
        if not s.get("n_folded"):
            print(f"  ! unfolded {d.name}")
            continue
        import csv
        rows = list(csv.DictReader(open(d / f"expB_diffmean_{prop}.csv")))
        cover = 100 * float(rows[0].get("sites_coverage") or 0)
        out.append({"m": m, "cover": cover, "eff": s["eff"], "fold": s["fold_arm"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", choices=tuple(HOSTS), default="8m")
    ap.add_argument("--property", choices=tuple(PROP_TAG), default="gravy")
    ap.add_argument("--metric", choices=("plddt", "ptm"), default="plddt")
    ap.add_argument("--max-coverage", type=float, default=None,
                    help="drop budgets above this coverage percent, e.g. 60")
    ap.add_argument("--out", default="docs/figures/so3_budget_1b_5.2.png")
    args = ap.parse_args()

    runs_root = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
    cells = load(runs_root, args.host, args.property)
    if args.max_coverage is not None:
        cells = [c for c in cells if c["cover"] <= args.max_coverage]
    if not cells:
        raise SystemExit("no folded cells found")

    style.apply_style()
    fig, (ax, axc) = plt.subplots(2, 1, figsize=(5.8, 7.6), facecolor=style.SURFACE)
    for a_ in (ax, axc):
        a_.set_facecolor(style.SURFACE)
        a_.grid(True, color=style.GRID, lw=0.8, alpha=0.9)
        a_.set_axisbelow(True)
        for side in ("top", "right"):
            a_.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a_.spines[side].set_color(style.GRID)
        a_.tick_params(colors=style.MUTED, labelsize=9)

    # One pair per budget: the alpha=0 anchor (hollow, no steering) and the alpha=5
    # endpoint (filled), with a thick arrow naive -> corrected across the pair. The
    # arrow is the whole claim: right is property bought, up is foldability kept.
    A = 5.0
    for c in cells:
        pt = {}
        for arm in (False, True):
            f0 = c["fold"].get((arm, 0.0), {}).get(args.metric)
            f5 = c["fold"].get((arm, A), {}).get(args.metric)
            g5 = c["eff"].get((A, arm))
            if None in (f0, f5, g5):
                continue
            pt[arm] = (float(g5), float(f5), float(f0))
        if len(pt) != 2:
            continue
        for arm, col in ((False, NAIVE), (True, CORR)):
            _g5, _f5, f0 = pt[arm]
            ax.scatter([0.0], [f0], s=40, facecolor=style.SURFACE, edgecolor=col,
                       linewidth=1.6, zorder=4)
        (gn, fn, _), (gc, fc, _) = pt[False], pt[True]
        ax.annotate("", xy=(gc, fc), xytext=(gn, fn),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.55",
                                    color=style.SECONDARY, lw=2.0, alpha=0.75,
                                    shrinkA=7, shrinkB=7))
        ax.scatter([gn], [fn], s=78, color=NAIVE, edgecolor=style.SURFACE,
                   linewidth=1.4, zorder=5)
        ax.scatter([gc], [fc], s=78, color=CORR, edgecolor=style.SURFACE,
                   linewidth=1.4, zorder=5)
        ax.annotate(f"{c['cover']:.0f}% rewritten", (gc, fc), xytext=(0, 13),
                    textcoords="offset points", ha="center", color=style.INK,
                    fontsize=9)

    mlab = "pLDDT" if args.metric == "plddt" else "pTM"
    ax.set_xlabel(f"property gained ({PROP_LABEL[args.property]})",
                  color=style.INK, fontsize=10)
    ax.set_ylabel(f"foldability (clean {mlab})", color=style.INK, fontsize=10)

    # Lower panel: the same four budgets against the thing that orders them. The
    # hollow alpha=0 series is the decoding loop's own cost, with no steering in it,
    # so the gap between hollow and filled is what the steering added on top.
    xs = [c["cover"] for c in cells]
    for arm, col, nm in ((False, NAIVE, "naive"), (True, CORR, "corrected")):
        f0 = [c["fold"].get((arm, 0.0), {}).get(args.metric) for c in cells]
        f5 = [c["fold"].get((arm, A), {}).get(args.metric) for c in cells]
        axc.plot(xs, f0, color=col, lw=1.2, ls=(0, (2, 2)), alpha=0.6, zorder=2)
        axc.scatter(xs, f0, s=40, facecolor=style.SURFACE, edgecolor=col,
                    linewidth=1.6, zorder=4)
        axc.plot(xs, f5, color=col, lw=1.8, zorder=3)
        axc.scatter(xs, f5, s=52, color=col, edgecolor=style.SURFACE,
                    linewidth=1.1, zorder=5)
    axc.set_xlabel("rewriting: distinct residues rewritten (%)", color=style.INK,
                   fontsize=10)
    axc.set_ylabel(f"foldability (clean {mlab})", color=style.INK, fontsize=10)

    proxies = [Line2D([], [], color=NAIVE, lw=2.0, marker="o", ms=5, label="naive"),
               Line2D([], [], color=CORR, lw=2.0, marker="o", ms=5,
                      label="with the GLP correction"),
               Line2D([], [], color=style.MUTED, lw=0, marker="o", ms=6,
                      markerfacecolor=style.SURFACE, markeredgewidth=1.6,
                      label=r"$\alpha{=}0$ (no steering)"),
               Line2D([], [], color=style.MUTED, lw=2.0, marker="o", ms=5,
                      label=r"$\alpha{=}5$ (steered)")]
    fig.legend(handles=proxies, loc="lower center", bbox_to_anchor=(0.5, -0.005),
               ncol=2, frameon=False, fontsize=8.5, handlelength=1.6,
               columnspacing=1.4, labelcolor=style.INK)
    fig.tight_layout(rect=(0, 0.085, 1, 1), h_pad=2.0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=style.SURFACE)
    print(f"wrote {out}  ({args.host}, {args.property}, 1B prior, no replacement)")
    for c in cells:
        a0n = c["fold"].get((False, 0.0), {}).get(args.metric)
        a0c = c["fold"].get((True, 0.0), {}).get(args.metric)
        f5n = c["fold"].get((False, 5.0), {}).get(args.metric)
        f5c = c["fold"].get((True, 5.0), {}).get(args.metric)
        print(f"  {c['cover']:5.1f}% rewritten | a0 {a0n:5.1f}/{a0c:5.1f}  "
              f"a5 {f5n:5.1f}/{f5c:5.1f} (nv/co) | gain "
              f"{c['eff'].get((5.0, False)):+.3f}/{c['eff'].get((5.0, True)):+.3f}")


if __name__ == "__main__":
    main()
