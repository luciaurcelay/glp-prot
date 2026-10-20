#!/usr/bin/env python
"""Does the GLP prior earn its place? One panel, read as four sentences.

Every arm-vs-arm number in the grid figures compares the two arms at a matched
SETTING (same rounds, same mask, same alpha). That is the wrong comparison for a claim
about the method, because the naive arm has knobs too: it can buy more property gain
by spending more coverage. The question is what it costs to reach the SAME gain.

The first version of this figure answered that with two line panels -- each arm's
Pareto frontier over a continuous gain axis, plus bootstrap bands. It was correct and
unreadable: the frontier is a step function, the bands overlapped into mush, and the
y-axis ("best foldability REACHABLE") asked the reader to hold an optimisation in
their head before they could read a number.

This version picks four concrete targets and makes each one a row, so the figure reads
as four sentences of the form: "to move the property this much, naive rewrites X% of
the residues and lands at pLDDT P; the prior rewrites Y% and lands at Q." Everything
the line version carried is still here -- effect size, both arms, the mechanism, and
the significance -- but as a value per row rather than a shape to decode.

The mechanism is on the dots themselves (the % rewritten), because it is the reason
the result exists: the prior reaches a given gain at roughly half the edit budget, and
foldability is governed by that budget. The prior does not protect the protein, it
lets you touch it less.

Significance is a per-row verdict in the right margin, from a bootstrap over the 20
held-out starting proteins resampled coherently across every cell. The frontier is a
MAX over ~24 noisy cell means and so is biased upward; resampling inits is what keeps
that honest. Rows where the interval spans zero say so in plain words, because with
20 inits that is a statement about n, not about the method.

Usage:
    python scripts/plot_matched_efficacy.py \
        --natural runs/uniref50_500m_4096_d24_steering/natural_starts_hydro
"""
from __future__ import annotations

import argparse
import random
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from glp_plm.experiments import style
from analyze_rounds_mask_grid import AUTO_CELLS, STEER_ROOT, load_cell, summarise, truthy
from glp_plm.eval.steering_properties import is_degenerate_sequence

NAIVE, CORR = "#2a78d6", "#c2521f"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
GOOD, WARN = "#13815a", "#9a6b00"
FLAG_MARGIN = 6.0
TARGETS = [(0.25, "a small shift"), (0.50, "a moderate shift"),
           (0.75, "a large shift"), (1.00, "a very large shift")]


def load(alphas):
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    comp, cover = {}, {}
    for (k, f), leaf in sorted(AUTO_CELLS.items()):
        d = STEER_ROOT / leaf
        if not d.is_dir():
            continue
        rows = load_cell(d)
        if not rows or "delta_gravy" not in rows[0]:
            continue
        tag = f"{k}×{f*100:g}%"
        cover[tag] = 1.0 - (1.0 - f) ** k
        base = {(r["init_sequence_id"], r["direction"], truthy(r["corrected"])):
                float(r["delta_gravy"]) for r in rows if float(r["alpha"]) == 0.0}
        for r in rows:
            a = float(r["alpha"])
            if a not in alphas or is_degenerate_sequence(r["sequence"]):
                continue
            arm = truthy(r["corrected"])
            if (r["init_sequence_id"], r["direction"], arm) not in base:
                continue
            slot = data[tag][a][arm].setdefault(
                r["init_sequence_id"], {"up": [], "down": [], "pl": []})
            slot[r["direction"]].append(
                float(r["delta_gravy"])
                - base[(r["init_sequence_id"], r["direction"], arm)])
            if r["_plddt"]:
                slot["pl"].append(float(r["_plddt"]))
            if r.get("composition_distance"):
                comp.setdefault((tag, a, arm), []).append(
                    float(r["composition_distance"]))
    return data, {k: statistics.mean(v) for k, v in comp.items()}, cover


def cell_stats(d, sample):
    up, dn, pl = [], [], []
    for i in sample:
        s = d.get(i)
        if s:
            up += s["up"]; dn += s["down"]; pl += s["pl"]
    if not up or not dn or not pl:
        return None
    return statistics.mean(up) - statistics.mean(dn), statistics.mean(pl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="1,5")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--natural", help="folded natural-starts dir (the pLDDT reference)")
    ap.add_argument("--out", default="docs/figures/matched_efficacy.png")
    args = ap.parse_args()
    random.seed(0)

    alphas = tuple(float(a) for a in args.alphas.split(","))
    data, comp, cover = load(alphas)
    cut = statistics.median(comp.values()) + FLAG_MARGIN
    inits = sorted({i for t in data for a in data[t] for arm in data[t][a]
                    for i in data[t][a][arm]})
    keys = [(t, a, arm) for t in data for a in alphas
            for arm in data[t].get(a, {}) if comp.get((t, a, arm), 0) <= cut]
    excluded = [(t, a, arm) for t in data for a in alphas
                for arm in data[t].get(a, {}) if comp.get((t, a, arm), 0) > cut]
    n_corr = sum(1 for *_, arm in excluded if arm)

    nat_plddt = None
    if args.natural:
        nat_plddt = summarise(Path(args.natural), "delta_gravy")["plddt"]

    # Two outputs from one set of numbers: the paper figure (a continuous frontier
    # over the whole gain axis) and the row chart kept for internal reading. They must
    # never disagree, which is why neither is recomputed from scratch.
    # From 0, not from 0.2. The left end is not padding: at zero required change the
    # frontier is simply the best-folding setting either arm has, so the curves start
    # together at a real, measured origin and the reader sees the whole descent rather
    # than being dropped into the middle of it.
    fine = [0.025 * i for i in range(51)]                 # 0.000 .. 1.250
    levels = sorted(set(fine) | {t for t, _ in TARGETS})

    def frontier(sample):
        """{arm: {level: (plddt, coverage)}} for one (re)sample of the starts."""
        st = {k: cell_stats(data[k[0]][k[1]][k[2]], sample) for k in keys}
        out = {}
        for arm in (False, True):
            pts = [(s_[0], s_[1], cover[k[0]] * 100)
                   for k, s_ in st.items() if k[2] == arm and s_]
            row = {}
            for L in levels:
                cand = [(p_, c_) for g_, p_, c_ in pts if g_ >= L]
                row[L] = max(cand) if cand else None
            out[arm] = row
        return out

    obs = frontier(inits)
    boot = [frontier([random.choice(inits) for _ in inits])
            for _ in range(args.n_boot)]

    band, gap_lo = {False: {}, True: {}}, {}
    for L in levels:
        for arm in (False, True):
            v = sorted(b[arm][L][0] for b in boot if b[arm][L])
            band[arm][L] = (v[int(0.025 * (len(v) - 1))],
                            v[int(0.975 * (len(v) - 1))]) if v else None
        g = sorted(b[True][L][0] - b[False][L][0] for b in boot
                   if b[True][L] and b[False][L])
        gap_lo[L] = g[int(0.025 * (len(g) - 1))] if g else None

    # ---------------- the paper figure -------------------------------------
    # Sized for a single ICML column at 1:1, so nothing is scaled down on import and
    # the type stays at the size it was chosen at. No title: the caption carries the
    # claim, and a title duplicated into the caption is how the two drift apart.
    # Colours, surface and grid all come from glp_plm.experiments.style, which is
    # what every other figure in the paper uses. Two things that matters for:
    # identity and consistency. The arm colours are NOT a local choice --
    # STEERING_ARM_COLORS already fixes naive=orange, corrected=pink, and picking
    # them freshly here would have swapped the two arms' identity against every other
    # steering figure. Significance is marked in a neutral, never a third hue: the
    # palette is deliberately two hue families, and green would read as a third
    # entity rather than as an annotation.
    style.apply_style()
    NAIVE_C = style.steering_arm_color(False)
    CORR_C = style.steering_arm_color(True)
    plt.rcParams.update({"font.size": 7.5})

    # Two stacked panels on a shared x. The top one alone was asked what alpha and
    # what coverage produced each point, and could not answer: every point on the
    # frontier comes from a DIFFERENT setting, and the figure showed none of them.
    # Alpha turns out not to need an axis -- it is 5 at 51/51 levels on the GLP
    # frontier and 49/51 on the naive one (alpha=1 wins only at the two leftmost
    # levels, where almost no change is asked for) -- so the caption states it and the
    # panel shows the knob that does move.
    figp, (axp, axc) = plt.subplots(
        2, 1, figsize=(3.4, 3.1), facecolor=style.SURFACE, sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0], "hspace": 0.16})
    for ax in (axp, axc):
        ax.set_facecolor(style.SURFACE)
        ax.grid(True, axis="y", color=style.GRID, lw=0.6, alpha=1.0)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=6.5, length=0, pad=3)

    sig = [L for L in levels if gap_lo[L] is not None and gap_lo[L] > 0]

    if nat_plddt:
        axp.axhline(nat_plddt, color=style.BASELINE, lw=1.0, ls=(0, (3, 2.5)),
                    zorder=2)
        # Left end: the legend owns the upper right, and this label landed on top of
        # it there. The curves start high on the left, so the label sits just above
        # the rule where there is clear space.
        axp.text(0.0, nat_plddt + 0.7, "starting proteins", color=style.MUTED,
                 fontsize=6.3, ha="left", va="bottom")

    # Continuous lines, and the bootstrap bands are NOT drawn here. They are still
    # computed -- the row chart and the printed numbers use them -- but a 20-protein
    # interval is about to be replaced by one from a larger run, and a band that is
    # going to move is worse than no band while the figure is provisional.
    # THIS MUST COME BACK BEFORE SUBMISSION: a frontier is a max over noisy cells, so
    # without an interval the reader cannot tell the gap from the selection bias.
    for arm, col, name in ((False, NAIVE_C, "no prior"),
                           (True, CORR_C, "GLP prior")):
        xs = [L for L in levels if obs[arm][L]]
        ys = [obs[arm][L][0] for L in xs]
        axp.plot(xs, ys, color=col, lw=1.3, zorder=4,
                 solid_joinstyle="round", solid_capstyle="round", label=name)

    # Dropped just below the top so the natural-starts rule does not run through the
    # legend's first entry.
    leg = axp.legend(frameon=False, fontsize=7, loc="upper right",
                     bbox_to_anchor=(1.0, 0.94),
                     handlelength=1.5, handletextpad=0.6, borderpad=0.0,
                     labelspacing=0.35)
    for t in leg.get_texts():
        t.set_color(style.INK)

    # Lower panel: the setting behind each point of the upper one. This is the
    # mechanism rather than a second result -- foldability is governed by how much of
    # the protein gets rewritten, so the gap above is the gap below, seen from the
    # other side.
    for arm, col in ((False, NAIVE_C), (True, CORR_C)):
        xs = [L for L in levels if obs[arm][L]]
        ys = [obs[arm][L][1] for L in xs]
        axc.plot(xs, ys, color=col, lw=1.3, zorder=4,
                 solid_joinstyle="round", solid_capstyle="round")
    axc.set_ylim(0, 100)
    axc.set_yticks([0, 50, 100])
    # One line, not two: the two-line version was wider than the margin tight_layout
    # reserved for it and the first line was clipped off the canvas.
    axc.set_ylabel("% rewritten", color=style.INK, fontsize=7.5, labelpad=3)

    axp.set_xlim(0.0, levels[-1])
    axc.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    axc.set_xlabel("property change required  ($\\Delta$GRAVY, up $-$ down)",
                   color=style.INK, fontsize=7.5, labelpad=3)
    axp.set_ylabel("fold confidence kept  (pLDDT)", color=style.INK, fontsize=7.5,
                   labelpad=3)
    figp.tight_layout(pad=0.35)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    figp.savefig(outp, dpi=400, facecolor=style.SURFACE)
    plt.close(figp)
    print(f"wrote {outp}  (paper, single column, {len(sig)} of {len(levels)} "
          f"levels significant)")
    plt.rcParams.update({"font.size": 10.0})

    # ---------------- the row chart, for reading internally ----------------
    fig, ax = plt.subplots(figsize=(12.4, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="x", color=GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10)

    if nat_plddt:
        ax.axvline(nat_plddt, color=INK2, lw=1.2, ls="--", zorder=2)
        ax.text(nat_plddt + 0.4, len(TARGETS) - 0.35,
                f"real proteins\n({nat_plddt:.0f})", color=INK2, fontsize=9,
                va="top", ha="left")

    for i, (L, name) in enumerate(TARGETS):
        y = len(TARGETS) - 1 - i
        n, c = obs[False][L], obs[True][L]
        if n is None or c is None:
            continue
        ax.plot([n[0], c[0]], [y, y], color="#b9b8b4", lw=3.0, zorder=2,
                solid_capstyle="round")
        ax.scatter([n[0]], [y], s=150, facecolors=SURFACE, edgecolors=NAIVE,
                   lw=2.4, zorder=4)
        ax.scatter([c[0]], [y], s=150, color=CORR, zorder=4)
        ax.annotate(f"rewrites {n[1]:.0f}%", (n[0], y), textcoords="offset points",
                    xytext=(0, -20), color=NAIVE, fontsize=9.5, ha="center")
        ax.annotate(f"rewrites {c[1]:.0f}%", (c[0], y), textcoords="offset points",
                    xytext=(0, -20), color=CORR, fontsize=9.5, ha="center",
                    fontweight="bold")
        ax.annotate(f"{n[0]:.0f}", (n[0], y), textcoords="offset points",
                    xytext=(0, 12), color=NAIVE, fontsize=10, ha="center",
                    fontweight="bold")
        ax.annotate(f"{c[0]:.0f}", (c[0], y), textcoords="offset points",
                    xytext=(0, 12), color=CORR, fontsize=10, ha="center",
                    fontweight="bold")
        ok = gap_lo[L] is not None and gap_lo[L] > 0
        g = sorted(b[True][L][0] - b[False][L][0] for b in boot
                   if b[True][L] and b[False][L])
        hi = g[int(0.975 * (len(g) - 1))]
        ax.annotate(f"+{c[0]-n[0]:.1f} pLDDT   [{gap_lo[L]:+.1f}, {hi:+.1f}]",
                    (1.005, y), xycoords=("axes fraction", "data"),
                    color=INK if ok else INK2, fontsize=9.5, va="center",
                    fontweight="bold" if ok else "normal")
        ax.annotate("real effect" if ok else "not established (n=20)",
                    (1.005, y - 0.26), xycoords=("axes fraction", "data"),
                    color=GOOD if ok else WARN, fontsize=8.8, va="center")

    ax.set_yticks(range(len(TARGETS)))
    ax.set_yticklabels([f"{name}\n($\\Delta$gravy {t:.2f})"
                        for t, name in reversed(TARGETS)], color=INK, fontsize=10)
    ax.set_ylim(-0.6, len(TARGETS) - 0.3)
    ax.set_xlabel("how well the protein still folds afterwards  (clean pLDDT)",
                  color=INK, fontsize=11)
    ax.scatter([], [], s=150, facecolors=SURFACE, edgecolors=NAIVE, lw=2.4,
               label="without the prior (naive)")
    ax.scatter([], [], s=150, color=CORR, label="with the GLP prior")
    ax.legend(frameon=False, fontsize=10, labelcolor=INK2, loc="lower left",
              bbox_to_anchor=(0.0, -0.22), ncols=2)
    fig.suptitle("To move the property by the SAME amount, the prior rewrites about "
                 "half as much", color=INK, fontsize=13, x=0.012, ha="left", y=1.02)
    fig.text(0.012, 0.965,
             "internal view; the paper figure is the continuous frontier.  "
             f"{len(excluded)} operating points excluded for wrecked composition "
             f"(>{cut:.0f}pp from natural), {n_corr} of them from the prior.",
             color=INK2, fontsize=9.5, ha="left", va="top")
    outr = outp.with_name(outp.stem + "_rows" + outp.suffix)
    fig.savefig(outr, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {outr}  (internal)")
    for L, name in TARGETS:
        n, c = obs[False][L], obs[True][L]
        if n and c:
            print(f"  {name:>18} ({L:.2f}): naive {n[0]:.1f} @ {n[1]:.0f}%   "
                  f"corrected {c[0]:.1f} @ {c[1]:.0f}%   gap {c[0]-n[0]:+.1f}")


if __name__ == "__main__":
    main()
