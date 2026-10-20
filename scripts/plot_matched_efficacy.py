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
import csv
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
                r["init_sequence_id"], {"up": [], "down": [], "pl": [], "loss": []})
            slot[r["direction"]].append(
                float(r["delta_gravy"])
                - base[(r["init_sequence_id"], r["direction"], arm)])
            if r["_plddt"]:
                slot["pl"].append(float(r["_plddt"]))
            # GLP diffusion loss, kept per init so it can be PAIRED across arms later.
            # Only the paired difference is ever reported: SS19.3 bans the absolute
            # value as a quality metric, and on this figure's own settings it ranks
            # the arms backwards in 4 of 5 levels, because heavier rewriting lowers it
            # (naive at 89% coverage scores the best absolute loss in the whole grid).
            if r.get("diffusion_loss"):
                try:
                    slot["loss"].append(float(r["diffusion_loss"]))
                except ValueError:
                    pass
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


def loss_gap(cell_alpha, sample):
    """Paired corrected-minus-naive GLP loss for one (cell, alpha).

    Paired on the starting protein: both arms ran the same protein through the same
    setting and differ only in whether the corrector executed, so everything the
    absolute value is confounded by -- the protein, and how much of it was rewritten
    -- cancels in the difference. Negative means the correction moved the final
    activations toward what the prior calls typical, which is what it claims to do.
    This is the only form SS19.3 permits.
    """
    naive, corr = cell_alpha[False], cell_alpha[True]
    diffs = []
    for i in sample:
        a, b = naive.get(i), corr.get(i)
        if a and b and a["loss"] and b["loss"]:
            diffs.append(statistics.mean(b["loss"]) - statistics.mean(a["loss"]))
    return statistics.mean(diffs) if diffs else None


def load_diagnostic(path, alphas):
    """{alpha: (pre, post, paired pre-post, its 95% half-width)} plus the baseline.

    Rows are paired on sample_idx: the same activation, steered, then corrected.
    """
    by = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            by[(r["alpha"], truthy(r["corrected"]))][int(r["sample_idx"])] = float(
                r["diffusion_loss"])
    out = {"baseline": statistics.mean(by[("baseline", False)].values())}
    for a in alphas:
        pre, post = by[(str(a), False)], by[(str(a), True)]
        d = [pre[i] - post[i] for i in pre if i in post]
        out[a] = (statistics.mean(pre.values()), statistics.mean(post.values()),
                  statistics.mean(d), 1.96 * statistics.stdev(d) / len(d) ** 0.5)
    return out


def draw_diagnostic(ax, diag, pre_c, post_c):
    """One row per alpha: steered (open) -> one correction pass (filled), on GLP loss."""
    ax.set_facecolor(style.SURFACE)
    ax.grid(False)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(style.GRID)
    ax.tick_params(colors=style.MUTED, labelsize=6.2, length=0, pad=2)
    alphas = [a for a in diag if a != "baseline"]
    base = diag["baseline"]
    ax.axvline(base, color=style.BASELINE, lw=1.0, ls=(0, (3, 2.5)), zorder=1)
    ax.text(base, len(alphas) - 0.35, "unsteered", color=style.MUTED, fontsize=6,
            ha="center", va="bottom")
    for y, a in enumerate(alphas):
        pre, post, d, hw = diag[a]
        ax.annotate("", xy=(post, y), xytext=(pre, y), zorder=3,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                                    color=style.MUTED, lw=0.9, shrinkA=3, shrinkB=3))
        ax.scatter([pre], [y], s=16, facecolors=style.SURFACE, edgecolors=pre_c,
                   lw=1.0, zorder=4)
        ax.scatter([post], [y], s=16, color=post_c, lw=0, zorder=4)
        frac = d / (pre - base)
        ax.text(max(pre, post) + 0.03, y,
                f"$-${d:.2f}  ({frac:.0%} of the excess)",
                color=style.INK, fontsize=6, ha="left", va="center")
        print(f"  operator a={a:g}: pre {pre:.3f} -> post {post:.3f}  "
              f"(baseline {base:.3f}; paired {d:+.3f} +/- {hw:.3f}; {frac:.0%} of excess)")
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([f"$\\alpha{{=}}{a:g}$" for a in alphas], color=style.INK,
                       fontsize=6.5)
    ax.set_ylim(-0.6, len(alphas) - 0.1)
    lo = min(min(diag[a][1] for a in alphas), base)
    hi = max(diag[a][0] for a in alphas)
    ax.set_xlim(lo - 0.08, hi + 0.75)
    ax.set_xlabel("GLP loss of the activation (steered $\\rightarrow$ one correction pass)",
                  color=style.INK, fontsize=7, labelpad=3)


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
    # Out to the largest gain any gated setting reaches (GLP +2.035 at 5x20%), not to
    # a round number. The naive curve simply ENDS at +1.330: past that it cannot buy
    # more change without wrecking composition, and a curve that stops is the honest
    # way to show a method running out of range.
    fine = [0.025 * i for i in range(83)]                 # 0.000 .. 2.050
    levels = sorted(set(fine) | {t for t, _ in TARGETS})

    def frontier(sample):
        """{arm: {level: (plddt, coverage)}} for one (re)sample of the starts."""
        st = {k: cell_stats(data[k[0]][k[1]][k[2]], sample) for k in keys}
        out = {}
        for arm in (False, True):
            # Carry the winning cell and alpha, not just its numbers: the GLP-loss
            # panel has to look up the paired gap for whichever setting won here.
            pts = [(s_[0], s_[1], cover[k[0]] * 100, k[0], k[1])
                   for k, s_ in st.items() if k[2] == arm and s_]
            row = {}
            for L in levels:
                cand = [t[1:] for t in pts if t[0] >= L]
                row[L] = max(cand, key=lambda t: t[0]) if cand else None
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

    # Two panels side by side at full page width. Stacked, the reader had to jump
    # between panels to pair a cost with its setting and the lower one was squeezed
    # flat; as marker area on one curve it was unreadable. Side by side, both panels
    # keep a full-height y axis and share one x meaning, so a vertical read at any
    # effect level gives the cost on the left and the setting that paid it on the
    # right.
    plt.rcParams.update({"font.size": 7})
    # The third panel is the operator measured on its own, and it gets its OWN axis on
    # purpose: off_manifold_diagnostic.csv runs one correction pass on the same 2000
    # steered activations before any generation, so it is identical in every cell and
    # cannot vary along the effect axis above. It answers a different question -- what
    # the prior does to an activation -- and the panels above report what survives the
    # decoding loop. Neither is meant to explain the other.
    diag = load_diagnostic(STEER_ROOT / AUTO_CELLS[(30, 0.10)]
                           / "off_manifold_diagnostic.csv", alphas)
    figp = plt.figure(figsize=(3.4, 4.35), facecolor=style.SURFACE)
    gs = figp.add_gridspec(3, 1, height_ratios=[1.6, 1.0, 0.62], hspace=0.16)
    axL = figp.add_subplot(gs[0])
    axR = figp.add_subplot(gs[1], sharex=axL)
    axD = figp.add_subplot(gs[2])
    plt.setp(axL.get_xticklabels(), visible=False)
    for ax in (axL, axR):
        ax.set_facecolor(style.SURFACE)
        # No gridlines. With three stacked panels the rules dominated the ink and the
        # curves read as a texture; the tick labels carry the scale on their own.
        # Explicitly off: style.apply_style() turns the grid ON in rcParams, so simply
        # not calling ax.grid(True) leaves it drawn.
        ax.grid(False)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(style.GRID)
        ax.tick_params(colors=style.MUTED, labelsize=6.2, length=0, pad=2)
        ax.set_xlim(0.0, levels[-1])
        ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])

    # A level is eligible only where BOTH observed frontiers exist. Past the naive
    # arm's reach (+1.330) the bootstrap still produces a gap, because a minority of
    # resamples happen to let naive get that far -- and it came out "significant" at
    # 1.95, on a stretch where the naive curve is not even drawn. That is an artifact
    # of resampling, not a result.
    sig = [L for L in levels
           if gap_lo[L] is not None and gap_lo[L] > 0
           and obs[False][L] is not None and obs[True][L] is not None]

    if nat_plddt:
        axL.axhline(nat_plddt, color=style.BASELINE, lw=1.0, ls=(0, (3, 2.5)),
                    zorder=2)
        axL.text(0.0, nat_plddt + 0.6, "starting proteins", color=style.MUTED,
                 fontsize=6, ha="left", va="bottom")

    for arm, col, name in ((False, NAIVE_C, "no prior"),
                           (True, CORR_C, "GLP prior")):
        xs = [L for L in levels if obs[arm][L]]
        ys = [obs[arm][L][0] for L in xs]
        lo = [band[arm][L][0] for L in xs if band[arm][L]]
        hi = [band[arm][L][1] for L in xs if band[arm][L]]
        if len(lo) == len(xs):
            axL.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0, zorder=2)
        axL.plot(xs, ys, color=col, lw=1.1, zorder=4,
                 solid_joinstyle="round", solid_capstyle="round", label=name)
        axR.plot(xs, [obs[arm][L][1] for L in xs], color=col, lw=1.1, zorder=4,
                 solid_joinstyle="round", solid_capstyle="round")

    leg = axL.legend(frameon=False, fontsize=6.5, loc="lower left",
                     bbox_to_anchor=(0.0, 0.10), handlelength=1.3,
                     handletextpad=0.5, borderpad=0.0, labelspacing=0.3)
    for t in leg.get_texts():
        t.set_color(style.INK)

    if sig:
        # CONTIGUOUS RUNS, not min-to-max. A single bar spanning the first and last
        # significant level claims significance for everything between them, which
        # became plainly false once the axis was extended: the significant levels are
        # a block at the left plus strays further out.
        y0 = axL.get_ylim()[0]
        step = levels[1] - levels[0]
        runs, cur = [], [sig[0], sig[0]]
        for L in sig[1:]:
            if L - cur[1] <= step * 1.5:
                cur[1] = L
            else:
                runs.append(tuple(cur)); cur = [L, L]
        runs.append(tuple(cur))
        for lo_, hi_ in runs:
            axL.plot([lo_, hi_ + step], [y0, y0], color=style.SECONDARY, lw=1.8,
                     solid_capstyle="butt", zorder=6, clip_on=False)
        axL.text(runs[0][1] + step + 0.03, y0, "prior ahead (95% CI)",
                 color=style.SECONDARY, fontsize=6, ha="left", va="center")
        print("  significant runs: " + ", ".join(f"{a:.2f}-{b:.2f}" for a, b in runs))

    axL.set_ylabel("fold confidence (pLDDT)", color=style.INK, fontsize=7,
                   labelpad=2)
    axR.set_ylim(0, 100)
    axR.set_yticks([0, 25, 50, 75, 100])
    axR.set_ylabel("protein rewritten (%)", color=style.INK,
                   fontsize=7, labelpad=2)

    axR.set_xlabel("property change required  ($\\Delta$GRAVY, up $-$ down)",
                   color=style.INK, fontsize=7.5, labelpad=3)
    draw_diagnostic(axD, diag, NAIVE_C, CORR_C)
    figp.tight_layout(pad=0.35)
    # tight_layout ignores the gridspec hspace; the operator panel has its own x axis
    # and needs the gap for the label above it.
    pos = axD.get_position()
    axD.set_position([pos.x0, pos.y0 - 0.035, pos.width, pos.height])
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    figp.savefig(outp, dpi=400, facecolor=style.SURFACE, bbox_inches="tight")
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
