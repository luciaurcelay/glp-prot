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

    levels = [t for t, _ in TARGETS]

    def best(sample, arm, level, want_cover=False):
        out = None
        for t, a, ar in keys:
            if ar != arm:
                continue
            st = cell_stats(data[t][a][ar], sample)
            if st and st[0] >= level:
                val = (st[1], cover[t] * 100, t, a)
                if out is None or val[0] > out[0]:
                    out = val
        return out

    obs = {(arm, L): best(inits, arm, L) for arm in (False, True) for L in levels}
    boots = {L: [] for L in levels}
    for _ in range(args.n_boot):
        smp = [random.choice(inits) for _ in inits]
        stats = {k: cell_stats(data[k[0]][k[1]][k[2]], smp) for k in keys}
        for L in levels:
            pair = []
            for arm in (False, True):
                cand = [s[1] for k, s in stats.items() if k[2] == arm and s and s[0] >= L]
                pair.append(max(cand) if cand else None)
            if pair[0] is not None and pair[1] is not None:
                boots[L].append(pair[1] - pair[0])

    fig, ax = plt.subplots(figsize=(12.4, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="x", color=GRID, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10)

    if nat_plddt:
        ax.axvline(nat_plddt, color=INK2, lw=1.2, ls="--", zorder=2)
        ax.text(nat_plddt + 0.4, len(TARGETS) - 0.35,
                f"real proteins\n({nat_plddt:.0f})", color=INK2, fontsize=9,
                va="top", ha="left")

    for i, (L, name) in enumerate(TARGETS):
        y = len(TARGETS) - 1 - i
        n, c = obs[(False, L)], obs[(True, L)]
        if n is None or c is None:
            continue
        ax.plot([n[0], c[0]], [y, y], color="#b9b8b4", lw=3.0, zorder=2,
                solid_capstyle="round")
        ax.scatter([n[0]], [y], s=150, facecolors=SURFACE, edgecolors=NAIVE,
                   lw=2.4, zorder=4)
        ax.scatter([c[0]], [y], s=150, color=CORR, zorder=4)
        # The mechanism, on the dot that owns it: how much had to be rewritten.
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
        g = sorted(boots[L])
        lo, hi = g[int(0.025 * (len(g) - 1))], g[int(0.975 * (len(g) - 1))]
        ok = lo > 0
        ax.annotate(f"+{c[0]-n[0]:.1f} pLDDT   [{lo:+.1f}, {hi:+.1f}]",
                    (1.005, y), xycoords=("axes fraction", "data"),
                    color=INK if ok else INK2, fontsize=9.5, va="center",
                    fontweight="bold" if ok else "normal")
        ax.annotate("real effect" if ok else "not established (n=20)",
                    (1.005, y - 0.26), xycoords=("axes fraction", "data"),
                    color=GOOD if ok else WARN, fontsize=8.8, va="center")

    ax.set_yticks(range(len(TARGETS)))
    ax.set_yticklabels([f"{name}\n(Δgravy {t:.2f})"
                        for t, name in reversed(TARGETS)],
                       color=INK, fontsize=10)
    ax.set_ylim(-0.6, len(TARGETS) - 0.3)
    ax.set_xlabel("how well the protein still folds afterwards  (clean pLDDT)",
                  color=INK, fontsize=11)

    ax.scatter([], [], s=150, facecolors=SURFACE, edgecolors=NAIVE, lw=2.4,
               label="without the prior (naive)")
    ax.scatter([], [], s=150, color=CORR, label="with the GLP prior")
    ax.legend(frameon=False, fontsize=10, labelcolor=INK2, loc="lower left",
              bbox_to_anchor=(0.0, -0.22), ncols=2)

    fig.suptitle("To move the property by the SAME amount, the prior rewrites about "
                 "half as much — and so breaks the protein less",
                 color=INK, fontsize=13, x=0.012, ha="left", y=1.02)
    fig.text(0.012, 0.965,
             "each row fixes the effect and asks what it costs; intervals are 95% "
             "bootstrap over the 20 held-out starting proteins.  "
             f"{len(excluded)} operating points excluded for wrecked composition "
             f"(>{cut:.0f}pp from natural), {n_corr} of them from the prior.",
             color=INK2, fontsize=9.5, ha="left", va="top")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")
    for L, name in TARGETS:
        n, c = obs[(False, L)], obs[(True, L)]
        if n and c:
            print(f"  {name:>18} ({L:.2f}): naive {n[0]:.1f} @ {n[1]:.0f}% ({n[2]} "
                  f"a{n[3]:g})   corrected {c[0]:.1f} @ {c[1]:.0f}% ({c[2]} a{c[3]:g})")


if __name__ == "__main__":
    main()
