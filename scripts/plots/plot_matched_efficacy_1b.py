#!/usr/bin/env python
"""The six configurations of the 1B cell on the efficacy x foldability plane, per host.

Both axes are on their own scale -- pLDDT 0-100, efficacy in GRAVY units -- but the
pLDDT interval is NOT that mean's own spread. Between-protein variance on absolute pLDDT
is ~5 points and would draw six intervals overlapping everything, including a 5-point
paired difference that is real: so each point's bar is the 95% CI of its PAIRED
difference from `naive + random` (Huang et al.'s own generation procedure), re-centred on
that configuration's absolute mean. The reference therefore has no bar, and its level is
drawn as a line. Read a bar as "how far this configuration is from the line, and how
sure", never as "where this configuration's proteins fall".

Both directions are in every number: 20 held-out starts at GRAVY ~-0.9 steered toward
hydrophobic and 20 at ~+0.3 steered toward hydrophilic, the down direction sign-flipped so
both count as success (n=39 pairs survive the intersection across arms: 20 up, 19 down).

The companion to `plot_property_forest_1b.py`, which ranks the same six configurations on
the property axis alone and prints pLDDT at the margin. The forest cannot show the one
thing the GPS-0 claim rests on: that `corrected + off_manifold` and `corrected + random`
sit at the SAME efficacy and at different foldability. On a plane that is the vertical gap
between two points at one x, which is what this draws.

Same cell, same estimand, same resamples as the forest: R8xT4, gravy, the 1B prior, both
hosts, alpha=5 by default, 20 held-out starts a direction, each alpha row differenced
against its OWN arm's alpha=0 row on the SAME init protein, down sign-flipped. Both axes
carry a 95% interval from ONE coherent bootstrap of the shared inits, so the gap between
two points stays paired on proteins.

What the figure states, and what it does not. It plots where each configuration lands; it
does not label a winner. "At matched efficacy" is a claim about ONE pair whose efficacy
interval covers zero -- that pair is drawn with a connector and its two deltas printed.
Any other vertical comparison on this plane is NOT at matched efficacy and the x positions
say so.

Usage:
    python scripts/plots/plot_matched_efficacy_1b.py
    python scripts/plots/plot_matched_efficacy_1b.py --metric ptm --alpha 3 --ungated
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402
from glp_plm.experiments import style  # noqa: E402
from plot_property_forest_1b import HOSTS, RULES, ci, load, per_init  # noqa: E402

# (arm, rule, published name, marker, where the label sits relative to the point)
POINTS = [
    ("naive", "random", "AS (Huang)", "o", (0, -16)),
    ("naive", "relatedness", "ASPO (Huang)", "s", (0, -16)),
    ("naive", "off_manifold", None, "D", (0, -16)),
    ("corrected", "random", None, "o", (0, 12)),
    ("corrected", "relatedness", None, "s", (0, -16)),
    ("corrected", "off_manifold", "GPS-0", "D", (0, 12)),
]
# Colour encodes the RULE, lightness the arm: the two axes of the 2x3 design are the two
# channels, so a reader finds "the blue pair" or "the dark points" without the legend.
# `off_manifold` is shown as `density` -- it is the GLP's own density, and the flag name
# reads as a judgement it does not make. The flag is unchanged.
# The star: the held-out natural proteins each run generates FROM, folded as they are --
# no sampling rounds, no steering, no prior. NOT the alpha=0 cell, which has already been
# through the whole decoding loop. Each host steers a different contrast and so a
# different start set, so each panel needs its own (§13, "baseline discipline": the two
# directions' sets differ from each other too, which is why this is taken over the same
# (direction, init) pairs the panel plots and never as a pooled average).
NATURAL = {
    "ESM-2-8M": f"{os.environ.get('GLP_RUNS_ROOT', 'runs')}/uniref50_500m_4096_d24_steering"
                "/natural_starts_hydro",
    "ESM-2-650M": "runs/esm650m_1b_stream_d24_steer/natural_starts_hydro_650m",
}

RULE_LABEL = {"random": "random", "relatedness": "relatedness", "off_manifold": "density"}
RULE_COLORS = {
    # ORANGE_DARK (#d63226) reads as red, not as dark orange, so the pair is ORANGE_MID
    # against a tint of it: unmistakably one hue at two lightnesses.
    "random": {"naive": "#f9c08c", "corrected": style.ORANGE_MID},
    "relatedness": {"naive": style.BLUE_LIGHT, "corrected": style.BLUE_DARK},
    "off_manifold": {"naive": style.PURPLE_LIGHT, "corrected": style.PURPLE_DARK},
}


def natural_start_level(host_dir: str, shared, metric: str):
    """Mean fold confidence of the natural starting proteins behind `shared`, or None.

    `shared` holds "up:<init id>" / "down:<init id>"; the folded file names them
    low_<id> / high_<id> ("up" starts from the LOW-property set), and is restricted to the
    same pairs the panel plots so the star is that panel's own baseline.
    """
    host = next(h for h, d in HOSTS.items() if d == host_dir)
    f = Path(NATURAL[host]) / "fold_confidence.csv"
    if not f.exists():
        print(f"[star] {host}: no folded natural starts at {f} — star omitted")
        return None
    d = pd.read_csv(f).set_index("sample_id")
    want, vals = {"up": ("low", "up"), "down": ("high", "down")}, []
    for key in shared:
        direction, init = key.split(":")
        for prefix in want[direction]:
            sid = f"{prefix}_{int(init):02d}"
            if sid in d.index:
                vals.append(float(d.loc[sid, metric]))
                break
    if not vals:
        print(f"[star] {host}: folded file has none of this panel's starts — star omitted")
        return None
    print(f"[star] {host}: {len(vals)} natural starts, mean {metric} {np.mean(vals):.1f}")
    return float(np.mean(vals))


def measure(host_dir: str, alpha: float, gated: bool, metric: str, n_boot: int, seed: int):
    """Mean + 95% CI on BOTH axes per configuration, from one coherent resample."""
    j = {"plddt": 1, "ptm": 2}[metric]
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

    ref = "naive+random"
    res = {}
    for k in arms:
        m = np.nanmean(cols[k], axis=0)
        # x: the configuration's own level and its own interval.
        # y: its own level, with the interval of its PAIRED gap from the reference drawn
        #    around it (the reference itself gets none -- it is the anchor, not a point
        #    with a gap from itself).
        dy = ci(draws[k][:, j] - draws[ref][:, j])
        res[k] = dict(eff=m[0], y=m[j],
                      eff_ci=ci(draws[k][:, 0]),
                      y_ci=(np.nan, np.nan) if k == ref else (m[j] + dy[0], m[j] + dy[1]),
                      y_gap=np.nanmean(cols[k], axis=0)[j] - np.nanmean(cols[ref], axis=0)[j])
    res["_ref_abs"] = np.nanmean(cols[ref], axis=0)[j]
    # The origin: the SAME loop with no steering at all -- Huang's configuration (no
    # prior, random sites) at alpha=0. Efficacy there is 0 by construction, because every
    # point is differenced against its own alpha=0, so it is the one place on the plane
    # that is a starting state and not a result. It is NOT the only alpha=0 state: each
    # rule and arm has its own (they span 65.1-70.1 pLDDT at 8M, since the site rule still
    # chooses where to edit at alpha=0), so this anchor is one specific cell, named.
    res["_origin"] = natural_start_level(host_dir, shared, metric)
    res["_ref_eff"] = np.nanmean(cols[ref], axis=0)[0]

    def contrast(a: str, b: str, col: int):
        pt = np.nanmean(cols[a], axis=0)[col] - np.nanmean(cols[b], axis=0)[col]
        return (pt, *ci(draws[a][:, col] - draws[b][:, col]))

    res["_pair"] = {  # the matched-efficacy pair: GPS-0 against the correction alone
        "eff": contrast("corrected+off_manifold", "corrected+random", 0),
        "y": contrast("corrected+off_manifold", "corrected+random", j),
    }
    res["_n"] = len(shared)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures/matched_efficacy_1b.png")
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--ungated", action="store_true",
                    help="skip the shared composition gate; quote alongside, never instead")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    gated = not args.ungated
    ylab = {"plddt": "pLDDT", "ptm": "pTM"}[args.metric]

    data = {h: measure(d, args.alpha, gated, args.metric, args.boot, args.seed)
            for h, d in HOSTS.items()}

    for host, res in data.items():
        print(f"\n--- {host}  alpha={args.alpha}  {'gated' if gated else 'UNGATED'}  "
              f"n={res['_n']} paired ---")
        for arm, rule, tag, _, _ in POINTS:
            r = res[f"{arm}+{rule}"]
            print(f"{arm}+{rule:<14}{'(' + tag + ')' if tag else '':<14}"
                  f"eff {r['eff']:+.3f} [{r['eff_ci'][0]:+.3f}, {r['eff_ci'][1]:+.3f}]   "
                  f"{ylab} {r['y']:.1f}  gap vs ref {r['y_gap']:+.2f} "
                  f"[{r['y_ci'][0] - r['y']:+.2f}, {r['y_ci'][1] - r['y']:+.2f}]")
        p = res["_pair"]
        print(f"  GPS-0 - corrected+random:  eff {p['eff'][0]:+.3f} "
              f"[{p['eff'][1]:+.3f}, {p['eff'][2]:+.3f}]   "
              f"{ylab} {p['y'][0]:+.2f} [{p['y'][1]:+.2f}, {p['y'][2]:+.2f}]")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.apply_style()
    # Label offsets are hand-placed per host: the six points sit in different places on
    # the two planes and auto-placement collides (the 650M naive cluster is three points
    # inside 0.02 efficacy).
    OFFSETS = {
        "ESM-2-8M": {"naive+random": (-12, -4, "right"),
                     "naive+relatedness": (-12, -4, "right"),
                     "naive+off_manifold": (0, 0, "center"),
                     "corrected+random": (0, 0, "center"),
                     "corrected+relatedness": (0, 0, "center"),
                     "corrected+off_manifold": (0, 12, "center")},
        "ESM-2-650M": {"naive+random": (-12, -4, "right"),
                       "naive+relatedness": (-12, 8, "right"),
                       "naive+off_manifold": (0, 0, "center"),
                       "corrected+random": (0, 0, "center"),
                       "corrected+relatedness": (0, 0, "center"),
                       "corrected+off_manifold": (0, -18, "center")},
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.8))
    for ax, (host, res) in zip(axes, data.items()):
        ax.axvline(0, color=style.BASELINE, lw=1, zorder=1)
        if res["_origin"] is not None:
            ax.plot([0], [res["_origin"]], "*", ms=18, color=style.SURFACE,
                    mec=style.SECONDARY, mew=1.6, zorder=5)
            ax.annotate("proteínas naturales de partida", xy=(0, res["_origin"]),
                        xytext=(14, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=9, color=style.SECONDARY, zorder=6)


        a, b = res["corrected+off_manifold"], res["corrected+random"]
        p = res["_pair"]
        ax.plot([a["eff"], b["eff"]], [a["y"], b["y"]], color=style.INK, lw=1.2,
                ls=(0, (4, 3)), zorder=2)
        for arm, rule, tag, marker, _ in POINTS:
            key = f"{arm}+{rule}"
            r = res[key]
            c = RULE_COLORS[rule][arm]
            ax.errorbar([r["eff"]], [r["y"]],
                        xerr=[[r["eff"] - r["eff_ci"][0]], [r["eff_ci"][1] - r["eff"]]],
                        fmt="none", ecolor=c, elinewidth=1.4, capsize=3.5,
                        capthick=1.4, alpha=0.9, zorder=3)
            # No vertical bar. The honest one is the PAIRED gap from the reference,
            # and re-centring that on the point draws a segment that does not contain
            # the point whenever the gap is significant -- which is exactly the case a
            # reader must not misread. The mean's own interval would straddle the point
            # but is driven by between-protein variance (~5 pLDDT) and makes every
            # configuration look identical. So the pLDDT comparison is quoted in the
            # caption, paired, and the plane carries only its position.
            ax.plot([r["eff"]], [r["y"]], marker, ms=10, color=c, mec=style.SURFACE,
                    mew=1.2, zorder=5)
            # No label on the plane. Colour is the rule and lightness the arm, both
            # spelled in the legend, and the only text left is the star's: the figure is
            # read as a scatter of six, not as six captions.

        ax.set_title(host, fontsize=11, color=style.INK, pad=10)
        ax.set_xlabel(r"steering-attributable $\Delta$GRAVY   "
                      r"(per protein, vs its own $\alpha$=0; down sign-flipped)",
                      fontsize=9.5)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.grid(color=style.GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.10, y=0.10)

    # One pLDDT range for both panels: the hosts are meant to be compared by eye, and
    # two auto ranges make a 2-point gap and a 6-point gap look the same size.
    lo = min(min(res[f"{a}+{r_}"]["y"] for a, r_, *_ in POINTS) for res in data.values())
    hi = max(max(res[f"{a}+{r_}"]["y"] for a, r_, *_ in POINTS) for res in data.values())
    origins = [res["_origin"] for res in data.values() if res["_origin"] is not None]
    hi = max([hi] + origins)
    lo = min([lo] + origins)
    for ax in axes:
        ax.set_ylim(lo - 1.2, hi + 1.2)

    handles = []
    for rule in ("random", "relatedness", "off_manifold"):
        marker = {"random": "o", "relatedness": "s", "off_manifold": "D"}[rule]
        for arm in ("naive", "corrected"):
            handles.append(
                Line2D([], [], color=RULE_COLORS[rule][arm], lw=0, marker=marker, ms=9,
                       mec=style.SURFACE, mew=1.2,
                       label=f"{RULE_LABEL[rule]} · {arm}"
                             + ("  (no prior)" if arm == "naive" else "  (GLP)")))
    handles.append(Line2D([], [], color=style.SURFACE, lw=0, marker="*", ms=14,
                          mec=style.SECONDARY, mew=1.6,
                          label="proteínas naturales de partida (sin generar)"))
    handles.append(Line2D([], [], color=style.SECONDARY, lw=1.4, marker="",
                          label="barras: IC 95%"))
    handles.append(Line2D([], [], color=style.INK, lw=1.2, ls=(0, (4, 3)), marker="",
                          label="pareja a eficacia igualada"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=4,
               frameon=False, fontsize=9, handletextpad=0.5, columnspacing=2.2,
               labelspacing=0.7)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
