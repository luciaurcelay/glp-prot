#!/usr/bin/env python
"""One steered protein, residue by residue: which substitutions each arm chose.

The aggregate figures say the corrected arm moves the property further per residue
rewritten. This shows what that looks like on a single protein, which an alignment of
114 letters does not: each substitution is drawn as a bar whose height is how much it
moves the Kyte--Doolittle hydrophobicity at that position, so a reader sees at a glance
that the uncorrected arm spends edits in both directions while the corrected arm spends
nearly all of them in the one it was asked for.

What this figure is and is not. It is ONE protein, chosen for a clean illustration, and
its fold confidence is not representative of its cell -- both arms happen to preserve an
exceptionally well-folding natural start (pTM 0.95 and 0.89 against a cell mean of 0.31).
The property change IS close to its cell's mean for both arms (+0.42 against +0.39
corrected, +0.21 against +0.27 naive), which is why the figure is drawn on substitutions
and their direction, and carries no structural claim. The structural claim lives in the
aggregate matched-efficacy figure.

Usage:
    python scripts/plot_steering_example.py --out docs/figures/steering_example.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401

from analyze_rounds_mask_grid import load_cell, truthy
from glp_plm.experiments import style

#: Kyte--Doolittle, the scale GRAVY averages. Kept local and explicit: this figure is an
#: illustration of the per-residue decomposition of a number computed elsewhere, and
#: importing a scorer that returns only the mean would hide the arithmetic being drawn.
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
      "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
      "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}

CELL = ("runs/uniref50_500m_4096_d24_steering/"
        "steering_diffmean_hydro_hre_relatedness_gravy_r8_t2_n20")
CONTRAST = ("/gpfs/projects/bsc70/bsc070332/glp-prot-runs/steering_crg/"
            "steering_diffmean_hydro_bidir_n40/gravy_contrast.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default=CELL)
    ap.add_argument("--contrast", default=CONTRAST)
    ap.add_argument("--init", default="12")
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--out", default="docs/figures/steering_example.png")
    args = ap.parse_args()

    start = json.load(open(args.contrast))["heldout"][int(args.init)]["sequence"]
    arms = {}
    for r in load_cell(Path(args.cell)):
        if (r["init_sequence_id"] == args.init and r.get("direction") == "up"
                and float(r["alpha"]) == args.alpha):
            arms[truthy(r["corrected"])] = r
    if len(arms) != 2:
        raise SystemExit(f"need both arms for init {args.init}; got {sorted(arms)}")

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, sharey=True)
    panels = [(False, "without the prior", axes[0]), (True, "with the prior", axes[1])]
    for corrected, label, ax in panels:
        row = arms[corrected]
        subs = [(i, a, b) for i, (a, b) in enumerate(zip(start, row["sequence"])) if a != b]
        # Substitutions cluster at the termini, so horizontal labels collide there.
        # Vertical labels, anchored above/below the bar rather than at its tip, keep the
        # C-terminal run (three adjacent positions here) readable at print size.
        # Substitutions cluster at the termini: three of them fall within four positions
        # at the C-terminus here, so labels at a fixed offset overprint each other. Each
        # label within six positions of its predecessor is pushed further out, and a
        # leader line keeps it attached to its own bar.
        prev_x, tier = -99, 0
        for i, a, b in subs:
            dh = KD[b] - KD[a]
            ax.bar(i + 1, dh, width=2.4, zorder=3,
                   color=(style.ORANGE_DARK if dh > 0 else style.PURPLE_DARK))
            tier = tier + 1 if (i + 1) - prev_x < 6 else 0
            prev_x = i + 1
            off = (4 + 26 * tier) * (1 if dh > 0 else -1)
            ax.annotate(f"{a}{i+1}{b}", xy=(i + 1, dh), fontsize=7, rotation=90,
                        ha="center", va="bottom" if dh > 0 else "top",
                        xytext=(0, off), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=style.MUTED,
                                        shrinkA=0.5, shrinkB=0.5) if tier else None)
        ax.axhline(0, color=style.INK, lw=0.8)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_xlim(0, len(start) + 1)
        ax.margins(y=0.55)
        ax.set_ylabel("$\\Delta$ hydrophobicity")
        ax.set_title(f"{label}   —   {len(subs)} substitutions, "
                     f"GRAVY {float(row['gravy_init']):+.2f} $\\to$ "
                     f"{float(row['gravy_final']):+.2f}",
                     fontsize=10, loc="left")
    axes[-1].set_xlabel(f"residue position (protein of {len(start)} residues)")
    fig.suptitle("Both arms were asked to make this protein more hydrophobic",
                 fontsize=11)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
