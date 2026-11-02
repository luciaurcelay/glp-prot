#!/usr/bin/env python
"""Does GPS-0's 2x2 reproduce at another model scale? One cell, both axes, paired.

GPS-0 (§46) is a CONJUNCTION of two halves measured on ESM-2-8M: the density site rule
(`off_manifold`) buys foldability at matched efficacy, and the correction buys efficacy at
no foldability. This script prints that 2x2 -- {random, off_manifold} x {naive, corrected}
-- for ONE (R, T) cell, so the same table can be produced at 8M and at 650M and the two
read side by side.

What it is NOT. §38.4's foldability claim is a matched-EFFICACY reading, which needs the
9-cell budget grid to build a frontier (`plot_hre_matched_efficacy.py`). One cell cannot
do that, so the pLDDT column here is at matched ALPHA, and the efficacy column is printed
beside it precisely so the reader can see whether efficacy was in fact comparable. A
foldability margin that comes with an efficacy margin is not a trade-off result.

Two things make the four cells comparable:
  - The bootstrap resamples the init proteins COHERENTLY across all four cells at once,
    so every difference below (selection within an arm, correction within a rule, GPS-0
    against the Huang-style default) is paired on the proteins.
  - The inits are intersected across all four cells, so a cell that lost rows to the
    degeneracy gate shrinks the comparison rather than biasing it.

Nothing here defines a gate, an efficacy or a bootstrap: all three come from
`adhoc_property_axis_hre` / `plot_nu_tradeoff`, which the 8M results already use.

Usage:
  python scripts/adhoc_gps0_transfer.py                      # 8M, Huang's own cell
  python scripts/adhoc_gps0_transfer.py \
      --runs-root runs/esm650m_100m_4096_d24_steer --name-tag _650m
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from adhoc_property_axis_hre import PROPS, load_prop, per_init_prop  # noqa: E402
from plot_nu_tradeoff import RUNS, CELL, bootstrap, ci  # noqa: E402

#: The two halves of GPS-0's 2x2. `random` + `naive` is the Huang-style default (no prior
#: anywhere in the loop); `off_manifold` + `corrected` is GPS-0.
RULES = ["random", "off_manifold"]
ARMS = [("naive", False), ("corrected", True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=RUNS,
                    help="directory holding the cell run-dirs (a config's output_dir)")
    ap.add_argument("--cell", default=CELL, help="cell tag, e.g. r8_t4_n20")
    ap.add_argument("--name-tag", default="",
                    help="suffix appended to the cell names (GLP_NAME_TAG at launch)")
    ap.add_argument("--property", default="gravy",
                    choices=[p[0] for p in PROPS] + ["all"])
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    props = PROPS if args.property == "all" else [p for p in PROPS if p[0] == args.property]

    for prop, infix, suffix in props:
        cells, missing = {}, []
        for rule in RULES:
            run = (f"{args.runs_root}/steering_diffmean_{infix}_hre_{rule}_{prop}_"
                   f"{args.cell}{args.name_tag}")
            for arm_name, corrected in ARMS:
                d = load_prop(run, suffix, corrected)
                p = None if d is None else per_init_prop(d)
                if p is None or not len(p):
                    missing.append(f"{rule}/{arm_name}")
                    continue
                cells[f"{rule}|{arm_name}"] = p
        if len(cells) < 4:
            print(f"\n=== {prop}, cell {args.cell}{args.name_tag}: "
                  f"{len(cells)}/4 cells on disk (missing: {', '.join(missing)}) -- the "
                  "2x2 needs all four, skipped")
            continue

        shared, means, draws = bootstrap(cells, args.metric, args.boot, args.seed)
        print(f"\n=== {prop}, cell {args.cell}{args.name_tag}, root {args.runs_root}")
        print(f"    {len(shared)} init proteins shared by all four cells, "
              f"{args.boot} coherent resamples, degenerate rows gated out")
        print(f"\n{'cell':>24} {'efficacy':>9} {args.metric:>9}")
        for key in cells:
            print(f"{key:>24} {means[key][0]:+9.3f} {means[key][1]:9.2f}")

        def contrast(label: str, hi: str, lo: str) -> None:
            for axis, col in ((("efficacy"), 0), ((args.metric), 1)):
                d = draws[hi][:, col] - draws[lo][:, col]
                lo_, hi_ = ci(d)
                sig = "*" if (lo_ > 0 or hi_ < 0) else ""
                print(f"{label:>34} {axis:>8} {np.median(d):+8.3f} "
                      f"[{lo_:+.3f}, {hi_:+.3f}] {sig}")

        print(f"\n{'paired contrast':>34} {'axis':>8} {'delta':>8}  95% CI")
        for arm_name, _ in ARMS:
            contrast(f"selection ({arm_name} arm)",
                     f"off_manifold|{arm_name}", f"random|{arm_name}")
        for rule in RULES:
            contrast(f"correction ({rule})", f"{rule}|corrected", f"{rule}|naive")
        contrast("GPS-0 vs naive+random",
                 "off_manifold|corrected", "random|naive")

    print("\nEfficacy is per-arm steering-attributable at the top alpha, direction-signed,\n"
          "differenced per init against that arm's own alpha=0 row. '*' = the paired\n"
          f"bootstrap CI excludes zero. {ARMS[0][0]}+random is the Huang-style default;\n"
          "off_manifold+corrected is GPS-0. The foldability column is at matched ALPHA,\n"
          "not matched efficacy -- read it against the efficacy column in the same row.")


if __name__ == "__main__":
    main()
