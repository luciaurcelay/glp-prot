#!/usr/bin/env python
"""Does any site rule shift the property-vs-B curve at Huang et al.'s own budget? (§84)

Every selection-axis verdict on this branch -- fifteen rules on one trade-off line, and
the sum, filter, residual and intersection shapes all landing on the chord between their
parents -- was measured at B ~ 24% of the protein. At that budget `which` residues move
barely exists as a question. This reads the same rules at **B ~ 4.5%**, six residues of
~134, which is the budget Huang et al. actually report for solubility and GFP.

What it prints, per arm:

  - `efficacy`: steering-attributable property divergence at the top alpha, direction
    signed, differenced per init against that arm's OWN alpha=0 row (§13 finding 1). Never
    a corrected-vs-naive gap.
  - `vs random`: the same quantity minus the `random` cell's, as a paired difference. The
    bootstrap resamples init proteins COHERENTLY across every cell at once, so a
    rule-minus-rule difference stays paired on the proteins.
  - `B`: the realised budget, computed from the generations (`sites_edits / length`) and
    not from nominal R x T, because the two differ whenever a rule re-picks a position --
    which is the whole reason `sites_unique` exists. Under --mask-without-replacement they
    should agree; if they do not, the flag did not take.
  - pLDDT / pTM at that alpha, gated and ungated (§13 finding 6).
  - `k_final` for `intersection` only: how far its expansion loop had to reach before T
    positions survived in both parents' top-k. k_final ~ T means the parents agree on that
    protein and the intersection adds nothing; k_final ~ L/2 means they contradict and the
    selected pair is near-arbitrary.

Two things this deliberately does NOT do:

  - It does not read matched-budget foldability as a cost where efficacy is non-null. §41
    allows that comparison only where efficacy comes out null, and §77 is the cautionary
    case: its -2.28 pLDDT at 8M was perturbation size, not cost, and vanished at matched
    efficacy. Where a rule both steers more and folds worse, the honest statement is that
    the cell cannot separate the two, and the script says so rather than printing a verdict.
  - It does not pool over alpha (§51: the correction's foldability effect changes sign with
    it) or over proteins (§72's ICC point).

Single-seed pLDDT margins under ~3 are directions and not findings (between-run SD = 2.31,
§62), so every pLDDT margin is annotated with which side of that line it falls on.

Usage:
  python scripts/adhoc_lowb_site_rules.py \
      --runs-root runs/esm650m_1b_stream_d24_steer --cell r3_t2_n20 \
      --name-tag _650m1b_lowb_norep
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from adhoc_property_axis_hre import PROPS, load_prop, per_init_prop  # noqa: E402
from plot_nu_tradeoff import bootstrap, ci  # noqa: E402

#: §62's between-run SD on pLDDT for one cell across seeds. A margin below this is a
#: direction, not a finding, and saying which side of it a number falls on is a reporting
#: requirement on this branch rather than a courtesy.
SEED_SD = 2.31

RULES = ["random", "relatedness", "off_manifold", "intersection"]
ARMS = [("naive", False), ("corrected", True)]


def budget(d: pd.DataFrame) -> tuple[float, float]:
    """Realised edit budget: mean of sites_edits/length and of sites_unique/length.

    Both, because they answer different questions: `sites_edits` is what was spent and
    `sites_unique` is how much of the protein it reached. A ranking selector that re-picks
    the same residue spends the budget without covering it, which is invisible in either
    number alone (SITE_COLUMNS' own note).
    """
    if "sites_edits" not in d.columns or not len(d):
        return float("nan"), float("nan")
    s = d[d["alpha"] == 5.0]
    if not len(s):
        return float("nan"), float("nan")
    return (float((s["sites_edits"] / s["length"]).mean()),
            float((s["sites_unique"] / s["length"]).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs/esm650m_1b_stream_d24_steer")
    ap.add_argument("--cell", default="r3_t2_n20")
    ap.add_argument("--name-tag", default="_650m1b_lowb_norep")
    ap.add_argument("--property", default="gravy",
                    choices=[p[0] for p in PROPS] + ["all"])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    props = PROPS if args.property == "all" else [p for p in PROPS if p[0] == args.property]

    for prop, infix, suffix in props:
        for gate in (True, False):
            tag = "gated" if gate else "UNGATED"
            cells, raw, missing = {}, {}, []
            for rule in RULES:
                run = (f"{args.runs_root}/steering_diffmean_{infix}_hre_{rule}_{prop}_"
                       f"{args.cell}{args.name_tag}")
                for arm_name, corrected in ARMS:
                    d = load_prop(run, suffix, corrected, gate=gate)
                    p = None if d is None else per_init_prop(d)
                    if p is None or not len(p):
                        missing.append(f"{rule}/{arm_name}")
                        continue
                    cells[f"{rule}|{arm_name}"] = p
                    raw[f"{rule}|{arm_name}"] = d
            if not cells:
                print(f"\n=== {prop}, cell {args.cell}{args.name_tag}: nothing on disk "
                      f"(missing: {', '.join(missing)})")
                break

            shared, means, draws = bootstrap(cells, "plddt", args.boot, args.seed)
            _, means_t, draws_t = bootstrap(cells, "ptm", args.boot, args.seed)
            print(f"\n=== {prop}, cell {args.cell}{args.name_tag} [{tag}], "
                  f"root {args.runs_root}")
            print(f"    {len(shared)} init proteins shared by all {len(cells)} cells, "
                  f"{args.boot} coherent resamples"
                  + (f"; MISSING {', '.join(missing)}" if missing else ""))

            print(f"\n{'cell':>26} {'efficacy':>9} {'pLDDT':>8} {'pTM':>7} "
                  f"{'B_edits':>8} {'B_uniq':>7} {'k_final':>8}")
            for key in cells:
                b_e, b_u = budget(raw[key])
                kf = raw[key].get("sel_k_final_mean")
                kf_s = "-" if kf is None or kf.isna().all() else f"{kf.mean():8.1f}"
                print(f"{key:>26} {means[key][0]:+9.3f} {means[key][1]:8.2f} "
                      f"{means_t[key][1]:7.3f} {100 * b_e:7.1f}% {100 * b_u:6.1f}% {kf_s:>8}")

            print(f"\n{'paired contrast':>34} {'axis':>8} {'delta':>8}  95% CI")
            for arm_name, _ in ARMS:
                base = f"random|{arm_name}"
                if base not in cells:
                    continue
                for rule in RULES:
                    key = f"{rule}|{arm_name}"
                    if rule == "random" or key not in cells:
                        continue
                    for axis, col, dr in (("efficacy", 0, draws), ("pLDDT", 1, draws),
                                          ("pTM", 1, draws_t)):
                        d = dr[key][:, col] - dr[base][:, col]
                        lo_, hi_ = ci(d)
                        sig = "*" if (lo_ > 0 or hi_ < 0) else ""
                        note = ""
                        if axis == "pLDDT":
                            note = ("  (< seed SD 2.31: a direction)"
                                    if abs(np.median(d)) < SEED_SD else "  (> seed SD)")
                        print(f"{f'{rule} - random ({arm_name})':>34} {axis:>8} "
                              f"{np.median(d):+8.3f} [{lo_:+.3f}, {hi_:+.3f}] {sig}{note}")

    print("\nEfficacy is per-arm steering-attributable at alpha=5, direction-signed,\n"
          "differenced per init against that arm's own alpha=0 row; '*' = the coherent\n"
          "paired bootstrap CI excludes zero. B is read off the generations, not off\n"
          "nominal R*T. A foldability margin that comes WITH an efficacy margin does not\n"
          "separate cost from perturbation size at one cell (§41, §77) -- read the two\n"
          "columns of a row together, and do not quote the pLDDT alone.")


if __name__ == "__main__":
    main()
