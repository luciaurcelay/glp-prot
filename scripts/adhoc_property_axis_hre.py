#!/usr/bin/env python
"""Does `off_manifold` also WIN on the property axis, or only at matched efficacy?

`plot_hre_matched_efficacy.py` answers "which rule folds best at the SAME property
change", which is the right comparison but is silent on a question a reader will ask
immediately: does the winning rule actually REACH competitive property gain, or is its
foldability bought by moving less? Matched-efficacy regression cannot answer that by
construction -- it holds efficacy fixed.

So this prints the other axis, for all three properties at Huang et al.'s own cell
(R8 x T4), with the same statistic the selector landscape uses: per-arm
`steering_attributable` efficacy, direction-signed, differenced per init protein against
that arm's own alpha=0 row, degenerate rows gated out, and a bootstrap over the init
proteins resampled COHERENTLY so a rule-minus-random difference stays paired.

Nothing here is a new definition. The gate comes from `glp_plm.eval.steering_properties`
and the bootstrap/CI from `plot_nu_tradeoff`; what this file adds is reading the generic
`delta_prop` column (the steered property, whichever it is) and the per-property CSV name,
which `plot_nu_tradeoff.load`/`per_init` hardcode to gravy.

Usage (CPU, no queue):
  python scripts/adhoc_property_axis_hre.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from plot_nu_tradeoff import RUNS, CELL, bootstrap, ci  # noqa: E402
from glp_plm.eval.steering_properties import is_degenerate_row  # noqa: E402

#: (property key, out-dir infix, CSV suffix). The leaf infix is NOT the property key for
#: gravy -- its runs are named `hydro` -- which is why this mapping is explicit.
PROPS = [("gravy", "hydro", "gravy"),
         ("charge", "charge", "charge"),
         ("instability", "instability", "instability")]

RULES = ["random", "relatedness", "off_manifold", "gain"]


def load_prop(run_dir: str, csv_suffix: str, corrected: bool,
              gate: bool = True) -> pd.DataFrame | None:
    """One run's rows for one arm, folding joined on sample_id.

    `gate=False` keeps the degenerate rows. It exists because §13 finding 6 requires
    effects to be quoted gated AND ungated; it is not a way to analyse ungated output
    silently. The gate itself still comes from `is_degenerate_row` and nowhere else.
    """
    csv = f"{run_dir}/expB_diffmean_{csv_suffix}.csv"
    if not os.path.exists(csv):
        return None
    d = pd.read_csv(csv)
    fold = f"{run_dir}/fold_confidence.csv"
    if os.path.exists(fold):
        f = pd.read_csv(fold)[["sample_id", "plddt", "ptm"]]
        d = (d.drop(columns=[c for c in ("plddt", "ptm") if c in d.columns])
              .merge(f, on="sample_id", how="left"))
    if gate:
        d = d[~d.apply(is_degenerate_row, axis=1)]
    return d[d["corrected"] == corrected]


def per_init_prop(d: pd.DataFrame) -> pd.DataFrame:
    """Per (direction, init): signed attributable property gain + absolute pLDDT/pTM.

    `delta_prop` rather than `delta_gravy`, so the same code reads all three properties.
    """
    out = []
    for direction, sign in (("up", 1.0), ("down", -1.0)):
        s = d[d["direction"] == direction]
        a5 = s[s["alpha"] == 5.0].set_index("init_sequence_id")
        a0 = s[s["alpha"] == 0.0].set_index("init_sequence_id")
        for init in a5.index.intersection(a0.index):
            out.append({"init": f"{direction}:{init}",
                        "eff": sign * (a5.loc[init, "delta_prop"]
                                       - a0.loc[init, "delta_prop"]),
                        "plddt": a5.loc[init, "plddt"],
                        "ptm": a5.loc[init, "ptm"]})
    return pd.DataFrame(out).set_index("init")


def main() -> None:
    for prop, infix, suffix in PROPS:
        for arm_name, corrected in (("corrected", True), ("naive", False)):
            arms = {}
            for rule in RULES:
                run = f"{RUNS}/steering_diffmean_{infix}_hre_{rule}_{prop}_{CELL}"
                d = load_prop(run, suffix, corrected)
                if d is None:
                    continue
                p = per_init_prop(d)
                if len(p):
                    arms[rule] = p
            if "random" not in arms:
                print(f"\n=== {prop} / {arm_name}: no random cell, skipped")
                continue
            print(f"\n=== {prop} / {arm_name} arm, cell {CELL} "
                  f"({len(arms)} rules on disk)")
            print(f"{'rule':>14} {'efficacy':>22} {'vs random':>22} {'pLDDT':>8}")
            _, means, draws = bootstrap(arms, "plddt", 2000, 0)
            base = draws["random"][:, 0]
            for rule in RULES:
                if rule not in arms:
                    print(f"{rule:>14}   (not on disk)")
                    continue
                e = draws[rule][:, 0]
                elo, ehi = ci(e)
                d_ = e - base
                dlo, dhi = ci(d_)
                sig = "*" if (dlo > 0 or dhi < 0) else ""
                extra = "" if rule == "random" else \
                    f"{np.median(d_):+8.3f} [{dlo:+.3f},{dhi:+.3f}] {sig:>1}"
                print(f"{rule:>14} {np.median(e):+8.3f} [{elo:+.3f},{ehi:+.3f}] "
                      f"{extra:>22} {means[rule][1]:8.2f}")
    print("\nEfficacy is attributable and direction-signed; '*' = bootstrap CI on the\n"
          "paired difference from uniform random excludes zero. pLDDT is shown only for\n"
          "orientation -- the matched-efficacy regression, not this column, is the\n"
          "foldability comparison.")


if __name__ == "__main__":
    main()
