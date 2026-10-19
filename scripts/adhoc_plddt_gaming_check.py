import csv, sys
sys.path.insert(0, ".")
from pathlib import Path
from glp_plm.eval.steering_properties import is_degenerate_sequence
import numpy as np
R = Path("runs/uniref50_500m_4096_d24_steering")
for leaf, lab in (("steering_diffmean_hydro_mwin_random_gravy_r10_m20_n20", "10x20% (cover 89%)"),
                  ("steering_diffmean_hydro_3a_random_gravy_r1_n20", "1x10%  (cover 10%)")):
    d = R / leaf
    fold = {(r["sample_id"], r.get("direction") or "up",
             round(float(r["alpha"]), 4), r["corrected"]): r
            for r in csv.DictReader((d / "fold_confidence.csv").open())}
    print(f"\n{lab}  -- corrected arm, direction=up, clean rows")
    print("%6s %6s %9s %9s %9s" % ("alpha", "n", "pLDDT", "LeuVal%", "uniqAA"))
    for alpha in (0.0, 1.0, 5.0):
        pl, lv, ua = [], [], []
        for r in csv.DictReader((d / "expB_diffmean_gravy.csv").open()):
            if float(r["alpha"]) != alpha or r["corrected"].lower() not in ("true", "1"):
                continue
            if (r.get("direction") or "up") != "up" or is_degenerate_sequence(r["sequence"]):
                continue
            h = fold.get((r["sample_id"], r.get("direction") or "up",
                          round(float(r["alpha"]), 4), r["corrected"]))
            if not h or not h.get("plddt"):
                continue
            s = r["sequence"]
            pl.append(float(h["plddt"]))
            lv.append(100 * sum(s.count(a) for a in "LV") / len(s))
            ua.append(len(set(s)))
        if pl:
            print("%6g %6d %9.1f %9.1f %9.1f" % (alpha, len(pl), np.mean(pl),
                                                 np.mean(lv), np.mean(ua)))
print("\nnatural proteins: Leu+Val is ~16% of residues")
