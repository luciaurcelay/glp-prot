import csv, sys
sys.path.insert(0, ".")
from pathlib import Path
from glp_plm.eval.steering_properties import is_degenerate_sequence
from scipy.stats import wilcoxon
import numpy as np

R = Path("runs/uniref50_500m_4096_d24_steering")
cells = [(1,.10,"steering_diffmean_hydro_3a_random_gravy_r1_n20"),
         (2,.10,"steering_diffmean_hydro_kabl_random_gravy_r2_n20"),
         (3,.10,"steering_diffmean_hydro_kabl_random_gravy_r3_n20"),
         (5,.10,"steering_diffmean_hydro_kabl_random_gravy_r5_n20"),
         (7,.10,"steering_diffmean_hydro_kabl_random_gravy_r7_n20"),
         (10,.025,"steering_diffmean_hydro_mwin_random_gravy_r10_m025_n20"),
         (10,.10,"steering_diffmean_hydro_3a_random_gravy_r10_n20"),
         (30,.10,"steering_diffmean_hydro_3a_random_gravy_n20")]
print("%11s %5s %4s %8s %8s" % ("cell", "alpha", "n", "dpLDDT", "p"))
for k, f, name in cells:
    d = R / name
    gen = list(csv.DictReader((d / "expB_diffmean_gravy.csv").open()))
    fold = {(r["sample_id"], r.get("direction") or "up",
             round(float(r["alpha"]), 4), r["corrected"]): r
            for r in csv.DictReader((d / "fold_confidence.csv").open())}
    for alpha in (0.0, 1.0, 5.0):
        pairs = {}
        for r in gen:
            if float(r["alpha"]) != alpha or is_degenerate_sequence(r["sequence"]):
                continue
            h = fold.get((r["sample_id"], r.get("direction") or "up",
                          round(float(r["alpha"]), 4), r["corrected"]))
            if not h or not h.get("plddt"):
                continue
            key = (r["init_sequence_id"], r["direction"])
            pairs.setdefault(key, {})[r["corrected"].lower() in ("true", "1")] = float(h["plddt"])
        both = [(v[False], v[True]) for v in pairs.values() if True in v and False in v]
        if len(both) < 6:
            continue
        a = np.array([x[1] for x in both]); b = np.array([x[0] for x in both])
        p = float(wilcoxon(a, b).pvalue)
        print("%11s %5g %4d %+8.2f %8.4f%s" % (
            "%dx%g%%" % (k, 100 * f), alpha, len(both), (a - b).mean(), p,
            " *" if p < 0.05 else ""))
