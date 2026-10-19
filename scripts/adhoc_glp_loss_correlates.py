#!/usr/bin/env python
"""Does the GLP diffusion loss track the property, the foldability, or neither?

Per SEQUENCE, not per cell: a cell mean has n=8 and is dominated by one point, while the
rows give hundreds of paired observations. Reported three ways because they answer
different questions and can disagree:

  pooled          over every clean row -- but cells differ in rounds and alpha, so this
                  can be driven entirely by between-cell structure
  within-cell     Spearman computed inside each (cell, alpha, arm) and averaged, which
                  removes between-cell structure and is the honest "does it track"
  |delta| vs loss the property's MAGNITUDE, since steering up and down move delta_gravy in
                  opposite signs while both are departures from the start
"""
import csv, sys
from pathlib import Path
sys.path.insert(0, ".")
from glp_plm.eval.steering_properties import is_degenerate_sequence
from scipy.stats import spearmanr
import numpy as np

R = Path("runs/uniref50_500m_4096_d24_steering")
CELLS = [(1,.10,"3a_random_gravy_r1_n20"), (2,.10,"kabl_random_gravy_r2_n20"),
         (3,.10,"kabl_random_gravy_r3_n20"), (5,.10,"kabl_random_gravy_r5_n20"),
         (7,.10,"kabl_random_gravy_r7_n20"), (10,.025,"mwin_random_gravy_r10_m025_n20"),
         (10,.10,"3a_random_gravy_r10_n20"), (30,.10,"3a_random_gravy_n20")]

rows = []
for k, f, leaf in CELLS:
    d = next((p for p in R.glob(f"*{leaf}") if p.is_dir()), None)
    if d is None:
        continue
    fold = {(r["sample_id"], r.get("direction") or "up",
             round(float(r["alpha"]), 4), r["corrected"]): r
            for r in csv.DictReader((d / "fold_confidence.csv").open())}
    for r in csv.DictReader((d / "expB_diffmean_gravy.csv").open()):
        if is_degenerate_sequence(r["sequence"]):
            continue
        h = fold.get((r["sample_id"], r.get("direction") or "up",
                      round(float(r["alpha"]), 4), r["corrected"]))
        if not h or not h.get("plddt") or not r.get("diffusion_loss"):
            continue
        rows.append(dict(k=k, f=f, alpha=float(r["alpha"]),
                         corr=r["corrected"].lower() in ("true", "1"),
                         loss=float(r["diffusion_loss"]),
                         dprop=float(r["delta_gravy"]), plddt=float(h["plddt"])))

print(f"n = {len(rows)} clean folded rows over {len({(r['k'],r['f']) for r in rows})} cells\n")
L = np.array([r["loss"] for r in rows])
P = np.array([r["plddt"] for r in rows])
D = np.array([r["dprop"] for r in rows])
print("pooled Spearman vs GLP loss:")
print(f"   property (signed) rho = {spearmanr(L, D).statistic:+.3f}  p={spearmanr(L,D).pvalue:.1e}")
print(f"   property |delta|  rho = {spearmanr(L, np.abs(D)).statistic:+.3f}  p={spearmanr(L,np.abs(D)).pvalue:.1e}")
print(f"   pLDDT             rho = {spearmanr(L, P).statistic:+.3f}  p={spearmanr(L,P).pvalue:.1e}")

print("\nwithin (cell, alpha, arm), Spearman averaged over groups:")
groups = {}
for r in rows:
    groups.setdefault((r["k"], r["f"], r["alpha"], r["corr"]), []).append(r)
for lab, fn in (("property |delta|", lambda g: np.abs([x["dprop"] for x in g])),
                ("pLDDT", lambda g: np.array([x["plddt"] for x in g]))):
    rr = [spearmanr([x["loss"] for x in g], fn(g)).statistic
          for g in groups.values() if len(g) >= 8]
    rr = [x for x in rr if np.isfinite(x)]
    boot = [np.mean(np.random.choice(rr, len(rr))) for _ in range(5000)]
    print(f"   {lab:17s} mean rho = {np.mean(rr):+.3f}  "
          f"95% CI [{np.percentile(boot,2.5):+.3f}, {np.percentile(boot,97.5):+.3f}]  "
          f"({len(rr)} groups)")
