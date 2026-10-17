import json, sys, collections
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
D_MLP = 1280
d = json.load(open(sys.argv[1]))
R = d["results"]
glp = {r["concept"]: r for r in R if r["method"] == "glp"}
sae = {r["concept"]: r for r in R if r["method"] == "sae"}
rnd = {r["concept"]: r for r in R if r["method"] == "glp_rand"}

def is_comp(c):   # concepts defined BY amino-acid composition
    return c.startswith("Compositional bias") or c in ("Disulfide bond",)
def comp_strict(c):
    return c.startswith("Compositional bias")

print("=== TEMPORAL LADDER: which noise level the winner is read at ===")
for meth, tab in (("glp", glp), ("glp_rand", rnd)):
    cu = collections.Counter(r["u"] for r in tab.values())
    print(f"  {meth:9}", {k: cu.get(k, 0) for k in (0.1, 0.5, 0.9)}, f" n={len(tab)}")

# how much is lost by fixing u=0.9? compare the winner's val_auc at u=0.9 only.
print("\n=== DEPTH: winning block, all 110 ===")
blocks = np.array([r["feature_index"] // D_MLP for r in glp.values()])
print(f"  span {blocks.min()}-{blocks.max()}, quartiles {np.percentile(blocks,[25,50,75])}")
cats = collections.defaultdict(list)
for c, r in glp.items():
    k = ("composition" if comp_strict(c) else
         "structural" if c in ("Beta strand","Coiled coil","Helix","Turn") else
         "chem/PTM" if c.startswith(("Glycosylation","Modified residue","Lipidation")) or c=="Disulfide bond" else
         "binding" if c.startswith("Active site") else
         "topology" if c.startswith("Transit peptide") else "domain/motif")
    cats[k].append(r["feature_index"] // D_MLP)
for k in sorted(cats, key=lambda k: np.median(cats[k])):
    v = np.array(cats[k]); print(f"  {k:13} n={len(v):>3}  median block {np.median(v):>5.1f}  range {v.min()}-{v.max()}")
c_, d_ = np.array(cats["composition"]), np.array(cats["domain/motif"])
print(f"  composition earlier than domain/motif: Mann-Whitney p={mannwhitneyu(c_,d_,alternative='less')[1]:.3g}")

print("\n=== CONFOUND: is the GLP lead carried by composition-defined concepts? ===")
for name, sel in (("composition-defined", comp_strict), ("everything else", lambda c: not comp_strict(c))):
    cs = [c for c in glp if sel(c)]
    g = np.array([glp[c]["test_auc"] for c in cs]); s = np.array([sae[c]["test_auc"] for c in cs])
    w = wilcoxon(g, s)[1] if len(cs) > 5 else float("nan")
    print(f"  {name:20} n={len(cs):>3}  GLP {g.mean():.4f}  SAE {s.mean():.4f}  "
          f"margin {g.mean()-s.mean():+.4f}  wins {int((g>s).sum())}/{len(cs)}  p={w:.3g}")
