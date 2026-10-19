import sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from pathlib import Path
from analyze_rounds_mask_grid import AUTO_CELLS, summarise

root = Path("runs/uniref50_500m_4096_d24_steering")
nat = summarise(root / "natural_starts_hydro", "delta_gravy")["plddt"]
rows = []
for (k, f), leaf in AUTO_CELLS.items():
    d = root / leaf
    if not d.is_dir():
        continue
    s = summarise(d, "delta_gravy")
    rows.append((k, f, s))

print("alpha=5, CORRECTED arm. pLDDT is that arm at alpha=5 (what you actually ship).")
print("%7s %6s %9s %8s %9s %9s" % ("cell", "cover", "property", "pLDDT", "lost", "prop/pt"))
print("%7s %6s %9.3f %8.1f %9s %9s" % ("0", "0%", 0.0, nat, "--", "--"))
for k, f, s in sorted(rows, key=lambda r: (r[1], r[0])):
    if abs(f - 0.10) > 1e-9:
        continue
    p = s["eff"].get((5.0, True))
    pl = s["fold_arm"].get((True, 5.0), {}).get("plddt")
    if p is None or pl is None:
        continue
    lost = nat - pl
    print("%7s %5.0f%% %9.3f %8.1f %9.1f %9.3f" % (
        "%dx10%%" % k, 100 * (1 - (1 - f) ** k), p, pl, lost,
        p / lost if lost > 0 else float("nan")))
