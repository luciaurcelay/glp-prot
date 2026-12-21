"""off_manifold - random, CORRECTED arm, paired per init, at the 1% level.

§29's preregistered rule for the selection axis is p<0.01, so every contrast is reported
with a paired p-value and a 99% CI rather than the 95% one the figures draw. Twenty tests
here (10 cells x 2 metrics), so Holm is applied across the whole family and reported beside
the raw p -- a 1% rule read off twenty unadjusted p-values is not a 1% rule.
"""
import os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import _bootstrap  # noqa
from glp_plm.eval.steering_properties import load_prop
from plot_cell_tradeoff_by_alpha import per_init_at

def pi_for(root, leaf, alpha=5.0, corrected=True):
    run = f"{root}/{leaf}"
    if not os.path.isdir(run):
        return None
    d = load_prop(run, "gravy", corrected)
    if d is None or alpha not in set(d["alpha"].astype(float)):
        return None
    p = per_init_at(d, alpha)
    return p if len(p) else None

def contrast(a, b, col, n_boot=20000, seed=0):
    sh = sorted(set(a.index) & set(b.index))
    d = b.loc[sh, col].to_numpy(float) - a.loc[sh, col].to_numpy(float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return None
    rng = np.random.default_rng(seed)
    bs = np.array([np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)])
    lo, hi = np.percentile(bs, [0.5, 99.5])          # 99% CI
    t_p = float(stats.ttest_rel(b.loc[sh, col].to_numpy(float)[np.isfinite(
        b.loc[sh, col].to_numpy(float) - a.loc[sh, col].to_numpy(float))],
        a.loc[sh, col].to_numpy(float)[np.isfinite(
        b.loc[sh, col].to_numpy(float) - a.loc[sh, col].to_numpy(float))]).pvalue)
    w_p = float(stats.wilcoxon(d).pvalue)
    return float(np.mean(d)), float(lo), float(hi), t_p, w_p, len(d)

ROWS = []
A = [("a7 R8xT4 ~32ed", "8M/500M", "runs/uniref50_500m_4096_d24_steering", "r8_t4_n20_a7"),
     ("a7 R8xT4 ~32ed", "8M/1B", "runs/esm8m_1b_stream_d24_steer", "r8_t4_n20_8m1b_a7"),
     ("a7 R8xT4 ~32ed", "650M/100M", "runs/esm650m_100m_4096_d24_steer", "r8_t4_n20_650m_a7"),
     ("a7 R8xT4 ~32ed", "650M/1B", "runs/esm650m_1b_stream_d24_steer", "r8_t4_n20_650m1b_a7")]
B = []
for host, root, tag in (("8M/1B", "runs/esm8m_1b_stream_d24_steer", "_8m1b_prior1b"),
                        ("650M/1B", "runs/esm650m_1b_stream_d24_steer", "_650m1b")):
    for frag, ed in (("r10_f2.5_n20", 34), ("r10_f5_n20", 67), ("r10_f10_n20", 134)):
        B.append((f"dose r10 ~{ed}ed", host, root, f"{frag}{tag}"))

for grid, host, root, leaf in A + B:
    r = pi_for(root, f"steering_diffmean_hydro_hre_random_gravy_{leaf}")
    o = pi_for(root, f"steering_diffmean_hydro_hre_off_manifold_gravy_{leaf}")
    if r is None or o is None:
        print(f"MISSING {grid} {host}")
        continue
    for col, unit in (("plddt", "pLDDT"), ("eff", "prop")):
        c = contrast(r, o, col)
        if c:
            ROWS.append((grid, host, unit, *c))

# Holm across the whole family, on the Wilcoxon p.
ps = np.array([r[7] for r in ROWS])
order = np.argsort(ps)
m = len(ps)
holm = np.empty(m)
run_max = 0.0
for i, idx in enumerate(order):
    v = (m - i) * ps[idx]
    run_max = max(run_max, v)
    holm[idx] = min(1.0, run_max)

print(f"{'grid':17s} {'host':10s} {'metric':6s} {'effect':>8s} {'99% CI':>22s} "
      f"{'p(wilc)':>9s} {'p(holm)':>9s}  verdict at 1%")
print("-" * 108)
for (grid, host, unit, mdiff, lo, hi, t_p, w_p, n), hp in zip(ROWS, holm):
    sig_raw = w_p < 0.01
    sig_holm = hp < 0.01
    excl0 = (lo > 0) or (hi < 0)
    v = ("PASSES" if (sig_holm and excl0) else
         "raw only" if (sig_raw and excl0) else "fails")
    print(f"{grid:17s} {host:10s} {unit:6s} {mdiff:+8.3f} "
          f"[{lo:+7.3f}, {hi:+7.3f}] {w_p:9.2e} {hp:9.2e}  {v}")
