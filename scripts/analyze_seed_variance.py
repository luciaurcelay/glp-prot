#!/usr/bin/env python
"""§62: how much does one configuration move between runs, and is the a7 gap seed noise?

§61 found the 650M/1B R8xT4 cell twice on disk -- `_650m1b` (alphas 0/1/5) and `_650m1b_a7`
(seven alphas) -- agreeing on every generation field and disagreeing by up to 5.4 pLDDT on
a contrast, from null to significant. It concluded that the foldability axis carries a
between-run term the per-init bootstraps cannot see, and estimated it from that single
pair. One pair is one draw: the spread it shows is a seed term ONLY if the two members
differ by RNG alone. In both pairs on disk the plain run came out above the a7 run, which
at n=2 is chance half the time -- or a between-PROTOCOL bias, in which case the estimate is
not a seed SD at all and every interval built on it is miscalibrated.

`chain_logs/chain_seedcheck.sh` ran two more seeds of the PLAIN grid at that cell (seeds 1
and 2, `_s1` / `_s2`, 240 rows each, both arms, rule `random`). This script reads the four
runs and answers the preregistered question:

  - plain seeds scatter around each other with a7 OUTSIDE that scatter -> systematic, and
    the SD must be rebuilt from plain-vs-plain pairs only;
  - plain seeds scatter widely enough to cover a7 -> seed noise, estimate stands.

WHAT IS AND IS NOT COMPARABLE HERE. The `_s1`/`_s2` runs carry rule `random` only, so the
replicated quantities are the two random arms and the CORRECTION contrast between them.
§61's selection and net-GPS-0 contrasts need `off_manifold`, which was not re-seeded; their
between-run term is assumed, not measured, and this script says so rather than quietly
reporting a number for them.

THE TEST. Three plain runs give a mean and an SD on 2 df. a7 is then one new observation:
the question is whether it could come from that distribution, which is a prediction-interval
test, t = (x_new - mean) / (s * sqrt(1 + 1/n)) on n-1 df -- NOT a t-test of a7's mean against
the plain mean, which would treat a7 as having no between-run term of its own.

n=3. An SD on 2 df is itself uncertain by roughly a factor of two either way, so this
bounds the term, it does not pin it.

Usage (CPU, no queue):
  python scripts/analyze_seed_variance.py
  python scripts/analyze_seed_variance.py --alpha 1 --metric ptm
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from glp_plm.eval.steering_properties import load_prop  # noqa: E402
from plot_cell_tradeoff_by_alpha import per_init_at  # noqa: E402

ROOT = "runs/esm650m_1b_stream_d24_steer"
LEAF = "steering_diffmean_hydro_hre_random_gravy_r8_t4_n20"
#: (label, tag, is a plain-grid replicate). The a7 run is the one being tested AGAINST the
#: plain scatter, so it is not part of the scatter.
RUNS = [("plain seed 0", "_650m1b", True),
        ("plain seed 1", "_650m1b_s1", True),
        ("plain seed 2", "_650m1b_s2", True),
        ("a7 (7 alphas)", "_650m1b_a7", False)]


def seq_md5(run: str) -> str:
    d = pd.read_csv(f"{run}/expB_diffmean_gravy.csv")
    return hashlib.md5("".join(d["sequence"].astype(str)).encode()).hexdigest()[:10]


def run_stats(run: str, alpha: float, metric: str):
    """Per-arm levels and the paired correction contrast, at one alpha, gated."""
    arms = {}
    for arm, corrected in (("naive", False), ("corrected", True)):
        d = load_prop(run, "gravy", corrected)
        if d is None or alpha not in set(d["alpha"].astype(float)):
            return None
        p = per_init_at(d, alpha)
        if not len(p):
            return None
        arms[arm] = p
    shared = arms["naive"].index.intersection(arms["corrected"].index)
    out = {"n": len(shared)}
    for arm in ("naive", "corrected"):
        a = arms[arm].loc[shared]
        out[f"{arm}_fold"] = float(np.nanmean(a[metric].to_numpy(float)))
        out[f"{arm}_eff"] = float(np.nanmean(a["eff"].to_numpy(float)))
    # Paired per init, which is how every contrast on this branch is formed.
    for axis, col in (("fold", metric), ("eff", "eff")):
        d = (arms["corrected"].loc[shared, col].to_numpy(float)
             - arms["naive"].loc[shared, col].to_numpy(float))
        out[f"corr_{axis}"] = float(np.nanmean(d))
    return out


def prediction_test(plain: np.ndarray, new: float):
    """Could `new` be one more draw from the distribution the plain runs sample?

    Returns (mean, sd, t, df, two-sided p, half-width of the 95% prediction interval).
    """
    from scipy import stats

    n = len(plain)
    m, s = float(np.mean(plain)), float(np.std(plain, ddof=1))
    if s == 0 or n < 2:
        return m, s, np.nan, n - 1, np.nan, np.nan
    se = s * np.sqrt(1.0 + 1.0 / n)
    t = (new - m) / se
    p = float(2 * stats.t.sf(abs(t), n - 1))
    return m, s, float(t), n - 1, p, float(stats.t.ppf(0.975, n - 1) * se)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm"])
    args = ap.parse_args()

    rows, hashes = [], {}
    for label, tag, is_plain in RUNS:
        run = f"{ROOT}/{LEAF}{tag}"
        if not os.path.isdir(run):
            print(f"MISSING: {run}")
            continue
        st = run_stats(run, args.alpha, args.metric)
        if st is None:
            print(f"{label}: no rows at alpha={args.alpha}")
            continue
        st.update(label=label, plain=is_plain)
        rows.append(st)
        hashes[label] = seq_md5(run)
    df = pd.DataFrame(rows)

    # §64's lesson: two runs that should differ by RNG alone must not be byte-identical.
    if len(set(hashes.values())) != len(hashes):
        dup = [k for k, v in hashes.items() if list(hashes.values()).count(v) > 1]
        print(f"\n*** {dup} share a sequence hash -- these are not different runs ***")
    print(f"\nalpha={args.alpha:g}, metric={args.metric}, gated, 650M host + 1B prior, "
          f"rule random, R8xT4")
    print("sequence md5: " + ", ".join(f"{k}={v}" for k, v in hashes.items()))
    print("\n" + df[["label", "n", "naive_fold", "corrected_fold", "corr_fold",
                     "naive_eff", "corrected_eff", "corr_eff"]]
          .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    plain = df[df["plain"]]
    a7 = df[~df["plain"]]
    if len(plain) < 2 or not len(a7):
        print("\nnot enough runs for the test")
        return
    a7 = a7.iloc[0]

    print(f"\nbetween-run spread over {len(plain)} plain seeds, and where a7 falls:")
    print(f"{'quantity':<28} {'plain mean':>11} {'SD':>7} {'range':>16} "
          f"{'a7':>9} {'(a7-mean)/SD':>13} {'p':>8}")
    for key, name in (("naive_fold", f"naive {args.metric}"),
                      ("corrected_fold", f"corrected {args.metric}"),
                      ("corr_fold", f"correction d{args.metric}"),
                      ("naive_eff", "naive property"),
                      ("corrected_eff", "corrected property"),
                      ("corr_eff", "correction dproperty")):
        v = plain[key].to_numpy(float)
        m, s, t, dfree, p, half = prediction_test(v, float(a7[key]))
        z = (float(a7[key]) - m) / s if s else np.nan
        print(f"{name:<28} {m:>+11.3f} {s:>7.3f} "
              f"{f'[{v.min():+.2f}, {v.max():+.2f}]':>16} {float(a7[key]):>+9.3f} "
              f"{z:>+13.2f} {p:>8.3f}")
    print(f"\n  SD is on {len(plain) - 1} df and the p column is a PREDICTION test "
          f"(is a7 one more draw from the plain distribution?), not a difference of means.")
    print("  The 95% prediction interval half-widths are "
          + ", ".join(f"{n}={prediction_test(plain[k].to_numpy(float), float(a7[k]))[5]:.2f}"
                      for k, n in (("corr_fold", f"correction d{args.metric}"),
                                   ("corr_eff", "correction dproperty"))) + ".")
    print("\n  Rule `off_manifold` was NOT re-seeded, so §61's selection and net-GPS-0 "
          "contrasts\n  have no measured between-run term -- only the correction contrast "
          "above does.")


if __name__ == "__main__":
    main()
