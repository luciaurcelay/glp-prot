#!/usr/bin/env python
"""Are the thermostability and solubility proxies worth anything against measured data?

Both are compositional one-liners standing in for a laboratory measurement
(`glp_plm/eval/property_benchmarks.py` says why that needs checking and the steering
experiment cannot check it). This script scores two published, measured, held-out
references with the WHOLE registry and prints the table:

    rows    = the five registry properties, plus sequence length
    columns = Spearman rho against measured melting temperature (Meltome/FLIP test split)
              ROC-AUC against measured binary solubility (DeepSol test split)

Three things make this a test rather than a demonstration:

1. **Every property is scored on every reference, and length is scored too.** The claim
   "IVYWREL fraction measures thermostability" is only worth something if IVYWREL beats
   GRAVY, charge and instability on melting temperature. Length is in because it is the
   classic confound of both tasks -- long proteins are harder to express solubly -- and a
   proxy that cannot beat `len(seq)` is not measuring chemistry.

2. **The headline comparison is a PAIRED bootstrap**, resampling sequences and
   recomputing both the proxy's metric and the best control's on the same resample, so
   the reported interval is on the *difference*. Two separately-bootstrapped CIs that
   overlap do not settle whether one predictor beats the other.

3. **Both references are read on their held-out split only** (meltome's is clustered at
   20% identity by MMseqs2), and nothing is fitted anywhere in this script, so there is no
   way for the numbers to be optimistic through leakage.

What it cannot tell us: both references measure *natural* proteins, so a good number here
licenses the proxy as a readout on natural-like sequences, not on whatever a steered
generation looks like once it leaves the natural manifold. That gap is exactly the one the
degeneracy gate exists for elsewhere (docs/steering_history.md §13.3), and it is the
reason an orthogonal learned predictor is still worth having.

Usage:
  python scripts/benchmark_property_proxies.py [--out-dir runs/property_benchmarks]
                                               [--benchmark-root DIR] [--n-boot 2000]
                                               [--max-len 0] [--references meltome,deepsol]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import _bootstrap  # noqa: F401
import numpy as np

from glp_plm.eval.property_benchmarks import (DEEPSOL_PUBLISHED, LOADERS, Benchmark,
                                              benchmark_root)
from glp_plm.eval.steering_properties import PROPERTY_KEYS, get_property

#: Scored alongside the registry properties as the confound control. Not a registry
#: property -- sequence length is not steerable here at all (masked Gibbs never changes
#: length), which is precisely what makes it a clean control: it cannot be an artifact of
#: anything we do, so a proxy losing to it is a fact about the proxy.
LENGTH_ROW = "length"


def _metric(task: str) -> Tuple[Callable[[np.ndarray, np.ndarray], float], str]:
    """(metric, label) for a reference's task. Both are signed and orientation-aware."""
    if task == "regression":
        from scipy.stats import spearmanr

        def rho(y: np.ndarray, s: np.ndarray) -> float:
            if len(np.unique(s)) < 2:
                return float("nan")
            return float(spearmanr(s, y).statistic)

        return rho, "Spearman rho"

    from sklearn.metrics import roc_auc_score

    def auc(y: np.ndarray, s: np.ndarray) -> float:
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, s))

    return auc, "ROC-AUC"


def _null(task: str) -> float:
    """The value of a useless predictor, for reading a point estimate against."""
    return 0.0 if task == "regression" else 0.5


def score_matrix(bench: Benchmark, max_len: int = 0) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """(targets, {row name: score per sequence}) for every registry property plus length.

    Scores are computed property-by-property through the registry's own `score` callables
    rather than `score_all`, so this stays correct if a property is added or its
    definition changes -- there is one definition of each property in the codebase and
    this is not a second one.
    """
    seqs = list(bench.sequences)
    targets = np.asarray(bench.targets, dtype=float)
    if max_len:
        keep = [i for i, s in enumerate(seqs) if len(s) <= max_len]
        seqs = [seqs[i] for i in keep]
        targets = targets[keep]
    rows: Dict[str, np.ndarray] = {}
    for key in PROPERTY_KEYS:
        score = get_property(key).score
        rows[key] = np.asarray([score(s) for s in seqs], dtype=float)
    rows[LENGTH_ROW] = np.asarray([float(len(s)) for s in seqs], dtype=float)
    return targets, rows


def paired_bootstrap(targets: np.ndarray, a: np.ndarray, b: np.ndarray, task: str,
                     n_boot: int, seed: int = 0) -> Dict[str, float]:
    """Bootstrap CI for metric(a) - metric(b), resampling sequences jointly.

    Jointly is the whole point: a and b are two scores of the SAME sequences, so their
    metrics are correlated, and differencing within a resample removes that shared
    variance. Independent resamples would give a much wider interval that answers a
    question nobody asked (whether two unrelated studies would disagree).
    """
    metric, _ = _metric(task)
    n = len(targets)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        y = targets[idx]
        diffs[i] = metric(y, a[idx]) - metric(y, b[idx])
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return {"delta": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "p_two_sided": float("nan"), "n_boot_valid": 0}
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Bootstrap p: fraction of resamples on the wrong side of zero, doubled. Floored at
    # 1/n_boot rather than reported as 0 -- a bootstrap cannot resolve below its own
    # resolution, and "p=0" would overstate what 2000 resamples can show.
    frac = float(np.mean(diffs <= 0.0) if np.mean(diffs) > 0 else np.mean(diffs >= 0.0))
    return {"delta": float(np.mean(diffs)), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_two_sided": max(2.0 * frac, 1.0 / diffs.size), "n_boot_valid": int(diffs.size)}


def evaluate(bench: Benchmark, n_boot: int, max_len: int, seed: int = 0) -> dict:
    """Metric per row, plus the paired proxy-vs-best-control comparison.

    **Every predictor is ORIENTED before it is compared.** A control whose metric sits on
    the far side of the null predicts the measurement just as well as one on the near
    side -- rho=-0.19 against melting temperature is a predictor with a sign, not a
    non-predictor. Negating its score turns `rho` into `-rho` and `AUC` into `1-AUC`, so
    orienting is exactly "use this predictor the right way round". Without it the
    difference `proxy - control` silently adds the two magnitudes together and manufactures
    a large, significant win for the proxy whenever the control happens to be inversely
    related (measured: it reported +0.40 where the true gap is +0.019).

    The orientation is chosen on the full sample and then held FIXED across resamples. That
    gives the control its best sign -- i.e. it is conservative for the claim under test,
    which is the direction an honest check should err in. Re-choosing it per resample would
    let the control's sign be fitted to each resample and bias the difference upward.
    """
    metric, metric_label = _metric(bench.task)
    targets, rows = score_matrix(bench, max_len)
    null = _null(bench.task)

    signed = {name: metric(targets, vals) for name, vals in rows.items()}
    oriented_rows = {name: (vals if (not np.isfinite(signed[name]) or signed[name] >= null)
                            else -vals)
                     for name, vals in rows.items()}
    oriented = {name: (v if (not np.isfinite(v) or v >= null) else 2 * null - v)
                for name, v in signed.items()}

    # Controls = everything except the property this reference is ground truth for,
    # ranked by ORIENTED strength.
    finite = {k: v for k, v in oriented.items()
              if k != bench.property_key and np.isfinite(v)}
    best_control = max(finite, key=lambda k: finite[k]) if finite else None

    out = {
        "reference": bench.name,
        "citation": bench.citation,
        "task": bench.task,
        "metric": metric_label,
        "target": bench.target_label,
        "property_under_test": bench.property_key,
        "n_sequences_scored": int(len(targets)),
        "n_dropped_noncanonical": bench.n_dropped_noncanonical,
        "n_dropped_duplicate": bench.n_dropped_duplicate,
        "max_len_filter": max_len or None,
        "null_value": null,
        "scores": signed,
        "scores_oriented": oriented,
        "best_control": best_control,
    }
    if best_control is not None:
        out["proxy_vs_best_control"] = paired_bootstrap(
            targets, oriented_rows[bench.property_key], oriented_rows[best_control],
            bench.task, n_boot, seed)
    if bench.name.startswith("deepsol"):
        out["published_reference_model"] = DEEPSOL_PUBLISHED
    return out


def format_report(results: Sequence[dict]) -> str:
    lines: List[str] = []
    for r in results:
        lines.append("")
        lines.append(f"=== {r['reference']}  ({r['metric']} vs {r['target']})")
        lines.append(f"    {r['citation']}")
        lines.append(f"    n={r['n_sequences_scored']} scored; dropped "
                     f"{r['n_dropped_noncanonical']} non-canonical, "
                     f"{r['n_dropped_duplicate']} duplicate"
                     + (f"; max_len={r['max_len_filter']}" if r["max_len_filter"] else ""))
        null = r["null_value"]
        under_test = r["property_under_test"]
        oriented = r["scores_oriented"]
        lines.append(f"    {'property':<18}{r['metric']:>14}   |{'oriented':>12}")
        for name, val in sorted(r["scores"].items(),
                                key=lambda kv: -oriented.get(kv[0], 0.0)):
            tag = "  <- under test" if name == under_test else ""
            star = "*" if name == r["best_control"] else " "
            lines.append(f"   {star}{name:<18}{val:>14.4f}   |{oriented[name]:>12.4f}{tag}")
        lines.append(f"    (* = strongest control; null = {null}; 'oriented' = the same "
                     f"predictor used the right way round)")
        cmp_ = r.get("proxy_vs_best_control")
        if cmp_:
            lines.append(f"    paired bootstrap of ORIENTED {r['metric']}: "
                         f"{under_test} - {r['best_control']}")
            lines.append(f"    delta={cmp_['delta']:+.4f}  95% CI "
                         f"[{cmp_['ci_lo']:+.4f}, {cmp_['ci_hi']:+.4f}]  "
                         f"p={cmp_['p_two_sided']:.2g}  ({cmp_['n_boot_valid']} resamples)")
        pub = r.get("published_reference_model")
        if pub:
            lines.append(f"    for scale, the reference model trained on this task: {pub}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-root", default=None,
                    help="where the references were fetched (default $GLP_DATA_ROOT/benchmarks)")
    ap.add_argument("--references", default="meltome,deepsol",
                    help="comma-separated subset of: " + ",".join(LOADERS))
    ap.add_argument("--subset", default="test",
                    help="split to score; 'test' (default) is the held-out side")
    ap.add_argument("--max-len", type=int, default=0,
                    help="drop sequences longer than this (0 = keep all). Our generations "
                         "are 100-200 aa; use e.g. 400 to check the proxy on a "
                         "length range comparable to them")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None,
                    help="write results.json here (default: print only)")
    args = ap.parse_args()

    names = [n.strip() for n in args.references.split(",") if n.strip()]
    unknown = [n for n in names if n not in LOADERS]
    if unknown:
        ap.error(f"unknown reference(s) {unknown}; choose from {sorted(LOADERS)}")

    root = args.benchmark_root
    print(f"benchmark root: {benchmark_root(root)}")
    results = []
    for name in names:
        bench = LOADERS[name](root, subset=args.subset)
        print(f"loaded {bench.name}: {len(bench)} sequences")
        results.append(evaluate(bench, args.n_boot, args.max_len, args.seed))

    print(format_report(results))

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload = {"subset": args.subset, "max_len": args.max_len or None,
                   "n_boot": args.n_boot, "seed": args.seed, "results": results}
        (out / "proxy_benchmark.json").write_text(json.dumps(payload, indent=2))
        (out / "proxy_benchmark.txt").write_text(format_report(results) + "\n")
        print(f"\nwrote {out / 'proxy_benchmark.json'}")


if __name__ == "__main__":
    main()
