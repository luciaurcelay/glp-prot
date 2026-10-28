#!/usr/bin/env python
"""§46.1 item 2: does §38.4's "correction helps random at r30" survive §19.2's pooling?

Two numbers on this branch disagree about what the SDEdit correction costs at 30 rounds:

  §38.4  corrected+random minus naive+random, gravy, r30:  **+3.1 pLDDT, +0.033 pTM**
  §19.2  corrected minus naive, pooled over three properties, r30:  **-0.012 pTM** (p=0.43,
         n=235), which CLAUDE.md recorded as "closed"

§38.4 flagged its own cell as not-to-be-quoted until this is resolved. Both are 30 rounds,
so the rounds grid does not explain it. This script re-reads the CSVs already on disk and
tests the three explanations that do not need a GPU:

1. **Metric.** §19.2's r30 pooling is reported in pTM only. pLDDT at r30 was never quoted
   there, and §19.2's own §(a) note says pTM "is brutal to anything non-compact" while
   clean pLDDT tells a different story. If the pooled pLDDT at r30 is positive, the two
   numbers were never in conflict -- they are different metrics on the same rows.
2. **Property mix.** §19.2 pools gravy + charge + instability; §38.4 is gravy alone. A
   positive gravy cell inside a null pool is not a contradiction, it is a per-property
   effect the pooling averaged away. Reported per property here.
3. **Run set.** The two live in different run families (§19.2's canonical `_rel_*_n40`
   runs vs §38.4's step-3A `3a_random_gravy_n20`), which differ in more than rounds. If
   the gravy cell disagrees ACROSS families, the explanation is the runs, not the property.

Everything is paired on (init_sequence_id, alpha, direction) within a run, which is the
contrast both sections claim to report; the pairing is what makes "corrected minus naive"
a within-protein difference rather than two marginal means. Gated and ungated are both
printed because CLAUDE.md requires effects quoted both ways, and because the gate is
affected by the treatment.

Nothing here is new data. It is a re-read, which is what §46.1 called it.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import _bootstrap  # noqa: F401

from glp_plm.eval.steering_properties import is_degenerate_row

RUNS_ROOT = Path("/gpfs/projects/bsc70/bsc070332/glp-prot-runs")

#: §19.2's pooled family: the three canonical 30-round property runs (2026-08-18).
POOLED = {
    "gravy": "steering_crg/steering_diffmean_hydro_rel_gravy_n40",
    "charge": "steering_crg/steering_diffmean_charge_rel_charge_n40",
    "instability": "steering_crg/steering_diffmean_instability_rel_instability_n40",
}

#: §38.4's cell: the step-3A `random` arm at 30 rounds, gravy.
CELL = {
    "gravy (step3A random r30)":
        "uniref50_500m_4096_d24_steering/steering_diffmean_hydro_3a_random_gravy_n20",
}


def truthy(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "t"}


def load(run_dir: Path) -> List[dict]:
    """Generation rows joined to the fold sidecar on sample_id."""
    gen = sorted(run_dir.glob("expB_*.csv"))
    if not gen:
        return []
    rows = list(csv.DictReader(gen[0].open()))
    fold = run_dir / "fold_confidence.csv"
    if not fold.exists():
        return []
    conf = {r["sample_id"]: r for r in csv.DictReader(fold.open())}
    out = []
    for r in rows:
        c = conf.get(r["sample_id"])
        if not c:
            continue
        r["_plddt"], r["_ptm"] = c.get("plddt", ""), c.get("ptm", "")
        out.append(r)
    return out


def paired(rows: List[dict], metric: str, gated: bool) -> List[float]:
    """corrected minus naive, paired on (init, alpha, direction).

    `gated` drops a PAIR when either side is degenerate: dropping only the degenerate side
    would compare a clean row against a junk row and call the difference an effect.
    """
    key_of = lambda r: (r.get("init_sequence_id", ""), r.get("alpha", ""),
                        r.get("direction", "up"))
    arms: Dict[Tuple, Dict[bool, dict]] = {}
    for r in rows:
        arms.setdefault(key_of(r), {})[truthy(r.get("corrected"))] = r
    diffs = []
    for _, pair in arms.items():
        if True not in pair or False not in pair:
            continue
        c, n = pair[True], pair[False]
        if gated and (is_degenerate_row(c) or is_degenerate_row(n)):
            continue
        try:
            a, b = float(c[metric]), float(n[metric])
        except (TypeError, ValueError, KeyError):
            continue
        if math.isnan(a) or math.isnan(b):
            continue
        diffs.append(a - b)
    return diffs


def wilcoxon_p(d: List[float]) -> Optional[float]:
    """Two-sided Wilcoxon signed-rank via normal approximation (n is large here)."""
    nz = [x for x in d if x != 0.0]
    n = len(nz)
    if n < 10:
        return None
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w = sum(r for r, x in zip(ranks, nz) if x > 0)
    mu = n * (n + 1) / 4.0
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sd == 0:
        return None
    z = (w - mu) / sd
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))


def ci95(d: List[float]) -> Tuple[float, float, float]:
    n = len(d)
    m = sum(d) / n
    if n < 2:
        return m, m, m
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h


def report(label: str, rows: List[dict]) -> Dict[str, List[float]]:
    print(f"\n--- {label}  ({len(rows)} rows with fold data)")
    kept = {}
    for metric, name in (("_plddt", "pLDDT"), ("_ptm", "pTM")):
        for gated in (True, False):
            d = paired(rows, metric, gated)
            tag = "gated" if gated else "ungated"
            if not d:
                print(f"    {name:6s} {tag:7s}  no pairs")
                continue
            m, lo, hi = ci95(d)
            p = wilcoxon_p(d)
            ps = "n/a" if p is None else f"{p:.2g}"
            print(f"    {name:6s} {tag:7s} n={len(d):4d}  "
                  f"mean {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  Wilcoxon p={ps}")
            if gated:
                kept[name] = d
    return kept


def main() -> None:
    print("=" * 78)
    print("corrected MINUS naive at 30 rounds, paired on (init, alpha, direction)")
    print("positive = the correction FOLDS BETTER than naive")
    print("=" * 78)

    pooled_plddt: List[float] = []
    pooled_ptm: List[float] = []

    print("\n### §19.2's pooled family, split by property")
    for prop, rel in POOLED.items():
        rows = load(RUNS_ROOT / rel)
        if not rows:
            print(f"\n--- {prop}: no rows/fold at {rel}")
            continue
        kept = report(f"{prop}  [{rel}]", rows)
        pooled_plddt += kept.get("pLDDT", [])
        pooled_ptm += kept.get("pTM", [])

    print("\n### the three pooled (gated), which is §19.2's own estimator")
    for name, d in (("pLDDT", pooled_plddt), ("pTM", pooled_ptm)):
        if not d:
            continue
        m, lo, hi = ci95(d)
        p = wilcoxon_p(d)
        ps = "n/a" if p is None else f"{p:.2g}"
        print(f"    {name:6s} n={len(d):4d}  mean {m:+.4f}  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]  Wilcoxon p={ps}")

    print("\n### §38.4's cell, the one flagged as not-to-be-quoted")
    for label, rel in CELL.items():
        rows = load(RUNS_ROOT / rel)
        if not rows:
            print(f"\n--- {label}: no rows/fold at {rel}")
            continue
        report(f"{label}  [{rel}]", rows)

    print("\n" + "=" * 78)
    print("Read the pooled pTM against §19.2's -0.012 (p=0.43, n=235) and the pooled")
    print("pLDDT against the fact that §19.2 never quoted pLDDT at r30. If pLDDT is")
    print("positive where pTM is null, the two sections were measuring different things")
    print("and neither was wrong.")


if __name__ == "__main__":
    main()
