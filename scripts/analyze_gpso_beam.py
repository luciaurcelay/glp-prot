#!/usr/bin/env python
"""GPS-O: does the prior's own per-position signal improve the BEAM decoder's edits?

The sweep (§50) is `score[k,a] = dPLL[k,a]/T + lambda * z(term_k) + Gumbel` with
`--beam-density-mode resid`, over lambda in {0, 0.5, 1, 2} at E=10, B=5, alphas {0, 0.257,
1} relative, both arms, both directions, 40 inits. lambda=0 is the parent and is
byte-identical to §17.4's pilot (§50), so every lambda is differenced against a baseline
that is known-good rather than merely co-run.

**Written before the fold sidecars existed**, so the analysis is fixed in advance. It
implements §51.1's three rules, which were themselves recorded before these cells were
read:

1. **Never pool over alpha.** §51 found the correction's foldability effect changes sign
   with alpha at α≈0.25–0.39 relative, and this grid straddles that crossover. A mean over
   {0, 0.257, 1} is a weighted average of a cost and a benefit whose value is set by the
   grid, not by lambda. Every number here is per-alpha.
2. **α=0 is reported first and read first.** There the lambda term acts with no steering to
   assist it, so any effect is the density term's own contribution -- the same logic that
   made §14.5's α=0 arm isolate the correction's drift. §51 also says the correction is
   purely a cost at α=0, so a lambda that helps THERE is a stronger claim than one that
   only helps at α=1.
3. **Arms stay separate.** corrected-vs-naive contrasts inherit §51 directly; the beam
   applies steering and the correction inside the marginal matrix (§17.4), so its arms are
   not exempt.

**Two axes, and the criterion needs both** (§41): property (efficacy) and foldability. A
lambda that moves one is not a win -- that is the bar every selector in §42.1/§45 failed.
So this prints, per (alpha, arm):

  efficacy      signed delta_prop, lambda minus lambda=0, paired per (init, direction)
  foldability   pLDDT and pTM, same pairing, gated and ungated
  junk          degenerate fraction per cell, Fisher-free (counts printed; the gate is
                `is_degenerate_row`, imported, never re-implemented -- CLAUDE.md)

**Matched efficacy vs matched budget** (§47.1). Budget here IS matched -- same decoder,
same E, same alpha, same arm -- so a per-alpha paired contrast is already the matched
comparison, and no frontier is needed. That stops being true if a lambda MOVES efficacy:
then a foldability difference is a trade-off, not a win, and the frontier machinery in
`plot_hre_matched_efficacy` applies. This script therefore TESTS whether efficacy moved
and says which regime each cell is in, rather than assuming either.

Usage:
  python scripts/analyze_gpso_beam.py
  python scripts/analyze_gpso_beam.py --metric ptm --out runs/gpso_beam/gpso.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import _bootstrap  # noqa: F401

from glp_plm.eval.steering_properties import is_degenerate_row

RUNS_ROOT = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
STEER = RUNS_ROOT / "uniref50_500m_4096_d24_steering"

#: lambda -> run leaf. lambda=0 is the identity cell, the parent everything is paired to.
CELLS: Dict[float, str] = {
    0.0: "steering_diffmean_hydro_beam_e10_gpso_identity",
    0.5: "steering_diffmean_hydro_beam_e10_gpsresid_lam05_n10",
    1.0: "steering_diffmean_hydro_beam_e10_gpsresid_lam1_n10",
    2.0: "steering_diffmean_hydro_beam_e10_gpsresid_lam2_n10",
}

ARMS = {"naive": False, "corrected": True}


def truthy(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "t"}


def signed(row: dict) -> Optional[float]:
    """delta_prop with the sign flipped for the down direction, so larger always means
    'more effect in the intended direction' (the convention verified in
    analyze_step3a_where.py against §14.5's documented drifts)."""
    try:
        d = float(row["delta_prop"])
    except (TypeError, ValueError, KeyError):
        return None
    return -d if (row.get("direction") or "up") == "down" else d


def load(leaf: str) -> List[dict]:
    run = STEER / leaf
    gen = sorted(run.glob("expB_*.csv"))
    if not gen:
        return []
    rows = list(csv.DictReader(gen[0].open()))
    fold = run / "fold_confidence.csv"
    conf: Dict[str, dict] = {}
    if fold.exists():
        conf = {r["sample_id"]: r for r in csv.DictReader(fold.open())}
    for r in rows:
        c = conf.get(r["sample_id"], {})
        r["_plddt"], r["_ptm"] = c.get("plddt", ""), c.get("ptm", "")
        r["_degen"] = is_degenerate_row(r)
        r["_signed"] = signed(r)
    return rows


def index(rows: List[dict]) -> Dict[Tuple, dict]:
    """(alpha, arm_bool, direction, init) -> row."""
    out = {}
    for r in rows:
        k = (r.get("alpha", ""), truthy(r.get("corrected")),
             r.get("direction") or "up", r.get("init_sequence_id", ""))
        out[k] = r
    return out


def ci95(d: List[float]) -> Tuple[float, float, float]:
    n = len(d)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = sum(d) / n
    if n < 2:
        return m, m, m
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h


def wilcoxon_p(d: List[float]) -> Optional[float]:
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


def fmt(m, lo, hi, p, n, width=9) -> str:
    ps = "n/a" if p is None else f"{p:.2g}"
    return f"{m:+{width}.4f} [{lo:+.4f}, {hi:+.4f}] p={ps:>8s} n={n:3d}"


def paired_diff(new: Dict[Tuple, dict], base: Dict[Tuple, dict], alpha: str, arm: bool,
                field: str, gated: bool) -> List[float]:
    """lambda-cell minus lambda=0, paired on (direction, init) within one (alpha, arm).

    A pair is dropped when EITHER side is degenerate under `gated`: dropping only the
    degenerate side would compare clean output against junk and call it an effect.
    """
    out = []
    for k, r in new.items():
        if k[0] != alpha or k[1] != arm:
            continue
        b = base.get(k)
        if b is None:
            continue
        if gated and (r["_degen"] or b["_degen"]):
            continue
        a_v, b_v = r.get(field), b.get(field)
        try:
            a_f, b_f = float(a_v), float(b_v)
        except (TypeError, ValueError):
            continue
        if math.isnan(a_f) or math.isnan(b_f):
            continue
        out.append(a_f - b_f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/gpso_beam/gpso_beam.json")
    ap.add_argument("--show-ungated", action="store_true",
                    help="also print the ungated contrasts (they are always computed and "
                         "always written to the JSON)")
    args = ap.parse_args()

    data = {lam: load(leaf) for lam, leaf in CELLS.items()}
    missing = [lam for lam, rows in data.items() if not rows]
    if missing:
        raise SystemExit(f"no rows for lambda {missing} -- generation incomplete?")

    idx = {lam: index(rows) for lam, rows in data.items()}
    base = idx[0.0]

    print("=" * 96)
    print("GPS-O: lambda cells MINUS lambda=0 (the byte-identical parent, §50)")
    print("paired per (direction, init) within each (alpha, arm); NEVER pooled over alpha (§51.1)")
    print("efficacy: signed delta_prop, + = more effect in the intended direction")
    print("=" * 96)

    folded = {lam: sum(1 for r in rows if r["_plddt"] not in ("", None))
              for lam, rows in data.items()}
    print("\nfold coverage:", ", ".join(f"lam{lam}={folded[lam]}/{len(data[lam])}"
                                       for lam in sorted(data)))
    if any(v == 0 for v in folded.values()):
        print("  WARNING: a cell has NO fold data. Foldability is unreadable for it; the")
        print("  efficacy axis below is still valid. Run submit_fold_many.sh first.")

    print("\ndegenerate fraction per cell (gate = is_degenerate_row, §13 finding 6):")
    for lam in sorted(data):
        n = len(data[lam])
        d = sum(1 for r in data[lam] if r["_degen"])
        print(f"  lam{lam:<4}: {d:3d}/{n} = {100.0*d/n:5.2f}%")

    report: dict = {"cells": {str(k): v for k, v in CELLS.items()},
                    "degenerate": {str(lam): sum(1 for r in data[lam] if r["_degen"])
                                   for lam in data},
                    "n_rows": {str(lam): len(data[lam]) for lam in data},
                    "contrasts": {}}

    alphas = sorted({k[0] for k in base}, key=float)
    for alpha in alphas:
        tag = "  <- READ THIS FIRST (density term with no steering to assist)" \
              if float(alpha) == 0.0 else ""
        print(f"\n{'='*96}\nalpha = {alpha}{tag}\n{'='*96}")
        for arm_name, arm in ARMS.items():
            print(f"\n  [{arm_name}]")
            for lam in sorted(l for l in CELLS if l != 0.0):
                row: dict = {}
                for label, field in (("efficacy", "_signed"), ("pLDDT", "_plddt"),
                                     ("pTM", "_ptm")):
                    g = paired_diff(idx[lam], base, alpha, arm, field, True)
                    u = paired_diff(idx[lam], base, alpha, arm, field, False)
                    if not g and not u:
                        print(f"    lam{lam:<4} {label:9s} no pairs")
                        continue
                    m, lo, hi = ci95(g)
                    p = wilcoxon_p(g)
                    print(f"    lam{lam:<4} {label:9s} gated   {fmt(m, lo, hi, p, len(g))}")
                    row[label] = {"gated": {"mean": m, "lo": lo, "hi": hi,
                                            "p": p, "n": len(g)}}
                    mu_, lo_, hi_ = ci95(u)
                    pu = wilcoxon_p(u)
                    row[label]["ungated"] = {"mean": mu_, "lo": lo_, "hi": hi_,
                                             "p": pu, "n": len(u)}
                    if args.show_ungated:
                        print(f"    {'':9s} {'':9s} ungated {fmt(mu_, lo_, hi_, pu, len(u))}")
                # Which regime is this cell in? (§47.1)
                eff = row.get("efficacy", {}).get("gated", {})
                ep = eff.get("p")
                if ep is not None:
                    if ep >= 0.05:
                        note = ("efficacy UNMOVED (p>=0.05) -> budget and efficacy both "
                                "matched, so a foldability diff is a clean win/loss")
                    else:
                        note = ("efficacy MOVED (p<0.05) -> any foldability diff is a "
                                "TRADE-OFF; needs the frontier, not this contrast (§47.1)")
                    print(f"    {'':9s} -> {note}")
                    row["regime"] = "matched" if ep >= 0.05 else "traded"
                report["contrasts"].setdefault(alpha, {}).setdefault(arm_name, {})[str(lam)] = row

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")
    print("\nREMINDER (§41): a lambda is only a win if it moves BOTH axes -- property and")
    print("foldability. Moving one is the bar every selector in §42.1/§45 failed.")


if __name__ == "__main__":
    main()
