#!/usr/bin/env python
"""GPS-D: does the BEAM decoder dominate masked Gibbs, or just sit on the same curve?

§47.1 registered GPS-D as "GPS-0's steer-and-correct on the beam decoder" and named the
one thing that would kill it: **that the foldability advantage is just "it edits less."**
E single-residue edits is a smaller perturbation than 30 rounds x 10%, and a method that
moves the property less SHOULD fold better -- the trade-off line again, in a new decoder.
So the comparison must be at **matched efficacy, not matched budget**.

§17.6 finding 3 already answered this **by extrapolation**: "beam and gibbs are the SAME
efficacy/naturalness curve, parameterised by edit count ... extrapolating the beam frontier
to that many edits lands where gibbs sits." Finding 4 left the opposite open -- beam is
cleaner *per edit* (4.6% junk at E=50 vs gibbs's 8.5%), so beam may *dominate* the shared
curve. Those two cannot both be the headline, and the difference is the whole of GPS-D.

**This script replaces the extrapolation with a measurement, on cells already on disk.**
§47.1 called them "n10 pilots, never promoted to the n20 canon and never folded against the
gibbs cells in a paired way." The n is wrong: `--n-sequences` is ignored for Exp B
(`run_steering.py:2694`, the bug §50 found when its 2-start identity check came back with
40), so every beam cell ran at **40 inits / 480 rows** and all four are folded. And the
matched gibbs comparator exists: `confpilot_random` shares the inits, the alpha grid, the
alpha mode, the contrast file, `alpha_scale`, `vector_norm` and `mask_selection=random`
with the beam cells -- verified in `summary.json` -- so the decoder is the only difference.
No GPU is needed; this is a re-analysis.

TWO comparisons, and only the second one is the test:

  A. **beam_E minus gibbs, paired per (direction, init)** within each (alpha, arm). Matched
     inits, NOT matched budget. Reported because it is what a naive read would quote, and
     labelled as confounded, because it is exactly what §47.1's kill condition is about.

  B. **Does the gibbs point lie ON the beam frontier or BELOW it?** Per (alpha, arm), fit
     foldability on efficacy across the four beam E points, predict at the gibbs cell's own
     efficacy, and take the residual `gibbs_fold - predicted`. Bootstrap over init ids
     (resampling inits, recomputing every cell mean and refitting) gives its CI.

       residual ~ 0  -> one shared curve: §17.6 finding 3 confirmed, and GPS-D dies by its
                        own preregistered condition.
       residual < 0  -> gibbs is below the beam frontier: beam dominates at matched
                        efficacy, and GPS-D is a real effect rather than a smaller edit.
       residual > 0  -> gibbs dominates; GPS-D is worse than the thing it replaces.

     **Extrapolation is flagged, not silently tolerated.** If the gibbs efficacy falls
     outside the span of the four beam points, the prediction is an extrapolation -- the
     precise weakness of §17.6 finding 3 -- and the line says so. At alpha=0 there is no
     steering, so the beam points have almost no efficacy spread and the fit is
     ill-conditioned by construction; that cell is reported for its drift, not its slope.

House rules this obeys, all recorded before these cells were read:

* **Never pool over alpha** (§51.1 rule 1): the correction's foldability effect changes
  sign with alpha (§51), so a mean over the grid is a weighted average of a cost and a
  benefit whose value is set by the grid. Every number is per-alpha.
* **alpha=0 first** (§51.1 rule 2): there the decoder acts with no steering to assist it.
* **Arms stay separate** (§51.1 rule 3).
* **Gated and ungated, both** (§13 finding 6), and the degenerate fraction is an OUTCOME
  per cell, never a filter (§13 finding 4).
* The gate is `is_degenerate_row`, imported. One definition per thing (CLAUDE.md).

Usage:
  python scripts/analyze_gpsd_decoder.py
  python scripts/analyze_gpsd_decoder.py --metric ptm --boot 4000
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import _bootstrap  # noqa: F401

from glp_plm.eval.steering_properties import is_degenerate_row

# Reused rather than re-derived: identical sign convention, CI and Wilcoxon as the GPS-O
# analysis, so the two sections' numbers are comparable (CLAUDE.md: one definition).
from analyze_gpso_beam import ci95, fmt, signed, truthy, wilcoxon_p

RUNS_ROOT = Path(os.environ.get("GLP_RUNS_ROOT", "runs"))
STEER = RUNS_ROOT / "steering_crg"

GIBBS = "steering_diffmean_hydro_confpilot_random_n10"
#: edit budget E -> run leaf. The beam frontier, §17.4/§17.6.
BEAM: Dict[int, str] = {
    5: "steering_diffmean_hydro_beam_e5_n10",
    10: "steering_diffmean_hydro_beam_e10_n10",
    25: "steering_diffmean_hydro_beam_e25_n10",
    50: "steering_diffmean_hydro_beam_e50_n10",
}

ARMS = {"naive": False, "corrected": True}

#: keys that must agree between the gibbs comparator and every beam cell for the decoder to
#: be the only difference. Checked, not assumed -- §50's config-swap argument was only
#: convincing because it was verified against byte-identical output.
MATCH_KEYS = ("steered_property", "alpha_mode", "mask_selection", "alpha_scale",
              "vector_norm", "contrast_path", "contrast_match_length")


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


def summary(leaf: str) -> dict:
    p = STEER / leaf / "metrics" / "summary.json"
    return json.load(p.open()) if p.exists() else {}


def cell(rows: List[dict], alpha: str, arm: bool) -> List[dict]:
    return [r for r in rows
            if r.get("alpha", "") == alpha and truthy(r.get("corrected")) == arm]


def val(r: dict, field: str) -> Optional[float]:
    try:
        f = float(r.get(field))
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def means(rows: Sequence[dict], field: str, gated: bool) -> Tuple[Optional[float], Optional[float], int]:
    """(mean efficacy, mean `field`, n) over one cell, dropping degenerate rows if gated.

    Both means come from the SAME row set, so a cell's efficacy and its foldability are
    always computed on the same sequences -- otherwise the frontier mixes populations.
    """
    eff, fol = [], []
    for r in rows:
        if gated and r["_degen"]:
            continue
        e, f = r["_signed"], val(r, field)
        if e is None or f is None:
            continue
        eff.append(e)
        fol.append(f)
    if not eff:
        return None, None, 0
    return sum(eff) / len(eff), sum(fol) / len(fol), len(eff)


def ols(xs: Sequence[float], ys: Sequence[float]) -> Optional[Tuple[float, float]]:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope, my - slope * mx


def frontier_residual(beam: Dict[int, List[dict]], gib: List[dict], field: str,
                      gated: bool) -> Optional[dict]:
    """gibbs foldability minus what the beam frontier predicts at gibbs's own efficacy."""
    pts = []
    for e in sorted(beam):
        x, y, n = means(beam[e], field, gated)
        if x is not None:
            pts.append((e, x, y, n))
    gx, gy, gn = means(gib, field, gated)
    if len(pts) < 2 or gx is None:
        return None
    fit = ols([p[1] for p in pts], [p[2] for p in pts])
    if fit is None:
        return None
    slope, intercept = fit
    lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
    span = hi - lo
    return {
        "points": [{"E": p[0], "efficacy": p[1], "fold": p[2], "n": p[3]} for p in pts],
        "gibbs": {"efficacy": gx, "fold": gy, "n": gn},
        "slope": slope, "intercept": intercept,
        "predicted": slope * gx + intercept,
        "residual": gy - (slope * gx + intercept),
        "extrapolated": not (lo <= gx <= hi),
        # how far outside the beam span, in units of that span; 0 when interpolating.
        "extrap_frac": 0.0 if lo <= gx <= hi or span <= 0
                       else (lo - gx) / span if gx < lo else (gx - hi) / span,
        "beam_efficacy_span": span,
    }


def boot_residual(beam_rows: Dict[int, List[dict]], gib_rows: List[dict], field: str,
                  gated: bool, n_boot: int, rng: random.Random) -> Optional[Tuple[float, float]]:
    """CI on the frontier residual, resampling INIT IDS (the unit of pairing) with
    replacement and recomputing every cell mean and the fit inside each draw."""
    def by_init(rows: List[dict]) -> Dict[str, List[dict]]:
        out: Dict[str, List[dict]] = {}
        for r in rows:
            out.setdefault(r.get("init_sequence_id", ""), []).append(r)
        return out

    beam_idx = {e: by_init(rs) for e, rs in beam_rows.items()}
    gib_idx = by_init(gib_rows)
    inits = sorted(set(gib_idx) & set.intersection(*[set(v) for v in beam_idx.values()]))
    if len(inits) < 4:
        return None
    out = []
    for _ in range(n_boot):
        draw = [inits[rng.randrange(len(inits))] for _ in inits]
        b = {e: [r for i in draw for r in idx.get(i, [])] for e, idx in beam_idx.items()}
        g = [r for i in draw for r in gib_idx.get(i, [])]
        res = frontier_residual(b, g, field, gated)
        if res is not None:
            out.append(res["residual"])
    if len(out) < n_boot // 2:
        return None
    out.sort()
    return out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]


def paired(a: List[dict], b: List[dict], field: str, gated: bool) -> List[float]:
    """beam minus gibbs on (direction, init). A pair is dropped when EITHER side is
    degenerate under `gated`: dropping only one side compares clean output against junk."""
    key = lambda r: (r.get("direction") or "up", r.get("init_sequence_id", ""))
    bi = {key(r): r for r in b}
    out = []
    for r in a:
        o = bi.get(key(r))
        if o is None or (gated and (r["_degen"] or o["_degen"])):
            continue
        x = r["_signed"] if field == "_signed" else val(r, field)
        y = o["_signed"] if field == "_signed" else val(o, field)
        if x is None or y is None:
            continue
        out.append(x - y)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="plddt", choices=["plddt", "ptm", "both"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/gpsd_decoder/gpsd_decoder.json")
    args = ap.parse_args()

    fields = [("pLDDT", "_plddt")] if args.metric == "plddt" else \
             [("pTM", "_ptm")] if args.metric == "ptm" else \
             [("pLDDT", "_plddt"), ("pTM", "_ptm")]

    gib_rows = load(GIBBS)
    beam_rows = {e: load(leaf) for e, leaf in BEAM.items()}
    if not gib_rows or not all(beam_rows.values()):
        raise SystemExit("missing cells; expected them under %s" % STEER)

    # --- the decoder is the only difference: checked, not assumed -------------------
    gs = summary(GIBBS)
    mismatch = []
    for e, leaf in BEAM.items():
        bs = summary(leaf)
        for k in MATCH_KEYS:
            if gs.get(k) != bs.get(k):
                mismatch.append((e, k, gs.get(k), bs.get(k)))
    print("=" * 96)
    print("GPS-D: beam vs masked gibbs, on cells already on disk (§47.1's matched-efficacy test)")
    print("=" * 96)
    if mismatch:
        print("\n!! SETUP MISMATCH -- the decoder is NOT the only difference; numbers below are void:")
        for e, k, a, b in mismatch:
            print(f"     E={e:<3} {k}: gibbs={a!r} beam={b!r}")
    else:
        print(f"\nsetup identical across all five cells on {', '.join(MATCH_KEYS)}")
    shared = set(r["init_sequence_id"] for r in gib_rows)
    for rs in beam_rows.values():
        shared &= set(r["init_sequence_id"] for r in rs)
    print(f"shared inits: {len(shared)}   gibbs rows: {len(gib_rows)}   "
          + "   ".join(f"E{e}: {len(rs)}" for e, rs in sorted(beam_rows.items())))
    for name, rs in [("gibbs", gib_rows)] + [(f"beam E={e}", r) for e, r in sorted(beam_rows.items())]:
        folded = sum(1 for r in rs if val(r, "_plddt") is not None)
        print(f"  {name:<12} folded {folded}/{len(rs)}   degenerate "
              f"{sum(1 for r in rs if r['_degen'])}/{len(rs)} = "
              f"{100.0 * sum(1 for r in rs if r['_degen']) / max(1, len(rs)):.2f}%")

    alphas = sorted(set(r.get("alpha", "") for r in gib_rows), key=lambda s: float(s))
    rng = random.Random(args.seed)
    out: dict = {"gibbs": GIBBS, "beam": BEAM, "mismatch": mismatch, "cells": {}}

    for alpha in alphas:
        head = f"alpha = {alpha}"
        if float(alpha) == 0.0:
            head += "   <- READ FIRST (decoder with no steering to assist it); the frontier" \
                    " slope is ill-conditioned here by construction"
        print("\n" + "=" * 96)
        print(head)
        print("=" * 96)
        for arm_name, arm in ARMS.items():
            gib_c = cell(gib_rows, alpha, arm)
            beam_c = {e: cell(rs, alpha, arm) for e, rs in beam_rows.items()}
            print(f"\n  [{arm_name}]")

            # ---- A. the confounded contrast, reported as such -----------------------
            print("    A. beam_E minus gibbs, paired on (direction, init)"
                  "  -- MATCHED INITS, NOT MATCHED BUDGET (§47.1: confounded by 'edits less')")
            for e in sorted(beam_c):
                for gated in (True, False):
                    tag = "gated  " if gated else "ungated"
                    d = paired(beam_c[e], gib_c, "_signed", gated)
                    m, lo, hi = ci95(d)
                    print(f"       E={e:<3} {tag} efficacy {fmt(m, lo, hi, wilcoxon_p(d), len(d))}")
                    for label, field in fields:
                        d = paired(beam_c[e], gib_c, field, gated)
                        m, lo, hi = ci95(d)
                        print(f"       {'':<5} {tag} {label:<8} {fmt(m, lo, hi, wilcoxon_p(d), len(d))}")

            # ---- B. the test -------------------------------------------------------
            print("    B. THE TEST -- does gibbs sit ON the beam frontier (shared curve, §17.6"
                  " finding 3) or BELOW it (beam dominates, §17.6 finding 4)?")
            for label, field in fields:
                for gated in (True, False):
                    tag = "gated  " if gated else "ungated"
                    res = frontier_residual(beam_c, gib_c, field, gated)
                    if res is None:
                        print(f"       {tag} {label:<8} frontier not estimable")
                        continue
                    ci = boot_residual(beam_c, gib_c, field, gated, args.boot, rng)
                    pts = "  ".join(f"E{p['E']}:({p['efficacy']:+.2f},{p['fold']:.1f})"
                                    for p in res["points"])
                    print(f"       {tag} {label:<8} beam frontier {pts}   slope={res['slope']:+.2f}")
                    bar = (f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "[CI n/a]")
                    flag = ""
                    if res["extrapolated"]:
                        flag = (f"  !! EXTRAPOLATED {res['extrap_frac']:.2f} spans beyond the"
                                f" beam points -- §17.6 finding 3's exact weakness")
                    print(f"       {'':<7} {'':<8} gibbs ({res['gibbs']['efficacy']:+.2f},"
                          f"{res['gibbs']['fold']:.1f})  predicted {res['predicted']:.1f}"
                          f"  residual {res['residual']:+.2f} {bar}{flag}")
                    if ci and not res["extrapolated"]:
                        verdict = ("gibbs BELOW frontier -> beam dominates at matched efficacy"
                                   if ci[1] < 0 else
                                   "gibbs ABOVE frontier -> gibbs dominates" if ci[0] > 0 else
                                   "residual covers zero -> ONE SHARED CURVE; GPS-D dies by "
                                   "its own §47.1 condition")
                        print(f"       {'':<7} {'':<8} -> {verdict}")
                    out["cells"].setdefault(alpha, {}).setdefault(arm_name, {})[
                        f"{label}_{'gated' if gated else 'ungated'}"] = {
                            **res, "ci95": list(ci) if ci else None}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2, default=str)
    print(f"\nwrote {args.out}")
    print("\nREMINDER (§47.1): GPS-D's kill condition is that its foldability advantage is just"
          "\n'it edits less'. Comparison A cannot distinguish that; only B can. And (§41) a"
          "\nwin must move BOTH axes -- efficacy and foldability.")


if __name__ == "__main__":
    main()
