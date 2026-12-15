#!/usr/bin/env python
"""§75 steps 2 and 3: R1 (marginal-gain crossing), R2 (compositional drift) and R3 (the
degeneracy gate as a continuous score), over the 9,600 folded trajectory rows.

Free: no GPU, no model, no generation. Reads the four 2026-12-10 trajectory runs and the
contrast file's 80 held-out REAL proteins as the natural reference.

**R1 -- does marginal gain saturate before marginal damage does?** §17.5 showed alpha
saturates; gain *per round* has never been checked. Per trajectory:

    g(r)   = sigma * (prop[r] - prop[r-1])      marginal property gain at round r
    dmg(r) = pLDDT[r-1] - pLDDT[r]             marginal foldability loss at round r

The two curves are in different units, so any "crossing" needs an exchange rate and the
crossing round is a function of it -- there is no neutral choice. This reports the two
marginal curves FIRST (the question the spec actually asks: does gain decay while damage
stays constant?), then the crossing-round distribution as a function of lambda, in units of
pool-SD of the property per pLDDT point. The pool SD is computed from the contrast file's
own real proteins, not assumed.

**R2 -- compositional drift against the real-protein range.** The correction's property
effect IS a compositional bias (§13.2/§14.5: Leu +5.9pp, Val +5.4pp) and the failure mode
is compositional (junk is 43% Val). Distance = L1 between the sequence's 20-dim AA
frequency vector and the mean over the real held-out proteins. The threshold is calibrated
the way the gate was -- the quantile that rejects 3 of the 80 real proteins -- not tuned.

**R3 -- the gate as a continuous score.** The gate is the only instrument here validated
against real proteins (3/80 rejected vs 2.9% of our output), but it is binary and post-hoc.
The continuous version is the signed margin to the nearest of its three boundaries,
normalised by that boundary:

    m(seq) = min( (n_unique - 8)/8,  (12 - max_run)/12,  (0.30 - max_frac)/0.30 )

m < 0 must mean exactly "the gate rejects it", so the script ASSERTS that sign(m) agrees
with `is_degenerate_sequence` on every row and on every real protein -- the gate has had
seven copies and one drifted, so a continuous extension that silently disagreed with it
would be the same bug in a new place. The gate is imported, never reimplemented.

Note on rule 3: §13 finding 4 bans filtering on **pLDDT**. R2 and R3 are not that -- they
are composition and complexity, and they are reported as outcomes per round, not used to
drop rows. Keep the distinction explicit because it looks superficially like the banned
move.

Caveats that travel with every number here: round 0 in these runs is the state after the
FIRST round of editing, not the init, so "round-0 foldability" is not the native protein's;
and all four runs use `--mask-selection random`, so this is one site rule.

Usage:
  python scripts/adhoc_r_rules.py --runs <dir>/..._traj [...] --contrast <...>.json \
      --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glp_plm.eval.steering_properties import (  # noqa: E402  (imported, never copied)
    GATE_MAX_SINGLE_AA_FRACTION, GATE_MIN_HOMOPOLYMER_RUN, GATE_MIN_UNIQUE_AA,
    is_degenerate_sequence, max_homopolymer_run)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
LAMBDAS = [0.01, 0.02, 0.05, 0.1, 0.2]   # pool-SD of the property per pLDDT point


def gate_margin(seq: str) -> float:
    """Signed distance to the nearest gate boundary; < 0 iff the gate rejects."""
    cnt = Counter(seq)
    return min((len(set(seq)) - GATE_MIN_UNIQUE_AA) / GATE_MIN_UNIQUE_AA,
               (GATE_MIN_HOMOPOLYMER_RUN - max_homopolymer_run(seq))
               / GATE_MIN_HOMOPOLYMER_RUN,
               (GATE_MAX_SINGLE_AA_FRACTION - max(cnt.values()) / len(seq))
               / GATE_MAX_SINGLE_AA_FRACTION)


def aa_freq(seq: str) -> np.ndarray:
    cnt = Counter(seq)
    return np.array([cnt.get(a, 0) for a in AA20], dtype=np.float64) / len(seq)


def load_run(run: Path) -> list:
    seqs = list(csv.DictReader(open(run / "round_sequences.csv")))
    fold = {r["sample_id"]: r for r in csv.DictReader(open(run / "fold_rounds.csv"))}
    out = []
    for r in seqs:
        f = fold.get(r["sample_id"])
        if not f or not f.get("plddt"):
            continue
        out.append({"run": run.name, "traj": f'{run.name}|{r["base_sample_id"]}',
                    "sample_id": r["sample_id"], "round": int(r["round"]),
                    "alpha": float(r["alpha"]), "direction": r["direction"],
                    "corrected": r["corrected"] == "True", "sequence": r["sequence"],
                    "prop": float(r["prop_current"]), "plddt": float(f["plddt"]),
                    "ptm": float(f["ptm"]), "length": int(r["length"])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for r in args.runs:
        rows += load_run(Path(r))
    print(f"[§75] {len(rows)} folded (sequence, round) rows from {len(args.runs)} runs")

    gd = json.loads(Path(args.contrast).read_text())
    real = [(r["sequence"] if isinstance(r, dict) else r)
            for r in list(gd["heldout"]) + list(gd.get("heldout_high") or [])]
    prop_key = gd.get("property", "gravy")
    real_prop = np.array([float(r[prop_key]) for r in
                          list(gd["heldout"]) + list(gd.get("heldout_high") or [])])
    pool_sd = float(real_prop.std(ddof=1))
    print(f"[§75] {len(real)} real held-out proteins; pool SD of {prop_key} = "
          f"{pool_sd:.4f} (computed, not assumed)")

    # ---- the continuous gate must BE the gate ---------------------------------------
    bad = 0
    for s in [r["sequence"] for r in rows] + real:
        if (gate_margin(s) < 0) != is_degenerate_sequence(s):
            bad += 1
    if bad:
        raise SystemExit(f"continuous gate margin disagrees with is_degenerate_sequence "
                         f"on {bad} sequences -- the extension is not the gate")
    print(f"[§75] gate margin agrees with is_degenerate_sequence on all "
          f"{len(rows) + len(real)} sequences (rows + real)")

    real_mean_freq = np.mean([aa_freq(s) for s in real], axis=0)
    real_dist = np.array([np.abs(aa_freq(s) - real_mean_freq).sum() for s in real])
    # calibrated exactly as the gate was: the cut that rejects 3 of 80 real proteins
    r2_thresh = float(np.sort(real_dist)[-3])
    real_margin = np.array([gate_margin(s) for s in real])
    print(f"[§75] R2 threshold = {r2_thresh:.4f} L1 (rejects "
          f"{int((real_dist >= r2_thresh).sum())}/{len(real)} real proteins); "
          f"real gate margin: median {np.median(real_margin):+.3f}, "
          f"{int((real_margin < 0).sum())}/{len(real)} rejected")

    for r in rows:
        r["comp_dist"] = float(np.abs(aa_freq(r["sequence"]) - real_mean_freq).sum())
        r["gate_margin"] = float(gate_margin(r["sequence"]))
        r["degenerate"] = bool(is_degenerate_sequence(r["sequence"]))

    traj = defaultdict(list)
    for i, r in enumerate(rows):
        traj[r["traj"]].append(i)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "r_rules_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "traj", "sample_id", "round", "alpha",
                                           "direction", "corrected", "length", "plddt",
                                           "ptm", "prop", "comp_dist", "gate_margin",
                                           "degenerate"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    alphas = sorted({r["alpha"] for r in rows})
    rounds = sorted({r["round"] for r in rows})

    # ---- R1: the two marginal curves -------------------------------------------------
    print(f"\n==== R1: marginal curves per round (mean over trajectories) ====")
    marg = {}
    for a in alphas:
        for c in (False, True):
            keys = [k for k, idxs in traj.items()
                    if rows[idxs[0]]["alpha"] == a and rows[idxs[0]]["corrected"] == c]
            if not keys:
                continue
            g_by_r, d_by_r = defaultdict(list), defaultdict(list)
            for k in keys:
                seq = sorted(traj[k], key=lambda i: rows[i]["round"])
                sgn = 1.0 if rows[seq[0]]["direction"] == "up" else -1.0
                for prev, cur in zip(seq, seq[1:]):
                    q = rows[cur]["round"]
                    g_by_r[q].append(sgn * (rows[cur]["prop"] - rows[prev]["prop"]))
                    d_by_r[q].append(rows[prev]["plddt"] - rows[cur]["plddt"])
            cell = {"alpha": a, "corrected": bool(c), "n_traj": len(keys),
                    "gain": {int(q): float(np.mean(v)) for q, v in sorted(g_by_r.items())},
                    "damage": {int(q): float(np.mean(v)) for q, v in sorted(d_by_r.items())}}
            marg[f"a{a}/{'corr' if c else 'naive'}"] = cell
            print(f"\n alpha={a:.2f} {'corrected' if c else 'naive':>9} "
                  f"(n_traj={len(keys)})")
            print("   round      " + " ".join(f"{q:>7}" for q in sorted(g_by_r)))
            print("   gain/rnd   " + " ".join(f"{cell['gain'][q]:7.4f}"
                                              for q in sorted(g_by_r)))
            print("   gain/poolSD" + " ".join(f"{cell['gain'][q] / pool_sd:7.3f}"
                                              for q in sorted(g_by_r)))
            print("   damage/rnd " + " ".join(f"{cell['damage'][q]:7.3f}"
                                              for q in sorted(d_by_r)))
    print("\n  R1's premise is gain DECAYING while damage stays flat. Read the two rows.")

    # ---- R1: the crossing, as a function of the exchange rate ------------------------
    print(f"\n==== R1: crossing round vs exchange rate lambda (poolSD per pLDDT point) ====")
    print(f"{'alpha':>6} {'arm':>10} {'n':>5} | " + " ".join(
        f"{('L=' + str(l)):>18}" for l in LAMBDAS))
    print(f"{'':>6} {'':>10} {'':>5} | " + " ".join(f"{'median (never%)':>18}"
                                                    for _ in LAMBDAS))
    cross = {}
    for a in alphas:
        for c in (False, True):
            keys = [k for k, idxs in traj.items()
                    if rows[idxs[0]]["alpha"] == a and rows[idxs[0]]["corrected"] == c]
            if not keys:
                continue
            cells = {}
            for lam in LAMBDAS:
                stops = []
                for k in keys:
                    seq = sorted(traj[k], key=lambda i: rows[i]["round"])
                    sgn = 1.0 if rows[seq[0]]["direction"] == "up" else -1.0
                    stop = None
                    for prev, cur in zip(seq, seq[1:]):
                        g = sgn * (rows[cur]["prop"] - rows[prev]["prop"]) / pool_sd
                        d = rows[prev]["plddt"] - rows[cur]["plddt"]
                        if g < lam * d:
                            stop = rows[prev]["round"]
                            break
                    stops.append(stop)
                ok = [s for s in stops if s is not None]
                cells[lam] = {"median": float(np.median(ok)) if ok else None,
                              "mean": float(np.mean(ok)) if ok else None,
                              "sd": float(np.std(ok, ddof=1)) if len(ok) > 1 else None,
                              "frac_never": 1 - len(ok) / len(stops)}
            cross[f"a{a}/{'corr' if c else 'naive'}"] = cells
            print(f"{a:>6.2f} {'corrected' if c else 'naive':>10} {len(keys):>5} | "
                  + " ".join(
                      f"{(str(cells[l]['median']) + ' (' + str(round(cells[l]['frac_never'] * 100)) + '%)'):>18}"
                      for l in LAMBDAS))
    print("  'never' = the rule never fires inside 10 rounds at that exchange rate.")

    # ---- R2 and R3 along the loop ----------------------------------------------------
    print(f"\n==== R2 / R3 along the loop (mean over trajectories) ====")
    print(f"{'alpha':>6} {'arm':>10} | {'round':>5} " + " ".join(
        f"{n:>9}" for n in ("comp_dist", "frac>thr", "gate_marg", "frac<0", "pLDDT")))
    loop = {}
    for a in alphas:
        for c in (False, True):
            m0 = [r for r in rows if r["alpha"] == a and r["corrected"] == c]
            if not m0:
                continue
            per_round = {}
            for q in rounds:
                s = [r for r in m0 if r["round"] == q]
                if not s:
                    continue
                per_round[int(q)] = {
                    "comp_dist": float(np.mean([r["comp_dist"] for r in s])),
                    "frac_over_thresh": float(np.mean([r["comp_dist"] >= r2_thresh
                                                       for r in s])),
                    "gate_margin": float(np.mean([r["gate_margin"] for r in s])),
                    "frac_degenerate": float(np.mean([r["degenerate"] for r in s])),
                    "plddt": float(np.mean([r["plddt"] for r in s]))}
            loop[f"a{a}/{'corr' if c else 'naive'}"] = per_round
            for q in (rounds[0], rounds[len(rounds) // 2], rounds[-1]):
                if q not in per_round:
                    continue
                d = per_round[q]
                print(f"{a:>6.2f} {'corrected' if c else 'naive':>10} | {q:>5} "
                      f"{d['comp_dist']:9.4f} {d['frac_over_thresh']:9.3f} "
                      f"{d['gate_margin']:9.4f} {d['frac_degenerate']:9.3f} "
                      f"{d['plddt']:9.1f}")
    print(f"  R2 threshold {r2_thresh:.4f} rejects 3/80 real proteins; R3 margin < 0 IS "
          f"the gate.\n  Both are reported as outcomes per round -- neither filters any "
          f"row (§13 finding 4).")

    # per-trajectory crossing rounds for R2 and R3
    print(f"\n==== R2 / R3 as stopping rules: first round that crosses ====")
    print(f"{'alpha':>6} {'arm':>10} {'n':>5} | {'R2 median':>10} {'never%':>7} | "
          f"{'R3 median':>10} {'never%':>7}")
    stop_summary = {}
    for a in alphas:
        for c in (False, True):
            keys = [k for k, idxs in traj.items()
                    if rows[idxs[0]]["alpha"] == a and rows[idxs[0]]["corrected"] == c]
            if not keys:
                continue
            res = {}
            for name, test in (("R2", lambda r: r["comp_dist"] >= r2_thresh),
                               ("R3", lambda r: r["gate_margin"] < 0)):
                stops = []
                for k in keys:
                    seq = sorted(traj[k], key=lambda i: rows[i]["round"])
                    hit = next((rows[i]["round"] for i in seq if test(rows[i])), None)
                    stops.append(hit)
                ok = [s for s in stops if s is not None]
                res[name] = {"median": float(np.median(ok)) if ok else None,
                             "frac_never": 1 - len(ok) / len(stops),
                             "n_traj": len(stops)}
            stop_summary[f"a{a}/{'corr' if c else 'naive'}"] = res
            print(f"{a:>6.2f} {'corrected' if c else 'naive':>10} {len(keys):>5} | "
                  f"{str(res['R2']['median']):>10} {res['R2']['frac_never'] * 100:7.1f} | "
                  f"{str(res['R3']['median']):>10} {res['R3']['frac_never'] * 100:7.1f}")

    (out / "r_rules_summary.json").write_text(json.dumps(
        {"n_rows": len(rows), "n_trajectories": len(traj),
         "runs": [Path(r).name for r in args.runs], "pool_sd": pool_sd,
         "r2_threshold": r2_thresh, "n_real": len(real),
         "real_gate_rejected": int((real_margin < 0).sum()),
         "R1_marginal": marg, "R1_crossing": cross,
         "R2_R3_loop": loop, "R2_R3_stops": stop_summary}, indent=2))
    print(f"\n[§75] wrote {out}/r_rules_summary.json")


if __name__ == "__main__":
    main()
