#!/usr/bin/env python
"""Step 3A: did letting the PRIOR choose WHERE to edit beat a uniform random mask?

Reads the selection arms of `submit_step3a_where.sh` -- `random` (the control), `off_manifold`
and `typical` -- and applies the decision rule fixed in docs/PLAN_steps_3_4.md BEFORE any
of it ran:

    if either variant beats random at the same budget -> extend
    if neither does                                   -> discard, and report that

Three things this script is careful about, each because getting it wrong has already cost
this project a wrong conclusion:

1. **Effects are differenced against each arm's OWN alpha=0 run**, paired per init
   (`steering_attributable`). The SDEdit correction moves GRAVY by +1.15 on its own at
   alpha=0, so a raw corrected-vs-naive gap is not a steering effect (§14.5 finding 1).
   The same hazard applies here: a selection rule could shift the property without any
   steering, and only the alpha=0 arm separates the two.
2. **pLDDT/pTM come from the `fold_confidence.csv` sidecar**, merged on sample_id -- they
   are empty in the generation CSV by design, and reporting on the gate alone once
   reversed half a conclusion (§21.2).
3. **Structural means are over gate-passing rows on both sides.** Degenerate sequences
   score ~66 pLDDT against ~53 for clean output, so removing junk looks like lowering
   quality if the mean is taken over everything.

Sign convention, verified rather than assumed: `signed_delta` flips the sign for
direction='down' so a larger number always means "more effect in the intended direction".
The reader was checked against the canonical run's documented alpha=0 drifts (§14.5
finding 1-2) and reproduces them exactly on RAW deltas -- up/corrected +1.1450 (doc
+1.15), up/naive +0.3333 (doc +0.35), down/corrected +0.5362 (doc +0.54), down/naive
-0.2914 (doc -0.28) -- so the columns are being read as intended before any sign is
applied.

Usage:
  python scripts/analyze_step3a_where.py --tag n20
  python scripts/analyze_step3a_where.py --runs random=<dir> off_manifold=<dir> typical=<dir>
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from glp_plm.eval.steering_properties import (  # noqa: E402
    find_run_csv, is_degenerate_row, resolve_contrast, row_delta, PROPERTIES,
)

#: Default arms: the three `submit_step3a_where.sh` runs. `--arms` overrides this, which is
#: how the published editing-site rules join the comparison (`relatedness` = Huang et al.
#: Eq. 4, `confidence` = the MLM's own p(x_i|context)) without re-running the control. Any
#: arm list must keep `random` -- every number here is a paired delta against it.
DEFAULT_ARMS = ("random", "off_manifold", "typical")


def _merge_fold(run_dir: Path, rows: List[dict]) -> int:
    side = run_dir / "fold_confidence.csv"
    if not side.exists():
        return 0
    conf = {r["sample_id"]: r for r in csv.DictReader(side.open(newline=""))}
    n = 0
    for r in rows:
        c = conf.get(r.get("sample_id"))
        if c:
            for k in ("plddt", "ptm"):
                if c.get(k) not in (None, ""):
                    r[k] = c[k]
            n += 1
    return n


def load_arm(run_dir: Path, prop_key: str) -> dict:
    rows = list(csv.DictReader(find_run_csv(run_dir).open(newline="")))
    n_fold = _merge_fold(run_dir, rows)
    out = []
    for r in rows:
        try:
            alpha = float(r["alpha"])
        except (KeyError, ValueError):
            continue
        sign = -1.0 if str(r.get("direction", "up")).lower() == "down" else 1.0
        d = row_delta(r)
        out.append({
            "init": r.get("init_sequence_id"),
            "alpha": alpha,
            "corrected": str(r.get("corrected", "")).lower() in ("true", "1"),
            "direction": str(r.get("direction", "up")).lower(),
            # signed so that "more effect in the intended direction" is always larger
            "signed_delta": sign * d if d is not None else None,
            "degenerate": is_degenerate_row(r),
            "plddt": _f(r.get("plddt")),
            "ptm": _f(r.get("ptm")),
            # blank for every run written before SITE_COLUMNS existed, which is why the
            # report prints the column only when some arm actually carries it
            "coverage": _f(r.get("sites_coverage")),
        })
    contrast = resolve_contrast(run_dir, prop_key, None)
    sd = (contrast.get("pool_property_stats") or {}).get(prop_key, {}).get("sd")
    return {"rows": out, "pool_sd": sd, "n_fold": n_fold, "dir": run_dir}


def _f(v) -> Optional[float]:
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def attributable(rows: List[dict]) -> Dict[tuple, List[float]]:
    """{(direction, corrected, alpha): [per-init effect minus that init's alpha=0]}."""
    base = {}
    for r in rows:
        if r["alpha"] == 0.0 and r["signed_delta"] is not None:
            base[(r["direction"], r["corrected"], r["init"])] = r["signed_delta"]
    out: Dict[tuple, List[float]] = {}
    for r in rows:
        if r["alpha"] == 0.0 or r["signed_delta"] is None:
            continue
        b = base.get((r["direction"], r["corrected"], r["init"]))
        if b is None:
            continue
        out.setdefault((r["direction"], r["corrected"], r["alpha"]), []).append(
            r["signed_delta"] - b)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("GLP_RUNS_ROOT", "runs"))
    ap.add_argument("--tag", default="n20", help="run-name suffix used by the launcher")
    ap.add_argument("--property", default="gravy", choices=sorted(PROPERTIES))
    ap.add_argument("--runs", nargs="*", default=None, help="arm=path overrides")
    ap.add_argument("--out-dir", default="runs/step3a_where")
    ap.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS),
                    help="selection arms to compare; 'random' is the control and must be "
                         "present. Default: the three step-3A arms.")
    args = ap.parse_args()

    arms = tuple(args.arms)
    if "random" not in arms:
        ap.error("--arms must include 'random': every effect here is a paired delta "
                 "against the uniform-mask control.")

    root = Path(args.runs_root)
    paths = {}
    if args.runs:
        for spec in args.runs:
            a, _, p = spec.partition("=")
            paths[a] = Path(p)
    else:
        for a in arms:
            # Two traps in one lookup. run_steering prefixes the out-dir leaf with the
            # contrast/property tag (steering_diffmean_hydro_3a_random_gravy_smoke), so
            # match on the suffix; and RunLogger's redirect leaves an EMPTY directory of
            # the same name at the runs root while the generations land one level deeper,
            # under <config run>/. Matching on name alone silently picks the empty decoy
            # and reports "arm missing" over data that is present.
            leaf = f"3a_{a}_{args.property}_{args.tag}"
            cands = [d for d in (sorted(root.glob(f"*{leaf}")) + sorted(root.glob(f"*/*{leaf}")))
                     if d.is_dir() and any(d.glob("expB_*.csv"))]
            hit = cands[0] if cands else None
            if hit:
                paths[a] = hit

    missing = [a for a in arms if a not in paths]
    if missing:
        print(f"[step3a] missing arm(s): {', '.join(missing)} -- nothing to compare yet.")
        if not paths:
            return

    data = {a: load_arm(p, args.property) for a, p in paths.items()}
    for a, d in data.items():
        n = len(d["rows"])
        deg = sum(r["degenerate"] for r in d["rows"])
        print(f"[step3a] {a:13s} {n:5d} rows, {deg} degenerate ({100*deg/max(n,1):.1f}%), "
              f"fold merged for {d['n_fold']}  <- {d['dir']}")
        if d["pool_sd"] is None:
            print(f"           WARNING: no pool SD for {a}; SD-unit columns blank")

    if "random" not in data:
        print("[step3a] no random control -> the decision rule cannot be applied.")
        return

    report = {"property": args.property, "tag": args.tag,
              "arm_names": list(arms), "arms": {}}
    ctrl = data["random"]
    ctrl_attr = attributable(ctrl["rows"])
    sd = ctrl["pool_sd"]

    print("\n=== attributable effect (differenced against each arm's own alpha=0, per init)")
    for a in arms:
        if a not in data:
            continue
        attr = attributable(data[a]["rows"])
        print(f"\n  {a}")
        rec = {}
        for key in sorted(attr, key=lambda k: (k[0], k[1], k[2])):
            v = np.array(attr[key], dtype=float)
            if v.size == 0:
                continue
            d_, c_, al = key
            sdu = f"{v.mean()/sd:+.2f} SD" if sd else "SD n/a"
            line = (f"    {d_:4s} {'corrected' if c_ else 'naive    '} alpha={al:<6g} "
                    f"n={v.size:3d}  effect {v.mean():+.4f} ({sdu})")
            # paired against the control arm on the same (direction, corrected, alpha)
            if a != "random" and key in ctrl_attr:
                w = np.array(ctrl_attr[key], dtype=float)
                if w.size:
                    line += f"   vs random {v.mean()-w.mean():+.4f}"
            print(line)
            rec[f"{d_}|{c_}|{al}"] = {"n": int(v.size), "effect": float(v.mean())}
        report["arms"][a] = {"attributable": rec}

    print("\n=== junk and structure (clean rows = gate-passing, both sides)")
    verdict = {}
    for a in arms:
        if a not in data:
            continue
        rows = data[a]["rows"]
        n = len(rows)
        deg = sum(r["degenerate"] for r in rows)
        clean = [r for r in rows if not r["degenerate"]]
        pl = [r["plddt"] for r in clean if r["plddt"] is not None]
        pt = [r["ptm"] for r in clean if r["ptm"] is not None]
        print(f"  {a:13s} %degen {100*deg/max(n,1):5.1f}   clean pLDDT "
              f"{np.mean(pl):6.2f} (n={len(pl)})" if pl else
              f"  {a:13s} %degen {100*deg/max(n,1):5.1f}   clean pLDDT    n/a")
        if pt:
            print(f"                 clean pTM {np.mean(pt):.4f} (n={len(pt)})")
        # How concentrated the arm's edits were. A ranking selector re-scores every round
        # and can re-pick the same residues indefinitely, so an arm can match random on
        # every other line while having rewritten one patch instead of the protein --
        # a different intervention, not a better one. Absent for pre-SITE_COLUMNS runs.
        cov = [r["coverage"] for r in rows if r["coverage"] is not None]
        if cov:
            print(f"                 edit coverage {np.mean(cov):.3f} of the sequence "
                  f"(n={len(cov)})")
        verdict[a] = {"pct_degen": 100 * deg / max(n, 1),
                      "clean_plddt": float(np.mean(pl)) if pl else None,
                      "clean_ptm": float(np.mean(pt)) if pt else None,
                      "edit_coverage": float(np.mean(cov)) if cov else None}
        report["arms"].setdefault(a, {}).update(verdict[a])

    # ---- the preregistered decision rule ----
    #
    # Applied with PAIRED TESTS on the cells all arms share, not by comparing arm means.
    # An eyeballed improvement on one axis is not a win: the first version of this
    # function called "EXTEND" for an arm that had 1.9x the junk, because any improvement
    # on any axis counted. The rule needs divergence, %degen AND pTM, so all three are
    # tested and an arm that trades one for another is reported as a trade-off.
    print("\n=== decision rule (docs/PLAN_steps_3_4.md, fixed before the run)")
    if not any(verdict.get(a, {}).get("clean_ptm") is not None for a in arms):
        print("  pTM/pLDDT are absent -- the folding stage (submit_fold.sh) has not run on")
        print("  these arms yet, so the rule CANNOT be applied: it needs divergence, %degen")
        print("  AND pTM at matched budget. Run folding, then re-run this script.")
        report["verdict"] = "pending_folding"
    else:
        from scipy.stats import wilcoxon, fisher_exact
        cells = {a: {(r["init"], r["alpha"], r["corrected"], r["direction"]): r
                     for r in data[a]["rows"]} for a in data}
        shared = sorted(set.intersection(*[set(c) for c in cells.values()]))
        print(f"  paired on {len(shared)} cells shared by every arm")
        ctl = cells["random"]
        wins, notes = [], {}
        for a in [x for x in arms if x != "random"]:
            if a not in cells:
                continue
            arm = cells[a]
            # junk: Fisher on the paired cells
            ja = sum(arm[k]["degenerate"] for k in shared)
            jr = sum(ctl[k]["degenerate"] for k in shared)
            p_j = fisher_exact([[ja, len(shared) - ja], [jr, len(shared) - jr]])[1]
            # foldability: paired, clean in BOTH arms (see the module docstring)
            kk = [k for k in shared if not arm[k]["degenerate"] and not ctl[k]["degenerate"]
                  and arm[k]["ptm"] is not None and ctl[k]["ptm"] is not None]
            x = np.array([arm[k]["ptm"] for k in kk]); y = np.array([ctl[k]["ptm"] for k in kk])
            d_f = float(x.mean() - y.mean())
            p_f = float(wilcoxon(x, y).pvalue) if len(kk) > 5 else 1.0
            # efficacy must not be bought with effect size: compare the attributable
            # effect at the largest alpha, paired per cell.
            att_a, att_r = attributable(data[a]["rows"]), attributable(ctl_rows := data["random"]["rows"])
            amax = max((k[2] for k in att_a), default=None)
            d_e, p_e = float("nan"), 1.0
            if amax is not None:
                ea = np.concatenate([np.array(att_a[k]) for k in att_a if k[2] == amax])
                er = np.concatenate([np.array(att_r[k]) for k in att_r if k[2] == amax])
                n = min(len(ea), len(er))
                if n > 5:
                    d_e = float(ea[:n].mean() - er[:n].mean())
                    p_e = float(wilcoxon(ea[:n], er[:n]).pvalue)
            print(f"\n  {a}")
            print(f"    %degen      {100*ja/len(shared):5.1f} vs {100*jr/len(shared):5.1f} "
                  f"(random)   Fisher p={p_j:.3f}"
                  + ("  <- worse" if ja > jr else "  <- better" if ja < jr else ""))
            print(f"    clean pTM   {x.mean():.4f} vs {y.mean():.4f}   diff {d_f:+.4f}  "
                  f"p={p_f:.2e}  n={len(kk)}")
            print(f"    efficacy    attributable effect at alpha={amax}: diff {d_e:+.4f}  p={p_e:.3f}")
            better_fold = d_f > 0 and p_f < 0.01
            worse_fold = d_f < 0 and p_f < 0.01
            worse_junk = ja > jr and p_j < 0.05
            worse_eff = d_e < 0 and p_e < 0.05
            if better_fold and not worse_junk and not worse_eff:
                wins.append(a)
                print("    -> WINS: better foldability at matched budget, with no significant")
                print("       cost in junk or in steering efficacy.")
            elif better_fold:
                print("    -> TRADE-OFF: foldability improves but something else significantly")
                print("       worsens. Not a win under the rule.")
            elif worse_fold or worse_eff:
                print("    -> LOSES to random.")
            else:
                print("    -> no significant difference from random.")
            notes[a] = {"pct_degen": 100 * ja / len(shared), "p_degen": float(p_j),
                        "d_ptm": d_f, "p_ptm": p_f, "d_efficacy": d_e, "p_efficacy": p_e}
        report["tests"] = notes
        report["verdict"] = "extend" if wins else "discard"
        print()
        if wins:
            print(f"  => EXTEND: {', '.join(wins)} beats random at the same edit budget.")
        else:
            print("  => DISCARD: no variant beats random at the same edit budget. Report it")
            print("     alongside Huang's relatedness result, as the plan says.")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "step3a_where.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out / 'step3a_where.json'}")


if __name__ == "__main__":
    main()
