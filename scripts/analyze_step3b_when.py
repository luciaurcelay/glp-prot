#!/usr/bin/env python
"""Step 3B: did letting the PRIOR decide WHEN to stop beat stopping at the same rounds?

Three arms, and which one is the control is the whole point:

    glp_adaptive  stop when the GLP's loss stops improving (patience on the running min)
    random_stop   stop at a PERMUTATION of the adaptive arm's own realized stop rounds
    fixed30       30 rounds for everyone -- §28's `random` arm at tag n20, read from disk

The plan (docs/PLAN_steps_3_4.md) fixes the rule in advance:

    if adaptive does not beat random-at-the-same-mean-round -> the GLP signal adds
       nothing, there were merely spare rounds. Say it that way.
    if it wins -> the prior knows when a sequence is breaking. Extend to all three
       properties.

**`random_stop` is the comparison that decides it, not `fixed30`.** §13 finding 5 measured
that the decoding loop itself is what costs foldability, and §29 located the damage as
essentially complete by round 10, so ANY arm that stops at ~8 rounds gains a large amount
over 30 for reasons that have nothing to do with the prior. Beating fixed30 is therefore
expected and means nothing on its own; the script reports it only as context and refuses to
call it a win.

Inherited from the 3A analyzer because each was learned the hard way (§14.5 finding 1,
§21.2, §13 finding 3): effects are differenced against each arm's OWN alpha=0 run paired
per init; pLDDT/pTM come from the fold_confidence.csv sidecar; structural means are over
rows clean in BOTH arms, since degenerate sequences score ~66 pLDDT against ~53 for clean
output.

One test is specific to 3B. A stopping rule can only be carrying information if WHICH
sequence stopped early is related to something real, so the script correlates each
sequence's stop round against its own outcome within the adaptive arm, and reports the same
correlation in the permuted control -- where it must vanish by construction. If the adaptive
correlation is no stronger than the control's, the stop rounds were noise even if the arm
happens to win on means.

Usage:
  python scripts/analyze_step3b_when.py --tag n20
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

#: (arm name, run-name stem). fixed30 is §28's random-masking arm: same contrast, same
#: starts, same alphas, 30 fixed rounds -- i.e. already exactly the plan's third arm.
ARM_STEMS = {"glp_adaptive": "3b_glp_adaptive",
             "random_stop": "3b_random_stop",
             "fixed30": "3a_random"}
ARMS = ("glp_adaptive", "random_stop", "fixed30")
#: The arm the decision rule is read against.
CONTROL = "random_stop"


def _f(v) -> Optional[float]:
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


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
            "signed_delta": sign * d if d is not None else None,
            "degenerate": is_degenerate_row(r),
            "plddt": _f(r.get("plddt")),
            "ptm": _f(r.get("ptm")),
            # absent in fixed30, which predates the column -- that is the arm whose round
            # count is 30 by definition, so it needs no record of it
            "stop_round": _f(r.get("stop_round")),
        })
    contrast = resolve_contrast(run_dir, prop_key, None)
    sd = (contrast.get("pool_property_stats") or {}).get(prop_key, {}).get("sd")
    return {"rows": out, "pool_sd": sd, "n_fold": n_fold, "dir": run_dir}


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


def find_run(root: Path, stem: str, prop: str, tag: str) -> Optional[Path]:
    # Two traps in one lookup, both from the 3A analyzer: run_steering prefixes the out-dir
    # leaf with the contrast/property tag, so match on the suffix; and RunLogger's redirect
    # leaves an EMPTY directory of the same name at the runs root while the generations land
    # one level deeper. Matching on name alone picks the empty decoy and reports a missing
    # arm over data that is present.
    leaf = f"{stem}_{prop}_{tag}"
    cands = [d for d in (sorted(root.glob(f"*{leaf}")) + sorted(root.glob(f"*/*{leaf}")))
             if d.is_dir() and any(d.glob("expB_*.csv"))]
    return cands[0] if cands else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("GLP_RUNS_ROOT", "runs"))
    ap.add_argument("--tag", default="n20")
    ap.add_argument("--property", default="gravy", choices=sorted(PROPERTIES))
    ap.add_argument("--fixed30-tag", default="n20",
                    help="tag of the 30-round arm (§28's `random`, its own tag)")
    ap.add_argument("--out-dir", default="runs/step3b_when")
    args = ap.parse_args()

    root = Path(args.runs_root)
    paths = {}
    for a in ARMS:
        tag = args.fixed30_tag if a == "fixed30" else args.tag
        hit = find_run(root, ARM_STEMS[a], args.property, tag)
        if hit:
            paths[a] = hit
    missing = [a for a in ARMS if a not in paths]
    if missing:
        print(f"[step3b] missing arm(s): {', '.join(missing)}")
        if CONTROL not in paths or "glp_adaptive" not in paths:
            print("[step3b] the deciding comparison needs glp_adaptive AND random_stop "
                  "-- nothing to decide yet.")
            return

    data = {a: load_arm(p, args.property) for a, p in paths.items()}
    report = {"property": args.property, "tag": args.tag, "arms": {}}

    print("=== arms")
    for a in ARMS:
        if a not in data:
            continue
        d = data[a]
        n = len(d["rows"])
        deg = sum(r["degenerate"] for r in d["rows"])
        sr = [r["stop_round"] for r in d["rows"] if r["stop_round"] is not None]
        sr_txt = (f"stop round {np.mean(sr):5.2f} +- {np.std(sr, ddof=1):.2f}"
                  if len(sr) > 1 else "stop round 30 (fixed)")
        print(f"  {a:13s} {n:4d} rows, {deg} degen ({100*deg/max(n,1):.1f}%), "
              f"fold {d['n_fold']},  {sr_txt}")
        report["arms"][a] = {"n": n, "pct_degen": 100 * deg / max(n, 1),
                             "mean_stop_round": float(np.mean(sr)) if sr else 30.0}

    # ---- the matched-budget guard --------------------------------------------------
    # If the two arms' stop-round distributions are not identical, nothing below is a
    # comparison at matched budget and the whole analysis is void. Checked, not assumed.
    sa = sorted(r["stop_round"] for r in data["glp_adaptive"]["rows"]
                if r["stop_round"] is not None)
    sc = sorted(r["stop_round"] for r in data[CONTROL]["rows"]
                if r["stop_round"] is not None)
    if sa != sc:
        print(f"\n!!! BUDGET NOT MATCHED: adaptive and {CONTROL} have different stop-round "
              f"multisets (means {np.mean(sa):.3f} vs {np.mean(sc):.3f}). Every comparison "
              f"below would be confounded by round count. Rebuild the control with "
              f"scripts/build_stop_round_control.py and re-run the preset arm.")
        report["verdict"] = "budget_not_matched"
    else:
        print(f"\n[matched] both arms share an identical stop-round multiset "
              f"(mean {np.mean(sa):.3f}, SD {np.std(sa, ddof=1):.3f}) -- the comparison is "
              f"at matched budget, and only WHICH sequence got which budget differs.")

    print("\n=== attributable effect (differenced against each arm's own alpha=0, per init)")
    ctl_attr = attributable(data[CONTROL]["rows"])
    for a in ARMS:
        if a not in data:
            continue
        attr = attributable(data[a]["rows"])
        sd = data[a]["pool_sd"]
        print(f"\n  {a}")
        for key in sorted(attr, key=lambda k: (k[0], k[1], k[2])):
            v = np.array(attr[key], dtype=float)
            if v.size == 0:
                continue
            d_, c_, al = key
            sdu = f"{v.mean()/sd:+.2f} SD" if sd else "SD n/a"
            line = (f"    {d_:4s} {'corrected' if c_ else 'naive    '} alpha={al:<6g} "
                    f"n={v.size:3d}  effect {v.mean():+.4f} ({sdu})")
            if a != CONTROL and key in ctl_attr:
                w = np.array(ctl_attr[key], dtype=float)
                if w.size:
                    line += f"   vs {CONTROL} {v.mean()-w.mean():+.4f}"
            print(line)

    print("\n=== junk and structure (clean rows = gate-passing)")
    for a in ARMS:
        if a not in data:
            continue
        clean = [r for r in data[a]["rows"] if not r["degenerate"]]
        pl = [r["plddt"] for r in clean if r["plddt"] is not None]
        pt = [r["ptm"] for r in clean if r["ptm"] is not None]
        if pl and pt:
            print(f"  {a:13s} clean pLDDT {np.mean(pl):6.2f}   clean pTM {np.mean(pt):.4f}"
                  f"   (n={len(pt)})")
            report["arms"][a].update({"clean_plddt": float(np.mean(pl)),
                                      "clean_ptm": float(np.mean(pt))})
        else:
            print(f"  {a:13s} not folded")

    # ---- the preregistered decision rule ------------------------------------------
    print("\n=== decision rule (docs/PLAN_steps_3_4.md, fixed before the run)")
    folded = [a for a in data
              if any(r["ptm"] is not None for r in data[a]["rows"])]
    if "glp_adaptive" not in folded or CONTROL not in folded:
        print("  pTM is absent for a deciding arm -- folding has not run. The rule needs")
        print("  divergence, %degen AND pTM, so it cannot be applied yet.")
        report["verdict"] = "pending_folding"
    elif report.get("verdict") == "budget_not_matched":
        print("  skipped: the budget guard above failed.")
    else:
        from scipy.stats import wilcoxon, fisher_exact, spearmanr
        cells = {a: {(r["init"], r["alpha"], r["corrected"], r["direction"]): r
                     for r in data[a]["rows"]} for a in data}
        decide = [a for a in ("glp_adaptive", CONTROL) if a in cells]
        shared = sorted(set.intersection(*[set(cells[a]) for a in decide]))
        print(f"  paired on {len(shared)} cells shared by both deciding arms")
        arm, ctl = cells["glp_adaptive"], cells[CONTROL]

        ja = sum(arm[k]["degenerate"] for k in shared)
        jr = sum(ctl[k]["degenerate"] for k in shared)
        p_j = fisher_exact([[ja, len(shared) - ja], [jr, len(shared) - jr]])[1]

        kk = [k for k in shared if not arm[k]["degenerate"] and not ctl[k]["degenerate"]
              and arm[k]["ptm"] is not None and ctl[k]["ptm"] is not None]
        res = {}
        for met in ("ptm", "plddt"):
            x = np.array([arm[k][met] for k in kk], dtype=float)
            y = np.array([ctl[k][met] for k in kk], dtype=float)
            res[met] = (float(x.mean() - y.mean()),
                        float(wilcoxon(x, y).pvalue) if len(kk) > 5 else 1.0,
                        float(x.mean()), float(y.mean()))

        att_a, att_c = attributable(data["glp_adaptive"]["rows"]), ctl_attr
        amax = max((k[2] for k in att_a), default=None)
        d_e, p_e = float("nan"), 1.0
        if amax is not None:
            ea = np.concatenate([np.array(att_a[k]) for k in att_a if k[2] == amax])
            ec = np.concatenate([np.array(att_c[k]) for k in att_c if k[2] == amax])
            n = min(len(ea), len(ec))
            if n > 5:
                d_e = float(ea[:n].mean() - ec[:n].mean())
                p_e = float(wilcoxon(ea[:n], ec[:n]).pvalue)

        print(f"    %degen      {100*ja/len(shared):5.1f} vs {100*jr/len(shared):5.1f} "
              f"({CONTROL})   Fisher p={p_j:.3f}")
        for met in ("ptm", "plddt"):
            d_, p_, ma, mc = res[met]
            print(f"    clean {met:5s} {ma:7.4f} vs {mc:7.4f}   diff {d_:+.4f}  "
                  f"p={p_:.2e}  n={len(kk)}")
        print(f"    efficacy    attributable effect at alpha={amax}: diff {d_e:+.4f}  "
              f"p={p_e:.3f}")

        # Same thresholds as the 3A rule, so the two steps are judged alike: foldability at
        # p<0.01, cost in junk or efficacy at p<0.05.
        d_f, p_f = res["ptm"][0], res["ptm"][1]
        better = d_f > 0 and p_f < 0.01
        worse = d_f < 0 and p_f < 0.01
        worse_junk = ja > jr and p_j < 0.05
        worse_eff = d_e < 0 and p_e < 0.05
        if better and not worse_junk and not worse_eff:
            print("\n    -> WINS: the prior knows when a sequence is breaking. Per the plan,")
            print("       extend to all three properties.")
            report["verdict"] = "extend"
        elif better:
            print("\n    -> TRADE-OFF: foldability improves but junk or efficacy")
            print("       significantly worsens. Not a win under the rule.")
            report["verdict"] = "trade_off"
        else:
            print("\n    -> NO WIN. Per the plan, state it as: the GLP's signal adds nothing")
            print("       over stopping at the same rounds in a different order -- the gain")
            print("       over 30 fixed rounds was spare rounds, not knowing when to stop.")
            report["verdict"] = "discard" if not worse else "loses"

        # ---- 3B-specific: are the stop rounds related to anything? -----------------
        # A rule can only carry information if WHICH sequence stopped early is tied to its
        # own outcome. In the permuted control that tie is severed by construction, so the
        # control's correlation is the null this one has to beat.
        print("\n=== does the stop round relate to the outcome? (Spearman, clean rows)")
        for a in ("glp_adaptive", CONTROL):
            rows = [r for r in data[a]["rows"] if not r["degenerate"]
                    and r["ptm"] is not None and r["stop_round"] is not None]
            if len(rows) > 10:
                sr = [r["stop_round"] for r in rows]
                for met in ("ptm", "plddt"):
                    rho, pv = spearmanr(sr, [r[met] for r in rows])
                    print(f"  {a:13s} stop_round vs {met:5s}  rho={rho:+.3f}  p={pv:.2e}"
                          f"  n={len(rows)}")
        print("  (the control's rho is the null: its rounds were assigned by permutation,")
        print("   so any relation there is whatever round count alone buys)")

        if "fixed30" in cells:
            # Context only. Beating this is expected -- §29 put the loop's damage as
            # complete by round 10 -- so it is deliberately NOT part of the rule.
            f30 = cells["fixed30"]
            sh2 = sorted(set(arm) & set(f30))
            k2 = [k for k in sh2 if not arm[k]["degenerate"] and not f30[k]["degenerate"]
                  and arm[k]["ptm"] is not None and f30[k]["ptm"] is not None]
            if len(k2) > 5:
                x = np.array([arm[k]["ptm"] for k in k2])
                y = np.array([f30[k]["ptm"] for k in k2])
                p = float(wilcoxon(x, y).pvalue)
                print(f"\n=== context: adaptive vs fixed30  clean pTM {x.mean():.4f} vs "
                      f"{y.mean():.4f}  diff {x.mean()-y.mean():+.4f}  p={p:.2e}  n={len(k2)}")
                print("    NOT part of the decision rule: §13 finding 5 and §29 mean any arm")
                print("    stopping near round 8 gains over 30 regardless of the prior.")
                report["arms"]["fixed30"]["ptm_vs_adaptive"] = float(y.mean() - x.mean())

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "step3b_when.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out / 'step3b_when.json'}")


if __name__ == "__main__":
    main()
