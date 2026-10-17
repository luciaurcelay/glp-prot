#!/usr/bin/env python
"""Build step 3B's indispensable control: stop at a random round, same mean.

The plan (docs/PLAN_steps_3_4.md, Step 3B) fixes this control in advance, and it is the
whole experiment. An adaptive arm that stops early will look better than 30 fixed rounds
for a reason that has nothing to do with the GLP: §13 finding 5 measured that the decoding
loop itself destroys foldability, so ANY arm that spends fewer rounds gains. The only way
to ask whether the prior's signal carries information is to hold the round budget fixed and
vary only WHICH sequence gets which budget.

So this takes the adaptive arm's realized stop rounds and PERMUTES them, rather than
drawing fresh random rounds from some distribution:

  * permuting matches the entire distribution, not merely the mean the plan asks for --
    same multiset of rounds, same variance, same min and max, so the arms cannot differ in
    how spread out their budgets were either;
  * it permutes WITHIN each (direction, corrected, alpha) cell, because that is what the
    analysis pairs on. A global shuffle would match the overall mean while moving budget
    between cells, and a cell with systematically fewer rounds would then masquerade as a
    treatment effect;
  * a derangement is preferred where the cell allows one, so a sequence keeping its own
    round by chance -- which would quietly make the control partly the treatment -- is
    minimised rather than ignored. Cells where every round is identical cannot be deranged
    and are reported instead of being silently accepted.

Usage:
  python scripts/build_stop_round_control.py \
      --adaptive <run_dir>/stop_rounds.json --out <path>/stop_rounds_control.json [--seed 0]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def cell_of(key: str) -> str:
    """(direction, corrected, alpha) -- the coordinates the analysis pairs on."""
    return "|".join(key.split("|")[:3])


def permute_within_cell(keys: list, rounds: list, rng: np.random.Generator,
                        max_tries: int = 64) -> tuple:
    """Permute `rounds` across `keys`, preferring a derangement (no key keeps its own).

    Returns (assignment, n_fixed, deranged). A cell whose rounds are all equal has no
    derangement -- every permutation is a fixed point in value -- so n_fixed is reported
    rather than retried forever."""
    n = len(keys)
    if n < 2:
        return dict(zip(keys, rounds)), sum(1 for r in rounds if True) if n else 0, False
    best = None
    for _ in range(max_tries):
        perm = rng.permutation(n)
        assigned = [rounds[i] for i in perm]
        n_fixed = sum(1 for a, b in zip(assigned, rounds) if a == b)
        if best is None or n_fixed < best[1]:
            best = (assigned, n_fixed)
        if n_fixed == 0:
            return dict(zip(keys, assigned)), 0, True
    return dict(zip(keys, best[0])), best[1], False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adaptive", required=True,
                    help="stop_rounds.json written by the --stop-criterion glp_patience run")
    ap.add_argument("--out", required=True, help="where to write the control's assignment")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = json.loads(Path(args.adaptive).read_text())
    adaptive = {k: int(v) for k, v in src["stop_rounds"].items()}
    if not adaptive:
        raise SystemExit(f"{args.adaptive} carries no stop rounds")

    by_cell = defaultdict(list)
    for k, v in adaptive.items():
        by_cell[cell_of(k)].append((k, v))

    rng = np.random.default_rng(args.seed)
    control, report = {}, {}
    for cell in sorted(by_cell):
        keys = [k for k, _ in by_cell[cell]]
        rounds = [v for _, v in by_cell[cell]]
        assigned, n_fixed, deranged = permute_within_cell(keys, rounds, rng)
        control.update(assigned)
        report[cell] = {"n": len(keys), "mean": float(np.mean(rounds)),
                        "n_kept_own_round": int(n_fixed), "deranged": bool(deranged),
                        "distinct_rounds": len(set(rounds))}

    a = np.array([adaptive[k] for k in sorted(adaptive)], dtype=float)
    c = np.array([control[k] for k in sorted(adaptive)], dtype=float)
    # Not a sanity check for the log -- a guard. If these ever diverge the control is not
    # matched and every comparison drawn from it is confounded by round count.
    assert sorted(a.tolist()) == sorted(c.tolist()), "permutation changed the multiset"

    out = {
        "built_from": str(args.adaptive),
        "seed": args.seed,
        "mean_stop_round_adaptive": float(a.mean()),
        "mean_stop_round_control": float(c.mean()),
        "sd_stop_round": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "n_kept_own_round": sum(r["n_kept_own_round"] for r in report.values()),
        "per_cell": report,
        "stop_rounds": control,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))

    print(f"[3b-control] {len(control)} assignments over {len(report)} cells -> {args.out}")
    print(f"[3b-control] mean stop round: adaptive {a.mean():.3f} / control {c.mean():.3f} "
          f"(identical by construction), SD {out['sd_stop_round']:.3f}")
    kept = out["n_kept_own_round"]
    print(f"[3b-control] {kept}/{len(control)} sequences kept their own round "
          f"({100 * kept / len(control):.1f}%)")
    flat = [c_ for c_, r in report.items() if r["distinct_rounds"] == 1]
    if flat:
        # Not a failure, but it has to be read before the result: in these cells the
        # control IS the treatment, so they carry no information about the criterion and
        # dilute whatever effect exists in the rest.
        print(f"[3b-control] NOTE: {len(flat)} cell(s) have a single distinct stop round, "
              f"so no permutation can differ from the adaptive arm there: "
              f"{', '.join(flat[:6])}{' ...' if len(flat) > 6 else ''}")
    if a.std() == 0:
        print("[3b-control] WARNING: the adaptive arm used the SAME round everywhere. "
              "The control is then identical to it by construction and step 3B cannot be "
              "answered from this pair -- the criterion needs to vary per sequence first.")


if __name__ == "__main__":
    main()
