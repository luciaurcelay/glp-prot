#!/usr/bin/env python
"""Read the high-alpha pilot: does naive gain keep rising above alpha=5, and does the
degeneracy gate eat the rows that buy it?

The question this answers is whether `plot_so3_matched_efficacy_2x3.py`'s "no bracketing
pair" at the 5% and 10% anchors can be fixed on the ALPHA axis. It can only be fixed there
if the naive arm's gain keeps rising AND the rows carrying that rise survive the
calibrated gate -- gain bought in rows the gate removes is not gain.

Prints, per arm and alpha: the direction-signed steering-attributable gain GATED and
UNGATED (CLAUDE.md finding 6 -- quote both, they should agree to ~1%), and the degenerate
fraction. "Attributable" means differenced against that arm's OWN alpha=0 mean, per
CLAUDE.md finding 1; the gate comes from `glp_plm.eval.steering_properties` and is never
reimplemented here.

Usage: python scripts/analyze_pilot_alpha_hi.py <expB_diffmean_<prop>.csv>
"""
from __future__ import annotations

import csv
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402

from glp_plm.eval.steering_properties import is_degenerate_row  # noqa: E402


def main(path: str) -> int:
    rows = list(csv.DictReader(open(path)))
    if not rows:
        print(f"no rows in {path}")
        return 1
    # (arm, alpha) -> signed deltas, kept and all; plus the degenerate count.
    kept: dict = defaultdict(list)
    allr: dict = defaultdict(list)
    degen: dict = defaultdict(int)
    total: dict = defaultdict(int)
    for r in rows:
        try:
            a = float(r["alpha"])
        except (TypeError, ValueError):
            continue            # the 'start' rows
        arm = str(r.get("corrected", "")).strip().lower() in ("1", "true", "yes")
        sgn = 1 if r.get("direction", "up") == "up" else -1
        try:
            d = sgn * float(r["delta_prop"])
        except (TypeError, ValueError):
            continue
        key = (arm, a)
        total[key] += 1
        allr[key].append(d)
        if is_degenerate_row(r):
            degen[key] += 1
        else:
            kept[key].append(d)

    for arm in (False, True):
        alphas = sorted({a for (c, a) in total if c == arm})
        if not alphas:
            continue
        base_k = st.mean(kept[(arm, 0.0)]) if kept.get((arm, 0.0)) else float("nan")
        base_a = st.mean(allr[(arm, 0.0)]) if allr.get((arm, 0.0)) else float("nan")
        print(f"\n--- {'corrected' if arm else 'naive'} arm "
              f"(attributable = minus this arm's own alpha=0: gated {base_k:+.4f} / "
              f"ungated {base_a:+.4f})")
        print(f"{'alpha':>7} {'gain gated':>12} {'gain ungated':>13} "
              f"{'degenerate':>12} {'n kept':>7}")
        for a in alphas:
            key = (arm, a)
            gk = st.mean(kept[key]) - base_k if kept.get(key) else float("nan")
            ga = st.mean(allr[key]) - base_a if allr.get(key) else float("nan")
            frac = degen[key] / total[key] if total[key] else float("nan")
            print(f"{a:>7g} {gk:>+12.4f} {ga:>+13.4f} "
                  f"{frac*100:>11.1f}% {len(kept.get(key, [])):>7}")
    print("\nRead: the alpha axis fixes bracketing only if the naive arm's gated gain is")
    print("still rising at the top alpha AND its degenerate fraction stays near the gate's")
    print("calibrated ~3-4% on real proteins. A rise that appears only ungated is the")
    print("failure mode this pilot exists to catch.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
