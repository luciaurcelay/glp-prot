#!/usr/bin/env python
"""Identity smoke for an Exp B run that is supposed to be a no-op reproduction.

Some run configurations are specified to reproduce an existing cell *byte-for-byte*:
`--mask-prescreen 1.0` is pure `gain` with a full pool (§43), `--beam-density-lambda 0`
skips the density forward and leaves the Gumbel stream untouched (§47.3/§49+). When such a
cell does NOT reproduce its parent, every difference measured against that parent is
measuring the deviation instead of the thing under test -- and it looks clean, which is
what makes it dangerous.

§43 is the precedent and the reason this exists as a script rather than an ad-hoc diff.
GPS-2's first version ranked candidates by density unconditionally, so at m=1.0 the
candidate set was right but its ORDER was density order rather than position order;
`argsort` broke its near-ties differently and the trajectories diverged from round 1, on
every sequence. A pure-Python eyeball of a few rows would have caught it; nothing weaker
would. So the test here is exact string equality on `sequence`, not a property mean.

What it checks, in the order the failures matter:

1. **Cell coverage.** Cells in one CSV and not the other. A no-op cell that silently ran a
   different alpha grid or a different number of starts is not comparable, and a diff over
   the intersection alone would hide that.
2. **Exact sequence equality** on the shared cells, with the first mismatch located. A
   mismatch at the very first differing round (early position) looks different from a late
   divergence and §43's bug was a round-1 divergence.
3. **Numeric drift** on the property columns, reported only for rows whose sequences DO
   match. These must be exactly zero: a matching sequence with a different `delta_prop` is
   a scoring bug, not a generation bug, and the two are worth separating.

Exits nonzero if the identity does not hold, so it can gate a launcher.

Usage:
  python scripts/check_beam_identity.py --new <run_dir_or_csv> --parent <run_dir_or_csv>
  python scripts/check_beam_identity.py --new <...> --parent <...> --alphas 0.0
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

#: The join key. An Exp B row is identified by which start it came from, the alpha, which
#: arm (corrected = the SDEdit correction ran) and which direction it was steered.
KEY = ("init_sequence_id", "alpha", "corrected", "direction")

#: Numeric columns that must agree exactly when the sequence agrees. Kept narrow on
#: purpose: these are the ones a scoring change would move.
NUMERIC = ("delta_prop", "prop_final", "delta_gravy", "delta_charge", "delta_instability")


def resolve(p: str) -> Path:
    """Accept either a run directory or the CSV itself."""
    path = Path(p)
    if path.is_dir():
        hits = sorted(path.glob("expB_*.csv"))
        if not hits:
            sys.exit(f"no expB_*.csv in {path}")
        if len(hits) > 1:
            sys.exit(f"ambiguous: {len(hits)} expB_*.csv in {path}: {[h.name for h in hits]}")
        return hits[0]
    if not path.is_file():
        sys.exit(f"not found: {path}")
    return path


def load(path: Path, alphas=None):
    rows = {}
    dupes = 0
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            missing = [k for k in KEY if k not in row]
            if missing:
                sys.exit(f"{path}: missing join columns {missing}")
            if alphas and row["alpha"] not in alphas:
                continue
            k = tuple(row[c] for c in KEY)
            if k in rows:
                dupes += 1
            rows[k] = row
    return rows, dupes


def fmt_key(k) -> str:
    return "init={} alpha={} corrected={} dir={}".format(*k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True, help="the cell under test (run dir or CSV)")
    ap.add_argument("--parent", required=True, help="the cell it must reproduce")
    ap.add_argument("--alphas", nargs="*", default=None,
                    help="restrict to these alpha strings as they appear in the CSV "
                         "(e.g. 0.0); default compares every shared cell")
    ap.add_argument("--show", type=int, default=5, help="how many mismatches to print")
    args = ap.parse_args()

    new_csv, par_csv = resolve(args.new), resolve(args.parent)
    alphas = set(args.alphas) if args.alphas else None

    new, new_dupes = load(new_csv, alphas)
    par, par_dupes = load(par_csv, alphas)

    print(f"new    {new_csv}  ({len(new)} cells)")
    print(f"parent {par_csv}  ({len(par)} cells)")
    if alphas:
        print(f"restricted to alpha in {sorted(alphas)}")
    for label, d in (("new", new_dupes), ("parent", par_dupes)):
        if d:
            print(f"  WARNING: {d} duplicate join keys in {label} — later rows won.")

    # ---- 1. coverage ------------------------------------------------------------
    only_new, only_par = set(new) - set(par), set(par) - set(new)
    shared = sorted(set(new) & set(par))
    print(f"\n=== coverage\n  shared {len(shared)}   only-new {len(only_new)}   "
          f"only-parent {len(only_par)}")
    if only_new or only_par:
        print("  The cells do not line up, so the identity is being checked on a SUBSET.")
        for label, s in (("only-new", only_new), ("only-parent", only_par)):
            for k in sorted(s)[: args.show]:
                print(f"    {label}: {fmt_key(k)}")
            if len(s) > args.show:
                print(f"    ... and {len(s) - args.show} more {label}")
    if not shared:
        sys.exit("\nFAIL: no shared cells to compare.")

    # ---- 2. exact sequence equality --------------------------------------------
    same, diff = [], []
    for k in shared:
        if new[k].get("sequence", "") == par[k].get("sequence", ""):
            same.append(k)
        else:
            diff.append(k)

    print(f"\n=== exact sequence equality\n  identical {len(same)}/{len(shared)}"
          f"   differing {len(diff)}")
    if diff:
        # Where the first divergence sits is diagnostic: §43's reordering bug diverged
        # from round 1, i.e. essentially everywhere and on every sequence.
        by_dir = defaultdict(int)
        for k in diff:
            by_dir[(k[1], k[2], k[3])] += 1
        for k in diff[: args.show]:
            a, b = new[k].get("sequence", ""), par[k].get("sequence", "")
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                         min(len(a), len(b)))
            nmis = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
            print(f"    {fmt_key(k)}")
            print(f"      len {len(a)} vs {len(b)}; first mismatch at {first}; "
                  f"{nmis} differing positions")
        if len(diff) > args.show:
            print(f"    ... and {len(diff) - args.show} more")
        print("  differing cells by (alpha, corrected, direction):")
        for kk, n in sorted(by_dir.items()):
            print(f"    alpha={kk[0]} corrected={kk[1]} dir={kk[2]}: {n}")

    # ---- 3. numeric drift on rows whose sequences DO match ----------------------
    drift = defaultdict(list)
    for k in same:
        for c in NUMERIC:
            if c in new[k] and c in par[k]:
                try:
                    a, b = float(new[k][c]), float(par[k][c])
                except (TypeError, ValueError):
                    continue
                if a != b:
                    drift[c].append(abs(a - b))
    print("\n=== numeric drift on sequence-identical rows (must be empty)")
    if not drift:
        print("  none.")
    else:
        for c, vals in sorted(drift.items()):
            print(f"  {c}: {len(vals)} rows differ, max |delta| {max(vals):.6g}"
                  "   <- scoring differs while generation agrees")

    ok = not diff and not drift and not only_new and not only_par
    print("\n=== verdict")
    if ok:
        print("  IDENTITY HOLDS: every shared cell reproduces byte-for-byte, full coverage.")
    else:
        print("  IDENTITY DOES NOT HOLD. Anything differenced against this parent is")
        print("  measuring the deviation as well as the effect under test (§43).")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
