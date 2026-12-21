#!/usr/bin/env python
"""Write a contrast's held-out STARTING proteins as a fold-stage input CSV.

Why this exists: every foldability number in the steering results is a *post*-decoding
number, and the baseline it is read against (CLAUDE.md, "Baseline discipline") is a pTM
taken from the start set. There is no pLDDT for the starts, which is exactly the gap
CLAUDE.md's open-items list names ("Tables 7-9's fixed point is a pTM number and should
be re-expressed in pLDDT too"). Without it, "one round costs 17 pLDDT" (70.8 at r1 vs
53.4 at r10) has no zero: we cannot say whether round 1 already degrades the protein or
whether 70.8 *is* what these proteins fold to.

The starts are natural Swiss-Prot proteins, so this also calibrates the whole pLDDT axis:
it is the only row in the experiment that is not model output.

The two held-out sets are labelled `low` and `high`, NOT `up` and `down`. A direction is a
property of the steering, and nothing is steered here: `low`/`high` are two DISJOINT sets
of natural proteins (verified: 40 + 40, zero overlap), selected by their own property
value, from which the up-runs and the down-runs respectively start. Calling them up/down
would read as one protein measured under two treatments, which is not what they are, and
it would hide that the two sets fold differently to begin with -- the gap between them is
the baseline, not an effect. The set label also has to be in `sample_id` because the
contrast numbers both sets 0..39, so `id` alone collides.

`sample_id` is `<set>_<NN>` with NN the contrast's own held-out index, so the first 20 of
each set are the subset every `--max-heldout 20` run used and the comparison stays paired.

alpha=0 / corrected=False is a lie of convenience -- there is no steering and no
correction here -- but the fold stage keys its restart logic and its cells on those
columns, so they have to be present and constant. `direction` carries the set label for
the same reason: the fold stage groups cells on it.

Usage:
    python scripts/build_natural_starts_csv.py \
        --contrast $GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json \
        --out-dir runs/uniref50_500m_4096_d24_steering/natural_starts_hydro
then fold it (separate venv, see submit_fold.sh):
    sbatch scripts/launchers/submit_fold.sh runs/uniref50_500m_4096_d24_steering/natural_starts_hydro \
        --input runs/uniref50_500m_4096_d24_steering/natural_starts_hydro/natural_starts.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# The fold stage reads these and ignores the rest; `sequence` is the only payload.
FIELDS = ["sample_id", "init_sequence_id", "direction", "alpha", "corrected", "length",
          "sequence"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contrast", required=True,
                    help="property contrast JSON (carries `heldout` and `heldout_high`)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-heldout", type=int, default=None,
                    help="keep only the first N per set, matching a run's --max-heldout. "
                         "Default: all of them (folding 80 natural sequences costs ~4 min, "
                         "so there is no reason to subset)")
    args = ap.parse_args()

    contrast = json.loads(Path(args.contrast).read_text())
    # `heldout` is the LOW-property set (the up-runs start there); `heldout_high` the HIGH
    # one (the down-runs start there). Disjoint, so this is 80 proteins and not 40 twice.
    sets = {"low": contrast["heldout"], "high": contrast["heldout_high"]}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "natural_starts.csv"

    n = 0
    with out_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for set_name, entries in sets.items():
            kept = entries[: args.max_heldout] if args.max_heldout else entries
            for i, entry in enumerate(kept):
                seq = entry["sequence"]
                w.writerow({"sample_id": f"{set_name}_{i:02d}",
                            "init_sequence_id": entry["id"],
                            "direction": set_name, "alpha": 0.0, "corrected": False,
                            "length": len(seq), "sequence": seq})
                n += 1
    print(f"[natural-starts] wrote {n} sequences to {out_path}")
    print(f"[natural-starts] fold with: sbatch scripts/launchers/submit_fold.sh {out_dir} "
          f"--input {out_path}")


if __name__ == "__main__":
    main()
