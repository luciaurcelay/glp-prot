#!/bin/bash
# Pair one masking rule against `random` CELL BY CELL across the rounds x mask grid.
#
# Usage (from the repo root, no allocation needed -- this only reads CSVs):
#   bash scripts/launchers/analyze_selection_grid.sh relatedness [gravy]
#
# Why per-cell and not one pooled table: pooling cells with different rounds and different
# mask fractions averages over the axis the grid exists to resolve. §29's lesson is that a
# selection rule's margin can shrink monotonically along the rounds axis and change sign at
# the end, which a pooled mean hides completely. Each cell here is its own paired test
# against the random cell that differs from it in nothing but --mask-selection, which is
# what analyze_step3a_where.py's --runs form is for.
#
# Cells with no folded sidecar yet print the efficacy half and say the decision rule is
# pending; that is the analyzer's own behaviour, not a failure of this script.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

SEL="${1:?usage: analyze_selection_grid.sh <selection> [property]}"
PROP="${2:-gravy}"
ROOT="${GLP_RUNS_ROOT:-runs}/uniref50_500m_4096_d24_steering"
OUT="${GLP_GRID_OUT:-runs/selection_grid_$SEL}"
mkdir -p "$OUT"

# prefix:tag for every cell of the grid. The prefix is not cosmetic -- it is which launcher
# wrote the random control, and the two names have to be built the same way or the pairing
# silently compares different cells. r30's 3A cell predates the rounds-in-tag scheme and is
# tagged `n20` with no r-prefix, which is why it is listed explicitly.
CELLS="
3a:n20
3a:r1_n20
3a:r10_n20
kabl:r2_n20
kabl:r3_n20
kabl:r5_n20
kabl:r7_n20
mwin:r10_m025_n20
mwin:r10_m05_n20
mwin:r10_m20_n20
mwin:r5_m20_n20
mwin:r20_m05_n20
"

found=0; missing=0
for CELL in $CELLS; do
  PREFIX="${CELL%%:*}"; TAG="${CELL##*:}"
  CTRL=$(ls -d "$ROOT"/*"${PREFIX}_random_${PROP}_${TAG}" 2>/dev/null | head -n 1)
  ARM=$(ls -d "$ROOT"/*"${PREFIX}_${SEL}_${PROP}_${TAG}" 2>/dev/null | head -n 1)
  echo
  echo "================================================================"
  echo "== cell ${PREFIX}/${TAG}"
  if [ -z "$CTRL" ] || [ -z "$ARM" ]; then
    echo "   SKIP -- control: ${CTRL:-MISSING}"
    echo "           arm:     ${ARM:-MISSING}"
    missing=$((missing + 1))
    continue
  fi
  found=$((found + 1))
  python3 scripts/analyze_step3a_where.py \
    --property "$PROP" \
    --arms random "$SEL" \
    --runs "random=$CTRL" "$SEL=$ARM" \
    --out-dir "$OUT/${PREFIX}_${TAG}"
done

echo
echo "================================================================"
echo "== $found cell(s) compared, $missing skipped. Per-cell JSON under $OUT/"
echo "== Read the rounds axis (r1,r2,r3,r5,r7,r10,r30 at 10%) as a CURVE: a margin that"
echo "== shrinks monotonically and flips sign at one end is a rounds-specific effect, not"
echo "== a property of the rule (§29). Read the mask axis separately -- rounds x fraction"
echo "== x L is one edit budget, so those cells differ in budget as well as in window."
