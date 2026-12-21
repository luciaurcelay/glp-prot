#!/bin/bash
#SBATCH --job-name=glp-selgrid
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# One masking rule across the WHOLE rounds x mask-fraction grid, in one allocation.
#
# Why this exists: the §17.3 verdict on Huang et al.'s relatedness rule (arXiv:2509.07983
# Eq. 4) rests on a single pilot cell -- 10 starts, t_start 1.0 (the pre-§13.7 canon),
# relative alphas, one rounds setting. §29 already showed that a selection-rule result can
# be specific to its rounds setting and REVERSE elsewhere: step 3A's off_manifold margin
# shrank monotonically and flipped sign at 1 round. A one-cell verdict on a selection rule
# is therefore not a verdict, and this script is what makes it a curve instead.
#
# It fills, for ONE --mask-selection:
#   rounds axis at 10%   r1, r10, r30   (via submit_relatedness_sites.sh, `3a_` names)
#   rounds axis at 10%   r2, r3, r5, r7 (via submit_rounds_ablation.sh,   `kabl_` names)
#   mask axis            r10 x 2.5/5/20%, r5 x 20%, r20 x 5%
#                                        (via submit_mask_windows.sh,     `mwin_` names)
#
# Each inner launcher is run as plain bash inside this allocation (its #SBATCH lines are
# comments), so every cell comes from the SAME code path that produced the random cells it
# will be paired against -- same alphas (0,1,5), starts (20/direction), contrast, t_start
# (0.7) and temperature (1.0), with only --mask-selection differing. That is the whole
# point: a separate script restating those settings is how a "paired" comparison quietly
# stops being paired. The three name prefixes are inherited, not chosen; they are what the
# existing random cells already use.
#
# Budget measured from the random grid: the low-rounds cells are ~1-2 min each (the r2/3/5/7
# block ran in 4:55, the five mask cells in 11:27) and r30 is ~12-15 min; the ranking rules
# add one clean forward per round on top. The full 12-cell grid is therefore ~50-60 min,
# inside the 2h cap with margin. If it does time out, run_steering resumes from the partial
# CSV per cell, but that costs another queue wait -- drop GLP_BLOCKS instead.
#
# Submit from the repo root:
#   GLP_SELECTION=relatedness sbatch scripts/cluster/submit_selection_grid.sh
#   GLP_SELECTION=confidence GLP_BLOCKS="rounds" sbatch scripts/cluster/submit_selection_grid.sh
#   SMOKE=1 GLP_SELECTION=relatedness sbatch scripts/cluster/submit_selection_grid.sh
#
# Then fold every new cell (submit_fold_many.sh takes several per allocation) and compare
# cell-by-cell with analyze_selection_grid.sh.
#
# GLP_SELECTION=random is refused: those cells exist, and re-running them under the same
# names would overwrite the control every other number here is measured against.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

SELECTION="${GLP_SELECTION:?set GLP_SELECTION (relatedness|confidence|off_manifold|typical)}"
if [ "$SELECTION" = "random" ]; then
  echo "GLP_SELECTION=random: the random grid is already on disk and is the control for" >&2
  echo "every comparison here. Re-running it would overwrite that control in place." >&2
  exit 2
fi

PROPERTY="${GLP_PROPERTY:-gravy}"
BLOCKS="${GLP_BLOCKS:-anchors rounds masks}"
export GLP_SELECTION="$SELECTION" GLP_PROPERTY="$PROPERTY"

echo "=== selection grid: --mask-selection $SELECTION, property $PROPERTY, blocks: $BLOCKS"
date

for BLOCK in $BLOCKS; do
  echo
  echo "######## block: $BLOCK"
  case "$BLOCK" in
    anchors)
      # r1/r10/r30 at 10% -- the cells whose random counterparts carry the `3a_` prefix,
      # so they must come from the launcher that uses that prefix or the names will not
      # line up with the controls.
      GLP_SELECTIONS="$SELECTION" GLP_ROUNDS_LIST="${GLP_ANCHOR_ROUNDS:-1,10,30}" \
        bash scripts/cluster/submit_relatedness_sites.sh "$@"
      ;;
    rounds)
      GLP_ROUNDS_LIST="${GLP_ROUNDS_LIST:-2,3,5,7}" \
        bash scripts/cluster/submit_rounds_ablation.sh "$@"
      ;;
    masks)
      GLP_BLOCK="${GLP_MASK_BLOCK:-both}" \
        bash scripts/cluster/submit_mask_windows.sh "$@"
      ;;
    *) echo "unknown block '$BLOCK' (anchors|rounds|masks)" >&2; exit 2 ;;
  esac
done

date
echo
echo "=== $SELECTION grid done. Fold the new cells, then compare:"
echo "    sbatch scripts/cluster/submit_fold_many.sh \$(ls -d runs/uniref50_500m_4096_d24_steering/*_${SELECTION}_${PROPERTY}_* | head -n 6)"
echo "    bash scripts/cluster/analyze_selection_grid.sh $SELECTION $PROPERTY"
