#!/bin/bash
#SBATCH --job-name=glp-step3a-where
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Step 3A (docs/PLAN_steps_3_4.md): does the PRIOR know WHERE to edit?
#
# Changes only how each round's k positions are chosen (Algorithm 1 line 3); everything
# else is held fixed. Three arms in one job so they share starts, seeds and alpha grid and
# the comparison is paired:
#
#   random        the uniform mask this repo has always used -- THE CONTROL
#   off_manifold  mask the k positions whose activations the GLP finds least typical
#   typical       mask the k it finds most ordinary (the opposite hypothesis)
#
# k is identical in all three (round(mask_fraction * L)), which is the matched-edit-budget
# requirement the plan fixes in advance. Density scoring draws from its own generator, so
# the arms differ in WHICH positions move and not in the generation noise.
#
# Why this experiment exists: SS24-SS25 found a Mahalanobis distance ties the GLP as a
# post-hoc selector at both scales. Choosing where to edit is a job a covariance cannot do,
# so it is where a trained prior has to earn its cost. The decision rule is already fixed:
# if neither variant beats random at the same budget, we discard it and report that.
#
# Settings follow the Exp B canon (CLAUDE.md): t_start 0.7, temperature 1.0,
# mask_fraction 0.10, raw alphas from the canonical run's grid, both
# directions, 20 starts per direction (--max-heldout: --n-sequences is IGNORED for Exp B,
# which otherwise uses every held-out sequence). Each arm gets its own --exp-name because RunLogger
# keys its metrics/figures redirect on the out-dir leaf alone and a shared name silently
# clobbers the previous arm.
#
# pTM needs the separate folding stage afterwards (submit_fold.sh, its own venv).
#
# One job per PROPERTY, looping over a rounds grid x the three selections. Submit from the
# repo root:
#   GLP_PROPERTY=gravy GLP_ROUNDS_LIST=1,10 sbatch scripts/launchers/submit_step3a_where.sh
#   GLP_PROPERTY=charge GLP_ROUNDS_LIST=1,10,30 sbatch scripts/launchers/submit_step3a_where.sh
#   SMOKE=1 sbatch scripts/launchers/submit_step3a_where.sh    # 2 starts, 5 rounds
#
# GRAVY at 30 rounds is already on disk as tag `n20` (SS28) and must NOT be re-run: it is
# the cell every other GRAVY number is paired against.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"

# One property per job: the 2h acc_debug cap fits one property's full rounds x selection
# grid (~35 min) but not all three, and splitting by property keeps each job's failure
# contained to one property instead of the whole extension.
PROPERTY="${GLP_PROPERTY:-gravy}"

# Contrast per property. There is exactly one contrast per property except GRAVY, which
# has two with a BYTE-IDENTICAL vector but different held-out sets -- `hydro_bidir_n40` is
# the one SS28 and every published GRAVY number used, so GRAVY must keep it or the new
# rounds are not paired with the 30-round cell already on disk.
case "$PROPERTY" in
  gravy)       DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json" ;;
  charge)      DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_charge/charge_contrast.json" ;;
  instability) DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_instability/instability_contrast.json" ;;
  *) echo "unknown GLP_PROPERTY '$PROPERTY' (gravy|charge|instability)" >&2; exit 2 ;;
esac
CONTRAST="${GLP_CONTRAST:-$DEFAULT_CONTRAST}"

# RAW alphas, three values from the canonical GRAVY run's own grid (0,0.25,0.5,1,2,3,5):
# 0 is the drift control the plan's steering_attributable differencing needs and must stay
# in the grid, then one mid and one strong effect size.
#
# RAW alphas, kept raw even though this now spans all three properties and CLAUDE.md
# prefers --alpha-mode relative for cross-property work. Three reasons, in order:
#
#  1. The quantity step 3A compares is a WITHIN-property, WITHIN-alpha paired delta
#     (off_manifold minus random on the same starts, same k, same alpha). Relabelling the
#     grid cannot touch it -- relative mode exists so that a SHARED grid means the same
#     perturbation across properties, which matters when comparing absolute effect sizes,
#     and step 3A never does that.
#  2. The canonical GRAVY contrast has no `mean_act_norm`, so relative is impossible for
#     it. The other GRAVY contrast has the field and a byte-identical vector but a
#     DIFFERENT held-out set, so switching would unpair the new rounds from the 30-round
#     GRAVY cell already on disk (SS28) -- the one cell we do not want to re-run.
#  3. Raw keeps one grid definition for all three properties and all three round settings.
#
# The cost, which the analysis must respect: ||v|| is 3.70 / 2.94 / 3.33 for gravy /
# charge / instability, so alpha=5 is a perturbation that differs by up to 23% across
# properties. ABSOLUTE effects are therefore not comparable property-to-property; only
# each arm's delta against its own random control is. The starts differ per property too
# (each contrast carries its own held-out set), so they never were comparable.
ALPHAS="${GLP_ALPHAS:-0,1,5}"
NSEQ="${GLP_NSEQ:-20}"

# Rounds grid. 30 is the Exp B canon (CLAUDE.md) and the setting SS28 measured; 1 and 10
# probe the other end on purpose. Finding 5 (SS13) says the decoding loop mixes away from
# the starting protein to a start-independent foldability fixed point, and at 10% masking
# 30 rounds rewrites each position ~3x. At 10 rounds x 10% each position is touched ~1x,
# and at 1 round only 10% of the protein moves at all -- so if WHERE you edit matters, the
# effect should be largest where the loop has not yet mixed the choice away. 1 round is
# also the cleanest possible test of the selection rule: one ranking, one edit, no chain.
# Expect small steering efficacy there; that is the trade this grid is measuring.
ROUNDS_LIST="${GLP_ROUNDS_LIST:-${GLP_ROUNDS:-30}}"

# Which selection rules to run. The default is the original three and reproduces every
# existing cell byte-for-byte; override to add an arm to a grid whose controls are already
# on disk, which is the only reason this is a variable:
#
#   GLP_SELECTIONS=gain GLP_ROUNDS_LIST=1,10 sbatch scripts/launchers/submit_step3a_where.sh
#   GLP_SELECTIONS=gain GLP_ROUNDS=30 GLP_TAG=n20 sbatch scripts/launchers/submit_step3a_where.sh
#
# Note the second line's TAG: the GRAVY 30-round cells carry the bare `n20` tag (SS28), not
# `r30_n20`, so a new r30 arm must be given it explicitly or it lands in a cell of its own
# and is paired against nothing.
#
# `gain` needs a property that decomposes over residues (run_steering.py GAIN_RULES), so
# it is GRAVY-only here -- charge is a per-residue sum but the run errors on it, see SS41.
SELECTIONS="${GLP_SELECTIONS:-random off_manifold typical}"

if [ "${SMOKE:-0}" = "1" ]; then
  NSEQ=2; ROUNDS_LIST="5"; ALPHAS="0,5"
  echo "=== SMOKE MODE: $NSEQ starts/direction, rounds $ROUNDS_LIST, alphas $ALPHAS"
fi

for ROUNDS in $(echo "$ROUNDS_LIST" | tr ',' ' '); do
  # Rounds go in the tag so each (property, rounds) cell is its own set of three arms and
  # the analyzer -- which already keys on --property and --tag -- needs no change. SMOKE
  # keeps its own tag so a smoke test can never land on a real cell.
  if [ "${SMOKE:-0}" = "1" ]; then TAG="smoke"; else TAG="${GLP_TAG:-r${ROUNDS}_n${NSEQ}}"; fi
  for SEL in $SELECTIONS; do
    NAME="3a_${SEL}_${PROPERTY}_${TAG}"
    echo
    echo "=== step 3A arm: $PROPERTY, $ROUNDS rounds, --mask-selection $SEL  -> steering_$NAME"
    python scripts/run_steering.py \
      --config "$CONFIG" \
      --experiment B \
      --exp-name "$NAME" \
      --alphas "$ALPHAS" \
      --max-heldout "$NSEQ" \
      --property "$PROPERTY" \
      --directions up,down \
      --mask-selection "$SEL" \
      --mask-fraction 0.10 \
      --n-rounds "$ROUNDS" \
      --temperature 1.0 \
      --t-start 0.7 \
      --contrast "$CONTRAST" \
      --eval-dir "$EVAL_DIR" \
      --ckpt "$TRAINED/checkpoints/glp_final.pt" \
      --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
      "$@"
  done
done

echo
echo "=== $PROPERTY done for rounds $ROUNDS_LIST. Next: fold each cell, then compare:"
for ROUNDS in $(echo "$ROUNDS_LIST" | tr ',' ' '); do
  echo "    sbatch scripts/launchers/submit_fold_step3a.sh r${ROUNDS}_n${NSEQ} $PROPERTY"
  echo "    python scripts/analyze_step3a_where.py --tag r${ROUNDS}_n${NSEQ} --property $PROPERTY"
done
