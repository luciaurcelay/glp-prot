#!/bin/bash
#SBATCH --job-name=glp-step3a-where
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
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
# Settings follow the Exp B canon (CLAUDE.md): t_start 0.7, 30 rounds, temperature 1.0,
# mask_fraction 0.10, raw alphas from the canonical run's grid, GRAVY only, both
# directions, 20 starts per direction (--max-heldout: --n-sequences is IGNORED for Exp B,
# which otherwise uses every held-out sequence). Each arm gets its own --exp-name because RunLogger
# keys its metrics/figures redirect on the out-dir leaf alone and a shared name silently
# clobbers the previous arm.
#
# pTM needs the separate folding stage afterwards (submit_fold.sh, its own venv).
#
# Submit from the repo root:
#   sbatch scripts/cluster/submit_step3a_where.sh            # all three arms
#   SMOKE=1 sbatch scripts/cluster/submit_step3a_where.sh    # 2 starts, 5 rounds

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"
EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"

# RAW alphas, three values from the canonical GRAVY run's own grid (0,0.25,0.5,1,2,3,5):
# 0 is the drift control the plan's steering_attributable differencing needs and must stay
# in the grid, then one mid and one strong effect size.
#
# NOT --alpha-mode relative: that needs `mean_act_norm` in the contrast json, and the
# canonical GRAVY contrast was built in August before that field existed. Rebuilding it is
# not an option -- it lives in another user's read-only directory, and a rebuilt vector
# would no longer be the one every published GRAVY number used. Raw is also the right
# choice here on its own merits: relative mode exists to share one grid ACROSS properties
# (CLAUDE.md), and step 3A is GRAVY-only, so raw keeps it directly comparable to the
# canonical run instead.
ALPHAS="${GLP_ALPHAS:-0,1,5}"
NSEQ="${GLP_NSEQ:-20}"
ROUNDS="${GLP_ROUNDS:-30}"
TAG="${GLP_TAG:-n20}"

if [ "${SMOKE:-0}" = "1" ]; then
  NSEQ=2; ROUNDS=5; ALPHAS="0,5"; TAG="smoke"
  echo "=== SMOKE MODE: $NSEQ starts/direction, $ROUNDS rounds, alphas $ALPHAS"
fi

for SEL in random off_manifold typical; do
  NAME="3a_${SEL}_gravy_${TAG}"
  echo
  echo "=== step 3A arm: --mask-selection $SEL  -> steering_$NAME"
  python scripts/run_steering.py \
    --config "$CONFIG" \
    --experiment B \
    --exp-name "$NAME" \
    --alphas "$ALPHAS" \
    --max-heldout "$NSEQ" \
    --property gravy \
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

echo
echo "=== all three arms done. Next: submit_fold.sh on each out-dir for pTM, then"
echo "    scripts/analyze_step3a_where.py to compare at matched edit budget."
