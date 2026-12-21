#!/bin/bash
#SBATCH --job-name=glp-related
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# WHICH residues to change: the published editing-site rule, against ours and against
# random, at a matched edit budget.
#
# Huang et al. (arXiv:2509.07983) §3.3 / Algorithm 1 lines 4-6 score every token by the
# cosine similarity of its representation to the steering vector (their Eq. 4) and mutate
# the T LOWEST -- the residues most opposed to the target property. That is the same slot
# in the loop our step 3A filled with the GLP's own per-position density, so this turns
# "does the prior know where to edit?" from a comparison against random into a comparison
# against a published alternative. `--mask-selection relatedness` already implements Eq. 4
# (run_steering.py, sign-flipped for the `down` direction so the masked residues are the
# ones opposed to THIS direction's target); it had never been run.
#
# Arms here are the two selection rules that had no runs:
#   relatedness   Huang et al. Eq. 4 -- cosine(token rep, steering vector), lowest k
#   confidence    the MLM's own p(x_i | context), lowest k -- a selector that needs no
#                 steering vector at all, so it is also defined at alpha=0
#
# The `random`, `off_manifold` and `typical` arms are NOT re-run: submit_step3a_where.sh
# already produced them for gravy at r1/r10/r30 with these exact settings, and re-running
# would waste the pairing rather than strengthen it. Everything below therefore has to
# match that launcher exactly -- alphas, starts, mask fraction, t_start, temperature,
# contrast -- or the new arms are not comparable to the control they are scored against.
# The analyzer pairs on (init, alpha, corrected, direction), so a single changed setting
# shows up as a smaller `shared` count and not as an error.
#
# Two things to read in the output, not one:
#
#  1. Efficacy and foldability at matched budget, which is what the decision rule in
#     docs/PLAN_steps_3_4.md is about.
#  2. `sites_coverage` (new column). A ranking selector re-scores the sequence every round,
#     so nothing stops it from re-picking the same residues 30 times: 30 rounds x k edits
#     can touch as few as k distinct positions. Uniform random covers ~1/3 of the protein
#     at 30x10% by the coupon collector; if relatedness comes in near k/L it is doing
#     targeted mutagenesis on one patch, which is a different intervention from the one it
#     is being compared against -- and it would be invisible in every other column.
#
# Huang et al.'s own setting is T=4 sites/round over R=8 rounds (32 edits) for
# thermostability, i.e. far smaller than our canonical budget (30 x 10% x ~145 = ~435).
# GLP_T below runs their setting; left unset, k defaults to round(mask_fraction * L) so the
# arms sit at the SAME budget as the random control. Those are two different questions --
# "is their rule better at our budget" and "does their rule reproduce at their budget" --
# and the matched one comes first because it is the only one with a control on disk.
#
# A deviation to state in the writeup rather than discover later: they pick the layer for
# the relatedness score by linear-probe validation accuracy over all layers. We cannot --
# the GLP is trained on one layer (18 at 650M) and hook parity is non-negotiable, so the
# score is read where the steering happens. That is a constraint of our setup, not their
# method, and it may cost their rule something here.
#
# pTM needs the separate folding stage afterwards (submit_fold.sh / submit_fold_many.sh).
#
# Submit from the repo root:
#   GLP_PROPERTY=gravy GLP_ROUNDS_LIST=30 sbatch scripts/launchers/submit_relatedness_sites.sh
#   GLP_ROUNDS_LIST=1,10,30 sbatch scripts/launchers/submit_relatedness_sites.sh
#   GLP_T=4 GLP_ROUNDS_LIST=8 GLP_TAG=huang_r8t4 sbatch scripts/launchers/submit_relatedness_sites.sh
#   SMOKE=1 sbatch scripts/launchers/submit_relatedness_sites.sh
#
# Budget: one arm x one rounds setting x 3 alphas x 2 directions x 20 starts x 2 (naive and
# corrected) is ~12 min at 30 rounds, so the 2h cap fits both arms across r1/r10/r30 with
# margin. Each arm gets its own --exp-name: RunLogger keys its metrics/figures redirect on
# the out-dir leaf alone, so a shared name silently clobbers the previous arm.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"

PROPERTY="${GLP_PROPERTY:-gravy}"

# Same contrast table as submit_step3a_where.sh, and for the same reason: GRAVY has two
# contrasts with a byte-identical vector but different held-out sets, and `hydro_bidir_n40`
# is the one every published GRAVY number and every 3A cell used. Using the other one would
# silently unpair these arms from the control they are measured against.
case "$PROPERTY" in
  gravy)       DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json" ;;
  charge)      DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_charge/charge_contrast.json" ;;
  instability) DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_instability/instability_contrast.json" ;;
  *) echo "unknown GLP_PROPERTY '$PROPERTY' (gravy|charge|instability)" >&2; exit 2 ;;
esac
CONTRAST="${GLP_CONTRAST:-$DEFAULT_CONTRAST}"

# RAW alphas, matching the 3A grid exactly. alpha=0 must stay in: it is the drift control
# the steering_attributable differencing needs, and for `confidence` it is also the only
# arm where the selector is defined independently of any steering at all.
ALPHAS="${GLP_ALPHAS:-0,1,5}"
NSEQ="${GLP_NSEQ:-20}"
ROUNDS_LIST="${GLP_ROUNDS_LIST:-30}"
SELECTIONS="${GLP_SELECTIONS:-relatedness confidence}"

# Huang et al.'s T. Unset means k = round(mask_fraction * L), the matched-budget default.
T_ARGS=()
if [ -n "${GLP_T:-}" ]; then T_ARGS=(--n-mutations "$GLP_T"); fi

if [ "${SMOKE:-0}" = "1" ]; then
  NSEQ=2; ROUNDS_LIST="5"; ALPHAS="0,5"
  echo "=== SMOKE MODE: $NSEQ starts/direction, rounds $ROUNDS_LIST, alphas $ALPHAS"
fi

for ROUNDS in $(echo "$ROUNDS_LIST" | tr ',' ' '); do
  # Same tag scheme as the 3A launcher (`r<rounds>_n<starts>`) so the analyzer finds these
  # arms beside the existing random/off_manifold/typical cells for the same tag.
  if [ "${SMOKE:-0}" = "1" ]; then TAG="smoke_rel"; else TAG="${GLP_TAG:-r${ROUNDS}_n${NSEQ}}"; fi
  for SEL in $SELECTIONS; do
    NAME="3a_${SEL}_${PROPERTY}_${TAG}"
    echo
    echo "=== editing-site arm: $PROPERTY, $ROUNDS rounds, --mask-selection $SEL  -> steering_$NAME"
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
      "${T_ARGS[@]}" \
      "$@"
  done
done

echo
echo "=== $PROPERTY done for rounds $ROUNDS_LIST. Next: fold, then compare against the"
echo "=== 3A arms already on disk (random is the control; all five share the tag):"
for ROUNDS in $(echo "$ROUNDS_LIST" | tr ',' ' '); do
  TAG="r${ROUNDS}_n${NSEQ}"
  for SEL in $SELECTIONS; do
    echo "    sbatch scripts/launchers/submit_fold.sh \$GLP_RUNS_ROOT/uniref50_500m_4096_d24_steering/steering_diffmean_*_3a_${SEL}_${PROPERTY}_${TAG}"
  done
  echo "    python scripts/analyze_step3a_where.py --tag $TAG --property $PROPERTY \\"
  echo "        --arms random relatedness confidence off_manifold typical"
done
