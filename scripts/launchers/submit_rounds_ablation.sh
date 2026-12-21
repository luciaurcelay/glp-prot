#!/bin/bash
#SBATCH --job-name=glp-rounds
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# WHERE does the decoding loop break foldability? Fill in the rounds grid between 1 and 10.
#
# What is already on disk (gravy, random masking, 10% mask, T=1.0, t_start 0.7, 20 starts
# per direction, clean rows only):
#
#     rounds       1        10       30
#     pLDDT      70.8      53.4     55.3
#     pTM        0.444     0.265    0.267
#
# So the whole collapse happens somewhere in 1 -> 10 and nothing happens in 10 -> 30 (SS31:
# "the fixed point is reached by round 10"). The r1 -> r10 interval has never been sampled,
# which leaves two readings indistinguishable and they have different consequences:
#
#   (a) a CLIFF -- one or two rounds are survivable and then the chain mixes away from the
#       starting protein. Then there is an operating point worth having: steer at the last
#       round the protein survives.
#   (b) a GRADIENT -- every round costs roughly the same, the loop is a slow leak, and the
#       1-round number is simply "we barely touched it". Then there is nothing to tune and
#       efficacy per unit of foldability is a fixed exchange rate.
#
# This job measures k = 2,3,5,7, which with the three cells above gives 1,2,3,5,7,10,30.
# Everything else is byte-identical to the r1/r10 cells it has to be paired against: same
# contrast (hence the same held-out starts and the same diff-of-means vector), same alphas,
# --mask-selection random, --mask-fraction 0.10, --temperature 1.0, --t-start 0.7. Only
# --n-rounds moves.
#
# A caveat the analysis must carry: rounds and mask fraction are NOT independent -- total
# edit budget is rounds x fraction x L, so this grid varies budget and number of passes
# together. submit_mask_windows.sh separates them; this one deliberately does not, because
# it is the k-only slice through the grid that the existing cells already anchor.
#
# Masking is WITH replacement (the repo default, SS19.1's documented deviation from Huang
# et al.). That is the schedule all three anchor cells used, so it is the one this grid
# must use; it also means coverage saturates (1 - 0.9^k) instead of growing linearly, which
# is itself a candidate explanation for a cliff and is why coverage is tabulated below.
#
#     k:          1     2     3     5     7    10
#     coverage:  10%   19%   27%   41%   52%   65%
#
# Efficacy is read as `steering_attributable` divergence, differenced per init against that
# arm's own alpha=0 run (CLAUDE.md finding 1); the correction drifts +1.15 ΔGRAVY on its
# own, so the raw corrected-vs-naive gap is not the quantity.
#
# pLDDT/pTM need the separate folding stage (submit_fold.sh, its own venv). Fold the cells
# this job writes AND, if it has not been done yet, the natural starts:
#   python scripts/build_natural_starts_csv.py --contrast <gravy_contrast.json> \
#       --out-dir runs/uniref50_500m_4096_d24_steering/natural_starts_hydro
# -- without that row the pLDDT axis has no zero and "r1 is only -17" cannot be read.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_rounds_ablation.sh
#   GLP_ROUNDS_LIST=2,3 sbatch scripts/launchers/submit_rounds_ablation.sh
#   SMOKE=1 sbatch scripts/launchers/submit_rounds_ablation.sh    # 2 starts, k=2
#
# Do NOT re-run k=1, 10 or 30 here: they are the cells everything else is paired against,
# and a re-run under a new --exp-name would silently become a second, unpaired copy.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"

PROPERTY="${GLP_PROPERTY:-gravy}"
case "$PROPERTY" in
  gravy)       DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json" ;;
  charge)      DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_charge/charge_contrast.json" ;;
  instability) DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_instability/instability_contrast.json" ;;
  *) echo "unknown GLP_PROPERTY '$PROPERTY' (gravy|charge|instability)" >&2; exit 2 ;;
esac
CONTRAST="${GLP_CONTRAST:-$DEFAULT_CONTRAST}"

# Raw alphas, same three values as the anchor cells (0 is the drift control the
# differencing needs, then one mid and one strong effect size).
# GLP_SELECTION picks the masking rule. Default `random` keeps every name and every setting
# byte-identical to the cells already on disk; set it to `relatedness` (Huang et al. Eq. 4)
# or `confidence` to mirror this whole grid with a different rule. Mirroring it THROUGH THIS
# LAUNCHER rather than a new script is the point: the grid's value is that each new cell is
# paired with a random cell differing in exactly one thing, and a second script restating
# the alphas, starts, contrast, t_start and temperature is how that stops being true.
SELECTION="${GLP_SELECTION:-random}"

ALPHAS="${GLP_ALPHAS:-0,1,5}"
NSEQ="${GLP_NSEQ:-20}"
ROUNDS_LIST="${GLP_ROUNDS_LIST:-2,3,5,7}"

if [ "${SMOKE:-0}" = "1" ]; then
  NSEQ=2; ROUNDS_LIST="2"; ALPHAS="0,5"
  echo "=== SMOKE MODE: $NSEQ starts/direction, rounds $ROUNDS_LIST, alphas $ALPHAS"
fi

for ROUNDS in $(echo "$ROUNDS_LIST" | tr ',' ' '); do
  if [ "${SMOKE:-0}" = "1" ]; then TAG="smoke"; else TAG="r${ROUNDS}_n${NSEQ}"; fi
  NAME="kabl_${SELECTION}_${PROPERTY}_${TAG}"
  echo
  echo "=== rounds ablation: $PROPERTY, k=$ROUNDS rounds -> steering_$NAME"
  python scripts/run_steering.py \
    --config "$CONFIG" \
    --experiment B \
    --exp-name "$NAME" \
    --alphas "$ALPHAS" \
    --max-heldout "$NSEQ" \
    --property "$PROPERTY" \
    --directions up,down \
    --mask-selection "$SELECTION" \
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
echo "=== done. Fold each cell, then read the curve against r1/r10/r30:"
for ROUNDS in $(echo "$ROUNDS_LIST" | tr ',' ' '); do
  echo "    sbatch scripts/launchers/submit_fold.sh runs/uniref50_500m_4096_d24_steering/steering_diffmean_hydro_kabl_${SELECTION}_${PROPERTY}_r${ROUNDS}_n${NSEQ}"
done
