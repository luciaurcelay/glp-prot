#!/bin/bash
#SBATCH --job-name=glp-maskwin
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Is the cost of decoding about HOW MANY residues move, or about HOW MANY PASSES move them?
#
# Every Exp B number ever reported fixes the mask at 10% of L and varies only the round
# count, so the two are confounded: total edit budget is rounds x fraction x L. The rounds
# ablation (submit_rounds_ablation.sh) walks the k axis at fixed 10%; this job walks the
# other axis and then crosses them, in two blocks:
#
#   BLOCK 1, window sweep at fixed k=10 -- fractions 0.025 / 0.05 / 0.20 (0.10 is already
#     on disk as 3a_random_gravy_r10_n20). Budget moves WITH the window, so this is the
#     "bigger edits per pass" axis.
#
#   BLOCK 2, constant-budget diagonal -- rounds x fraction held at 1.0 x L:
#         k=5  @ 20%        k=10 @ 10% (on disk)        k=20 @ 5%
#     Same number of residue-rewrites in total, split into fewer/larger or more/smaller
#     passes. This is the cell that actually separates the two explanations: if foldability
#     tracks the budget, the three agree; if it tracks the number of passes (the chain
#     mixing away from the start, SS13 finding 5), k=20 is worst and k=5 best.
#
# Coverage is the quantity to read these against, not budget -- masking is WITH replacement
# (the repo default, SS19.1's deviation from Huang et al.), so expected coverage is
# 1 - (1-f)^k and saturates:
#
#     cell            budget   coverage
#     k=10 @ 2.5%      0.25      22%
#     k=10 @ 5%        0.50      40%
#     k=10 @ 10%       1.00      65%     <- on disk
#     k=10 @ 20%       2.00      89%
#     k=5  @ 20%       1.00      67%
#     k=20 @ 5%        1.00      64%
#
# Note what that table says about block 2 before it runs: the constant-budget diagonal is
# also a constant-COVERAGE diagonal (67/65/64%), by arithmetic and not by design. So block 2
# is a clean test of passes-vs-budget only because coverage happens to be matched too, and
# any difference it finds cannot be coverage. Worth stating in the writeup; it is the kind
# of coincidence that reads as a confound if it is not named first.
#
# Everything else is held at the anchor cells' settings so the comparison is paired: same
# contrast and held-out starts, alphas 0,1,5, --mask-selection random, T=1.0, t_start 0.7,
# 20 starts per direction. Efficacy is `steering_attributable` (differenced per init
# against that arm's own alpha=0 run, CLAUDE.md finding 1), never the raw corrected-vs-naive
# gap.
#
# Cost: ~1 min per round-unit per cell plus ~2 min model load. Block 1 is 30 round-units,
# block 2 is 25, so each block fits the 2h acc_debug cap comfortably on its own and the two
# together are ~1h15. GLP_BLOCK=1 or 2 runs one at a time if the queue is tight.
#
# pLDDT/pTM need the separate folding stage (submit_fold.sh, its own venv), and the pLDDT
# axis needs its zero -- fold the natural starts too if that has not been done:
#   python scripts/build_natural_starts_csv.py --contrast <gravy_contrast.json> \
#       --out-dir runs/uniref50_500m_4096_d24_steering/natural_starts_hydro
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_mask_windows.sh
#   GLP_BLOCK=2 sbatch scripts/launchers/submit_mask_windows.sh
#   SMOKE=1 sbatch scripts/launchers/submit_mask_windows.sh
#
# Do NOT add a k=10 @ 10% cell here: it exists, and a second unpaired copy under a new
# --exp-name is exactly the clobbering failure the unique-name rule exists to prevent.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"

# THE THREE GUARDS BELOW ARE PORTED VERBATIM IN INTENT FROM submit_huang_regime.sh, and
# this launcher ran without them for its whole life because it only ever ran at its own
# default pair (8M host / 500M prior). The 2026-12-07 without-replacement A/B is the first
# time it is pointed at another host, which is exactly the situation each guard exists for.
#
# 1. CONFIG AND CHECKPOINT DEFAULT INDEPENDENTLY, so overriding only the config silently
#    keeps the 500M prior -- SS64: three cells landed in runs/esm8m_1b_stream_d24_steer
#    byte-identical to the 500M ones, and nothing downstream could tell.
if [ -n "${GLP_STEER_CONFIG:-}" ] && [ -z "${GLP_TRAINED_RUN:-}" ]; then
  echo "GLP_STEER_CONFIG was set ($CONFIG) but GLP_TRAINED_RUN was not, so the GLP" >&2
  echo "checkpoint would default to $TRAINED -- a prior that may belong to another" >&2
  echo "config. Pass both or neither." >&2
  exit 2
fi
if [ -n "${GLP_TRAINED_RUN:-}" ] && [ -z "${GLP_STEER_CONFIG:-}" ]; then
  echo "GLP_TRAINED_RUN was set ($TRAINED) but GLP_STEER_CONFIG was not, so the model" >&2
  echo "config would default to $CONFIG. Pass both or neither." >&2
  exit 2
fi
[ -s "$TRAINED/checkpoints/glp_final.pt" ] || {
  echo "no GLP checkpoint at $TRAINED/checkpoints/glp_final.pt" >&2; exit 2; }

EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"
# 2. That default is the 8M store (layer 4 only). Under another host it is the WRONG store
#    and run_steering.py only finds out after paying for the model load.
EVAL_LAYER="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['data']['layer'])")"
if ! compgen -G "$EVAL_DIR/shard_*/activations_layer${EVAL_LAYER}.npy" >/dev/null; then
  echo "eval dir $EVAL_DIR holds no shard_*/activations_layer${EVAL_LAYER}.npy, but" >&2
  echo "$CONFIG asks for layer $EVAL_LAYER. Set GLP_EVAL_DIR_STEER to this host's store" >&2
  echo "(the 650M one is \$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed)." >&2
  exit 2
fi
# 3. Where run_steering.py actually writes, read off the config rather than hardcoded: the
#    fold hints at the end of this script named 500M paths unconditionally.
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"

PROPERTY="${GLP_PROPERTY:-gravy}"
case "$PROPERTY" in
  gravy)       DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json" ;;
  charge)      DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_charge/charge_contrast.json" ;;
  instability) DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_instability/instability_contrast.json" ;;
  *) echo "unknown GLP_PROPERTY '$PROPERTY' (gravy|charge|instability)" >&2; exit 2 ;;
esac
CONTRAST="${GLP_CONTRAST:-$DEFAULT_CONTRAST}"

# The run-dir infix is NOT the property key for gravy -- its cells are named `hydro`. Used
# only to print the fold hints at the end; getting it wrong is how the 2026-10-22 selection
# grid lost its folds (the fold list checked a gravy-shaped path and found nothing).
case "$PROPERTY" in
  gravy) LEAF_PROP="hydro" ;;
  *)     LEAF_PROP="$PROPERTY" ;;
esac

# GLP_SELECTION picks the masking rule. Default `random` keeps every name and every setting
# byte-identical to the cells already on disk; set it to `relatedness` (Huang et al. Eq. 4)
# or `confidence` to mirror this whole grid with a different rule. Mirroring it THROUGH THIS
# LAUNCHER rather than a new script is the point: the grid's value is that each new cell is
# paired with a random cell differing in exactly one thing, and a second script restating
# the alphas, starts, contrast, t_start and temperature is how that stops being true.
SELECTION="${GLP_SELECTION:-random}"

# The host/prior has to reach the run name. RunLogger redirects metrics and figures to
# $GLP_RUNS_ROOT/<basename(out_dir)>/ keyed on the LEAF ALONE, so two hosts running the
# same (rounds, fraction, schedule) cell would collide there even though their run dirs
# differ -- the documented clobbering failure. Empty by default, so every cell already on
# disk keeps its name.
NAME_TAG="${GLP_NAME_TAG:-}"

ALPHAS="${GLP_ALPHAS:-0,1,5}"
NSEQ="${GLP_NSEQ:-20}"
BLOCK="${GLP_BLOCK:-both}"

# "rounds:fraction" pairs. Keep the fraction's text form in the tag so a cell is
# identifiable from its directory name alone (m025 = 2.5%).
BLOCK1="10:0.025 10:0.05 10:0.20"
BLOCK2="5:0.20 20:0.05"

# GLP_CELLS overrides the two named blocks with an explicit "rounds:fraction" list. The
# blocks were chosen to probe a window and a constant-budget diagonal, which is a sparse
# sample by design; filling a full rounds x fraction rectangle needs an arbitrary list, and
# a fraction measured at ONE rounds setting is a point that cannot be read as a trend.
if [ -n "${GLP_CELLS:-}" ]; then
  CELLS="$GLP_CELLS"
else
  case "$BLOCK" in
    1)    CELLS="$BLOCK1" ;;
    2)    CELLS="$BLOCK2" ;;
    both) CELLS="$BLOCK1 $BLOCK2" ;;
    *) echo "unknown GLP_BLOCK '$BLOCK' (1|2|both)" >&2; exit 2 ;;
  esac
fi

if [ "${SMOKE:-0}" = "1" ]; then
  NSEQ=2; CELLS="2:0.20"; ALPHAS="0,5"
  echo "=== SMOKE MODE: $NSEQ starts/direction, cells $CELLS, alphas $ALPHAS"
fi

# The masking SCHEDULE has to reach the run name, or a without-replacement cell writes
# over the with-replacement cell of the same (rounds, fraction) -- RunLogger keys on the
# directory leaf alone, which is the clobbering failure the unique-name rule exists to
# prevent. Detected from the passthrough args rather than a separate env var so the flag
# cannot be given without the tag following it.
SCHED_TAG=""
for _arg in "$@"; do
  if [ "$_arg" = "--mask-without-replacement" ]; then SCHED_TAG="_norep"; fi
done
if [ -n "$SCHED_TAG" ]; then
  echo "=== masking WITHOUT replacement: cells tagged ${SCHED_TAG}"
  echo "    coverage is min(1, rounds x fraction) here, not 1-(1-f)^k, so cells with"
  echo "    rounds x fraction > 1 exhaust the pool early and duplicate a smaller cell."
fi

for CELL in $CELLS; do
  ROUNDS="${CELL%%:*}"
  FRACTION="${CELL##*:}"
  # m-tag: 0.025 -> m025, 0.05 -> m05, 0.20 -> m20 (strip the leading "0." only).
  MTAG="m$(echo "$FRACTION" | sed 's/^0\.//')"
  # SCHED_TAG belongs in BOTH branches. Left out of the smoke tag it did two bad
  # things: the smoke could not verify the very tag it was run to verify, and a smoke
  # with the flag overwrote the smoke without it, in the same directory.
  if [ "${SMOKE:-0}" = "1" ]; then TAG="smoke${SCHED_TAG}"; else TAG="r${ROUNDS}_${MTAG}_n${NSEQ}${SCHED_TAG}"; fi
  NAME="mwin_${SELECTION}_${PROPERTY}_${TAG}${NAME_TAG}"
  # Remember the directory this cell actually writes to, so the fold hints below are
  # printed from it rather than rebuilt from the parts -- rebuilding is what made the
  # smoke run print a path that did not exist.
  RUN_DIRS="${RUN_DIRS:-} ${OUT_DIR}/steering_diffmean_${LEAF_PROP}_${NAME}"
  echo
  echo "=== mask window: $PROPERTY, k=$ROUNDS rounds x $FRACTION of L -> steering_$NAME"
  python scripts/run_steering.py \
    --config "$CONFIG" \
    --experiment B \
    --exp-name "$NAME" \
    --alphas "$ALPHAS" \
    --max-heldout "$NSEQ" \
    --property "$PROPERTY" \
    --directions up,down \
    --mask-selection "$SELECTION" \
    --mask-fraction "$FRACTION" \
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
echo "=== done. Fold these cells (paths as written, not rebuilt):"
for RUN_DIR in ${RUN_DIRS:-}; do
  echo "    $RUN_DIR"
done
echo "    sbatch scripts/launchers/submit_fold_many.sh \$(echo${RUN_DIRS:-})"
