#!/bin/bash
#SBATCH --job-name=glp-huangreg
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Huang et al.'s OWN operating regime for relatedness site selection, which this repo has
# never run.
#
# Why this grid exists. `--mask-selection relatedness` (their Algorithm 1 lines 4-6) has a
# negative verdict here twice -- §13.7 (+0.171 vs random's +0.969) and §17.3 (37.9%
# degenerate vs random's 8.5%) -- and the 2026-10 grid cells agree: at 10x10% and 30x10%
# relatedness costs 22-32pp MORE composition damage than random at a matched budget, enough
# that 7 of its 8 (cell, alpha, arm) points fall outside the composition gate and it cannot
# be drawn on matched_efficacy at all.
#
# But every one of those measurements is far outside the regime the method was published
# in. Huang et al. §4.2.1 use R=8 rounds x T=4 sites for thermostability and R=4 x T=2 for
# solubility/GFP -- that is 32 and 8 mutated positions IN TOTAL. On a ~130-residue protein
# T=4 is ~3% per round, so our cheapest relatedness cell (10 rounds x 2.5%) is already
# ~3x their largest budget, and 30x10% is ~12x it. Their claim is about surgical
# mutagenesis; we tested it as a rewrite. A rule that ranks positions can only be expected
# to pay off while the budget is small enough that WHICH positions you pick still matters:
# at 96% coverage every rule picks everything.
#
# So this grid walks R x T around their setting, with the uniform-random control at the
# SAME absolute T (--n-mutations applies to every selection, by design), which is the
# comparison their paper does not report:
#
#        T sites:    2     4     8
#   R=4             .     .     .        <- R=4,T=2  IS their solubility/GFP setting
#   R=8             .     .     .        <- R=8,T=4  IS their thermostability setting
#   R=16            .     .     .
#
# Note what the diagonal gives for free: (R=8,T=4) and (R=16,T=2) and (R=4,T=8) are all 32
# total edits, so the grid contains a constant-budget diagonal that separates "how many
# residues move" from "how many passes move them" at THEIR budget, the same question
# submit_mask_windows.sh asks at ours.
#
# Everything else is held at the anchor cells' settings so each cell is paired with the
# existing grid: same contrast and held-out starts, alphas 0,1,5, T=1.0, t_start 0.7, 20
# starts per direction, masking WITH replacement. With replacement is the faithful choice
# here and not an oversight: Algorithm 1 has no without-replacement clause (that sentence
# is §4.1.1's, about the random masking of the GENERATION task), and it re-scores every
# token from scratch each round, so a position still opposed to the property is selected
# again. Passing --mask-without-replacement would be a deviation from the method, not a
# correction to it.
#
# Provenance caveat: run_steering records mask_fraction 0.10 (the B default) for these
# cells even though the budget comes from --n-mutations; k = n_mutations when it is set
# (run_steering.py:708), so the recorded fraction is inert. Read n_mutations, not
# mask_fraction, for anything in this grid.
#
# Cost: ~0.4 min per round per cell plus ~2 min model load. One selection's 9 cells is
# (4+8+16)x3 = 84 round-units ~= 35 min + 18 min load ~= 55 min, inside the 2h cap. The two
# selections do NOT fit together -- submit one job per selection:
#   sbatch scripts/launchers/submit_huang_regime.sh                          # relatedness
#   GLP_SELECTION=random sbatch scripts/launchers/submit_huang_regime.sh     # the control
#   SMOKE=1 sbatch scripts/launchers/submit_huang_regime.sh
#   GLP_CELLS="8:4" sbatch scripts/launchers/submit_huang_regime.sh          # their cell only
#
# Afterwards every cell needs the fold stage before it enters any pLDDT panel:
#   scripts/launchers/drain_fold_queue.sh <the dirs printed at the end>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh
source scripts/launchers/_cell_tag.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
# The two defaults above are ONE pair -- the 8M host with the 500M-activation prior -- and
# they default independently, so overriding only the config silently keeps the 500M
# checkpoint. That is not hypothetical: chain_dose_8m1b.sh pointed GLP_STEER_CONFIG at the
# 1B config, left GLP_TRAINED_RUN unset, and wrote three cells into
# runs/esm8m_1b_stream_d24_steer that are byte-identical to the 500M ones (same sequences,
# same diffusion_loss). Nothing downstream could tell: the leaf said 8m1b, the config said
# 8m1b, and only the checkpoint said otherwise. State both or neither.
if [ -n "${GLP_STEER_CONFIG:-}" ] && [ -z "${GLP_TRAINED_RUN:-}" ]; then
  echo "GLP_STEER_CONFIG was set ($CONFIG) but GLP_TRAINED_RUN was not, so the GLP" >&2
  echo "checkpoint would default to $TRAINED -- a prior that may belong to another" >&2
  echo "config. Pass GLP_TRAINED_RUN explicitly (or unset GLP_STEER_CONFIG to run the" >&2
  echo "8M/500M default pair)." >&2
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
# That default is the 8M store (layer 4 only). Under GLP_STEER_CONFIG pointed at another
# host it is the WRONG store, and run_steering.py only discovers it once it reaches the
# diagnostic: on 2026-12-03 the 650M dose cells were launched through a worklist whose
# leading GLP_EVAL_DIR_STEER=... was dropped, ran up the model, and died on
# uniref50_100m/.../shard_4/activations_layer18.npy -- a file that cannot exist, because
# that store holds layer 4. Check the config's OWN layer against the store here instead.
EVAL_LAYER="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['data']['layer'])")"
if ! compgen -G "$EVAL_DIR/shard_*/activations_layer${EVAL_LAYER}.npy" >/dev/null; then
  echo "eval dir $EVAL_DIR holds no shard_*/activations_layer${EVAL_LAYER}.npy, but" >&2
  echo "$CONFIG asks for layer $EVAL_LAYER. Set GLP_EVAL_DIR_STEER to this host's store" >&2
  echo "(the 650M one is \$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed)." >&2
  exit 2
fi

# Where run_steering.py will actually put the cells, read off the config instead of
# hardcoded: with GLP_STEER_CONFIG pointed at another model (e.g. the 650M steer clone)
# the fold list printed at the end named 8M paths that do not exist, which is exactly how
# the 2026-10-22 selection grid lost its folds (see the LEAF_PROP note below).
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'])")"

PROPERTY="${GLP_PROPERTY:-gravy}"
case "$PROPERTY" in
  gravy)       DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json" ;;
  charge)      DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_charge/charge_contrast.json" ;;
  instability) DEFAULT_CONTRAST="$GLP_RUNS_ROOT/steering_crg/steering_diffmean_instability/instability_contrast.json" ;;
  *) echo "unknown GLP_PROPERTY '$PROPERTY' (gravy|charge|instability)" >&2; exit 2 ;;
esac
CONTRAST="${GLP_CONTRAST:-$DEFAULT_CONTRAST}"

# run_steering.py builds the run-dir leaf as `steering_diffmean_<property-leaf>_<exp-name>`
# (run_steering.py:2148), so the prefix is NOT always `hydro`. Hardcoding it made every
# charge and instability cell report a run dir that does not exist: the 72 cells of the
# 2026-10-22 selection grid generated fine and were then skipped by the fold list, which
# checked the gravy-shaped path and found nothing (chain_logs/selgrid_20261022_175905.log).
case "$PROPERTY" in
  gravy) LEAF_PROP="hydro" ;;
  *)     LEAF_PROP="$PROPERTY" ;;
esac

SELECTION="${GLP_SELECTION:-relatedness}"
# Appended to every cell name. Needed whenever the grid is re-run on a DIFFERENT model:
# the cell leaf is `steering_diffmean_<prop>_hre_<rule>_<prop>_r<R>_t<T>_n<N>`, and
# RunLogger redirects metrics/figures to $GLP_RUNS_ROOT/<leaf>/ keyed on the leaf alone,
# so a 650M re-run of the 8M grid would overwrite the 8M cells' metrics and figures while
# its own CSV (under the config's output_dir) looked fine. Empty for the 8M grid, which
# other runs already pair against by name.
NAME_TAG="${GLP_NAME_TAG:-}"
ALPHAS="${GLP_ALPHAS:-0,1,5}"
NSEQ="${GLP_NSEQ:-20}"

# "rounds:sites" pairs -- T is an absolute count of positions, not a fraction.
DEFAULT_CELLS="4:2 4:4 4:8 8:2 8:4 8:8 16:2 16:4 16:8"
CELLS="${GLP_CELLS:-$DEFAULT_CELLS}"

if [ "${SMOKE:-0}" = "1" ]; then
  NSEQ=2; CELLS="4:4"; ALPHAS="0,5"
  echo "=== SMOKE MODE: $NSEQ starts/direction, cells $CELLS, alphas $ALPHAS"
fi

# The composite's lambda MUST reach the run name. RunLogger keys on the directory leaf
# alone, so without this a lambda sweep would write every point of the sweep over the
# previous one -- the same clobbering failure the unique-name rule and the _norep tag
# exist to prevent. Read off the passthrough args so the tag cannot go missing when the
# flag is given. Lambda 1.0 is left untagged: it is the default and tagging it would
# rename a cell that other runs already pair against.
LAM_TAG=""
CORR_TAG=""
_prev=""
for _arg in "$@"; do
  if [ "$_prev" = "--selection-lambda" ] && [ "$_arg" != "1.0" ] && [ "$_arg" != "1" ]; then
    LAM_TAG="_lam$(echo "$_arg" | tr -d '.')"
  fi
  # Same rule for `gain`'s nu, and for the same reason: nu=0 and nu=0.25 are two cells of
  # one sweep, and without the tag the second would overwrite the first's metrics and
  # figures. nu=0 is left untagged because it is the default and the pure-gain reference
  # the blended cells are compared against.
  if [ "$_prev" = "--selection-nu" ] && [ "$_arg" != "0.0" ] && [ "$_arg" != "0" ]; then
    LAM_TAG="${LAM_TAG}_nu$(echo "$_arg" | tr -d '.')"
  fi
  # And for GPS-2's pool size, same rule again: m=0.25 and m=0.5 are two points of one
  # sweep and an untagged second point would overwrite the first's metrics and figures.
  # m=1.0 is left untagged because it reproduces pure gain, which is the cell the blended
  # ones are compared against and which already exists under the plain name.
  if [ "$_prev" = "--mask-prescreen" ] && [ "$_arg" != "1.0" ] && [ "$_arg" != "1" ]; then
    LAM_TAG="${LAM_TAG}_m$(echo "$_arg" | tr -d '.')"
  fi
  _prev="$_arg"
done
# §59's correct-selection tag comes from the shared helper, because submit_gps0_650m.sh has
# to reproduce this same leaf to print the fold paths.
LAM_TAG="${LAM_TAG}$(glp_corr_tag "$@")"
[ -n "$LAM_TAG" ] && echo "=== sweep point: cells tagged ${LAM_TAG}"

echo "=== Huang regime: selection=$SELECTION, property=$PROPERTY, $(echo "$CELLS" | wc -w) cells"
date

# `gain`'s nu sweeps INSIDE one job, unlike lambda, which was one submission per value.
# acc_debug runs one job at a time, so a two-value sweep submitted separately waits for the
# queue twice; and the values are only meaningful against each other (nu=0 is the
# pure-property reference that says whether the property nu gives up comes back as
# foldability), so a half-finished sweep answers nothing. Unset -> one pass with whatever
# --selection-nu "$@" carries, which is how every non-gain rule runs.
for NU in ${GLP_NU_GRID:-__none__}; do
 if [ "$NU" = "__none__" ]; then NU_ARGS=(); NU_TAG="$LAM_TAG"; else
   NU_ARGS=(--selection-nu "$NU")
   case "$NU" in 0|0.0) NU_TAG="$LAM_TAG" ;; *) NU_TAG="${LAM_TAG}_nu$(echo "$NU" | tr -d '.')" ;; esac
   echo; echo "######## nu=$NU"
 fi
 for CELL in $CELLS; do
  ROUNDS="${CELL%%:*}"
  SITES="${CELL##*:}"
  # Absolute count or percentage of L -- see _cell_tag.sh, which owns both forms.
  read -ra MASK_ARGS <<<"$(glp_mask_args "$SITES")"
  if [ "${SMOKE:-0}" = "1" ]; then TAG="smoke"; else TAG="r${ROUNDS}_$(glp_site_tag "$SITES")_n${NSEQ}"; fi
  NAME="hre_${SELECTION}_${PROPERTY}_${TAG}${NU_TAG}${NAME_TAG}"
  RUN_DIRS="${RUN_DIRS:-} ${OUT_DIR}/steering_diffmean_${LEAF_PROP}_${NAME}"
  echo
  echo "=== cell: R=$ROUNDS rounds x T=$SITES sites -> steering_diffmean_${LEAF_PROP}_$NAME"
  python scripts/run_steering.py \
    --config "$CONFIG" \
    --experiment B \
    --exp-name "$NAME" \
    --alphas "$ALPHAS" \
    --max-heldout "$NSEQ" \
    --property "$PROPERTY" \
    --directions up,down \
    --mask-selection "$SELECTION" \
    "${MASK_ARGS[@]}" \
    --n-rounds "$ROUNDS" \
    --temperature 1.0 \
    --t-start 0.7 \
    --contrast "$CONTRAST" \
    --eval-dir "$EVAL_DIR" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
    "${NU_ARGS[@]}" "$@"
 done
done

date
echo
echo "=== done. Fold these cells (paths as written, not rebuilt):"
for RUN_DIR in ${RUN_DIRS:-}; do
  echo "    $RUN_DIR"
done
echo "    scripts/launchers/drain_fold_queue.sh \$(echo${RUN_DIRS:-})"
