#!/bin/bash
#SBATCH --job-name=glp-step3b-when
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Step 3B (docs/PLAN_steps_3_4.md): does the PRIOR know WHEN to stop?
#
# Adds a per-sequence stopping criterion; the algorithm is otherwise untouched. Three arms:
#
#   glp_adaptive  stop once the GLP's sequence-level diffusion loss has failed to improve
#                 on its running minimum for --stop-patience rounds
#   random_stop   stop at a PERMUTATION of the adaptive arm's own realized stop rounds --
#                 same multiset, same mean, reassigned across sequences within each
#                 (direction, corrected, alpha) cell
#   fixed30       the current behaviour. NOT re-run: SS28's `random` arm at tag n20 already
#                 is 30 fixed rounds of random masking on this contrast, these starts, this
#                 alpha grid, so the analyzer reads it from disk.
#
# Why random_stop is the experiment and not a formality: SS13 finding 5 measured that the
# decoding loop itself is what costs foldability, so ANY arm that spends fewer rounds gains
# -- an adaptive arm beating fixed30 would prove only that 30 rounds were too many. Holding
# the budget's whole distribution fixed and varying only WHICH sequence gets which budget is
# the only version of this question the prior can actually fail.
#
# Hence the order inside one job: adaptive first, then build_stop_round_control.py on the
# stop_rounds.json it just wrote, then the preset arm. Splitting that across submissions
# would mean three queue waits for one comparison.
#
# PILOT=1 runs the adaptive arm only, small, and writes stop_trace.csv. Its purpose is to
# check the criterion is not degenerate (firing at round 1 for everything, or never firing)
# BEFORE the real arms exist. Read it on the TRAJECTORIES and the stop-round spread only --
# pTM and divergence must not be looked at until the criterion is final, or the criterion
# becomes tuned on the outcome it is supposed to be tested against.
#
# Submit from the repo root:
#   PILOT=1 sbatch scripts/launchers/submit_step3b_when.sh    # criterion sanity, ~3 min
#   sbatch scripts/launchers/submit_step3b_when.sh            # both new arms

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
# The SS28/canonical GRAVY contrast: same vector, same held-out starts, so fixed30 can be
# read from the run already on disk instead of regenerated.
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"
EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"

ALPHAS="${GLP_ALPHAS:-0,1,5}"
NSEQ="${GLP_NSEQ:-20}"
ROUNDS="${GLP_ROUNDS:-30}"          # the CEILING the criterion stops short of, = fixed30
PATIENCE="${GLP_STOP_PATIENCE:-3}"
TAG="${GLP_TAG:-n${NSEQ}}"

if [ "${PILOT:-0}" = "1" ]; then
  NSEQ=3; ALPHAS="0,5"; TAG="${GLP_TAG:-pilot}"
  echo "=== PILOT: adaptive arm only, $NSEQ starts/direction, alphas $ALPHAS"
fi

ADAPTIVE_NAME="3b_glp_adaptive_gravy_${TAG}"
PRESET_NAME="3b_random_stop_gravy_${TAG}"

echo
echo "=== step 3B arm 1/2: glp_adaptive (patience $PATIENCE, ceiling $ROUNDS rounds)"
python scripts/run_steering.py \
  --config "$CONFIG" \
  --experiment B \
  --exp-name "$ADAPTIVE_NAME" \
  --alphas "$ALPHAS" \
  --max-heldout "$NSEQ" \
  --property gravy \
  --directions up,down \
  --mask-selection random \
  --mask-fraction 0.10 \
  --n-rounds "$ROUNDS" \
  --temperature 1.0 \
  --t-start 0.7 \
  --stop-criterion glp_patience \
  --stop-patience "$PATIENCE" \
  --stop-n-repeats "${GLP_STOP_N_REPEATS:-16}" \
  --stop-trace \
  --contrast "$CONTRAST" \
  --eval-dir "$EVAL_DIR" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  "$@"

# Resolve the adaptive run dir by CONTENT: RunLogger's redirect leaves an empty directory
# of the same name at the runs root while the generations land one level deeper, and
# building the control from the decoy would produce an empty assignment (same trap
# submit_fold_step3a.sh documents).
ADAPTIVE_DIR="$(find "$GLP_RUNS_ROOT" -maxdepth 3 -type d -name "*${ADAPTIVE_NAME}" \
                 -exec sh -c 'ls "$1"/stop_rounds.json >/dev/null 2>&1' _ {} \; -print 2>/dev/null | head -1)"
if [ -z "$ADAPTIVE_DIR" ]; then
  echo "!!! no stop_rounds.json for $ADAPTIVE_NAME -- cannot build the matched control" >&2
  exit 1
fi
echo
echo "=== adaptive arm wrote: $ADAPTIVE_DIR/stop_rounds.json"
python - <<EOF
import json
d = json.load(open("$ADAPTIVE_DIR/stop_rounds.json"))
print(f"[step3b] mean stop round {d['mean_stop_round']:.2f} / {d['n_rounds_requested']}, "
      f"{d['n_hit_ceiling']} of {len(d['stop_rounds'])} hit the ceiling")
EOF

if [ "${PILOT:-0}" = "1" ]; then
  echo
  echo "=== PILOT done. Inspect the criterion BEFORE running the real arms:"
  echo "    $ADAPTIVE_DIR/stop_trace.csv   (per-round GLP loss per sequence)"
  echo "    $ADAPTIVE_DIR/stop_rounds.json (realized stop rounds)"
  echo "    Degenerate if every stop round is 1+patience (fires immediately) or == $ROUNDS"
  echo "    (never fires). Do NOT look at pTM or divergence yet."
  exit 0
fi

CONTROL_JSON="$ADAPTIVE_DIR/stop_rounds_control.json"
echo
echo "=== building the matched control (permutation within each cell)"
python scripts/build_stop_round_control.py \
  --adaptive "$ADAPTIVE_DIR/stop_rounds.json" --out "$CONTROL_JSON" --seed "${GLP_SEED:-0}"

echo
echo "=== step 3B arm 2/2: random_stop (preset rounds from the permutation)"
python scripts/run_steering.py \
  --config "$CONFIG" \
  --experiment B \
  --exp-name "$PRESET_NAME" \
  --alphas "$ALPHAS" \
  --max-heldout "$NSEQ" \
  --property gravy \
  --directions up,down \
  --mask-selection random \
  --mask-fraction 0.10 \
  --n-rounds "$ROUNDS" \
  --temperature 1.0 \
  --t-start 0.7 \
  --stop-criterion preset \
  --stop-rounds-file "$CONTROL_JSON" \
  --contrast "$CONTRAST" \
  --eval-dir "$EVAL_DIR" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  "$@"

echo
echo "=== both arms generated. Next:"
echo "    GLP_FOLD_ARMS=\"3b_glp_adaptive 3b_random_stop\" sbatch scripts/launchers/submit_fold_step3a.sh $TAG gravy"
echo "    python scripts/analyze_step3b_when.py --tag $TAG"
