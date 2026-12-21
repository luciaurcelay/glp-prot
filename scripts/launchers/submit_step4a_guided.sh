#!/bin/bash
#SBATCH --job-name=glp-step4a-guided
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Step 4A (docs/PLAN_steps_3_4.md): in-sampler guidance instead of clamp-then-repair.
#
# The clamp arm pushes the activation off the manifold in one jump and leaves SDEdit to
# repair it. Here the push enters at every Euler step of the reverse integration
# (`--steer-mode guided` -> glp_guide -> sample_on_manifold_guided), so no intermediate
# state is ever an out-of-distribution point something has to undo. Hypothesis: spreading
# the push costs less off-manifoldness at the same effect.
#
# THE CONTROL IS eta=0 INSIDE THE SAME OPERATOR, not the un-noised activation: SDEdit still
# runs, so eta=0 is plain SDEdit on an unedited activation -- which is also exactly what the
# clamp arm's corrected alpha=0 is. The two experiments share one control, which is what
# makes their `steering_attributable` numbers comparable. Settled in the plan before this
# script existed; do not quietly redefine it here.
#
# The naive arm is NOT run (--arms corrected): in guided mode the push is inside the
# integration, so with correction off nothing steers and every eta is the same unsteered
# decode. It would double the job for a constant.
#
# eta is NOT alpha. The guidance step is direction-normalized, so ||v|| never enters and eta
# is a fraction of the state's norm per unit time -- already property-independent, which is
# why --alpha-mode is rejected rather than ignored in this mode.
#
# Cost note: guided mode runs a backward pass per Euler step per round (30 rounds x 20
# steps), so it is ~3x the clamp arm per generation. Size pilots accordingly.
#
# Submit from the repo root:
#   PILOT=1 sbatch scripts/launchers/submit_step4a_guided.sh   # wide eta sweep, 3 starts/dir
#   GLP_ETAS=... sbatch scripts/launchers/submit_step4a_guided.sh
#
# PILOT exists to pick the 3 etas for the real run. Read DIVERGENCE only from it and pick
# etas that BRACKET the clamp arm's divergence -- the plan's comparison is at matched
# divergence, not matched eta, so a grid that never reaches the clamp arm's effect cannot
# answer the question however many points it has.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
# The canonical GRAVY contrast -- same vector and same held-out starts as SS28 and the
# canonical clamp run, so the comparison arm is already on disk and is not regenerated.
CONTRAST="${GLP_CONTRAST:-$GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"
EVAL_DIR="${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}"

ETAS="${GLP_ETAS:-0,5,20}"
NSEQ="${GLP_NSEQ:-20}"
ROUNDS="${GLP_ROUNDS:-30}"
TAG="${GLP_TAG:-n${NSEQ}}"

if [ "${PILOT:-0}" = "1" ]; then
  NSEQ=3
  ETAS="${GLP_ETAS:-0,1,5,20,50}"
  TAG="${GLP_TAG:-pilot}"
  echo "=== PILOT: eta sweep $ETAS at $NSEQ starts/direction, divergence only"
fi

NAME="4a_guided_gravy_${TAG}"

echo
echo "=== step 4A: guided integration, etas $ETAS, $NSEQ starts/direction, $ROUNDS rounds"
python scripts/run_steering.py \
  --config "$CONFIG" \
  --experiment B \
  --exp-name "$NAME" \
  --steer-mode guided \
  --arms corrected \
  --alphas "$ETAS" \
  --max-heldout "$NSEQ" \
  --property gravy \
  --directions up,down \
  --mask-selection random \
  --mask-fraction 0.10 \
  --n-rounds "$ROUNDS" \
  --temperature 1.0 \
  --t-start 0.7 \
  --contrast "$CONTRAST" \
  --eval-dir "$EVAL_DIR" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  "$@"

# Resolve by CONTENT, not by name: RunLogger's redirect leaves an empty directory of the
# same name at the runs root while the generations land one level deeper (the trap
# submit_fold_step3a.sh and submit_step3b_when.sh both document).
RUN_DIR="$(find "$GLP_RUNS_ROOT" -maxdepth 3 -type d -name "*${NAME}" \
             -exec sh -c 'ls "$1"/expB_*.csv >/dev/null 2>&1' _ {} \; -print 2>/dev/null | head -1)"
echo
if [ -z "$RUN_DIR" ]; then
  echo "!!! no expB_*.csv found for $NAME" >&2
  exit 1
fi
CSV="$(ls "$RUN_DIR"/expB_*.csv | head -1)"
echo "=== wrote: $CSV"

python - <<EOF
import csv, collections, statistics
rows = list(csv.DictReader(open("$CSV")))
by = collections.defaultdict(list)
loss = collections.defaultdict(list)
for r in rows:
    k = (float(r["alpha"]), r["direction"])
    by[k].append(float(r["delta_prop"]))
    if r.get("diffusion_loss") not in (None, ""):
        loss[float(r["alpha"])].append(float(r["diffusion_loss"]))
print(f"[step4a] {len(rows)} generations")
print(f"{'eta':>8} {'d_up':>9} {'d_down':>9} {'divergence':>11} {'diff_loss':>10}  n/dir")
for eta in sorted({k[0] for k in by}):
    u, d = by.get((eta, "up"), []), by.get((eta, "down"), [])
    if not u or not d:
        continue
    mu, md = statistics.mean(u), statistics.mean(d)
    dl = statistics.mean(loss[eta]) if loss.get(eta) else float("nan")
    print(f"{eta:>8g} {mu:>9.3f} {md:>9.3f} {mu - md:>11.3f} {dl:>10.4f}  {len(u)}/{len(d)}")
print()
print("[step4a] RAW divergence of delta_prop -- NOT differenced against the eta=0 arm.")
print("         The attributable number is in summary.json; this table exists only to")
print("         pick the eta grid. diffusion_loss is an operator diagnostic, paired")
print("         within-eta only -- never an absolute quality metric (SS19.3).")
EOF

if [ "${PILOT:-0}" = "1" ]; then
  echo
  echo "=== PILOT done. Pick 3 etas that BRACKET the clamp arm's divergence, then:"
  echo "    GLP_ETAS=0,<lo>,<hi> sbatch scripts/launchers/submit_step4a_guided.sh"
  echo "    Do not read %degenerate or pTM off 3 starts/direction."
  exit 0
fi

echo
echo "=== generated. Next:"
echo "    GLP_FOLD_ARMS=\"4a_guided\" sbatch scripts/launchers/submit_fold_step3a.sh $TAG gravy"
echo "    then compare against the clamp arm AT MATCHED DIVERGENCE (not matched eta)"
