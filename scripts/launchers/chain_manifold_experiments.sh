#!/usr/bin/env bash
# Submit the whole on-manifold-steering programme as ONE sequential chain of acc_debug
# jobs, each under the QOS's 2h cap and each depending on the previous one's success.
#
# This is a DRIVER, not a job: run it on a login node. It only calls sbatch.
#
# Why a chain of 2h jobs instead of one job: acc_debug caps wall time at 2h and runs one
# job at a time, so "everything sequentially in debug" has to be expressed as
# --dependency=afterok. A failed stage stops everything after it, which is what you want
# here — stage 2 is a smoke test whose whole purpose is to fail before stages 3+ spend
# anything.
#
# WHAT THIS COSTS SCIENTIFICALLY, read before using the numbers:
#   These are PILOTS. The canonical Exp B run is 40 held-out starts per direction (1120
#   generations, ~5h on acc_bsccs). Nothing of that size fits a 2h slot, so every stage
#   below runs a reduced N -- roughly 15 starts per direction, and 5 for the best-of-N
#   stages where each generation costs N times as much. Expect wider intervals and do not
#   quote these against the canonical run's numbers as if they were the same experiment.
#   Promote whatever survives to acc_bsccs at full N before reporting it.
#
# Usage:
#   scripts/launchers/chain_manifold_experiments.sh --dry-run     # print, submit nothing
#   scripts/launchers/chain_manifold_experiments.sh               # submit the chain
#   scripts/launchers/chain_manifold_experiments.sh --from 3      # resume at stage 3
#   TAG=run2 scripts/launchers/chain_manifold_experiments.sh      # distinct run names
#
# Every steering stage needs a unique --exp-name (RunLogger keys metrics/figures on the
# out-dir leaf alone, so a reused name silently clobbers the previous run's metrics and
# figures). TAG is appended to every name here for exactly that reason.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Sourced for the module stack + venv, so the driver can ask Python for the run name and
# each property's out-dir leaf instead of guessing them. Guessing was wrong: the leaf for
# `thermostability` is `thermo`, not the property name, so a hand-built fold path pointed
# at a directory that would never exist.
# stdout goes to stderr: env_mn5.sh prints a banner, and `--count` must emit ONLY the
# stage count. It did not, and chain_step.sh's arithmetic got the banner plus the number
# ("syntax error: operand expected"), so stage 1 failed after its work had succeeded.
source scripts/launchers/env_mn5.sh >&2

CONFIG="${CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TAG="${TAG:-mf1}"
MODE="start"       # start | dry-run | count | exec
EXEC_STEP=""
FROM=0

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) MODE="dry-run"; shift ;;
    --count)   MODE="count"; shift ;;
    --exec)    MODE="exec"; EXEC_STEP="$2"; shift 2 ;;
    --from)    FROM="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# The reduced scales (see the warning above). Passed via --max-heldout, NOT
# --n-sequences: Exp B ignores --n-sequences and uses every held-out start, which is why
# the n=2 smoke test silently ran the full 40x2 design (job 47299922).
N_PROP=15          # held-out starts per direction for the new-property runs
N_MECH=15          # ... for the mechanism arms on hydrophobicity
N_CAND=5           # ... for best-of-N, which costs N_BEST times as much per start
N_BEST=4           # candidates per (init, alpha, arm)
N_SELECT=8         # per-round selection re-embeds every round, so it is ~4x a plain run

# A grid shared by every property, which is the whole point of --alpha-mode relative
# (raw alpha is in units of 1/||v|| and the vectors have different norms, so a shared raw
# grid is a different perturbation per property). Five points, not eight, to fit 2h.
ALPHAS_REL="0,0.05,0.25,1,2"

RUN_NAME="$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['output_dir'].rstrip('/').split('/')[-1])")"

# The `_steering` config's output_dir is a directory of its OWN, holding no checkpoints:
# the GLP was trained under `uniref50_500m_4096_d24` (owned by crg562661, group-readable),
# and every Exp B run on this config has passed these three paths explicitly -- see the
# launch ledger. Omitting them is not a missing default, it is a crash:
# `FileNotFoundError: .../uniref50_500m_4096_d24_steering/checkpoints/rep_statistics.pt`
# (job 47299885, stage 3). Note the asymmetry that hid it: `--mahalanobis` DOES resolve
# inside the steering dir, because that is where fit_mahalanobis.py wrote it.
TRAIN_RUN="${TRAIN_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
CKPT_ARGS=(--ckpt "$TRAIN_RUN/checkpoints/glp_final.pt"
           --scaler "$TRAIN_RUN/checkpoints/rep_statistics.pt"
           --eval-dir "$GLP_DATA_ROOT/uniref50_500m_4096/swissprot/processed")
for p in "$TRAIN_RUN/checkpoints/glp_final.pt" "$TRAIN_RUN/checkpoints/rep_statistics.pt"; do
  [ -r "$p" ] || { echo "cannot read $p — set TRAIN_RUN to the run that holds the trained GLP" >&2; exit 1; }
done

STAGE_DESC=()
STAGE_CMD=()

# submit <description> <script> [args...] -- declares a stage; nothing runs here.
# Stages are RUN INLINE by chain_step.sh (`--exec N`), not sbatched individually: under
# acc_debug's submit limit only one job can exist at a time, so each stage's job queues
# the next one itself. Each stage script is executed with `bash`, i.e. in a child process,
# which matters for submit_fold.sh -- it does its own `module purge` for the Python 3.12
# ESMFold venv, and a child process keeps that out of the chain job's own environment.
submit() {
  local desc="$1"; shift
  STAGE_DESC+=("$desc")
  STAGE_CMD+=("$(printf '%q ' "$@")")
}

# --- Stage 0-2: prerequisites and the smoke test -------------------------------------
submit "fit the Mahalanobis reference (mahalanobis.pt)" \
  scripts/launchers/submit_fit_mahalanobis.sh "$CONFIG"

# The pool is property-independent, so one build produces the contrasts for ALL five
# properties; the three that already exist are skipped unless --restart-contrast.
# CHECK ITS length-gap WARNING in the log: if it fires, the vector partly encodes length
# and the build must be repeated with --match-length --restart.
submit "build the thermostability + solubility contrasts (scans UniRef50)" \
  scripts/launchers/submit_contrast.sh all "$CONFIG"

# MEASURED 2026-10-14, job 47295595: thermostability's two contrast sets differed in
# length by +0.37 pool SD and the build's own warning fired, so its diff-of-means vector
# partly encodes LENGTH rather than the property. Rebuilt length-matched here, before
# anything consumes it. Targeted at the ONE property on purpose: --restart is global, and
# a bare `--property all --restart` would also rebuild gravy/charge/instability with this
# invocation's flags, silently replacing the vectors the published runs were built from.
# Solubility came out at +0.20 SD (no warning) and is left as built, which also keeps it
# procedurally identical to the existing three (their gaps were +0.13/-0.03/-0.13).
submit "rebuild the thermostability contrast length-matched (+0.37 SD gap fired)" \
  scripts/launchers/submit_contrast.sh thermostability "$CONFIG" --match-length --restart

# Smoke: two sequences, every new flag at once. Not a result -- it exists to crash here
# rather than in stage 3, because none of these operators has ever run on a GPU.
submit "SMOKE: all new flags, n=2 (expected to produce nothing usable)" \
  scripts/launchers/submit_steering.sh B "smoke_${TAG}" "$CONFIG" "0,1" "" --max-heldout 2 \
  --property gravy --mahalanobis --mahalanobis-tau p95 \
  --mahalanobis-filter-tau p99 --select-by glp --n-candidates 2 \
  --candidate-select-by glp "${CKPT_ARGS[@]}" --no-fold

# --- Stage 3-6: the two new properties (the actual deliverable) ----------------------
for prop in thermostability solubility; do
  submit "Exp B on $prop (n=$N_PROP/direction, relative alphas)" \
    scripts/launchers/submit_steering.sh B "${prop}_${TAG}" "$CONFIG" "$ALPHAS_REL" "" --max-heldout "$N_PROP" \
    --property "$prop" --alpha-mode relative --mahalanobis \
    --mahalanobis-filter-tau p99 "${CKPT_ARGS[@]}" --no-fold
done
for prop in thermostability solubility; do
  leaf="$(python -c "from glp_plm.eval.steering_properties import PROPERTIES; print(PROPERTIES['$prop'].leaf)")"
  # submit_fold.sh's own #SBATCH header (acc_ehpc) is irrelevant here: the stage runs
  # inline inside this chain job's acc_debug allocation, so the whole chain really is one
  # QOS and one job at a time.
  submit "fold the $prop run" \
    scripts/launchers/submit_fold.sh \
    "runs/${RUN_NAME}/steering_diffmean_${leaf}_${prop}_${TAG}"
done

# --- Stage 7-10: the mechanism arms, on hydrophobicity -------------------------------
# Hydrophobicity because it is the only property with a canonical full-scale run to
# difference against. One arm per job: two levers in one run cannot be attributed.
submit "hydro + Mahalanobis trust region (tau=p95)" \
  scripts/launchers/submit_steering.sh B "hydro_trust_${TAG}" "$CONFIG" "$ALPHAS_REL" "" --max-heldout "$N_MECH" \
  --property gravy --alpha-mode relative --mahalanobis --mahalanobis-tau p95 \
  --mahalanobis-filter-tau p99 "${CKPT_ARGS[@]}" --no-fold

# guided mode takes its own grid: alpha IS the guidance scale there, and --alpha-mode is
# rejected (the guidance step is direction-normalized, so ||v|| never enters).
submit "hydro + guided steering, NO correction stage" \
  scripts/launchers/submit_steering.sh B "hydro_guided_${TAG}" "$CONFIG" "0,1,5,20,40" "" --max-heldout "$N_MECH" \
  --property gravy --steer-mode guided --mahalanobis \
  --mahalanobis-filter-tau p99 "${CKPT_ARGS[@]}" --no-fold

for sel in glp random; do
  submit "hydro + per-round selection by $sel" \
    scripts/launchers/submit_steering.sh B "hydro_sel_${sel}_${TAG}" "$CONFIG" "$ALPHAS_REL" "" --max-heldout "$N_SELECT" \
    --property gravy --alpha-mode relative --select-by "$sel" --mahalanobis \
    --mahalanobis-filter-tau p99 "${CKPT_ARGS[@]}" --no-fold
done

# --- Stage 11-13: best-of-N (the expensive one) --------------------------------------
# `random` is not optional: best-of-N improves things partly just by drawing N times, and
# without that arm a `glp` gain is not attributable to the prior.
for sel in glp mahalanobis random; do
  submit "hydro + best-of-$N_BEST by $sel (n=$N_CAND/direction)" \
    scripts/launchers/submit_steering.sh B "hydro_bo${N_BEST}_${sel}_${TAG}" "$CONFIG" "$ALPHAS_REL" "" --max-heldout "$N_CAND" \
    --property gravy --alpha-mode relative --n-candidates "$N_BEST" \
    --candidate-select-by "$sel" --mahalanobis \
    --mahalanobis-filter-tau p99 "${CKPT_ARGS[@]}" --no-fold
done

# --------------------------------------------------------------------------------------
#  Mode dispatch
# --------------------------------------------------------------------------------------
N_STAGES=${#STAGE_DESC[@]}

case "$MODE" in
  count)
    echo "$N_STAGES"
    exit 0
    ;;
  exec)
    if [ "$EXEC_STEP" -ge "$N_STAGES" ] || [ "$EXEC_STEP" -lt 0 ]; then
      echo "stage $EXEC_STEP out of range (0..$((N_STAGES - 1)))" >&2
      exit 2
    fi
    echo "[chain] stage $EXEC_STEP: ${STAGE_DESC[$EXEC_STEP]}"
    echo "[chain] + ${STAGE_CMD[$EXEC_STEP]}"
    eval "bash ${STAGE_CMD[$EXEC_STEP]}"
    exit $?
    ;;
  dry-run)
    echo "chain: config=$CONFIG tag=$TAG stages=$N_STAGES from=$FROM"
    echo
    for i in $(seq 0 $((N_STAGES - 1))); do
      [ "$i" -lt "$FROM" ] && { echo "  [skip $i] ${STAGE_DESC[$i]}"; continue; }
      echo "  [$i] ${STAGE_DESC[$i]}"
      echo "        bash ${STAGE_CMD[$i]}"
    done
    echo
    echo "(dry run: nothing submitted)"
    exit 0
    ;;
esac

# --- start the chain -------------------------------------------------------------------
# ONE job is submitted. It runs stage $FROM and, on success, queues stage $FROM+1 itself
# (chain_step.sh) -- acc_debug rejects a second SUBMITTED job, so the chain cannot be
# queued up front.
if squeue -u "$USER" -h -o "%j" | grep -q "glp-chain"; then
  echo "a glp-chain job is already queued or running — refusing to start a second chain," >&2
  echo "which would interleave two sequences of stages under a one-job-at-a-time QOS." >&2
  echo "Inspect with: squeue -u $USER" >&2
  exit 1
fi

jid="$(sbatch --parsable scripts/launchers/chain_step.sh "$FROM")"
jid="${jid%%;*}"
echo "chain: config=$CONFIG tag=$TAG stages=$N_STAGES"
echo "started at stage $FROM as job $jid; each stage queues the next on success."
echo
for i in $(seq "$FROM" $((N_STAGES - 1))); do
  echo "  [$i] ${STAGE_DESC[$i]}"
done
echo
echo "Watch:            squeue -u $USER"
echo "Stop the chain:   scancel -u $USER --name=glp-chain   (a cancelled stage queues nothing)"
echo "Resume at a step: sbatch scripts/launchers/chain_step.sh <N>"
echo
echo "After the chain lands:"
echo "  - stage 1's log: CHECK the contrast length-gap warning (rebuild with"
echo "    --match-length --restart if it fired, or the vector encodes length)"
echo "  - stage 0's log: the p99/p50 ratio says how crude d_M is on these activations"
echo "  - the 5x5 specificity matrix:  scripts/analyze_property_specificity.py"
echo "    --run-dirs <one run per property, comma-separated> --out-run-dir <dir>"
echo "  - these are PILOTS at reduced N; promote survivors to acc_bsccs at full N"
echo "    before reporting anything from them"
