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
#   scripts/cluster/chain_manifold_experiments.sh --dry-run     # print, submit nothing
#   scripts/cluster/chain_manifold_experiments.sh               # submit the chain
#   scripts/cluster/chain_manifold_experiments.sh --from 3      # resume at stage 3
#   TAG=run2 scripts/cluster/chain_manifold_experiments.sh      # distinct run names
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
source scripts/cluster/env_mn5.sh

CONFIG="${CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TAG="${TAG:-mf1}"
DRY_RUN=0
FROM=0

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --from) FROM="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# The reduced scales (see the warning above).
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

prev_jid=""
stage=0

# submit <description> <script> [args...]
submit() {
  local desc="$1"; shift
  local this=$stage
  stage=$((stage + 1))
  if [ "$this" -lt "$FROM" ]; then
    echo "  [skip $this] $desc"
    return 0
  fi
  local dep=()
  [ -n "$prev_jid" ] && dep=(--dependency="afterok:$prev_jid")
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "  [$this] $desc"
    echo "        sbatch ${dep[*]} $*"
    prev_jid="<stage-$this>"
    return 0
  fi
  local out
  out="$(sbatch --parsable "${dep[@]}" "$@")"
  prev_jid="${out%%;*}"
  echo "  [$this] $prev_jid  $desc"
}

echo "chain: config=$CONFIG tag=$TAG dry_run=$DRY_RUN from=$FROM"
echo

# --- Stage 0-2: prerequisites and the smoke test -------------------------------------
submit "fit the Mahalanobis reference (mahalanobis.pt)" \
  scripts/cluster/submit_fit_mahalanobis.sh "$CONFIG"

# The pool is property-independent, so one build produces the contrasts for ALL five
# properties; the three that already exist are skipped unless --restart-contrast.
# CHECK ITS length-gap WARNING in the log: if it fires, the vector partly encodes length
# and the build must be repeated with --match-length --restart.
submit "build the thermostability + solubility contrasts (scans UniRef50)" \
  scripts/cluster/submit_contrast.sh all "$CONFIG"

# Smoke: two sequences, every new flag at once. Not a result -- it exists to crash here
# rather than in stage 3, because none of these operators has ever run on a GPU.
submit "SMOKE: all new flags, n=2 (expected to produce nothing usable)" \
  scripts/cluster/submit_steering.sh B "smoke_${TAG}" "$CONFIG" "0,1" 2 \
  --property gravy --mahalanobis --mahalanobis-tau p95 \
  --mahalanobis-filter-tau p99 --select-by glp --n-candidates 2 \
  --candidate-select-by glp --no-fold

# --- Stage 3-6: the two new properties (the actual deliverable) ----------------------
for prop in thermostability solubility; do
  submit "Exp B on $prop (n=$N_PROP/direction, relative alphas)" \
    scripts/cluster/submit_steering.sh B "${prop}_${TAG}" "$CONFIG" "$ALPHAS_REL" "$N_PROP" \
    --property "$prop" --alpha-mode relative --mahalanobis \
    --mahalanobis-filter-tau p99 --no-fold
done
for prop in thermostability solubility; do
  leaf="$(python -c "from glp_plm.eval.steering_properties import PROPERTIES; print(PROPERTIES['$prop'].leaf)")"
  # submit_fold.sh defaults to acc_ehpc; forced to acc_debug so the whole chain really
  # is one QOS and one job at a time.
  submit "fold the $prop run" --qos=acc_debug \
    scripts/cluster/submit_fold.sh \
    "runs/${RUN_NAME}/steering_diffmean_${leaf}_${prop}_${TAG}"
done

# --- Stage 7-10: the mechanism arms, on hydrophobicity -------------------------------
# Hydrophobicity because it is the only property with a canonical full-scale run to
# difference against. One arm per job: two levers in one run cannot be attributed.
submit "hydro + Mahalanobis trust region (tau=p95)" \
  scripts/cluster/submit_steering.sh B "hydro_trust_${TAG}" "$CONFIG" "$ALPHAS_REL" "$N_MECH" \
  --property gravy --alpha-mode relative --mahalanobis --mahalanobis-tau p95 \
  --mahalanobis-filter-tau p99 --no-fold

# guided mode takes its own grid: alpha IS the guidance scale there, and --alpha-mode is
# rejected (the guidance step is direction-normalized, so ||v|| never enters).
submit "hydro + guided steering, NO correction stage" \
  scripts/cluster/submit_steering.sh B "hydro_guided_${TAG}" "$CONFIG" "0,1,5,20,40" "$N_MECH" \
  --property gravy --steer-mode guided --mahalanobis \
  --mahalanobis-filter-tau p99 --no-fold

for sel in glp random; do
  submit "hydro + per-round selection by $sel" \
    scripts/cluster/submit_steering.sh B "hydro_sel_${sel}_${TAG}" "$CONFIG" "$ALPHAS_REL" "$N_SELECT" \
    --property gravy --alpha-mode relative --select-by "$sel" --mahalanobis \
    --mahalanobis-filter-tau p99 --no-fold
done

# --- Stage 11-13: best-of-N (the expensive one) --------------------------------------
# `random` is not optional: best-of-N improves things partly just by drawing N times, and
# without that arm a `glp` gain is not attributable to the prior.
for sel in glp mahalanobis random; do
  submit "hydro + best-of-$N_BEST by $sel (n=$N_CAND/direction)" \
    scripts/cluster/submit_steering.sh B "hydro_bo${N_BEST}_${sel}_${TAG}" "$CONFIG" "$ALPHAS_REL" "$N_CAND" \
    --property gravy --alpha-mode relative --n-candidates "$N_BEST" \
    --candidate-select-by "$sel" --mahalanobis \
    --mahalanobis-filter-tau p99 --no-fold
done

echo
echo "stages submitted: $stage (last job: $prev_jid)"
echo
echo "Each stage runs only if the previous one succeeded. To watch:  squeue -u \$USER"
echo "To cancel the rest after a stage fails:  scancel -u \$USER --name=glp-steering"
echo
echo "After the chain lands:"
echo "  - stage 1's log: CHECK the contrast length-gap warning (rebuild with"
echo "    --match-length --restart if it fired, or the vector encodes length)"
echo "  - stage 0's log: the p99/p50 ratio says how crude d_M is on these activations"
echo "  - the 5x5 specificity matrix:  scripts/analyze_property_specificity.py"
echo "    --run-dirs <one run per property, comma-separated> --out-run-dir <dir>"
echo "  - these are PILOTS at reduced N; promote survivors to acc_bsccs at full N"
echo "    before reporting anything from them"
