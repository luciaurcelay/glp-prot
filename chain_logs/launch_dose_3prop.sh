#!/bin/bash
# The 16-cell 3-property dose grid, submitted as SEVEN jobs with SLURM dependencies.
#
# This replaces `chain_dose_3prop.sh`, which was correct but cost ~30h of wall clock: it
# ran 18 one-GPU allocations strictly serially under `acc_debug` (MaxJobsPU=1), with a
# polling driver on the login node. Two things were being left on the table:
#
#  1. **Three of four GPUs idle.** Every launcher here asks `--gres=gpu:1` while being
#     billed `cpu=80` -- the node's whole core count. `submit_fanout.sh` runs four
#     independent cells at once, one per H100, inside ONE allocation.
#  2. **The one-job limit is `acc_debug`'s, not the account's.** `acc_bsccs` has no
#     MaxJobsPU and a 2-day MaxWall. The recorded warning about it is against asking for a
#     FULL DAY of walltime, which wastes the allocation and queues forever; short jobs in
#     parallel are the opposite trade. Everything here asks 3h. The cost is priority 100
#     against acc_debug's 10000, so these wait longer to START.
#
# Together: ~30h -> ~4h, and no driver process -- SLURM sequences the stages via
# `--dependency`, so nothing has to stay alive on the login node.
#
#   gen 8M        8 cells / 4 lanes = 2 waves  ~25 min
#   gen 650M      4 cells / 4 lanes = 1 wave   ~105 min   (x2 jobs, in parallel)
#   fold          50 min a cell, same arithmetic          (3 jobs, in parallel)
#
# `afterany`, not `afterok`: generation and folding both RESUME (run_steering.py:3350 from
# its CSV, fold_steering_outputs.py from its sidecar), so a stage that hits the wall clock
# should still let its dependents run on what exists -- and the inventory at the end is
# what says whether a cell is short, not the job's exit code.
#
# THE 8M CHARGE CELLS ARE ALREADY IN FLIGHT as job $PRIOR_JOB (the serial chain's first
# stage, left running because its work counts). Nothing here writes those four cells until
# that job is gone: stage A2 depends on it and merely tops up whatever it did not reach.
# Two processes resuming one cell's CSV would interleave appends and corrupt it.
#
# Everything else -- 7 alphas, n=20, rule `random`, both arms, the four budgets, the
# contrasts -- is unchanged from chain_dose_3prop.sh; read that file's header for why.
#
#   bash chain_logs/launch_dose_3prop.sh [<job-id-holding-the-8M-charge-cells>]
set -euo pipefail
cd "$(dirname "$0")/.."

PRIOR_JOB="${1:-}"

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
NSEQ=20
ALPHAS="0,0.25,0.5,1,2,3,5"
FRACS="1 2.5 5 10"
QOS=acc_bsccs
TIME=03:00:00

CFG8=configs/esm8m_1b_stream_d24_steer.yaml
OUT8=runs/esm8m_1b_stream_d24_steer
CKPT8="$RUNS/esm8m_1b_stream_d24"
TAG8=_8m1b_prior1b

CFG650=configs/esm650m_1b_stream_d24_steer.yaml
OUT650=runs/esm650m_1b_stream_d24_steer
CKPT650="$RUNS/esm650m_1b_stream_d24"
TAG650=_650m1b

C650="$RUNS/esm650m_100m_4096_d24_steer"
contrast_for() {   # contrast_for <host8|host650> <property>
  case "$1:$2" in
    host8:charge)        echo "$RUNS/steering_crg/steering_diffmean_charge/charge_contrast.json" ;;
    host8:instability)   echo "$RUNS/steering_crg/steering_diffmean_instability/instability_contrast.json" ;;
    host650:charge)      echo "$C650/steering_diffmean_charge_650m_charge_bidir_n40/charge_contrast.json" ;;
    host650:instability) echo "$C650/steering_diffmean_instability_650m_instability_bidir_n40/instability_contrast.json" ;;
  esac
}

WL=chain_logs/worklists
mkdir -p "$WL"

# One line per cell. Each carries its OWN environment: lanes run concurrently inside the
# allocation, so exported state would race between them.
gen_lines() {   # gen_lines <host8|host650> <property> > worklist
  local host="$1" prop="$2" cfg ckpt tag f
  if [ "$host" = host8 ]; then cfg="$CFG8"; ckpt="$CKPT8"; tag="$TAG8"
  else                         cfg="$CFG650"; ckpt="$CKPT650"; tag="$TAG650"; fi
  for f in $FRACS; do
    echo "GLP_STEER_CONFIG=$cfg GLP_TRAINED_RUN=$ckpt GLP_PROPERTY=$prop" \
         "GLP_CONTRAST=$(contrast_for "$host" "$prop")" \
         "GLP_CELLS='10:${f}%' GLP_ALPHAS=$ALPHAS GLP_NSEQ=$NSEQ" \
         "GLP_NAME_TAG=$tag GLP_SELECTION=random" \
         "bash scripts/launchers/submit_huang_regime.sh"
  done
}

fold_lines() {   # fold_lines <out-dir> <property> <tag> > worklist
  local out="$1" prop="$2" tag="$3" f
  for f in $FRACS; do
    echo "bash scripts/launchers/submit_fold_many.sh $out/steering_diffmean_${prop}_hre_random_${prop}_r10_f${f}_n${NSEQ}${tag}"
  done
}

submit() {   # submit <label> <worklist> [<dependency>]
  local label="$1" wl="$2" dep="${3:-}" args=()
  args=(--parsable --export=ALL --qos="$QOS" --time="$TIME" --job-name="glp-$label")
  [ -n "$dep" ] && args+=(--dependency="afterany:${dep//,/:}")
  local jid
  jid="$(GLP_WORKLIST="$PWD/$wl" sbatch "${args[@]}" scripts/launchers/submit_fanout.sh)"
  echo "  $label -> job $jid  ($(grep -cvE '^\s*(#|$)' "$wl") cells${dep:+, after $dep})" >&2
  echo "$jid"
}

echo "=== building worklists"
gen_lines host8   instability > "$WL/gen_8m_instability.txt"
gen_lines host8   charge      > "$WL/gen_8m_charge.txt"
gen_lines host650 charge      > "$WL/gen_650m_charge.txt"
gen_lines host650 instability > "$WL/gen_650m_instability.txt"
{ fold_lines "$OUT8" charge "$TAG8"; fold_lines "$OUT8" instability "$TAG8"; } > "$WL/fold_8m.txt"
fold_lines "$OUT650" charge      "$TAG650" > "$WL/fold_650m_charge.txt"
fold_lines "$OUT650" instability "$TAG650" > "$WL/fold_650m_instability.txt"
wc -l "$WL"/*.txt

echo "=== submitting"
A1=$(submit gen-8m-inst  "$WL/gen_8m_instability.txt")
# Only after the serial chain's job lets go of these four cells.
A2=$(submit gen-8m-chg   "$WL/gen_8m_charge.txt" "$PRIOR_JOB")
B1=$(submit gen-650m-chg "$WL/gen_650m_charge.txt")
B2=$(submit gen-650m-ins "$WL/gen_650m_instability.txt")
submit fold-8m        "$WL/fold_8m.txt"              "$A1,$A2" >/dev/null
submit fold-650m-chg  "$WL/fold_650m_charge.txt"      "$B1"     >/dev/null
submit fold-650m-ins  "$WL/fold_650m_instability.txt" "$B2"     >/dev/null

echo
echo "=== queue"
squeue -u "$USER" -o "%.10i %.18j %.9T %.10M %.10L %R"
echo
echo "when it drains, inventory with (want rows=560, folded=560):"
echo "  bash chain_logs/inventory_dose_3prop.sh"
