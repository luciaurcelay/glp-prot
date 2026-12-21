#!/bin/bash
#SBATCH --job-name=glp-fanout
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Run N independent units of work on the FOUR GPUs of one acc node, inside ONE allocation.
#
# WHY THIS EXISTS. `acc_debug` allows one job at a time (MaxSubmitPU=1) and caps it at 2h,
# so a campaign of k independent cells costs k serial allocations. Every launcher in this
# directory asks for `--gres=gpu:1` while being billed `cpu=80` -- the whole node's cores --
# so three of the node's four H100s sat idle in every one of those allocations. The one-job
# limit is a limit on JOBS, not on GPUs, and fanning out inside the allocation is the only
# speed-up available that does not touch the QOS. For the 16-cell 3-property dose grid it
# turns ~30h of serial allocations into ~8h.
#
# WHAT IT DOES NOT DO. This is task parallelism over INDEPENDENT units, one process per
# GPU -- not data parallelism. Nothing here shards a model. Use it only where the units
# write to DIFFERENT run dirs: two processes resuming the same cell's CSV would interleave
# appends and corrupt it.
#
# CONTRACT.
#   GLP_WORKLIST   file, one unit of work per line, each a complete command run through
#                  `bash -c`. Blank lines and lines starting with `#` are skipped. Each
#                  line carries its own environment (`FOO=bar bash scripts/...`), because
#                  lanes run concurrently and exported state would race.
#   GLP_LANES      how many to run at once; default = the number of allocated GPUs.
#   RESERVE_SEC    do not START a unit with less than this left on the clock (default
#                  1500). Nothing is lost by stopping early -- run_steering.py resumes from
#                  its CSV (:3350) and fold_steering_outputs.py from its sidecar -- but a
#                  unit killed mid-write wastes the rest of the allocation.
#
# Exits non-zero if any unit failed OR if any unit was never started, so a chain's
# run_stage retry resubmits and the survivors resume. Per-lane output goes to
# `glp-fanout-<jobid>.lane<i>.log`, because four concurrent writers to one stream is
# unreadable.
#
#   GLP_WORKLIST=/path/to/work.txt sbatch --export=ALL scripts/launchers/submit_fanout.sh
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

WORKLIST="${GLP_WORKLIST:?set GLP_WORKLIST to a file of one command per line}"
[ -s "$WORKLIST" ] || { echo "worklist $WORKLIST is missing or empty" >&2; exit 2; }
RESERVE_SEC="${RESERVE_SEC:-1500}"

# SLURM hands the allocated devices in CUDA_VISIBLE_DEVICES; read it rather than assuming
# 0-3, exactly as submit_bench_stream.sh does. Unset (an interactive node) -> one lane.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  GPUS=(0)
fi
# More lanes than GPUs is allowed and lanes wrap round (`gpu = GPUS[lane % n]`), because
# steering generation is LATENCY-bound -- batch 1, one sequence at a time, ten rounds -- so
# a single process leaves an H100 mostly idle and two can overlap on one card. It is opt-in
# via GLP_LANES because it is not free: two 650M processes on one GPU share its memory, and
# folding (ESMFold2) is the opposite shape and should stay at one per card. MEASURE before
# trusting it; the 8M estimate in the chain header was off by 2.4x from arithmetic alone.
LANES="${GLP_LANES:-${#GPUS[@]}}"

mapfile -t ALL < "$WORKLIST"
WORK=()
for line in "${ALL[@]}"; do
  case "$line" in ''|'#'*) continue ;; esac
  WORK+=("$line")
done
(( ${#WORK[@]} )) || { echo "no runnable lines in $WORKLIST" >&2; exit 2; }

# The deadline, so a lane can decide whether the next unit fits. SLURM's own limit is the
# truth; parse it rather than trusting the #SBATCH line, which a --time override replaces.
LIMIT_SEC=7200
if [ -n "${SLURM_JOB_ID:-}" ]; then
  _tl="$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | tr -d ' ')"
  if [ -n "$_tl" ]; then
    LIMIT_SEC="$(python3 - "$_tl" <<'PY'
import sys
t = sys.argv[1]
d, _, rest = t.partition("-")
if not rest: d, rest = "0", t
p = [int(x) for x in rest.split(":")]
while len(p) < 3: p.insert(0, 0)
print(int(d) * 86400 + p[0] * 3600 + p[1] * 60 + p[2])
PY
)"
  fi
fi
START=$SECONDS
DEADLINE=$((LIMIT_SEC - RESERVE_SEC))

echo "=== fanout: ${#WORK[@]} unit(s) over $LANES lane(s) on GPUs ${GPUS[*]}"
echo "=== wall limit ${LIMIT_SEC}s, reserve ${RESERVE_SEC}s, so units start until t+${DEADLINE}s"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
date

# Threads, or four processes each grabbing all 80 cores thrash. Integer division, floor 1.
export OMP_NUM_THREADS=$(( 80 / LANES )); (( OMP_NUM_THREADS < 1 )) && export OMP_NUM_THREADS=1
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

STATUS_DIR="$(mktemp -d)"
trap 'rm -rf "$STATUS_DIR"' EXIT

# Round-robin lanes rather than a work-stealing pool: the units of a dose grid are within
# ~2x of each other in cost, so the simple split loses little, and a pool needs shared
# mutable state across subshells to be correct.
for (( lane = 0; lane < LANES; lane++ )); do
  (
    gpu="${GPUS[$(( lane % ${#GPUS[@]} ))]}"
    rc=0
    for (( i = lane; i < ${#WORK[@]}; i += LANES )); do
      left=$(( DEADLINE - (SECONDS - START) ))
      if (( left <= 0 )); then
        echo "[lane $lane] SKIPPING unit $i: ${left}s left before the reserve"
        echo "unstarted" >> "$STATUS_DIR/lane$lane"
        continue
      fi
      echo "[lane $lane gpu $gpu] === unit $i (t+$((SECONDS - START))s, ${left}s to spare): ${WORK[$i]}"
      if CUDA_VISIBLE_DEVICES="$gpu" bash -c "${WORK[$i]}"; then
        echo "[lane $lane] unit $i OK"
      else
        rc=$?
        echo "[lane $lane] unit $i FAILED (rc=$rc)"
        echo "failed:$i" >> "$STATUS_DIR/lane$lane"
      fi
    done
    exit "$rc"
  ) > "glp-fanout-${SLURM_JOB_ID:-local}.lane${lane}.log" 2>&1 &
done
wait

echo
date
echo "=== per-lane tails"
for (( lane = 0; lane < LANES; lane++ )); do
  echo "---- lane $lane"
  tail -n 5 "glp-fanout-${SLURM_JOB_ID:-local}.lane${lane}.log" 2>/dev/null
done

if ls "$STATUS_DIR"/lane* >/dev/null 2>&1; then
  echo "=== NOT CLEAN:"; cat "$STATUS_DIR"/lane*
  echo "=== resubmit to resume (run_steering.py and fold_steering_outputs.py both do)"
  exit 1
fi
echo "=== all ${#WORK[@]} unit(s) completed"
