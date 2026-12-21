#!/bin/bash
# The 16-cell 3-property dose grid: FIVE acc_debug allocations, four GPUs each.
#
# Third version of this campaign, and the two earlier ones are why it looks like this:
#
#  - `chain_dose_3prop.sh` ran 18 one-GPU allocations serially under acc_debug: correct,
#    ~30h, and three of every node's four H100s idle (every launcher asks `--gres=gpu:1`
#    while being billed `cpu=80`, the node's whole core count).
#  - `launch_dose_3prop.sh` fixed both by fanning out over the 4 GPUs AND going to
#    `acc_bsccs`, which has no MaxJobsPU, so all seven jobs could run at once. Submitted
#    2026-12-03 13:58; after 55 minutes not one had started and SLURM would not even give
#    a start estimate. acc_bsccs's priority is 100 against acc_debug's 10000, and asking
#    `gpu:4` is asking for a whole node. Cancelled.
#
# So: keep the fan-out, drop the QOS change. acc_debug starts in seconds and allows one
# job at a time, which is why this needs a polling driver again -- but five jobs, not 18.
#
# MEASURED, not estimated. The arithmetic in the first version was off by 2.4x. Job
# 49673593 did 8M/charge, four cells, 2240 rows, on ONE GPU in **17 minutes**. So 8M is
# nearly free and the whole cost is 650M, whose recorded rate is ~45 min per 240 rows at
# r10 => ~105 min for a 560-row cell. Four of those in parallel is one allocation near the
# 2h cap, which is the tightest thing here; run_stage retries once and everything resumes
# (run_steering.py:3350 from its CSV, fold_steering_outputs.py from its sidecar).
#
#   stage                       cells  lanes  expected
#   1  gen 8M instability         4      4     ~17 min   (8M charge: DONE, job 49673593)
#   2  gen 650M charge            4      4     ~2h
#   3  gen 650M instability       4      4     ~2h
#   4  fold 8M (both properties)  8      4     ~100 min  (2 waves of ~50 min)
#   5  fold 650M (both)           8      4     ~100 min
#
# ~7h, against the first version's ~30h.
#
# Folding stays at ONE process per GPU. ESMFold2 is the opposite shape to steering
# generation -- memory-hungry and compute-bound rather than latency-bound -- so the
# oversubscription GLP_LANES allows is not for it.
#
#   nohup setsid bash chain_logs/chain_dose_3prop_fanout.sh > chain_logs/dose3fan_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

WL=chain_logs/worklists
[ -s "$WL/gen_8m_instability.txt" ] || { echo "no worklists -- run launch_dose_3prop.sh's build first" >&2; exit 1; }
cat "$WL/fold_650m_charge.txt" "$WL/fold_650m_instability.txt" > "$WL/fold_650m.txt"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.df.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.df.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.df.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up" >&2; rm -f /tmp/sb.df.$$; return 1; fi
    sleep 120
  done
}

wait_for() {
  local jid="$1" st
  while squeue -j "$jid" -h -o %i 2>/dev/null | grep -q .; do sleep 60; done
  st="$(sacct -j "$jid" -n -X -o State 2>/dev/null | head -n1 | tr -d ' ')"
  log "job $jid finished: ${st:-unknown}"
  [ "$st" = "COMPLETED" ]
}

# Two allocations per stage at most. A fanout job exits non-zero if ANY unit failed or was
# never started, so the retry is the normal path for a stage that brushes the 2h cap, not
# an error path -- the second allocation only finishes the remainder.
stage() {   # stage <label> <worklist> [<extra sbatch args>...]
  local label="$1" wl="$2"; shift 2
  local jid attempt n
  n=$(grep -cvE '^\s*(#|$)' "$wl")
  for attempt in 1 2; do
    log "################ $label: $n cells from $wl (attempt $attempt)"
    jid="$(GLP_WORKLIST="$PWD/$wl" submit --export=ALL --job-name="glp-$label" \
            --time=02:00:00 "$@" scripts/launchers/submit_fanout.sh)" \
      || { log "FAILED to submit $label"; return 1; }
    log "$label -> job $jid"
    if wait_for "$jid"; then return 0; fi
    log "WARNING: $label not clean on attempt $attempt; resubmitting to resume"
  done
  log "WARNING: $label still not clean after two allocations (continuing)"
}

log "start. 8M/charge is already complete (job 49673593, 4 cells x 560 rows, 17 min)."
stage gen-8m-inst   "$WL/gen_8m_instability.txt"
stage gen-650m-chg  "$WL/gen_650m_charge.txt"
stage gen-650m-ins  "$WL/gen_650m_instability.txt"
stage fold-8m       "$WL/fold_8m.txt"
stage fold-650m     "$WL/fold_650m.txt"

log "################ inventory (want rows=560, folded=560)"
bash chain_logs/inventory_dose_3prop.sh
log "ALL DONE. Then the 2x3 figure, which needs plot_so3_matched_budget.py to grow a"
log "--property/--grid axis: it reaches gravy through plot_matched_property's module state."
