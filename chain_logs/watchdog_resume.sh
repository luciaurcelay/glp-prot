#!/bin/bash
# Watchdog for chain_resume_20261208.sh, 2026-12-08.
#
# WHY. Twice now the work has not been lost to a failed job but to the DRIVER dying with
# the login session: chain_dose_3prop.sh was killed ~20:44 on 2026-12-07 one fold stage
# into its 650M row, and chain_norep_gravy_1b.sh died beside it in its wait loop. Ten
# hours of acc_debug went unused because nothing noticed. nohup+setsid is what we have and
# it was not enough, so this checks.
#
# WHAT IT RESTARTS. chain_resume_20261208.sh, which is safe to re-enter: its stage A
# recomputes the pending fold list from disk (an already-folded cell is skipped, and
# fold_steering_outputs.py resumes a half-folded one), and its stage B re-enters the norep
# chain, whose cells are either absent or its own partial output. Re-entering stage B can
# therefore repeat a generation -- wasteful, not wrong -- which is the right trade while
# nobody is watching.
#
# WHAT IT WILL NOT DO. It never cancels a job (and scancel is off limits unattended), it
# gives up after MAX_RESTARTS so a chain that aborts on its own preflight cannot spin, and
# it waits GRACE seconds of BOTH no driver and an empty queue before acting -- a driver
# between stages has no job queued for a few seconds, and that gap must not look like death.
#
#   nohup setsid bash chain_logs/watchdog_resume.sh \
#     > chain_logs/watchdog_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

DRIVER=chain_logs/chain_resume_20261208.sh
NOREP=chain_logs/chain_norep_gravy_1b.sh
MAX_RESTARTS=3
GRACE=900          # 15 min of confirmed idleness before a restart
POLL=300

log() { echo "[$(date +%F' '%T)] $*"; }

alive() {   # either driver counts as alive; stage B execs over stage A's process
  pgrep -f "chain_resume_20261208.sh" >/dev/null 2>&1 && return 0
  pgrep -f "chain_norep_gravy_1b.sh"  >/dev/null 2>&1 && return 0
  return 1
}
queued() { squeue -u "$USER" -h -o %i 2>/dev/null | grep -q .; }

all_done() {   # the norep chain's own completion marker, in whichever log it wrote
  grep -lq "ALL DONE" chain_logs/norep1b_resume_*.log 2>/dev/null
}

log "watchdog up (poll ${POLL}s, grace ${GRACE}s, max ${MAX_RESTARTS} restarts)"
restarts=0
idle=0
while :; do
  sleep "$POLL"
  if alive; then
    [ "$idle" -gt 0 ] && log "driver back (was idle ${idle}s)"
    idle=0; continue
  fi
  if queued; then
    [ "$idle" -gt 0 ] && log "no driver but a job is queued (was idle ${idle}s)"
    idle=0; continue
  fi
  if all_done; then log "no driver, empty queue, and a norep log says ALL DONE -- exiting"; exit 0; fi

  idle=$((idle+POLL))
  log "no driver and empty queue (${idle}s)"
  [ "$idle" -lt "$GRACE" ] && continue

  if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
    log "already restarted ${restarts}x -- not restarting again; a human should look"
    exit 1
  fi
  restarts=$((restarts+1))
  NEW="chain_logs/resume_restart${restarts}_$(date +%Y%m%d_%H%M%S).log"
  log "RESTART $restarts -> $NEW"
  nohup setsid bash "$DRIVER" > "$NEW" 2>&1 &
  idle=0
  sleep 120
done
