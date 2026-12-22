#!/bin/bash
# Watchdog for whichever chain driver $DRIVER names, 2026-12-08. It watched
# chain_resume_20261208.sh through its run (both chains ALL DONE by 06:31) and now watches
# chain_norep_3prop_1b.sh.
#
# WHY. Twice now the work has not been lost to a failed job but to the DRIVER dying with
# the login session: chain_dose_3prop.sh was killed ~20:44 on 2026-12-07 one fold stage
# into its 650M row, and chain_norep_gravy_1b.sh died beside it in its wait loop. Ten
# hours of acc_debug went unused because nothing noticed. nohup+setsid is what we have and
# it was not enough, so this checks.
#
# WHAT RE-ENTERING COSTS, which is the thing to check before pointing this at a chain.
# It restarts $DRIVER from the top. For chain_norep_3prop_1b.sh that is safe but not free:
# the cells it has already written get REGENERATED and overwritten, so a death in the last
# fold stage repays all eight 650M generations. Wasteful, not wrong -- and the right trade
# while nobody is watching, since the alternative is the queue sitting empty for hours
# (2026-12-07: five). A chain whose re-entry would be WRONG rather than slow does not
# belong here; make it resume from disk first, as chain_resume_20261208.sh did.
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

DRIVER=chain_logs/chain_norep_3prop_1b.sh
NOREP=chain_logs/chain_norep_gravy_1b.sh
MAX_RESTARTS=3
GRACE=900          # 15 min of confirmed idleness before a restart
POLL=300

log() { echo "[$(date +%F' '%T)] $*"; }

alive() {   # either driver counts as alive; stage B execs over stage A's process
  pgrep -f "chain_norep_3prop_1b.sh" >/dev/null 2>&1 && return 0
  pgrep -f "chain_norep_gravy_1b.sh"  >/dev/null 2>&1 && return 0
  return 1
}
queued() { squeue -u "$USER" -h -o %i 2>/dev/null | grep -q .; }

all_done() {   # the norep chain's own completion marker, in whichever log it wrote
  grep -lq "ALL DONE" chain_logs/norep3prop_*.log 2>/dev/null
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
