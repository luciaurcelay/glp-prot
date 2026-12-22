#!/bin/bash
# Watchdog for chain_me_rt_1b.sh, 2026-12-08. A second instance: watchdog_resume.sh is
# still watching chain_me_rt_1b.sh and exits when that one logs ALL DONE. Both count
# the norep driver as alive, so neither restarts anything while it is still working.
#
# WHY. Twice now the work has not been lost to a failed job but to the DRIVER dying with
# the login session: chain_dose_3prop.sh was killed ~20:44 on 2026-12-07 one fold stage
# into its 650M row, and chain_norep_gravy_1b.sh died beside it in its wait loop. Ten
# hours of acc_debug went unused because nothing noticed. nohup+setsid is what we have and
# it was not enough, so this checks.
#
# WHAT RE-ENTERING COSTS: almost nothing, by construction. run_until_rows skips a run
# whose CSV already holds all 1120 rows without taking an allocation, and resumes a partial
# one from the rows on disk, so a restart repays only the run that was in flight. That is
# why this chain is safe to watch in a way chain_me_rt_1b.sh is not.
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

DRIVER=chain_logs/chain_me_rt_1b.sh
PREV=chain_logs/chain_me_rt_1b.sh
MAX_RESTARTS=6
GRACE=1800          # 30 min of confirmed idleness before a restart (this chain is days long)
POLL=300

log() { echo "[$(date +%F' '%T)] $*"; }

# Anchored for the same reason the chain's own wait loop is -- see the comment there.
# Here the failure runs the other way: an unanchored match would call a DEAD driver alive
# as long as any shell quoted its name, and the watchdog would never restart it.
alive() { pgrep -f "^(/bin/)?bash [^ ]*/?chain_me_rt_1b\\.sh$" >/dev/null 2>&1; }
queued() { squeue -u "$USER" -h -o %i 2>/dev/null | grep -q .; }

all_done() {   # THIS chain's own completion marker, in whichever log it wrote
  # Anchor on "] ALL DONE": the bare string "ALL DONE" also appears in this chain's own
  # WAIT line ("norep chain reported ALL DONE"), which it logs at START-up. That false
  # positive is why the 2026-12-08 watchdog exited at 23:11 instead of restarting a chain
  # that had aborted on its gate three minutes earlier. Restart logs are named rel1b_*
  # too, so a completion in one of them is seen.
  grep -lq "] ALL DONE" chain_logs/mert_*.log 2>/dev/null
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
  NEW="chain_logs/mert_restart${restarts}_$(date +%Y%m%d_%H%M%S).log"
  log "RESTART $restarts -> $NEW"
  nohup setsid bash "$DRIVER" > "$NEW" 2>&1 &
  idle=0
  sleep 120
done
