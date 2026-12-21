#!/bin/bash
# Resubmits scripts/launchers/submit_autointerp_facets.sh until it writes its DONE marker.
# Every step inside it resumes, so a TIMEOUT just means "submit again". acc_debug allows
# one submitted job per user, hence one at a time and a wait between them.
#   nohup bash chain_logs/chain_autointerp_facets.sh > chain_logs/facets_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
DONE=docs/autointerp/facets/DONE
MAX_TRIES="${MAX_TRIES:-8}"
log() { echo "[$(date +%F' '%T)] $*"; }

for try in $(seq 1 "$MAX_TRIES"); do
  [ -e "$DONE" ] && break
  jid=""
  while [ -z "$jid" ]; do
    jid="$(sbatch --parsable scripts/launchers/submit_autointerp_facets.sh 2>/tmp/sb.facets.$$)"
    if [ -z "$jid" ]; then
      log "sbatch refused: $(tr '\n' ' ' < /tmp/sb.facets.$$); retrying in 5 min"
      sleep 300
    fi
  done
  log "attempt $try -> job $jid"
  while squeue -j "$jid" -h -o %i 2>/dev/null | grep -q .; do sleep 120; done
  st="$(sacct -j "$jid" -n -X -o State 2>/dev/null | head -n1 | tr -d ' ')"
  log "job $jid finished: ${st:-unknown}"
  if [ "$st" != "COMPLETED" ] && [ "$st" != "TIMEOUT" ]; then
    log "ABORTING: job $jid ended $st (not a timeout). Inspect glp-facets-$jid.{out,err} in the repo root."
    exit 1
  fi
done
rm -f /tmp/sb.facets.$$
if [ -e "$DONE" ]; then log "ALL DONE"; else log "gave up after $MAX_TRIES attempts without DONE"; exit 1; fi
