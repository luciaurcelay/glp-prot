#!/usr/bin/env bash
# Relaunch the matched-efficacy RxT campaign and its watchdog, detached.
# Kept as a FILE rather than typed at a prompt on purpose: an interactive command line
# that names the chain scripts is exactly what the unanchored pgrep matched on 2026-12-09.
cd "$(dirname "$0")/.."
ts=$(date +%Y%m%d_%H%M%S)
nohup setsid bash chain_logs/chain_me_rt_1b.sh > "chain_logs/mert_${ts}.log" 2>&1 < /dev/null &
sleep 12
nohup setsid bash chain_logs/watchdog_mert.sh > "chain_logs/watchdog_mert_${ts}.log" 2>&1 < /dev/null &
sleep 6
echo "relaunched at $ts"
