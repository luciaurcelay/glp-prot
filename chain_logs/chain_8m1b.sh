#!/bin/bash
# The missing 8M corner: probing AND the 7-alpha steering grid for the 8M GLP trained on
# 1B activations (runs/esm8m_1b_stream_d24, checkpoint 2026-11-09).
#
# Why. The target figure is a matched-efficacy comparison at BOTH hosts with the 1B GLP
# acting as selector and corrector, so the transfer question is asked with the prior's
# training budget held fixed. Today it cannot be: every 8M steering result uses the
# 500M-activation GLP, and §56's 650M cells used a 100M-activation one. Those two facts
# confound "does the method transfer across hosts" with "was the prior undertrained".
# Closing this corner makes the design a clean 2x2:
#
#            prior 100M       prior 500M        prior 1B
#   8M            --          legacy, all 8M    THIS JOB
#   650M       §56 cells          --            on disk since 2026-11-13
#
# The 8M-1B checkpoint also has NO probing of any kind (its metrics/ holds only
# fd_vs_steps, pca_proj, summary, train), while the 650M-1B one has both probing_frozen110
# and probing_continuous. So the two 1B models are not comparable on the paper's first
# claim either. Stage 1 fixes that, mirroring 650M-1B's own launch lines (jobs 48945604
# and 48946369) flag for flag, with the 8M eval store and manifest substituted.
#
# Nothing here re-freezes concepts: the 8M eval store's frozen_concepts.json already
# exists and the §7 fairness rule is to freeze BEFORE probing, not per checkpoint --
# re-freezing would silently change the concept set the legacy 8M numbers were scored on.
#
# Serial, and it waits for chain_alpha7.sh first: acc_debug is MaxSubmitJobsPU=1 and two
# chains racing for the one slot makes the ordering unpredictable.
#
#   nohup setsid bash chain_logs/chain_8m1b.sh > chain_logs/8m1b_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

WAIT_FOR_LOG="${WAIT_FOR_LOG:-}"      # empty = start immediately
RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
DATA=/gpfs/scratch/bsc70/bsc070332/glp-prot-data
TRAIN_RUN=$RUNS/esm8m_1b_stream_d24
CKPT=$TRAIN_RUN/checkpoints/glp_final.pt
SCALER=$TRAIN_RUN/checkpoints/rep_statistics.pt
EVAL_DIR=$DATA/uniref50_100m/swissprot/processed
MANIFEST=$DATA/esm8m_1b_stream_d24/act_buffer/train_manifest.json

ALPHAS="0,0.25,0.5,1,2,3,5"
CELL="8:4"; CELLTAG="r8_t4_n20"; RULES="random off_manifold"
TAG=_8m1b_a7
STEER_CFG=configs/esm8m_1b_stream_d24_steer.yaml
STEER_OUT=runs/esm8m_1b_stream_d24_steer

log() { echo "[$(date +%F' '%T)] $*"; }

for f in "$CKPT" "$SCALER" "$MANIFEST" "$EVAL_DIR/frozen_concepts.json" "$STEER_CFG"; do
  [ -e "$f" ] || { log "MISSING: $f"; exit 1; }
done
log "preflight OK"

if [ -n "$WAIT_FOR_LOG" ]; then
  log "waiting for $WAIT_FOR_LOG to report ALL DONE"
  while ! grep -q "ALL DONE" "$WAIT_FOR_LOG" 2>/dev/null; do sleep 120; done
  log "predecessor finished"
fi

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.8m1b.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.8m1b.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.8m1b.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.8m1b.$$; return 1; fi
    sleep 300
  done
}
wait_for() {
  local jid="$1" st
  while squeue -j "$jid" -h -o %i 2>/dev/null | grep -q .; do sleep 60; done
  st="$(sacct -j "$jid" -n -X -o State 2>/dev/null | head -n1 | tr -d ' ')"
  log "job $jid finished: ${st:-unknown}"
  [ "$st" = "COMPLETED" ]
}
run_stage() {
  local label="$1"; shift
  local jid; jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
  log "$label -> job $jid"; wait_for "$jid" || log "WARNING: $label not COMPLETED"
}

# ---------------------------------------------------------------- stage 1: probing
# Mirrors job 48945604 (650M-1B) with the 8M store/manifest. The TRAINING config, not the
# steer clone: probing belongs beside the checkpoint it scores, as it does for 650M-1B.
log "################ 8M-1B probing, 1-D AUC on the frozen concept set"
run_stage "probing/auc" scripts/launchers/submit_run_probing.sh \
  configs/esm8m_1b_stream_d24.yaml auc "" "$EVAL_DIR" "$CKPT" "$SCALER" \
  --metrics-suffix _frozen110 --train-manifest "$MANIFEST"

# Mirrors job 48946369.
log "################ 8M-1B probing, continuous properties (Spearman)"
run_stage "probing/continuous" --qos=acc_debug --time=02:00:00 \
  scripts/launchers/submit_probe_continuous.sh \
  configs/esm8m_1b_stream_d24.yaml "$EVAL_DIR" "$CKPT" "$SCALER" \
  --max-proteins 10000 --train-manifest "$MANIFEST"

# ---------------------------------------------------------- stage 2: steering, 7 alphas
# Same host, layer and contrast as the legacy 8M family (320-dim gravy vector applies
# unchanged); only --ckpt/--scaler differ. One job per rule: submit_huang_regime.sh runs
# a single GLP_SELECTION per invocation.
for SEL in $RULES; do
  log "################ 8M-1B generation, rule=$SEL, alphas $ALPHAS"
  run_stage "gen/8m1b/$SEL" \
    --export=ALL,GLP_SELECTION="$SEL",GLP_CELLS="$CELL",GLP_ALPHAS="$ALPHAS",GLP_NAME_TAG="$TAG",GLP_STEER_CONFIG="$STEER_CFG",GLP_TRAINED_RUN="$TRAIN_RUN" \
    scripts/launchers/submit_huang_regime.sh
done
DIRS=(); for SEL in $RULES; do
  DIRS+=("$STEER_OUT/steering_diffmean_hydro_hre_${SEL}_gravy_${CELLTAG}${TAG}")
done
log "################ 8M-1B folding: ${DIRS[*]}"
run_stage "fold/8m1b" scripts/launchers/submit_fold_many.sh "${DIRS[@]}"

# ------------------------------------------------------------------------- inventory
log "################ inventory"
for d in "${DIRS[@]}"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  a=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="alpha") c=i; next}{print $c}' \
        "$d/expB_diffmean_gravy.csv" 2>/dev/null | sort -g -u | tr '\n' ' ')
  log "  $(basename "$d"): rows=$n folded=$f alphas=[ $a]"
done
log "probing written to $TRAIN_RUN/metrics/:"
ls -la "$TRAIN_RUN/metrics/" 2>/dev/null | grep -i prob | sed 's/^/    /'
log "ALL DONE"
