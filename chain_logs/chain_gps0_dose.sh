#!/bin/bash
# GPS-0 on the r10 dose grid, at BOTH hosts on the 1B prior.
#
# `docs/figures/c2_matched_property.png` reads the matched-property claim off two curves per
# host: the Huang-style default `random + naive` and the same with the correction. Two things
# are missing from it and this chain supplies both:
#
#  1. **8M on the 1B prior, FOR REAL.** The figure's 8M panel runs against the 500M prior
#     while its 650M panel runs against the 1B one, so any difference between the panels
#     confounds host with prior budget. `chain_dose_8m1b.sh` was supposed to have fixed
#     that in November and did not: it set GLP_STEER_CONFIG without GLP_TRAINED_RUN, and
#     submit_huang_regime.sh defaulted the checkpoint to the 500M run, so
#     `..._r10_f*_n20_8m1b_dose` is byte-identical to the 500M cells (§64). This chain
#     regenerates that family correctly under the tag `_8m1b_prior1b`, BOTH rules, and
#     leaves the mislabelled leaves untouched.
#  2. **GPS-0 itself.** The whole dose grid ran with mask rule `random`. GPS-0 (§46) is the
#     conjunction `corrected + off_manifold` -- the correction AND the density site rule --
#     and it is the configuration the branch actually proposes. Without the off_manifold
#     cells the matched-property read is about the correction alone, not about GPS-0.
#
# Eight cells. The ninth already exists: `650m1b` at 10% is
# `..._hre_off_manifold_gravy_r10_f10_n20_650m1b` (240 rows, 240 folded, alphas 0/1/5,
# mask_fraction 0.1) and is NOT regenerated.
#
#   host        rule           2.5%   5%     10%
#   8M / 1B     random         NEW    NEW    NEW    <- the `_8m1b_dose` cells redone right
#   8M / 1B     off_manifold   NEW    NEW    NEW
#   650M / 1B   random         on disk (tag _650m1b, genuine 1B prior)
#   650M / 1B   off_manifold   NEW    NEW    on disk
#
# Everything else is held at the dose grid's own protocol -- alphas 0/1/5 raw, n=20 per
# direction, both arms, gravy, r10, the same contrasts and therefore the same held-out
# starts as the `random` cells -- so the new curves are paired per init against the ones
# already in the figure. Only the site rule changes.
#
# Each run carries BOTH arms, so these five cells give `off_manifold|naive` as well, which
# is the other half of §38.4's per-component conjunction at this budget.
#
# Read against §61: the between-run SD is 0.047 on the property axis and 2.31 pLDDT on the
# foldability axis, and every cell here is a single seed. §29's preregistered p<0.01 rule
# applies to the selection half.
#
#   nohup setsid bash chain_logs/chain_gps0_dose.sh > chain_logs/gps0dose_$(date +%Y%m%d_%H%M%S).log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS=/gpfs/projects/bsc70/bsc070332/glp-prot-runs
NSEQ=20
ALPHAS="0,1,5"

CFG8=configs/esm8m_1b_stream_d24_steer.yaml
OUT8=runs/esm8m_1b_stream_d24_steer
TAG8=_8m1b_prior1b

CFG650=configs/esm650m_1b_stream_d24_steer.yaml
OUT650=runs/esm650m_1b_stream_d24_steer
TAG650=_650m1b
CONTRAST650="$RUNS/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json"

log() { echo "[$(date +%F' '%T)] $*"; }

submit() {
  local tries=0 jid=""
  while :; do
    jid="$(sbatch --parsable "$@" 2>/tmp/sb.gd.$$)"
    if [ -n "$jid" ]; then echo "$jid"; rm -f /tmp/sb.gd.$$; return 0; fi
    tries=$((tries+1))
    log "sbatch refused (attempt $tries): $(tr '\n' ' ' < /tmp/sb.gd.$$)" >&2
    if [ "$tries" -ge 90 ]; then log "giving up on: $*" >&2; rm -f /tmp/sb.gd.$$; return 1; fi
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
  local jid
  jid="$(submit "$@")" || { log "FAILED to submit $label"; return 1; }
  log "$label -> job $jid"
  wait_for "$jid" || log "WARNING: $label not COMPLETED (continuing; gen and fold both resume)"
}

# A fractional cell is told apart from a count cell only after the fact, by the PAIR
# (mask_fraction set, n_mutations null): run_steering.py takes k = n_mutations when it is
# set, which is what made the recorded mask_fraction inert in every pre-§59 cell. Same gate
# chain_dose_r10.sh runs, on the cheap host, before the expensive one.
assert_fractional() {   # assert_fractional <run-dir> <expected-fraction> [expected-rule]
  local dir="$1"
  local want="$2"
  local rule="${3:-off_manifold}"
  local ss="$dir/metrics/summary.json"
  [ -s "$ss" ] || { log "GATE FAILED: no summary.json at $ss"; return 1; }
  grep -q "\"mask_fraction\": $want" "$ss" || { log "GATE FAILED: $dir does not record mask_fraction $want"; return 1; }
  grep -q '"n_mutations": null' "$ss" || { log "GATE FAILED: $dir has a non-null n_mutations -- a count budget overrode the fraction"; return 1; }
  grep -q "\"mask_selection\": \"$rule\"" "$ss" || { log "GATE FAILED: $dir is not a $rule cell -- GLP_SELECTION did not reach run_steering.py"; return 1; }
  log "gate ok: $(basename "$dir") is a fractional $rule cell (mask_fraction $want)"
}

# §64's gate. The 500M and 1B priors give different corrected activations, so the two cells
# cannot agree byte for byte unless the same checkpoint produced both. Compares the output
# sequences, which is the thing the figure is ultimately made of.
assert_not_500m() {     # assert_not_500m <new-run-dir> <the-500M-cell>
  local new="$1"
  local old="$2"
  [ -s "$old/expB_diffmean_gravy.csv" ] || { log "gate skipped: no 500M counterpart at $old"; return 0; }
  local h1 h2
  h1="$(python - "$new" <<'PYG'
import csv, hashlib, sys
rows = list(csv.DictReader(open(sys.argv[1] + "/expB_diffmean_gravy.csv")))
print(hashlib.md5("".join(r["sequence"] for r in rows).encode()).hexdigest())
PYG
)"
  h2="$(python - "$old" <<'PYG'
import csv, hashlib, sys
rows = list(csv.DictReader(open(sys.argv[1] + "/expB_diffmean_gravy.csv")))
print(hashlib.md5("".join(r["sequence"] for r in rows).encode()).hexdigest())
PYG
)"
  [ "$h1" != "$h2" ] || return 1
  log "gate ok: $(basename "$new") differs from the 500M cell, so the 1B prior was used"
}

# ------------------------------------------------------------------------ preflight
for f in "$CFG8" "$CFG650" "$CONTRAST650" scripts/launchers/_cell_tag.sh \
         scripts/launchers/submit_huang_regime.sh scripts/launchers/submit_gps0_650m.sh; do
  [ -e "$f" ] || { log "PREFLIGHT FAILED: missing $f"; exit 1; }
done
# The sixth cell, which this chain deliberately does not regenerate.
F10="$OUT650/steering_diffmean_hydro_hre_off_manifold_gravy_r10_f10_n${NSEQ}${TAG650}"
[ -s "$F10/expB_diffmean_gravy.csv" ] || { log "PREFLIGHT FAILED: no existing 650M off_manifold f10 cell at $F10"; exit 1; }
[ -s "$F10/fold_confidence.csv" ] || log "WARNING: the existing 650M off_manifold f10 cell is unfolded; it joins the fold list"
# The `random` cells these are paired against must be on disk, or the figure gains a GPS-0
# curve with nothing to compare it to.
[ -s "$OUT650/steering_diffmean_hydro_hre_random_gravy_r10_f5_n${NSEQ}${TAG650}/fold_confidence.csv" ] \
  || { log "PREFLIGHT FAILED: no folded 650M random counterpart"; exit 1; }
# The 8M prior checkpoint, which the November run never loaded.
[ -s "$RUNS/esm8m_1b_stream_d24/checkpoints/glp_final.pt" ] \
  || { log "PREFLIGHT FAILED: no 8M/1B checkpoint"; exit 1; }
log "preflight ok: configs, contrast, helpers, existing 650M f10 cell, folded random counterparts"

DIRS8=(); DIRS650=()

# ------------------------------- stage 1: 8M/1B, all three budgets in one allocation
# Cheapest host first and it carries the gate: if --mask-fraction or GLP_SELECTION does not
# reach run_steering.py under this config, it fails here for ~20 min of acc_debug instead of
# after the 650M stages. The `random` 8M/1B cells took 16 min for all three; off_manifold
# adds a density forward per round, so 2h is the budget rather than 1.
# GLP_TRAINED_RUN is the whole point of this chain's 8M half: stating the config without
# it is what made the November cells 500M cells under an 8m1b name (§64).
export GLP_TRAINED_RUN="$RUNS/esm8m_1b_stream_d24"
export GLP_STEER_CONFIG="$CFG8" GLP_PROPERTY=gravy
export GLP_CELLS="10:2.5% 10:5% 10:10%" GLP_ALPHAS="$ALPHAS" GLP_NSEQ="$NSEQ"
export GLP_NAME_TAG="$TAG8"
for SEL in random off_manifold; do
  log "################ stage 1: 8M/1B, cells 10:2.5% 10:5% 10:10%, rule $SEL, both arms"
  # --export=ALL because GLP_ALPHAS is comma-valued and GLP_CELLS is space-valued (the
  # project's recorded sbatch --export comma bug).
  GLP_SELECTION="$SEL" run_stage "gen/8m1b/$SEL" --export=ALL --time=02:00:00 \
    scripts/launchers/submit_huang_regime.sh
  for F in f2.5 f5 f10; do
    DIRS8+=("$OUT8/steering_diffmean_hydro_hre_${SEL}_gravy_r10_${F}_n${NSEQ}${TAG8}")
  done
done
# The gate runs on the cheap host before the expensive one, and it checks the PRIOR too:
# a cell that silently reused the 500M checkpoint is byte-identical to the existing 500M
# cell, which is the one failure mode this chain exists to undo.
assert_fractional "$OUT8/steering_diffmean_hydro_hre_random_gravy_r10_f5_n${NSEQ}${TAG8}" "0.05" "random" \
  || { log "ABORTING before the 650M stages: the 8M cells are not what they claim to be"; exit 1; }
assert_not_500m "$OUT8/steering_diffmean_hydro_hre_random_gravy_r10_f5_n${NSEQ}${TAG8}" \
                "runs/uniref50_500m_4096_d24_steering/steering_diffmean_hydro_hre_random_gravy_r10_f5_n${NSEQ}_dose" \
  || { log "ABORTING: the 8M/1B cells reproduce the 500M cells byte for byte -- the prior did not change"; exit 1; }

# ------------------------------------ stages 2-3: 650M/1B, one cell per allocation
# r10 at this host is ~45 min for 240 rows under `random`; off_manifold is dearer, so one
# cell per job at 1:45 rather than two in one.
export GLP_STEER_CONFIG="$CFG650"
export GLP_TRAINED_RUN="$RUNS/esm650m_1b_stream_d24"
export GLP_OUT_DIR="$OUT650"
export GLP_CONTRAST="$CONTRAST650"
export GLP_RULES="off_manifold"
export GLP_ALPHAS="$ALPHAS"
export GLP_NSEQ="$NSEQ"
export GLP_NAME_TAG="$TAG650"
unset GLP_SELECTION GLP_CELLS
for CELL in "10:2.5%" "10:5%"; do
  F="f${CELL##*:}"; F="${F%\%}"
  log "################ stage: 650M/1B, cell $CELL, rule off_manifold"
  GLP_CELLS="$CELL" run_stage "gen/650m $CELL" --export=ALL --time=01:45:00 \
    scripts/launchers/submit_gps0_650m.sh
  DIRS650+=("$OUT650/steering_diffmean_hydro_hre_off_manifold_gravy_r10_${F}_n${NSEQ}${TAG650}")
done

# ---------------------------------------------------------------------------- folding
# Two jobs, not one: a 240-row cell is ~21 min and acc_debug caps at 2h, so five cells do
# not fit with margin. submit_fold_many.sh stops cleanly and resumes, but a half-used
# allocation is a wasted queue slot. The existing f10 cell joins only if it needs folding.
[ -s "$F10/fold_confidence.csv" ] || DIRS650+=("$F10")
# Six 8M cells at ~21 min do not fit one 2h allocation; three and three do.
log "################ folding ${#DIRS8[@]} cells (8M), in two allocations: ${DIRS8[*]}"
run_stage "fold/8m/a" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS8[@]:0:3}"
run_stage "fold/8m/b" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS8[@]:3}"
log "################ folding ${#DIRS650[@]} cells (650M): ${DIRS650[*]}"
run_stage "fold/650m" --time=02:00:00 scripts/launchers/submit_fold_many.sh "${DIRS650[@]}"

# -------------------------------------------------------------------------- inventory
# 240 rows per cell: 3 alphas x 2 directions x 20 inits x 2 arms.
log "################ inventory (want rows=240, folded=240 per cell)"
for d in "${DIRS8[@]}" "${DIRS650[@]}" "$F10"; do
  n=$(tail -n +2 "$d/expB_diffmean_gravy.csv" 2>/dev/null | wc -l)
  f=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
  log "  $(basename "$d"): rows=$n folded=$f"
done
log "ALL DONE -- then: python scripts/plots/plot_matched_property.py (GPS-0 line) and"
log "python scripts/plots/plot_c1_property.py."
