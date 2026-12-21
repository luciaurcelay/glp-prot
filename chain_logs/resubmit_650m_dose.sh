#!/bin/bash
# Resubmit the EIGHT 650M cells of the 3-property dose grid, after the fix in the
# worklists.
#
# WHY THEY HAD TO GO BACK: `submit_huang_regime.sh:98` resolves the held-out start
# proteins as `${GLP_EVAL_DIR_STEER:-$GLP_DATA_ROOT/uniref50_100m/swissprot/processed}`,
# and that fallback is the 8M store -- it holds `activations_layer4.npy` and no layer 18.
# The 650M worklist lines carried GLP_STEER_CONFIG and GLP_TRAINED_RUN but not
# GLP_EVAL_DIR_STEER, so all four charge lanes died in 73s with FileNotFoundError on
# `.../uniref50_100m/swissprot/processed/shard_4/activations_layer18.npy` (job 49677484),
# and the four instability ones were queued to do the same. The 650M starts live in
# `esm650m_pilot_l18/swissprot/processed`, which is what `submit_gps0_650m.sh:79` exports;
# both 650M worklists now carry that export, so this script is just the relaunch.
#
# Nothing here touches the 8M lanes: 8M/charge is generated and its four folds are queued,
# 8M/instability's four gen+fold pairs are queued and were never affected.
#
#   bash chain_logs/resubmit_650m_dose.sh
set -euo pipefail
cd "$(dirname "$0")/.."

QOS=acc_bsccs
TIME=03:00:00
WL=chain_logs/worklists
NSEQ=20
OUT650=runs/esm650m_1b_stream_d24_steer; TAG650=_650m1b

for wl in gen_650m_charge.txt gen_650m_instability.txt; do
  grep -q GLP_EVAL_DIR_STEER "$WL/$wl" || { echo "$wl still lacks GLP_EVAL_DIR_STEER" >&2; exit 1; }
done

cell_dir() { echo "$1/steering_diffmean_${2}_hre_random_${2}_r10_f${3}_n${NSEQ}${4}"; }

gen_job() {   # gen_job <label> <worklist-line>
  local label="$1" line="$2" envs=() tok
  for tok in $line; do
    case "$tok" in
      bash) break ;;
      *=*) envs+=("${tok//\'/}") ;;
    esac
  done
  env "${envs[@]}" sbatch --parsable --export=ALL --qos="$QOS" --time="$TIME" \
      --job-name="glp-$label" scripts/launchers/submit_huang_regime.sh
}

fold_job() {   # fold_job <label> <run-dir> <dependency>
  sbatch --parsable --qos="$QOS" --time="$TIME" --job-name="glp-fold-$1" \
         --dependency="afterany:$3" scripts/launchers/submit_fold_many.sh "$2"
}

for spec in "gen_650m_charge.txt:charge" "gen_650m_instability.txt:instability"; do
  wl="${spec%%:*}"; prop="${spec##*:}"
  while IFS= read -r line; do
    case "$line" in ''|'#'*) continue ;; esac
    f=$(echo "$line" | sed -n "s/.*GLP_CELLS='10:\([0-9.]*\)%'.*/\1/p")
    g="$(gen_job "${prop:0:4}-650-f$f" "$line")"
    k="$(fold_job "${prop:0:4}-650-f$f" "$(cell_dir "$OUT650" "$prop" "$f" "$TAG650")" "$g")"
    echo "  gen $g -> fold $k   650M $prop ${f}%"
  done < "$WL/$wl"
done

echo
echo "inventory (want rows=560, folded=560):  bash chain_logs/inventory_dose_3prop.sh"
