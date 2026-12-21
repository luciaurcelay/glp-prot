#!/bin/bash
# The 16-cell 3-property dose grid as ONE JOB PER CELL, all in flight at once.
#
# Fourth and simplest version. The three before it, and what each one taught:
#
#  1. `chain_dose_3prop.sh` -- 18 serial one-GPU allocations under acc_debug. Correct,
#     ~30h, three of four H100s idle in every allocation.
#  2. `launch_dose_3prop.sh` -- fan out over the node's 4 GPUs AND move to `acc_bsccs`,
#     which has no MaxJobsPU. Seven jobs, submitted 13:58; after 55 min not one had
#     started and SLURM gave no start estimate.
#  3. `chain_dose_3prop_fanout.sh` -- keep the fan-out, go back to acc_debug's priority
#     10000. Also PENDING (Priority), immediately.
#
# The common factor in 2 and 3 is not the QOS: it is `--gres=gpu:4`, which asks for a
# whole node. A `gpu:1` job started in under a minute this morning (job 49673593). Node
# state is not queryable from here (`slurm_load_node: Access/permission denied`), so this
# is inference from the two failures and the one success, not a measurement.
#
# So drop the fan-out entirely. It was the right answer for a QOS that allows ONE job at a
# time; it is the wrong answer when `acc_bsccs` allows 366, because then plain one-GPU jobs
# give the same parallelism AND are the easiest thing in the queue to place. No fanout
# wrapper, no polling driver -- the stock launchers with `--qos` overridden, and SLURM
# sequencing fold after gen per cell.
#
#   12 gen jobs   (4 x 8M instability, 8 x 650M)   in parallel   ~105 min, set by 650M
#   16 fold jobs  (one per cell, afterany its gen)               ~50 min
#   => ~2.5-3h IF they are placed promptly. That caveat is the whole risk: acc_bsccs runs
#      at priority 100 against acc_debug's 10000, and this plan buys parallelism with
#      queue position. If they sit, `chain_dose_3prop_fanout.sh` is still the fallback.
#
# 8M/charge's four cells are DONE (job 49673593, 2240 rows, 17 min) and are folded here
# but not regenerated. Everything else -- 7 alphas, n=20, rule `random`, both arms, four
# budgets, the contrasts -- is as `chain_dose_3prop.sh` describes.
#
#   bash chain_logs/launch_dose_3prop_wide.sh
set -euo pipefail
cd "$(dirname "$0")/.."

QOS=acc_bsccs
TIME=03:00:00
WL=chain_logs/worklists
[ -s "$WL/gen_650m_charge.txt" ] || { echo "no worklists -- run launch_dose_3prop.sh's build step" >&2; exit 1; }

NSEQ=20
OUT8=runs/esm8m_1b_stream_d24_steer;   TAG8=_8m1b_prior1b
OUT650=runs/esm650m_1b_stream_d24_steer; TAG650=_650m1b

cell_dir() { echo "$1/steering_diffmean_${2}_hre_random_${2}_r10_f${3}_n${NSEQ}${4}"; }

# One generation job per line of a worklist. The line already carries its whole
# environment, so it is passed through `env -S`-style by wrapping: sbatch cannot take a
# command, only a script, so the env goes via --export and the script is the stock
# launcher.
gen_job() {   # gen_job <label> <worklist-line>
  local label="$1" line="$2" envs=() tok
  # Split the leading VAR=VAL tokens off the trailing `bash scripts/...` call.
  for tok in $line; do
    case "$tok" in
      bash) break ;;
      # The worklist quotes the cell (GLP_CELLS='10:2.5%') so the fanout's `bash -c` keeps
      # it one word. Here the value goes straight into `env`, which does no quote removal,
      # so the literal quotes would land in the cell tag and name the run dir r10_f'2.5'.
      *=*) envs+=("${tok//\'/}") ;;
    esac
  done
  local jid
  jid="$(env "${envs[@]}" sbatch --parsable --export=ALL --qos="$QOS" --time="$TIME" \
          --job-name="glp-$label" scripts/launchers/submit_huang_regime.sh)"
  echo "$jid"
}

fold_job() {   # fold_job <label> <run-dir> [<dependency>]
  local label="$1" dir="$2" dep="${3:-}" args=()
  args=(--parsable --qos="$QOS" --time="$TIME" --job-name="glp-fold-$label")
  [ -n "$dep" ] && args+=(--dependency="afterany:$dep")
  sbatch "${args[@]}" scripts/launchers/submit_fold_many.sh "$dir"
}

echo "=== 12 generation jobs + 16 fold jobs, one GPU each, qos=$QOS"
N=0
for spec in "gen_8m_instability.txt:$OUT8:instability:$TAG8" \
            "gen_650m_charge.txt:$OUT650:charge:$TAG650" \
            "gen_650m_instability.txt:$OUT650:instability:$TAG650"; do
  wl="${spec%%:*}"; rest="${spec#*:}"
  out="${rest%%:*}"; rest="${rest#*:}"
  prop="${rest%%:*}"; tag="${rest##*:}"
  i=0
  while IFS= read -r line; do
    case "$line" in ''|'#'*) continue ;; esac
    i=$((i+1)); f=$(echo "$line" | sed -n "s/.*GLP_CELLS='10:\([0-9.]*\)%'.*/\1/p")
    g="$(gen_job "${prop:0:4}-$(basename "$out" | cut -c1-5)-f$f" "$line")"
    d="$(cell_dir "$out" "$prop" "$f" "$tag")"
    k="$(fold_job "${prop:0:4}-f$f" "$d" "$g")"
    echo "  gen $g -> fold $k   $prop ${f}%  $(basename "$out")"
    N=$((N+2))
  done < "$WL/$wl"
done

# 8M/charge: generation already complete, so these four only need folding.
for f in 1 2.5 5 10; do
  d="$(cell_dir "$OUT8" charge "$f" "$TAG8")"
  k="$(fold_job "chg-8m-f$f" "$d")"
  echo "  fold $k   charge ${f}%  8M (gen already done)"
  N=$((N+1))
done

echo "=== $N jobs submitted"
squeue -u "$USER" -o "%.10i %.22j %.9T %R" | head -n 32
echo
echo "inventory (want rows=560, folded=560):  bash chain_logs/inventory_dose_3prop.sh"
