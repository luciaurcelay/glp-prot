#!/usr/bin/env bash
# Rebuild the scratch overlay that GLP_RUNS_ROOT points at.
#
# WHY THIS EXISTS. On 2026-12-09 the bsc70 GROUP quota on /gpfs/projects went over
# (130.20 TB against a 129.39 TB quota, grace expired) and steering jobs began dying
# mid-run on `OSError: [Errno 122] Disk quota exceeded` -- job 49922364 failed 29 s in,
# writing a CSV. The quota is the group's, not ours: our entire share is 55 GB, so
# deleting our own files recovers ~7% of the overage and fixes nothing.
#
# WHAT IT BUILDS. An overlay, not a move. Nothing on /gpfs/projects is touched, copied
# or deleted:
#   - every pre-existing top-level entry of the projects root becomes a SYMLINK in the
#     scratch root -- 530 old run dirs, the checkpoints, the contrasts, and hf_cache
#     (so the 28 GB of ESM weights are reused where they are, never re-downloaded);
#   - the roots new runs are written into are REAL directories on scratch, with each of
#     their existing cells symlinked in, because a dir cannot be both a symlink to
#     projects and a place to create new entries on scratch.
# So one GLP_RUNS_ROOT still sees every old run exactly as before, while new bytes land
# on scratch. The overlay itself is under a megabyte.
#
# Re-run it after new cells appear under a WRITE_ROOT on projects, or if scratch is
# purged. It only ever adds missing symlinks: existing entries are left alone, so it is
# safe to run repeatedly.
#
# To go back, point GLP_RUNS_ROOT in cluster.env at the projects root again. Anything
# generated meanwhile stays on scratch and would need moving.
set -uo pipefail

PROJECTS_ROOT="${GLP_PROJECTS_ROOT:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs}"
SCRATCH_ROOT="${GLP_SCRATCH_ROOT:-/gpfs/scratch/bsc70/bsc070332/glp-prot-runs}"
#: Roots that new runs are written into, so they must be real dirs on scratch.
WRITE_ROOTS="esm8m_1b_stream_d24_steer esm650m_1b_stream_d24_steer"

[ -d "$PROJECTS_ROOT" ] || { echo "no projects root at $PROJECTS_ROOT"; exit 1; }
mkdir -p "$SCRATCH_ROOT" || exit 1

n_link=0 n_child=0 n_real=0 n_skip=0
for e in "$PROJECTS_ROOT"/*; do
  b="$(basename "$e")"
  case " $WRITE_ROOTS " in
    *" $b "*)
      mkdir -p "$SCRATCH_ROOT/$b" && n_real=$((n_real + 1))
      for c in "$e"/*; do
        cb="$(basename "$c")"
        [ -e "$SCRATCH_ROOT/$b/$cb" ] && continue
        # Skip an ABORTED run -- a steering_* cell on projects with no CSV rows. Linking
        # it would send the rerun's writes straight back to the over-quota filesystem,
        # which is exactly how job 49923213 died after the overlay was already in place.
        # Leaving it unlinked lets the rerun create a real dir here instead.
        #
        # Restricted to steering_* AND to directories on purpose: a first cut tested every
        # child, so `checkpoints`, `launches` and `launches.jsonl` -- which hold no expB
        # CSV because they are not runs -- were replaced by empty dirs, turning the
        # launches.jsonl FILE into a directory. They must stay linked to projects.
        if [ -d "$c" ] && case "$cb" in steering_*) true ;; *) false ;; esac \
           && [ -z "$(cat "$c"/expB_*.csv 2>/dev/null | head -2 | tail -n +2)" ]; then
          n_skip=$((n_skip + 1)); continue
        fi
        ln -s "$c" "$SCRATCH_ROOT/$b/$cb" && n_child=$((n_child + 1))
      done ;;
    *)
      [ -e "$SCRATCH_ROOT/$b" ] && continue
      # Same aborted-run guard as inside the write roots, and needed here too: RunLogger
      # redirects a run's metrics and figures to $GLP_RUNS_ROOT/<leaf>/ keyed on the leaf
      # name alone, so every cell also owns a TOP-LEVEL dir. Linking an aborted one sent
      # the figure write back to projects, which is how job 49923352 died -- one step
      # further along than 49923213, since by then the CSV was landing on scratch.
      if [ -d "$e" ] && case "$b" in steering_*) true ;; *) false ;; esac \
         && [ -z "$(cat "$e"/expB_*.csv 2>/dev/null | head -2 | tail -n +2)" ] \
         && [ -z "$(find "$e" -name '*.csv' -o -name '*.pt' 2>/dev/null | head -1)" ]; then
        n_skip=$((n_skip + 1)); continue
      fi
      ln -s "$e" "$SCRATCH_ROOT/$b" && n_link=$((n_link + 1)) ;;
  esac
done

echo "overlay at $SCRATCH_ROOT"
echo "  top-level symlinks added: $n_link   write roots: $n_real   cells linked: $n_child"
echo "  aborted cells left unlinked (rerun writes here): $n_skip"
echo "  overlay size: $(du -sh "$SCRATCH_ROOT" 2>/dev/null | cut -f1)"
