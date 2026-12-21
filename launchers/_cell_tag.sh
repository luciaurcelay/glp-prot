# One definition of a cell's name fragments. Sourced by submit_huang_regime.sh, which
# GENERATES the cells, and by submit_gps0_650m.sh, which PRINTS the fold paths. Those two
# carried separate copies of the "r<R>_t<T>_n<N>" expansion and disagreed once already --
# submit_gps0_650m.sh's own note records that a wrong printed path is how the 2026-10-22
# grid lost its folds. Fractional cells and §59's correct-selection add two more fragments,
# which is two more things that would have to be kept in sync by hand; hence this file.
#
# Nothing here touches run_steering.py's own naming: it builds the leaf from --exp-name,
# so these helpers must produce exactly the fragment the caller passes there.

# A cell's sites are an absolute COUNT by default (Huang et al.'s fixed T, which is what
# DEFAULT_CELLS encodes), or a PERCENTAGE of L when written with a trailing % --
# "10:10%" is 10 rounds masking round(0.10*L) positions. §4.1.1 states the budget in
# percent, and a percentage is the only way to hold the perturbation proportional across
# starts whose L runs 100-199 in the gravy held-out set.
#   glp_site_tag 4    -> t4
#   glp_site_tag 10%  -> f10
glp_site_tag() {
  local sites="$1"
  if [ "${sites%\%}" != "$sites" ]; then printf 'f%s' "${sites%\%}"; else printf 't%s' "$sites"; fi
}

# The flags that impose that budget. The two forms CANNOT be combined: run_steering.py:718
# takes k = n_mutations when it is set, which is what made the recorded mask_fraction inert
# in every cell generated so far (submit_huang_regime.sh's provenance caveat).
#   glp_mask_args 4    -> --n-mutations 4
#   glp_mask_args 10%  -> --mask-fraction 0.1
glp_mask_args() {
  local sites="$1"
  if [ "${sites%\%}" != "$sites" ]; then
    printf -- '--mask-fraction %s' "$(awk "BEGIN{printf \"%g\", ${sites%\%}/100}")"
  else
    printf -- '--n-mutations %s' "$sites"
  fi
}

# §59's targeted correction, read off the passthrough args so the tag cannot go missing
# when the flag is given. The three correct-selection rules at one m are three cells of ONE
# sweep that are only meaningful against each other (`random` at matched m is the dose
# control that isolates the prior's aim), so an untagged second rule would overwrite the
# first's metrics and figures -- RunLogger keys on the directory leaf alone. `all` is left
# untagged: it is the default, it reproduces every pre-§59 cell byte for byte, and it is
# the reference the partial cells are differenced against.
#   glp_corr_tag --correct-selection off_manifold --n-correct 3  -> _coff3
#   glp_corr_tag --correct-selection all                         -> (empty)
glp_corr_tag() {
  local tag="" prev="" arg
  for arg in "$@"; do
    if [ "$prev" = "--correct-selection" ] && [ "$arg" != "all" ]; then
      case "$arg" in
        off_manifold) tag="_coff" ;;
        on_manifold)  tag="_con" ;;
        random)       tag="_crnd" ;;
        *)            tag="_c$arg" ;;
      esac
    fi
    # m rides the same tag: off_manifold at m=3 and at m=6 are two points of the dose
    # curve §59.2 calls the actual result, and they would otherwise collide.
    [ "$prev" = "--n-correct" ] && [ -n "$tag" ] && tag="${tag}${arg}"
    prev="$arg"
  done
  printf '%s' "$tag"
}
