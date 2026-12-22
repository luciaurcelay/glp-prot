#!/bin/bash
# Rows and folded rows for the 16 cells of the 3-property dose grid. Want 560 / 560
# (7 alphas x 2 directions x 20 inits x 2 arms).
cd "$(dirname "$0")/.."
for spec in "runs/esm8m_1b_stream_d24_steer:_8m1b_prior1b:8M/1B" \
            "runs/esm650m_1b_stream_d24_steer:_650m1b:650M/1B"; do
  out=${spec%%:*}; rest=${spec#*:}; tag=${rest%%:*}; lbl=${rest##*:}
  for prop in charge instability; do
    for f in 1 2.5 5 10; do
      d="$out/steering_diffmean_${prop}_hre_random_${prop}_r10_f${f}_n20$tag"
      n=$(tail -n +2 "$d/expB_diffmean_${prop}.csv" 2>/dev/null | wc -l)
      k=$(tail -n +2 "$d/fold_confidence.csv" 2>/dev/null | wc -l)
      printf "%-10s %-12s %5s%%  rows=%4s folded=%4s%s\n" "$lbl" "$prop" "$f" "$n" "$k" \
        "$([ "$n" = 560 ] && [ "$k" = 560 ] && echo "" || echo "   <-- short")"
    done
  done
done
