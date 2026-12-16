# Facets experiment readout

## 1. Family diversity of each unit's top-24 proteins
Labels: Swiss-Prot Domain [FT] + Zinc finger notes, repeat numbers stripped. 8 metadata shards.

| arm | n | cover1 (one label) | cover2 (best two) | gain from 2nd label | unlabelled | units cover1 < 0.5 |
|---|---|---|---|---|---|---|
| glp | 101 | 0.231 | 0.322 | 0.091 | 0.497 | 90% |
| sae | 87 | 0.320 | 0.430 | 0.110 | 0.401 | 80% |

cover1: GLP vs SAE Mann-Whitney p = 0.0078

second_gain: GLP vs SAE Mann-Whitney p = 0.23

Does family concentration predict the baseline simulator score?
- glp: Spearman(cover1, baseline r) = +0.202 (p=0.043, n=101)
- sae: Spearman(cover1, baseline r) = +0.413 (p=7.2e-05, n=87)

Unit 57394 (the RING/kinase case):  cover1  cover2      top_label
   0.75     1.0 Protein kinase

## 2. Variants against the baseline description, same held-out proteins

| arm | variant | n | variant r | baseline r | diff [95% CI] | Wilcoxon p | units improved |
|---|---|---|---|---|---|---|---|
| glp | extra_single | — | not run yet | | | | |
| sae | extra_single | — | not run yet | | | | |
| glp | base_multi | — | not run yet | | | | |
| sae | base_multi | — | not run yet | | | | |
| glp | extra_multi | — | not run yet | | | | |
| sae | extra_multi | — | not run yet | | | | |
| glp | base_cand5 | — | not run yet | | | | |
| sae | base_cand5 | — | not run yet | | | | |

GLP minus SAE gap per variant (unpaired, winners):
- baseline: -0.322

How often the multi prompt actually names more than one group (';' in the description):

Gain vs family spread (Spearman of per-unit gain with second_gain):
