# On-manifold steering — experiment history

Tracks PLAN.md §6.6/W4 (on-manifold steering) and the risk-register Gate G2 note
("if G2 fails → drop steering, ship probing-only paper" — **G2 has not been run
yet**; these experiments are running ahead of that gate, not instead of it).

This is the **changelog**: every run, in order, with what was tried, what came
out, and why. For a short current-state description of what the pipeline
actually does (no history, no results), see `docs/gps.md` section 14
instead — that's the doc to read first if you just need to understand the
experiment, not how it got here.

Implementation: `scripts/run_steering.py`, launched via
`launchers/submit_steering.sh`.

**A note on the script names below.** Entries name the script that ran at the time. The
one-off `adhoc_*.py` analyses, and the launchers that only ran them, were deleted in the
2026-12-21 cleanup once their question closed — about 25 of the names below no longer
exist on disk. The entries are left exactly as written, because they record what was run;
`git log --diff-filter=D --name-only` finds any of them, and the *results* are in the
entry itself, not in the script.

## 1. Exp 4.1 (original, single-experiment version)

The original version of this experiment (before the Exp A/B split in §8) only
tested SAE-feature clamping on the zinc-finger concept. Testbed: SAE feature(s)
for `Zinc finger_C2H2-type` (InterPLM's released esm2-8m/layer-4 SAE,
`Elana/InterPLM-esm2-8m` via `load_sae_from_hf`), detected by the spec's C2H2
regex `C.{2,4}C.{12}H.{3,5}H` (+ a looser variant). Methodology: Part 0
off-manifold diagnostic, Part 1 masked-Gibbs generation loop with SAE clamp +
optional GLP SDEdit correction, Part 2 per-sequence evaluation, Part 3 Pareto +
rescue sanity check — see `docs/gps.md` section 3.3 for what each part
does; this section is the results log only.

## 2. Exp 4.1 (baseline) + exp41_pilot — results: null on concept, and why

Two runs, same testbed, different knobs:

| | `steering_exp41` (job 44534177) | `steering_exp41_pilot` (job 44540398) |
|---|---|---|
| feature(s) | 7033 only (val AUC 0.952) | 7033 + 3684 (val AUC 0.952 / 0.898) |
| alphas | 0.5, 1, 2, 4, 8 | 1, 2, 4 |
| mask_fraction / n_rounds | 0.2 / 8 (defaults) | 1.0 / 20 |
| n_sequences / cell | 50 | 15 |
| rows | 500 | 90 |

**Concept score was 0 in every single row of both runs** (strict regex: 0/500,
0/90; loose regex: 0/90). The rescue-sanity-check warning fired on the pilot
("holds for only 29%") — but that 29% turned out to be an artifact, not signal
(see §3).

Off-manifold diagnostic (Part 0) did behave as expected — loss rises with
`alpha`, confirming the clamp mechanism itself works, and that two-feature
clamping is markedly more off-manifold than one at matched `alpha`:

| alpha | exp41 (1 feature) mean loss | exp41_pilot (2 features) mean loss |
|---|---|---|
| baseline | 0.869 | 0.869 |
| 1.0 | 0.945 | 1.695 |
| 2.0 | 1.522 | 3.725 |
| 4.0 | 4.952 | 13.761 |
| 8.0 | 19.404 | *(not run)* |

But the target SAE feature's activation on the *finished* sequence never climbed
out of the noise floor either — across all 1890 logged rounds in the pilot, the
single highest value ever observed was **0.29** (mean ≈0.03); GLP-correction did
not raise this (corrected 0.028 mean vs. naive 0.032 mean during rounds; 0.072 vs.
0.085 on final sequences). Whatever the clamp injects during a round does not
survive being "baked into" the sampled tokens.

## 3. Root cause: the auto-selected feature isn't a motif detector

`target_feature_peak_residue` (pilot CSV) — the residue where the "zinc-finger"
feature fires hardest on each finished sequence — should land on Cys/His far
above the ~10% two-letter base rate if it's a real Cys-X(2-4)-Cys-X(12)-His-X(3-5)-His
detector. Across 90 generations:

| residue | R | E | K | G | S/N/T/C/V (each) | W |
|---|---|---|---|---|---|---|
| share | 44.4% | 20.0% | 14.4% | 7.8% | 2.2% | 1.1% |

**Cys appears at base rate (2.2%); His appears 0% of the time.** The feature
picked by plain AUC (0.952 against the annotation span) is almost certainly
keying on the **Lys/Arg/Glu-rich linker** that strings C2H2 zinc-finger arrays
together (the classic TGEKP-type linker), not the CxxC…HxH spacing motif itself.
AUC is rank-only — it can't distinguish "precise to the motif" from "correlated
with the annotated span" — so a high-AUC pick sailed through Part 0/1/2 without
ever being able to produce the concept it was nominally targeting. This explains
the null result independent of `alpha`, `mask_fraction`, or `n_rounds`.

This also explains the pilot's spurious 29% "rescue": `pareto_and_sanity_check`'s
old fallback counted a GLP-corrected point as "rescued" whenever it had *no*
naturalness-matched naive comparator (`best_naive` defaulted to `-1.0`, so
`concept_score=0 > -1.0` passed trivially) — i.e. 29% of corrected points simply
had better naturalness than every naive point, with zero real concept-score
contribution either way.

## 4. Fixes for Exp 4.1c (`scripts/run_steering.py`)

1. **Feature selection now uses InterPLM's own validated criterion — domain-adjusted
   F1 (select-on-valid / confirm-on-test), not AUC.** `select_zinc_finger_features`
   still uses AUC only as a cheap top-64 shortlist on a balanced subsample (mirrors
   `run_probing.py`'s own F1 path), then re-ranks that shortlist by the exact same
   F1 protocol that produced this project's headline SAE F1 numbers
   (`glp_plm/eval/probing_f1.py`, a faithful port of
   `interplm/analysis/concepts/calculate_f1.py`, `docs/INTERPLM_MAP.md:16`) —
   `pf.run_concept_f1`, called `top_n` times, dropping the previous winner each
   round. `zinc_finger_feature.json` now records both val and test F1 per feature.
2. **Rescue-fraction fix.** Corrected points with no naturalness-matched naive
   comparator are now excluded from both the numerator and denominator instead of
   counted as a free win; `pareto_rescue_comparable` / `pareto_rescue_n` are logged
   alongside the fraction so a small/zero comparable set is visible, not silently
   averaged away.

## 5. Exp 4.1c — updated hyperparameters

Methodology (Parts 0–4) unchanged; only the sweep values changed, based on what
Exp 4.1/exp41_pilot showed:

| knob | old | new | why |
|---|---|---|---|
| feature selection | top-AUC | top-F1 (val-select/test-confirm) | §3 — AUC picked a linker proxy |
| `alphas` | 0.5,1,2,4,8 | **1,2,3,4,6** | 0.5 barely moves off baseline loss (0.755 vs. 0.869); 8 is already destroyed pre-generation (loss 19.4) |
| `n_sequences` | 15 (pilot) / 50 (exp41) | **64** | n=15 can't distinguish a ~5% vs ~15% concept-hit rate (arXiv:2502.09135's own top-1-vs-top-2 numbers) |
| `mask_fraction` | 1.0 (pilot) | **0.15** | full remask every round can't let a locally-built motif persist into the next round |
| `n_rounds` | 8 (exp41) / 20 (pilot) | **24** | cheap to raise now that each round perturbs less |
| `t_start` | 0.5 (hardcoded default, never tuned) | *picked by `--t-start-pilot`* | the script already implements a `{0.3,0.5,0.7}` pilot sweep; neither prior run actually invoked it |

## 6. Exp 4.1c — results

Ran on MN5: t_start pilot (job 44541009) then the main sweep (job 44541070),
`runs/uniref50_500m_4096_d24_steering/steering_exp41c/`. Both finished well inside
acc_debug's 2h cap (no qos/time override needed in the end).

**t_start pilot** (3 t_starts × 8 samples, mid-alpha=3.0): t_start=0.5 gave the
lowest mean pseudo-perplexity (15.1, vs. 18.1 @0.3 and 15.5 @0.7) — it confirms
the default both prior runs already used, rather than overturning it. Used
`--t-start 0.5` for the main sweep.

**Feature selection actually changed the pick.** The F1-based re-rank landed on
**features 6158 and 4421** (val/test F1 ≈0.12/0.09 and ≈0.12/0.09) — nothing like
the old AUC pick (7033, AUC 0.952). Lower-looking numbers, but F1 and AUC aren't
on the same scale, so that's not a regression signal by itself; the peak-residue
check below is the real test.

**Peak-residue validity check — the fix holds.** Across all 640 finished
sequences, `target_feature_peak_residue`:

| residue | C | D | V | H | L | R | G | I | E | other |
|---|---|---|---|---|---|---|---|---|---|---|
| share | 13.9% | 12.2% | 11.6% | 9.1% | 7.2% | 7.2% | 6.9% | 6.2% | 5.5% | 20.2% |

**Cys is now the single most common peak residue, and His shows up at 9.1%**
(0% for the old AUC pick). C+H combined = 23.0%, well above the ~10% two-letter
base rate. Still not overwhelming enrichment (D and V, not obviously
motif-related, are close behind C), but this is a categorically different
result from §3's 78.8% R/E/K-and-zero-His — the F1-selected features are
plausibly reading *something* Cys/His-related, not purely a linker-composition
proxy.

**Concept score is no longer uniformly zero.** Strict C2H2 regex: **4/640
(0.6%)**; loose regex: **31/640 (4.8%)**. Both still far short of
arXiv:2502.09135's own 1.7%/13% (top-1/top-2), but no longer a flat null. The
per-(alpha, corrected) breakdown:

| alpha | corrected | pppl | diffusion_loss | strict hits | loose hits |
|---|---|---|---|---|---|
| 1 | naive | 17.19 | 0.709 | 0/64 | 0/64 |
| 1 | GLP | 16.20 | 0.749 | 0/64 | 1/64 |
| 2 | naive | 17.92 | 0.712 | 0/64 | 1/64 |
| 2 | GLP | 17.34 | 0.728 | **1/64** | 6/64 |
| 3 | naive | 17.93 | 0.690 | 0/64 | 4/64 |
| 3 | GLP | 17.19 | 0.730 | **1/64** | 5/64 |
| 4 | naive | 17.82 | 0.704 | 0/64 | 3/64 |
| 4 | GLP | 16.97 | 0.743 | **2/64** | 9/64 |
| 6 | naive | 17.00 | 0.724 | 0/64 | 0/64 |
| 6 | GLP | 17.29 | 0.733 | 0/64 | 2/64 |

Two real, checkable findings here, both small-n but internally consistent:

- **All 4 strict hits, and the majority of loose hits (23/31), occurred under
  `corrected=True`; zero naive (uncorrected) sequences ever hit the strict
  regex**, at any alpha. That's the qualitative direction the whole thesis
  predicts — GLP-correction helping the concept manifest — even though n per
  cell is far too small (1–2 strict hits) to claim significance.
- **GLP-correction is also more natural on average at every alpha except 6**
  (e.g. alpha=4: pppl 16.97 corrected vs. 17.82 naive), consistent with the
  Pareto framing, not just a lucky coincidence with the concept hits.
- Alpha=6 is the outlier where correction stops helping on either axis (pppl
  *worse* than naive, no strict hits) — plausibly past the point the SDEdit
  cleanup can undo without erasing the clamp's signal along with the distortion.

**The rescue-metric fix produces a sane, self-consistent number now.**
`pareto_rescue_fraction` = 1% of 316 comparable points — which is exactly what
falls out of the raw counts above (all naive strict scores are 0, so a
matched-naturalness naive comparator's `best_naive` is always 0; only the 4
corrected points with `concept_score>0` can clear that bar, giving ≈4/316 ≈ 1%).
Contrast with exp41_pilot's vacuous 29% (§3) — this 1% is a real signal, just a
small one, not an artifact of the old fallback.

Off-manifold diagnostic (Part 0) still behaves correctly with the new features
and alpha grid — loss rises monotonically (baseline 0.869 → 1.591 → 2.677 →
4.600 → 8.049 → 17.645 @ alpha 1/2/3/4/6), confirming the clamp mechanism itself
is unaffected by the feature-selection change.

**Verdict:** the F1-based feature-selection fix is real and load-bearing — it
moved peak-residue identity from "clearly wrong" (0% His) to "plausibly right"
(9.1% His, Cys the top residue) and took the concept-hit rate off an
unambiguous 0/590 to a small but nonzero, correction-favoring 4/640. It did
**not** reproduce arXiv:2502.09135's headline hit rates (1.7%/13%) — this SAE's
zinc-finger features are evidently weaker/less separable than theirs, or C2H2 in
`facebook/esm2_t6_8M_UR50D`'s layer-4 residual stream is a harder target than in
whatever model/layer that paper used. Whether this effect size is worth building
the paper's steering claim on is a judgment call, not something this run
settles — the direction is right, the magnitude is not yet compelling.

## 7. Suggested next steps for exp41c (superseded by §12 for the current state)

- **n is still small for the events that matter.** 1–2 strict hits per cell
  means every ratio above is one generation away from doubling or vanishing.
  If the effect is worth chasing further, the next lever is raising
  `n_sequences` at just the alphas that showed hits (2/3/4), not a uniform
  sweep.
- **Alpha=6 both underperforms and adds cost** — worth dropping from the next
  grid in favor of finer resolution between 2 and 4, where all the action is.
- The peak-residue enrichment (23% C+H) is suggestive but not decisive; a
  proper validity check would look at whether the *specific spacing* the
  clamp's high-activation positions fall into resembles C2H2's Cys-X(2-4)-Cys
  pattern, not just residue identity in isolation — not implemented here.

## 8. `run_steering.py` v2 — Exp A/B split

`run_steering.py` was rewritten around `glprot_steering_spec.md` v2 into two
separate experiments sharing Part 0 (off-manifold diagnostic) and Part 3
(Pareto/three-regime/rescue) infrastructure but otherwise deliberately not
mechanically identical — see `docs/gps.md` section 3.2 for the
current-state description, or the module docstring for the exact spec:

- **Exp A** (`--experiment A`, out-dir `steering_sae_zinc[_variant]`) — SAE-feature
  intervention on the zinc-finger features from §2-6 above, now with a choice of
  `--sae-intervention clamp` (hard-set, the old behavior) or `scale_shift`
  (`z* = a·z + b`, Villegas Garcia & Ansuini Eq. 7-8).
- **Exp B** (`--experiment B`, out-dir `steering_diffmean_hydro`) — new: diff-of-means
  steering on hydrophobicity (GRAVY), following Huang et al. (arXiv:2509.07983)
  §4.1.1. Real held-out low-GRAVY sequences as init (not random-AA), 10%-mask
  partial refinement, paired naive-vs-corrected design by `init_sequence_id`.
  Needs `scripts/build_property_contrast.py` (auto-built on first run; was
  `build_gravy_contrast.py` before the charge/instability properties were added).

Both experiments' outputs now live under
`runs/uniref50_500m_4096_d24_steering/steering_<name>/` (this run replaced the
older `uniref50_500m_4096_d24_steering` config path used for §2-6's runs — check
`launches.jsonl` in that run dir for the exact job IDs/args behind any number
below).

## 9. Exp A scale-shift — results: worse than plain clamp, not a partial win

Job 44578361 (`steering_sae_zinc_scaleshift`): same F1-selected features as
§6's `exp41c` (6158, 4421 — the pair that got 4/640 strict C2H2 hits under plain
clamp), now via `--sae-intervention scale_shift --shift-b 10`,
`alphas=2,5,10,20,30`.

**Off-manifold diagnostic saturates immediately and never moves again:**

| alpha | baseline | 2 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|---|
| mean diffusion loss | 0.869 | 43.95 | 43.95 | 44.01 | 44.18 | 44.16 |

`diagnostic_A_monotonic: false` — a ~50x jump at the *lowest* alpha tested,
flat for the next order of magnitude. The additive `b=10` dominates; `a`
barely matters once it's added, so the whole alpha sweep is exploring one
already-destroyed region rather than a graduated one.

**Zero strict C2H2 hits across all 1200 sequences** (600 naive + 600
corrected; loose-regex hits 0-4/100 per cell, no trend, no correction
advantage) — worse than `exp41c`'s 4/640 with the *identical* features.
Sequences aren't degenerate by the §10 criteria below (homopolymer run ~2,
unique-AA ~16 in every cell) — this is a real null, not a collapse artifact:
the intervention lands in a region that still decodes to fluent-looking
protein but is nowhere GLP has ever seen, and never produces the concept.

**Verdict: `scale_shift` with `b=10` is a strictly worse intervention choice
than `clamp` for this target**, not an alternative worth keeping alongside it.
`b=10` was never validated against the feature's natural activation scale
before this run — see §12.

## 10. Exp B diff-of-means/GRAVY — results, and two rounds of a naturalness-metric artifact

Jobs 44578271/44578326 (`steering_diffmean_hydro`): 15 held-out low-GRAVY
sequences, `alphas=0,0.05,0.25,0.5,1,2,5,20`, naive vs. GLP-corrected, paired by
`init_sequence_id`.

**Off-manifold diagnostic behaves correctly** — loss rises monotonically with
alpha (0.869 baseline -> 0.863 @0.05 -> 0.869 @0.25 -> 0.885 @0.5 -> 0.953 @1 ->
1.140 @2 -> 1.737 @5 -> 3.181 @20).

**First pass (raw CSV) looked like a clean win for GLP-correction at every
alpha, but the Pareto plot told a different story:** naive's mean trajectory
sat up-and-left of (i.e. dominating) GLP-corrected's, driven entirely by
naive's alpha=20 point (mean pppl 3.5, mean ΔGRAVY 3.9). That point turned out
to be sequence collapse: 13/15 of naive's alpha=20 rows are dominated by a
single homopolymer run (mean max-homopolymer-run 13.3 vs. ~3 everywhere else,
mean unique-AA-count 12.9 vs. ~19 everywhere else). Pseudo-perplexity scores
a repetitive sequence as artificially *more* natural — it's trivially
self-predictable, not actually fluent — so this one degenerate cell was
dominating both the Pareto plot and `pareto_B_rescue_fraction` (the naturalness-
matched comparator for nearly every corrected point).

**Second pass (composition-aware filter) found the same failure mode is not
naive-only.** `unique_aa_count`/`max_homopolymer_run` alone miss sequences that
interleave a dominant residue with occasional others rather than running it
solid — caught instead by overall composition (any one amino acid making up
>=30% of the sequence; random 20-AA composition is ~5%). Checking that
revealed **GLP-correction itself, not just naive at high alpha, degenerates
sequences** — and specifically, that at alpha=5 it is *correction* causing the
collapse, not the raw clamp:

| alpha=5, `init_sequence_id=8` | pseudo-perplexity | delta-GRAVY | sequence |
|---|---|---|---|
| naive | 14.8 | 1.78 | `MWTIDVGKAFLAHLKLHVGLAKLLVLKSLPLSCRLLLSKFDEILTFCRNLLLAAEPGVDDYGLKLVEFHVKAVMLFGLVLFCIGLVLGIRSLCDSSAACGVKTRLVAFSLPASLQLAALKQVLRERGLLLL` |
| GLP-corrected | 5.5 | 3.61 | `MLLTLGLLVLAVILLLLLLVKPLLLTELLLLLLLSLVLSPLVFPVSLPGLLAVLLLLVKLLVPLVPVVVSVLLLVLLLVDLLFLLLVLVPVLLLGLDVALVLGVLLVLLLLLLLLLPFLLLLVPLTLVLFL` (55% Leucine, runs of 9+) |

At alpha=5, naive stayed clean (15/15 pass the filter, Leu-fraction 0.12-0.26,
pppl 12-17) while GLP-correction collapsed 13/15 sequences into Leucine
homopolymers (Leu-fraction 0.22-0.55, pppl as low as 5.3). Correction is
supposed to pull off-manifold points *back toward* realistic proteins; here it
is doing the opposite. At alpha=20 both arms collapse (0/15 naive, 1/15
corrected pass) — there the raw clamp itself is already too strong for
anything to survive, a different (and expected) failure mode.

**With the composition filter applied and alphas 5/20 dropped** (fewer than 5
clean samples in one arm — too few to trust a mean; still present in the CSV,
just excluded from Part 3 analysis, see `is_degenerate_sequence` in
`run_steering.py`), the six remaining alphas (0, 0.05, 0.25, 0.5, 1, 2) show a
consistent, real win:

| alpha | n(naive,corr) | naive pppl / dGRAVY | corrected pppl / dGRAVY |
|---|---|---|---|
| 0 | 15,14 | 15.03 / 0.40 | 13.86 / 1.35 |
| 0.05 | 14,14 | 15.01 / 0.12 | 12.19 / 1.39 |
| 0.25 | 14,15 | 13.85 / 0.37 | 12.40 / 1.54 |
| 0.5 | 14,11 | 15.06 / 0.35 | 11.34 / 1.73 |
| 1 | 14,11 | 14.95 / 0.36 | 12.47 / 1.71 |
| 2 | 15,9 | 14.64 / 0.28 | 11.21 / 2.08 |

GLP-corrected beats naive on *both* naturalness (lower pppl) and concept score
(higher dGRAVY) at every one of these six alphas — not a tradeoff. Paired
Wilcoxon (by `init_sequence_id`) is significant at all six (p <= 0.004,
n=9-14 pairs; mean paired delta +0.93 to +1.87 dGRAVY in favor of correction).

`pareto_B_rescue_fraction` (naturalness-matched, corrected beats best
naturalness-matched naive) is now **0.68 (52/77 comparable)** — up from
~0.01-0.02 pre-filter, where the metric was being sabotaged by exactly the
degenerate rows above. Three-regime breakdown (naive diffusion-loss terciles,
cutpoints 0.700/0.764): rescue fraction is 0.50 (safe, n=2 comparable — thin),
0.235 (transition, n=17), 0.818 (broken, n=55) — rescue is strongest in the
most-off-manifold naive bucket, weakest in the middle one.

**Caveat carried over from the original interpretation:** even the alpha=0 arm
(no clamp at all, `diffmean_clamp`'s algebraic no-op) shows correction raising
dGRAVY (paired delta +0.93, p=0.0001) — `corrected=True` always runs the SDEdit
pass regardless of alpha, so part of every alpha's win is SDEdit alone pulling
these deliberately-low-GRAVY held-out sequences toward the training
manifold's typical (higher) GRAVY, not an alpha-dependent steering-rescue
effect specifically. The alpha 0.05-2 deltas (1.2-1.9) exceed this alpha=0
baseline (0.93), so there is a real incremental effect on top, but a citable
version of this result should report deltas net of the alpha=0 control, not
the raw per-alpha numbers above.

## 11. Fixes applied to `run_steering.py`

- **`is_degenerate_sequence(row, min_unique_aa=8, min_homopolymer_run=8,
  max_single_aa_fraction=0.30)`** — excludes collapsed/low-complexity rows from
  Part 3 analysis only (Pareto plot, three-regime breakdown, rescue fraction,
  paired Wilcoxon); the raw row stays in the written CSV. Composition check
  (>=30% one amino acid) added after the homopolymer-run/unique-AA check alone
  was shown (§10) to miss corrected-arm degeneracy that interleaves the
  dominant residue instead of running it solid. Wired in for both experiments
  right before the `is_a` branch that calls `pareto_exp_a`/`pareto_exp_b` /
  `three_regime_breakdown`; excluded-row count logged to `run.log_summary` as
  `n_degenerate_excluded`.
- Applying this to the existing `steering_diffmean_hydro` run's artifacts
  (without re-running the GPU job): `pareto.png` was regenerated with alphas
  5/20 dropped (originals kept as `pareto_unfiltered.png`), and
  `metrics/summary.json` was recomputed on the clean rows (original kept as
  `summary_unfiltered.json`). `steering_sae_zinc_scaleshift`'s artifacts were
  **not** regenerated — only 3/1200 rows are flagged there and the result is
  already a flat 0/1200 strict hits either way, so it doesn't change anything.
- Not yet done: an equivalent redraw for the *plot's readability* itself (mean
  ± SEM trajectories with naive->corrected arrows per alpha, no per-sample
  scatter clutter, excluded points dropped from the figure rather than shown
  grayed-out) was done ad hoc for this conversation but the plotting code in
  `pareto_exp_b`/`pareto_exp_a` itself still draws the old dense-scatter style
  — worth porting the arrow/SEM version back into the script if it's kept.

## 12. Suggested next steps (superseded by §13)

**Exp B (diff-of-means/GRAVY) — where the signal is:**
- **Isolate whether alpha=5's collapse is `glp_correct` itself or the 30-round
  masked-Gibbs loop compounding it.** Run `glp_correct` once on an
  alpha=5-clamped held-out activation (same shape as the Part 0 diagnostic,
  no generation loop) and check composition directly, vs. turning on
  `--log-round-diagnostics` (writes `round_property.csv`, `round_gravy.csv` in
  runs predating the multi-property generalization) for a small alpha=5
  pilot to see which round it tips over in.
- **Fill in the alpha grid between 2 and 5** (e.g. 3, 4) — naive stays clean at
  5 but corrected doesn't, so the breakdown is likely a sharp threshold, not
  gradual; worth finding before calling "alpha 0-2" the paper's operating
  envelope.
- **Re-run `--t-start-pilot` for Exp B specifically** (`t_start=0.5` was picked
  for the old zinc-finger experiment and reused here by default, never
  re-validated for GRAVY/diff-of-means) — a smaller `t_start` adds less noise
  before the reverse pass, which may keep correction from having enough room
  to wander into the Leucine attractor at higher alpha.
- **Report the headline numbers net of the alpha=0 control** (§10's last
  caveat) rather than the raw per-alpha paired deltas, for anything citable.

**Exp A (SAE scale-shift/clamp on zinc-finger) — lower priority, weaker
signal even before this run:**
- `scale_shift`'s `--shift-b 10` was never tuned against the feature's natural
  activation scale before this run destroyed the whole alpha range; worth a
  quick sweep of smaller `b` (or `b=0`, scale-only) before concluding
  `scale_shift` itself (not just this `b`) is the wrong idea.
- §7's still-open items (raise `n_sequences` at the alphas that showed hits
  under plain `clamp`, drop alpha=6, check C2H2 spacing not just residue
  identity) remain open and untouched by this run.

---

## 13. Exp B rebuilt: bidirectional, folded, and re-measured (2026-08-17/18)

The single largest revision of Exp B so far. §10's headline — "GLP-correction
improves naturalness *and* concept strength together" — **does not survive**.
The concept-strength half survives and is now much better evidenced; the
naturalness half was an artifact of the metric. Details below, with the
numbers each claim rests on.

### 13.1 Infrastructure that was broken

Seven bugs, all fixed and committed:

1. **Steering could not run at all** from the `crg562661` checkout — InterPLM's
   `sae/intervention.py` targets an older `nnsight` API (`.input[0][0]`,
   `.save().value`). Fixed as a vendored patch (`patches/`, applied by
   `scripts/apply_interplm_patches.sh`); **re-run it after any
   `git submodule update`** or generation dies with an `expand()` shape error.
2. **Figures never reached `figures/`** — `save_fig` wrote to the run-dir root.
3. **Every Exp B run shared one metrics/figures directory.** `RunLogger`
   redirects on `basename(out_dir)`, which was a fixed leaf, so each run
   silently clobbered the previous one's `summary.json` and plots. Fixed by
   requiring a unique `--exp-name`.
4. `--t-start-pilot` only ran at the mid alpha, so it could not separate the
   correction's own drift from the steering gain — it would have selected the
   *worst* available `t_start`.
5. Part 0 never tested the correction operator on its own.
6. `%`-of-excess-recovered divided by ~zero at small alpha (printed −1294%).
7. The fold stage's rate timer included the model load (mis-sized runs 2×).

### 13.2 The correction has its own concept drift — subtract it

At alpha=0 the two arms differ **only** by whether `glp_correct` ran
(diffmean steering at alpha=0 is an exact identity), yet:

| alpha=0 drift (ΔGRAVY) | up (low-GRAVY starts) | down (high-GRAVY starts) |
|---|---|---|
| naive (Gibbs only) | +0.347 | **−0.282** |
| GLP-corrected | +1.145 | **+0.536** |

Mechanism: SDEdit drives Leu 7.1→18.0% and Val 5.1→13.6% (~2× natural
abundance); L+V alone are 57% of the drift. It is **not** regression to the
mean — the naive arm flips sign from high-GRAVY starts while the corrected arm
stays positive, i.e. the correction carries a **fixed hydrophobic bias**. The
up-only design could not have distinguished these.

That drift was 65–97% of the corrected arm's raw ΔGRAVY at every alpha ≤ 2, so
**never quote the raw corrected-vs-naive gap**; quote `steering_attributable`
(each arm differenced against its own alpha=0 run, per init sequence).
Replicated independently at 5 rounds/T=0.5 (+0.454 up, +0.278 down).

### 13.3 Bidirectional steering (the headline)

Steering the same vector both ways — `--directions up,down`, held-out
high-GRAVY starts carved out of the high quartile before the vector is built —
is far stronger evidence than one rising curve, because a direction-independent
artifact pushes both trajectories the same way and cancels.

Divergence (up − down of the attributable effect, unpaired Mann–Whitney; the
two directions use different sequences so a paired test would be wrong):

| alpha | naive | GLP-corrected |
|---|---|---|
| 0.5 | +0.010 (p=0.98) | **+0.551 (p=1.1e-05)** |
| 1 | +0.112 (p=0.23) | **+0.969 (p=6.6e-10)** |
| 2 | +0.077 (p=0.44) | **+1.581 (p=2.4e-13)** |
| 5 | +1.400 (p=1.4e-10) | **+3.382 (p=2.4e-13)** |

Corrected is significant from alpha=0.5; naive only from alpha=3. Gated and
ungated (no degeneracy filter) agree to ~1%, so the result does not depend on
the quality gate. Symmetry is close to perfect at alpha=2 (up +0.785, down
−0.796).

### 13.4 `t_start` = 0.7 for Exp B, and the alpha=5 "breakdown" was its artifact

A 7-point pilot at n=15 (`--t-start-grid 0.2..0.8`) found 0.5–0.6 to be a
pathological band: highest drift, +11pp composition damage, and — the tell —
the *best* pseudo-perplexity. 0.7 has the strongest and most reliable
attributable gain (+0.43, p=1e-4) at a composition cost indistinguishable from
zero. On the full sweep, 0.5 → 0.7 dropped degenerate output **26% → 7.7%**,
took alpha=5's usable corrected rows from **2 → 14**, and made the
dose-response monotone through alpha=5. §10's "unresolved failure mode of the
correction at alpha=5" was a `t_start` artifact, not a property of steering.

Separately, Part 0 now applies one SDEdit pass to clamped activations with **no
generation**: it recovers **89–95%** of the clamp's excess diffusion loss even
at alpha=20. So SDEdit handles heavily-clamped activations fine; the collapse
was the masked-Gibbs loop compounding.

### 13.5 The naturalness claim fails, and why

ESMFold2 (`scripts/fold_steering_outputs.py`, separate Python 3.12 venv,
resumable) gives pLDDT/pTM. Three findings, in order of importance:

**(a) Both model-based naturalness metrics are gamed.** The sequences the
degeneracy gate rejects (64% Leu+Val) score:

| | pLDDT | pTM | pppl |
|---|---|---|---|
| rejected as non-protein | **81.0** | 0.452 | **5.46** |
| our clean output | 54.7 | 0.277 | 14.53 |
| natural ubiquitin | 80 | 0.74 | — |

Poly-L/V junk beats **real ubiquitin** on pLDDT and scores 3× "better" pppl
than our clean output (p ≤ 1e-6). On the larger bidirectional run pTM is merely
*indistinguishable* from junk (p=0.86), not better. **The methodological trap:**
on kept rows alone pppl correlates correctly with pLDDT (rho=−0.48, p=4e-17),
which reads as mutual validation — but that is computed after the gate removed
the rows that expose the shared bias. **Always check metrics on the rejected
rows too.**

**(b) On-manifold ≠ foldable.** GLP diffusion loss of the *finished* sequences
is 0.72–0.86 against 0.869 for real activations: everything we generate is
**more typical under GLP than real proteins are**, at half the foldability.
The manifold is one of activations, not structures; repeated sampling lands in
the distribution's bland middle; and the decode samples masked positions
independently, so local plausibility survives while joint (structural)
constraints do not. Note also that "on-manifold" measured by GLP's own
diffusion loss is GLP grading its own homework — the fold metrics are the
independent check and they disagree.

**(c) The decode loop, not GLP, costs foldability.** Folding the 80 natural
held-out starting proteins: pTM 0.373 (up set) / 0.629 (down set). The alpha=0
**naive** arm — no steering, no GLP — comes out at 0.275 / 0.319. Both arms
land in the same place (0.264 vs 0.276 pooled, n.s.), so this is the
masked-Gibbs protocol, not the correction.

**Baseline discipline:** compare against the held-out set the run actually
generates from. The pooled 0.501 average is wrong for a single-direction
comparison and makes light editing look damaging when it is not.

### 13.6 The quality gate is calibrated; do not tighten it on complexity

`scripts/analyze_sequence_complexity.py` implements SEG-style windowed Shannon
entropy (Wootton & Federhen; window 12, 2.2-bit trigger).

- **The gate is well calibrated.** Applied to the 80 natural starting proteins
  it rejects 3/80 (3.8%) — comparable to the 2.9% it rejects of our own
  output, so it is not tuned to target our failure mode. One constant was
  wrong: `min_homopolymer_run=8` rejected an ordinary protein with a run of 9,
  so it is now **12** (natural runs: median 3, p95 5.1).
- **Our generations are not low-complexity relative to real proteins**
  (min window entropy 2.059 vs natural median 2.126).
- **Do not adopt SEG's 2.2-bit trigger as a gate** — it would reject **75%** of
  the natural low-GRAVY starting proteins. It is a masking trigger for homology
  search, not a degeneracy test.
- **Never gate on complexity at all:** complexity is *affected by the
  treatment* (corrected arm's min entropy falls 2.09 → 1.73 from alpha=0 to 5,
  since steering toward hydrophobicity draws on a smaller sub-alphabet), so a
  complexity cut removes the successfully-steered sequences and biases the
  effect toward zero (alpha=2 divergence 1.59 → 0.93 at SEG's threshold).

Same lesson as pLDDT: **a quality measure the treatment changes must be an
outcome, never a filter.** Hence `pass_rate_*` in summary.json — "fraction of
generations that are non-degenerate AND above threshold", denominator = every
sequence generated, so degenerate output counts as failure rather than being
quietly dropped. Using pLDDT≥70 as a *filter* would keep 87% of the degenerate
sequences and 12% of the clean ones, taking a set from 8% to 38% junk.

### 13.7 Two defensible operating points

| | divergence @alpha=5 | pTM up / down (pure decode loop) | degenerate |
|---|---|---|---|
| 30 rounds, T=1.0 (`bidir_n40`) | **+3.38** | 0.275 / 0.319 | 2.7% |
| 5 rounds, T=0.5 (`t05_m10_r5`) | +1.56 | **0.332 / 0.435** | 3.4% |
| natural starting proteins | — | 0.373 / 0.629 | 0% |

Half the effect for meaningfully better structure and 6× less compute
(p=0.007 down, p=0.10 up). Neither reaches natural foldability: the naturalness
claim is **improved, not rescued**.

**A failed idea worth recording.** Huang et al.'s Algorithm 1 selects mutation
sites by relatedness (cosine similarity to the steering vector, their Eq. 4),
mutating the T *most opposed* residues; we mask uniformly at random.
Implementing theirs (`--mask-selection relatedness`) doubled the fraction of
protein preserved (12% → 25%) as predicted, **but cost ~6× of the steering
effect** (+0.969 → +0.171) with no significant foldability gain. Likely because
it targets exactly the residues ESM most resists changing, and our steering —
one layer, masked positions only — is too weak to move them, where they steer
every layer across all tokens. Not adopted; random masking is better for this
setup.

### 13.8 Mistakes made and corrected during this session

Recorded because each was caught by *checking* rather than reasoning, and the
same failure mode recurs:

1. Claimed the confound was "structural, not tunable" from 3 noisy points at
   n=8. It is tunable.
2. Nearly concluded pppl was validated by its correlation with pLDDT — computed
   on kept rows only (see §13.5a).
3. Overstated pTM as discriminating; the run's own test showed it is not.
4. Compared pilot results against the pooled 0.501 baseline when the pilots
   generate from the hydrophilic set alone (0.373).
5. **Recommended T=0.5 × 30 rounds as the operating point.** The pilot analyses
   never applied the degeneracy gate, and at that cell T=0.5 mode-collapses:
   8/15 non-proteins, composition distance 38 → 106, min entropy 0.98. Those
   collapsed sequences score *high* pTM, so without the gate it looked like the
   best cell in the grid.

The through-line: **degeneracy must be counted, never dropped**, in every
analysis including the quick ones.

### 13.9 Still open

- Exp A has never been re-run with any of the above.
- ~~The correction's own foldability cost~~ — **closed** by §14.5b: -0.012 pTM
  [95% CI -0.029, +0.005], p=0.43 over 235 paired comparisons. Not established,
  and bounded to be small.
- We steer one layer (hook parity with the SAE forces this) and apply the edit
  only at mutated positions; Huang et al. do both across all layers/tokens.
  That is the untested deviation, and the likely reason relatedness selection
  failed here.
- Neither operating point reaches natural foldability.

---

## §14 Extending to charge and instability (2026-08-18)

Banerjee et al. steer three biochemical properties — hydrophobicity, charge and
instability. Only hydrophobicity had been run here. This section records the
design of the extension; **no charge or instability run has been executed yet**,
so nothing below is a result.

### 14.1 What changed in the code

`glp_plm/eval/steering_properties.py` is now the single registry of steerable
properties. `scripts/build_gravy_contrast.py` became
`scripts/build_property_contrast.py --property {gravy,charge,instability}`, and
`run_steering.py` grew `--property`. Each property gets its own out-dir leaf
(`steering_diffmean_{hydro,charge,instability}_<NAME>`), contrast file
(`<property>_contrast.json`) and CSV (`expB_diffmean_<property>.csv`); the GRAVY
names are unchanged, so the archived runs stay readable.

### 14.2 The four methodological decisions

**1. Charge is steered per residue, not net.** Net charge is a *sum* over
residues, so ranking proteins by it ranks them substantially by length, and a
diff-of-means vector built on that contrast would encode "long" as much as
"cationic". GRAVY is already a per-residue mean and the instability index is
already length-normalized (10/L times a dipeptide sum), so charge was the only
one that needed fixing. Net charge is still recorded per sequence; since
masked-Gibbs never changes length the two are proportional within an init, which
is the unit every effect estimate is paired on.

**2. The length confound is measured on every build.** Even with a normalized
score, a residual length difference between the two contrast sets can survive.
`build_property_contrast.py` reports the gap in pool-SD units and warns above
0.25; `--match-length` forces the two sets onto a shared length distribution by
a stratified draw. Left off by default so the GRAVY vector is not silently
changed — **decide it from the reported gap, per property**.

**3. Every generation is scored on every property.** The CSV carries
`delta_gravy`, `delta_charge`, `delta_instability` and `delta_net_charge`
regardless of which was steered. This is what makes
`scripts/analyze_property_specificity.py` possible: a 3×3 matrix of steered vs
measured, in natural-SD units. An off-target column that was never written
cannot be recovered without regenerating, which is why it is unconditional.

The matrix is read at **matched on-target effect** by default (`--match-on effect`), not
at a shared alpha: comparing off-target numbers taken at different on-target strengths
penalises whichever property happened to be pushed hardest, which is a property of the
grid rather than of the direction. Alphas where the grid does not bracket the target are
flagged as unmatched rather than quietly used. `--match-on alpha` gives the
matched-perturbation reading instead.

The matrix' second panel subtracts the *natural* coupling. The properties are
correlated in real proteins, and the contrast build now stores that correlation matrix
from the UniRef50 pool. A faithful direction should reproduce the coupling; only the
residual is evidence of an unspecific vector. Reading a raw off-diagonal cell as
"leakage" would mistake protein chemistry for a defect in the method.

**The coupling is now measured, and it is not the one anyone assumes.** On the shared
5,790-sequence UniRef50 pool: GRAVY x instability r = -0.348, charge x instability
r = +0.160, and GRAVY x charge r = **-0.030** — essentially zero. The intuition that
"charged residues are hydrophilic, so charge and GRAVY must anti-correlate" is wrong for
*net* charge per residue, because a protein rich in both Lys and Glu is strongly
hydrophilic with near-zero net charge. That makes hydrophobicity and charge close to
orthogonal axes here, so leakage between those two is genuinely informative rather than
expected; hydrophobicity and instability are the pair where coupling has to be subtracted
before an off-target number means anything. Length correlates |r| <= 0.053 with all three,
confirming the per-residue normalization.

**4. Alpha is not comparable across properties in raw mode.** `h + alpha*v`
rotates `h` by an angle set by `alpha*||v||/||h||`, and the three vectors have
different norms, so a shared alpha grid means three different perturbation sizes.
`--alpha-mode relative` reinterprets alpha as the fraction of `mean||h||` added
along `v/||v||`, using the `mean_act_norm` the contrast build now records. Raw
stays the default (it is what every existing run used); **a cross-property
comparison must use `relative` for all three**, including a re-run of
hydrophobicity.

### 14.3 Why instability is the most informative of the three

GRAVY and charge are both linear in amino-acid composition. The SDEdit
correction's own drift is *also* compositional (Leu/Val enrichment, §13.2), so on
those two targets a compositional artifact and a real steering effect are the
same kind of object, separable only by the alpha=0 differencing and the
bidirectional design.

The instability index is a sum over **dipeptides** (Guruprasad's DIWV table), so
it is not a function of composition alone. A compositional artifact cannot
produce it directly. `analyze_steering_confound.py` now decomposes whichever
property the run steered into its own components — residues for GRAVY/charge,
dipeptides for instability — so "did the gain come from a broad shift or from
stacking a few high-weight dipeptides?" is answerable. DIWV values span −15.9 to
+58.3, so a handful of dipeptides *can* move the index a long way: that check is
not optional for this target.

### 14.4 Expected failure modes, stated in advance

- **Charge should collapse into homopolymers sooner than GRAVY did.** Steering
  hard toward cationic drives poly-K/poly-R, toward anionic poly-E/poly-D — which
  is exactly what `is_degenerate_sequence` rejects. Expect a higher degenerate
  rate; report it as an outcome (`pass_rate_*`), never filter on it (§13.5b).
- **The correction's alpha=0 drift will differ per property.** Leu/Val enrichment
  depletes charged residues, so the drift should push |charge| *down*. It has to
  be measured per property; `steering_attributable` already handles it, but the
  sign and size are not transferable from the GRAVY run.
- Nothing about the decoding-loop foldability cost (§13.6) is property-specific,
  so both new properties inherit it. The naturalness claim is not expected to
  come out differently.

### 14.4a Bugs found in review before the first run

Recorded because all four were the kind that produce a plausible number rather than a
crash:

1. **Composition decomposition weighted residues, not sequences.** `mean_i score(s_i)`
   decomposes over the mean of per-sequence frequencies; pooling all residues into one bag
   weights long proteins more, so the components no longer summed to the effect they
   explained (error +0.0022 GRAVY on a mixed-length set). Invisible whenever the sequences
   share a length, which is why the original single-sequence test passed.
2. **Length-matched draws were length-ordered.** `_length_matched_draw` assembles indices
   bin by bin and the caller splits the draw by position, so the held-out starts got the
   shortest proteins — a length confound between the starts and the vector, introduced by
   the fix for the length confound between the contrast sets. Now shuffled, and both sides
   are capped at the shared per-bin capacity so their length distributions are identical by
   construction rather than approximately.
3. **`--match-on effect` could select alpha=0.** The neutral alpha is the no-steering
   control; leaving it in the candidate set let a property whose grid overshoots the target
   "match" at zero steering, producing an all-zero row that reads as perfect specificity.
4. **The specificity matrix standardized by the held-out starts.** Those are drawn from
   opposite quartiles of the *steered* property, so their pooled SD is bimodal and inflated
   for exactly that property — shrinking the diagonal, i.e. understating on-target
   specificity. Now standardized by the UniRef50 pool SD, recorded at build time.

Also fixed: `analyze_steering_confound.py` used a homopolymer threshold of 8 where
`run_steering.py` uses 12, so it analysed a smaller row set than the summary.json numbers
it prints beside them, contradicting its own docstring.

### 14.5 First results (2026-08-18, jobs 44772569 / 44773025-27)

Contrast build: one shared 5,790-sequence UniRef50 pool, length gaps +0.13 / -0.03 / -0.13
pool SD (all under the 0.25 threshold, so **`--match-length` was not needed** and the full
contrast separation of +2.37..+2.51 pool SD is kept). Three runs at
`--alpha-mode relative`, grid `0,0.032117,...,0.642336` chosen so hydrophobicity maps onto
its canonical raw grid 0/0.25/0.5/1/2/3/5. 1,120 generations each, 30 rounds, T=1.0,
t_start 0.7, n=40 starts per direction.

**The hydrophobicity run is an exact replication.** Divergences +0.248/+0.552/+0.969/
+1.581/+2.508/+3.382 against the canonical +0.25/+0.55/+0.97/+1.58/+2.51/+3.38; alpha=0
drift +1.145/+0.536 against +1.15/+0.54; degenerate 30/1120 = 2.7% against 2.7%. Relative
mode is a pure re-parameterization, as intended.

**The efficacy claim holds for all three properties.** The corrected arm separates the two
directions from low alpha; the naive arm is indistinguishable from zero until high alpha:

| property | corrected divergence @ alpha=0.257 | in pool SD | naive @ same alpha |
|---|---|---|---|
| hydrophobicity | +1.581 GRAVY (p=2.4e-13) | 3.46 | +0.077 (p=0.44) |
| charge | +0.216 charge/res (p=1.9e-14) | 3.61 | +0.055 (p=0.02) |
| instability | +25.0 index (p=7.4e-9) | 1.59 | +5.3 (p=0.19) |

Charge is steered as strongly as hydrophobicity. Instability moves about half as far,
which is the expected direction for a dipeptide (order-dependent) target under a
composition-shifting intervention.

**Prediction that failed:** §14.4 predicted charge would collapse into homopolymers sooner
than GRAVY (poly-K/R, poly-E/D). It had the *lowest* degenerate rate of the three: 1.9%
against 2.7% for GRAVY and 2.1% for instability.

**The specificity matrix** (matched on-target effect ~1 SD, corrected arm; rows steered,
columns measured, natural SD units):

| steered \ measured | GRAVY | charge | instability |
|---|---|---|---|
| gravy | **+1.21** | -0.03 | +0.07 |
| charge | -0.18 | **+0.67** | +0.60 |
| instability | -0.54 | +0.08 | **+0.86** |

Hydrophobicity is almost perfectly specific. The other two leak: charge moves instability
nearly as much as it moves charge, and instability moves GRAVY by -0.54. After subtracting
the natural coupling the residuals are gravy->instability +0.49, charge->instability +0.49,
instability->gravy -0.24, charge->gravy -0.16. Note the sign on the first: nature says
raising GRAVY should *lower* instability (r=-0.35), and our GRAVY steering leaves it
slightly up — i.e. it reaches the target property without the stabilization that naturally
accompanies it. Read as evidence, not proof: the coupling is observational and an
intervention is not obliged to reproduce it.

**The alpha=0 correction drift is ONE fixed compositional bias seen through three lenses —
and the third is a null control.** At alpha=0 the corrected arm's composition shifts
L +5.9pp, V +5.4pp, E -2.8pp, K -2.4pp, R -1.6pp, D -1.6pp (the naive arm moves nothing by
more than 0.7pp). Project that onto each property:

| property | naive up / down | corrected up / down | fixed bias (corrected - naive) |
|---|---|---|---|
| hydrophobicity | +0.347 / -0.282 | +1.145 / +0.536 | **+0.798 / +0.818** (+1.77 SD) |
| charge | +0.055 / -0.039 | +0.063 / -0.071 | +0.008 / -0.032 (-0.20 SD) |
| instability | +14.99 / -15.48 | +4.66 / -27.13 | **-10.33 / -11.65** (-0.70 SD) |

A fixed bias adds the same amount from both starting sets; mean reversion flips sign and
cancels in the difference. GRAVY and instability both show a fixed bias, equal from both
sets to within 3% and 12% respectively — and their signs are what Leu/Val enrichment
predicts (most hydrophobic residues; stabilizing in the DIWV table). Charge shows none,
which is also predicted: the correction sheds positive (K+R, 4.0pp) and negative (E+D,
4.4pp) charge in near-equal measure, so they cancel. The naive arm is clean, near-symmetric
mean reversion on all three.

This is the strongest evidence yet for the §13.2 account, because it includes a case where
the mechanism predicts *no* effect and none is found. The alpha=0 confound is not a quirk
of hydrophobicity; it is a measurable property of the SDEdit operator with a per-property
signature that can be predicted in advance.

### 14.5a The instability gain is compositional — the order test comes out negative

Instability was included because it is the one target a purely compositional artifact
cannot produce *directly* (§14.3). Running the test says the **steering** is compositional
too, which is a different and more interesting finding than the one it was meant to guard
against.

Every sequence splits exactly into a composition-determined part and an order excess,
using the closed form for the expected index over permutations of its own residues
(`scripts/analyze_instability_mechanism.py`; verified against exhaustive enumeration and
50k shuffles). Splitting the steering-attributable divergence at the top alpha:

| arm | total | composition | order excess | order share |
|---|---|---|---|---|
| corrected | +64.93 (p=4.2e-14) | +61.27 (p=2.1e-14) | +3.65 [95% CI −1.10, +8.41] (p=0.10) | 6% [−2%, 13%] |
| naive | +17.01 (p=5.5e-05) | +19.21 (p=8.1e-07) | −2.19 [95% CI −7.54, +3.15] (p=0.68) | — |

So **at most ~13% of the effect is order-specific**, and the point estimate is 6%. This is
a bounded null, not an underpowered one.

The composition change says what actually happened. Steering up enriches R +8.7pp,
P +7.5pp, S +7.5pp and depletes V −5.9, L −5.7, F −2.6, I −2.5; steering down mirrors it.
The "top dipeptides" (RR, RS, SP, SS, SR, RP, PS, PP) are simply every pair formable from
{R, S, P} — they are a readout of composition, not of targeted adjacencies. That is also
why the concentration statistic (5 dipeptides for 50% of the positive contributions) is
not evidence of order targeting: three enriched residues generate ~9 elevated pairs.

Three consequences:

1. **All three properties are steered through the same channel: composition.** That
   explains the effect sizes — hydrophobicity and charge are *purely* compositional and
   move 3.46 and 3.61 pool SD, while instability has a component the intervention cannot
   reach and moves 1.59 SD.
2. **It explains the instability -> GRAVY leak of −0.54.** Enriching R/S/P while depleting
   V/L/I/F *is* lowering hydrophobicity; the off-diagonal is the same composition change
   read on another scale, not a separate failure.
3. It is a real limitation to state: a diff-of-means direction at one layer, applied only
   at masked positions, moves amino-acid composition. Whether steering all layers and all
   tokens (Huang et al.) reaches order-level structure is untested here and is the natural
   follow-up.

### 14.5b Naturalness across the three properties (folded 2026-08-18)

3,360 generations folded with ESMFold2, 0 errors, plus each property's own 80 natural
starting proteins (they differ per property, so the hydrophobicity baselines do not
transfer — `scripts/export_heldout_starts.py`).

**The decoding loop is a fixed point, not a penalty.** This is the headline and it
generalizes §13.6 substantially. The six natural start sets span pTM 0.369-0.650; after
the alpha=0 *naive* pass — no steering, no GLP — all six land between 0.227 and 0.315:

| start set | natural | after the loop | lost |
|---|---|---|---|
| instability, stable | 0.650 | 0.294 | -55% |
| hydrophobicity, hydrophobic | 0.629 | 0.315 | -50% |
| charge, anionic | 0.507 | 0.256 | -50% |
| charge, cationic | 0.438 | 0.257 | -41% |
| hydrophobicity, hydrophilic | 0.373 | 0.274 | -27% |
| instability, unstable | 0.369 | 0.227 | -38% |

Regressing post on pre: `post = 0.171 + 0.200 x start` (r=+0.80), i.e. **only ~20% of a
starting set's foldability advantage survives**, with a fixed point at pTM 0.214. The
correlation between how well a set folds and how much it loses is **r=-0.98**. So
masked-Gibbs decoding at 30 rounds / T=1.0 does not scale foldability down; it drives any
protein toward ~0.21-0.27 regardless of where it started, and the better it started the
more it loses. "The loop roughly halves foldability" was an artifact of the two
hydrophobicity sets happening to sit near 0.4-0.6.

**The correction's own foldability cost is now a bounded null — this open item is closed.**
§13.9 recorded "three marginal signals in the same direction (p=0.076, 0.029, 0.42)".
Pooling 235 paired alpha=0 comparisons across all three properties gives **-0.012 pTM
[95% CI -0.029, +0.005], p=0.43** (per property: -0.024 p=0.145, -0.004 p=0.707, -0.009
p=0.856). The earlier signal does not survive triple the data. Do not repeat the claim.

**Steering strength is close to free, with one marginal exception.** Corrected arm,
alpha=0 vs the top alpha, paired by starting protein:

| property | ΔpTM | p | pass rate (non-degenerate AND pTM>=0.30) |
|---|---|---|---|
| hydrophobicity | -0.004 | 0.70 | 35% -> 28% (Fisher p=0.39) |
| charge | -0.025 | 0.18 | 25% -> 16% (p=0.24) |
| instability | -0.031 | **0.014** | 25% -> 16% (p=0.24) |

Only instability is significant, and it is one of three tests (Holm-adjusted p=0.042 — it
survives, barely). The hydrophobicity result "the effect is bought without further
structural cost" replicates exactly; treat the instability decline as suggestive. No pass
rate moves significantly.

**Degeneracy stays low and the correction slightly reduces it**: naive 2.9% / 2.1% / 2.9%,
corrected 2.5% / 1.6% / 1.2%.

**The naturalness claim still fails, now for all three properties.** No cell of any run
approaches its own natural starting set. The reason remains the decoding loop, not GLP.

### 14.5c No naturalness metric is safe — it depends on which junk the treatment makes

The gate check was run on all three properties. pTM's verdict is **property-dependent**,
which retires the working rule "pTM is the least bad axis" (established on hydrophobicity
alone):

| steered property | what the gate rejects | its pTM | clean pTM | pTM verdict |
|---|---|---|---|---|
| hydrophobicity | D 21%, T 19% | 0.275 | 0.268 | indistinguishable (p=0.98) |
| charge | D 24%, E 15% | 0.180 | 0.246 | **discriminates** (p=4.4e-04) |
| instability | **V 43%** | 0.369 | 0.249 | **gamed** (p=9.4e-05) |

pLDDT and pseudo-perplexity are gamed in all three, as before. The mechanism for pTM is
plain once the rejected sequences are looked at: poly-acidic junk (charge) is intrinsically
disordered and ESMFold correctly gives it a low score, while poly-valine (instability) is
exactly what a confident β-sheet prediction looks like, so it scores *above* our own clean
output.

The general statement is stronger than the old one: **whether a metric catches the junk
depends on whether that particular junk happens to be foldable, which is a property of the
treatment, not of the metric.** There is no safe choice of naturalness axis to be made in
advance. The composition-based degeneracy gate catches all three failure modes because it
does not ask whether the sequence is good, only whether it is a sequence.

### 14.5d The correction's compositional bias is literally the same in all three runs

The three runs share nothing but the correction operator: different contrast sets,
different held-out starting proteins, different steering vectors. Their alpha=0 corrected
composition change (percentage points):

| run | L | V | E | K | R | D |
|---|---|---|---|---|---|---|
| gravy | +5.9 | +5.4 | −2.8 | −2.4 | −1.6 | −1.6 |
| charge | +6.3 | +5.7 | −2.5 | −2.7 | −2.1 | −2.0 |
| instability | +6.7 | +4.0 | −2.5 | −2.3 | −1.5 | −1.3 |

Agreement to about 1pp on every residue, in three independent measurements. §14.5 inferred
"one fixed bias" from its three per-property *projections*; this is the bias itself,
measured three times. It is a property of SDEdit under this GLP, not of any steering
direction.

### 14.6 Still open

- Whether a lighter decoding budget moves the loop's fixed point (§14.5b) or
  merely gets closer to it more slowly. The 5-round/T=0.5 setting reached pTM
  0.332/0.435 from 0.373/0.629, which is above the 0.214 fixed point — so the
  fixed point is a property of the budget, not of the method, and the natural
  next question is where it sits as a function of coverage.
- Whether steering all layers and all tokens (Huang et al.) reaches the
  order-level component our single-layer, masked-positions-only intervention does
  not (§14.5a). This is now the most interesting open question in the experiment.
- The charge->instability leak (+0.60) is unexplained. instability->gravy (-0.54)
  is explained by §14.5a.
- The gate itself is now the only thing standing between the results and junk on
  every property (§14.5c), and its thresholds remain hand-set. They are calibrated
  against real proteins, but a principled derivation would be better.
- The natural-correlation table does not include *net* charge, so the
  counterfactual that motivates the per-residue decision ("ranking on net charge
  would have ranked on length, r=?") is asserted rather than measured. One extra
  4-minute pool scan would settle it.
- Exp A has still never been re-run **on the property-steering fixes above**
  (§14's decoding-loop/gate/rounds findings are all Exp B). It *was* re-run on
  three secondary-structure concepts on 2026-08-20, independently — see §15 —
  but that run predates and does not incorporate §14's fixed-point/gate findings
  (t_start, decoding budget, etc. all at their old defaults there too).

### 14.7 Where the paper's numbers come from

Everything in §14.5-14.5d is regenerated by three scripts, from the run dirs alone:

```bash
scripts/analyze_cross_property.py       # efficacy table, decoding fixed point, alpha=0 drift
scripts/analyze_property_specificity.py # steered x measured matrix
scripts/analyze_instability_mechanism.py # composition vs order split
```

`analyze_cross_property.py` also writes `tables/*.tex` (booktabs, ready to `\input`).
Figures are copied into `docs/figures/steer3_*.png` and tables into `docs/tables/`.

The three runs predate `contrast_path` being recorded in `summary.json`, so they need
`--contrasts gravy=<path>,charge=<path>,instability=<path>` pointing at
`runs/steering_crg/steering_diffmean_{hydro,charge,instability}/*_contrast.json`. Runs
started after that change are self-describing and need no override.


## §15 — Exp A re-run on secondary structure (2026-08-20)

First Exp A re-run since §13/§14 (property steering, Exp B) — three SS concepts,
via `configs/configs_lucia/esm8m_500m_4096_d24.yaml`, `--zinc-finger-feature`
despite not being zinc: Helix (SAE feature 5355, thr 0.15), Beta strand (feature
2868, thr 0.15), Coiled coil (feature 813, thr 0.5). All `--concept-detector
feature_activation` (see §15.1 for why that flag matters), alpha 0-5, 100
sequences/cell, both naive and GLP-corrected arms, folded (ESMFold2 + DSSP) via
`submit_fold.sh`. Runs: `steering_sae_zinc_{helix_5355,betastrand_2868,coiledcoil_813}`
under `runs/uniref50_500m_4096_d24_steering`.

### §15.1 A live bug found and fixed mid-run: the motif detector doesn't generalize

Exp A's concept-hit check was hardcoded to the C2H2 zinc-finger PROSITE regex
(`c2h2_concept_score`) — meaningless for a concept like Coiled coil (real coiled
coils don't contain C2H2 motifs). `steering_sae_zinc_coiledcoil_813` is the run
that surfaced this: 0/1200 motif hits at every alpha including the baseline.
Fixed going forward via `--concept-detector feature_activation` (re-embed the
finished sequence through ESM+SAE, check the target feature's own F1-calibrated
threshold from `compare_feature_methods.py` — §16 below); `scripts/rescore_exp_a_concept.py`
retroactively rescores an already-generated CSV the same way. **`steering_sae_zinc_union1435`
(zinc-finger feature 1435, launched the same night) was NOT given this flag and
still needed rescoring** — its C2H2-regex detector never fires (0/1200 hits at every
alpha 4-50 despite the underlying feature activation scaling correctly), so its
concept-efficacy numbers were uninterpretable as generated.

**2026-08-20 follow-up: `feature_activation` rescoring was tried and is the
wrong detector for this concept.** Rescored the archived alpha-{0,4,8,16,30,50}
run with both candidate thresholds — `--threshold 0.8` (interplm_exact, F1 0.91)
and `--threshold 0.4846` (own, F1 0.85) — and got **0/1200 hits at both, at
every alpha up to 50**. Not a bug: `target_feature_activation_max` tops out at
~0.28 even at alpha=50, well under half of either threshold. Both thresholds
were calibrated by `compare_feature_methods.py` against real, full-length
Swiss-Prot proteins; they evidently do not transfer to ~33-residue generated
fragments. (That archived run is kept at
`steering_sae_zinc_union1435_alpha0to50_n100_archived` rather than deleted —
the negative result is real data.) The right fix is not a different
threshold, it's the right detector: `run_steering.py --concept-detector`'s own
docstring already says the PROSITE `motif` detector (default, `C2H2_RE_PROSITE`
— see the calibration table in that docstring, F1 0.851 test, beating even a
real Pfam zf-C2H2 HMMER scan) is the one meant for zinc-finger concepts
specifically; `feature_activation` is for concepts with no sequence-motif
ground truth (Coiled coil, Beta strand). Relaunched properly: job 44858667
(alpha 0-8, n=100/cell, default `motif` detector, no threshold/sign needed)
timed out at 2h with 1350/1800 rows done (resumable — `run_steering.py` skips
completed alpha×arm cells from the existing CSV); resumed as job 44863183 on
`acc_debug` once it freed up. **Still open** — awaiting completion, then fold.

### §15.2 DSSP ground truth: two more invented-metric mistakes, both fixed

First attempt at a structural (not just SAE-activation) efficacy check used
`ss_hit = (helix_frac or strand_frac) >= 0.7` of the WHOLE chain (`fold_steering_outputs.py`).
This is fine for Helix but is a **bad metric for Beta strand**: real strand
content comes in short runs bounded by turns, so no real hairpin embedded in a
~35-residue chain (with flanking coil) ever reaches 70% pure-E content — the
metric read 0% at every alpha, naive or corrected, steered or not, which looked
like "steering doesn't work" but was actually a threshold artifact. First fix
(now superseded, see below): define success as "contains >=2 strand runs
(len>=3) joined by a <=6-residue turn" (a hand-picked hairpin signature, never
empirically checked against real ground truth), computed directly from the
`ss_string` DSSP already writes to `fold_confidence.csv`.

**2026-08-20 follow-up: that hairpin rule was never calibrated, and a real
calibration beats it.** `scripts/calibrate_beta_strand.py` builds 150
positive + 150 negative windows per split from real Swiss-Prot Beta strand
annotations (positive: centered on a real annotated run, grouped *within* one
protein's own residue slice — the raw per-residue "domain-instance index" is
**not globally unique across a split**, it collides across far-apart proteins,
confirmed by inspection; grouping within one protein's slice sidesteps that),
length-matched to the 25-40 residue window `run_steering.py` actually
generates, folds them through the identical ESMFold2+DSSP pipeline used on
generated sequences, then sweeps 21 candidate rules (whole-window
`strand_frac` thresholds 0.10-0.70, "any strand run of length >= N" for
N=2..5, and hairpin variants over run-length x gap). Winner by validation F1,
reported on held-out test: **`strand_frac >= 0.10`**, val F1 0.433 / test F1
0.264 (precision 0.75, recall 0.16 on test) — beating every hairpin variant,
including the exact rule above (`hairpin(run>=3,gap<=6)`: val F1 0.390 / test
F1 0.175) and the simplest alternative, "any run >= 2" (val F1 0.433 / test F1
0.273, statistically indistinguishable from the winner at this sample size).
Full ranked table: `calibration_results.json` in the calibration run dir. This
is now the default (`fold_steering_outputs.py --target-ss strand`, per-target
default threshold 0.10 for strand vs 0.7 for helix — helix's naive threshold
was never shown to be a problem, so it is untouched). **The §15.3/§15.4 numbers
below have been recomputed under the calibrated rule; they differ from the
first hairpin-rule pass, sometimes in which alpha is significant, though the
qualitative story — correction helps Helix/Coiled coil, hurts Beta strand at
high alpha — is unchanged.** Recall is low (0.16-0.29) for every candidate
tried, including the winner: Beta strand's DSSP-based detection ceiling on
short generated fragments is real, not a rule-picking problem, consistent with
this concept's already-weak F1 in the feature-finder benchmark (§16, own/SAE
F1 0.428-0.446).

**Coiled coil has no DSSP ground truth at all** — DSSP has no coiled-coil class
(H/G/I only distinguishes helix type, not supercoiling), so `ss_hit` for this
run was really just "did this fold into a plain long helix," useless for
verifying the specific concept. Fixed by swapping in **EMBOSS `pepcoil`**
(`module load emboss/6.6.0` on MN5) — the standard McLachlan-Stewart/Lupas
heptad-repeat predictor, not a homebrew reimplementation (an earlier from-scratch
physicochemical heptad scorer, `glp_plm/eval/coiled_coil.py`, is kept for
reference only — its calibrated F1 was 0.38 vs pepcoil's own-operating-point 0.15
against real Swiss-Prot labels, and it's superseded; use `scripts/run_pepcoil.py`
/ `scripts/calibrate_pepcoil.py` going forward). pepcoil correctly rejects a
globular control and a poly-Leu homopolymer while confidently calling GCN4's
leucine zipper coiled (prob 1.0).

Calibrated against real Swiss-Prot Coiled-coil labels, protein-level (own
verdict, no invented threshold): precision 0.08-0.10, recall-per-domain
**0.99**, F1 0.15-0.18. Low precision is a documented property of COILS-family
predictors, not a bug here — checked directly: the "false positives" on real
proteins are cysteine-rich zinc-binding motifs and charged/disordered stretches,
known confusable classes for heptad scanners, not unannotated real coiled coils.

Applied to `steering_sae_zinc_coiledcoil_813`: 0% (naive and corrected) at
alpha=0, rising to naive 41%/corrected 27% by alpha=50, with corrected ahead
through alpha=8 (peak 40% at alpha=8) and naive overtaking from alpha=16 on —
matching a pTM crossover at the same alpha (§table below). **But the alpha>=16
hits don't survive inspection**: composition-checked, low-alpha hits (`MEYQLLLTKKQHNQALVMLQNLEKKLQTVLINNQNMPIRI`)
look like genuine diverse leucine/glutamine-rich amphipathic sequences; alpha>=30
hits (`ADAAAQANRGAAEAEDKAAREARNVSDEAEARLAATKEN`) are dominated by 5-6 residue
types (A/E/R/D/Q/N) — compositionally narrow enough to plausibly be tripping
pepcoil's known false-positive mode rather than forming a real coiled coil. This
survives the existing `is_degenerate_sequence` gate (tuned for homopolymer
collapse, not this kind of charge/hydrophobicity skew — a different failure mode
the gate was never built to catch). **Decision: only alpha 0-5 is trusted for
this concept** (also matches the alpha range already used for Helix/Beta strand,
making the three runs directly comparable). Do not quote the alpha>=8 numbers
without a real structural check (fold + inspect, or a proper low-complexity
filter tuned for this pattern) first.

### §15.3 Per-alpha numbers (alpha 0-5 only, per §15.2's decision)

DSSP fraction / pLDDT, naive vs corrected (pTM is a poor choice for these short
30-40-residue single-element chains — it's a global/multi-domain-packing metric,
not well-defined for one element; pLDDT is the local per-residue confidence and
is the one to lead with):

| alpha | Helix helix-frac (naive/corr) | Helix pLDDT (naive/corr) | Beta strand strand-frac (naive/corr) | Beta strand pLDDT (naive/corr) |
|---|---|---|---|---|
| 0 | 0.54 / 0.77 | 49.7 / 59.8 | 0.001 / 0.002 | 49.7 / 59.8 |
| 1 | 0.73 / 0.78 | 59.7 / 62.3 | 0.029 / 0.018 | 49.4 / 52.6 |
| 2 | 0.74 / 0.80 | 61.5 / 63.5 | 0.039 / 0.028 | 50.0 / 55.8 |
| 3 | 0.76 / 0.77 | 61.8 / 61.7 | 0.033 / 0.045 | 50.3 / 58.1 |
| 4 | 0.76 / 0.78 | 61.6 / 62.4 | 0.065 / 0.044 | 50.3 / 59.7 |
| 5 | 0.72 / 0.75 | 60.4 / 61.6 | 0.110 / 0.060 | 50.9 / 57.5 |

Helix content roughly jumps at alpha=1 and holds; beta-strand content stays an
order of magnitude smaller throughout and correction doesn't clearly help there
(below naive at alpha=2,4,5). Coiled coil's alpha 0-5 pepcoil-hit-rate: 0%, 0/0%,
0/4%, 4/15%, 3/19%, 6/33% (naive/corrected) — rising cleanly, corrected ahead
throughout this trusted range (§15.2).

Degenerate-sequence exclusion (naive/corrected) at alpha=5: Helix 0%/2% (clean),
Beta strand 43%/53%, Coiled coil 4%/45% — Beta strand and Coiled coil's corrected
arm degenerates much faster than Helix's.

### §15.4 Two-feature steering: does combining SAE features help, the way UNION(1-5) helped detection?

The zinc-finger UNION(1-5) *detection* result (§16.3: F1 0.907 vs <=0.34 for any
single numbered subtype) motivated testing whether *steering* on two SAE features
jointly (not just detecting on a union label) does better than one. Beta
strand's second-best own-method feature is #5524 (F1 0.399 solo, vs #2868's
0.446) — `run_steering.py --zinc-finger-feature 2868,5524` already supports this
(comma list, no code change). First launch (job 44851388) failed instantly on a
positional-argument bug in the sbatch call (duplicated experiment letter shifted
every arg over by one — `submit_steering.sh`'s order is `<A|B> <NAME> [config]
[alphas] [n_sequences]`, easy to get wrong copying from a direct
`run_steering.py` invocation); fixed and relaunched as job 44852197
(`steering_sae_zinc_betastrand_2868_5524_pair`, alpha 0-5, otherwise identical to
the single-feature run). Folded + DSSP'd 2026-08-20 (job 44862822, `--target-ss
strand`, resubmitted onto `acc_debug` after `acc_bsccs` sat pending ~2h on
Priority — `acc_bsccs` congestion is real and not job-specific, see the MN5
time-budget guidance).

**Result (recomputed 2026-08-20 under the calibrated `strand_frac>=0.10` rule,
§15.2 — supersedes the first hairpin-rule pass below): the pair beats the
single feature at low/mid alpha, and the correction reverses direction (helps,
then hurts) as alpha rises, more visibly for the pair than the single
feature.** Hit rate (naive/corrected), n=100/cell:

| alpha | single naive | single corr | pair naive | pair corr |
|---|---|---|---|---|
| 0 | 0% | 1% | 2% | 1% |
| 1 | 11% | 7% | 19% | 19% |
| 2 | 13% | 8% | 20% | 24% |
| 3 | 10% | 11% | 17% | **31%** |
| 4 | 22% | 11% | 22% | 14% |
| 5 | 30% | 14% | 19% | **6%** |

Single feature: correction never significantly helps, and significantly hurts
by alpha=5 (naive 30% vs corrected 14%, Fisher $p{=}0.0099$; alpha=4 is a
near-miss, $p{=}0.0556$). Pair: correction *helps* at alpha=3 (naive 17% vs
corrected 31%, $p{=}0.0307$) — a genuinely new finding versus the uncalibrated
rule, which had shown no significant effect anywhere except the alpha=5
collapse — then *hurts* at alpha=5 (naive 19% vs corrected 6%, $p{=}0.0092$),
with pLDDT (48.4) again below both its own alpha=0 baseline (59.8) and the
untouched naive baseline (49.7), so the collapse itself is not a rule
artefact, just its size/significance shifted slightly ($p{=}0.0092$ vs the
uncalibrated rule's $p{=}0.005$). Pair beats single on the corrected arm at
alpha=1,2,3 (Fisher $p{=}0.019$, $0.003$, $0.0008$) but *loses* to it at
alpha=5 ($p{=}0.097$, weaker than the uncalibrated rule's $p{=}0.049$ — treat
as suggestive, not significant, under the calibrated detector). Degeneracy
gate exclusion at alpha=5: 1% (pair, corrected) vs 53% (single, corrected) —
unchanged from the first pass, so the collapse is still not a gate artefact.
`scripts/calibrate_beta_strand.py`'s pure-Python scoring functions
(`strand_frac_of`, `hairpin_hit`, etc.) are the promoted, reusable version of
what used to be inlined analysis; `fold_steering_outputs.py --target-ss
strand` now defaults its own `ss_hit` column to the calibrated threshold. This
result (with the above caveats) is now also in the paper draft,
`docs/paper_draft.tex` §app:steer-sae-clamp — added as a caveated appendix
table, since it directly contradicts three sentences the main text used to
carry ("SAE-feature-clamp variant is not re-run, we claim no result for it");
those three sentences were rewritten to point at the new appendix instead of
disclaiming the experiment. **Numbers in the appendix table need updating to
match this recomputation** (they currently carry the pre-calibration hairpin
numbers) — still open, see §15.6.

### §15.5 Cross-checking against independent probing (does everyone pick the same unit?)

Two more independent selection procedures exist for the same units: the
feature-finder benchmark (`compare_feature_methods.py`, §16 below: own /
InterPLM-exact / Villegas-Garcia, F1-optimized) and the original 1-D
logistic-regression probing (`probing_1d.py`, the 104-concept headline number —
AUC-optimized, different protocol entirely). Cross-checked feature indices
directly: of 11 concepts x {SAE, GLP} = 22 probes, only 5 match a feature-finder
top-1 pick (own or interplm_exact) — Coiled coil (both SAE #813 and GLP #9432),
Beta strand (both SAE #2868 and GLP #16205 -- wait, GLP mismatches on closer
check, see below), and Zinc finger C2H2 instance 2 (SAE #7033 only). Helix, Turn,
HLH motif, and every other zinc-finger type: no match on either representation.

Two follow-up corrections, both important: (1) Beta strand's cross-method
agreement does NOT mean a strong signal — its F1 (0.428-0.446) is meaningfully
weaker than Coiled coil's (0.673-0.75), and even the agreement is partial: SAE's
`own` and `interplm_exact` both land on #2868, but GLP's `own` (#2146) and
`interplm_exact` (#16205) disagree with each other, so "clean" was the wrong
word for this concept — a lesson in not conflating cross-method feature
agreement with signal strength. (2) Zinc-finger UNION(1-5) — the easiest
zinc-finger target by every method (§16.3) — was 1-D-probed separately
(`scripts/probe_union.py`, since `run_probing.py` only iterates native Swiss-Prot
columns, not synthetic unions; runs in ~90s on the login node, no GPU/SLURM
needed, subsampled like any other probe): SAE AUC 0.880 (feature #7033, which
*is* `own`'s second-ranked feature there, #1435 is first), GLP AUC 0.957
(meta-neuron #14191, which matches neither method's top-2 at all). So even the
single highest-scoring concept in the whole zinc-finger group shows only partial
unit agreement across independent selection procedures — treat any single
reported "the" feature for a concept as *a* good detector, not *the* canonical
one, except for Coiled coil where three separate procedures (own, interplm_exact,
1-D probing) all land on the same SAE #813 / GLP #9432 pair.

### §15.6 Still open

- ~~Union1435 regeneration with the correct (`motif`/PROSITE) detector.~~
  **Done 2026-08-20** (job 44863183, resumed from 44858667's timeout, alpha
  0-8, n=100/cell) — real negative result: **0/1800 hits at every alpha**,
  naive or corrected, despite the feature's own re-embedded activation rising
  mildly with alpha (0 -> ~0.08 by alpha=8). Cross-checked against the archived
  alpha 0-50 run (also PROSITE-scored at generation time): still 0/1200 at
  alpha 4, 8, 16, 30, 50. So feature 1435 does not work as a *steering* target
  at any tested strength, even though it is an excellent *detector* of the
  concept (own-method F1 0.907, §16.3) — a detector/steering-target gap, not a
  scoring bug. **Fold complete** (job 44864320): pLDDT/pTM naive/corrected by
  alpha —

  | alpha | naive pLDDT/pTM | corr pLDDT/pTM |
  |---|---|---|
  | 0 | 49.7 / 0.153 | 59.8 / 0.251 |
  | 1 | 49.3 / 0.148 | 54.8 / 0.206 |
  | 2 | 51.4 / 0.165 | 56.9 / 0.224 |
  | 3 | 50.4 / 0.155 | 51.7 / 0.169 |
  | 4 | 51.1 / 0.161 | 48.4 / 0.136 |
  | 5 | 51.6 / 0.167 | 47.5 / 0.123 |
  | 6 | 53.9 / 0.186 | 48.1 / 0.129 |
  | 7 | 57.3 / 0.218 | 47.9 / 0.128 |
  | 8 | 59.7 / 0.237 | 48.1 / 0.130 |

  Same pattern as Beta strand's paired-feature run: corrected arm gets the
  usual alpha=0 drift boost (+10 pLDDT), then *declines monotonically* from
  alpha=3 on, ending up below both its own baseline and the naive arm by
  alpha=8 — while naive climbs steadily. So the correction's quality cost at
  high alpha isn't Beta-strand-pair-specific; it recurs here too, on a
  completely different concept and feature set. Worth folding into a
  cross-concept pattern once the SAE-feature-clamp appendix section is next
  revised. **Needs writing into the paper's per-unit-steering paragraph and
  appendix table (`app:steer-sae-clamp`) as the fourth concept** — still open.
- ~~Two-feature beta-strand steering fold/compare (§15.4).~~ **Done
  2026-08-20**, recomputed under the calibrated detector (see next item) —
  pair beats single at alpha 1-3, correction helps the pair at alpha=3 and
  hurts it at alpha=5 (§15.4). In the paper draft too (`app:steer-sae-clamp`),
  caveated — **but the appendix table there still carries the
  pre-calibration numbers and needs updating to match §15.4's recomputation.**
- ~~A dedicated Beta strand DSSP threshold/hairpin-detector calibration
  against real Swiss-Prot-annotated segments.~~ **Done 2026-08-20**
  (`scripts/calibrate_beta_strand.py`, §15.2 follow-up) — winner
  `strand_frac>=0.10`, test F1 0.264, beating the hand-picked hairpin rule
  (test F1 0.175). Now the default in `fold_steering_outputs.py --target-ss
  strand`.
- Why the paired-feature clamp's corrected arm collapses specifically at
  alpha=5 (§15.4) is unexplained — flagged as an open question, not
  investigated further yet.
- Coiled coil alpha>=8 needs a real structural check before it's trustworthy
  (§15.2) — currently only alpha 0-5 is used (also the range now in the paper
  draft). Also unchecked: whether pepcoil's own hit-rate would move under a
  from-scratch calibration the way Beta strand's did — not attempted, pepcoil
  was already calibrated against real Swiss-Prot labels (§15.2) so this is
  lower priority than Beta strand was.
- None of §14's decoding-loop/gate/rounds fixes have been applied to this Exp A
  re-run (t_start, mask-selection, decoding budget all at old defaults) — the
  §14.5b fixed-point argument (post-naive-decode foldability collapses to ~0.21
  regardless of start quality) has not been checked against these SS runs
  specifically. The paper appendix flags this explicitly rather than silently
  comparing against the main steering result's operating point.

### §15.7 Zinc-finger UNION(1-5) steering: still 0 hits, session checkpoint (2026-08-20)

Union1435 (single feature 1435, PROSITE detector, alpha 0-8, n=100/cell, job
44863183): **0/1800 hits at every alpha**, naive or corrected. Cross-checked
against the archived alpha-0..50 pilot (also PROSITE-scored): still 0/1200 at
alpha 4,8,16,30,50. Verified this is not a scoring bug: feature 1435's sign is
`+1` in both `own` and `interplm_exact` (`compare_feature_methods_zinc.json`),
and its solo test F1 really is 0.907 (initially misread the JSON as a
two-feature combo — it is `[top-1, top-2]` candidates each with their OWN
individual F1, not a joint score). The off-manifold diagnostic confirms the
clamp mechanism itself works (GLP diffusion loss on the clamped activation:
baseline 0.869 -> 17.3 at alpha=8, clean and monotonic), but decoded-sequence
cysteine content barely moves (0.36% -> 1.14% at alpha=8 corrected) — a real
detector/steering-target dissociation, not a bug. Also confirmed: Exp A
already does Villegas-Garcia's z_k-argmax best-of-`n_rounds` selection
(`run_steering.py:504-508`, `use_select = is_a and alpha != neutral_alpha`,
active for every alpha != 0, `n_rounds` default 100 for Exp A) — so the null
is not an artefact of only keeping the last round; it already reflects the
best of 100 independent attempts per sample.

**Follow-ups launched, all with the same protocol (motif/PROSITE detector,
`--no-fold`), status as of this checkpoint:**
- Job 44864320: fold (pLDDT/pTM) for the union1435 single-feature run —
  pending on `acc_bsccs`.
- Job 44864608 (`zincsix_min`): 6-feature joint clamp — the `interplm_exact`
  top-1 per numbered subtype (687, 4995, 2672, 6311, 7786) plus 6158 (`own`'s
  pick for the *base*, unnumbered `Zinc finger_C2H2-type` concept), alpha in
  {2,4,8} only (a minimal pilot, not the full 0-8 grid) — running on
  `acc_debug`. Caveat already flagged before results land: feature 6311 was
  separately noted elsewhere in this file as "AUC 0.52 on this concept's own
  balanced subsample, i.e. near chance" — if the 6-feature clamp doesn't help,
  that's consistent with prior evidence, not a surprise.
- Job 44864649 (`union_top2`): the UNION(1-5) concept's own top-2
  `interplm_exact` features, 1435 (test F1 0.907) + 5696 (test F1 0.898),
  alpha in {2,4,8}, same protocol — pending on `acc_bsccs` (watcher migrates
  it to `acc_debug` once 44864608 frees that slot, same pattern as the
  beta-strand fold migration earlier this session).
- An earlier 5-feature run (`zincfive`, alpha 0-8, job 44864434) was
  cancelled ~3 minutes in, superseded by `zincsix_min`'s narrower alpha grid;
  its partial (101-row) CSV is harmless leftover, not used for any reported
  number.

**Correction (caught by a user question, checked against the code): Exp A does NOT do
masked-subset resampling.** `args.mask_fraction = 1.0 if is_a else 0.10`
(`run_steering.py:1813-1814`) — every one of Exp A's 100 rounds resamples
*all* interior positions, not a small masked subset the way Exp B's 10% does.
The single-*layer* limitation (only the layer-4 hook gets the clamp, forced by
hook parity) is still real and still a genuine deviation from Villegas-Garcia,
but "masked-positions-only [is] a much weaker intervention" below was wrong on
the token-coverage claim specifically — retracted, corrected candidate list
follows.

**If these also land at 0/N, candidates ranked by expected relevance**
(none tried yet): (1) **`mask_fraction=1.0` may be actively self-defeating for
a rigid multi-residue motif, not just under-powered.** With every position
resampled every round, nothing freezes a good partial C-x-C...H-x-H fragment
that happens to form in round $k$ before round $k{+}1$ overwrites it; the
best-of-100-rounds argmax only rescues the single best *snapshot*, never lets
one *refine*. `--mask-selection confidence` (confidence-frozen remasking,
added this session for Exp B's fold-collapse problem — freezes residues the
model already endorses, remasks only the surprising ones) directly targets
this and has never been tried on Exp A; the natural pairing is a
`--mask-fraction` well below 1.0 (e.g.\ Exp B's 0.10, or a grid) alongside it,
which nothing in the SS/zinc-finger runs has tried either — every run so far
used the Exp A default. (2) the single-layer-hook limitation (still real,
unlike the retracted token-coverage claim) — Villegas-Garcia likely clamps
more of the network; untested here, same caveat as diff-of-means steering
elsewhere in this project. (3) their own reported hit rates are already low
(3/180=1.7% one latent, 24/180=13% their best two-latent combo) — 0/1800+ here
is below even their weak single-latent number, so sample size alone doesn't
fully explain it, but "try much larger n" is still a real, cheap lever. (4)
`--decoder beam` (already implemented, `steered_beam_search_generate`)
instead of masked-Gibbs. (5) `--sae-intervention scale_shift` instead of the
default hard clamp. Next concrete step if needed: **(1) first** — Exp A,
alpha=8, the 5-feature set, `--mask-selection confidence --mask-fraction 0.10`
(or a small grid), n=200 — cheaper to test than beam search and targets the
mechanism the code change actually revealed, rather than a hypothesis about
layer/token coverage that turned out to be wrong.

## §16 — Feature-finder benchmark: which unit best predicts each concept

`scripts/compare_feature_methods.py` (2026-08-20): three feature-selection
methods (`own` — this project's AUC-shortlist-then-F1-select; `interplm_exact` —
InterPLM's own literal exhaustive-grid criterion; `villegas_garcia` — Villegas-
Garcia & Ansuini's precision-or-recall>0.80 associated-latent rule, not F1-
optimized) x two representations (SAE 10,240 features, GLP 30,720 meta-neurons,
two-sided) x every SS concept (Helix, Beta strand, Coiled coil, Turn) and every
zinc-finger concept (base label, 5 numbered C2H2 instances, UNION(1-5)). Full
results published as an artifact (link in session; regenerate the underlying
data from `compare_feature_methods_{ss,zinc}_partial.jsonl` under
`runs/uniref50_500m_4096_d24_probing/metrics/` if the link is gone).

### §16.1 Villegas-Garcia breaks down on GLP's dense representation

Its rule ("activation > 0 covers >=80% of positives, or >=80% of what it fires
on is positive") is a real, selective filter on the SAE's sparse ReLU features
(255-631 of ~20,480 two-sided candidates qualify per concept, ~1-3%). On GLP's
dense signed meta-neurons it's nearly vacuous: ~30,000-30,500 of ~30,720
candidates qualify (~99%) for every SS concept, because "activation > 0" already
covers roughly half of all residues for any dense feature regardless of concept
relevance. Villegas-Garcia "finding" a GLP feature is not evidence that feature
means anything — own/interplm_exact remain the meaningful GLP methods.

### §16.2 Headline

GLP wins the F1-optimized methods (own/interplm_exact) on Helix, Beta strand,
Coiled coil, and zinc-finger UNION(1-5); SAE wins on the individual numbered
C2H2 instances and the base C2H2 label. Turn is weak everywhere (F1 <0.12, both
representations). Beta strand's F1 (0.41-0.45) is much weaker than Coiled coil's
(0.67-0.75) despite superficially similar top-2 feature structure — don't read
"a feature was found" as "the concept is well-represented" (§15.5 makes the same
point from the probing-agreement side).

### §16.3 UNION(1-5): a label union, not a feature union

`build_union_labels` merges the five numbered C2H2 domain-instance columns'
*ground-truth annotations* into one "any C2H2 instance" label (each column's
domain-instance ids offset first so they stay distinct when merged — the
exclusivity check confirms 0 residues land in more than one numbered column).
No feature activations are combined; only the label being predicted changes.
Result: SAE interplm_exact reaches F1 0.907 (feature #1435) on the union vs
<=0.34 for any single numbered subtype — merging the label, not the features,
is what unlocks the big F1 jump. (Separately, `run_steering.py
--zinc-finger-feature 2868,5524` genuinely *does* jointly clamp two features'
activations during generation — a real feature union, used for the Beta strand
pair experiment in §15.4 — a different kind of "union" from this one.)


## §17 Fixing the decode loop that destroys foldability (2026-08-20)

Finding 5 of the CLAUDE.md steering block established that the masked-Gibbs **decode
loop**, not GLP and not steering, is what costs foldability: after the alpha=0 *naive*
pass (no steering, no correction) every start set collapses to a fixed point around
pTM 0.21-0.31, and `post = 0.171 + 0.200*start`. This section records a systematic attempt
to fix it — a literature survey, two failed position-selection methods, and one working
alternative decoder (beam search) — and the frontier that resulted. All runs are
hydrophobicity, ESM2-8M / d24 GLP, n=40 held-out starts per direction, folded with ESMFold2.

### 17.0 The problem, restated as a controlled experiment

The loop (`masked_gibbs_generate` in `scripts/run_steering.py`) runs 30 rounds; each round
masks a uniform-random 10% of positions, forwards, steers+GLP-corrects those positions'
layer-4 activations, and resamples. The code comment already diagnosed the killer: uniform
random masking touches every position ~3x over 30 rounds, so it **rewrites residues that
were already correct**. Five rounds of random remasking alone drop the starting proteins'
pTM 0.501 -> 0.256 with no steering involved. External support: ESM2 free-Gibbs generation
is only ~5.5% foldable, essentially the random-sequence rate of 6.1%, versus 32.7% for an
autoregressive PLM (Pretrained PLMs choose between sequence novelty and structural
completeness, bioRxiv 2025.10.01.679905).

### 17.1 Literature survey — four families of fix

A 2026-08-20 search found the problem is well characterised, and solutions cluster into four
families, ordered by fit to our hard constraint (stay in ESM2-8M layer-4 activation space
for the SAE/GLP — hook parity):

- **A. Stop remasking already-correct residues.** Confidence-based remasking: freeze the
  positions the model endorses, remask only the uncertain ones. This is MaskGIT's rule
  (Chang et al., *MaskGIT*, CVPR 2022), refined for diffusion LMs by Path Planning for Masked
  Diffusion Models (ICLR 2025), *Don't Settle Too Early: Self-Reflective Remasking*
  (arXiv:2509.23653), *Remask, Don't Replace* (arXiv:2604.18738), and *Re-evaluating
  Confidence Remasking* (arXiv:2606.12232). The repo already had a property-directed variant,
  `--mask-selection relatedness` (Huang et al. Algorithm 1).
- **B. Replace Gibbs with stochastic beam search over pseudo-log-likelihood** (the
  temperature-annealed method of "How to make the most of your masked language model for
  protein engineering", arXiv:2603.10302), which beat Gibbs in vitro on antibody campaigns.
  Keeps ESM-2; a decoder swap.
- **C. A discrete-diffusion PLM** (DPLM/DPLM-2, EvoDiff, Discrete Walk-Jump, arXiv:2306.12360).
  Foldable-by-design but abandons ESM2 layer-4 as the substrate — breaks hook parity. Not
  pursued.
- **D. Temperature/rounds** (the existing 5-rounds/T=0.5 operating point of §13.7 is this
  family). Cheap, partial.

We tested A and B. C and D were out of scope (C breaks hook parity; D is already §13.7).

### 17.2 Family A, confidence-frozen remasking — mode collapse (negative)

Added `--mask-selection confidence` (commit ee6d686): each round, remask the k lowest-
endorsement positions, where confidence is the model's probability of the *current* residue
given context, p(x_i | x_context), read from one clean forward on the unmasked sequence; the
rest are frozen. Same edit budget k as random, so it is a controlled swap of *which*
positions move. Guarded by `tests/test_masked_gibbs_selection.py`.

**Result (folded): it mode-collapses to homopolymers.** 92.7% degenerate vs random's 8.5%;
unique-AA mean 6.7 (min 1); max-homopolymer-run mean 22.9 (max 191). A representative
alpha=0-naive sequence was 54-70% proline. The higher pTM it posts (0.41 vs random 0.29,
Welch t=3.7) is ESMFold confidently folding a rigid poly-proline — junk gaming the metric,
caught only because we **count** degenerate rows rather than filter them (a filter-then-
compare analysis would have shipped a false +0.10 pTM "win").

**Why the transplant fails:** ESM-2 is *most confident about repetition* (a poly-X is
trivially predictable), so freezing high-confidence residues entrenches a growing homopolymer
run-away. Thirty rounds of it on a real start collapses to poly-P with no steering involved —
selection alone is the cause. MaskGIT freezes confident predictions along a single
denoise-from-all-masked trajectory; applied to iterative refinement of an already-full
sequence, "confidence in the current residue" is maximised by low complexity. The
copy-bias caveat (unmasked p(x_i) over-trusts visible residues) is moot — a poly-P is
high-confidence under a masked-marginal signal too; the freeze rule itself is the problem.

### 17.3 Family A, relatedness masking — avoids collapse, kills efficacy (negative)

`--mask-selection relatedness` (Huang et al. Algorithm 1) masks the k positions whose
representation is *least* cosine-similar to the steering vector — the residues most opposed
to the target — and leaves the rest. A latent bug was fixed first (commit 4149ed3):
`score_vec` was passed unsigned, so on the *down* direction it masked the already-low-
property residues instead of the high-property ones. Bidirectional relatedness had never
been folded, so this had not surfaced.

**Result (folded): not a win.** It does not collapse like confidence (37.9% degenerate vs
92.7%) but degrades complexity far more than random (37.9% vs 8.5%) *and* loses ~4x of the
steering: clean-row attributable divergence at alpha=1 is +0.96 vs random's +3.93, for only
a marginal clean-row decode-pTM gain (0.327 vs 0.293). Masking property-opposed positions and
refilling them toward the target enriches hydrophobic residues, drifting toward low
complexity while touching too few distinct positions to move the property much.

**Family A conclusion: position selection does not fix the loop.** Smarter masking only
changes the *flavour* of degeneracy, not the fixed point. Random remains the best decode in
the Gibbs regime; the existing 5-rounds/T=0.5 operating point (§13.7) already beats both
masking tricks. The lever is not *which* positions you touch.

### 17.4 Family B, stochastic beam search over steered PLL (the working alternative)

Implemented `--decoder beam` (commit 324cf5b), following arXiv:2603.10302, integrated to keep
BOTH activation steering and GLP correction (the chosen design):

- Build the per-position conditional log-prob matrix `A` (L x 20) for a template by masking
  each position in turn, forwarding, and reading its distribution over the 20 canonical AAs.
  Crucially, steering + GLP correction are applied to each masked position's activation, so
  `A` is the **steered, on-manifold** marginal — the property enters exactly as in Gibbs.
  `A` is built with **two batched forwards** (all L single-position-masked variants at once,
  `_steered_marginal_matrix`), not 2L sequential passes.
- Every single-substitution neighbour's PLL is then read off `A` for free:
  `PLL(x') = PLL(x) - A[k,x_k] + A[k,x'_k]`.
- Stochastic beam search: keep `--beam-width` sequences, expand each to its 20L neighbours,
  add Gumbel noise to `PLL/temperature` (temperature scales the likelihood term, not the
  Gumbel term), keep the global top-B, repeat for `--n-edits` edits. Return the highest-PLL
  leaf.

The point of the method: it makes only `n_edits` single-residue edits from the real seed,
each chosen to maximise the steered pseudo-likelihood — few, natural, property-shifted edits
instead of a ~3x blind rewrite. Guarded by `tests/test_masked_gibbs_selection.py` (marginal
matrix, the free-neighbour PLL identity vs brute force, and the N-edits behaviour).

The nnsight batched intervention was de-risked with a smoke run before the pilots.

### 17.5 The edit-budget frontier and the alpha saturation result

Beam preserves foldability and does not collapse — at every edit budget and even under a 20x
steering push, degeneracy stays at the 2.5-4.6% real-protein floor and pTM stays near
natural. Efficacy is the attributable up-minus-down GRAVY divergence at alpha=1, corrected
arm, differenced against each arm's own alpha=0 (pool GRAVY sd = 0.456).

**Edit-count frontier (the lever that works):**

| decoder | edits | degenerate | alpha=0 pTM | divergence @alpha=1 | pool SD |
|---|---|---|---|---|---|
| beam | 5  | 2.5% | 0.486 | +0.073 | 0.16 |
| beam | 10 | 2.5% | 0.473 | +0.083 | 0.18 |
| beam | 25 | 3.5% | 0.438 | +0.274 | 0.60 |
| beam | 50 | 4.6% | 0.409 | +0.505 | 1.11 |
| gibbs (30 rounds) | ~390 | 8.5% | 0.293 | +3.990 | 8.7 |

Smooth and monotonic: each doubling of the edit budget roughly doubles the steering at a
small, graceful foldability cost and no collapse.

**Alpha is NOT the lever (E=10, alpha sweep, folded):**

| alpha | degenerate | alpha-naive pTM | alpha-corr pTM | attributable divergence |
|---|---|---|---|---|
| 0  | 2.5% | 0.482 | 0.484 | +0.000 |
| 1  | 3.1% | 0.474 | 0.487 | +0.110 |
| 3  | 2.5% | 0.466 | 0.479 | +0.143 |
| 8  | 2.5% | 0.448 | 0.472 | +0.140 |
| 20 | 2.5% | 0.444 | 0.485 | +0.166 |

Divergence saturates by alpha~3; a 20x push barely moves it. Past alpha~3 the steered
marginal already makes the target residue the top choice at the most-steerable positions, so
more push cannot add edits beyond E. The initial hypothesis that weak per-edit bias was the
bottleneck was tested directly and rejected.

### 17.6 Conclusions and what it means for the paper

1. **The decode loop, not steering or GLP, owns foldability — now proven, not inferred.** At
   alpha=0 (steering off, so the arms differ only by decoder) the same natural starts fold at
   pTM **0.48 through beam vs 0.29 through gibbs**. This upgrades finding 5 from correlational
   to a direct controlled dissociation.
2. **Position-selection tricks do not help** (§17.2-17.3): confidence collapses to junk,
   relatedness trades efficacy for nothing.
3. **Beam and gibbs are the SAME efficacy/naturalness curve, parameterised by edit count.**
   Gibbs does ~390 resample events (30 rounds x 10% x ~130 residues); extrapolating the beam
   frontier to that many edits lands where gibbs sits. Few edits = natural + weak steering
   (beam's corner); many edits = strong steering + junk (gibbs's corner). GLP and the vector
   are identical throughout; the decoder's edit budget is the entire lever on foldability.
4. **No free lunch, but a promising asymmetry.** Beam is cleaner *per edit* than gibbs (E=50:
   4.6% junk vs gibbs's 8.5%), because its PLL objective resists degeneracy that gibbs's free
   sampling does not — so beam may *dominate* gibbs on the shared curve. Untested at high E.

For the paper: the strong-steering-*and*-foldable claim is **not deliverable** — no decoder
gives both large concept shift and foldability. The honest, defensible findings are the
decoder-controlled dissociation (#1) and the mapped frontier, which strengthen the "the loop
costs foldability" story rather than overclaiming a fix.

**Caveats:** hydrophobicity only; ESM2-8M / one GLP scale; n=40/cell; beam-at-high-E and
charge/instability generalisation untested.

### 17.7 Reproduction

Code: `--decoder {gibbs,beam}` with `--beam-width`/`--n-edits`/`--beam-temperature`, and
`--mask-selection {random,relatedness,confidence}`, all in `scripts/run_steering.py`;
`decoder`/`mask_selection`/beam params recorded in `summary.json`. Commits: ee6d686
(confidence), 4149ed3 (relatedness sign fix), 324cf5b (beam decoder).

Runs (all under `runs/steering_crg/`, folded with `launchers/submit_fold.sh`):

```
steering_diffmean_hydro_confpilot_random_n10   # gibbs random baseline
steering_diffmean_hydro_confpilot_conf_n10     # Family A confidence
steering_diffmean_hydro_confpilot_related_n10  # Family A relatedness
steering_diffmean_hydro_beam_e5_n10  / _e10_ / _e25_ / _e50_   # beam edit-budget frontier
steering_diffmean_hydro_beam_e10_asweep        # beam alpha sweep {0,1,3,8,20} at E=10
```

Launch pattern (matched setup, one shared canonical contrast so only the decoder/edits vary):

```bash
sbatch --account=ehpc394 --qos=acc_ehpc launchers/submit_steering.sh \
  B <NAME> configs/configs_lucia/esm8m_500m_4096_d24_steering_crg.yaml "0,0.257,1" 10 \
  --property gravy --alpha-mode relative \
  --ckpt .../uniref50_500m_4096_d24/checkpoints/glp_final.pt \
  --scaler .../uniref50_500m_4096_d24/checkpoints/rep_statistics.pt \
  --contrast .../steering_crg/steering_diffmean_hydro/gravy_contrast.json \
  --decoder beam --n-edits <E> --beam-width 5
```

Operational notes: E>=50 exceeds the 2h `acc_ehpc` wall — run_steering resumes from the
partial CSV (skips done cells) if resubmitted. Always read effects **gated and ungated** and
count degenerate rows; the confidence result is the cautionary case where filtering instead
of counting would have manufactured a false win.

## §18 The real Villegas-Garcia zinc-finger detector, applied properly (2026-08-21)

Villegas-Garcia & Ansuini's own zinc-finger verification tool is Sathyaseelan, Patro &
Rathinavelan 2023 (*Pattern Recognition* 135:109134, "ZnF-Prot"). Its actual protocol is
**two independent methods that must agree**: (1) a curated library of 74 Cys/His sequence
patterns (their Table 1 — same spirit as, but far larger than, this project's C2H2 regexes)
and (2) a real Pfam profile-HMM scan (289 HMM profiles, incl. zf-C2H2/PF00096), with an
E-value protocol (round 1: E<=1e-4; round 2, only if round 1 empty: E<=1e-1) and a final
cross-check that a Pfam-only hit's aligned region actually contains the profile's conserved
Cys/His columns before it counts (their NRML/SHFT vs. NMTF/XMUT/**XNCH** categories, §5.5.3
of the paper). We don't have their 74-pattern library or their web tool, but the HMM half is
directly reproducible: `pyhmmer` + the real PF00096.33 model (cached at
`/gpfs/projects/bsc70/bsc070332/glp-prot-runs/adhoc_scripts/PF00096.hmm`, pulled in a prior
session; `pyhmmer` itself had to be `pip install --user`'d this session — the login node
does have outbound internet despite `run_steering.py`'s docstring saying otherwise, that
line is now known-stale).

### §18.1 E-value must be computed per-query, not batch-wide

HMMER's E-value = p-value × Z, where Z defaults to the number of sequences in the search
block. Batch-scanning e.g. 1800 generated sequences at once (fast, one `pipeline.search_hmm`
call) inflates every hit's E-value by ~1800× relative to searching that one sequence alone —
which is the context ZnF-Prot's own 1e-4/1e-1 cutoffs assume. Fix used throughout §18:
either score sequences one at a time, or batch for speed and divide the reported E-value by
the batch's own sequence count to recover the single-query-equivalent value.

### §18.2 Dual-method result across all 17 zinc-finger runs: no corroborated hit anywhere

`scripts/apply_pfam_zf_detector.py` runs the (E-value-corrected) Pfam scan against every
zinc-finger-target Exp A run on disk (excludes Helix/Beta strand/Coiled coil, which reuse
the `--zinc-finger-feature` flag's name for an unrelated SS concept) and cross-tabulates
against the strict Banerjee/spec regex (`concept_count_strict`) and a minimal necessary
sanity filter (a real C2H2 motif needs >=2 Cys in the whole sequence; fewer makes a Pfam
"hit" automatically spurious):

| run | n | HMM E<=1e-4 | HMM E<=1e-1 | HMM hit w/ >=2 Cys | strict-regex hits |
|---|---|---|---|---|---|
| steering_sae_zinc (6158+4421) | 1200 | 1 | 1 | 1 | 0 |
| steering_sae_zinc_union1435 | 1800 | 1 | 1 | 0 | 0 |
| steering_sae_zinc_union_top2 (1435+5696) | 800 | 1 | 1 | 0 | 3 |
| the other 14 runs (interplm_exact, scaleshift, feat_{1547,5819,6311,7033}_solo, top2_interplm_pair, top2_villegas_pair, union1435_archived/argmax, zinc_6311_highalpha_pilot, zincfive, zincsix_min, zinc_villegas) | 8,822 | 0 | 0 | 0 | 0 |

**~11,822 sequences across 17 runs, zero sequences satisfy both methods.** Two apparent
"hits" and one apparent "hit" cluster were inspected sequence-by-sequence (`scripts/apply_pfam_zf_detector.py`'s
per-candidate printout) and all fail on closer reading:

- **`union1435` row 1467** (alpha=7, naive): `VRNAIGVTRNKKKKFRKAKHLAKHQRTSGRSAREASK` —
  **zero cysteines**, so it is categorically impossible as a C2H2 motif (needs 2 Cys + 2
  His). The HMM alignment itself only covers profile columns 8-22 of 23, missing the
  N-terminal columns where the model's two conserved cysteines live — textbook ZnF-Prot
  **XNCH** (Pfam hit, but the aligned region has no conserved marker residues) rejection.
- **`steering_sae_zinc` row 289** (feature pair 6158+4421, alpha=0.5, naive):
  `MMEYPCGHCNKSFNHNAGRDAHRGKAGQRGAGGCFMVE` — the one genuinely interesting case. Real
  Cys-x(2)-Cys at the correct spacing, HMM alignment spans columns 1-19 of 23 (covers both
  conserved cysteines), and lands on one correctly-positioned conserved His — but the
  second His of the required `H-x(3-5)-H` pair is absent, so the strict regex (correctly)
  doesn't match and the motif is incomplete. **This is a real partial C2H2 signature, not a
  spurious one** — the closest thing to an actual zinc finger found anywhere in this
  project's zinc-finger steering output, but it is not complete.
- **`union_top2`'s 3 strict-regex hits** (`MRSNSMAKHMHQHICNRCHNLHGTHKHNKHHHTHTRHRHL`,
  `MRRQKHNKCMQCTRHASMHRKRKCHTDKHMAN`, `RIRNRKKTCRMHRCRAWNRARHRKHNHSKQRCH`) are the mirror
  failure: they satisfy the bare regex by chance in extremely His/Arg/Lys-saturated,
  low-complexity sequences (one is 32.5% histidine) and get **zero HMM support at any
  threshold** — exactly the false-positive mode ZnF-Prot's own paper motivates its
  dual-method design around (§3.1: pattern-only search "has a shortcoming of providing
  false positive(s)").

**Verdict:** under Villegas-Garcia's actual (dual-method) protocol, every zinc-finger
steering run tested produces zero corroborated C2H2 motifs. This supersedes the plain-regex
(Banerjee-style) null already established for `union1435` in §15.6/§15.7 — same conclusion,
now checked against the stronger, cross-validated criterion too.

### §18.3 A graded (non-binary) signal does exist under GLP correction

No hit ≠ no effect. `scripts/zinc_finger_graded_signal.py` scores every generated sequence
against PF00096 with the pipeline's fast filters disabled and reporting threshold set to
-1000 bits (`bias_filter=False, F1=F2=F3=1.0, T=domT=-1000.0`), so every sequence gets a
real, continuous "how zf-C2H2-like is this" score instead of a pass/fail decision, then
runs a per-alpha Mann-Whitney U test (`corrected > naive`, one-sided) on that score.
**Sequences with literally no detectable alignment are floored to -1000, not left at -inf**
— averaging a cell that mixes real scores with -inf silently poisons the whole mean to
-inf, a stats bug caught mid-session, not a real result.

Ranking across all 17 runs (number of tested alphas with `corrected > naive` at p<0.05):

| run | sig. alphas | / tested | best p | @alpha |
|---|---|---|---|---|
| **union1435** | **5** | 8 | 2.1e-05 | 6 |
| union1435_alpha0to50 (archived pilot — not for reporting, §15.6) | 2 | 5 | 0.0002 | 4 |
| union_top2 ("union pair", 1435+5696) | 1 | 3 | **1.4e-08** | 8 |
| zincsix_min (6-feature joint clamp) | 1 | 3 | 0.0006 | 4 |
| steering_sae_zinc (6158+4421) | 1 | 5 | 0.024 | 2 |
| other 12 runs | 0 | — | >=0.16 | — |

`union1435` shows the most consistent dose-response — HMM score climbs from alpha=1 through
alpha=6 under correction, naive stays flat/noisy, 5 of 8 tested alphas individually
significant. Mechanism: driven substantially by histidine enrichment (e.g. at alpha=4,
corrected sequences average 4.30 His vs naive's 1.15 — not by completing exact C2H2 spacing,
Cys-pair rate stays ~1% either arm at that alpha).

`union_top2`'s alpha=8 has the single strongest p-value of all 17 runs (1.4e-08) despite a
**misleading mean** (naive -6.2 vs corrected -11.9, i.e. corrected looks worse by mean
alone) — traced to one degenerate outlier in the corrected arm (a single sequence scoring
the -1000 floor, no alignment at all; a candidate for the existing degeneracy gate to catch).
The median tells the real story: naive -6.7 vs corrected **-1.1**, and corrected's best
sequence (9.1) beats naive's best (5.7) too. Lesson: **when a distribution mixes real scores
with a floored "no hit" value, report the median or a rank test, not the mean** — the same
class of mistake this section's -inf bug was, one level more subtle.

**Reading for the paper:** no zinc-finger steering run produces a complete, corroborated
C2H2 motif (§18.2). But under a continuous, non-binary measure, GLP correction shows a
real, statistically significant pull toward zf-C2H2 profile character in 5/17 runs — most
consistently in `union1435` (the flagship UNION(1-5) target) across most of its alpha range,
and most strongly (single best effect, needs the median caveat above) in `union_top2` at
alpha=8. The other 12 runs show no such effect. This is honest evidence for "steering nudges
toward the concept" that stops short of "steering produces the concept" — report both
halves together, not the p-values alone.

### §18.4 Reproduction

```bash
python3 -m pip install --user pyhmmer scipy   # not in the project .venv; pure-stdlib+these two only
python3 scripts/apply_pfam_zf_detector.py       # §18.2 binary dual-method table + per-candidate inspection
python3 scripts/zinc_finger_graded_signal.py    # §18.3 graded score + Mann-Whitney ranking
```
Both scripts hardcode `RUNS_ROOT`/`HMM_PATH` at the top (no CLI args) and need no GPU, no
project venv, no `_bootstrap` — they read already-generated `expA_sae_zincfinger.csv` files
directly. `scripts/analyze_banerjee_detectors.py` (same session) covers the non-zinc SS
concepts (Helix/Beta strand domain-count framing) and is unrelated to this section.

### §18.5 `union1435_bmask10` (mask_fraction=0.10 vs default 1.0) — no rescue (2026-08-22)

The `[[project-zinc-finger-steering-investigation]]` memory's ranked next-step (1) proposed
`--mask-selection confidence --mask-fraction 0.10` (confidence-frozen remasking) as untried.
What was actually launched (job 44897409, `--mask-fraction 0.10` only, `--mask-selection`
left at its default `random`) is a weaker version of that idea — partial-resample-per-round,
but with uniformly random position choice, not confidence-frozen. It also **timed out**
under `acc_debug`'s 2h cap at alpha=8/corrected (59/100 sequences; every other alpha/arm
cell completed: 1759/1800 total) — no `three_regime`/pareto stage ran, but the per-sample
CSV was complete enough to score directly, added to both detector scripts' run lists (§18.2,
§18.3) and re-run:

- **Dual-method (HMM+regex) verdict unchanged: 0 corroborated hits.** 0/1759 pass the Pfam
  PF00096 scan at any E-value threshold (E<=1e-4 or E<=1e-1). 4 sequences match the
  fixed-spacing `concept_count_strict` regex (all `corrected=True`, alphas 1/2/6/8, all with
  >=2 Cys) but get **zero HMM support** — the same false-positive pattern as `union_top2`'s 3
  regex-only hits in §18.2, not a new real signature. The one PROSITE-regex hit reported by
  the live pipeline's own `motif_hit` column (alpha=6, corrected, `SVKWCAMECSLILSAKNRLSEH
  LKHVFHRQQIRINTNRDV`) is a subset of these 4 and is included in that same "no HMM support"
  verdict.
- **Graded signal: weaker than the flagship run, not better.** 2/8 tested alphas
  significant (best p=5.4e-4 @ alpha=6) vs. plain `union1435`'s 5/8 (best p=2.1e-5 @
  alpha=6) — ranks #3 of 18 runs now tracked, behind `union1435` and the archived
  alpha0-50 pilot.

**Conclusion: reducing the per-round mask fraction to 0.10 (with random position choice)
does not rescue zinc-finger steering** — same null on the binary criterion, a same-order
graded pull that if anything got noisier. This doesn't yet test the memory's actual proposal
(`--mask-selection confidence`, i.e. freezing high-confidence positions rather than choosing
uniformly at random) — that variant is still untried and remains the most promising
untested lead from the §15.7 checkpoint's ranked list.

**Cross-check against a working case (`helix_5355_bmask10`, same session, job 44888658):**
same `--mask-fraction 0.10` recipe, but targeting SAE feature 5355 for the Helix concept
(`--concept-detector feature_activation`, threshold 0.15) instead of zinc finger. This one
shows a strong, clean dose-response: naive concept-hit rate 12%->85% by alpha=1 (stays
81-85% through alpha=5); GLP-corrected starts far weaker (2% at alpha=0) but converges to
naive by alpha=3-5 (78-82%). This confirms the masked-Gibbs generation loop and
`--mask-fraction 0.10` recipe both work correctly end-to-end — the zinc-finger null is a
property of that concept/feature, not a pipeline bug, consistent with every other line of
evidence in §15-§18.

Reproduction: same as §18.4 (both scripts' `RUN_DIRS`/`RUNS` lists now include
`steering_sae_zinc_union1435_bmask10`).

### §18.6 `zinc_any_5696` — the InterPLM-exact top pick for the real "any zinc finger" label, still 0 hits (2026-08-22)

`runs/adhoc_scripts/select_zinc_any_interplm_exact.py` exhaustively scanned all 10,240 SAE
features against **`Zinc finger_any`** — a real, pre-existing Swiss-Prot column covering any
zinc-finger type (C2H2, C4, RING, ...) combined, distinct from the project's synthetic
C2H2-only UNION(1-5) label — using InterPLM's own `calc_metrics_sparse`/`calculate_metrics`
at InterPLM's own threshold grid. Winner: **feature 5696 @ threshold 0.5** (domain-adjusted
F1, since `Zinc finger_any` isn't in InterPLM's `per_aa_concepts` list): val F1=0.909, test
F1=0.842 — the best interplm-exact pick found for any zinc concept in this project by a wide
margin (c.f. `Zinc finger_C2H2-type`'s interplm_exact best of F1~0.17 in
`compare_feature_methods_zinc.json` — different concept scope *and* a more lenient
domain-level metric, not a directly comparable improvement).

Steered it anyway (job 44917045, Exp A, alphas 2/4/8, n=100/cell, `--concept-detector
feature_activation --concept-threshold 0.5 --concept-sign 1`, default mask_fraction=1.0,
`--no-fold`) → `steering_sae_zinc_zinc_any_5696`. Added to both detector scripts'
run lists and scored:

- **Dual-method (PF00096 HMM + regex): 0/800, matching every other run.** 0 hits at either
  E-value threshold, 0 regex hits (neither strict nor PROSITE). Caveat: PF00096 is
  C2H2-specific, so this scan can't see a genuine non-C2H2 zinc finger (C4/RING) even if one
  were produced — a real gap for this particular concept that doesn't apply to the UNION(1-5)
  runs.
- **The inline generation-time detector (feature_activation @ 0.5) also never fires: 0/800.**
  `target_feature_activation_max` tops out at 0.05-0.23 across all alpha/arm cells (mean
  0.02-0.05) — well under the 0.5 threshold at every alpha including 8. This is the exact
  same threshold-transfer failure mode already documented in §15.1 for `union1435`
  (full-length-Swiss-Prot-calibrated thresholds don't transfer to ~30-40-residue generated
  fragments), now confirmed on a second, independently-selected feature/concept.
- **Graded HMM signal: no pull at all, worst of all 19 runs tracked.** 0/3 alphas
  significant, p=1.0 at every tested alpha (rank-sum never favors corrected). Ranks last in
  the `zinc_finger_graded_signal.py` table, behind even `zinc_villegas`.

**Conclusion: picking the single best-F1 feature for a broader, more lenient "any zinc
finger" label doesn't rescue the null either** — if anything this run shows less pull than
`union1435`'s dedicated UNION(1-5) target. Combined with §18.2's 0/13,581-then-0/14,381
running total, the zinc-finger null looks like a property of steering a ~35-residue window at
one layer, not of any particular feature/concept-label choice tried so far.

Reproduction: same as §18.4 (`RUN_DIRS`/`RUNS` now also include
`steering_sae_zinc_zinc_any_5696`). Feature selection: `runs/adhoc_scripts/select_zinc_any_interplm_exact.py`.

## §19 The decode loop deviates from its own cited source (2026-10-14)

Three findings from one day, triggered by reading Zhang et al., *Off-Manifold Collapse in
Guided Protein Language Models* (arXiv:2608.18597, 19 Aug 2026) against our setup. They are
ordered by how much they change what the paper can claim. All numbers below come from
re-analysing `runs/steering_crg/steering_diffmean_hydro_t05_m10_r5` (crg562661's run: 5
rounds, 10% mask, T=0.5, t_start 0.7, bidirectional, 40 held-out starts per direction, 1120
generations, all folded). That directory is **not writable by bsc070332**, so the
re-analysis ran on a copy; see Reproduction.

### 19.1 Our masking schedule contradicts Huang et al. §4.1.1

`masked_gibbs_generate` draws each round's masked positions with `torch.randperm(L)[:k]` —
a fresh uniform draw over **all** L positions, with no memory of what was already
resampled. Huang et al. (arXiv:2509.07983) §4.1.1, the section Exp B cites, says the
opposite, verbatim:

> "For AE-PLMs, which do not generate sequences directly, we start from a reference sequence
> and, in each iteration, randomly select and mask 10% of the tokens **without replacement**,
> then regenerate them using the model."

Zhang et al. read the same sentence the same way and implement it as 10 rounds x 10% with
"every position re-predicted exactly once" (their App. A). So this is not our design choice
versus theirs — it is a **deviation from our own cited source**, and it has been in every
Exp B number ever reported. Two corroborating details: the spec's "20-50 rounds" is
unreachable under the paper's schedule (1/0.10 = 10 rounds exhausts the protein), and §17.0
already diagnosed the symptom ("rewrites residues that were already correct") without
noticing the paper rules it out.

Why it is load-bearing rather than cosmetic: re-predicting an already-rewritten position, in
a context that is itself partly synthetic, is a **Gibbs step**. Drawing from all L every
round therefore makes the loop a Markov chain, and a chain run long enough forgets its
initial condition. That is exactly what finding 5's fixed point IS —
`post = 0.171 + 0.200*start` with r=-0.98 between a start set's foldability and what it
loses is the signature of mixing, not a cost of the prior. Without replacement the loop is a
bounded one-pass edit and the starting protein cannot be mixed away.

Coverage arithmetic, which also matters for reading the A/B: at 30 rounds x 10% with
replacement each position is Binomial(30, 0.1) — mean 3 rewrites, and 0.9^30 = 4.2% never
touched. At 10 rounds with replacement, 0.9^10 = **34.9% is never touched**, so that arm
rewrites only ~65% of the protein while the without-replacement arm rewrites 100%. Both
perform exactly 100 resample events. At matched rounds the comparison is therefore
conservative in the right direction: if without-replacement folds better *while editing more
of the protein*, the result cannot be explained by it touching less.

Implemented as `--mask-without-replacement`, off by default (with the flag off the candidate
pool is the identity, so the RNG stream is untouched and existing runs reproduce byte-for-
byte). Orthogonal to `--mask-selection`: it changes the pool each rule draws from, not the
rule. Recorded in run provenance alongside `n_rounds`/`mask_fraction`. Covered by
`tests/test_mask_schedule.py` (9 tests, no ESM — a stub steerer records each round's masked
positions): exact-once coverage, early stop once the pool empties, ragged final round, the
default's revisit/miss arithmetic, RNG invariance of the default draw, orthogonality to
`--mask-selection`.

**Open:** the A/B is running (§19.4). Also unresolved: Huang §3.2 says "we apply activation
steering to all layers except the input layer and across all tokens", so our one-layer /
masked-positions-only edit is a second deviation from the same paper — already noted in
CLAUDE.md as untested, but now with a `file:line`-grade citation.

### 19.2 The correction's foldability cost is NOT closed at the cheap operating point

CLAUDE.md recorded this as closed: -0.012 pTM [95% CI -0.029, +0.005], p=0.43, pooled over
235 paired comparisons on three properties. Those runs were all 30 rounds. At 5 rounds /
T=0.5 — the cheap operating point of §17 — the same paired test (corrected minus naive, same
init x alpha x direction) gives:

| metric | n | mean | 95% CI | Wilcoxon p |
|---|---|---|---|---|
| pLDDT | 536 | **-8.38** | [-9.54, -7.24] | 1.8e-35 |
| pTM | 536 | **-0.045** | [-0.057, -0.034] | 1.2e-14 |

Ungated agrees (-8.21 / -0.046, p=4e-37 / 9.5e-16). At **alpha=0 alone** — no steering, the
arms differ only by whether `glp_correct` ran — it is -8.27 pLDDT (p=4.8e-06) and -0.042 pTM
(p=0.017), so this is the operator, not the steering.

Both results are correct. The old one was measured where **both arms sat on the floor**: at
30 rounds the chain has mixed to its fixed point regardless of arm, so there is nothing left
for the correction to cost. Lift the floor by cutting rounds and the cost becomes one of the
largest effects in the experiment. The honest framing for the paper is therefore a
**trade-off at matched decoding budget**, not a free lunch and not a decoder-only cost: the
correction buys up/down separation from alpha=0.25 (p=4e-04) where naive is null until
alpha=5, and pays ~8 pLDDT.

Divergence at this operating point, for the record (Mann-Whitney, gated; ungated agrees to
~0.03):

| alpha | naive | GLP-corrected |
|---|---|---|
| 0.25 | -0.051 (p=0.34) | +0.221 (p=4.4e-04) |
| 0.5 | +0.069 (p=0.16) | +0.213 (p=1.4e-03) |
| 1.0 | +0.033 (p=0.34) | +0.407 (p=1.7e-07) |
| 2.0 | +0.086 (p=0.41) | +0.743 (p=1.3e-12) |
| 3.0 | +0.133 (p=0.24) | +1.083 (p=6.1e-14) |
| 5.0 | +0.859 (p=4.4e-11) | +1.562 (p=3.1e-14) |

Two side observations from the same run. (a) **Tables 7-9's limitation is largely a pTM
artifact.** Clean-row pLDDT is 66.6 naive / 58.5 corrected, against Zhang et al.'s
unguided-but-fully-decoded 0.578 and steered-alpha=0.5 0.401 (their Tab. 2, 650M). On the
referee the comparable literature actually reports, we are not in a hole; the fixed point
0.214 is a pTM number and pTM is brutal to anything non-compact. Different hosts, starts and
lengths, so this is not a controlled comparison — but Tables 7-9 should be re-expressed in
pLDDT alongside pTM before the limitations section is written. (b) **pTM's verdict flipped
again**: here it *discriminates* (degenerate 0.306 vs clean 0.350, p=9.8e-03) where on the
canonical 30-round hydro run it was indistinguishable (p=0.86), while pLDDT is gamed as
usual (degenerate 71.6 vs clean 62.5, p=6.6e-04) and pppl massively so (3.70 vs 13.14,
p=1.3e-24). Finding 3 holds: which metric catches the junk depends on whether that junk
happens to be foldable.

### 19.3 On-manifoldness DOES survive re-embedding, heavily attenuated

A claim worth killing before it reaches a draft: that because the edit is re-applied from
scratch each round and only at masked positions, nothing persists, the steering "lives
entirely in which residues got sampled", and so nothing constrains the recomputed activation
to be near the GLP manifold. The first three clauses are accurate (`run_steering.py:579-588`
— fresh forward, override only at `pos`, no state between rounds). The conclusion is false,
measurably.

At the **point of application**, the correction works massively (off-manifold diagnostic,
mean diffusion loss; baseline of real activations 0.869):

| alpha | naive | corrected |
|---|---|---|
| 0.25 | 0.867 | 0.830 |
| 1.0 | 0.951 | 0.836 |
| 2.0 | 1.152 | 0.861 |
| 5.0 | 1.743 | 0.944 |

After decoding and re-embedding, on the activations ESM recomputes from the **final**
sequence, paired by init x alpha x direction: **-0.042, p=6.0e-35 (n=536)**, and
significant in all seven alphas separately (p from 5.6e-06 to 2.0e-04; per-alpha differences
-0.026 to -0.064). The corrected arm's finished sequences are consistently more typical
under the GLP than the naive arm's.

The conceptual error in the claim is that re-embedding removes the constraint. It replaces it
with a stronger one: the recomputed activation is that of a real ESM forward pass on a real
amino-acid sequence, so it lands on the set of *realizable* activations rather than being an
arbitrary vector. What is lost is the corrected point's exact **position**, because that point
may be realizable by no sequence at all; sampling projects it to the nearest one that is. The
GLP manifold and the realizable set overlap without coinciding. The magnitude cost is severe
— at alpha=5 the gap is 0.80 at the point of application and 0.041 after, so ~5% survives —
but it is neither zero nor noise.

The strongest refutation is simpler: if the correction did not reach the output, the alpha=0
drift could not exist (+1.15 ΔGRAVY, Leu +5.9pp / Val +5.4pp, and the -8.4 pLDDT of §19.2).
Defensible phrasing: *the effect survives, heavily attenuated, and survives as a
compositional bias rather than as geometric typicality.*

**Metric caveat, mandatory when quoting any of this:** absolute diffusion loss is not a
quality measure. Both arms (0.77-0.81) score *below* the real-activation baseline (0.869),
i.e. our generations look more typical than real proteins — the circularity CLAUDE.md
already bans, since SDEdit optimizes this loss. Only the paired within-alpha comparison
carries weight, and it diagnoses whether the operator reaches the output, not whether the
output is good. That is the sanctioned diagnostic use (cf. the paper's C.5).

Related: "not fixable by a better decoder" is **not** established. The "two levers, one
curve" evidence (beam E=50: pTM 0.409 / divergence +0.51 vs masked-Gibbs 0.293 / +3.99) shows
decoders trade along a curve, but both of those points used the with-replacement schedule
that §19.1 shows is not the cited method. An untested decoder change cannot be declared
insufficient.

### 19.4 The A/B now running

Two jobs, identical except the schedule, both at **10 rounds** (forced: without replacement,
10 x 10% exhausts the protein, so the control runs 10 too and the round count is not a
confound — the round-count effect is already measured separately, 5 vs 30, in §17):

| | job | schedule |
|---|---|---|
| control | 47283368 `revisit_r10` | draws from all L (what every run has done) |
| fixed | 47283369 `norevisit_r10` | draws from the not-yet-resampled pool (Huang §4.1.1) |

`configs/configs_lucia/esm8m_500m_4096_d24.yaml` (output_dir `runs/uniref50_500m_4096_d24_steering`,
owned by bsc070332 — *not* `steering_crg`), alphas 0,1,5, 10% mask, T=1.0, t_start 0.7
default, bidirectional. Reuses the canonical run's
`steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json`, so the **same vector
and the same 40 held-out starts per direction** as the published run, and no UniRef50
rebuild. Checkpoint/scaler from `uniref50_500m_4096_d24`. Alpha mode is raw (that contrast
has no `mean_act_norm`, so `--alpha-mode relative` would error; irrelevant here since the
A/B is within one property). Next steps after they land: `submit_fold.sh`, then the paired
pLDDT/pTM comparison and the up-down divergence, i.e. does foldability recover and how much
efficacy does not repeating positions cost.

Expectation to hold the result against: our per-pass edit is far weaker than Huang's (one
layer, masked positions only, vs all layers and all tokens), so part of our effect comes
from revisiting. Efficacy is expected to fall as foldability rises; both axes must be
reported.

### Reproduction

- Schedule: `tests/test_mask_schedule.py`; flag `--mask-without-replacement` (commit 7922f00).
- All §19.2/§19.3 numbers: `runs/steering_crg/steering_diffmean_hydro_t05_m10_r5`, which is
  crg562661's and group-readable but **not** writable by bsc070332 — `RunLogger` refuses to
  write `metrics/summary.json` there, so copy `*.csv` + `config.yaml` to a writable dir and
  point `analyze_steering_naturalness.py --axis ptm` / `plot_steering_report.py` at the copy
  with `GLP_RUNS_ROOT` set to its parent. pLDDT/pTM live in the `fold_confidence.csv`
  sidecar, not in the generation CSV (whose `plddt`/`ptm` columns are empty) — merge on
  `sample_id`. The degeneracy gate must come from
  `glp_plm.eval.steering_properties.is_degenerate_row`, never a local copy.
- External: Huang et al. arXiv:2509.07983 (`docs/papers/2509.07983v2.pdf`) §3.2 and §4.1.1;
  Zhang et al. arXiv:2608.18597 App. A (decoding), App. F (they train a GLP as the expensive
  reference and price it at ~90x Mahalanobis), App. G (32-condition factorial concluding
  generator-side repair is property-specific — the direct counter-argument to our editing
  claim).

## §20 The two proxy properties, benchmarked against measured data (2026-10-16)

`thermostability` and `solubility` were added to the registry as compositional
one-liners — IVYWREL fraction (Zeldovich) and the hydrophobicity-orthogonalized SWI
residual (Bhandari) — and were never run. They differ in kind from the first three:
GRAVY, charge and instability *are* their definitions, so there is nothing to validate,
whereas these two are **proxies for a laboratory measurement** and can simply be wrong.

Steering cannot detect that. Steering a compositional axis and then scoring the result
with the same compositional formula is circular: it reports a large effect whether or not
the sequences got more thermostable. So before any Exp B run on either, both were scored
against published measured references.

**Fetched** (`scripts/fetch_property_benchmarks.sh`, ~126 MB, into
`$GLP_DATA_ROOT/benchmarks/`):

- **Meltome Atlas** melting temperatures (Jarzab et al. 2020) via **FLIP**'s `meltome`
  splits — `mixed_split.csv` test side, MMseqs2-clustered at 20% identity, n=3,127 after
  dropping 7 non-canonical sequences.
- **DeepSol**'s binary soluble/insoluble benchmark (Khurana et al. 2018, Zenodo
  1162886) — the canonical `test_src`/`test_tgt` pair, n=1,999, 0 dropped. DeepSol's own
  model scores 0.771 accuracy / 0.779 AUC on it.

Loaders live in `glp_plm/eval/property_benchmarks.py`; the benchmark is
`scripts/benchmark_property_proxies.py`. Nothing is fitted and only held-out splits are
read, so no number here can be inflated by leakage.

### §20.1 Headline: thermostability is weak-but-real, solubility is not validated

All five registry properties plus **sequence length** are scored on both references —
length because it is the classic confound of both tasks and a proxy that cannot beat
`len(seq)` is not measuring chemistry.

| reference | property under test | its metric | best control | paired delta (95% CI) | p |
|---|---|---|---|---|---|
| Meltome test, all lengths | thermostability | ρ = **0.210** | length (ρ = −0.191) | +0.019 [−0.025, +0.062] | 0.39 |
| Meltome test, ≤400 aa | thermostability | ρ = **0.276** | GRAVY (ρ = 0.183) | **+0.093 [+0.032, +0.156]** | 0.004 |
| DeepSol test, all lengths | solubility | AUC = **0.564** | length (AUC = 0.437) | +0.001 [−0.034, +0.035] | 0.93 |
| DeepSol test, ≤400 aa | solubility | AUC = **0.562** | length (AUC = 0.432) | −0.007 [−0.045, +0.033] | 0.73 |

- **Thermostability is usable in the length band we generate in.** Our generations are
  100–200 aa; capped at ≤400 aa, IVYWREL reaches ρ=0.276 and beats every control
  including GRAVY significantly. Across all lengths it merely ties sequence length, which
  itself predicts Tm at |ρ|=0.19 — so always quote it with the length band, and never
  across the unrestricted meltome.
- **Solubility is not validated.** The SWI residual is statistically indistinguishable
  from sequence length on measured solubility, in both length bands, against a reference
  model at 0.779. It carries almost nothing about whether a protein actually dissolves.

### §20.2 The orthogonalization is not what cost the solubility signal

The obvious suspicion is that subtracting the hydrophobicity-parallel component
(`_solubility_beta`) threw away the predictive part. It did not — raw published SWI is
**worse**: DeepSol AUC 0.556 raw vs 0.564 for the residual (and on Tm, ρ=−0.094 raw vs
+0.038). So the registry's design decision stands, and the limit belongs to the SWI
family as a single-number mean-weight score, not to our modification of it.

### §20.3 A bug worth remembering: compare predictors ORIENTED

The first version of the benchmark differenced *signed* metrics and reported
thermostability beating length by **+0.40, p=0.0025**. That was an artifact: length
predicts Tm at ρ=−0.19, and differencing signed values adds the two magnitudes together.
A control on the far side of the null is a predictor with a sign, not a non-predictor.
Every comparison now orients each predictor (negating a score maps ρ→−ρ and AUC→1−AUC)
on the full sample, with the orientation held fixed across bootstrap resamples so the
control gets its best sign — conservative for the claim under test. The true gap was
+0.019.

### §20.4 Consequences

1. **Do not run Exp B on `solubility` and report it as a solubility result.** The axis
   can be steered and the move will be measurable, but the readout is not known to mean
   solubility. Either report it explicitly as "the SWI-residual axis" with §20.1 attached,
   or get an oracle first.
2. **Exp B on `thermostability` is defensible**, scored within the ≤400 aa band and
   reported alongside the control row — IVYWREL beats GRAVY there, which is the specific
   thing that makes it not a relabelled hydrophobicity experiment.
3. **Both references measure natural proteins.** A good number licenses a proxy as a
   readout on natural-like sequences, not on steered generations off the manifold — the
   same gap the degeneracy gate covers (§13.3). An independent learned predictor (an
   ESM-2 head trained on these two training splits, which we have not built) is what
   would close it, and is the only way to score a generation non-circularly.

## §21 A typicality selector over finished generations (2026-10-16)

Experiment 1B. Zhang et al. (arXiv:2608.18597) keep only guided candidates that stay
typical under a cheap density prior over natural activations, and report that this
recovers structural plausibility at matched guidance. Their statistic is a diagonal
Mahalanobis distance; ours would be the GLP's own flow-matching loss — the expensive end
of the same idea, which their App. F prices at ~90x Mahalanobis. Does the GLP loss carry
the signal at all?

No new generation and no re-embedding was needed: every Exp B run already persists
`diffusion_loss` for the finished, re-embedded sequence. `scripts/analyze_typicality_selector.py`
is a pure re-analysis of the three canonical runs (1,120 rows each, 3,360 pooled). Outcome
metric: fraction of rows the degeneracy gate rejects, in the selected top-k vs the parent
pool.

### §21.1 Headline: ranking by ASCENDING diffusion loss works, and survives stratification

Pooled over the three properties (74 degenerate of 3,360 = 2.2%):

| selector | k | pooled %degen | stratified %degen | Fisher p (strat.) |
|---|---|---|---|---|
| `glp_low` (ascending loss) | 0.05 | **0.0%** | 1.2% | 0.28 |
| `glp_low` | 0.10 | **0.0%** | 0.6% | 0.017 |
| `glp_low` | 0.20 | **0.0%** | **0.4%** | **7e-05** |
| `glp_low` | 0.50 | 0.2% | 0.8% | 5e-09 |
| `glp_high` (descending) | 0.20 | 3.3% | 4.3% | 1.0 |
| `glp_central` (nearest the real-activation baseline) | 0.20 | 4.3% | 5.2% | 1.0 |
| pseudo-perplexity | 0.05 | **34.5%** | 27.4% | 1.0 |

**Stratification is the load-bearing control.** Degeneracy rises with alpha, so a
selector merely correlated with alpha scores well by preferring low-alpha rows. Taking
the same top-k fraction *within* each (alpha, arm, direction) cell fixes the composition
by construction, and `glp_low` still cuts 2.2% → 0.4% at k=0.20. The effect is real, not
alpha leakage.

### §21.2 CORRECTION (same day): §21.1 was judged on the gate alone, and is half the story

The table above was computed before the `fold_confidence.csv` sidecar was merged, so
`plddt`/`ptm` read as empty (they are empty in the generation CSV by design — folding is a
separate stage) and the selector was judged only by the degeneracy gate. With structure
merged, the conclusion changes: **the two outcome metrics point in opposite directions.**

| selector (stratified, k=0.20) | %degen | clean-only pLDDT | pTM |
|---|---|---|---|
| pool | 2.2% | 53.3 | 0.254 |
| `glp_low` | **0.4%** | **44.8** (p=3e-81 worse) | 0.221 |
| `glp_high` | 4.3% | **61.1** (p=2e-63 better) | 0.338 |

Within CLEAN rows only — excluding every gate rejection, so this is not the junk's doing
— GLP loss correlates **+0.46** with pLDDT (within-stratum median +0.51). Higher loss =
better folding. So `glp_low` buys a junk-free set at the price of the least foldable clean
sequences, and `glp_high` buys +9 pLDDT while enriching junk ~2x.

The loss axis, by quintile (pooled, n=672 each):

| quintile | loss range | %degen | pLDDT |
|---|---|---|---|
| Q1 | 0.61-0.67 | 0.00% | 43.7 |
| Q2 | 0.67-0.71 | 0.15% | 51.0 |
| Q3 | 0.71-0.76 | 0.89% | 54.5 |
| Q4 | 0.76-0.83 | 6.70% | 58.2 |
| Q5 | 0.83-1.42 | 3.27% | 60.6 |

pLDDT climbs monotonically with loss while the junk concentrates in Q4-Q5 (degenerate mean
loss 0.813 vs clean 0.753, p=3e-13). The statistic conflates two different things at its
high end: well-folding proteins AND low-complexity junk are both "atypical". That is also
why `glp_central` was null — centrality mixes them.

**This means Zhang et al.'s mapping is the one that agrees with us, not the one that
disagrees.** Their filter keeps HIGH Mahalanobis distance (reject the inward collapse
toward the channel mean); an activation at the mean is cheap for the prior, i.e. LOW loss.
So their accept direction is our `glp_high`, and by their own outcome metric (pLDDT) it
reproduces their finding with the same sign: +9 pLDDT on clean rows. §21.3 below, written
before the merge, drew the opposite conclusion from the gate alone and is superseded.

### §21.3 SUPERSEDED by §21.2 — the direction as read from the gate alone

89% of generations score BELOW the real-activation diffusion-loss baseline (0.869) — they
are already "too typical", which is exactly the inward collapse Zhang et al. describe. The
natural inference is that a two-sided selector should win, and it does not: both
`glp_high` and `glp_central` are indistinguishable from the pool (p≈1) in every property
and at every k. Within the generated pool, *lower is better* despite the pool sitting on
the wrong side of the real-activation reference.

This is consistent with, and sharpens, §19.3's ban on absolute diffusion loss as a quality
metric: the absolute value is uninformative (and inverted) against real activations, while
the *relative ranking inside one pool* is informative. Quote it that way — as a
within-pool ranking, never as a quality score.

### §21.4 Pseudo-perplexity is not a weak baseline, it is an inverted one

The top 5% by pseudo-perplexity is **34.5% degenerate** against a 2.2% pool rate — a 15x
enrichment *for* junk, consistent in all three properties (39%, 27%, 39%). This is
finding 3 (§13.3) measured as a selector rather than as a group mean: pppl does not fail
to detect degeneracy, it actively prefers it. Any pipeline that selects candidates on
pseudo-perplexity is selecting junk.

### §21.6 What this does and does not establish

It establishes that the GLP loss ranks within-pool quality. It does NOT establish that
flow matching is needed for it: that is Step 2, the Mahalanobis baseline on the same
protocol (`scripts/rescore_typicality_baselines.py`, `submit_typicality_baselines.sh`),
whose job is to find out whether a ~90x cheaper Gaussian ties. If it ties, the paper says
flow matching adds nothing as a selector. Also bounded by the gate's low base rate: ~2%
means even the pooled test has limited power, and per-property rows (~20-30 degenerate
each) should not carry a conclusion alone.

### §21.5 The GLP loss is largely pseudo-perplexity with the sign flipped — except for its residual

On clean rows, Spearman(GLP loss, pseudo-perplexity) = **-0.589**. So "low GLP loss" is
substantially "high pppl", and the junk-removal result in §21.1 is not a new capability:
pppl used BACKWARDS does it better, and for free.

Stratified, k=0.20, pooled over the three properties:

| selector | %degen | clean pLDDT | cost |
|---|---|---|---|
| `glp_low` | 0.45% | 44.9 | unfoldable |
| **`pppl_high`** (pppl backwards) | **0.00%** | 46.4 | unfoldable, but free |
| `glp_high` | 4.32% | 61.1 | junk 2x |
| `pppl_low` (pppl as published) | 9.52% | 61.9 | junk 4.3x |

Neither raw metric gets both: every junk-free selection folds badly, and every
well-folding selection imports junk. **The part of the GLP loss that pppl does not explain
does get both.** Regressing loss on pppl and selecting on the residual (k=0.10 / k=0.20):

| selector | %degen | clean pLDDT |
|---|---|---|
| `resid_high` | **0.00%** / 0.30% (p=4e-04 / 1e-05) | **59.3** / 57.9 |
| `resid_low` | 11.0% / 7.3% | 49.3 / 49.2 |

0% degenerate AND +6 pLDDT over the pool, simultaneously — which neither pppl direction
nor either raw loss direction achieves. That is the only defensible form of the "GLP as a
new naturalness metric" claim: not a better pppl, but an **orthogonal** signal whose
residual resolves the junk-vs-foldability trade-off that pppl alone cannot.

**Status: EXPLORATORY, not a result.** `resid_high` was found by searching roughly six
selectors x two k values on the same three runs that produced every other number here. It
must be preregistered and tested on runs it was not chosen on before it goes in a paper.
Held-out candidates already on disk: the three 650M runs
(`esm650m_100m_4096_d24_steer/steering_diffmean_*`) and the `steering_diffmean_{thermo,solub}`
runs under `uniref50_500m_4096_d24_steering`.

### §21.7 Reading guide for this section

- §21.1 is correct about the gate and silent about structure. Do not quote it alone.
- §21.2 is the corrected joint picture; quote that.
- §21.3 is superseded and kept only so the error is traceable.
- §21.5's residual selector is a hypothesis, not a finding.
- Absolute diffusion loss remains banned as a quality score (§19.3). Everything here is a
  within-pool, within-stratum ranking.

## §22 Experiment 1A: the probing claim is NOT a candidate-budget artifact (2026-10-16)

The worry: for each concept the headline probing result picks the best single GLP
meta-neuron by validation AUC out of `n_blocks x d_mlp x |u_grid|` = 24 x 1280 x 3 =
**92,160** candidates, against the SAE's **10,240**. A 9x larger pool searched with
validation selection can win on its own, and nothing in the original run separated that
from learned structure. `run_probing.py --methods glp,glp_rand,sae` adds the untrained
arm: identical architecture at initialization, identical pipeline, same job.

**Setup check first.** The trained and SAE arms reproduce the headline run exactly — glp
0.8967 (headline 0.8969, diff −0.0002) and sae 0.8416 (exact) — so the control is
interpretable against them rather than against a stored number.

| arm | mean test AUC (104 concepts) | 95% CI |
|---|---|---|
| `glp` (trained) | **0.8967** | [0.8791, 0.9140] |
| `sae` | 0.8416 | [0.8207, 0.8623] |
| `glp_rand` (untrained) | **0.7853** | [0.7661, 0.8053] |

- `glp` − `glp_rand` = **+0.1113**, Wilcoxon p=9.3e-19; trained wins **103/104** concepts.
- `glp_rand` − `sae` = **−0.0563**, p=1.4e-13 — the untrained pool *loses to the SAE*.
- Of the 94 trained-GLP wins over the SAE, only **16 survive** with random weights.
- `glp_rand` picked u=0.9 for all 104 concepts (trained: 95x 0.9, 9x 0.5).

**Decision (preregistered in `launchers/submit_randinit_probing.sh`): §3.2 stands as
a result.** A 9x candidate budget of untrained nonlinear features does not beat the SAE,
so the margin is not the search budget. Job 47395974, 9m50s on one H100 — this control was
cheap and should have been run long ago.

~~Caveat: one init seed (1234). Additional seeds are queued.~~ Superseded — three seeds
now (jobs 47397156 / 47398262, 2026-10-16; `probing_randinit_s{7,2026}.json` in
`randinit_control_d24/metrics/`; seed 1234 re-derived from the per-concept rows matches
the table above exactly):

| init seed | `glp_rand` AUC | trained − rand | trained wins | rand − SAE | wins surviving |
|---|---|---|---|---|---|
| 1234 | 0.7853 | +0.1113 (p=9.3e-19) | 103/104 | −0.0563 (p=1.4e-13) | 16/94 |
| 7 | 0.7913 | +0.1053 (p=8.5e-19) | 104/104 | −0.0503 (p=3.9e-13) | 21/94 |
| 2026 | 0.7772 | +0.1195 (p=9.9e-19) | 102/104 | −0.0645 (p=3.8e-15) | 17/94 |

Seed-to-seed SD of the mean is **0.007** (range 0.014) against a 0.11 gap: the verdict
does not depend on the draw. Stronger still, taking the **best of the three seeds per
concept** — tripling the untrained budget again, to ~276k candidates — reaches only
0.8086, still below the SAE (p=3.4e-08). Wilcoxon tests are paired over 104 concepts.

## §23 Held-out test of the residual selector (650M): partially confirmed

Preregistered in `docs/PREREG_residual_selector.md` **before** these numbers were seen.
Held-out data: the three ESM-2 650M steering runs (3,360 rows, 86 degenerate = 2.6%), a
different model scale from the 8M runs §21 searched.

Stratified, k=0.10 primary; clean pLDDT is over gate-passing rows on both sides:

| selector | %degen (pool 2.6%) | p | clean pLDDT | Δ | p |
|---|---|---|---|---|---|
| `resid_high` | **0.3%** | 0.0011 | 61.6 | +1.6 | 0.17 |
| `glp_high` | **0.9%** | 0.022 | **70.5** | **+11.5** | 2e-31 |
| `glp_low` | 0.6% | 0.006 | 49.5 | −11.9 | 1e-35 |
| `glp_central` | 0.6% | 0.006 | 67.0 | +7.6 | 5e-15 |
| `pppl_low` (published) | 16.4% | 1.0 | 72.8 | +13.8 | 4e-37 |
| `pppl_high` (inverted) | 0.0% | 1e-04 | 44.3 | −17.7 | 1e-79 |

**Verdict on the preregistered hypothesis: PARTIALLY CONFIRMED.** `resid_high` clears the
degeneracy criterion (0.3% ≤ 2.6% pool, p=0.0011) and **fails** the foldability criterion,
which required ≥ +3 clean pLDDT at p<0.01: it gets +1.6 (p=0.17) at k=0.10 and +2.4
(p=0.0018) at k=0.20. Per the rule, it is reported as a one-sided selector — junk removal
at no foldability cost — and **not** as resolving the trade-off. The +6 pLDDT seen at 8M
did not transfer.

**The bigger finding is that `glp_high` works on BOTH axes at 650M**: +11.5 clean pLDDT
(p=2e-31) *and* degeneracy 0.9% against a 2.6% pool. This is exactly Zhang et al.'s
result, in their direction (keep the less-typical/high-loss candidates), and it is on
held-out data at a different scale. It is also *better* than at 8M, where `glp_high`
enriched junk 2x (4.3% vs 2.2%).

**So the loss-vs-junk relationship is scale-dependent and the 8M trade-off is the
exception, not the rule.** At 650M there is no trade-off to resolve, which is why the
residual — built to resolve one — adds nothing there. Caveat on multiplicity: `glp_high`
was among the selectors searched at 8M, so its held-out number is a legitimate
out-of-sample estimate, but choosing it *because* it won here would be a fresh search;
the effect size (p=2e-31) is not plausibly a multiplicity artifact.

**Still true at both scales:** pseudo-perplexity as published is inverted for junk
(16.4% at 650M, 34.5% at 8M), and its inverse is junk-free but structurally terrible
(−17.7 pLDDT). The only selector that is good on both axes is the GLP's, in the high-loss
direction.

## §24 Step 2: the Gaussian ties the GLP as a selector at 8M (2026-10-17)

Job 47412157 (1m40s, acc_debug) rescored the three canonical 8M Exp B runs with the
Mahalanobis distance from the same re-embedding pass that recomputes the GLP loss. The
self-check passes on all three (Spearman recomputed vs stored loss 0.986 / 0.981 / 0.985),
so both statistics sit on the same protocol. Augmented CSVs:
`$GLP_RUNS_ROOT/typicality_rescored/<run>/`; table: `runs/typicality_selector/`.

**The two statistics are nearly the same ranking:** Spearman(GLP loss, d_M) = 0.952 /
0.946 / 0.958 per run, unchanged on clean rows only. Pooled, stratified, n=3360:

| selector | k | %degen (pool 2.2%) | clean pLDDT Δ |
|---|---|---|---|
| `glp_high` | 0.20 | 4.3% | +9.7 (p=2e-63) |
| `mahalanobis_high` | 0.20 | 4.5% | +10.2 (p=2e-68) |
| `glp_low` | 0.20 | 0.4% | −10.7 |
| `mahalanobis_low` | 0.20 | 0.3% | −11.4 |
| `resid_high` (GLP, pppl removed) | 0.10 | 0.0% | +6.6 (p=8e-20) |
| `maha_resid_high` (same, on d_M) | 0.10 | 0.0% | +7.6 (p=2e-24) |
| `resid_high` | 0.20 | 0.3% | +5.8 |
| `maha_resid_high` | 0.20 | 0.0% | +6.4 |

**Decision: the Gaussian ties.** The launcher's preregistered wording was "flow matching
earns nothing as a selector"; the project framing (user, 2026-10-17) is that the GLP does
not need to *beat* Mahalanobis here — **parity is the claim**: the GLP is as good a
post-hoc selector as the dedicated statistic, *and* is a generative prior that can edit
and generate on-manifold, which a Gaussian cannot (the remaining tests). What the paper
must not claim is a selector advantage. Every direction the GLP selects in, the Gaussian matches or slightly beats, at ~90x
less cost — including the residual construction of §21/§23, which was the last candidate
for "something only the GLP knows". The residual's value is real but it is a property of
*atypicality net of pseudo-perplexity*, not of the diffusion prior.

**Not yet tested: 650M**, where §23's held-out result (glp_high good on both axes) was the
strongest. That needs a 650M Mahalanobis fit (`scripts/fit_mahalanobis.py` on the 650M
store) before the scale dependence can be credited to the GLP rather than to atypicality.
Until then the selector subsection should claim parity, not an advantage, at any scale.

## §25 Step 2 at 650M: parity confirmed, and the two statistics split the two axes (2026-10-17)

Job 47412667 (6m30s, acc_debug) fitted d_M on the 650M layer-18 store (500k rows, d=1280,
cond 4.5e3) and rescored the three held-out §23 runs. Self-check passes on all three
(Spearman recomputed vs stored loss 0.995 / 0.994 / 0.995). Spearman(loss, d_M) = 0.944 /
0.944 / 0.948 — the same near-collinearity as 8M, so the parity finding of §24 is not
scale-specific.

Pooled, n=3360, pool 2.6% degenerate; the **stratified** column is the one the decision
rule reads, and clean pLDDT is over gate-passing rows on both sides:

| selector | k | %degen (strat) | p | clean pLDDT Δ |
|---|---|---|---|---|
| `glp_high` | 0.10 | **0.9%** | **0.0215** | +11.5 |
| `mahalanobis_high` | 0.10 | 1.2% | 0.058 (ns) | **+14.1** |
| `glp_high` | 0.20 | **1.3%** | **0.0132** | +10.3 |
| `mahalanobis_high` | 0.20 | 2.4% | 0.434 (ns) | **+13.1** |
| `resid_high` | 0.10 | 0.3% | 0.0011 | +1.6 (ns) |
| `maha_resid_high` | 0.10 | 0.0% | 1e-04 | **+3.3** (p=0.001) |

**Verdict: parity, with the axes split.** On **junk removal under stratification** the GLP
is the one that clears the rule at the primary k — `glp_high` p=0.0215 where
`mahalanobis_high` is non-significant (p=0.058, and p=0.434 at k=0.20). On **foldability**
d_M leads by ~2.6 pLDDT. Neither dominates, which is exactly the parity claim: a 1280-d
Gaussian fitted in minutes is as good a post-hoc selector as a trained flow-matching prior,
and the prior's value has to come from what d_M structurally cannot do — editing and
generating on-manifold (untested).

**The 500k-row fit was not undersampled** (checked 2026-10-17, job 47413867 step 1): a
refit at **2M rows** moves nothing — p50 34.085 -> 34.027, p90 46.221 -> 46.217, p95 50.074
-> 50.114, p99 61.475 -> 61.461, cond(Sigma) identical at 4.527e3, p99/p50 1.80 -> 1.81. So
d_M's lead on the pLDDT axis is a property of the statistic, not of a thin fit. Written to
`mahalanobis_2m.pt`, deliberately not over the `mahalanobis.pt` SS25 was computed from.

Two caveats against over-reading d_M's pLDDT lead: the fit's own diagnostic says it is
crude (p99/p50 = 1.80 against a Gaussian's ~1.1, i.e. the activation distribution is much
heavier-tailed than the fit assumes), and `pseudo_perplexity` beats both on pLDDT (+17.6)
while selecting 9.7% junk — a reminder that the pLDDT column alone ranks the junk-seeking
selectors highest. The §23 reading stands otherwise: `resid_high` still clears degeneracy
and still fails its preregistered +3 pLDDT bar (+1.6, p=0.17), though its Gaussian twin
`maha_resid_high` does clear it (+3.3, p=0.001).

## §26 The 8M probing numbers hold on the whole eval set (2026-10-17)

Job 47413867 step 2 (15m31s, acc_debug). Both the headline 0.8969 and §22's control ran
with `--n-shards-per-split 1` — shard_0 + shard_4, **1.26M of 5.05M eval residues (25%)**,
a default from `submit_probing_pipeline.sh:46` that existed to bound a cache on a 16GB Mac.
All three arms always saw the same residues, so the comparison was never unfair; what was
unverified is whether the absolute AUCs survive the other 75%. They do.

Full set: valid (2,531,519 x 320), test (2,521,877 x 320). The concept list is frozen
(`frozen_concepts.json`, 224 candidates) so nothing new was invented, but **110 concepts
now clear `--min-pos 100` against 104 before** — six that previously lacked positives:
Domain_GOLD, Domain_Orange, Domain_SOCS box, Motif_Effector region, Zinc finger_C2H2-type,
Zinc finger_C2H2-type 4.

**On the same 104 concepts** (so this is comparable with §22 row for row):

| arm | 25% | 100% | Δ | Wilcoxon |
|---|---|---|---|---|
| `glp` | 0.8967 | **0.9024** | +0.0057 | p=0.12 (ns) |
| `sae` | 0.8416 | **0.8462** | +0.0045 | p=0.35 (ns) |
| `glp_rand` | 0.7853 | **0.7915** | +0.0062 | p=0.12 (ns) |

All three rise by the same ~0.005 and none significantly: **the margins, which are what
§3.2 and §22 claim, are unmoved.**

| margin (104 concepts) | 25% | 100% | p at 100% | wins |
|---|---|---|---|---|
| GLP − SAE | +0.0550 | **+0.0562** | 1.6e-18 | 101/104 |
| GLP − untrained | +0.1113 | **+0.1109** | 8.5e-19 | 104/104 |
| untrained − SAE | −0.0563 | **−0.0547** | 1.2e-15 | 13/104 |

On all **110**: glp 0.9026, sae 0.8453, glp_rand 0.7911; GLP − SAE +0.0574 (p=1.9e-19,
106/110), GLP − untrained +0.1115 (110/110), untrained − SAE −0.0542.

**Consequence for the paper:** the margin is safe, but the quoted absolute is not exactly
right — Tab. 2's 0.897/0.842 become **0.902/0.846** on the full set (or 0.903/0.845 over
110). Either is defensible; what is not defensible is quoting the 25% numbers as if they
were the whole set. Prefer the 110-concept full-set row and say the eval set is complete.

**Where the extra data landed.** Median positives per concept went 650 -> 2,652, and
concepts at the 3,000 cap went 11/104 -> 45/104, so this was not a tweak at the margins:
89% of concepts had more data to work with. The per-concept AUC moved more in the
sparse ones (mean |Δ| 0.0229 in the sparsest quartile vs 0.0087 in the 11 already
saturated), but the rank correlation between sample size and |Δ| is weak and not
significant (Spearman −0.125, p=0.20) — so this is extra stability, not a bias that the
25% run was exploiting in one direction.

## §27 Experiment 1A at 650M: the control transfers to the larger pool (2026-10-17)

Job 47414574 (46m58s, acc_debug), the control §22 left open. This is the scale where the
search-budget objection is strongest: best-of-pool selection over
24 x 5120 x 3 = **368,640** GLP candidates against the SAE's 10,240, a **36x** asymmetry
where 8M had 9x. The trained and SAE arms reproduce the scaling run exactly (0.9380 and
0.8899 against the stored 0.938/0.890), so the control is read against them.

| arm | mean test AUC (166 concepts) | 95% CI |
|---|---|---|
| `glp` (trained) | **0.9380** | [0.9248, 0.9501] |
| `sae` | 0.8899 | [0.8716, 0.9073] |
| `glp_rand` (untrained) | **0.8104** | [0.7882, 0.8317] |

- `glp` − `glp_rand` = **+0.1276**, p=2.0e-28; trained wins **160/166**.
- `glp_rand` − `sae` = **−0.0795**, p=3.8e-13 — the untrained pool **loses to the SAE**,
  by a *larger* margin than at 8M (−0.056) despite four times the candidates.
- Of the 153 trained-GLP wins over the SAE, only **40 survive** random weights.
- `glp_rand` picked u=0.9 for 165/166 concepts (same degenerate preference as at 8M).

**Verdict: the 650M reproduction is now an independently controlled result.** A 36x
candidate budget of untrained nonlinear features does not reach the SAE, so neither
scale's margin is a search artifact. Note the direction of the scaling: quadrupling the
untrained pool bought it only +0.025 (0.785 -> 0.810) while the gap to the SAE *widened*,
which is the opposite of what a budget artifact would do.

**Caveat:** one init seed (1234) at this scale. The 8M three-seed spread was 0.007
(§22), so a seed sweep here is unlikely to move a 0.08 gap, but it has not been run.

### §26.1 The 8M table, complete and on one basis (2026-10-17)

Job 47416191 (6m23s) added the two baselines §26 left at 25%, so every 8M arm is now on
the full evaluation set and the paper's column can be replaced wholesale rather than
footnoted.

| representation | 25% / 104 | 100% / 104 | **100% / 110** | 95% CI (110) |
|---|---|---|---|---|
| GLP | 0.8967 | 0.9024 | **0.9026** | [0.8870, 0.9180] |
| SAE | 0.8416 | 0.8462 | **0.8453** | [0.8255, 0.8649] |
| ESM FFN (`raw_mlp`) | 0.8762 | 0.8767 | **0.8768** | [0.8592, 0.8939] |
| residual stream (`raw_layer`) | 0.8269 | 0.8326 | **0.8329** | [0.8150, 0.8503] |
| untrained GLP | — | 0.7915 | **0.7911** | [0.7727, 0.8095] |

Every arm moves by at most +0.006 and `raw_mlp` by +0.0006, so the 25% basis was not
distorting any single number. Paired margins over 110 concepts:

| margin | Δ | p | wins |
|---|---|---|---|
| GLP − SAE | +0.0574 | 1.9e-19 | 106/110 |
| GLP − ESM FFN | +0.0258 | 1.3e-14 | 94/110 |
| GLP − residual stream | +0.0698 | 1.7e-19 | 105/110 |
| GLP − untrained GLP | +0.1115 | 8.7e-20 | 110/110 |

**Use this table.** `docs/5pages_new.tex` Tab. 2's 8M column (0.897 / 0.842 / 0.876 /
0.827 at n=104) becomes **0.903 / 0.845 / 0.877 / 0.833 at n=110**, with the untrained
control as a fifth row. The ordering and every significance statement is unchanged; the
ESM-FFN margin remains the narrowest at +0.026 and is still paired-significant.

## §28 Step 3A: the prior knows WHERE to edit (2026-10-17)

The first experiment aimed at what §24–§25's parity finding leaves open. A Mahalanobis
distance ties the GLP at *ranking finished sequences*; choosing which positions to rewrite
is a job a covariance cannot do, so it is where a trained prior has to earn its cost.

Only Algorithm 1 line 3 changes: each round's k positions are ranked by the GLP's own
per-position flow-matching loss instead of drawn uniformly. **k is identical in all three
arms** (`round(mask_fraction * L)`), so this swaps which positions move, never how many —
the matched-budget requirement `docs/PLAN_steps_3_4.md` fixed in advance. Density scoring
draws from its own generator, so the arms do not differ in generation noise either.

Jobs 47417168 (generation, 19m15s) + 47417947 (folding, 30m35s). GRAVY, raw alphas 0/1/5
from the canonical grid, both directions, 20 starts each: 240 generations per arm, all
folded. Paired on the 240 cells every arm shares.

| arm | %degen | Fisher p | clean pTM | Δ vs random | p | efficacy Δ (α=5) | p |
|---|---|---|---|---|---|---|---|
| `random` (control) | 2.9 | — | 0.2675 | — | — | — | — |
| `off_manifold` | 5.4 | 0.253 | **0.3138** | **+0.0463** | 6.2e-08 | +0.079 | 0.628 |
| `typical` | 2.5 | 1.000 | 0.2372 | −0.0316 | 1.5e-05 | **−0.248** | 0.003 |

Clean pLDDT: **63.44** (off_manifold) vs 54.97 (random) vs 46.06 (typical), i.e. **+8.47**
(p=8.3e-12) and **−9.20** (p=1.3e-16).

**Verdict per the preregistered rule: `off_manifold` WINS, `typical` LOSES.** Masking the
positions the prior finds least protein-like buys **+0.046 pTM / +8.5 pLDDT at a matched
edit budget and at matched steering efficacy** (the attributable effect at α=5 is
statistically indistinguishable, p=0.63 — the foldability is not bought by steering less).

**The mirror symmetry is the strongest evidence that the signal is real.** The two
variants are opposite instructions to the same ranking, and they land almost symmetrically
either side of the random control (+8.5 and −9.2 pLDDT). A spurious selection rule would
not produce a sign-dependent dose-response; it would produce noise in both directions.
`typical` also steers *less* effectively (−0.248, p=0.003), which fits: rewriting
well-determined residues spends the budget where the property is already settled.

**Three caveats, none of which the result can be quoted without.**
1. **GRAVY only, one property.** Per the plan this earns extension to the other two, not a
   general claim.
2. **The junk increase is unresolved, not absent.** 2.9% → 5.4% is a 1.9x rise that fails
   significance at n=240 (p=0.253). Reading p=0.253 as "no cost" would be wrong; the test
   is underpowered for a rate this low. The next run should be sized for it.
3. **Both arms remain structurally mediocre.** pTM 0.31 against ~0.74 for a natural
   protein: this moves the decoding loop's fixed point (§13 finding 5), it does not escape
   it.

## §29 Step 3A across the rounds grid: the effect is 30-round-specific (2026-10-17)

Jobs 47433793 (generation, 9m27s, six arms) + 47434203 (folding, 59m54s, 1440 sequences).
GRAVY, raw alphas 0/1/5, both directions, 20 starts each, `--mask-selection` x
`--n-rounds` {1, 10}; the 30-round cell is §28's, unchanged and re-read from disk. Paired
per (direction, corrected, alpha, init) on rows clean in both arms.

The question was the opposite of what came out. At 10% masking, 30 rounds rewrites every
position ~3x, so position *choice* should matter LEAST there and most at 1 round, where
the ranking is applied once and nothing is mixed away. Measured, against `random`:

| cell | arm | n | Δ pTM | p | Δ pLDDT | p | efficacy Δ (α=5) | p |
|---|---|---|---|---|---|---|---|---|
| r1 | `off_manifold` | 234 | **−0.0093** | 4.2e-03 | −0.18 | 0.14 | −0.022 | 0.50 |
| r1 | `typical` | 234 | −0.0007 | 0.71 | −0.66 | 0.18 | −0.045 | 0.042 |
| r10 | `off_manifold` | 232 | +0.0182 | 2.0e-02 | **+6.01** | 4.9e-09 | −0.015 | 0.78 |
| r10 | `typical` | 234 | **+0.0309** | 2.8e-03 | −0.87 | 0.48 | −0.181 | 0.013 |
| r30 | `off_manifold` | 227 | **+0.0463** | 6.2e-08 | **+8.47** | 8.3e-12 | +0.079 | 0.63 |
| r30 | `typical` | 229 | −0.0316 | 1.5e-05 | −9.20 | 1.3e-16 | −0.248 | 0.003 |

**`off_manifold`'s advantage grows monotonically with round count and reverses sign at 1
round**: −0.009 → +0.018 → +0.046 pTM. Under the preregistered rule (foldability at
p<0.01, no significant cost in junk or efficacy) r1 **LOSES** — significantly worse than
random — and r10 is **not significant**; only r30 wins. Both new cells are a DISCARD.

**Three consequences, in order of how much they cost.**

1. **§28's result must be quoted as 30-round-specific.** It is not "the prior knows where
   to edit"; it is "at 30 rounds, concentrating a repeated edit budget on the prior's worst
   residues helps". Nothing in the 1-round cell supports the general claim, and the general
   claim is what the §28 note reads as.
2. **The mirror symmetry — §28's strongest evidence — does not replicate at 10 rounds.**
   There `typical` *improves* pTM (+0.031, p=0.003) while `off_manifold` is marginal, i.e.
   both directions move the same way, which is what §28 said a spurious rule would look
   like. What does survive at every round count is the **efficacy** asymmetry: `typical`
   steers monotonically worse (−0.045 / −0.181 / −0.248, significant at r10 and r30) while
   `off_manifold` is indistinguishable from random throughout. The sign-dependence is real
   in *efficacy*; in *foldability* it exists only at r30.
3. **pTM and pLDDT disagree for `typical` at r10** (+0.031 pTM, p=0.003 vs −0.87 pLDDT,
   ns). Per §13 finding 3 that is a reason to report both and trust neither alone — and
   the two metrics agree everywhere else in the grid, so the disagreement is specific to
   that cell.

**A new measurement worth more than the step-3A verdict: the decoding loop's fixed point is
reached by round 10, not gradually over 30.** The `random` control's own absolute level:

| rounds | clean pTM | clean pLDDT |
|---|---|---|
| 1 | **0.4440** | **70.78** |
| 10 | 0.2653 | 53.41 |
| 30 | 0.2667 | 55.26 |

r10 and r30 are indistinguishable while r1 sits far above both. §13 finding 5 established
that the loop converges to a start-independent fixed point (0.214 pTM); this locates *when*
— the damage is essentially complete by 10 rounds, and rounds 10→30 buy no further
foldability loss. Steering efficacy, meanwhile, keeps growing over that same stretch (the
α=5 attributable effect is +0.07..+0.12 at r1 against +0.4..+1.0 at r10). So the round count
is not a single quality/efficacy dial: it is cheap in foldability terms after round 10,
because there is nothing left to lose.

**This reframes what `off_manifold` does.** It is not "pick better positions so you damage
less" — at 1 round, where that mechanism would show, it is slightly *harmful*. The benefit
appears only once the loop is at its fixed point and keeps rewriting, and scales with the
number of passes, which is the signature of iterative repair rather than of a better first
choice. Whether that is worth having is a separate question from the one §28 asked: it buys
+8.5 pLDDT at an operating point that is already past the cliff, and r1 reaches pLDDT 70.8
without any help from the prior at all.

## §30 Step 3B's criterion, before the arms: the GLP loss does not track the damage (2026-10-17)

Two pilots (jobs 47436421, 47437418/47437*) plus an estimator-noise diagnostic (47437120)
run before the real arms exist, so the criterion could be fixed on the monitored signal
alone and never on pTM. `--stop-criterion glp_patience` stops a sequence once the GLP's
sequence-level diffusion loss has failed to improve on its running minimum for 3 rounds.

**The criterion is well-posed.** Mean stop round 6.50 of a 30 ceiling, SD 2.60, range 4-14,
nine distinct values, 0/24 hitting the ceiling. The spread is what the permuted control
needs; without it the control would equal the treatment by construction.

**But it was partly reading its own Monte-Carlo noise, and the fix barely moves it.** The
loss is an estimate over `--n-repeats` draws of (t, eps), 4 by default.
`adhoc_3b_estimator_noise.py` measured the estimator's SD on fixed activations against the
mean round-to-round change (0.02246 over 129 consecutive pairs):

| n_repeats | estimator SD | ratio to signal | share of compared variance that is noise |
|---|---|---|---|
| 4 (default) | 0.01025 | 0.46 | **~27%** |
| 8 | 0.00748 | 0.33 | ~14% |
| 16 | 0.00504 | 0.22 | ~6% |
| 32 | 0.00362 | 0.16 | ~3% |

Noise in a running-minimum rule is **not symmetric** -- it turns real improvements into
"failed to improve" but not the reverse -- so it biases the criterion toward stopping early,
which is what the 7/24 pile-up at the floor (round 4, the earliest possible at patience 3)
looked like. Re-running at 16 repeats changed almost nothing: mean 6.38 -> 6.50, SD
2.24 -> 2.60, floor 7/24 -> 6/24. The noise decomposition does check out quantitatively
(mean |delta| fell 0.02246 -> 0.01920 against 0.0201 predicted), so the measurement was
right; the criterion simply was not noise-driven. `--stop-n-repeats` is its own flag, 16 in
the launcher, so every other column stays comparable with existing runs.

**The premise behind the criterion is NOT supported, and this is the part that matters.**
The rationale was that the natural start is on-manifold and the Gibbs loop drifts it off, so
the loss should rise and the first sustained failure to improve marks where the sequence
breaks. It does not rise. At 16 repeats the loss is higher at the last round than the first
in only **11 of 24** sequences -- a coin flip -- and a typical trajectory wobbles without
trend (0.6315 0.6436 0.6297 0.6434 0.6540 0.6527 at 4 repeats).

Read against §29 this is sharp: over the same stretch of rounds, clean pTM collapses from
0.444 (r1) to 0.265 (r10) while the GLP's own loss stays flat. **The prior's loss does not
track the degradation that actually destroys the protein.** This predicts 3B's adaptive arm
will not beat its matched control, and names the reason -- not "there were spare rounds" but
"the monitored signal is not a damage signal". The existing ban on absolute diffusion loss as
a quality metric (§19.3) extends here: it does not work within a trajectory either.

The arms are still worth running, because the plan's decision rule needs the matched control
to say any of this, and because a stop-round distribution that correlates with nothing is a
different (stronger) negative than one never measured.

## §31 Step 3B: the prior's stop round predicts the outcome but does not improve it (2026-10-17)

Jobs 47438042 (both arms, 5m24s) + 47438464 (folding, 21m13s). GRAVY, raw alphas 0/1/5,
both directions, 20 starts each, patience 3, `--stop-n-repeats 16`, ceiling 30. The adaptive
arm stopped at **7.76 rounds on average** (SD 3.47, range 4-14+), 0/240 hitting the ceiling.

**The control came out exactly matched**, which the analyzer checks before computing anything
and refuses to decide without: identical stop-round multiset, mean 7.763 in both arms, and
0/240 sequences keeping their own round (a complete derangement). Only WHICH sequence got
which budget differs.

| arm | %degen | clean pLDDT | clean pTM |
|---|---|---|---|
| `glp_adaptive` | 2.5 | 55.98 | 0.2949 |
| `random_stop` (control) | 2.5 | 55.44 | 0.2869 |
| `fixed30` (§28's `random`) | 2.9 | 55.26 | 0.2667 |

**Verdict per the preregistered rule: NO WIN.** Paired on the 240 shared cells, adaptive vs
the matched control gives clean pTM **+0.0080 (p=0.14)**, pLDDT **+0.54 (p=0.29)**, efficacy
at α=5 **+0.025 (p=0.36)**, junk identical (Fisher p=1.000). Step 3B does not extend to the
other properties.

**The plan's prescribed wording for a null is not right here, and should not be used.** It
says to report "the GLP signal adds nothing, there were merely spare rounds". But the gain
over 30 fixed rounds is itself only +0.029 pTM at **p=0.18** — not significant either. There
were no spare rounds to harvest: §29 had already located the loop's damage as essentially
complete by round 10, and the stop rounds here live in 4-14, so the whole range sits past
the cliff. Stopping at 8 instead of 30 buys almost nothing.

**What is new is a dissociation, and it survived the obvious confound.** Within the adaptive
arm the stop round correlates with the outcome; in the permuted control it does not:

| arm | stop_round vs pTM | vs pLDDT |
|---|---|---|
| `glp_adaptive` | **ρ=−0.246**, p=1.5e-04 | **ρ=−0.316**, p=8.1e-07 |
| `random_stop` | ρ=−0.068, p=0.30 | ρ=−0.062, p=0.35 |

The confound to kill first was **length**: `k = round(0.10·L)`, longer sequences give a
smoother loss estimate and so might trigger patience later, and length correlates with fold
here (ρ=+0.28 with pTM). It is not that. Stop round and length are unrelated
(**ρ=−0.009, p=0.90**), and the partial correlations controlling for length are unchanged:
**−0.249** (p=1.2e-04) for pTM and **−0.309** (p=1.5e-06) for pLDDT, against −0.050/−0.049
in the control.

So: the control proves round count alone buys nothing across 4-14 rounds, and the adaptive
correlation is therefore not round count — it is the criterion **identifying** which
sequences end up folding well. The sign says how: ρ is NEGATIVE, so the sequences the
criterion lets run longest are the ones that fold worst. That is not "detecting breakage and
stopping in time"; it is a passive readout — a sequence whose loss trajectory wanders never
settles into a running minimum, so patience takes longer to fire, and that same wandering
marks a sequence that folds badly.

**The prior's loss is predictive but not actionable at this operating point.** Reading it as
a ranking works (ρ=−0.31 on pLDDT); acting on it by stopping earlier does not, because the
damage is already done by the time the range begins. This is the same shape as §24-§25,
where the GLP ties a Mahalanobis distance at *ranking finished sequences* while the editing
question stayed open: the prior keeps proving it can tell good from bad and failing to
convert that into a better edit.

**Open, and cheap:** whether the stop round is reading the *starting* protein's foldability
rather than the trajectory's damage. The starts are natural proteins with known pTM in other
runs but are not folded in this one, so it is one folding job away and would separate
"predicts the sequence it began from" from "predicts what the loop did to it".

## §32 Geodesic steering: the path does nothing, and the destination result does not survive the median (2026-10-18)

Jobs 47463967 (pilot, n=12), 47464496 and 47465352 (n=40, three properties, two
formulations). Behaviour-space readout: expected property under p(aa) from ONE forward
pass, so nothing here passes through the masked-Gibbs loop or its fixed point. The
differentiable ESM head validates against the model's own logits at relative error 0.00e+00
before each run.

Two formulations against the chord `h + alpha*v` at the canonical alpha=0.257:
`geodesic` (same diff-of-means direction, N small steps each followed by a corrector step
down grad E) and `levelset` (destination is the surface {h : prop(h)=target} at the
chord's own achieved value, with a tolerance band; the property is read through ESM-2's
head, independently of v).

**The geodesic arm does nothing to the protein.** On the TRUE property of the argmax
sequence -- the only column neither arm optimises -- it is null in all three properties
(1-sided p = 0.66 / 0.36 / 0.36, median 0.0000, 2-3 wins of 40). What it does do is lower
the GLP's own energy, 40/40 and p=1.8e-12, i.e. it makes the activation more typical
*without changing what the model would write*. Redistributing the same direction buys
nothing, which is now the third independent result saying so (4A's spread push, 3A at
r1/r10, this).

**The level set result does NOT survive the median, and the earlier reading of it was
wrong.** Reported as means it looks dominant: the true argmax property moves 2.7x / 3.6x /
1.7x the chord's, at negative off-manifold cost on two of three. But the MEDIAN difference
is exactly 0.0000 for gravy and charge (19/40 and 16/40 wins): for more than half the
starting proteins the curved arm does not flip a single residue relative to the chord, and
the positive mean is carried by a minority. Only instability has a positive median
(+0.5022, 21/40, p=0.0084).

**The measurement is caught between two readouts and neither settles it.** `E[prop]` is
sensitive but is exactly what the level set optimises, so it is circular; the argmax
sequence is independent but is a discrete readout of a continuous change, and a median of
exactly zero says it is too coarse to see most of what happened. Until that is resolved,
"the level set beats the chord" cannot be claimed -- what is established is that it reaches
a far more typical activation (self-scored) and changes the written sequence for a minority
of starts.

Also fixed here: a cost/effect column computed as a mean of per-sequence ratios, whose
near-zero denominators made it meaningless (it printed 47.3 vs 7.17 where the means differ
by ~7%); it is now a ratio of means. And a mislabelled row that printed `chord - curved`
under a `curved - chord` header -- the conclusion was unaffected, the label was not.

### §32.1 Correction: re-reading §32 off the raw per-sequence arrays (2026-10-18)

Re-ran the comparison from `runs/geosteer_*.npz` directly (columns
`glp_energy,expected_prop,proj_on_v,moved,true_argmax_prop`, rows `base / chord / curved`).
Three of §32's readings change, two against it and one in its favour.

**1. The circularity argument against `E[prop]` is backwards, and the column is usable.**
§32 discards `E[prop]` as "exactly what the level set optimises". If that explained the
level set's advantage, `E[prop]` would come out HIGHER for it. It comes out LOWER --- the
level set reaches 88% / 62% / 100% of the chord's `E[prop]` effect while its argmax moves
2.67x / 3.58x / 1.66x. The two readouts point in opposite directions, so whatever the level
set is doing, it is not winning by optimising its own metric. Separately, `E[prop]` is NOT
circular for the geodesic arm at all: that arm optimises E, not the property.

**2. The geodesic's behavioural null survives the sensitive readout, at matched movement.**
On `E[prop]` the geodesic keeps 94% / 98% / 98% of the chord's effect while travelling
97% / 98% / 96% as far. The deficit is proportional to the shorter step, i.e. per unit of
perturbation the two are a wash. The p=1e-10 paired difference is that 2-4% offset, not a
behavioural cost. And the null is not a resolution floor: the argmax readout ties on
88-90% of starts for the geodesic but on only 28-45% for the level set, so the same column
that sees nothing in the geodesic resolves the level set fine.

**3. "Does not survive the median" over-called it --- the median is a tie artifact.** With a
third of pairs exactly zero, the median lands inside the tie mass by construction. The sign
test on non-tied pairs: gravy +19/-8 (p=0.052), charge +16/-6 (p=0.053), instability
+21/-8 (p=0.024), and the median of the non-ties is positive in all three (+0.0422,
+0.0068, +0.7447). That is not a null; it is a consistent, borderline-significant positive
across three properties. (The three are NOT independent --- same 40 starts, coupled
properties --- so do not combine the p-values.) §32's conclusion stands, but the reason is
item 1, not the median.

**4. New, and the reason the alpha sweep is running: the geodesic's typicality gain may
just be "it moved less".** It recovers only 7.3% / 15.7% / 20.2% of the energy the chord
spends, and per sequence that recovery correlates with the movement shortfall at
**r=+0.861 / +0.964 / +0.985**. Extrapolating the chord's own cost-per-distance says the
geodesic beats a merely-shorter chord by 2.7x / 7.4x / 5.3x (linear in d) or 1.4x / 3.7x /
2.7x (quadratic) --- but that is an extrapolation from one measured point, and for gravy
under the quadratic model the margin is 1.4x. `submit_geodesic_alpha_sweep.sh` measures the
chord at alphas bracketing the curved arm's |move| so this is an interpolation instead.

**5. The level set's energy falls BELOW the natural activation's** --- 0.599 and 0.593
against baselines of 0.942 and 0.970. That is not "more typical". `argmin E + hinge` returns
the MODE of the conditional, and in high dimension the mode sits off the typical set, so an
activation scoring better than real data is a symptom, not a result. The `moved` column
agrees: on instability the level set travels 16% of the chord's distance and still reports
1.66x the argmax effect.

Net: the activation-space / behaviour-space dissociation in the geodesic arm is real (item
2), its magnitude is small and not yet separated from a shorter step (item 4), and the level
set's apparent on-manifoldness is mode-seeking (item 5).

**6. The scale nobody put in units: the whole argmax comparison is one or two residues.**
Expressed against the natural spread of the 40 starting proteins (SD 0.499 GRAVY, 0.092
charge/residue, 8.63 instability), every arm's effect on the written sequence is tiny ---
chord +0.027 / +0.025 / +0.076 SD, geodesic +0.027 / +0.027 / +0.080 SD, level set
+0.072 / +0.089 / +0.126 SD. In residues, over starts of L~140: the chord changes **0.6**
GRAVY-equivalent residues and **0.2** charge-equivalent ones, the level set **1.7** and
**0.6**. So the level set's headline "2.67x / 3.58x / 1.66x the chord" is 2.67x of
sub-residue, and the 88-90% tie rate in the geodesic arm is exactly what a one-residue
effect looks like through a discrete readout. This is one forward pass at alpha=0.257, so
small is expected --- but it means the argmax column cannot adjudicate between the arms,
and it is why §32's median came out at 0.0000. Any future version of this comparison needs
either a continuous readout that no arm optimises, or an operating point where the written
sequence actually moves.

Two hypotheses tested and NOT supported, recorded so they are not re-run:
- *The level set's argmax gain is the mode-seeking artifact of item 5.* Prediction was that
  the deeper the energy drop the bigger the apparent effect. No: rho=-0.133 / +0.015 /
  -0.138, all ns. The gain does not track how far into the mode it went, nor |move|.
- *The two readouts measure the same movement.* They do not. Per sequence, the level set's
  `E[prop]` gain and argmax gain are uncorrelated to slightly ANTI-correlated (r=-0.267 /
  -0.067 / -0.150; Spearman -0.42 on gravy). Whatever the argmax column is picking up in
  the level set arm is not the continuous property change, and it remains unexplained.

## §33 The activation/behaviour isometry holds in proteins, and the chord is a worse proxy here than in their task (2026-10-18)

Job 47494852, `scripts/adhoc_manifold_pullback.py --stage isometry`, 8M host, three
properties, 8 property-quantile bins x 25 UniRef50 proteins per bin.

Wurgaft et al. (arXiv:2605.05115) fit an activation manifold through per-concept centroids
and a behaviour manifold through the matching output distributions, and show the two are
approximately isometric BEFORE any intervention. That is the precondition for manifold and
pullback steering. Translated here: their concept centroid is our property-quantile
centroid, and behaviour space is the head's output distribution over the 20 amino acids
averaged over positions. Note the diff-of-means vector every Exp B run uses IS
`c_high - c_low`, the chord between two points of this curve.

**It holds, on all three properties.** On-manifold activation distance vs behaviour
manifold distance: r = 0.986 (gravy), 0.997 (charge), 0.997 (instability), against their
weekdays reference of 0.99.

**And the number is not the monotone-ordering artifact it looks like.** With 8 ordered
bins both arc lengths are monotone in |i-j| almost by construction. Control, with no
spline anywhere -- raw Euclidean distance between activation centroids vs Hellinger
distance between behaviour centroids, then the bin-gap trend regressed out of both:
r = +0.803 / +0.706 / +0.717, all p < 0.001.

**The informative column is the chord's.** Straight-line activation distance tracks the
behaviour manifold at r = 0.796 / 0.552 / 0.628, where their weekdays chord reaches 0.89.
So the property-ordered activation curve in ESM-2 is MORE curved relative to behaviour
than their concept circles are. If the geometry effect exists anywhere it should exist
here.

**This does not contradict §32, it locates it.** §32 extrapolates a short step
(|dh|/|h| ~ 0.25) from one protein; this measures distances between distant bins of the
curve. The isometry says the path matters over long traversals, which is the hypothesis
§32.1 item 4 raised and the alpha sweep failed to test (see below).

**The alpha sweep (47494247) is void as a test of that hypothesis.** Design error: the
predictor step is `alpha/n_steps` with n_steps fixed at 40, so raising alpha enlarges the
predictor while leaving the corrector (eta=0.05) alone. Measured consequence: the
geodesic's deviation from the chord SHRINKS monotonically with alpha (dist 97% -> 100%,
Spearman rho = -1.00 on BOTH hosts) -- the arm straightens out exactly when it was
supposed to bend more. Rerun with the predictor step held fixed and n_steps scaled with
alpha. Two things do survive from it: at 8M alpha=2 the chord's own decoded effect
REVERSES (-0.776 SD), a saturation regime that is unusable regardless; and at 650M alpha=2
the chord moves the decoded property +7.6 SD, so that cell has ample readout resolution
and the geodesic still does not separate, which is the strongest single point against the
distance explanation.

**Next, now that the precondition is met:** traverse the whole curve (bin 0 -> bin 7),
chord vs fitted manifold vs GLP density geodesic, scoring each path by the cumulative
Bhattacharyya distance of its induced behaviour trajectory to M_y (their Eq. 3). Their
M_h needs the conceptual ordering to fit its spline, which their SS8 names as the method's
main limitation; the GLP arm needs none, so agreement between the GLP path and the fitted
path is the link between the prior and behaviour space, measured rather than assumed.

## §34 The three-geometry traversal is void: the intervention never traverses behaviour space (2026-10-18)

Job 47496171, `--stage steering`, 8M, three properties, 8 bins, 50 waypoints, 24 eval
proteins, three arms (chord / fitted manifold / GLP density geodesic).

Headline as printed: the three arms tie. Cumulative behaviour energy (their Eq. 3)
0.059/0.055/0.059 on gravy, 0.090/0.082/0.090 on charge, 0.137/0.126/0.137 on
instability -- the fitted manifold is 7-8% better and takes a 3x longer route, against
their weekdays gap of 2.8x. The GLP arm equals the chord to three decimals with a path
0.1% shorter, i.e. it does not bend, the same as SS32.

**Do not report that as a result. The comparison is void.** None of the three arms moves
the output enough for the metric to discriminate:
- the chord's worst single waypoint sits 3% / 7% / 14% of the endpoint separation away
  from M_y, so it never leaves the behaviour manifold and there is nothing to fix;
- projecting each waypoint onto M_y, the 50 waypoints cover 2.0% of the manifold on
  gravy and charge. There is no traversal at all.
(A third statistic, the Bhattacharyya ratio from the final behaviour to each endpoint
centroid, reads ~50%, which contradicts the above. BC is not a metric -- no triangle
inequality -- so that ratio is not a fraction of a path and should not be quoted. The two
statistics that agree are the two above.)

**Cause, and it is a design error.** They REPLACE the activation with the target centroid,
so the behaviour lands on the target by construction. We ADD an offset, because replacing
destroys the protein (its activation carries its sequence). Adding is still right, but the
magnitude then has to be CALIBRATED and was not: the full centroid-to-centroid offset was
assumed to produce the full traversal and it does not.

This is the second void experiment today with the same shape. The alpha sweep (SS33) failed
because raising alpha silently weakened the corrector; this one because the intervention
does not move the dependent variable. **Rule going forward: before comparing conditions,
verify the manipulation moves the readout.**

**Fix:** calibrate a multiplier m on the offset so the chord arm actually reaches the far
end of M_y, then rerun the three arms at that scale. If no reasonable m produces a
traversal, that is itself the result, and it would explain SS32 and SS19.3 together: a
single additive activation edit of any defensible size does not move ESM's output
distribution along the property's behaviour manifold.

### §34.1 Why the GLP arm does not bend: the energy is radial along every path tested

Re-analysis of the §34 arrays, no new compute.

**First, a claim to retract before it spreads.** The printed energies say the fitted
manifold is MORE off-manifold than the chord (+0.041 charge p=3e-07, +0.031 instability
p=5e-05). That does not survive the displacement control: the manifold path is 3x longer,
and at matched |offset| its advantage **flips sign** across properties (-0.032 gravy,
+0.018 charge, +0.021 instability). Do not quote "the fitted spline is off-manifold".

**What does survive is stronger.** Along every path and every arm, GLP energy is a
near-perfect function of displacement magnitude and nearly blind to direction:
r(|offset|, E) = +0.996/+0.961/+0.996 (gravy), +0.973/+0.884/+0.978 (charge),
+0.974/+0.965/+0.978 (instability).

A radial energy has a radial gradient, and a radial gradient cannot curve a path. It can
only shorten it -- and the geodesic arm came out 2% shorter than the chord (5.88 vs 6.00)
with the same behaviour. So the geodesic arm is not broken; it is doing the only thing
available to it in a radial landscape. This one fact accounts for §32's null and §34's
tie together, without further hypotheses.

**Two readings, and they need different fixes.** Either the density really is close to
isotropic around the data in this subspace, which closes geodesic steering on this host;
or it is an artifact of the probe, because one offset shared by ~2000 residues averages
their gradients and only the common radial component survives. The discriminator is the
cancellation ratio ||mean_i g_i|| / mean_i ||g_i||, against its 1/sqrt(N) independent
null. `scripts/adhoc_density_anisotropy.py`, job 47497158.

If it is the probe, the deeper problem is that the fitted manifold lives in
position-averaged activation space while the GLP's density lives in per-residue space.
They are not the same manifold and there is no reason for them to agree; the fix is a
manifold fitted on residues, or per-residue offsets.

## §35 The corrector is a fixed-fraction operator over 5.6 decades (2026-10-20)

Pooling every `off_manifold_diagnostic.csv` in `runs/` — 127 run dirs, 35 distinct
conditions once byte-identical ones collapse, 154 (condition, alpha) points — gives the
first picture of the correction operator that a single run cannot: what it does as a
function of how far steering pushed the activation, across two model scales (500M and
650M), two steering methods, and a perturbation range of +0.002 to +872 in excess GLP
loss. Figure: `docs/figures/operator_diagnostic.png`, from
`scripts/plots/plot_operator_diagnostic.py`.

**On the SAE-clamp arm the relation is a line on log-log with slope 1.030 (r=0.979,
n=92) spanning 3.6 decades.** Slope one means the operator removes a fixed *fraction*
(~77-80% median), not a fixed amount: it is scale-free over the entire range anyone has
driven it, including clamps that push the activation 870 nats off-manifold. The
difference-of-means arm sits higher (105% median removed) but across half a decade only
(n=50 above the ratio floor), which is why the figure draws it as points with no fit —
19 usable points over that range cannot support a law.

Three things this pins down that were loose before:

- **The >100% figures are not an artifact and not confined to alpha=1.** At small
  perturbation the corrected activation lands ~0.04 *below* the unsteered baseline, in a
  denser region than the protein started in, and that floor is flat across conditions and
  both model scales. It is a property of the operator's fixed point, not of any one run.
- **The ratio is only meaningful above ~0.018 excess** (2% of baseline loss, the same
  guard `run_steering.py` already applies). Below it the arithmetic produces "960%
  removed" from dividing by nearly zero; those points belong on the before/after panel
  only. The plotting script enforces this rather than trusting the reader.
- **Deduplication is load-bearing.** 79 of the 127 run dirs are decoding-grid cells that
  share one steering vector and one activation set, so their diagnostics are identical;
  plotted raw they outvote every other condition and the figure becomes a picture of
  which experiment we ran most often.

**What this does NOT say.** Nothing here survives into sequence space on its own
evidence: §19.3 measures that separately and finds ~5% of the activation-space gap left
after re-embedding. The two are reported side by side and neither explains the other. The
same reasoning is why this is a standalone figure and not a panel on
`matched_efficacy.png` — the diagnostic runs before any generation, so it is identical in
every cell of the decoding grid and is a flat line by construction against that figure's
axis. It was briefly added there (2d52009) and removed again for exactly this reason.

## §36 Correction: the naive frontier is exhausted, not gated (2026-10-20) — **SUPERSEDED by §37, the table below is computed over the folded subset only and its conclusion is wrong**

`matched_efficacy.png`'s naive curve ends at $+1.330$, and the reason given for it in
§35's commit, in the figure script and in the paper caption was wrong in a way that
reversed the finding. The claim was "past that no naive setting reaches further without
wrecking composition". Checked against the cells:

| arm | cells | pass the composition gate | best effect kept | best effect ungated |
|---|---|---|---|---|
| naive | 48 | **48** | +1.330 | +1.330 |
| corrected | 48 | 46 | +2.035 | **+2.942** |

**The naive arm is not gated at all** — every one of its 48 settings passes. It has run
out of effect. Its strongest setting (30 rounds x 10%, alpha=5) rewrites 96% of the
residues and still reaches only +1.330; that is a ceiling of the method, not a
restriction imposed by the analysis.

**The corrected arm is the gated one.** The two settings it loses are its two largest
(+2.942 at 10x20% and +2.791 at 30x10%, both over the 49.2pp composition cut), so its
drawn end at +2.035 is a *lower bound* on its reach, not a ceiling.

This is a stronger result than the one it replaces and it points the opposite way: the
gap at the right-hand end of the figure is not an artifact of where we drew the gate.
The naive arm, given the entire protein to rewrite, cannot buy the change that the
corrected arm buys at 67% coverage.

What produced the error: the explanation was written from the figure's shape (one curve
stops, the other continues, and the script does exclude cells for composition) without
checking which arm the exclusions actually fell on. Both are now stated from the cell
table above. Fixed in the caption, the script's two comments, and here; the commit
messages of 97f5371 and 69e5a14 carry the wrong version and cannot be amended.

## §37 The matched-efficacy figure was silently dropping its highest-coverage cells (2026-10-20)

§36 is wrong, and wrong the same way the claim it corrected was wrong: it explained the
end of a curve from the cells that happened to be in front of it, without checking which
cells were missing. `cell_stats` requires a fold sidecar and returns `None` without one,
so a generated-but-unfolded cell vanishes from the frontier leaving no trace. Five cells
are in that state, and they are **the highest-coverage ones in the grid** — i.e. exactly
the end of the axis that both §36 and the caption before it were trying to explain.

Measured effect at alpha=5 of the cells the figure cannot see:

| cell | coverage | naive | corrected | composition (naive / corr) |
|---|---|---|---|---|
| **30x20%** | **100%** | **+2.120** | **+3.678** | 56.5 / 66.9 pp |
| 7x20% | 79% | +1.224 | +2.339 | 42.7 / 45.8 pp |
| 30x5% | 79% | +0.945 | +2.225 | 42.0 / 45.8 pp |
| 7x5% | 30% | +0.158 | +0.798 | 42.7 / 41.2 pp |
| 5x5% | 23% | +0.166 | +0.610 | 43.0 / 40.6 pp |

So **the naive arm is not exhausted at +1.330**: at 30x20% it reaches +2.120. §36's "48
of 48 naive cells pass the composition gate" counted only the folded 48.

What this implies, stated as a prediction to be checked after folding and **not** as a
result — the gate cut is `median(composition) + 6pp` over the loaded cells, so adding
five cells moves the cut itself:

- naive's +2.120 cell carries 56.5pp, above the current 49.2pp cut, so it would be
  **gated out** — the naive frontier would still end near +1.330, but because it is
  gate-limited at the top, which is the opposite of §36's conclusion.
- corrected gains 7x20% (+2.339) and 30x5% (+2.225), both under the cut, extending its
  frontier past the drawn +2.035.
- If that holds, **both arms are gate-limited**, and the right comparison is at matched
  composition damage rather than "one arm ran out".

Fixed in the tooling, not just in prose: `load()` now records any AUTO_CELLS cell with no
pLDDT and `main()` prints it as a `!!` block before anything else, with coverage, so a
truncated frontier announces itself. Folding submitted for the three high-coverage cells
(job 47643852) ahead of the `_norep` batch, since these feed the paper figure and those
do not.

**The lesson is the same both times and worth naming:** this figure's x axis is bounded
by whichever cell reaches furthest, so any missing cell is most likely to be missing from
the end — the one place a reader looks for a claim about reach. Do not explain the end of
a frontier without first listing what is not on it.

## §38 Site selection, priced in Huang et al.'s own regime (2026-10-21)

Four things settled in one day, all on GRAVY at the 500M/8M host, 20 held-out starts per
direction, alphas 0/1/5, the canonical contrast and starts. The through-line: every
negative verdict this repo holds about Huang et al.'s site-selection rule was measured
far outside the budget they published it at, and the comparison that decides whether our
prior is an alternative to it had never been run at all.

### 38.1 The without-replacement A/B (§19.4) landed, and refutes §19.1's mechanism

The jobs finished on 2026-10-14 and the result was never written up; §19.4 still said "the
A/B is running". Both schedules at 10 rounds x 10%, n40 bidirectional, all 480 folded per
arm. Paired on clean-in-both rows:

| cell | pLDDT (rep -> norep) | p | pTM | p |
|---|---|---|---|---|
| 10x10% (n40 A/B) | 55.1 -> 54.5 | 0.35 | -0.009 | 0.17 |
| 10x10% (n20 grid) | 53.4 -> 55.2 | 0.026 | +0.010 | 0.068 |
| 20x5% | 55.0 -> 55.6 | 0.46 | -0.008 | 0.61 |
| 30x2.5% | 55.5 -> 54.9 | 0.61 | -0.017 | 0.026 |
| 5x20% | 52.3 -> 53.2 | 0.20 | -0.003 | 0.82 |

**Foldability does not move.** Signs are inconsistent and two of ten tests clear p<0.05 in
opposite directions. The fixed point is identical under both schedules (pLDDT ~55, pTM
~0.27, against 75.5 / 0.508 natural). §19.1 attributed the foldability collapse to Gibbs
mixing under with-replacement masking; at matched rounds the one-pass schedule lands in
the same place, so that mechanism is refuted.

**Efficacy rises instead**, which is the opposite of §19.4's stated expectation: corrected
divergence at alpha=5 goes +1.647 -> +2.610 (n40 A/B), +1.703 -> +2.687, +1.588 -> +2.134,
+1.308 -> +1.866, +2.037 -> +3.124 across matched cells. The cause is coverage, not the
schedule: measured `sites_coverage` at norep 10x10% is **99.0%** against 65% for
replacement at the same budget. At matched *coverage* the two agree (rep 30x20%, 99.9%,
budget 6.0 -> +3.666; norep 5x20%, 99.7%, budget 1.0 -> +3.124), so the honest statement is
that the paper's schedule reaches the same curve with ~6x less compute, and that **per
unit of coverage it is break-even to slightly worse**, not better. Coverage is the wrong
denominator for a quality claim; see §38.2.

### 38.2 Relatedness in its own regime: wins on coverage, loses on foldability

`--mask-selection relatedness` carries two negative verdicts (§13.7: +0.171 vs random's
+0.969; §17.3: 37.9% degenerate vs 8.5%) and the 2026-10 grid cells agree — at 10x10% and
30x10% it costs 22-32pp more composition damage than random, enough that 7 of its 8
(cell, alpha, arm) points fall outside the composition gate and it cannot be drawn on
`matched_efficacy` at all (`--schedule relatedness`, written and deliberately near-empty).

Every one of those measurements is 3-12x outside the budget Huang et al. publish: their
Algorithm 1 runs **R=8 rounds x T=4 sites** for thermostability and R=4 x T=2 for
solubility, i.e. 32 and 8 mutated positions in total. `submit_huang_regime.sh` walks
R x T = {4,8,16} x {2,4,8} with `--n-mutations` (their absolute T) and the uniform control
at the same T. With replacement, which is faithful: Algorithm 1 has no
without-replacement clause — that sentence is §4.1.1's, about the random masking of the
*generation* task — and it re-scores every token from scratch each round.

**In their regime the published method is clean.** Junk sits at the 2.5% floor in all nine
cells and composition is flat at 41-48pp, indistinguishable from random; the 63-88pp
catastrophe appears only above ~40% coverage (R16xT8, 60.9pp). **And it beats random on
efficacy per unit of coverage by 1.3-1.8x**, with the margin shrinking monotonically as
coverage grows (1.8x at 16%, 1.33x at 22%, 1.29x at 27%) — exactly what a ranking rule
should do: it can only pay while the budget is small enough that the choice still decides
something.

**But at matched efficacy it loses to random**, which is the comparison that matters:

| efficacy | relatedness | random |
|---|---|---|
| ~0.27 | R4xT4 -> 68.2 pLDDT | 5x2.5% -> **70.5** |
| ~0.50 | R8xT4 -> 61.1 | 1x20% -> **66.7** |
| ~0.60 | R4xT8 -> 58.4 | 5x5% -> **64.8** |
| ~0.80 | R16xT4 -> 56.7 | 7x5% -> **60.8** |

4-6 pLDDT worse at the same property change. Both facts have one cause, visible in the
smoke run: at R=4, T=4 the measured coverage is **4 unique positions out of 130**, i.e.
relatedness re-selects the same handful every round. Moving the property a lot while
touching little *is* hammering a few sites, and that is paid in structure. Cheap coverage
is not cheap damage.

### 38.3 The prior's rule beats theirs at matched budget — the first head-to-head

§28/§29 measured `off_manifold` against uniform random only; it had never been compared to
`relatedness`. At their published cell, paired over clean-in-both rows (n=234):

| | relatedness | off_manifold | delta |
|---|---|---|---|
| clean pLDDT | 61.1 | **68.1** | **+4.27**, p=1.6e-08 |
| pTM | 0.349 | 0.352 | +0.003, p=0.12 |
| efficacy (alpha=5) | +0.500 | +0.449 | -0.051, p=0.96 (n=20) |
| composition | 40.6pp | 42.2pp | +1.6 |
| junk | 2.5% | 2.5% | — |

It replicates across the T=4 column: **+1.90 pLDDT** (p=0.0029) at R=4 and **+4.61**
(p=0.00014) at R=16, with no significant efficacy difference at any of the three
(-0.020 / -0.051 / -0.085, p=0.57 / 0.96 / 0.76). Figure: `docs/figures/huang_regime.png`
(`scripts/plots/plot_huang_regime.py`).

**Four qualifications, none optional.** (a) **pTM does not move** — the separation is
pLDDT-only, and the two metrics have disagreed before here (§13 finding 3), so this rests
on one of two. (b) The efficacy test has **n=20 inits** and is underpowered; "no
significant loss" is not "no loss", and the point estimate is -10%. (c) At larger budget
it does start to pay: R8xT8 gives -0.263 efficacy (p=0.097). (d) GRAVY only.

### 38.4 Selection and correction do different jobs and do not add

The 2x2 that no run had reported, although every cell has both arms. Clean rows, paired,
30 rounds:

| | pLDDT | pTM | composition | efficacy |
|---|---|---|---|---|
| naive + random | 53.4 | 0.251 | 42.1pp | +1.308 |
| naive + off_manifold | **63.9** | 0.305 | 48.9pp | +1.328 |
| corrected + random | 56.5 | 0.284 | 51.2pp | +2.818 |
| corrected + off_manifold | 62.9 | **0.323** | **56.6pp** | **+3.113** |

Selection buys foldability (+10.50 pLDDT, p=1.2e-08) at **identical** efficacy (+1.328 vs
+1.308). Correction buys efficacy (+1.51) and no foldability. They do not stack: selection
alone reaches 63.9 and both together 62.9, so the selection effect survives the corrector
(+6.43, p=9.6e-05) but the combination adds nothing on that axis. Composition is where the
two costs *do* add: 42.1 -> 48.9 -> 51.2 -> 56.6pp. The best operating point is not 30
rounds but **r10**, where corrected + off_manifold gives 59.3 pLDDT at +1.743 efficacy
against corrected + random's 52.6 / +1.703 — +6.7 pLDDT at matched efficacy for 3.8pp of
composition.

**One number here does not fit** — the correction *improves* the random arm's foldability
at r30 (+3.1 pLDDT, +0.033 pTM), where §19.2's pooled estimate over three properties and
235 comparisons is -0.012 pTM (p=0.43). **Resolved in §51: both are averages over a
quantity that changes sign with alpha.** This cell's grid is raw 0/1/5 and the effect runs
-2.22 → +0.79 → +11.11 pLDDT across it, so the +3.1 is a high-alpha average, while
§19.2's pooled null is cancellation across its own grid. Quotable now, but only with its
alpha attached: not "the correction helps at r30", but "at r30 at large alpha".

### 38.5 Which rules are actually different, settled without a GPU

`scripts/adhoc_selector_rank_overlap.py` scores held-out residues four ways and compares
the orderings. 8 sequences, 1176 residues, alpha=1, CPU, 3 minutes, nothing generated or
folded. Mean top-4 overlap per sequence, against a 4/L = 0.027 chance null:

| | relatedness | off_manifold | glp_dL | gauss_dL |
|---|---|---|---|---|
| relatedness | 1.000 | 0.000 | 0.031 | 0.000 |
| off_manifold | 0.000 | 1.000 | 0.000 | 0.031 |
| glp_dL | 0.031 | 0.000 | 1.000 | 0.000 |
| gauss_dL | 0.000 | 0.031 | 0.000 | 1.000 |

**Every pair masks disjoint residues.** Globally, relatedness and off_manifold are
anti-correlated (Spearman -0.446), which is what justifies combining them — and warns that
their extremes barely intersect, so a middling weight picks residues mid-rank on both axes.

**It also killed a candidate before it cost a cell.** Ranking by the edit's predicted
excess loss, `L(h+av) - L(h)`, is not a new axis: only **0.3%** of residues move toward
the manifold under steering, and the increment shrinks with how atypical the residue
already is (mean dL +0.323 / +0.244 / +0.157 by typicality quartile; Pearson -0.740 against
L itself), because the energy flattens away from the mode — consistent with §35's
fixed-fraction corrector. Its tails are the off_manifold axis reversed (top-4 vs bottom-4
overlap 0.219 and 0.438, 8x and 16x the null), so attacking on it approximates `typical`,
already a measured loser in §28. Not run.

Related, and it bounds what the density term in any composite can do: pushing by alpha*v
**compresses** the spread of typicality (sd/mean 0.079 -> 0.052 at alpha=1) and destroys the
ordering (Spearman of L(h+av) against L(h) is 0.502 at alpha=0.5, **0.138** at alpha=1,
0.026 at alpha=5). So a pre-edit density score is a statement about the current state only
— legitimate as a *repair* criterion, which is how §28 justifies it, and not as a
prediction of where the edit will hurt.

### 38.6 `--mask-selection composite`, and what is still open

Implemented as a weighted sum of the two rules' normalised ranks within the candidate
pool, with `--selection-lambda 0` reproducing relatedness and a large value reproducing
off_manifold, so a sweep has both existing arms as endpoints and every new cell is paired
with two already on disk (`tests/test_composite_selection.py` pins that). Ranks rather
than z-scores: the scores are not comparable (cosine in [-1,1] against an energy near
0.84-1.03 with a long right tail, where one extreme residue would eat the budget).
`sel_rank_property` / `sel_rank_density` record where the picks landed, so a null reads as
"it chose the bland middle" rather than being guessed at.

Open: the lambda=1 grid is generating (job 47713861); charge and instability are untouched,
so §38.3 and §38.4 are one property; the efficacy comparisons are n=20 and need either
more starts or a bootstrap over them; and `matched_efficacy --schedule relatedness` stays
near-empty until someone decides whether its large-budget cells are worth folding, which
on this evidence they are not.

## §39 PREREGISTRATION — composite lambda sweep, λ ∈ {3, 10} (2026-10-22, written before the runs)

**Status when this was written:** nothing has run. The numbers below are frozen so the
verdict cannot be moved afterwards.

**The question.** `--mask-selection composite` scores sites by
`rank_property + λ·rank_density`, so λ=0 IS relatedness and λ→∞ IS off_manifold
(`run_steering.py:783`). Three points of that axis are measured, against uniform random
at matched efficacy (regression over all cells, corrected arm, §38 data + the same-T
random control folded 2026-10-22):

| λ | rule | pLDDT vs random | 95% CI |
|---|---|---|---|
| 0 | relatedness | −0.18 | [−1.99, +1.62] |
| 1 | composite (default) | +0.67 | [−1.39, +3.07] |
| ∞ | off-manifold | **+2.35** | [+0.73, +4.34] |

Monotone increasing, so the best measured point is the boundary. Two things argue the
optimum really is at λ=∞ rather than inside: relatedness sits BELOW random, i.e. the
property axis is actively worse than chance for foldability, so any λ retaining property
weight imports a measured harm; and the rules that weight it most are the ones whose top
cell breaks composition (relatedness 58.5pp, composite 54.4pp, against off-manifold's
clean 45.0pp at a 48.5pp cut). But the gap between λ=1 and λ=∞ is large and **unmeasured**,
and three points cannot exclude an interior maximum in it. That gap is what this tests.

**Design.** λ ∈ {3, 10} — two points bracketing the gap, not a sweep. Everything else
identical to the §38 cells: the same 9 (R,T) cells, same contrast, same 20 held-out
starts, alphas 0/1/5, both arms, t_start 0.7, with-replacement masking.

**Decision rule, fixed now.** Composite is retained only if, at some tested λ, it beats
**pure off-manifold** (not random) at matched efficacy, with the bootstrap CI on the
paired difference excluding zero **after composition distance enters as a covariate**,
AND the sign replicates in the naive arm. Anything else — including "better than random
but not than off-manifold", or significant before the composition control but not after —
discards the composite rule. **No third λ is tried under any outcome.** Testing λ=3,
seeing a null, and then trying λ=5 is what turns a null into a false positive, and this
project has already discarded 3A and 3B under preregistered rules rather than do that.

**Known weakness of the primary metric, stated in advance.** The whole selection effect
is pLDDT-only: pTM is null for all three rules in both arms (off-manifold +0.01
[−0.01, +0.03]), and on GRAVY pLDDT is the gamed metric (finding 3). Controlling for
composition already cuts off-manifold's margin from +2.35 to **+1.66 [+0.06, +3.62]**,
i.e. ~30% of it was composition and what remains barely clears zero at n=20. So this
sweep optimises a small, fragile, single-metric effect. It is run because the λ gap is a
clean unmeasured question, not because a win here would settle foldability. pTM is
reported as a secondary outcome and is expected null; a λ that wins on pLDDT while pTM
stays null is NOT a foldability result and must not be written as one.

**The better experiment, deferred not forgotten.** Testing off-manifold on **charge**,
where pTM discriminates (junk is poly-acidic and reads as disordered) instead of being
blind as it is on hydrophobicity. That is where a foldability claim can actually be
falsified, and it costs the same as these two λ.

### 39.1 RESULT — the gap is filled and empty: composite is discarded (2026-10-22)

All 18 cells generated and folded the same day (`chain_logs/sweep_lambda_20261022_122011.log`).
Analysis: `scripts/plots/plot_hre_matched_efficacy.py` (now λ-aware) and the λ-axis figure
`scripts/plots/plot_lambda_sweep.py` → `docs/figures/lambda_sweep_plddt.png`.

pLDDT offset vs uniform random at matched efficacy, **corrected** arm, regression over all
cells, with composition distance as a covariate (the preregistered estimator):

| λ | rule | vs random | 95% CI | vs **off-manifold** | 95% CI |
|---|---|---|---|---|---|
| 0 | relatedness | −0.44 | [−2.40, +1.42] | −2.31 | [−4.28, −0.52] * |
| 1 | composite | +0.42 | [−1.64, +2.77] | −1.39 | [−3.29, +0.72] |
| 3 | composite | +0.53 | [−1.39, +2.65] | −1.30 | [−2.87, +0.31] |
| 10 | composite | +0.74 | [−0.81, +2.76] | −1.05 | [−2.19, +0.01] |
| ∞ | off-manifold | **+1.78** | [+0.18, +3.89] * | — | — |

**Verdict: composite is discarded.** The decision rule required a λ beating **pure
off-manifold** with the paired CI excluding zero after the composition covariate, sign
replicating in naive. Every composite λ's point estimate against off-manifold is
**negative**, and no interval excludes zero on the winning side. The one starred cell goes
the wrong way (naive λ=10, −1.26 [−2.57, −0.04]). **No third λ is tried** — that was fixed
in advance.

So the λ axis has no interior maximum. It is monotone increasing across all five points,
exactly as the three-point version predicted, and the optimum stays at the boundary: the
density axis alone. Any weight on the property axis imports relatedness's measured harm —
which is still the only rule sitting below random, in both arms.

Two checks worth keeping:
- **The pipeline reproduces §39's frozen table exactly** on the new code path: raw
  corrected offsets −0.18 / +0.67 / +2.36 for λ=0/1/∞, against the preregistered
  −0.18 / +0.67 / +2.35. The λ arms were added without moving the existing ones.
- **pTM is null everywhere**, as stated in advance — every rule within ±0.01 of random at
  both arms, off-manifold +0.01 [−0.00, +0.03]. The whole selection effect remains
  pLDDT-only, so none of this is a foldability result (§13 finding 3).

Composition was ~25% of the margin, not the whole of it: off-manifold's +2.36 raw becomes
+1.78 adjusted, and the adjustment moves every rule by about the same amount, so it does
not reorder them.

The deferred experiment in §39 is now the obvious next one: off-manifold on **charge**,
where pTM discriminates instead of being blind.

## §40 The ν axis costs property and does not buy foldability (2026-10-26)

Third attempt to give the prior a **property-side** job, after composite λ (§39.1) and the
geodesic (§32). Same verdict, reached a different way.

**The construction.** `--selection-nu` scores a site by `gain + ν·z(density)`, so ν=0 is
pure `gain` (§38.6 — rank by what the edit buys on the property) and ν→∞ is pure
`off_manifold` ranking. Both endpoints already exist as named rules, which is what makes
the family testable rather than another knob: the question is not "is some ν good" but
**"is any ν better than the LINE between the two ends"**. A ν that merely interpolates
lands ON the chord; a ν that genuinely buys foldability more cheaply than it costs property
lands ABOVE it. In a table of means "balanced" and "better" look identical and are opposite
verdicts — only the chord separates them.

Six arms (ν = 0, 0.25, 0.5, 1, 2, ∞) plus `relatedness` and uniform `random` as flanking
controls, R8×T4, hydrophobicity, 20 held-out starts per direction, both directions,
corrected arm, n=39 paired inits after the shared composition gate. Analysis
`scripts/plots/plot_nu_tradeoff.py` → `docs/figures/nu_tradeoff.png`. Efficacy is per-arm
steering-attributable and direction-signed (§13 finding 1); foldability is the absolute
pLDDT of the steered output, never a filter (§13 finding 4); the bootstrap resamples init
proteins **coherently** across arms so the above-the-chord quantity is paired on proteins.

| ν | efficacy (ΔGRAVY, signed) | pLDDT | pTM |
|---|---|---|---|
| 0 (pure `gain`) | +0.323 [+0.235, +0.417] | 65.7 | 0.397 |
| 0.25 | +0.319 [+0.246, +0.392] | 66.7 | 0.401 |
| 0.5 | +0.268 [+0.201, +0.335] | 65.8 | 0.382 |
| 1 | +0.227 [+0.157, +0.300] | 68.8 | 0.417 |
| 2 | +0.209 [+0.139, +0.279] | 66.8 | 0.393 |
| ∞ (`off_manifold`) | +0.225 [+0.168, +0.285] | 68.1 | 0.404 |
| `relatedness` | +0.250 [+0.183, +0.317] | **61.1** | **0.349** |
| `random` | +0.200 [+0.117, +0.282] | 67.4 | 0.414 |

**Efficacy behaves exactly as the construction predicts** — monotone in ν, landing on
`off_manifold` by ν=2, with ν=2 vs ν=0 at −0.114 [−0.201, −0.028]. That is a sanity check
on the knob, not a result.

**Foldability does not move with ν at all.** Non-monotone across the sweep, every pairwise
interval straddling zero. Above the ν=0 → ν=∞ chord:

| ν | above chord (pLDDT) | 95% CI | above chord (pTM) | 95% CI |
|---|---|---|---|---|
| 0.25 | +0.93 | [−2.28, +3.90] | +0.003 | [−0.035, +0.046] |
| 0.5 | −1.22 | [−3.96, +1.39] | −0.019 | [−0.052, +0.011] |
| 1 | +0.84 | [−1.93, +3.53] | +0.014 | [−0.016, +0.046] |
| 2 | −1.65 | [−4.66, +1.38] | −0.012 | [−0.048, +0.025] |

The sign **alternates** across the sweep with all four intervals covering zero, on both
metrics. That is the signature of noise rather than curvature — so the +0.94 that ν=0.25
showed when it was the only interior point does not survive the three new points. **No
interior maximum exists on this axis**, and as with λ the optimum stays at a boundary.

**Two things are resolved at this n, and only two.**
- ν=0.25 beats `off_manifold` on **property**: +0.0927 [+0.0167, +0.1654]. A small real
  property gain for no measurable foldability change — the honest reading of the whole
  sweep, and the only reason to keep the knob at all.
- **`relatedness` folds worse than everything**: −4.58 [−7.40, −1.94] pLDDT vs ν=0, −7.00
  [−10.76, −3.42] vs `off_manifold`. Third independent sweep (§38.2, §39.1, here),
  consistent sign. New here: it is the one rule that also moves **pTM** — −0.048 [−0.082,
  −0.015] vs ν=0, −0.055 vs `off_manifold`. Every other arm is within ±0.02 of random on
  pTM with intervals covering zero. So relatedness's harm is *not* pLDDT-only, while the
  selection *benefit* still is (§13 finding 3) — the property axis damages foldability in a
  way the structure metric can see, and the density axis helps in a way it cannot.

`gain` (ν=0) also beats uniform random on efficacy, −0.1218 [−0.2442, −0.0022] read as
random-minus-ν=0, while `off_manifold` does not differ from random on efficacy
(−0.025 [−0.107, +0.052]) — the §28 efficacy asymmetry, reproduced on a fourth data set.

**Methodological point, worth more than the verdict.** The chord statistic above holds the
position along the chord **fixed at the point estimate**. Resampling that position too puts
the endpoint efficacy span — only +0.097, with a paired interval straddling zero — into a
*denominator*, and the interval blows out to [−2.7, +13.4] for a +1.9 effect. That is the
honest statement of how poorly determined the chord's *direction* is here; the companion
span-flip diagnostic (1% of resamples) reports it. **The paired dominance tests need no
chord at all and are the preregistered reading** — the chord is the figure, not the
inference. The same trap waits in any trade-off-curve figure on this branch: a ratio whose
denominator is an effect that is itself not significant.

**Where this leaves the selection work.** Three discarded attempts to give the prior a
property-side job. The density axis alone remains the optimum, and its benefit remains
pLDDT-only. Next: `off_manifold` on **charge** (deferred in §39, still unrun) — the one
property where pTM discriminates rather than being blind (§13 finding 3: charge junk is
poly-acidic, hence disordered), so the only cell that can turn the selection effect into a
foldability result instead of another pLDDT-only one.

## §41 GPS (Generative Prior Steering): the algorithm this branch is actually building (2026-10-26)

Written because the name existed only in conversation and the procedure only as flags. This
section is the definition, its current setting, and the one criterion it has to meet.

**The criterion, stated first.** `docs/figures/ablation_2x3.png` shows two failure modes on
two different axes: the **correction** creates the property effect (arms separate, rules do
not) and the **site-selection rule** preserves the fold (rules separate, arms do not). A
method is only interesting if it transfers to **both** axes. One that moves property alone
is not better than steering, and one that moves foldability alone is not better than
`off_manifold`.

**The procedure.** What was being prototyped, in four steps, all implemented:

| step | flag / code |
|---|---|
| 1. score every residue by the **gain** the edit buys on the property | `--mask-selection gain` (`run_steering.py:786,856`) |
| 2. blend in the prior: `gain + ν·z(density)` | `--selection-nu` (`:2061`) |
| 3. rank, keep the top T sites, mask those | argsort over that key |
| 4. apply the **correction** (SDEdit through the GLP) to the steered activation | corrected arm |

Steps 1–3 are "where to edit", step 4 is "what to write there". `gain` is the one selection
rule whose score is defined by the *property* rather than by the prior's density — the
prior is needed to compute it but cancels out of the ranking (§38.6, b0db434).

**Setting, from §40's sweep.** ν ∈ [0, 0.25]. The ν axis buys no foldability at all
(non-monotone, every interval covering zero), so raising it only spends property; ν=0.25
beats `off_manifold` on property (+0.093 [+0.017, +0.165]) at no pLDDT cost. Step 2 very
nearly collapses to pure `gain`.

**Verdict against the criterion: GPS as written transfers to ONE axis.** It buys efficacy
(+0.323 vs random's +0.200) and folds no better than random (65.7 vs 67.4, interval
covering zero) or than `off_manifold` (68.1). The ν blend was the attempt to make a single
score do both jobs, and §40 is the measurement that says that axis does not exist.

**What does transfer to both is the conjunction, and it is already measured.** §38.4, the
r10 operating point: `corrected + off_manifold` gives **59.3 pLDDT at +1.743 efficacy**
against `corrected + random`'s 52.6 / +1.703 — **+6.7 pLDDT at matched efficacy**, for
3.8pp of composition. Both axes move, because each component moves its own: the correction
supplies the property effect, the density rule supplies the fold. They are not additive
(selection alone reaches 63.9 pLDDT at r30 and the combination 62.9) — "both axes" here
means a conjunction that keeps each effect, not a super-additive one. Do not quote the r30
cell where the correction *improves* random's foldability; §38.4 flags it as unresolved
against §19.2's pooling.

So the defensible GPS today is **steer → correct → select sites by density, at r10**, and
`gain`'s contribution is an efficacy gain over random that costs nothing but also carries
nothing to the fold axis.

**Open, in the order that matters.**
1. Whether `gain` and `off_manifold` can be combined so that both effects appear *in the
   selection rule* rather than one per component. ν is not that combination; §38.4 shows
   the per-component conjunction works, so the question is whether a rule can beat it.
2. `gain` has only been run on gravy at R8×T4, and **cannot currently be run on charge at
   all**: `run_steering.py:2288` refuses the rule for any property that does not decompose
   over residues, and `property_aa_scores` (`:1340`) returns None for `charge_at_pH`
   because its fixed N- and C-terminal terms do not distribute over positions. So GPS's
   efficacy win is a one-property, one-cell result and has no replication row.
   Worth re-examining rather than accepting: the *side-chain* part of the charge does
   decompose exactly (K/R +1, D/E −1, H partial), and the terminal terms are **constant in
   which residue is written at an interior position**, so they cancel in a gain
   *difference* even though they break the absolute per-residue decomposition. If that
   holds, the refusal is stricter than the mathematics requires, and `gain` has a charge
   row. The exceptions are the two terminal positions themselves, where the terms do not
   cancel. Not changed here: the restriction was written deliberately, and loosening it is
   a code change that needs its own check, not an aside.
3. Everything on this axis remains **pLDDT-only** (§13 finding 3); pTM has never moved for
   a selection rule except for `relatedness`, which moves it the wrong way (§40).

## §42 The selector landscape, and GPS-2: a conjunction instead of a sum (2026-10-26)

Everything from the 2026-10-26 session, in one place: the eleven rules read side by side,
why the blend failed, the proposal that replaces it, and the cheap screen that prices it.

### 42.1 Eleven selectors on one cell — nothing moves both axes

Three sweeps (§38 grid, §39 λ, §40 ν) accumulated eleven rules that had never been read
together, because each sweep plotted its own axis. All eleven sit on the SAME cell — gravy,
R8×T4, 20 starts/direction, alphas 0/1/5, corrected arm — so one scatter is legitimate.
`scripts/plots/plot_selector_landscape.py` → `docs/figures/selector_landscape.png`, n=39 paired
inits, coherent bootstrap.

| rule | efficacy | pLDDT | Δeff vs random | ΔpLDDT vs random |
|---|---|---|---|---|
| gain (ν=0) | **+0.323** | 65.7 | **+0.122 [+0.002, +0.244]** | −1.75 [−5.11, +1.58] |
| gain ν=0.25 | +0.319 | 66.7 | **+0.118 [+0.005, +0.230]** | −0.73 [−4.64, +2.94] |
| gain ν=0.5 | +0.268 | 65.8 | +0.068 [−0.029, +0.170] | −1.61 [−5.29, +1.92] |
| gain ν=1 | +0.227 | **68.8** | +0.027 [−0.067, +0.124] | +1.46 [−2.44, +5.60] |
| gain ν=2 | +0.209 | 66.8 | +0.008 [−0.077, +0.090] | −0.58 [−4.02, +2.96] |
| composite λ=1 | +0.282 | 64.1 | +0.081 [−0.015, +0.178] | −3.21 [−7.50, +1.01] |
| composite λ=3 | +0.222 | 65.4 | +0.021 [−0.070, +0.114] | −2.02 [−5.81, +1.68] |
| composite λ=10 | +0.252 | 64.8 | +0.051 [−0.047, +0.148] | −2.56 [−7.41, +2.24] |
| random | +0.200 | 67.4 | — | — |
| relatedness | +0.250 | 61.1 | +0.048 [−0.037, +0.134] | **−6.33 [−9.81, −2.92]** |
| off-manifold | +0.225 | 68.1 | +0.025 [−0.052, +0.107] | +0.67 [−3.37, +5.05] |

**No rule moves both axes.** Only two have a positive point estimate on each (gain ν=1,
off_manifold) and both intervals cover zero on both. The only efficacy gains whose interval
excludes zero are gain ν=0 and ν=0.25, and both sit BELOW random on pLDDT. The one
well-resolved cell in the figure is `relatedness`, resolved the wrong way. The landscape is
a trade-off line with one rule fallen off it.

Height in that figure is partly a trade (off_manifold steers less than random), so the
verdict remains §38.3/§39.1's matched-efficacy regression, never a y-coordinate. Printed
under the table so the figure cannot be misread as a ranking.

### 42.2 Why a sum was the wrong shape, and what replaces it

Both failed blends — `composite` (`rank_property + λ·rank_density`) and `gain + ν·z(density)`
— are **weighted sums on one score**. A sum lets a high property score override a terrible
density; it cannot express "never edit a site the prior hates". An **intersection** can.

**GPS-2: prescreen by density, rank by gain.**
1. score all L residues with the cheap density score (`off_manifold`, <0.2 s/generation);
2. keep a pool of m ≪ L candidates;
3. run the expensive `gain` forward **only on those m** — O(m) instead of O(L);
4. mask the top T by gain within the pool, then correct.

It is again a one-parameter family between two existing rules (m=L → pure gain, m=T → pure
off_manifold), but the interpolation is in the **pool**, not the score, and the cost *falls*
as it interpolates. That matters because `gain` costs 1.73 s/generation against
off_manifold's <0.2 s (9a65191), dominated by an ESM forward over a batch of L masked
variants — quadratic in length, 80× worse at 650M. `run_steering.py:856` already notes
"score a random subsample of candidates instead of all L"; the density prescreen is that
note with a non-random screen.

### 42.3 The screen that prices it: gain is orthogonal to density

`scripts/adhoc_selector_rank_overlap.py` extended with a fifth rule. CPU, no GPU, nothing
generated or folded. 8 sequences, 1176 residues, α=1 — the same probe as §38.5, so the
four-rule block is a reproduction check and it passes (relatedness↔off_manifold Spearman
−0.440 here against −0.446 there).

The fifth rule is **`gain_norepair`**, not `gain`, and the difference is recorded in the
function's docstring: writing s_<push><repair> for the expected property at a position,
`gain` = s_ps − s_0s (push's effect, repair ON) while this computes s_p0 − s_00 (repair
OFF). They differ by exactly the interaction term that `--mask-selection interaction`
ranks, so it is a close proxy unless that interaction is large. The repair is SDEdit
through the GLP and this script has no steerer wired for it; the honest move was to compute
the contrast it can and name it.

| | relatedness | off_manifold | glp_dL | gauss_dL | gain_norepair |
|---|---|---|---|---|---|
| Spearman vs off_manifold | −0.440 | 1.000 | −0.713 | +0.137 | **−0.057** |
| top-4 overlap vs off_manifold | 0.000 | 1.000 | 0.000 | 0.000 | **0.031** |

Null for the overlap is T/L = 0.027. **`gain` ranks independently of density** — ρ=−0.057
globally, and its top-4 lands in off_manifold's top-4 at the chance rate. It is orthogonal
to every other rule in the table (|ρ| ≤ 0.085), which is not true of any other pair here.

Two consequences, and they point opposite ways:

- **For the conjunction: good.** Independence means GPS-2 is a genuinely new axis rather
  than a renaming of one of its parents, and that sites scoring well on *both* exist in
  quantity — which is what §38.5 warned a middling weight could not reach, and is plausibly
  why ν failed.
- **For the efficiency claim: the prescreen is not free, and the cost is exactly
  computable.** Under independence a gain-top site falls in the density-top-m pool with
  probability m/L. So **the fraction of compute saved and the fraction of gain's best sites
  discarded are the same number.** Cutting to m = L/4 saves 75% of gain's cost and keeps
  ~25% of its top sites. GPS-2 must therefore be justified by the *conjunction* being
  better end-to-end, NOT by "same ranking, cheaper" — that version of the claim is dead
  before it runs.

**Open.** Whether the intersection beats the per-component conjunction of §38.4
(`corrected + off_manifold` at r10, +6.7 pLDDT at matched efficacy), which is still the
only thing on this branch that moves both axes. And m is now a preregisterable knob with a
known null: if GPS-2 at m = L/4 merely tracks the line between pure gain and pure
off_manifold, it is the ν result again in a different coordinate.

## §43 GPS-2 lands on the chord — and the prediction that it could not be cheap was wrong (2026-10-26)

Both cells generated and folded the same day (`chain_logs/overnight_20261026_161504.log`),
R8×T4 gravy, 20 starts/direction, corrected arm, n=39 paired inits, coherent bootstrap.
The parents are the cells already on disk: pure `gain` (which `--mask-prescreen 1.0`
reproduces byte-for-byte) and `off_manifold`.

| arm | efficacy | pLDDT | pTM |
|---|---|---|---|
| gain (m=1, the parent) | +0.323 | 65.66 | 0.397 |
| GPS-2 m=0.5 | +0.279 | 66.61 | 0.381 |
| GPS-2 m=0.25 | +0.305 | 66.55 | 0.389 |
| off_manifold (m=k) | +0.225 | 68.05 | 0.404 |

Above the gain → off_manifold chord, the statistic that decided §40:

| arm | pLDDT above chord | 95% CI | P(above) | pTM above chord | 95% CI |
|---|---|---|---|---|---|
| m=0.5 | −0.095 | [−3.785, +3.491] | 0.48 | −0.019 | [−0.066, +0.027] |
| m=0.25 | +0.478 | [−2.341, +3.111] | 0.65 | −0.009 | [−0.039, +0.021] |

**Verdict: GPS-2 does not beat the chord, and is discarded on the quality question.** Both
interior points sit on the line between their parents, with sign alternating on pLDDT and
negative on both pTM cells, every interval covering zero. This is the ν result in a
different coordinate, exactly as §42.3's preregistered null described it. The conjunction
being a different SHAPE from the sum (a filter that cannot be overridden, rather than a
weighted sum that can) did not change the outcome.

**But the efficiency prediction in §42.3 was wrong, and it is the useful finding here.**
That section argued from the measured orthogonality of `gain` and density (ρ=−0.057,
top-4 overlap at chance) that a gain-top site survives a top-m pool with probability ~m/L,
so "the fraction of compute saved and the fraction of gain's best sites discarded are the
same number" — and concluded that "same ranking but cheaper" was dead before it ran.

Measured, it is not. At m=0.25 — three quarters of the candidates thrown away before the
expensive forward — efficacy is **+0.305 against the parent's +0.323**, a difference well
inside the noise (against random: +0.104 vs +0.122), and pLDDT is if anything slightly
better (66.55 vs 65.66). The expensive step is the ESM forward over the batch of candidate
variants, so m=0.25 is ~4× cheaper on it.

The reasoning was sound and the premise was wrong in a specific way: orthogonality says a
pool chosen by density does not *preferentially* contain gain's top sites, which is true.
It does not follow that losing them costs efficacy — that step assumed gain's advantage
comes from a few special positions. It does not. Enough near-equivalent good sites exist
that a quarter of the candidates still contains some, and the budget is only T=4 per round.
**gain's efficacy is robust to discarding 75% of its candidates**, which is a statement
about `gain` rather than about the prescreen, and it was not visible in any previous cell.

So the honest summary is the opposite of what was preregistered: GPS-2 fails as a quality
improvement and succeeds as a cost reduction — the use that §42.3 ruled out in advance and
that the data support. Quote it that way, and do not quote §42.3's m/L argument again
without this correction attached.

**Open.** The cost claim is an inference from where the compute goes, not a measurement:
9a65191 timed `gain` at 1.73 s/generation against off_manifold's <0.2 s, but no timing was
taken for the prescreened arms. Time them before the ~4× is put in a paper. And both cells
are one property at one (R,T); §29 showed a selection result can reverse across the rounds
grid.

## §44 GPS version registry (2026-10-26)

One place for every version of the algorithm, because the name lived only in conversation
until §41 and two variants were prototyped before any of them was written down. Each entry
says what it does, how to run it, and whether it is measured. **Add to this list rather
than renaming an entry**: the verdicts below are tied to specific cells.

The shared skeleton, which every version keeps: a masked-rewrite loop over R rounds, in
which T positions are chosen by some rule, their layer-4 activations are pushed by `α·v`,
the GLP correction is applied, and the decoder rewrites them. The versions differ only in
**how the T positions are chosen** — except GPS-B, which changes the decoder itself.

**GPS-0 is the baseline the rest extend** (§46, named 2026-10-27). GPS-1/-2/-R/-I each
replace its density rule with something else on the selection axis, and all four are
discarded — none of those verdicts says anything about GPS-0 itself.

| version | how sites are chosen | flags | status |
|---|---|---|---|
| **GPS-0** | the BASELINE conjunction: density (`off_manifold`) + the correction, no blend | `--mask-selection off_manifold` (corrected arm) | measured (§38.4, §46) — **the baseline**; moves both axes vs `naive + random` |
| **GPS-1** | `z(gain) + ν·z(density)`, a weighted **sum** over all L | `--mask-selection gain --selection-nu ν` | measured (§40, §42.1) |
| **GPS-2** | density **prescreen** to top-m, then rank those by gain | `--mask-selection gain --mask-prescreen m` | measured (§43) |
| **GPS-R** | rank by `repair` = what the correction buys, per position | `--mask-selection repair` | measured (§45) — on the line |
| **GPS-I** | rank by `interaction` = how much MORE the correction buys because the push happened | `--mask-selection interaction` | measured (§45) — on the line |
| **GPS-B** | beam decoder, not Gibbs; score `ΔPLL + λ·Δrepair` | not implemented | **condition failed** (§45) — stays unbuilt, §44.1 |
| **GPS-D** | beam decoder at λ=0: steered-PLL edits, correction inside the marginal | `--decoder beam --n-edits E` | **measured (§52) — BLOCKED on its own precondition**: the beam's efficacy envelope is ~9× below Gibbs's and saturates in α, so §47.1's matched-efficacy comparison does not exist. Cells are n40, not n10 |
| **GPS-S** | **per-SUBSTITUTION** property gain on the edit score (not a site rule) | `--decoder beam --beam-prop-mu μ` | **built + preregistered (§53), unmeasured** — attacks the acceptance, which is where §52 located the beam's ceiling; costs no extra forward |
| **GPS-M** | GPS-D + `λ·z(density)` on the edit score | not implemented | designed, §47.2 — argued near-redundant with `ΔPLL` |
| **GPS-O** | GPS-D + `λ·resid(density \| pppl)`, the orthogonal part | `--decoder beam --beam-density-lambda λ --beam-density-mode resid` | **measured (§54) — DISCARDED**: null on efficacy (18 cells, p≥0.095) and on foldability (36 cells, all intervals cover zero); removes no junk as an edit-score term where it did as a post-hoc selector |
| **GPS-G** | not a selector: steering fused into the sampler (step 4) | `docs/PLAN_steps_3_4.md` | designed elsewhere, §47.4 |
| **GPS-W** | not a selector: steer ALL layers and ALL tokens (Huang §3.2) | not implemented | designed, §47.5 — closes a known deviation |
| **GPS-P** | not a selector: partial correction strength, naive↔corrected as a knob | not implemented | designed, §47.6 — may BE step 4's η |
| **GPS-A** | not a selector: anneal α over rounds | not implemented | **discarded by argument** (§47.7), never run |
| **GPS-L** | rank by the EDIT'S PRICE under the prior, `dL = L(steer(h))−L(h)`, cheapest first — or its mirror, most expensive first | `--mask-selection edit_price` / `edit_price_hi` | **measured (§55.4) — DISCARDED**: efficacy null vs random (+0.033 [−0.024, +0.090]) and foldability significantly worse (−3.19 pLDDT [−6.57, −0.14]), one of only two rules on the plane whose fold interval excludes zero and both on the wrong side. Its preregistered prediction is also refuted: it is 3.85 pLDDT from `off_manifold`, so the price axis is NOT the state axis in disguise. Mirror arm `edit_price_hi` never run. Earlier status: built + preregistered (§55.3) — its premise already fails on CPU (the cheap end is empty at every alpha the grid runs; charge and instability sit on their norm-matched nulls), so the cell exists to make the discard a measured one rather than an argued one, per §43. **L is for dL, not lambda.** Not GPS-A: that annealed α over rounds, this ranks positions at fixed α. Degenerates to a uniform draw at α=0 by construction (`sel_degenerate_rounds`), like GPS-R/-I |

**GPS-1 — the sum.** ν walks from pure `gain` (ν=0) to `off_manifold` (ν→∞), both existing
rules. Verdict (§40): the ν axis buys no foldability at all — non-monotone, every interval
covering zero — so raising ν only spends property. ν ∈ [0, 0.25] is the setting; the knob
very nearly collapses to pure gain. Against random it moves **efficacy only** (+0.122
[+0.002, +0.244]) and folds no better.

**GPS-2 — the filter.** m=1.0 reproduces pure gain byte-for-byte (an identity smoke proves
it, and caught a real ordering bug on the way); m=k collapses to `off_manifold`. Verdict
(§43): lands ON the chord between its parents (−0.095 and +0.478 pLDDT, intervals covering
zero), so **discarded as a quality improvement** — the sum and the filter give the same
answer. Its one positive result is a **cost** one: at m=0.25, efficacy +0.305 against the
parent's +0.323 (inside the noise) at ~4× less of the expensive forward. That refutes
§42.3's preregistered argument; never quote that argument without §43.

**GPS-R / GPS-I — the two other contrasts of the push × repair square** (§38.6's 2×2;
`gain` is a third). GPS-I is the one contrast that cannot exist without a generative model:
a covariance scores typicality but cannot map an off-manifold activation back, which is
what produces the distributions being differenced. **Both degenerate to a uniform draw in
the naive arm by construction** (no correction to difference), which the run records in
`sel_degenerate_rounds` — expected, not a failure.

### 44.1 GPS-B, the beam variant (designed, not implemented)

Changes the decoder rather than the site rule. Instead of masked-Gibbs — which rewrites
~390 residues over 30 rounds and reaches a start-independent fixed point (§13 finding 5) —
it makes E single-residue edits from the real protein, chosen by stochastic beam search
over pseudo-log-likelihood (`--decoder beam`, §17.4, already measured: pTM 0.41–0.49 and
2.5–4.6% degenerate at E=5–50, against Gibbs's 0.29 and 8.5%).

The marginal matrix `A` is built with push+correction already applied, so every single
substitution's PLL comes free from it. The proposal adds a second term that is also free:

```
A_push      = matrix(x, push,  no correction)
A_corrected = matrix(x, push,  correction)        # one extra matrix, not 20L forwards

ΔPLL[k,a]    = A_corrected[k,a] − A_corrected[k, current_k]    # naturalness
Δrepair[k,a] = A_corrected[k,a] − A_push[k,a]                  # what the GLP buys here

score[k,a]   = ΔPLL[k,a]/T + λ·Δrepair[k,a] + Gumbel
```

λ=0 IS beam, already measured, so the parent is free. `Δrepair` is the per-substitution
version of this project's central result (the naive-vs-corrected gap) and requires the GLP
by construction — unlike a density term, which §21.5 measured to be largely pseudo-
perplexity with the sign flipped and would therefore be near-redundant with `ΔPLL`.

**Not implemented deliberately.** GPS-R/GPS-I measure the same `Δrepair` quantity inside
the loop we already have; if it carries no signal there, GPS-B is not worth building.
**It does not** (§45, 2026-10-27): both land on the trade-off line and neither separates
from a uniform draw. The condition failed, so GPS-B stays unbuilt.

## §45 GPS-R and GPS-I land on the line (2026-10-27)

The two remaining contrasts of §38.6's push × repair square, launched at the end of the
previous session and left unanalysed. Both ran and folded on 2026-10-26 on the standard
landscape cell — gravy, R8 × T4, 20 held-out starts per direction, alphas 0/1/5, 240
generations each, all folded — so they drop straight into `plot_selector_landscape.py`
beside the thirteen rules already there.

`scripts/adhoc_repair_contrasts.py` is the verdict; the figure is the regenerated
`docs/figures/selector_landscape.png`, where they are the two `+` markers.

**The construction check passes first.** Both rules difference two distributions the
correction produces, so in the naive arm there is nothing to difference and the
implementation falls back to a uniform draw. `sel_degenerate_rounds` records exactly
that: 8/8 rounds degenerate in the naive arm, 0/8 in the corrected arm, in both cells.
That is the designed behaviour (§44), not a failure, and it means **the naive arm of these
two cells is a second copy of `random`** — never read a corrected-vs-naive gap here as a
selection effect.

**Verdict: neither moves both axes.** Paired against uniform random over 39 shared init
proteins, 4000 coherent resamples:

| rule | d(efficacy) vs random | d(pLDDT) vs random | d(pTM) vs random |
|---|---|---|---|
| GPS-R `repair` | +0.065 [−0.028, +0.153] | −2.68 [−5.96, +0.48] | −0.019 [−0.049, +0.012] |
| GPS-I `interaction` | +0.063 [−0.057, +0.188] | +0.14 [−2.72, +3.16] | −0.016 [−0.043, +0.009] |

Every interval covers zero. For scale, `gain` is the only rule on the cell whose efficacy
margin excludes zero (+0.122 [+0.002, +0.244]); these two sit at about half of it with
intervals twice as wide.

**And they are on the trade-off line, which is the real test.** Height alone is not a
result on this cell — a rule that steers less also damages less — so the question §42.1
poses is whether a rule beats the exchange rate the others already offer. Fitting
pLDDT = 68.43 − 9.49 · efficacy by OLS over the other thirteen rules, **holding the two
cells under test out of their own reference line**, and refitting the line inside every
resample so its uncertainty is carried:

- GPS-R: **−1.17 pLDDT above the line** [−4.21, +1.24] — on the line.
- GPS-I: **+1.61 pLDDT above the line** [−0.37, +3.31] — on the line.
- On pTM both are flatly null: +0.006 [−0.018, +0.031] and +0.009 [−0.016, +0.031].

GPS-I is the better-looking of the two and still does not clear it. Its interval excludes
zero on neither metric, and the one metric where its point estimate is positive (pLDDT) is
the metric §13 finding 3 warns is gamed by compositional skew.

**What this closes.** §44.1 deliberately did not implement GPS-B on the stated condition
that `Δrepair` be shown to carry signal inside the loop we already have. It does not:
ranking sites by what the correction buys there (GPS-R) folds no better than ranking them
at random, and conditioning that on the push having happened (GPS-I) adds nothing. **GPS-B
stays unbuilt**, and the registry entry should say "not implemented — condition failed"
rather than "design only".

The dissociation worth keeping is the same one §41 already states and this strengthens:
**the prior ranks, it does not act.** GPS-I is the one rule on this branch that a
covariance cannot compute at all — it needs a model that maps an off-manifold activation
back, not merely one that scores typicality — and it is indistinguishable from a uniform
draw. The correction's value is in what it does to the activation (the property axis),
not in what its per-position bookkeeping says about where to edit.

**Caveats, both inherited.** One property at one (R, T): §29 showed a selection result can
reverse across the rounds grid, and the §28 margin that survived at 30 rounds reversed at
1. And n=39 paired inits on a cell where the whole selector landscape spans ~7 pLDDT means
this cell can only rule out a large effect, not a small one.

### 45.1 The same verdict as a forest plot, and two things it exposes

`docs/figures/selector_landscape.png` is the plane the two axes span and it is the wrong
figure for a verdict: fifteen rules in one cloud with intervals that all overlap, and a
reader asked to estimate a perpendicular distance to a line that is not drawn. It is now
drawn with the intervals behind, at low weight, and labels on leaders — the cloud IS the
finding, but it should be legible.

`scripts/plots/plot_selector_forest.py` draws the decision instead: per rule, the leave-one-out
residual above the OLS trade-off line, on both metrics. Leave-one-out is the validity of
the test, not a refinement — with fifteen points a rule fitted into its own reference line
tilts it.

Only one interval on either panel clears zero, and it clears it downward:
**relatedness**, −5.42 pLDDT [−8.26, −2.78] and −0.046 pTM [−0.077, −0.015]. Everything
else, GPS-R and GPS-I included, is on the line.

Two things the forest makes visible that the landscape hid:

- **`random` sits +1.12 pLDDT above the line** [−2.59, +4.55]. The line is fitted over all
  fifteen rules and four of them (relatedness, the three composites) are below the uniform
  control, so it is dragged beneath random. That is a caution about the reference, not a
  result: "above the line" is a weaker statement than "beats random", and a rule needs
  both. Nothing on this cell has either.
- **`gain` ν=1 is nominally above on pTM**, +0.027 [+0.001, +0.053] — the only upward
  exclusion anywhere in the figure. It is **not** to be quoted as a finding: thirty
  intervals are drawn at 95%, so ~1.5 upward exclusions are expected under a complete
  null, this one is marginal, its pLDDT panel covers zero (+2.86 [−0.15, +5.47]), and §40
  already measured the ν axis as non-monotone with every interval covering zero. If it is
  to mean anything it needs its own pre-registered cell, not a row in a figure of fifteen.

## §46 GPS-0: the baseline conjunction gets the name (2026-10-27)

Named on request, and named **GPS-0** rather than plain "GPS" for one reason: §41 already
gave "GPS" to the selection-rule family, and GPS-1/-2/-R/-I's verdicts — all discards —
hang off that name. Redefining it would make "GPS-1 is discarded" read as a statement
about the baseline, which is the opposite of the evidence. So:

> **GPS-0** = steer the masked positions by `α·v` → apply the GLP correction → choose the
> T sites by density (`--mask-selection off_manifold`) → decode. The conjunction, not a
> blended score.
>
> **GPS-1, GPS-2, GPS-R, GPS-I** are extensions on the *selection axis* of GPS-0, each
> replacing the density rule with something else. All four are discarded (§40, §43, §45);
> none of those verdicts touches GPS-0.

**Why it earns baseline status.** Against `naive + random` — the Huang-style default, no
prior anywhere in the loop — GPS-0 moves both axes at once (§38.4, r30, clean rows,
paired): **53.4 → 62.9 pLDDT (+9.5)** and **+1.308 → +3.113 efficacy (+1.8)**. That is the
only configuration on this branch for which both coordinates improve against the default,
and it is why it is worth building on rather than another selection rule.

**It is a conjunction, not a synergy, and the distinction is load-bearing.** The 2×2 splits
the two gains cleanly: selection buys foldability (+10.5 pLDDT) at *identical* efficacy
(+1.328 vs +1.308), correction buys efficacy (+1.5) at no foldability. They do **not**
stack — selection alone reaches 63.9 pLDDT and both together 62.9. So "GPS-0 moves both
axes" means each component keeps its own effect under the other, never that the pair is
super-additive. Any write-up that implies the latter is wrong (CLAUDE.md already forbids
"additive"; this extends the ban to "synergistic").

**What is round-count-specific, stated before anyone builds on it.** The *selection* half
is the fragile one (§29, vs random):

| rounds | Δ pLDDT | p | Δ pTM | p |
|---|---|---|---|---|
| r1 | −0.18 | 0.14 | **−0.0093** | 4.2e-03 |
| r10 | **+6.01** | 4.9e-09 | +0.0182 | 2.0e-02 |
| r30 | **+8.47** | 8.3e-12 | **+0.0463** | 6.2e-08 |

It grows monotonically and **reverses sign at r1**. And the r10 cell — the operating point
§41 calls defensible — was **DISCARDED under §29's preregistered rule**, which asked for
p<0.01 on foldability: pLDDT passes overwhelmingly, pTM comes in at 0.02 and fails. Both
things are true and must travel together: the r10 pLDDT gain is large and real, and the
cell did not clear the bar set before it ran. The *efficacy* half carries no such
dependence — the correction's property effect is measured at every round count and on all
three properties (§14.5).

**The one number that contradicts this and is still open.** At r30 the correction
*improves* the random arm's foldability (+3.1 pLDDT, +0.033 pTM), where §19.2's pooling
over three properties and 235 comparisons gives −0.012 pTM (p=0.43) and 5 rounds/T=0.5
gives −0.045 pTM (p=1.2e-14). One cell against that pooling. **Resolve this before GPS-0's
fold number is quoted anywhere**, because it is the cell the baseline's headline sits in.

**Coverage, honestly.** GPS-0 is measured on **gravy only** for the conjunction. The
density rule has the full 9-cell (R,T) grid on all three properties; the 2×2 and the r10
operating point do not. `gain` exists at r8×T4 on gravy and nowhere else, so no
GPS-0-vs-gain comparison exists outside that single cell.

### 46.1 What to run next, in order

1. **Replicate the r10 conjunction on charge and instability.** The baseline's defining
   result is one property. §29 already showed a selection result reversing across rounds;
   a property-level reversal would be worse, and the contrast matrix machinery
   (`analyze_property_specificity.py`) already exists. Two `submit_steering.sh` + folds.
2. ~~**Resolve the r30 correction-helps-random cell** against §19.2's pooling.~~
   **DONE — §51**, and it was a re-read alone; the matched cell was not needed. The
   correction's foldability effect changes sign with alpha (α=0 negative, top α positive,
   all three properties, pLDDT only), so both numbers were averages over a sign change.
   Neither was wrong; pooling over alpha was.
3. ~~**Put `gain` on the rounds grid** (r1/r10/r30) against `off_manifold`, both
   corrected.~~ **DONE — §49.** `gain` is null against random at all three round counts
   (p=0.81/0.046/0.32, the middle one failing §29's own p<0.01 rule) and `off_manifold`
   out-margins it four to one at r30. GPS-0 keeps its selector, and "the selection axis is
   saturated" is no longer a one-cell claim.

Not on this list: a sixteenth selection rule. §45's forest is fifteen rules on one cell
with one interval clear of zero, pointing down.

## §47 The designed versions, written down before any of them runs (2026-10-27)

Seven entries added to §44 at once. The risk of registering designs is the mirror of the
risk §44 was created to fix: a name that lives only in conversation gets reconstructed
wrong, and a registry of names with no bodies reads like a plan of record. So every entry
below states **what would kill it**, and none is a commitment to run.

The organizing fact: **the selection axis is saturated and the others are not.** Fifteen
rules on one cell, one interval clear of zero and it points down (§45.1). Every version
here therefore changes something that is NOT where to mask — except GPS-M and GPS-O, which
change where to *edit* inside a decoder where our selection verdict does not apply.

### 47.1 GPS-D — swap the decoder

GPS-0's steer-and-correct on the **beam** decoder instead of masked Gibbs. Not a new
algorithm: `--decoder beam` exists (§17.4, commit 324cf5b, guarded by
`tests/test_masked_gibbs_selection.py`) and already applies steering **and** the GLP
correction inside the per-position marginal matrix `A`, so the property enters exactly as
in Gibbs.

Why it is the first one to run. §13 finding 5 is the reason the naturalness claim fails:
masked Gibbs rewrites ~390 residues over 30 rounds and lands at a **start-independent
fixed point** (pTM 0.214), so where the protein started buys almost nothing. Beam makes E
single-residue edits from the real seed and has no such fixed point by construction. The
pilots say so: **pTM 0.41–0.49 and 2.5–4.6% degenerate at E=5–50**, against Gibbs's 0.29
and 8.5%.

What is missing is not code but a proper cell: the beam runs on disk
(`steering_diffmean_hydro_beam_e{5,10,25,50}_n10`, plus `beam_e10_asweep`) are **n10
pilots**, never promoted to the n20 canon and never folded against the Gibbs cells in a
paired way.

**What would kill it:** that the foldability advantage is just "it edits less". E edits is
a smaller perturbation than 30 rounds × 10%, and a method that moves the property less
*should* fold better — that is the trade-off line again, in a new decoder. **The
comparison must be at matched efficacy, not matched budget**, and the E sweep exists
precisely so that a matched point can be found rather than assumed.

### 47.2 GPS-M — a density term on the beam's edit score

Proposed in conversation: score edits by `ΔPLL/T + λ·z(density) + Gumbel`, i.e. use the
prior's typicality where GPS-B would have used `Δrepair`.

**The prediction is that it is near-redundant, and it is a measured prediction**, not a
hunch: §21.5 found Spearman(GLP loss, pseudo-perplexity) = **−0.589** on clean rows, so
raw density largely *is* pppl with the sign flipped — and the beam's first term already
is pppl. Adding it would mostly re-weight `ΔPLL` against itself.

**Registered anyway, and the reason matters.** §42.3 made exactly this kind of confident
pre-run argument about GPS-2 — that the prescreen must lose gain's best sites at the rate
it saves compute — and §43 measured the opposite. A measured correlation of −0.589 leaves
a great deal unexplained, and the unexplained part is the subject of §47.3. So GPS-M is
cheap to run *as the control for GPS-O* and should be run in that role, not on its own.

**What would kill it:** λ sweeping from 0 lands on the chord between beam and
density-ranked beam, which is how GPS-1, the composite λ family and GPS-2 all died.

### 47.3 GPS-O — the orthogonal residual, which is the version worth building

Same beam, but the second term is the part of the density that `ΔPLL` does **not** already
contain: regress GLP loss on pppl and score with the residual.

This is the one place in the whole branch where a measurement already shows both axes
moving together. §21.5, stratified at k=0.10/0.20 pooled over three properties:
`resid_high` gives **0% degenerate AND 59.3 clean pLDDT**, where `pppl_high` is junk-free
but unfoldable (46.4) and `glp_high` folds (61.1) but doubles the junk. Neither raw signal
gets both; the residual does.

**The blocking condition, which is §21.5's own.** It is marked **EXPLORATORY, not a
result**: `resid_high` was found by searching ~6 selectors × 2 k values on the same three
runs that produced every other number in that section. It must be **preregistered and
confirmed on runs it was not chosen on before it is built into an algorithm.** Held-out
candidates are already on disk and cost nothing to score: the three 650M runs
(`esm650m_100m_4096_d24_steer/steering_diffmean_*`) and `steering_diffmean_{thermo,solub}`
under `uniref50_500m_4096_d24_steering`.

So the order is fixed: **confirm §21.5 out of sample first, then build GPS-O.** Building
it first would bake a six-way search into the method and we would never again be able to
say whether the residual was real.

**What would kill it:** the residual selector not replicating on the held-out runs — which
is a result worth having either way, since §21.5's residual is also the only defensible
form of "the GLP is a new naturalness metric".

### 47.4 GPS-G — guidance inside the sampler (step 4)

Not a selector and not a decoder: fuse the steering into the sampler instead of
push-then-correct. Its authoritative task list is `docs/PLAN_steps_3_4.md` and it stays
there — this entry is a pointer so the registry is not silently incomplete, **not a second
source of truth**.

**Known blocker, unchanged:** the η=0 control must be redefined before launching. SDEdit
still runs at η=0, so η=0 is not the identity and cannot serve as the no-op arm.

### 47.5 GPS-W — all layers, all tokens

We steer **one** layer on **masked positions only**; Huang et al. §3.2 steer all layers and
all tokens. That deviation is on the open list and has never been tested. One cell would
close it.

**What makes it worth a cell:** it is the only entry here that can invalidate *existing*
numbers rather than add new ones. Every Exp B result was measured under the deviation.

### 47.6 GPS-P — correction strength as a continuous knob

Today the correction is binary: `naive` or `corrected`. A knob between them turns §46's
"conjunction, not synergy" from two points into a dose-response curve, and asks whether
some intermediate dose buys the property effect without the ~8 pLDDT that §19.2 measures
at 5 rounds/T=0.5.

**Likely redundant**: this is plausibly step 4's η under another name. Resolve that before
building anything — two registry entries for one quantity is the failure mode §44 exists
to prevent.

### 47.7 GPS-A — annealed α (discarded by argument, not run)

Push hard in early rounds, coast late. Registered **as a discard** so nobody re-proposes
it: §17.5 already measured α saturation, so the headroom is at an end of the range the
schedule would spend its time in. If it is ever revived it needs a reason that engages
with §17.5, not a fresh intuition.

## §48 §21.5's residual selector, out of sample: half of it replicates (2026-10-27)

§47.3 made GPS-O conditional on confirming §21.5 on runs it was not chosen on. Done, and
it cost one CPU minute: `scripts/analyze_typicality_selector.py` is a pure re-analysis of
CSVs already on disk. Held-out pool = the three **650M** runs (hydro/charge/instability)
plus `thermo_thermostability_mf1`, n=3660 rows, 108 degenerate (3.0%), none of which
contributed to the ~6×2 search that produced §21.5. Output:
`runs/typicality_selector_heldout/typicality_selector.json`.

**Verdict: the junk-removal half replicates and is GLP-specific; the foldability half does
not replicate at the operating point.** Stratified (within each alpha × arm × direction
cell, so alpha leakage cannot produce it), pooled over the four runs:

| selector | k | %degen (strat) | p | clean pLDDT vs pool |
|---|---|---|---|---|
| `resid_high` | 0.05 | **0.5%** | 0.022 | +0.9 (p=0.63) |
| `resid_high` | 0.10 | **0.8%** | 0.0029 | +1.7 (p=0.14) |
| `resid_high` | 0.20 | **0.8%** | 1.7e-05 | **+2.8** (p=2.5e-04) |
| `resid_high` | 0.50 | **1.1%** | 4.1e-12 | **+4.0** (p=3e-11) |
| `pppl_high` | 0.10 | 0.5% | 6.5e-04 | **−17.7** (p=1.4e-79) |
| `glp_high` | 0.10 | 1.6% | 0.062 | **+11.5** (p=2.2e-31) |
| `maha_resid_high` | 0.10 | 1.6% | 0.062 | −5.0 (p=4.1e-07) |

Three readings, in order of what they cost us:

1. **The shape survives.** The free baseline `pppl_high` matches `resid_high` on junk
   (0.5%) and is catastrophic on foldability (−17.7 pLDDT); `glp_high` folds superbly
   (+11.5) and removes no junk (p=0.06). Only the residual is non-terrible on both. That
   is exactly §21.5's argument and it holds on runs it was not fitted on.
2. **The magnitude does not.** §21.5 reported `resid_high` at **59.3 clean pLDDT, ~+6 over
   its pool**, at k=0.10/0.20. Here the same selector at k=0.10 is **+1.7 and not
   significant**; it only clears zero at k≥0.20, and at +2.8 rather than +6. So the
   both-axes result exists out of sample **only at k≥0.20**, and the k=0.05–0.10 operating
   point §21.5 highlighted is a one-axis result. Quote §21.5's +6 as in-sample only.
3. **It is not a covariance.** `maha_resid_high` — the identical construction on the
   Gaussian, built as the control for exactly this — removes no junk (1.6%, p=0.06) and
   costs 5 pLDDT. The residual is something the GLP knows that a Mahalanobis distance
   residualized the same way does not. Given §24/§25's selector-parity results, this is
   the more valuable half of the section.

**Consequence for GPS-O (§47.3): the precondition is PARTIALLY met, and the design must
change before it is built.** GPS-O was motivated by "both axes at once". Out of sample
that holds at k≥0.20 and fails at the small-k end — and a beam's edit score is used at its
extreme tail, which is the k=0.05 regime, where foldability is null. So:

- Do **not** build GPS-O as a top-k site filter at small k; that is the cell where it
  does not work.
- The defensible form is as a **soft score term over a broad candidate set** (λ·residual
  added to `ΔPLL`, which weights all candidates rather than cutting a 5% tail) — which is
  what GPS-O was actually specified as. The k-sweep is a *diagnostic* of the signal, not
  the mechanism, and the two should not be confused.
- Its honest advertised effect is now **junk removal with a small, k-dependent foldability
  gain**, not §21.5's +6.

**Still not done:** per-property replication. The pooled result is the headline by design
(§21.5 point 3: the test is underpowered per property), but "pooled over four runs" and
"replicates on each" are different claims and only the first is established.

## §49 `gain` on the rounds grid: saturated away from r8×T4 too (2026-10-27)

§46.1 item 3, done. The three `3a_gain_gravy` cells (r1 / r10 / r30) generated on
2026-10-27 and folded the same evening; analysed with `analyze_step3a_where.py --arms
random off_manifold typical gain` at tags `r1_n20` / `r10_n20` / `n20`. Outputs:
`runs/step3a_where_gain_{r1_n20,r10_n20,n20}/step3a_where.json`.

Clean pTM against `random`, paired on the 240 cells every arm shares (clean = gate-passing
on both sides, n≈228–235), with the attributable efficacy diff at α=5 beside it:

| rounds | arm | clean pTM vs random | p | efficacy diff (α=5) | p |
|---|---|---|---|---|---|
| r1  | off_manifold | **−0.0093** | 4.2e-03 | −0.0219 | 0.502 |
| r1  | typical      | −0.0007 | 0.711 | −0.0453 | 0.042 |
| r1  | **gain**     | +0.0027 | 0.807 | +0.0340 | 0.057 |
| r10 | off_manifold | +0.0182 | 0.020 | −0.0152 | 0.777 |
| r10 | typical      | +0.0309 | 2.8e-03 | **−0.1814** | 0.013 |
| r10 | **gain**     | +0.0220 | 0.046 | +0.0946 | 0.113 |
| r30 | off_manifold | **+0.0463** | 6.2e-08 | +0.0785 | 0.628 |
| r30 | typical      | −0.0316 | 1.5e-05 | **−0.2482** | 0.003 |
| r30 | **gain**     | +0.0117 | 0.322 | +0.1016 | 0.220 |

Clean pLDDT and junk, same cells:

| rounds | random | off_manifold | typical | gain |
|---|---|---|---|---|
| r1  | 70.78 / 2.5% | 70.59 / 2.5% | 70.11 / 2.5% | 70.91 / 2.5% |
| r10 | 53.41 / 2.5% | 59.44 / 3.3% | 52.51 / 2.1% | 55.74 / 2.9% |
| r30 | 55.26 / 2.9% | 63.44 / 5.4% | 46.19 / 2.5% | 56.21 / 3.8% |

Four readings:

1. **`gain` never beats `random`, at any round count** — p = 0.81 / 0.046 / 0.32. Its one
   sub-0.05 cell (r10) **fails §29's preregistered p<0.01 rule**, the same rule that
   discarded `off_manifold`'s r10 cell; applying it to one arm and not the other is how a
   saturated axis grows a winner. So §45's "the selection axis is saturated" now holds for
   `gain` at three round counts and not only at r8×T4 — which is what item 3 was for.
2. **`off_manifold` stays the only selector that wins, and `gain` is not a substitute for
   it.** At r30 the margins are +0.0463 (p=6e-08) against +0.0117 (p=0.32) — a factor of
   four, in the cell GPS-0 actually uses. GPS-0's choice of the density rule over `gain`
   is vindicated *there*. The caveat §46 already carries is unchanged: `off_manifold` buys
   that pTM while running the most junk of any arm (5.4% vs 2.9%, Fisher p=0.25 — not
   significant, but it is the wrong direction and it grows with rounds).
3. **This is a consistency check on `off_manifold`, not a replication of it.** The
   −0.009 / +0.018 / +0.046 column reproduces §28/§29's recorded figures exactly, but it
   is the *same three run directories* re-read by the same script, so it confirms the
   reader is stable and adds no evidence. Only the `gain` column is new data here.
4. **`typical`'s efficacy deficit is monotone in rounds** — −0.045 / −0.181 / −0.248
   (p = 0.042 / 0.013 / 0.003). §28 recorded "`typical` steers worse" as holding at every
   round count; it is stronger than that, it *scales* with how many rounds it gets. Its
   r10 cell is the grid's one genuine trade-off (+0.031 pTM at p=2.8e-03 while efficacy
   drops 0.18), and under the rule a trade-off is not a win.

Incidental: `gain`'s recorded edit coverage is 0.100 / 0.546 / 0.829 of the sequence at
r1/r10/r30 — the per-round budget k is identical across arms by construction, so this is
how much of the protein a revisiting selector actually reaches, not a budget difference.

**Consequence for §46.1:** item 3 is closed, and it closed in the direction that needs no
new work — the baseline keeps its selector. Items 1 (charge/instability at r10) and 2 (the
r30 correction-helps-random cell) are untouched and are now the whole list.

## §50 GPS-O's precondition: the λ=0 identity holds, and it is also a regression test (2026-10-28)

§47.3 made GPS-O conditional on its no-op arm reproducing §17.4's pilot byte-for-byte:
`--beam-density-lambda 0` skips the density forward and leaves the Gumbel stream
untouched, so any difference would mean the term leaks into the arm everything else is
differenced against. §43 is why this is not a formality — GPS-2's first version passed
every sanity check a property mean could offer while diverging from round 1 on every
sequence, because the candidate set was right and its *order* was not.

**Verdict: 480/480 cells byte-identical, full coverage, zero numeric drift.** Checked with
`scripts/check_beam_identity.py` (new, committed `23ae067`) joining on (init, alpha,
corrected, direction):

| | |
|---|---|
| new | `uniref50_500m_4096_d24_steering/steering_diffmean_hydro_beam_e10_gpso_identity` |
| parent | `steering_crg/steering_diffmean_hydro_beam_e10_n10` (§17.4, 2026-08-20) |
| shared / only-new / only-parent | 480 / 0 / 0 |
| identical `sequence` | **480/480** |
| numeric drift on matching rows | none |

Three things this bought beyond the stated precondition:

1. **It is a two-month regression test on the beam path, not just a leak check.** The
   pilot ran 2026-08-20; `run_steering.py` has taken 23 commits since, two of them in the
   beam/marginal path itself (`324cf5b` added the decoder, `19f1cd9` added `gain`'s
   pricing) and `e1d5503` added the density term to the edit score. The λ=0 trajectory is
   nonetheless bit-identical. That was *not* guaranteed by the precondition and is the
   more reusable fact: the beam decoder is reproducible across the whole GPS-0→GPS-O
   series, so earlier beam cells remain comparable to new ones without re-running them.
2. **The config swap that fixed the permission error is confirmed inert.** The pilot ran
   under `..._steering_crg.yaml` and this cell under `..._d24.yaml`; those differ only in
   `output_dir` and `eval_dir` (diffed, same `seed: 0`, same model, same store) with
   `--eval-dir` passed explicitly to the same path. Byte-identical output is the empirical
   version of that argument.
3. **The test ran at full overlap by accident, which made it stronger.** The launcher
   asked for 2 starts and got 40 — `--n-sequences` is ignored for Exp B
   (`run_steering.py:2694`); see the launcher fix `0aa0a33`. The intended check was a
   2-init subset; the delivered one covers every cell.

**Timing, measured — the first beam cells at E=10 ever timed, and the density forward has
a price.** §17.4 only recorded that E≥50 blows the 2 h wall at n10. Two complete cells of
480 rows each (40 inits × 3 alphas × 2 arms, E=10, B=5), both in job 48158634:

| cell | density forward | wall |
|---|---|---|
| λ=0 (identity) | skipped | **38 m 31 s** |
| λ=0.5 | runs | **45 m 33 s** |

So scoring candidates with the prior's residual costs **+7 m 02 s, or +18.3%, per cell** —
measured end to end on a finished cell, not extrapolated from a partial one. The sweep is
therefore 38.5 + 3×45.5 ≈ **2 h 55** against a 2 h wall, so **λ=1 is cut partway and λ=2
never starts**; both finish on one resubmission into the same leaves (~51 min).

Two corrections to earlier numbers in this section rather than new claims:

- An earlier version of this paragraph projected the sweep at ~2 h 34 by applying the
  identity cell's 38 m 31 s to all four cells. That is wrong in a predictable direction:
  λ=0 is the *cheapest* cell because it is the one that skips the density forward, so the
  cheapest cell is exactly the wrong one to extrapolate from. It also mis-scheduled the
  job — it had λ=1 completing.
- A mid-run reading of λ=0.5 at 286/480 rows suggested ~2× slower than λ=0, which would
  have been a much more interesting result. It was a misread clock, and the completed
  cell says +18%. Rate estimates from a partial cell are not reliable here: sequence
  lengths vary, so the rows are not interchangeable units of work.

§43's untimed ~4× prescreen cost claim is **still untimed** and must not go in a paper; the
two numbers above are unrelated to it and do not license it by proximity.

**Fold provenance, decided deliberately.** The identity cell is byte-identical to the
pilot, which already carries a complete `fold_confidence.csv` — same sample_ids, same
sequences, same join keys, 480/480 — so the λ=0 arm could be folded for free by reusing
it. It will be **folded fresh anyway**, with the λ cells, in one `submit_fold_many.sh`
job. Reusing the August sidecar would put the λ=0 arm on a two-month-older fold than
every arm it is differenced against, and any drift in the fold stage — venv, weights,
kernels — would land directly on the λ=0 vs λ>0 contrast, which is the whole of GPS-O.
~19 min of GPU is cheap against that. It also buys a check otherwise never run: the same
480 sequences folded twice two months apart. If pLDDT diverges materially there, reusing
old fold numbers anywhere in this project is unsafe, which is worth knowing independently
of GPS-O.

**What is NOT established:** nothing about whether the density term helps. The λ sweep is
in flight and only its no-op arm has been read.

## §51 §46.1 item 2 resolved: the correction's foldability effect changes sign with alpha (2026-10-28)

§38.4 flagged one number as not-to-be-quoted: at r30 the correction *improves* the random
arm's foldability (+3.1 pLDDT, +0.033 pTM) where §19.2's pooled r30 estimate over three
properties is −0.012 pTM (p=0.43), recorded in CLAUDE.md as "closed". Both are 30 rounds,
so the rounds grid cannot explain it. Re-read with
`scripts/adhoc_resolve_r30_correction_cell.py` plus a per-alpha split; no GPU, no new data.

**Both of the obvious explanations are wrong.** They were the first two things to check and
each is refuted by the re-read:

- *Not the metric.* §19.2 reports r30 in pTM only, so pLDDT at r30 was never quoted there
  and might have been positive. It is not: pooled over the three canonical runs, gated,
  **pLDDT +0.062 (p=0.97, n=1617)** and pTM −0.0030 (p=0.38). Both null.
- *Not the property mix.* A positive gravy cell inside a null three-property pool would be
  a per-property effect. But gravy *within the pooled family* is null too: pLDDT −0.78
  (p=0.19), pTM +0.0027 (p=0.30).

**It is the alpha grid, and the reason is that the effect is not a constant.** The two
families span different perturbations — the canonical runs use `--alpha-mode relative`
capped at 0.642, step-3A uses raw 0/1/5. Split the same paired contrast by alpha and the
same monotone curve appears in both, in every property, on pLDDT:

| property (canonical, relative α) | α=0 | 0.032 | 0.064 | 0.128 | 0.257 | 0.385 | 0.642 | Spearman |
|---|---|---|---|---|---|---|---|---|
| gravy | **−7.25** | −4.33 | −1.98 | −2.00 | +1.13 | +4.36 | **+5.13** | +0.226 |
| charge | −2.14 | −0.58 | +0.37 | −2.94 | −0.53 | +4.18 | **+9.63** | +0.149 |
| instability | **−4.58** | +1.91 | −5.16 | −2.95 | −2.28 | +4.69 | **+9.04** | +0.181 |

and in §38.4's own family on its raw grid: **−2.22 (α=0) → +0.79 (α=1) → +11.11 (α=5)**.

So neither section was wrong and neither number means what it was taken to mean. **Both are
averages over a quantity that changes sign inside the average.** §19.2's pooled null is
cancellation, not absence; §38.4's +3.1 is the same average over a grid weighted to the
positive end. Pooling over alpha is the error, and it is in both.

The mechanism this implies is the obvious one, and it makes §19.2's own α=0 row the clue
that was never followed: at α=0 there is no steering damage to repair, so the correction
contributes only its own drift (§14.5's Leu/Val bias) and *costs* foldability — which is
exactly §19.2's −8.27 pLDDT at α=0, measured at 5 rounds and never extended across alpha.
At large α steering has pushed activations far off-manifold and the correction has real
damage to repair, so it nets positive. Crossover is around α≈0.25–0.39 relative.

**Four limits, because this is a re-read and not a preregistered test:**

1. **It is a pLDDT result. pTM does not replicate it** — Spearman(α, effect) is +0.117 for
   gravy but **−0.020 (charge) and −0.042 (instability)**, i.e. flat. Only the gravy pTM
   column trends. Do not state the sign change in pTM.
2. **Per-cell intervals are wide** (n≈72–80 per alpha) and the Spearmans are modest
   (+0.15 to +0.23). What is solid is the *end points* — α=0 negative and the top alpha
   positive with intervals excluding zero in all three properties on pLDDT — not the shape
   in between, which is non-monotone in charge and instability.
3. **This does not reproduce §19.2's estimator.** That section reports n=235 pooled
   comparisons; the same three runs, paired the same way, give n=1617 here. The two
   estimates agree in sign and in being null, but §19.2's pooling was over a narrower set
   that this re-read has not identified, so treat the agreement as corroboration rather
   than replication.
4. **Exploratory.** The alpha split was chosen after seeing the discrepancy. The end-point
   contrast is the part worth confirming on held-out runs before it goes in a paper.

**Consequence.** §38.4's cell is released from "do not quote" but only with its alpha
attached — it is not "the correction helps at r30", it is "the correction helps at r30 *at
large alpha*". And CLAUDE.md's framing of §19.2 as a trade-off at matched decoding budget
needs a second axis: the trade-off also moves with how hard you steer, and at α=0 — the
control everything else is differenced against — the correction is purely a cost.

### 51.1 What §51 forbids in GPS-O's analysis, written before its λ cells are read

Recorded now, with λ=1 mid-resume and λ=2 unrun, so it cannot be fitted to the answer.

GPS-O's grid is **α ∈ {0, 0.257, 1} relative** (§50). §51 puts the correction's
foldability sign change at **α≈0.25–0.39 relative** — so this grid has one point below the
crossover, one essentially on it, and one above. Three consequences for how the λ sweep may
be read:

1. **Do not pool GPS-O over alpha.** That is the exact error §51 found in two different
   sections, and this grid is worse placed for it than either: a mean over {0, 0.257, 1} of
   a sign-changing quantity is a weighted average of a cost and a benefit, and its value is
   set by the grid rather than by λ. Report per-alpha, and if a summary is needed, report
   the endpoints.
2. **α=0 is the cell to read first, not to skip.** It is the one place where the λ term
   acts with no steering to assist: any λ effect at α=0 is the density term's own
   contribution, the same way §14.5's α=0 arm isolated the correction's own drift. It is
   also where §51 says the correction is purely a cost, so a λ that helps *there* is a
   different and stronger claim than one that only helps at α=1.
3. **Corrected-vs-naive contrasts inside GPS-O inherit §51 directly** and must carry their
   alpha. The beam applies both the steering and the correction inside the marginal matrix
   (§17.4), so its arms are not exempt.

What this does *not* say: that λ interacts with alpha. That is unmeasured and plausible
only because λ modulates a term the correction supplies. The point is that pooling would
make an interaction invisible either way, so the analysis should not start by averaging it
out.

Matching rule unchanged from §47.1: compare at **matched efficacy, not matched budget**.

## §52 GPS-D: the beam cannot be compared at matched efficacy, because it cannot reach Gibbs's efficacy (2026-10-28)

§47.1 put GPS-D first of the designed versions and named its kill condition: **that the
beam's foldability advantage is just "it edits less."** The comparison therefore had to be
at **matched efficacy, not matched budget**, and the E sweep existed "precisely so that a
matched point can be found rather than assumed." Measured: **no matched point exists.**

**First, two factual corrections to §47.1's own description of the cells.** It called them
"n10 pilots, never promoted to the n20 canon and never folded against the gibbs cells in a
paired way." The n is wrong — `--n-sequences` is ignored for Exp B (`run_steering.py:2694`,
the bug §50 found when a 2-start check returned 40) — so every beam cell ran at **40 inits
/ 480 rows**, and all four are folded. And a matched Gibbs comparator was already on disk:
`confpilot_random` (§17.7) shares the 40 inits, the alpha grid `{0, 0.257, 1}`, `relative`
mode, the contrast file, `alpha_scale`, `vector_norm` and `mask_selection=random` with the
beam cells — verified key by key in `summary.json`, printed by the script — so the decoder
is the only difference. **GPS-D's missing cell was never missing; it was a re-analysis.**
Zero GPU: `scripts/analyze_gpsd_decoder.py`, output `runs/gpsd_decoder/gpsd_decoder.json`.

### 52.1 The efficacy ceiling, which is the whole result

The beam's efficacy does not approach Gibbs's by **either** available knob. Gated, E=10:

| knob | range swept | efficacy reached |
|---|---|---|
| α (asweep, E=10, naive) | 0 → **20** | +0.00 → **+0.147** |
| α (asweep, E=10, corrected) | 0 → **20** | +0.00 → **+0.082** |
| E (α=1 relative, corrected) | 5 → **50** | +0.03 → **+0.26** |
| — Gibbs r30, α=1, corrected | | **+2.27** |

A **20×** increase in α buys +0.08 and is flat from α=3. A **10×** increase in E buys
+0.23. Gibbs sits **~9× above** the beam's entire measured envelope. So the beam is not a
point further along the same frontier that happens to edit less — it is confined to the
near-origin corner of it, and α is not the lever that gets it out (the saturation is in the
decoder: edits are accepted by `ΔPLL`, which refuses the extreme substitutions the pushed
marginals propose — the same objective §17.6 finding 4 credited for its low junk rate).

### 52.2 Consequence: §17.6 finding 3's extrapolation is void, and the frontier test is not estimable

The test implemented was "does the Gibbs point lie ON the beam frontier or BELOW it" — fit
foldability on efficacy across the four E points per (alpha, arm), predict at Gibbs's own
efficacy, bootstrap the residual over init ids. **All 24 cells came back `EXTRAPOLATED`,
by 2.3 to 19.0 beam spans**, and the predictions are physically impossible — pLDDT **88.2**
and **113.0**, pTM **−0.6** — which is the tell rather than a result. §17.6 finding 3
("extrapolating the beam frontier to that many edits lands where gibbs sits") cannot be
checked this way and must not be requoted as if it had been: the extrapolation it rests on
spans an order of magnitude in efficacy, and a linear fit over it returns values outside
the metrics' own ranges.

The residual signs are therefore not reportable, and they are also incoherent across the
grid (−30.7 pLDDT at α=0/naive, +59.8 at α=1/corrected), which is what extrapolating a
4-point fit 9× past its data does. **Do not quote a single residual from §52's JSON.**

### 52.3 What IS in range: the trade is measured, and it runs out before Gibbs

The defensible version uses the **local slope inside the measured range** instead of a fit
through it. At α=1, corrected, gated, beam-minus-Gibbs paired on (direction, init):

| E | efficacy vs Gibbs | pLDDT vs Gibbs | pTM vs Gibbs |
|---|---|---|---|
| 5 | −2.202 | **+9.31** (p=4.6e-05) | +0.224 (p=2.4e-07) |
| 10 | −2.196 | **+7.64** (p=6.9e-04) | +0.204 (p=6.8e-07) |
| 25 | −2.110 | +4.53 (p=0.044) | +0.158 (p=3.5e-05) |
| 50 | −1.967 | **+0.80 (p=0.59)** | +0.100 (p=0.0032) |

Over E=5→50 the beam closes **0.235** of the efficacy gap and spends **8.51 pLDDT** doing
it — about **37 pLDDT per unit of efficacy**. Closing the remaining 1.967 at that rate
costs **~73 pLDDT**, and the beam only has 75. So the beam exhausts its entire foldability
advantage — it is already null at E=50, p=0.59 — before reaching Gibbs's efficacy. That is
§17.6 finding 3's conclusion, **"one shared curve,"** recovered from an in-range slope
rather than an out-of-range fit, and it is the form in which it should be quoted. It is
still an extrapolation; what makes it different from §52.2's is that it extrapolates a
measured trade-off rather than a cell-mean regression, and it predicts a quantity that
stays inside its own range.

**pTM does not replicate the exhaustion.** It is still +0.100 (p=0.0032) at E=50 where
pLDDT is null. Per §13 finding 3 the two metrics disagree by property and by treatment,
and here they disagree about whether anything survives at the high-E end. The pLDDT column
is the conservative read and is the one §52.4's verdict rests on.

### 52.4 Verdict

**GPS-D is blocked on its own precondition, not discarded on the merits.** §47.1 required a
matched-efficacy comparison; the measurement is that the beam's efficacy envelope and
Gibbs's do not overlap, so that comparison does not exist in any cell on disk and cannot be
produced by sweeping α (saturated by α=3) at E≤50. The large foldability advantage —
**+15 to +18 pLDDT and +0.15 to +0.20 pTM at α=0**, and 2.5% degenerate against Gibbs's
8.5% — sits entirely in the regime §47.1 preregistered as confounded. On the evidence we
have, the kill condition is **met**: it edits less, and it also steers ~9× less.

What would unblock it, and neither is cheap: (a) E on the order of Gibbs's ~390 resample
events, where §17.6 already records E≥50 blowing the 2 h wall at 480 rows — so this is a
multi-job resume, and §52.3 predicts it arrives with no foldability left; or (b) a beam
whose acceptance is not `ΔPLL` alone, since that objective is what caps the efficacy. (b)
is a different method and would need its own registry entry.

**What this does not touch:** §17.6 finding 1, the decoder-controlled dissociation (pTM
0.48 beam vs 0.29 Gibbs), which is a statement about two operating points and is confirmed
here at every alpha. It was never a matched-efficacy claim, and it remains the honest
finding — as §17.6 itself concluded before the registry re-opened the question.

## §53 PREREGISTRATION — GPS-S, the per-substitution property term (2026-10-28, written before any cell runs)

§52 did not just fail GPS-D, it **localised the failure**: the beam's efficacy ceiling is in
the **acceptance**, not the push. α saturates by α=3 (20× buys +0.08), so the steered
marginals are proposing hydrophobic substitutions and `ΔPLL` is vetoing them. Nothing tried
on this branch can act there. Every term so far — all fifteen Gibbs selection rules (§42.1,
§45) and both beam density modes (§47.2-3) — is **per-position**, and
`steered_beam_search_generate`'s own docstring says so of the density term: *"this re-ranks
WHERE to edit and never WHICH substitution to make."* That is the axis §45.1 found
saturated. The axis §52 points at is untouched.

**GPS-S** adds the first per-SUBSTITUTION term:

> `score[k,a] = ΔPLL[k,a]/T + λ·z(term_k) + μ·z(σ·(w[a] − w[x_k])) + Gumbel`

with `w = substitution_weights(property)` and σ = +1 up / −1 down. Flag:
`--beam-prop-mu`. It costs **zero extra forward passes** — for a compositional property the
per-residue weight is exact, so the (L, 20) matrix is a table lookup, against the density
term's measured +18.3% per cell (§50).

**The weights are derived from the registry's own `score`, not tabulated** (one definition
per thing): `substitution_weights` probes `prop.score` with 21 calls and
`substitution_delta_check` verifies the predicted delta against a recomputed score. That
verification earned its place immediately — probing index 0 contaminated every weight with
the N-terminal pKa, which BioPython keys on the terminal residue's identity, and `charge`
came back with **P +0.198 and T −0.362**, weights for two uncharged residues. Interior
probing fixes it: gravy/thermostability/solubility are exact to 1e-16, charge to 7e-17 in
the interior and 4.4e-3 at the two termini only (the terminal term cancels in a delta
everywhere else). `instability` is refused at parse time — a dipeptide sum has no
per-residue weight. Note this makes **charge available to GPS-S where it is not available
to `gain`**, whose GRAVY-only restriction was argued from those same terminal terms; for a
*delta* they cancel.

### 53.1 The arithmetic that changes the design, done before the GPU

A hard bound, not a behavioural prediction (§42.3's m/L argument was the latter and §43
refuted it): E single-residue edits can move GRAVY by at most `9.0·E/L`, the Kyte-Doolittle
span, with perfect substitutions and no regard for likelihood. On the 40 held-out starts
(mean L = 140):

| E | hard ceiling | Gibbs is +2.27 | beam measured (α=1, naive) | **% of its own ceiling** |
|---|---|---|---|---|
| 5 | 0.321 | unreachable | +0.030 | **9.4%** |
| 10 | 0.642 | unreachable | +0.060 | **9.4%** |
| 25 | 1.604 | unreachable | +0.150 | **9.4%** |
| 50 | 3.208 | reachable | +0.210 | 6.5% |

Two consequences, and the first one would have wasted a sweep:

1. **E=10 cannot reach Gibbs's efficacy no matter what μ does** — ceiling 0.642 against
   +2.27. Reaching it needs **E ≥ 35** even from a pure property optimiser. A μ sweep at
   E=10 aimed at the matched-efficacy comparison would have been ~2.5 h of GPU that could
   not have succeeded. §52's conclusion stands independently of GPS-S: no affordable E
   reaches Gibbs.
2. **The beam sits at a constant 9.4% of its own ceiling across E=5/10/25** — three
   independent cells agreeing to the digit, dropping to 6.5% at E=50. A fixed fraction is
   the signature of a multiplicative veto (compare §35's fixed-fraction corrector), and it
   is the quantity that **isolates the acceptance from the edit budget** — which is exactly
   the confound §47.1 named as GPS-D's kill condition.

So the primary measurement is **fraction-of-ceiling, not absolute efficacy**, and it is
measurable at cheap E. This is the design change: stage 1 tests the mechanism at E=10;
stage 2 is only run if stage 1 passes.

### 53.2 What is registered, and what would kill it

**Stage 1 (E=10, B=5, α ∈ {0, 0.257, 1} relative, both arms, 40 inits, μ ∈ {1, 2, 4, 8}).**
μ=0 is **not re-run**: `steering_diffmean_hydro_beam_e10_gpso_identity` is byte-identical to
the §17.4 pilot (§50, 480/480) and was folded today alongside the λ cells, so it is a
fresh-fold μ=0 arm already on disk.

- **Primary:** does μ raise the fraction-of-ceiling above the beam's 9.4%? Preregistered
  baseline, three E cells agreeing.
- **Primary two-axis bar (§41):** at matched efficacy **against the plain beam**, GPS-S must
  cost less foldability per unit efficacy than the **E axis's 37 pLDDT per unit** (§52.3,
  measured E=5→50). Below 37 → the acceptance is a cheaper lever than the budget, which is
  the claim. At or above 37 → GPS-S lands on the same curve and dies exactly as the
  composite λ (§39.1), ν (§40), GPS-2 (§43), GPS-R and GPS-I (§45) did, against the chord
  between its own parents.
- **Secondary, and the one that is actually about the prior:** with μ holding efficacy,
  corrected-vs-naive becomes a test of the correction at matched efficacy — which **no cell
  on this branch has had**, because everywhere else the correction was also the efficacy
  source (§14.5, §51). Per-alpha, never pooled (§51.1).

**Kill conditions, all three stated now:**

1. μ buys efficacy only through degenerate composition. GPS-S is a property optimiser with
   no prior in it, so poly-Leu is its failure mode, and `is_degenerate_row` is calibrated
   against real proteins (§13 finding 6, 3.8% of natural sequences). Report the gate as an
   **outcome**, gated and ungated both, never as a filter (§13 finding 4).
2. μ lands on the 37 pLDDT/unit line → same curve, discarded.
3. corrected == naive at matched efficacy → the prior is decoration here and only the
   decoder matters. **This one is a real possibility and must be reported if it happens**:
   μ does not use the GLP at all, so if μ alone moved both axes the prior would be
   unnecessary. That is the point of the design, not a risk to be managed.

**Stage 2 runs only if stage 1 passes the 37 pLDDT/unit bar:** one E=50 cell at the best μ,
where the ceiling (3.208) finally admits Gibbs's +2.27, to ask whether the frontier passes
above the Gibbs point. §52.3 predicts it arrives with no foldability left (71% of ceiling
needed against 6.5% measured, an 11× gap), so the honest prior expectation is that GPS-S
improves the frontier's *shape* without reaching Gibbs's operating point.

**Identity smoke, required before the sweep is believed** (§43's lesson: GPS-2's first
version passed every property-mean sanity check while diverging from round 1, because the
candidate set was right and its *order* was not): μ=0 must reproduce the pilot
byte-for-byte, 480/480, via `scripts/check_beam_identity.py`. By construction it should —
`use_prop` is False at μ=0 and the term is added after the Gumbel draw, touching no RNG —
but §50 is the precedent for checking rather than arguing.

Unit guards committed with the term (`tests/test_steering_properties.py`): exactness of the
predicted delta, the interior-probe regression with its two uncharged-residue symptoms, the
Henderson-Hasselbalch occupancies read from BioPython rather than written out, and the
refusal of `instability`.

## §54 GPS-O, post-fold: null on both axes, and a sign pattern that is not a result (2026-10-28)

The λ sweep's fold sidecars landed 03:21–04:19 today, after `85790af` wrote the analysis
blind. Running it on them settles GPS-O. Figure: `docs/figures/beam_score_landscape.png`
(new, `scripts/plots/plot_beam_score_landscape.py`); numbers: `runs/gpso_beam/gpso_beam.json`.

**Efficacy: inert.** All 18 contrasts (3 λ × 3 α × 2 arms) give p ≥ 0.095 with
|effect| ≤ 0.019, against steering effects of +0.3 to +1.8 in the same units. Known
pre-fold and unchanged.

**Foldability: inert too.** All 36 contrasts (pLDDT and pTM) have intervals covering zero.
The largest is α=0 / naive / λ=0.5 at **+2.08 pLDDT**, which does not survive ungating
(p 0.039 → 0.06). No dose-response in λ, no consistency between arms.

**Degenerate fraction: flat.** 2.50% at λ=0 against 2.92 / 2.50 / 2.50%.

**Verdict: discarded under §41's criterion** — a method must move both axes, and GPS-O
moves neither. Appended to §44; GPS-0 is untouched.

### 54.1 Two things not to misread

**The sign pattern.** 17 of the 18 pLDDT cells are positive, mean **+0.80**, range −0.03 to
+2.08. That is visible in the figure and someone will notice it, so: the cells **share
their init proteins and share the reference arm**, so they are not 18 independent draws and
a sign test over them is invalid. There is no valid pooled test available either — pooling
over α is exactly what §51 banned, and pooling λ within an α still shares inits. Treat it
as a pattern to note. It also **cannot rescue GPS-O**: efficacy is null, so even a real
+0.8 pLDDT moves one axis, which is the bar every selector in §42.1/§45 already failed.

**It half-contradicts §48's prediction, in the informative direction.** §48 advertised the
residual as "junk removal with a small, k-dependent foldability gain". As a beam
**edit-score term** the residual removes **no junk at all** (2.50% vs 2.50%), where as a
**post-hoc selector** it removed junk reliably (0.5–0.8%, p down to 1.7e-05). Same
statistic, same runs, opposite outcome depending on whether it ranks finished sequences or
chooses edits. That is the §28–§31 shape again — **the prior ranks, it does not act** — now
measured inside a decoder rather than on a masking rule.

### 54.2 Why the figure is separate from `selector_landscape.png`

Asked for as "the landscape with the new ones on it", and it cannot be that, for a reason
that is arithmetic rather than taste: `plot_nu_tradeoff.load` computes efficacy as the
**α=5** row differenced against α=0, and every beam cell runs α ∈ {0, 0.257, 1}. There is
no α=5 row, so that figure's own statistic is not computable here. The decoder differs
(Gibbs vs beam) and the axis differs (where to mask vs the edit score) as well, and its
docstring already states that a single scatter is legitimate *because* the fifteen rules
share one cell and "would not be across cells".

So the beam terms get their own plane, with **λ=0 / μ=0 as the origin** rather than
`random` as the reference — which is stronger than the selector landscape can manage, since
that reference arm is byte-identical to §17.4's pilot over all 480 rows (§50) rather than
merely co-run. The §41 criterion is then literally the upper-right quadrant of the origin.
GPS-S's μ cells (§53) are already wired into it and appear when they fold; the script says
which arms are missing rather than quietly drawing a partial figure.

Nothing new exists on the selector axis: the fifteen `r8_t4_n20` cells on disk are exactly
the fifteen in that figure, all folded, so it is current and was left alone.

### 53.3 The identity check failed, and the fault was the check (2026-10-28)

GPS-S's first stage ran (job 48184401), hit the 2 h wall as §53.2 predicted, and completed
μ=1, 2, 4 at 480 rows each with μ=8 at 41/480. Before reading any of it the blocking check
ran — and **failed**: 22 of 24 cells differed from §17.4's pilot, with no numeric drift on
the two that matched.

**It was not a leak. It was `--max-heldout 2`.** `sample_id` is a running counter over rows
written (`run_steering.py:3126`) and the per-generation seed is
`seed * 1_000_003 + sample_id` (`:3236`), so **the seed is keyed on a row's position in the
output order, not on which protein it is**. Shrinking the held-out set renumbers every row,
so a subset cell cannot reproduce a full-n parent however inert the new term is. The two
cells that did match are coincidences, not evidence.

This also explains §50 in retrospect: its identity cell worked *because* `--n-sequences` is
a no-op for Exp B, so it ran at full n by accident. §50 recorded that as "a stronger
byte-for-byte test than was intended"; it was in fact the **only** test that could have
worked. The launcher now runs the identity cell at full n and the header says why, since
the cheap version is the obvious thing to reach for and it silently cannot work.

**Consequence for the μ cells: they are not yet interpretable.** §53.2 reuses
`gpso_identity` as the μ=0 arm, and that cell was generated by the code as it stood
*before* `--beam-prop-mu` existed. Differencing μ>0 against it is only valid if the new
code at μ=0 reproduces the old — which is exactly what the failed check was for. A full-n
μ=0 cell is required before any μ result is read. Nothing about the μ=1/2/4 cells is in
doubt; what is missing is the baseline's validity, and it is one cell.

**The general rule, which is not GPS-S-specific:** a byte-identity check in this repo must
match the parent's row count and row ORDER exactly. Any flag that changes how many rows a
(direction, alpha, arm) block contains — `--max-heldout`, a restricted `--alphas`, a single
direction — renumbers `sample_id` and breaks the comparison by construction.

## §55 The edit's price under the prior: `dL` on the operator that actually runs (2026-10-28)

Two CPU jobs, no generation and no folding: 48191069 (the sweep) and 48191708 (the trap
check), both into `runs/dl_sign/`. The question is the one §42.3 screened and dismissed in
a paragraph — rank residues by what the EDIT costs the prior,

    dL_i = L(steer(h_i)) - L(h_i),

and mask where it is cheapest, i.e. where installing the property and staying on the
manifold agree. Such a rule would move both axes of §41's criterion by construction, which
is why it is worth measuring properly rather than screening.

### 55.1 Three things §38.5's screen got wrong, and only one of them was cosmetic

1. **Independent noise.** `per_sample_loss` draws fresh (t, eps) per call, so measuring the
   two terms separately gives a difference whose MC noise is ~sqrt(2)x a single estimate's
   standard error. At the measured magnitudes (mean dL ~0.03 at alpha=0.25) that noise sets
   the SIGN, which is the entire quantity of interest. Common random numbers cancel it
   exactly; `scripts/adhoc_dl_sign.py --independent-noise` reproduces the bad version.
2. **The wrong operator.** §42.3 computed `h + alpha*v`. The pipeline runs
   `diffmean_clamp` — that, renormalised to ||h|| (Huang et al. Eq. 1). Un-renormalised,
   `||edit||/||h||` reaches **1.24** at alpha=5, so a residue can read as off-manifold for
   a reason that has nothing to do with direction. It matters: gravy at alpha=0.25 gives
   **0.51% dL<0 raw against 1.79% renormalised**.
3. **No null.** "x% of positions move toward the manifold" means nothing beside ~50% for a
   direction that does nothing. Each contrast is therefore run against two norm-matched
   nulls: `shuffle` (v's coordinates permuted) and `gauss` (isotropic, same norm).

### 55.2 No free lunch: the cheap end is empty

% of residues with dL<0, `renorm`, n_rep=16, t=0.1, real against its two nulls:

| property | alpha=0.25 | shuffle | gauss | alpha=1 | alpha=5 |
|---|---|---|---|---|---|
| gravy (n=1176) | **1.79%** | 0.17% | 0.26% | 0.0% | 0.0% |
| charge (n=1107) | 2.98% | 3.25% | 3.07% | 0.09% | 0.0% |
| instability (n=1242) | 2.82% | 2.98% | 2.42% | 0.0% | 0.0% |

Charge and instability sit **on their nulls**. Only gravy shows an excess, ~7-10x, and it
is 21 residues out of 1176 at the smallest alpha on the grid; by alpha=1 the fraction is
zero in all three.

**What this does and does not establish**, corrected after the fact because the first
version of this section overreached: a `dL<0` fraction of zero kills the FREE LUNCH
hypothesis — there are no positions where installing the property makes the activation more
typical — and nothing more. A selector does not need `dL<0`; it only needs `dL` to ORDER
positions, and "mask the four cheapest" is well defined with every price positive. The sign
is the wrong statistic for the rule. §55.4's cell is what decides it.

The trap check (job 48191708) closes the other half — whether such positions, where they
exist, carry any property gain. Spearman(dL, `gain`) at alpha=1: **-0.094** for gravy
(n_neg=0) and **+0.645** for charge (n_neg=1). The positive sign is the trap: the positions
that gain the most property are the ones that lose the most typicality, so ranking by low
dL ranks by low gain and "where the property fits" is "where nothing happens".

**One real finding, and it is about the direction, not the position.** Mean dL for the real
contrast is BELOW both nulls at alpha<=1 — gravy 0.231 vs 0.412/0.470, charge 0.113 vs
0.194/0.227, instability 0.158 vs 0.213/0.235 at alpha=1 — so a property direction is
cheaper in typicality than a random direction of the same norm. It **reverses at alpha=5**
for charge (1.009 vs 0.470/0.672) and instability (1.442 vs 0.439/0.667) while gravy stays
below (0.634 vs 0.729/0.835). Do not build on that reversal yet: under `renorm` at alpha=5
the edited point is nearly independent of `h` (`h+5v` renormalised ~ ||h||*v_hat), so it
may be a statement about one fixed point in space rather than a per-residue price. The
crossover's location in (1, 5] is unmeasured.

### 55.3 PREREGISTRATION — GPS-L, the dL rule as a measured cell (written before it runs)

§55.2 is an argument for not running it. §43 is the standing reason to run it anyway: the
prediction that GPS-2 "could not be cheap" was argued from measured orthogonality, read
convincing, and was **wrong when measured**. An argued discard and a measured one are not
the same object, and every other entry in §44 is the latter.

**Definition.** `--mask-selection edit_price` masks the T positions with the lowest dL;
`--mask-selection edit_price_hi` the T highest. The price comes from the run's OWN
`steer_fn`, so the operator is `diffmean_clamp` at this cell's alpha and direction — §55.1
item 2 is not repeatable by construction. `PRICE_RULES` in `run_steering.py`;
`flow_matching.paired_loss_delta` is the CRN estimator, one definition shared with nothing
else; `tests/test_edit_price_selection.py` pins both ends of the axis, the alpha=0
fallback, and the estimator's exact zero.

**Two deliberate deviations from the ad-hoc script, stated so neither is later read as a
bug.** The selector samples `t` (the statistic `off_manifold` ranks by, via
`per_sample_loss`) where `adhoc_dl_sign.py` fixes t=0.1 (the statistic the geodesic arm's
energy uses); with CRN the variance argument for fixing it largely goes away, and
comparability with the parent cell is worth more. And the mirror arm is included because a
one-sided rule cannot separate "the cheap end helps" from "this axis orders residues at
all" (§28).

**Degeneracy, handled not hidden.** At alpha=0 `steer_fn` IS the identity, so under CRN
every key is EXACTLY zero and `argsort` would return 0,1,2,...,T — the control arm would
become an N-terminus artefact. Both rules fall back to a uniform draw and record the round
in `sel_degenerate_rounds`, the same mechanism and the same numeric test (`std < 1e-9`) as
`repair`/`interaction` (§45). So **a corrected-vs-naive gap at alpha=0 in these cells is
not a selection effect**, exactly as in those two.

**The prediction.** Under the raw operator §38.5 measured Pearson(dL, L) = **-0.740**, i.e.
the cheap end of dL is approximately the `off_manifold` end and the expensive end
approximately `typical`. If that survives renormalisation, `edit_price` lands ON GPS-0's
cell (not beyond it) and `edit_price_hi` near `typical`, a measured loser (§28) — and the
cell is a noisy re-run of the baseline rather than a new axis. **rho(dL, L) under
`renorm` + CRN is NOT measured**: the trap check reports dL against `gain`, not against L.
That rank-overlap measurement is §38.5's protocol, 3 CPU minutes, and must run beside the
cell, because it is what decides whether the cell is interpretable as a new rule at all.

**Kill condition**, fixed now: §41's criterion — both axes of `ablation_2x3.png` against
`corrected + random` at matched T and matched rounds — at §29's preregistered **p<0.01**.
Either axis alone, or p in [0.01, 0.05], is a discard. Landing on the chord between
`off_manifold` and `random` is a discard (§43's standard).

**Protocol, per §53.3.** Full n, **no `--max-heldout`, no restricted `--alphas`, no single
direction**: `sample_id` is a counter over rows written and the per-generation seed keys on
it, so any flag that changes a block's row count renumbers every seed and breaks pairing
against the parent cell by construction. r10 is the operating point (§38.4), gravy, both
arms, `--alpha-mode relative`, both directions. Shape:

```
sbatch launchers/submit_steering.sh B gpsl_price_r10 \
  configs/configs_lucia/esm8m_500m_4096_d24.yaml "" "" \
  --property gravy --alpha-mode relative --n-rounds 10 --n-mutations 4 \
  --mask-selection edit_price
```

Cost: one extra paired forward per round (two model evaluations sharing one draw), so ~2x
`off_manifold`'s selector cost and far under `gain`'s O(L) forward. The mirror arm is a
second cell with `edit_price_hi`.

### 55.4 MEASURED — GPS-L is discarded, and it is not `off_manifold` in disguise (2026-10-28)

One cell, `steering_diffmean_hydro_hre_edit_price_gravy_r8_t4_n20`, at the fifteen-rule
plane of `selector_landscape.png`: gravy, R8xT4, 20 held-out starts per direction, alphas
0/1/5, both arms, 240 rows, folded (job 48198381). Gated, paired per init protein, 4000
coherent resamples:

| rule | efficacy | d(eff) vs random | pLDDT | d(pLDDT) vs random |
|---|---|---|---|---|
| **GPS-L `edit_price`** | +0.232 | +0.033 [−0.024, +0.090] | 64.21 | **−3.19 [−6.57, −0.14]** |
| random | +0.200 | — | 67.41 | — |
| off_manifold | +0.225 | +0.025 | 68.05 | +0.67 |
| gain | +0.323 | +0.122 | 65.66 | −1.75 |

**Discarded under §41's criterion.** Efficacy is indistinguishable from a uniform draw and
foldability is significantly WORSE: with `relatedness` (−6.33) it is one of only two rules
on that plane whose pLDDT interval excludes zero, and both exclude it on the wrong side.
pTM agrees in sign (−0.028 [−0.068, +0.014]) without reaching significance.

**§55.3's own prediction is refuted, and that is the useful part.** It said the cheap end of
`dL` would approximate `off_manifold` (from §38.5's Pearson(dL, L) = −0.740) and the cell
would be a noisy re-run of the baseline. It is not: the two sit **3.85 pLDDT apart** (64.21
vs 68.05) with efficacy equal. So the price axis is a genuinely different ordering from the
state axis — and it is worse than it on both. That also defuses the §55.3 precondition:
rho(dL, L) under `renorm` cannot be near −1, or these two cells would coincide. The
quantity is still unmeasured; it is no longer load-bearing.

Read against §38.4: `off_manifold` spends the budget on residues the prior finds bad and
buys foldability; `edit_price` spends it on residues whose edit is cheap, which — because
the energy flattens away from the mode (dL +0.323/+0.244/+0.157 by typicality quartile) —
is largely the same population reached through a noisier statistic, and the noise costs
3.85 pLDDT. "Repair the worst residue" and "make the cheapest edit" are not the same
instruction, and only the first one works.

**Do not quote the run log's divergence number.** `stdout.log` reports attributable
divergence pooled over directions, ungated and not paired per init: it gives **+0.468** at
alpha=5 corrected, which reads as beating `gain`'s +0.323 and is how this cell was first
(wrongly) summarised in conversation. The landscape statistic on the same rows is +0.232.
The gap is the gate plus per-init pairing, i.e. exactly the two things §13 finding 4 and
§38's bootstrap exist for. This is a general warning about the Exp B log, not about GPS-L.

**Not run:** the mirror arm `edit_price_hi` (the expensive end — the one the hydrophobic-core
intuition actually points at, since typical residues are the expensive ones). It stays
unrun: its nearest measured relative is `typical`, a loser in §28, and the cheap arm's
failure mode is not informative about it either way. **GPS-X**, the exchange-rate rule
`z(gain) − κ·z(dL)` sketched in conversation, loses its premise here: κ was meant to buy
foldability with the price term, and the price term costs foldability on its own. It is not
written down as a §44 entry because it was never built.

**Two mechanical gotchas this cell cost two jobs to find**, both now fixed or documented:
- `sel_degenerate_rounds` was written only for `GAIN_RULES`, so GPS-L's alpha=0 fallback
  happened and could not be verified from the CSV — the exact failure the column's own
  comment warns about. Fixed; the cell now records **8/8 rounds degenerate at alpha=0 in
  both arms and 0 everywhere else**, which is the predicted pattern exactly.
- A re-run without `--restart` is a **no-op re-analysis**: it found the complete CSV,
  regenerated nothing, and in 22 s printed a full analysis including "wrote ... CSV" while
  leaving the file's mtime untouched (job 48196200). With `--restart` the regenerated 240
  rows are **byte-identical** to the first pass on every shared column — an unplanned but
  clean identity check of the §53.3 kind, since the flags, n and row order all matched.

## §56 GPS-0 at ESM-2-650M: the efficacy half transfers, the conjunction does not (2026-11-02)

Two jobs, both `acc_debug`: 48409571 (generation, 18m57s) and 48410552 (folding, 20m47s,
480/480 sequences, 0 errors). Cells
`esm650m_100m_4096_d24_steer/steering_diffmean_hydro_hre_{off_manifold,random}_gravy_r8_t4_n20_650m`,
launched by `launchers/submit_gps0_650m.sh` (a wrapper over
`submit_huang_regime.sh`, so the cell definition stays in one place), read by
`scripts/adhoc_gps0_transfer.py`. No preregistration was written for this one; the
criterion applied below is §41's, which predates it.

**What makes the two hosts comparable.** Same protocol as the 8M cell, flag for flag:
gravy, R8 x T4, alphas 0/1/5 **raw**, 20 starts per direction, both directions, T=1.0,
t_start 0.7, masking with replacement. Same starting proteins, not merely the same
protocol: both gravy contrasts are built from the same 200 proteins and the same 40
held-out starts at seed 0 (identical `prop_high_mean` and `prop_heldout_*` in the two
contrast JSONs), and both tables end up on the same 39 inits after intersecting the four
cells. Raw alpha is defensible across hosts on its own numbers — the edit is renormalised
to ||h|| (`diffmean_clamp`), and `||v||/mean||h||` is **0.129 at 8M** (3.704/28.75) against
**0.101 at 650M** (27.296/269.66), so alpha=1 is ~13% of ||h|| there and ~10% here. The
residual 27% is the one thing not matched; `--alpha-mode relative` would have fixed it at
the cost of a different alpha grid, hence a different row count, hence §53.3's seed
renumbering and no pairing against the 8M parent at all.

**The 2x2, both hosts, matched alpha, 4000 coherent resamples, gated:**

| cell | 8M efficacy | 8M pLDDT | 650M efficacy | 650M pLDDT |
|---|---|---|---|---|
| random + naive (Huang-style default) | +0.068 | 68.27 | +0.016 | 67.91 |
| random + corrected | +0.200 | 67.41 | +0.111 | **69.98** |
| off_manifold + naive | +0.073 | 68.29 | −0.033 | 68.98 |
| **off_manifold + corrected (GPS-0)** | **+0.225** | 68.05 | **+0.133** | 66.24 |

| paired contrast | 8M pLDDT | 8M pTM | 650M pLDDT | 650M pTM |
|---|---|---|---|---|
| selection, naive arm | +0.08 | −0.023 | +1.01 | −0.014 |
| selection, corrected arm | +0.58 | −0.011 | **−3.69 [−6.67, −0.80]\*** | **−0.037 [−0.075, −0.002]\*** |
| correction, random | −0.82 | +0.001 | +1.98 | +0.016 |
| correction, off_manifold | −0.32 | +0.013 | −2.75 [−5.21, −0.26]\* | −0.008 |
| GPS-0 vs default | −0.21 | −0.008 | −1.69 | −0.021 |

Efficacy: the correction is significant in both rules at both hosts (650M: **+0.095
[+0.022, +0.172]** on random, **+0.163 [+0.072, +0.265]** on off_manifold), and GPS-0 beats
the Huang-style default by **+0.117 [+0.045, +0.188]**. Selection is null on efficacy at
both hosts in both arms, which is §38's asymmetry reproducing.

**So the efficacy half transfers and the foldability half does not — and it does not fail
by going null.** The one contrast that is significant at 650M on **both** metrics is the
selection half *inside the corrected arm*, and it is **negative**: adding the density site
rule to the corrected arm costs 3.69 pLDDT and 0.037 pTM. The best-folding cell at 650M is
`random + corrected` (69.98 mean, 73.1 median), i.e. the correction **without** the
selection. At 8M that same contrast was +0.58 pLDDT / −0.011 pTM, both intervals covering
zero. GPS-0's two halves are roughly independent at 8M and **anti-cooperate at 650M**:
selection is +1.01 pLDDT in the naive arm and −3.69 in the corrected one.

**Under §41's criterion, GPS-0 fails at 650M.** It moves property and is negative-to-null
on foldability, which is the one-axis verdict §41 was written to reject.

Four things not to overread:
- **This is one cell at matched ALPHA.** §38.4's +6.7 pLDDT is a matched-EFFICACY reading
  over the 9-cell budget grid, which one cell cannot build (`adhoc_gps0_transfer.py`'s
  docstring says so). At the same single cell the 8M selection margin is already *not*
  significant (+0.58 [−3.37, +5.05]), so what 650M adds is a **sign flip to significance**,
  not the first failure. This does not refute §38.4; it refutes the transfer.
- **The correction's own foldability effect at 650M is pLDDT-only**: −2.75 pLDDT\* inside
  off_manifold against −0.008 pTM. §51's warning applies unchanged — do not build on it.
  The one cell to build on is the selection contrast, where the two metrics agree in sign
  and both exclude zero.
- **Not a junk artefact.** The degeneracy gate removes **3/120 rows (2.5%) in every one of
  the eight cells** at both hosts, matching §13 finding 6's calibration (2.9% of our
  output, 3.8% of real proteins), and the medians move with the means (650M corrected arm:
  69.0 off_manifold vs 73.1 random), so the 3.69 is not a tail.
- **Coverage is gravy only, n=39 inits, one (R, T).** Identical to GPS-0's own coverage at
  8M, so the comparison is fair, but §46.1's charge and instability items are still open at
  both scales.

Incidental and worth keeping: with the same 32-edit budget, `off_manifold` spends it on
**20.0 unique positions (15.2% coverage)** against random's **28.6 (21.5%)**. The rule
re-selects the positions the prior still scores badly, which is the with-replacement
behaviour Algorithm 1 implies and a direct check that the selector is doing something at
650M. Efficacy is also uniformly smaller at 650M than at 8M in every cell — the default
arm gains +0.016 against +0.068 — which is unexplained and not something this cell was
built to answer.

---

## §57 The cell that decides whether GPS-0 is a method: matched efficacy at 650M (2026-11-16, NOT RUN)

Written while planning the ICML extension (`docs/icml_extension_plan.md`), before any of
it runs, so the question is on record with its preregistered readings.

**The problem.** §38.4 reports GPS-0's positive at **matched efficacy** (+6.7 pLDDT at r10,
53.4 → 62.9 pLDDT at r30). §56 reports its failure at 650M from **one cell at matched α**.
Those are different comparisons, and the difference is not cosmetic: E edits is a smaller
perturbation, so a fixed-α comparison systematically favours whichever arm perturbs less.
§56 already says this about itself — "one cell at matched alpha, so it refutes the
transfer, not §38.4's matched-efficacy reading" — and the matched-efficacy cell at 650M has
still never been run.

**Why it decides the paper, not just a number.** A method that loses foldability on the
larger host cannot be presented as a method; a reviewer with ESM-2-650M would run it and
lose 3.69 pLDDT. So the framing of the whole editing half hangs on this cell:

- **survives** → GPS-0 is the method (two levers from one prior), with the α-matched cell
  as a stated caveat;
- **does not** → the method is the **correction alone**, which does transfer at 650M
  (+0.095/+0.163 efficacy, §56), and the density selection is reported as a host-dependent
  finding with the fifteen-selector map (§42–§49, §55) behind it;
- either way, nothing is quotable as "GPS-0 transfers" or "GPS-0 does not transfer" until
  it exists. Both sentences are currently unestablished.

**A hypothesis for the non-transfer that is cheap and is not host size.** The two hosts are
hooked at different *relative* depths — layer 4 of 6 (0.67) at 8M against layer 18 of 33
(0.55) at 650M — because the layers were chosen for having a released InterPLM SAE
(paper §3.1), not for comparable depth. If density-based site selection depends on relative
depth rather than parameter count, the failure is a result instead of an excuse. Testable
against the depth material already on disk before spending a steering campaign on it.

**Also recorded here because it is a paper-vs-repo contradiction, not a new measurement.**
The workshop paper §4.3 states that after re-embedding "the corrected arm is no more
on-manifold than the naive one". §19.3 measures the opposite: −0.042 diffusion loss,
p=6.0e-35, significant at all seven α, attenuated to ~5% of the activation-space gap. The
paper asserts a negative its own data refutes, and the sentence has to become the
attenuated positive. The §19.3 ban on *absolute* diffusion loss as a quality metric is
unaffected.

### §57.1 AMENDMENT — §57's header says NOT RUN and that is now wrong (logged 2026-12-02)

§57 was written 2026-11-16 and its title still reads "NOT RUN". **Both halves of the
matched-efficacy question at 650M were measured within the following week**, and the entry
was never amended, so a later reader (and a monthly summary written off it) repeated "never
run" for a cell that exists. Correcting that here rather than editing §57's text, per the
append-only rule.

**(a) The site rules at matched efficacy, 650M — measured, and it answers §57 against
GPS-0.** `plot_hre_matched_efficacy.py` on the gravy constant-budget diagonal (4×8, 8×4,
16×2 — 32 edits, both rules, both arms, 100M prior), read 2026-11-16, drawn in
`docs/figures/hre_matched_efficacy_650m.png` (2026-11-13) and reported in commit 6323628:

| contrast: `off_manifold` − `random`, corrected arm | raw | +comp (preregistered) |
|---|---|---|
| 8M | +1.78 [−0.37, +4.39] | **+2.49 [+0.23, +4.90]\*** |
| 650M | **−2.49 [−4.45, −0.75]\*** | **−2.47 [−4.38, −0.70]\*** |

pTM agrees at 650M (−0.04 [−0.06, −0.01]). The inversion replicates in the **naive** arm
(8M +1.84\*, 650M −1.93\*), so it is the selection rule and not an interaction with the
correction. **So §57's "does not survive" branch is the one that fired**: at matched
efficacy, not only at matched α, the density selection costs foldability at 650M. §56's
verdict stands on the comparison §56 itself said could not settle it.

**(b) The CORRECTION alone at matched efficacy, 650M — measured, positive, and it is the
one number on this branch where the correction's foldability half transfers.**
`chain_me650_randomgrid.sh` completed the six missing `random` cells at 650M on 2026-11-23
(all nine 240/240 folded, log `chain_logs/me650_rnd_20261123_175815.log`), because the
three-cell diagonal cannot detect this contrast even at 8M. Corrected − naive, OLS of the
metric on efficacy plus an arm dummy, paired per resample:

| grid | pLDDT raw | pLDDT +comp (preregistered) | pTM +comp |
|---|---|---|---|
| 8M, full 9 cells | +1.59 [+0.13, +3.29]\* | — | +0.02 [+0.01, +0.04]\* |
| 8M, 3-cell diagonal only | −0.48 [−2.15, +1.12] | — | −0.00 [−0.01, +0.01] |
| 650M, 3-cell diagonal | +1.08 [−0.28, +2.59] | — | +0.00 [−0.01, +0.01] |
| **650M, full 9 cells** | **+1.46 [+0.14, +2.93]\*** | **+4.07 [+2.69, +5.51]\*** | **+0.04 [+0.02, +0.06]\*** |

The diagonal's null at 650M was an **underpowered instrument**, not a refutation: the
estimator needs cells spanning a range of efficacy and three points at a fixed 32-edit
budget do not supply it — demonstrated at 8M, where the full grid finds the effect on both
metrics and the diagonal does not.

**This qualifies a sentence repeated across §56, §60.2 and §60.3**: "the foldability half
never transfers positively at 650M" is true of the **selection** half and false of the
**correction** half. Quote the two separately, as §60.3 already demands for the three
contrasts.

Four caveats that travel with (b):
- **100M prior.** The nine-cell grid exists only there (§60.3's amendment), and §60.2 shows
  the prior changes whether a 650M contrast is significant. Not measured at the 1B prior.
- **The preregistered estimator is `+comp`, and it is 2.8× the raw one.** Composition
  distance enters as a covariate; the two differ enough that the choice must be stated
  every time, and raw is the conservative one.
- **The frontier estimator is silent**, not supporting: only the 0.25 target is reachable
  (216/1000 resamples) and it returns −0.15 [−4.41, +15.08]. The OLS is doing the work.
- **Single seed per cell** (§61/§62), on a grid whose cells nest by budget.

**What is still genuinely open after this**: the same two contrasts at the **1B prior**;
charge and instability (`chain_me650_chargeinst.sh` is written and has **never been
launched** — there is no `me650_ci_*.log`); and seed replicates for `off_manifold`, which
`chain_seedcheck.sh` did not cover (the `_s1`/`_s2` cells carry rule `random` only, §62).

## §58 Cross-flow conditioning instead of steer+correct, isolated at one round (2026-11-20, DESIGNED, one gate queued)

The checkpoint is `bsc070459`'s `uniref50_100m_4096_b12_crossfm/checkpoints/crossfm_final_num_epochs_1.pt`
— an MMDiT cross-flow on the same host as our 8M steering (ESM-2-8M, layer 4, d=320),
conditioned on up to 16 tokens from an **880-entry Swiss-Prot concept vocabulary**
(`.../pool/concepts/selected_min100/concepts.tsv`; token 879 = MASK, and all-mask was 69%
of training rows). Idea under test: replace "push by `α·v`, then repair with `glp_correct`"
with **generating the activation conditioned on the concept**, so there is nothing
off-manifold to repair.

**The vocabulary has no hydrophobicity concept, but it has a measured hydropathy axis.**
Mean Kyte-Doolittle of the residues each column actually labels, over a 2.4M-residue slice
of the training pool (first 40k proteins in label-matrix row order; corpus mean **−0.291**):

| col | concept | residues in slice | mean KD | vs corpus |
|---|---|---|---|---|
| 1 | Transmembrane_Helical | 147,332 | +2.10 | **+2.39** |
| 18 | Signal peptide | 78,192 | +1.64 | +1.94 |
| 0 | Helix | 35,019 | −0.04 | +0.25 |
| 14 | Compositional bias_Polar | 9,035 | −1.11 | −0.82 |
| 26 | Compositional bias_Basic | 23,903 | −1.83 | −1.54 |
| 12 | Comp. bias_Basic and acidic | 18,121 | −1.84 | −1.55 |
| 27 | Compositional bias_Acidic | 2,515 | −2.35 | **−2.06** |

`Region_Hydrophobic` (col 403) is named right and unusable: 155 residues in the slice, 313
instances corpus-wide. So the poles are **col 1 (hydrophobic) vs col 27 or 12
(hydrophilic)**, span ~4.4 KD units, and **col 0 `Helix` is the null token** — a structural
concept sitting at corpus mean. If `Helix` moves GRAVY as much as `Transmembrane_Helical`,
the readout is not hydrophobicity. Script: `scratchpad/kd_by_concept.py` (reproduce by
re-running; `index.tsv` is **not** offset-ordered, sort it first).

**CORRECTION (same day, from the first failed run): the checkpoint already HAS a trained
continuous conditioning path, so the guidance-weight recommendation below is superseded.**
Job 49270027 died in 33 s on `load_state_dict(strict=True)` with unexpected keys
`text_simplex_embedder.{weight,bias}`. That is not a corrupt checkpoint: it is a
**Dirichlet flow-matching text path** present in the newer code snapshot
`/gpfs/projects/bsc70/pipelines/glp-prot/d3a88014` (`mmdit.py:699-703`, used at `:863-868`)
and absent from `aa176034`, which is `submit_eval_crossfm.sh`'s default `CROSSFM_CODE`.
`text_simplex_embedder` is `nn.Linear(880 -> 64)` beside the discrete
`nn.Embedding(880, 64)`, and `forward` branches on `text_tokens.is_floating_point()`:
integer `(B, S)` ids take the lookup table, **float `(B, S, 880)` takes the simplex
projection**. So a mixture such as `0.7 * Transmembrane_Helical + 0.3 * Acidic` is an
input the model was trained to accept, not an off-distribution interpolation of embedding
rows — which is exactly the continuous dial, obtained without CFG and without a fine-tune.
**Two things to check before reading any number off it:** the path was trained on *noised*
simplex points `x_t` along a Dirichlet flow, so a clean mixture is that flow's `t -> 1`
endpoint and the text time matters (the discrete path's annotation time is hardcoded
`T_ANN = 0.5` in `eval_crossfm.py`); and the text head emits a **simplex velocity, not
logits**, when the input is float (`:915-917`), so anything reading the annotation branch
has to switch with it. **Gotcha worth keeping:** point `CROSSFM_CODE` at `d3a88014` for
this checkpoint, or the strict load fails.

**The continuous knob is the guidance weight, not an interpolated token.** `text_embedder`
is a plain `nn.Embedding(880, 64)` (`mmdit.py:698`, applied at `:856`), so a 64-d convex
combination is well-typed but lives where training never visited — the table was only ever
seen at 880 integer points. Use instead
`v = v(z,t | mask) + w·[v(z,t | c_hydro) − v(z,t | c_philic)]`, `w` swept through zero:
both endpoints are trained conditioning points. `forward()` already returns velocity for
given tokens, so this is a sampler change, not new model code. All-mask is a legitimate
base but means "nothing annotated here", **not** unconditional — say so when quoting.
A genuine real-valued dial would need a new conditioning channel (the run config's
`unisteer` block, `cond_dim: 64`, `cond_dropout: 0.1`, looks like scaffolding) and a
fine-tune; not worth paying before the gate below.

**Gate, queued (`hydro_isolated`, `--stages detect gen --max-concepts 40`).** `detect` is
a diffusion classifier over the same conditioning path: if `score_c` cannot detect
`Transmembrane_Helical`, conditioning cannot steer it and nothing downstream is
interpretable. `gen` is then the isolated measurement **already implemented** — in
activation space, no decoder: `auc_gen_c_vs_gen_mask` (property axis),
`fd_gen_vs_test`/`fd_gen_vs_pool` against `fd_mask_vs_test` (quality axis), real pos-vs-neg
as the ceiling, and `gen_convergence.json` at 50/200/1000 steps because FD without its step
count is sampler error (§CLAUDE.md). The 40-concept cap keeps all seven columns above.

**Then the isolated steering experiment: ONE round.** Rationale is measured — the decoding
loop's fixed point is reached by round 10 (§30 incidental: random control pTM 0.444 → 0.265
→ 0.267 at r1/r10/r30), so at r1 the Gibbs collapse has not happened and what is measured
is the **edit's** own foldability cost rather than the loop's. Three arms, same starts, same
decoder, **matched efficacy not matched alpha** (one round of T edits is a small
perturbation): `naive` (`α·v` only, the Huang-style default), `corrected`
(`α·v + glp_correct`, GPS-0's efficacy half), `crossflow` (conditional generation, `w`
sweep). The operator plugs into the existing `correct_fn` hook (`run_steering.py:2982`,
`:3065`, `:3123`, `:3386`). No r1 arms exist on disk, so both references must be run too.

**Two things not to get wrong when this is read.**
- **r1 is the cell where GPS-0 is weakest.** §29 measured the density-selection half at r1
  and it **reverses** (−0.18 pLDDT at r1 vs +8.47 at r30). A crossflow win at r1 therefore
  says nothing about r30, and vice versa. Quote the round count with every number.
- **Conditioning on `Transmembrane_Helical` is not "hydrophobicity".** The token carries
  membrane topology and Leu/Ile/Val composition together, so the readout is the steered ×
  measured matrix (`analyze_property_specificity.py`'s logic) over GRAVY, charge and
  instability, read against the natural correlation panel — plus the degeneracy gate, and
  effects **gated and ungated** (§13 finding 6).
- Expectation worth recording before the numbers: this attacks the **efficacy** axis and
  the per-edit cost. It does **not** touch §13 finding 5 (the start-independent fixed
  point), which is a property of the decoding loop, so it cannot by itself fix the
  naturalness claim; that is GPS-D's job (§44).

### §58.1 The gate FAILS as measured — but read the two attribution caveats first (2026-11-20)

Job 49270768, 7.3 min, `--stages detect gen --max-concepts 40`, `CROSSFM_CODE=d3a88014`,
output `$GLP_RUNS_ROOT/crossfm_eval/hydro_isolated/metrics/`. Strict load OK, 8,224,048
params.

**`detect` — the conditioning path carries no concept signal.** Over 40 concepts, the
diffusion-classifier AUC is **0.534** at the selected t (95% CI 0.496–0.572) and **0.452**
at mean t, while a **linear probe on the identical residues gets 0.957**. The crossfm beats
the probe on **0 of 40** concepts (Wilcoxon p=1.8e-12). The annotation head is also null
(`text_auc_test` 0.509), which the §-header of `eval_crossfm.py` already predicted for a
branch trained on clean tokens against `g - x0`.

**`gen` — conditioning does not move the probe, and the samples are far off-manifold.**
`auc_gen_c_vs_gen_mask` averages **0.420** over 21 concepts and clears 0.5 for only 6, with
the probe ceiling (real pos vs real neg) at 0.948. The hydropathy axis specifically:
`Transmembrane_Helical` **0.480**, `Compositional bias_Basic` 0.508, `Acidic` 0.459,
`Signal peptide` 0.381, `Helix` 0.343. On many concepts `p_gen_c` is 0.000 where real
positives score 0.97, i.e. generated activations are not recognised as the concept at all.
Frechet, in standardized space, **200 steps**: `fd_gen_vs_test` **1731** and
`fd_mask_vs_test` **1599** against `fd_pool_vs_test` (real vs real) **39.6** — about 44x
worse. **This is not sampler error**: on the convergence grid FD is flat (Helix 1699 /
1691 / 1689 at 50 / 200 / 1000 steps), which is what the project's
"quote FD with its step count" rule exists to catch.

Space and time conventions were checked and are consistent: reals are standardized
(`eval_crossfm.py:146`), sampling starts from `randn` in that same space, and
`z_t = (1-t) z0 + t eps` with target `eps - z0` and integration t=1 -> 0 matches
`glp_plm/diffusion/flow_matching.py`.

**Two caveats, both live, and neither is resolved — do not yet write "the cross-flow cannot
do this".**
1. **Only the DISCRETE path was exercised.** `sample()` passes integer token ids, so
   everything above went through `nn.Embedding`, not the `text_simplex_embedder` this
   checkpoint also carries (§58 correction). If training moved to the Dirichlet-FM simplex
   formulation, the discrete table may be stale in this checkpoint and every conditioning
   number above measures the wrong input door. Cheap discriminator: feed a **one-hot float
   simplex** `(B, 16, 880)` and re-run `detect`. Until that is done, `detect`'s 0.53 is
   evidence about the harness-model pairing, not about the model.
2. **The `loss` stage was skipped, which was my error.** It is the designed check that this
   harness reproduces the training log (`run_summary.md` final_loss **1.0333**), and it is
   the cheapest stage. Queued as **job 49271213** (`--stages loss`). If the pool's
   true-token loss does not come back near 1.03, the detect/gen numbers above are measuring
   a broken pairing and must be discarded, not quoted.
3. Smaller, but note it: `TIME_SHIFT_ALPHA = 3.0` is defined in `eval_crossfm.py` and
   **never applied** in `forward`/`sample`, while the run config sets
   `sampler.time_shift_alpha: 3`. Training warped the t distribution; this sampler
   integrates uniform t.

**Consequence for the plan: the r1 steering experiment is ON HOLD.** Building the
`correct_fn` cross-flow operator is not worth it against a checkpoint whose conditioning
reads 0.5 and whose unconditional samples sit 44x further from real activations than real
activations sit from each other. Resolve caveats 1 and 2 first; they are one short job and
one small patch, and they decide whether this is a dead checkpoint or a wrong harness.

### §58.2 The `loss` stage came back 6.6x high — §58.1's verdict is DISCARDED by its own rule (logged 2026-11-23)

Job 49271213 finished 2026-11-20 14:48:02, **four minutes after** commit e998306 wrote
§58.1. The result sat unread on disk until now;
`$GLP_RUNS_ROOT/crossfm_eval/hydro_isolated/metrics/loss.json`.

**The check fails.** §58.1 caveat 2 preregistered it: "if the pool's true-token loss does
not come back near 1.03, the detect/gen numbers above are measuring a broken pairing and
must be discarded, not quoted." Pool true-token loss is **6.880**; the training log's last
step is **1.0333** (`loss1` 1.0320, the activation-flow term; verified in
`/gpfs/projects/bsc70/bsc070459/.../uniref50_100m_4096_b12_crossfm/metrics/train.jsonl`).
That is 6.6x, on the same objective with the time shift applied (`stage_loss` warps t with
`TIME_SHIFT_ALPHA`, unlike `forward`/`sample` — §58.1 caveat 3). **So §58.1's 0.53 detect
AUC, its 0.420 gen AUC and its 44x FD are not quotable as facts about the checkpoint.**

**And the conditioning works, which §58.1 concluded it did not.** On annotated residues the
true tokens beat MASK by **−0.138** and beat shuffled tokens by **−0.052** (test split,
both CIs exclude zero), with the expected monotone shape in t — −0.393 / −0.387 / −0.342 /
−0.123 / +0.031 across t bins 0–0.2 … 0.8–1.0, i.e. the annotation helps most where the
activation is noisiest and vanishes at t→1. Unannotated rows show no true-vs-mask gap
(−0.000 pool), exactly as they should, since there the two inputs are the same thing. A
model whose conditioning path carried no signal could not produce any of that.

**Reading: wrong harness, not a dead checkpoint** — the opposite of §58.1's conclusion. The
loss stage and the detect/gen stages disagree about the same model, and the loss stage is
the one anchored to an external number. Something in the detect/gen path (space, time
convention, or the discrete-vs-simplex door of §58's correction) is wrong in a way that
`stage_loss` avoids; note `stage_loss` is also the only stage that applies the time shift.
Caveat 1 of §58.1 (only the discrete embedding door was exercised) is still open and is now
the leading suspect for detect/gen specifically.

**Minor, recorded so it is not mistaken for a bug later:** `true_minus_mask_annotated`
(−0.138) sits outside its own `_ci95` (−0.154, −0.143) because the point estimate is the
pooled residue mean while `boot_ci` resamples **per-protein** means; unequal protein sizes
make the two estimands differ. Compare like with like before quoting either.

**Status: the r1 steering experiment stays on hold, but for a different reason** — not
"the checkpoint is dead" (withdrawn) but "the evaluation harness is not yet trusted".
Next step is unchanged and now better motivated: the one-hot float simplex discriminator
of §58.1 caveat 1, plus checking the detect/gen path's t convention against `stage_loss`'s.

## §59 PREREGISTRATION — targeted correction: WHERE to repair, at both hosts (2026-11-25, written before any cell runs)

**A new axis, not a sixteenth selector.** Every rule in §44 chooses where to *edit*. This
chooses where to *repair*. Today the correction is all-or-nothing: `masked_gibbs_generate`
computes `corrected = correct_fn(clamped)` and overrides all T masked positions with it
(`run_steering.py`, the override block). §59 ranks the T positions by the prior's score of
the **steered** state and corrects only `n_correct` of them; the rest keep `clamped` —
steered but never corrected.

**Why this axis is the one worth spending on.** The correction is the component that DOES
transfer: on the `_a7` grid its efficacy half is alpha-monotone and significant at α≥3 at
both hosts and at every prior budget (8M +0.19, 650M +0.17 at α=5). It also carries a fixed
toll — the α=0 drift (+1.15 ΔGRAVY, Leu +5.9pp, §13 finding 1) and ~8 pLDDT at 5
rounds (§19.2). Applying it only where it is needed is the direct attempt to keep the half
that works and drop the toll. The site axis, by contrast, is saturated (§42.1, §45, §49)
and its one winner is host-specific (§56, and the `_a7` grid: +3.5/+5.3 pLDDT at 8M,
−3.3/−4.4 at 650M).

**This is not GPS-L.** §55.4 discarded ranking by ΔL = L(steer(h)) − L(h), the *price* of
an edit, used to choose where to MASK. This ranks L(steer(h)), *where the state ended up*,
used to choose where to CORRECT. Different statistic, different use; §55.4's verdict does
not carry over. It is also not `--mask-selection off_manifold`, which ranks L(h), the
state BEFORE steering. `tests/test_targeted_correction.py::test_ranks_the_steered_state_not_the_original`
pins that distinction.

### 59.1 Design

`--correct-selection {all,off_manifold,on_manifold,random} --n-correct m`, Gibbs only
(refused at parse time under `--decoder beam`, which applies the correction inside the PLL
matrix instead). At the R8×T4 cell T=4, so the sweep is m ∈ {1,2,3} with m=4 the identity.

- **`off_manifold`** — repair the m positions whose steered activation the prior scores as
  least protein-like. The hypothesis: repair what steering broke.
- **`on_manifold`** — the mirror, run because §28 and §55.3 both established that a
  one-sided rule cannot separate "this end helps" from "this axis orders anything at all".
  Both ends are run at both hosts.
- **`random`** — the **mandatory dose control**. Correcting fewer positions is itself an
  intervention, so targeted-vs-all conflates *where* with *how much*. Only
  targeted-vs-random **at matched m** isolates the prior's aim. It draws from the loop's
  own `generator`, so both arms stay on one RNG stream.

**The identity is a regression test, not a formality.** m ≥ T reproduces every pre-§59 run
bit for bit (`test_identity_when_correcting_all`). §43's identity smoke (GPS-2's m=1.0)
caught a real bug; this one is the same discipline. `correct_selection`/`n_correct` go into
`summary.json`, because a cell whose correction was partial is otherwise indistinguishable
afterwards from one that corrected everything — and that difference IS the result.

### 59.2 The prediction, written down so it can be wrong

The correction is approximately dose-dependent, so **m<T will cost efficacy** — that is
expected and is not the result. The result is the *shape*: whether the toll (composition
drift, pLDDT) falls FASTER than the efficacy as m drops, and whether targeted-m beats
random-m at matched dose. A targeted rule that merely tracks the dose curve is a discard.

Sign prediction: `off_manifold` is the live one. `on_manifold` is expected null or
negative — repairing what is already typical should be close to not correcting at all,
which makes it a useful second reading of the dose curve rather than a real candidate.

### 59.3 Kill condition, fixed now

A rule **transfers** iff, against `random` at matched m, it improves pLDDT at **p<0.01 at
BOTH hosts with the same sign** (§29's threshold), without a significant loss of
steering-attributable efficacy at that m. Winning at one host only is a discard written as
"host-specific", the same verdict `off_manifold` already carries on the site axis. Tracking
the m-dose chord between `all` and no-correction is a discard (§43's standard).

**Report every time, not optionally:** effects **gated and ungated** with each arm's
degenerate rate (§13 finding 6), and the α=0 drift per m — the toll this experiment exists
to reduce is measured AT α=0, where there is no steering to attribute anything to.

### 59.4 MEASURED — the aim is null, and the dose is all-or-nothing (2026-11-26)

Five cells, 650M + the 1B-activation GLP, proportional r10 × 10% (T≈13 at the gravy
held-out median L=134), gravy, n20 × 2 directions, α ∈ {0,1,5}, with replacement.
Chain `chain_logs/s59_20261125_164910.log`, finished 2026-11-25 21:16. Numbers from
`scripts/analyze_targeted_correction.py`; figure `docs/figures/targeted_correction_650m1b.png`.

**One cell is short.** `_con3` (the `on_manifold` mirror) has 206/240 rows — its
generation job timed out at 1h30 and the chain continued. The α=5 **down** direction is
missing, so every α=5 mirror number below is **up-only, n=20**. α=0 and α=1 are complete.
Everything else is 240/240 folded.

**The verdict: DISCARD, by §59.3's own rule.** Targeted-vs-random at matched m=3,
corrected arm, paired on inits, gated:

| contrast | α | ΔpLDDT | ΔpTM | Δefficacy |
|---|---|---|---|---|
| `off_manifold` − `random` (PRIMARY) | 5 | −0.77 [−4.48, +2.98] p=0.81 | +0.005 p=0.86 | −0.074 p=0.30 |
| `off_manifold` − `random` (PRIMARY) | 1 | −0.80 [−4.13, +2.51] p=0.34 | +0.003 p=0.67 | +0.036 p=0.88 |
| `on_manifold` − `random` (mirror) | 5 | −1.79 p=0.65 (n=20) | −0.013 p=0.50 | +0.100 p=0.47 |
| `on_manifold` − `random` (mirror) | 1 | −0.56 p=0.32 | −0.001 p=0.65 | +0.051 p=0.57 |
| `off_manifold` − `on_manifold` | 5 | −0.07 p=0.99 (n=20) | +0.009 p=0.93 | −0.023 p=0.62 |

§59.3 asked for p<0.01 at BOTH hosts; this is p=0.81 at the first. **And by §28's rule the
stronger reading is available**: the two ends do not differ from each other either, so the
axis does not merely fail to help — it **orders nothing**. Ungated agrees throughout (the
primary contrast moves to −0.96, p=0.72); degenerate rates are 2.0–2.5% in all five cells,
so nothing here is a gating artefact. 8M was never run, and running it would not change a
verdict that already fails at one host on its own criterion.

**The real content is the dose curve, and it is NOT the shape §59.2 predicted.** §59.2
wrote down "m<T will cost efficacy — that is expected and is not the result", assuming
roughly proportional dosing. Measured at α=5 (gated, n=39):

| m | efficacy (attributable Δgravy) | pLDDT |
|---|---|---|
| 0 (naive, nothing corrected) | +0.209 | 60.7 |
| 3 of ≈13, `off_manifold` / `on_manifold` / `random` | +0.160 / +0.200 / +0.234 | 61.0 / 60.5 / 61.8 |
| T (all corrected) | **+0.524** | 58.9 |

m=3 − m=T on efficacy is **−0.363 [−0.465, −0.270], p=1.6e-08**; m=3 − m=0 is **−0.048,
p=0.77**. So 23% of the dose buys **0%** of the correction's property effect: a partially
applied correction is, on the efficacy axis, indistinguishable from no correction at all.
**The correction's efficacy half is not dose-linear — it is joint over the masked
positions.** That is the one mechanistic fact this experiment establishes, and it is a
stronger constraint on every "apply the prior more cheaply" design than the null is: you
cannot buy a fraction of it. The foldability side moves the other way but weakly (m=3 −
m=T = +2.10 pLDDT, p=0.21).

`off_manifold`'s chord residual against the m=0 → m=T chord is **+0.03 pLDDT [−4.91,
+4.31]** — on the chord, which is §43's discard independently of the null above. At α=1 the
chord is **undefined**, not null: the two ends do not separate in efficacy there, so the
residual's denominator is noise and the script now refuses to print it rather than report
an unbounded interval that reads as "no effect".

**The power excuse does not apply, and it was checked.** §59 exists to remove the
correction's toll, and at α=5 that toll is only −1.85 pLDDT (p=0.19) at this cell — little
to remove. But at **α=1 the toll is real** (corrected − naive at matched random masking:
**−6.74 pLDDT [−10.44, −2.91], p=0.0011**), and there the aim is *still* null (−0.80,
p=0.34) while the **dose** recovers +2.87 pLDDT. Headroom existed and the targeted rule did
not use it. The α=0 drift is near-absent at this cell in every arm (Δgravy +0.006 naive,
+0.090 all, +0.021…+0.149 at m=3) — nothing like §13 finding 1's +1.15 at 8M/5 rounds, so
the composition toll is a property of that operating point, not of the correction.

**Two incidental readings of this cell, both of which qualify earlier entries.**
- The correction's pLDDT effect is negative at **both** alphas here (−6.74 at α=1, −1.85 at
  α=5), moving toward zero as alpha rises but never crossing. §51's alpha-sign reversal is
  directionally consistent and does not reproduce as a sign change at this cell.
- **GPS-0 at r10 × 10% is efficacy-only.** Over the Huang-style `naive + random` default at
  α=5: efficacy **+0.351 [+0.207, +0.510], p=6.8e-05**, pLDDT **+0.04, p=0.88**, pTM −0.017
  p=0.26. The correction half carries all of it (+0.315, p=4.1e-04); the selection half
  inside the corrected arm is null on both metrics (+1.88 pLDDT p=0.54; −0.028 pTM
  p=0.093). So §56's "the density selection costs 3.69 pLDDT and 0.037 pTM at 650M" does
  **not** reproduce at this cell — it comes out null, not negative. Different cell (r10 ×
  10% vs r8:T4), so this is cell-specificity, not a contradiction; but §56's cost should be
  quoted with its cell attached, exactly as §38.4's gain must be.

### 59.5 The "it only has to be cheap" reading, and why it does not survive either (2026-11-26)

§59.4 reads the cells against §59.3's criterion, which asks the targeted rule to *beat*
`random`. A weaker and fairer criterion was raised afterwards: the rule need not win, it
only has to **not lose much foldability**, because repairing 3 of 13 positions ought to be
cheaper. Both halves of that fail, and the second fails on the code rather than on the
measurement.

**The compute saving does not exist.** `run_steering.py`'s loop computes
`corrected = correct_fn(clamped)` over **all T** positions and only then overwrites m of
them; the `off_manifold`/`on_manifold` rules additionally call `density_fn(clamped)` over
all T to rank them. So m<T discards work already done, and the two targeted arms run the
prior **twice** per round against the full correction's once. Counted from the loop, not
timed: m=3 targeted is *more* expensive than m=T. Making it genuinely cheaper is not a
tuning change — the ranking needs the prior on every candidate, so only the correction
pass could ever be skipped, and it is batched with the ranking pass.

**The foldability half of the criterion is met, but it is met by doing nothing.** Against
the common `naive + random` baseline, paired, α=5, gated:

| method | property gained | pLDDT vs baseline |
|---|---|---|
| §59 m=3 off-manifold | −0.048 (p=0.77) | +0.25 (p=0.90) |
| §59 m=3 on-manifold | ~0 (n=20) | −1.8 (p=0.65) |
| §59 m=3 random | +0.025 | +1.1 |
| corrected, m=T | **+0.315 (p=4.1e-04)** | −1.85 (p=0.19) |
| **GPS-0** | **+0.351 (p=6.8e-05)** | **+0.04 (p=0.88)** |

The three m=3 arms sit **on the origin**: no foldability cost and no property gain. Not
losing foldability is free if the method does not do anything, which is why the gain axis
has to be on the same plot — `docs/figures/targeted_correction_650m1b_efficiency.png`
draws both, with the prior's per-round cost beside it.

**The method that actually meets the relaxed criterion at this cell is GPS-0**: +0.351
property at +0.04 pLDDT, i.e. the full property gain at no measurable foldability cost.
That is a *different* claim from §56's and §38.4's, both of which are matched-alpha
single-cell readings like this one, and it is at two prior passes per round against the
baseline's zero. It does not reinstate GPS-0's foldability half — the selection contrast
inside the corrected arm is still null here (+1.88 pLDDT, p=0.54). What carries GPS-0 to
the origin's right is the correction, as everywhere else on this branch.

## §60 Reading §56 correctly: the budget is the knob, and the GLP is the variable (2026-11-26)

Two questions asked of §56 and §59.4 that the cells on disk already answer. Both are
re-reads of existing runs; no GPU time was spent.

**Everything below, and every number in §56 and §59.4, is at α=5 RAW** — the top of each
run's 0/1/5 grid. `adhoc_property_axis_hre.per_init_prop` hardcodes `alpha == 5.0`. Raw
alpha is in units of 1/‖v‖ and ‖v‖ differs by host (3.704 at 8M, 27.296 at 650M), so α=5
is a ~27% larger perturbation at 8M than at 650M in ‖h‖ units (§56 computes this). Nothing
on this branch is at matched *efficacy*; that is §57 and it has still not run.

### 60.1 Within a matched edit budget, the (R, T) split is null at BOTH hosts

The nine-cell grid exists at 8M and at 650M-100M. Corrected arm, `random` masking, gravy,
gated, paired on inits, 4000 resamples:

| budget | contrast | 8M efficacy | 8M pLDDT | 650M efficacy | 650M pLDDT |
|---|---|---|---|---|---|
| 16 | r8×T2 − r4×T4 | −0.024 p=0.59 | −0.40 p=0.49 | −0.015 p=0.67 | +0.17 p=0.90 |
| 32 | r4×T8 − r8×T4 | −0.006 p=0.80 | −2.32 p=0.37 | +0.031 p=0.52 | −0.55 p=0.62 |
| 32 | r16×T2 − r8×T4 | −0.010 p=0.99 | −1.20 p=0.41 | −0.018 p=0.59 | +1.57 p=0.53 |
| 64 | r8×T8 − r16×T4 | −0.025 p=0.85 | −2.01 p=0.49 | −0.030 p=0.86 | −1.51 p=0.56 |

**Every one is null, on both axes, at both hosts.** So there is no "best parametrisation"
to find: the nine cells collapse onto one curve per host, ordered by the **total edit
budget R×T**, and R and T matter only through their product. The trade-off is monotone
along that curve at both hosts (8M: 73.2 pLDDT at 8 edits → 54.6 at 128; 650M: 72.2 →
61.0). `docs/figures/budget_tradeoff_hosts.png`, from
`scripts/plots/plot_budget_tradeoff_hosts.py`, draws it; cells sharing a budget are drawn with
one marker shape so the collapse is visible.

This retires the idea that a cleverer (R, T) is an available lever — §13.7's "two
defensible operating points" differ in budget *and* temperature, and it is the budget doing
the work here. It does **not** say the two host curves can be compared vertically: at α=5
raw the perturbations differ by ~27%, so the offset between the orange and purple curves is
not a clean host effect.

### 60.2 §56's one significant penalty does not reproduce with the 1B GLP, in §56's own cell

§56 is the entry that says GPS-0 fails at 650M, and the contrast carrying that verdict is
the selection half inside the corrected arm: −3.69 pLDDT [−6.67, −0.80]. The identical
cell exists with the **1B-activation** GLP (`..._r8_t4_n20_650m1b`), same flags, same
starts:

| 650M cell | GLP | GPS-0 vs default: efficacy | GPS-0 vs default: pLDDT | selection half (corrected arm) |
|---|---|---|---|---|
| r8×T4 (§56) | 100M | +0.117 [+0.045, +0.188]\* | −1.69 [−4.62, +1.25] | **−3.69 [−6.67, −0.80]\*** |
| r8×T4 | **1B** | +0.104 [+0.025, +0.181]\* | +0.155 [−2.88, +3.66] | −2.51 [−5.46, +0.21] |
| r10×10% (§59.4) | 1B | +0.351 [+0.207, +0.510]\* | +0.04 [−4.99, +5.09] | +1.88 p=0.54 |

At identical geometry, changing only the prior, §56's one starred contrast loses
significance. **Quote §56's −3.69 with its GLP attached, not just its cell.**

Three things this does not license:
- **The change is not itself tested.** −3.69 and −2.51 overlap heavily; what is established
  is that the significant result does not reproduce, not that the 1B GLP repairs it.
- **The efficacy half is unchanged** by the swap (+0.117 → +0.104), as it is across all
  three 650M cells. §59.4's +0.351 is a bigger *budget* (~134 edits vs 32), not a better
  method — which is exactly why matched-efficacy (§57) is the cell that decides anything.
- **The foldability half still never transfers positively.** At 650M it is negative,
  null, and null across the three cells. Nothing here reinstates it.

### 60.3 The GPS claim stated properly — move the CURVE — and it reverses between hosts

GPS's claim is not a better point on the trade-off curve; it is **more property gain for
less foldability lost than a random method**, i.e. a curve sitting above `random`'s.
§60.1 makes that well-posed: the nine `random` cells collapse onto one curve per host
ordered by R×T, so "above the curve" is drawable. `scripts/plots/plot_curve_shift_hosts.py`,
figure `docs/figures/curve_shift_hosts.png`.

The primary reading is **budget-matched and fits no curve** — `off_manifold` against
`random` at the same R×T, paired on the 39 shared inits, corrected arm, α=5 raw, gated.
**Efficacy is null in every cell at both hosts** (|Δ| ≤ 0.089, every p ≥ 0.14), so the
pLDDT column *is* the curve shift rather than a slide along it:

| budget | cell | 8M ΔpLDDT | 650M ΔpLDDT |
|---|---|---|---|
| 8 | r4×T2 | −0.55 p=0.82 | — |
| 16 | r4×T4 | +1.20 p=0.37 | — |
| 16 | r8×T2 | +1.28 p=0.14 | — |
| 32 | r4×T8 | +0.13 p=0.46 | **−2.97 [−5.97, −0.23] p=0.033** |
| 32 | r8×T4 | +0.64 p=0.68 | **−3.74 [−6.75, −0.71] p=0.029** |
| 32 | r16×T2 | +2.21 p=0.09 | **−4.52 [−7.40, −1.74] p=0.0098** |
| 64 | r8×T8 | +6.28 [+0.57, +12.05] p=0.056 | — |
| 64 | r16×T4 | +2.65 p=0.41 | — |
| 128 | r16×T8 | +4.13 p=0.11 | — |

**At 8M the rule moves the curve the right way; at 650M it moves it the wrong way.** 8M is
positive in 8 of 9 cells (mean +2.0) but no single cell is clean — the cells share inits
and nest by budget, so this is not nine independent tests, and the one cell whose
bootstrap CI excludes zero has Wilcoxon p=0.056. 650M is negative in all three cells it
has, each individually significant, at matched efficacy. The fitted-curve residual agrees
(650M: −3.62, −3.52, −2.89, all excluding zero) and is the weaker reading because it
assumes linearity.

**AMENDED THE SAME DAY — the 650M panel is the 100M-GLP host, which §60.2 names as the
variable.** The nine-cell grid exists only with the 100M-activation GLP, so every 650M
number in the table above carries that prior. §60.2, written two commits earlier, shows
that the SAME contrast in the SAME cell loses significance with the 1B GLP (r8×T4
selection, corrected arm: −3.69 [−6.67, −0.80]\* at 100M against −2.51 [−5.46, +0.21] at
1B), and is +1.88 (p=0.54) at the 1B GLP's other cell. So the row to read is "at 32 edits
with the 100M GLP the rule is negative", not "at 650M the rule is negative". The curve
shift has never been measured at 650M with the prior the rest of this branch now uses.

**Do not state the three contrasts as one.** GPS-0 vs the Huang-style default is the SUM
of a correction half and a selection half, and at 650M/100M they have opposite signs:
correction (random masking) +1.98 pLDDT n.s., selection (corrected arm) −3.69\*, net
−1.69 n.s. Quoting the net as "no foldability cost" hides a significant penalty cancelled
by a positive term; quoting the selection half as "GPS-0 at 650M" overstates it. Every
claim must name which of the three it is. This conflation was made in session and cost a
round of confusion.

**The one caveat that could still rescue the claim, and the experiment it names.** At 8M
the shift GROWS with budget: +0.13…+2.21 at 32 edits against +6.28/+2.65 at 64 and +4.13
at 128. 650M has `off_manifold` cells at **32 edits only** — exactly the budget where 8M's
own effect is weakest and indistinguishable from zero. So the cross-host contrast as it
stands compares 650M's weakest-possible cell against 8M's weakest cell, and the honest
reading is: *at 32 edits the rule is null at 8M and negative at 650M.* A fair test of the
reversal needs **`off_manifold` at r16×T4 and r16×T8 on 650M**, which do not exist. That is
a cheaper and more decisive run than §57, because it tests the claim in the form GPS is
actually making, and it should be run before any matched-efficacy cell. With the
amendment above, those cells are **`off_manifold` at r16×T4 and r16×T8 on 650M with the
1B GLP** — the high-budget end, at the prior that is now standard.

This supersedes nothing in §38.4 (matched-efficacy over the 8M grid) or §56 (one cell at
matched alpha); it restates both on the axis the claim lives on, and puts a name on the
missing cells.

## §61 Two runs of the SAME cell disagree by 5.4 pLDDT — the foldability axis has a seed-variance component the CIs do not contain (2026-11-26)

Found while adding the 8M/GLP-1B row to `docs/figures/contrast_forest.png`. The 650M/1B
r8×T4 cell exists twice: `..._650m1b` (alphas 0/1/5) and `..._650m1b_a7` (seven alphas).
Their `summary.json` agree on **every** generation field — mask_selection, decoder,
n_rounds=8, t_start=0.7, alpha_mode=raw, alpha_scale, vector_norm, contrast_path,
mask_without_replacement — and both resolve to the same 39 init proteins. The only
intervening commit (b0bcf40) adds `delta_lm_loss.py` and `loss_recovered.py` and **does not
touch the generation loop**. So they are the same experiment on a different RNG stream (the
extra alphas shift it).

**At α=5, gated, per arm:**

| arm | run A (0/1/5) | run B (a7) | Δ |
|---|---|---|---|
| random \| corrected | 70.62 | 68.69 | −1.93 |
| random \| naive | 67.84 | 69.35 | +1.51 |
| off_manifold \| corrected | 68.07 | 64.21 | **−3.86** |
| off_manifold \| naive | 69.62 | 67.43 | −2.19 |

The arms do **not** move together, so the swing does not cancel in a contrast — it
compounds:

| contrast | run A | run B |
|---|---|---|
| selection (corrected arm) | −2.55 [−5.41, +0.32] | **−4.48 [−7.82, −1.55]\*** |
| GPS-0 vs default (net) | +0.24 [−2.86, +3.76] | **−5.14 [−8.35, −2.11]\*** |

**The net swings 5.4 pLDDT between two runs of one configuration, from null to
significant.** Every paired bootstrap on this branch resamples *init proteins within one
run*; it conditions on the generation seed and therefore cannot see this component. The
reported ±3 pLDDT intervals are conditional intervals, not the uncertainty of the number.

**What this does and does not invalidate.**
- **The property axis survives.** Both runs: correction on random +0.110\* and +0.170\*,
  net +0.103\* and +0.123\*; same sign, both significant, overlapping. Every efficacy
  conclusion on this branch rests on an effect larger than this noise.
- **No single-cell foldability conclusion is safe**, including ones I have written. §56's
  −3.69, §60.3's curve shift, §59.4's "+1.88 null", §38.4's +3.1, and §19.2's −0.012 are
  all single-seed point estimates with an unmeasured between-run term of roughly their own
  size. They are not wrong; they are less certain than stated.
- **n=2.** One pair of runs bounds nothing properly. What it establishes is that the
  component is **not negligible**, which is enough to require it be measured.

**Consequence for §60.3 and the matched 1B pair.** The 8M/1B vs 650M/1B contrast (selection
+5.37 [+1.56, +9.83]\* against −4.48 [−7.82, −1.55]\*) is the most striking host reversal on
the branch and it is **exactly the kind of result §61 says to distrust** — both cells are
single seeds. It should be treated as a hypothesis to replicate, not a finding, until the
seed term is measured.

**What to run, and it is cheap.** Three seeds of ONE cell — 650M/1B r8×T4, both rules,
both arms — give the between-run SD directly, and every existing number can then be
reported with a variance component instead of a conditional interval. That is a smaller
job than any cell in §60.3's wish list and it should come first, because it sets the error
bar that decides whether anything else on the foldability axis is interpretable. Until it
exists, quote foldability effects as **directional, single-seed** and lead with the
property axis.

## §62 The a7 gap is seed noise on pLDDT — and one configuration swings 2.9 pLDDT between seeds (2026-12-01)

§61 found one cell on disk twice, agreeing on every generation field and disagreeing by up
to 5.4 pLDDT on a contrast, and estimated the between-run term from that single pair. A
pair is a seed SD only if its members differ by RNG alone, and in both pairs on disk the
plain run came out above the a7 run — chance half the time at n=2, or a between-PROTOCOL
bias, in which case the estimate is not a seed SD at all.

`chain_logs/chain_seedcheck.sh` ran two more seeds of the plain grid at that cell (650M +
1B prior, R8×T4, gravy, rule `random`, both arms, 240 rows each, seeds 1 and 2).
`scripts/analyze_seed_variance.py` reads the four runs. All four have distinct sequence
hashes, so they are four runs and not §64 again.

**At α=5, gated, n=39 shared inits, rule `random`:**

| run | naive pLDDT | corrected pLDDT | correction ΔpLDDT | correction Δproperty |
|---|---|---|---|---|
| plain seed 0 | 67.84 | 70.62 | **+2.79** | +0.110 |
| plain seed 1 | 67.45 | 67.39 | **−0.07** | +0.134 |
| plain seed 2 | 69.30 | 69.73 | **+0.43** | +0.173 |
| a7 (7 alphas) | 69.35 | 68.69 | −0.66 | +0.170 |

**The preregistered read, on the axis §61 raised it about: seed noise.** a7 sits inside the
plain scatter on every pLDDT quantity — prediction-interval p = 0.41 (naive), 0.80
(corrected), **0.43** (the correction contrast), |z| ≤ 1.2. The plain runs do not cluster
with a7 outside them. §61's estimate stands as a seed term and does not have to be rebuilt
from plain-vs-plain pairs only.

**The number, measured plain-vs-plain:** SD **1.52 pLDDT** on the correction contrast and
**0.032** on its property counterpart, against §61's 2.31 / 0.047 from the plain-vs-a7
pairs. Same order, slightly smaller; on 2 df an SD is itself uncertain by about a factor of
two, so the two estimates are one estimate. **The figures keep 2.31 / 0.047 as the
conservative choice** (`plot_matched_property.SEED_SD_PLDDT`, `plot_c1_property.SEED_SD`);
nothing here licenses shrinking an error bar.

**What is actually alarming is the range, not the SD.** Three runs of ONE configuration —
same flags, same 39 starting proteins, RNG the only difference — put the correction's
foldability effect at **−0.07, +0.43 and +2.79 pLDDT**. A single-seed cell can land
anywhere in that span, and §38.4's +3.1 pLDDT at r30 sits at the top of it. The 95%
prediction interval for one new run is ±7.6 pLDDT, though that width is dominated by
t(2)=4.30 rather than by the SD — n=3 bounds this term, it does not pin it.

**Two caveats that have to travel with the verdict.**
- **On pTM the answer flips.** The correction's ΔpTM is +0.014 / +0.020 / +0.022 across the
  plain seeds and **−0.006** at a7 — outside, p=0.039. So does the naive arm's property
  gain (+0.021 ± 0.005 vs −0.009, p=0.040). Both are quantities whose three plain draws
  happened to land very close together, which makes anything look far at 2 df, and both are
  near-null quantities where the absolute difference is tiny. Two marginal p-values out of
  six non-independent tests at n=3 is a hint, not a finding — but "the a7 run differs only
  by RNG" is now established **for pLDDT only**, and pTM-based plain-vs-a7 comparisons
  should not lean on it.
- **`off_manifold` was never re-seeded.** The replicates carry rule `random` only, so what
  is measured above is the CORRECTION contrast. §61's selection contrast and its net GPS-0
  contrast — the ones that swung from null to significant — still have no measured
  between-run term. Their SD is assumed equal to this one, which is an assumption.

**Recorded while here:** no cell's `summary.json` contained its `seed`, so a replicate was
distinguishable from a re-run of the same stream only by its leaf name — the §64 gap, one
field over. `run_steering.py` now logs `seed`, `glp_ckpt` and `glp_scaler`, the last two
**resolved**, because §64's failure was precisely a checkpoint that came from a default
while the config came from a flag.

## §63 The scope axis: push EVERYWHERE, repair where the prior says it hurt (2026-11-26)

Every run on this branch before this one steered only the T positions masked that round,
leaving the context the LM head reads unsteered. Huang et al. §3.2 steer every token, and
CLAUDE.md has carried that as the untested deviation since Exp B began.
`--steer-scope all` (`scripts/run_steering.py:1039`) implements it: the push goes to all L
residue positions, and the correction is then aimed with `--correct-selection/--n-correct` at
a subset chosen from the whole protein instead of from the T that happened to be masked.

**Why this is also a better test of §59's repair rule than §59 had.** At R8×T4 that
experiment chose m of T=4, so the targeted rule and its `random` dose control overlapped by
m²/T and §59's own note records that a null there could not be told from insufficient power.
Picking 4 of L≈134 they almost never coincide. m=4=T throughout, which holds the repair
budget identical to the masked-scope reference, so the contrast is 4 residues chosen freely
against 4 forced to be the masked ones — aim, not dose.

Three cells ran (650M + the 1B prior, R8×T4, gravy, α ∈ {0,1,5}, n=20/direction, mask rule
`random`, both arms), `chain_logs/chain_steerscope.sh`:

| leaf (`..._hre_random_gravy_r8_t4_n20…`) | push | repair |
|---|---|---|
| `_coff4_650m1b_off4` | all L | the 4 highest-loss — the method under test |
| `_crnd4_650m1b_rnd4` | all L | 4 at random — the aim control |
| `_650m1b_sall` | all L | everything — Huang-faithful full version |

Under `--steer-scope all` the **naive** arm is itself informative: it steers every residue
with no correction at all, i.e. the faithful Huang baseline this repo had never run.
`_650m1b_a7` supplies the fourth corner (push masked · repair those masked = GPS-base).

**Fold postmortem, and the reason this entry exists before any result.** The chain built its
fold paths from CELLTAG + `GLP_NAME_TAG` and omitted the `--correct-selection` fragment that
`_cell_tag.sh`'s `glp_corr_tag` adds, so the true leaves carry `_coff4` / `_crnd4` while the
chain looked for names without them. Its inventory printed `rows=0` for both and
`submit_fold_many.sh` exited on the first nonexistent path — taking `_sall` with it, which
was at the name the chain predicted. All three generations were correct (240 rows each,
`summary.json` confirming scope/sel/m); they were folded out of band as job 49559280 on
2026-12-01. **No numbers from these cells have been read yet.**

Read against §61: judge the structure axis only on something clearing ~2× the 2.31 pLDDT
between-run SD. The property axis (SD 0.047) is where a real effect shows first.

### §63.1 The push as a PROBE: score all L, repair the worst, revert the rest

§63's `all` moves two things at once. `corrected = clamped.clone()` means the L−m residues
the correction did not pick enter the forward pass **steered but unrepaired**, so that cell
is full-protein steering *with* a targeted repair on top — the background is steered AND the
repair is aimed freely, and a result cannot be attributed to either.

`--steer-scope probe` separates them. The push still goes to all L so the prior can rank all
L, but only three kinds of row survive into the override:

- the **m repaired** rows → steered, then corrected;
- the **T masked** rows → steered, uncorrected unless also repaired;
- **everything else** → its ORIGINAL activation, reverted.

So `probe` and `all` share one candidate pool and one repair rule and differ only in what
the background carries. That difference is the cell. There is no probe analogue of `_sall`:
repairing every residue leaves nothing to revert, which is `all` exactly, and run_steering.py
refuses the combination at parse time rather than writing a duplicate cell under a new name.

**The masked T are exempt from the revert, and that was a decision.** They are the only
positions whose tokens are resampled that round. Reverting them too would leave the push
reaching the decoder through context alone, and a null would then be a statement about there
being no steered site for the LM head to read, not about the repair's aim. Recorded here
because it is the one place the cell deviates from "revert everything unselected". A row that
is both masked and selected keeps the **repair**, not the bare push.

Two cells, same protocol as §63's, `chain_logs/chain_steerscope_probe.sh`: `_poff4`
(repair the 4 highest-loss) and `_prnd4` (repair 4 at random). With §63's three and
`_650m1b_a7` this closes the push × repair square at m=4.

**What is at risk here is the property axis, not the fold.** `probe` strips the steered
background that carries most of §63's push, so the honest prior is that efficacy drops; the
question is how much of it was ever doing work the repair target could not do. Against §61's
SDs the property axis (0.047) is the one that can answer in one cell.

**Identity.** `masked` and `all` consume the same RNG stream and decode the same sequences
before and after the `probe` branch was added (fake-steerer smoke: identical site draws and
identical output at seed 7, r5) — the `probe` code path adds no generator call. The smoke
also pins the override semantics per scope, including the masked-and-selected corner, and it
is what caught that `density_fn` is a **loss** (`run_steering.py:3776` passes
`fm.per_sample_loss`), so `off_manifold` takes the HIGHEST-scoring rows despite the
parameter's name.

## §64 The "8M · prior 1B" dose cells are 500M cells under an 8m1b name (2026-12-01)

Found while adding an 8M/1B panel to `docs/figures/c2_matched_property.png`: the new panel's
numbers came out equal to the 8M/500M panel's to three decimals. They are not similar, they
are **identical** — `sequence` and `diffusion_loss` hash the same in all three budgets:

| cell | md5(sequence) | md5(diffusion_loss) |
|---|---|---|
| `..._r10_f2.5_n20_dose` (500M) vs `..._f2.5_n20_8m1b_dose` | `3cb4e16286` both | `0d0d14d222` both |
| `..._r10_f5_n20_dose` vs `..._f5_n20_8m1b_dose` | `9689616d36` both | `f31851aed5` both |
| `..._r10_f10_n20_dose` vs `..._f10_n20_8m1b_dose` | `53bb90c71a` both | `f0aa755211` both |

**Cause.** `submit_huang_regime.sh` defaults the config and the checkpoint **independently**:

```bash
CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
```

`chain_dose_8m1b.sh` exported the first and not the second, so the run loaded the 1B config
and the **500M** checkpoint. The output directory comes from the config's `output_dir`, so
the cells landed in `runs/esm8m_1b_stream_d24_steer` under the tag `_8m1b_dose` — every
name in the path asserts a prior the run never loaded. Same seed, same starts, same
checkpoint as the 500M family ⇒ byte-identical output, which is what makes the diagnosis
certain rather than probable.

**Scope — only this chain.** `chain_8m1b.sh` and `chain_a7_fix.sh` both pass
`GLP_TRAINED_RUN="$RUNS/esm8m_1b_stream_d24"` explicitly, so the `_8m1b_a7` family (the
alpha-7 grid, the contrast forest, `gps_both_hosts`, the matched-efficacy figure) is
genuine. A sweep of every script that sets `GLP_STEER_CONFIG` finds `chain_dose_8m1b.sh`
as the only one that left `GLP_TRAINED_RUN` unset.

**What it invalidates.** `docs/figures/coverage_frontier.png` (commit c29c6f2) states "Both
hosts on the 1B-activation prior, so the two panels differ in HOST only". Three of its four
8M points are `_8m1b_dose`, so for those the panels differ in host **and** prior — the exact
confound the comment says it removed. The fourth (`_8m1b_a7`) is fine. Nothing else reads
the `_8m1b_dose` cells.

**Fixes, all three in place.**
1. `submit_huang_regime.sh` now **refuses** a half-stated pair: config without checkpoint,
   or checkpoint without config, exits 2 rather than silently pairing one with the other
   family's default. It also checks the checkpoint exists.
2. `chain_dose_8m1b.sh` exports `GLP_TRAINED_RUN` and carries the postmortem in its header.
3. `chain_gps0_dose.sh` regenerates the family under the tag **`_8m1b_prior1b`** — both
   rules, so the figure's baseline and corrected curves come from one correct family — and
   gates on it: `assert_not_500m` hashes the new cell's sequences against the 500M cell and
   aborts the chain if they match. The mislabelled leaves are left on disk untouched; they
   are not deleted here because nothing on this branch deletes a run dir without being asked.

**The general lesson, which is not specific to this flag.** Two defaults that are only
valid as a pair, settable independently, with the leaf name derived from one of them. The
run dir, the config and the figure legend all said 1B; only the checkpoint said otherwise,
and no artefact recorded it — `summary.json` has no `glp_run` or `checkpoint` key. Worth
adding one.

### §63.2 Huang's own site rule, finally on the same grid as everything it is compared with

`docs/figures/alpha7_tradeoff_plane_{plddt,ptm}.png` is the host × prior-budget 2×2 with
every arm swept over α ∈ {0, 0.25, 0.5, 1, 2, 3, 5}. Every arm but one: **`relatedness` —
Huang et al.'s Algorithm 1, the published rule this entire comparison is against — exists
for the 8M/500M family only, and there only as the old untagged 3-alpha cell (0/1/5, 240
rows).** So the baseline appears in one panel of four and on a different alpha grid from
the arms it is beside, which `plot_alpha7_families.py`'s docstring records but cannot fix.

`chain_logs/chain_relatedness_a7.sh` runs it for all four families at the seven alphas,
each invocation copied from `chain_a7_fix.sh` so the new cells are paired per (direction,
init) with the `random` / `off_manifold` cells already in those leaves — same R8×T4, same
contrasts, same held-out starts, both arms, 560 rows. The 8M/500M cell is a NEW leaf
(`..._relatedness_gravy_r8_t4_n20_a7`); the untagged 3-alpha cell stays where it is.

`plot_alpha7_families.py` prefers the tagged cell and falls back to the untagged one, so
each panel switches to the seven-alpha path as its cell lands, with no code change. The
docstring's "exists ONLY for the 8M/500M family right now" note goes stale at that moment.

Launched 2026-12-01 behind the other two chains (acc_debug is one job at a time; it blocks
until both of their logs report ALL DONE rather than contending with them).

## §63.2 The push × repair square, read: the scope helps, the aim does not (2026-12-02)

The `chain_steerscope_v2` cells finished 2026-12-01 23:41 — five cells, 240 rows each, all
folded, all seven sequence hashes distinct (log `chain_logs/scopev2_20261201_201158.log`).
This is their first reading. 650M host + 1B prior, R8×T4, gravy, α=5, n=39 shared inits,
both arms, degenerate rows gated.

| push | repair | naive eff / pLDDT | corrected eff / pLDDT |
|---|---|---|---|
| masked | the masked T (GPS-base) | +0.016 / 67.8 | **+0.126 / 70.6** |
| all L | all L (Huang-faithful) | +0.067 / 66.7 | **+0.228 / 67.5** |
| all L | 4 highest-loss | +0.067 / 66.7 | +0.008 / 69.6 |
| all L | 4 at random | +0.011 / 68.2 | −0.000 / 68.1 |
| probe | 4 highest-loss | +0.017 / 67.6 | −0.020 / 71.6 |
| probe | 4 at random | −0.041 / 71.1 | −0.024 / 70.5 |

**1. The scope is a real effect, and it is the untested deviation finally tested.** Steering
all L and repairing all L beats the masked-scope default by **+0.102 ± 0.030 ΔGRAVY** at a
cost of **−3.12 ± 0.99 pLDDT** and −0.038 ± 0.017 pTM. The naive arms alone — the faithful
Huang baseline this repo had never run — already carry +0.050 ± 0.016 of it. So most of
what full-scope steering buys survives the correction, and it is paid for in structure.
Huang et al. §3.2 were right that the scope matters; CLAUDE.md can stop calling it untested.

**2. The aim is null, in the design that was built to give it its best chance.** §59 could
not separate a targeted repair from its dose control because m of T=4 overlapped by m²/T.
Picking 4 of L≈134 they essentially never coincide, and the contrast is still nothing:
off_manifold − random is **+0.008 ± 0.046 ΔGRAVY / +1.46 ± 1.39 pLDDT** under `all`, and
+0.005 ± 0.044 / +1.07 ± 1.40 under `probe`. Neither axis clears §61's bar. Two independent
scopes, same answer: **the prior ranks residues, and ranking them does not tell you where to
repair.** §28's site-selection result does not extend to repair selection.

**3. Repairing a few residues after pushing all of them destroys the efficacy, it does not
preserve it.** `all/off4` reaches +0.008 against repair-all's +0.228 (**−0.220 ± 0.036**),
and lands *below its own naive arm's* +0.067. This is the §13-finding-1 drift seen from the
other side: a large part of the property gain IS the correction's compositional bias, applied
everywhere. Restrict the correction to 4 residues and you remove the mechanism, not the
side-effect. Any future "cheap correction" proposal has to answer this cell.

**4. An internal noise floor, unplanned and useful.** `all/off4` and `all/rnd4` must have
identical naive arms — the repair rule touches only the corrected arm — and they differ by
0.056 ΔGRAVY (+0.067 vs +0.011). The repair draw consumes the RNG stream, so the two cells
decode different sequences; that is consistent with §61's 0.047 property SD and it is
measured *inside this experiment*. The aim contrast (+0.008) is six times smaller than the
gap between two cells that should agree. Quote the aim as null **with this number attached**,
not as a tight zero.

**What is still open.** One host, one cell, one property, α=5 only; the scope result deserves
the alpha grid and the 8M host before it goes in a paper. `probe` behaves as predicted — it
strips the steered background and the efficacy goes with it (−0.020) — so the background,
not the repaired sites, is what carried §63's push.

## §65 Reference: what Huang et al. actually do, and why their pLDDT is high and ours is not (2026-12-03)

No new measurement — a reading session, written down because the same two questions keep
being re-derived. Source: Huang, Zhu, He, Yao, *Steering Protein Language Models*, ICML 2025
poster (arXiv:2509.07983, `docs/papers/2509.07983v2.pdf`), plus its OpenReview rebuttal,
which is where the pLDDT numbers live — **they are not in the paper**.

### 65.1 The paper is TWO methods, and we conflate them in conversation

Shared by both: steering vector per layer = mean(positive set) − mean(negative set) (Eq. 2
for AE-PLMs, over all tokens; Eq. 3 for AR-PLMs, last token), |P| = |N| = 100, and the edit
is Eq. 1 `h̃_l = h_l + α·v_l` **rescaled to ‖h_l‖**, applied to **all layers except the input
layer and across all tokens** (§3.2, confirmed verbatim in the ApT8 rebuttal W3). α = 1.0.

- **AS — steering for GENERATION (§3.2, §4.1).** Task: lysozyme-like with high
  thermostability or solubility. AR-PLM (ProLLaMA) generates directly. AE-PLM (ESM2-650M,
  ESM3) cannot, so: start from a reference sequence and each iteration **randomly mask 10% of
  the tokens without replacement** and regenerate (§4.1.1). No site rule. Metrics: property
  fitness, diversity, novelty. Starts are **1000 lysozyme-like UniRef50 proteins drawn at
  random** — not a curated set — at pLDDT 74.09, ending at 73.02.
  **The round count for generation is never stated.** §4.1.1 gives only the schedule; the
  ceiling is arithmetic (1/0.10 → 10 rounds exhaust the protein, each position rewritten
  exactly once, which is how Zhang et al. read it, §19.1). Reviewer ApT8 asked for "the
  number of iterations T" and the rebuttal answered for **optimization only** (T=8/K=4
  thermo, T=4/K=2 solubility and GFP). So their generation budget is ~1 rewrite per residue
  in one pass, against our 30 × 10% with replacement ≈ 3 rewrites as a Gibbs chain.
- **ASPO — steering for OPTIMIZATION (§3.3, Algorithm 1, §4.2).** Adds the site rule:
  `relatedness`, Eq. 4 `s_k = cos(h_k^ℓ, v_ℓ)`, mask the **T lowest** (most opposed to the
  target). The layer ℓ is **not arbitrary** — a linear classifier P vs N is trained per layer
  and the highest validation accuracy picks ℓ (this is only for the *score*; the steering is
  still all layers). R rounds, re-scoring every round. **R=8, T=4** for thermostability;
  **R=4, T=2** for solubility and GFP. Baselines AdaLead, PEX, GGS.

Mapping to this repo: our `R8×T4` grid is ASPO's thermostability setting; our `naive` arm
with `random` masking is AS; `--mask-selection relatedness` is Eq. 4 but we do **not** pick ℓ
by linear probe and we steer **one** layer. Neither method has any prior or correction —
`naive` *is* Huang.

**They DO steer every residue.** The thing they do not do is *rewrite* every residue: the
push covers all L (and all layers), only the T masked positions get a new amino acid. That
distinction is the whole content of the `--steer-scope` axis (§63), and `masked` — our
default until §63 — was the deviation.

### 65.2 Why their pLDDT barely moves (rebuttal tables, Reviewer Vbjw Q2)

Their numbers, ESMFold, means only — no CIs, no degeneracy gate, kept rows only:

| | generation (ESM2) | optimization, thermo med / hard |
|---|---|---|
| original / before | 74.09 | 79.75 / 79.99 |
| Activation Steering / ASPO | 73.02 | 76.75 / 79.59 |
| AdaLead | — | **51.06 / 31.15** |

Four reasons the comparison with our collapse is not like-for-like, in order of weight:

1. **The edit budget is tiny.** R×T is the *total* count: 32 positions of L≈184 (17%) for
   thermostability, **8** (~4%) for solubility and GFP. Our collapse regime is r30 × 10%
   **with replacement** ≈ 3 rewrites per residue, i.e. 3–12× their budget — the point §38
   already made, together with its measurement: **in their regime the published method is
   clean** (junk at the 2.5% floor, composition flat, the 63–88pp catastrophe only above ~40%
   coverage).
2. **At their budget OUR pLDDT does not collapse either.** §63.2's cells *are* R8×T4: naive
   66.7–71.1, corrected 67.5–71.6, from starts ~69. A 0–3 point drop, the same shape as their
   79.75 → 76.75. The 53-pLDDT / 0.28-pTM disaster is r30 only.
3. **The starting set.** Lysozyme-like and GFP at pLDDT 76–80 — real, densely represented
   folds. We start from held-out UniRef50 at ~69, worse at 8M. §13 finding 5's fixed point
   says the better the start the more it loses, but 32 one-pass edits do not reach the fixed
   point.
4. **Without replacement is the mechanism** (§19.1). Their generation loop rewrites each
   position exactly once; ours ~3 times, which makes it a Gibbs chain that forgets its initial
   condition. The collapse is the schedule, not the steering and not the prior.

Do not read their table as "steering costs no structure". Read it as "we move the protein very
little, and AdaLead moves it a lot" — AdaLead is in the same table at 51.06 / 31.15.

**What would make the absolute numbers comparable:** a high-pLDDT start set (lysozyme-like,
~78) instead of random held-out UniRef50. Same pipeline, one chain. NOT RUN.

### 65.3 The axis-2 question, parked with its arithmetic

Asked after §63.2: can a *rule* on the repair axis move the property, since the scope axis
already does? The blocker is prior to any rule — **the correction's efficacy is joint over the
repaired positions, not dose-linear**:

- §59.4: m=3 of T≈13, i.e. 23% of the dose, buys **0%** of the effect (m=3 − m=T = −0.363,
  p=1.6e-08; m=3 − m=0 = −0.048, p=0.77).
- §63.2: m=4 of L≈134, **3%** of the dose → +0.008 against repair-all's +0.228.

So both aim cells sat far below a dose that already bought nothing. Order of work, if this is
resumed:

1. **Decouple the selection RNG.** `torch.randperm(..., generator=generator)` at
   `run_steering.py:1068` consumes the shared stream, so two cells whose naive arms must be
   identical decode different sequences and differ by 0.056 ΔGRAVY — six times the effect
   being looked for (§63.2 finding 4). Identity smoke: m ≥ L reproduces byte for byte.
2. **Dose curve under `all`**: m ∈ {4, 16, 32, 64, L}, rule `random`, α=5, same 39 inits.
   **Gate** — a step at m≈L closes the axis for the property with a number; a knee leaves room.
   Note the cost asymmetry that makes this worth doing at all: under `all`, `correct_fn` runs
   only on the chosen rows (`run_steering.py:1081`), unlike §59.5 where m<T was *more*
   expensive.
3. **Only if there is a knee:** score the repair axis **by the property** rather than by the
   prior's loss — every rule tried so far (fifteen selectors, both beam density modes, §59,
   §63) ranks by manifold loss, which is measured orthogonal to the property (§42.3).
   `prop_headroom` = `σ·(w_max − w[x_k])` from `substitution_weights`
   (`glp_plm/eval/steering_properties.py:117`, exact to 1e-16 on gravy, charge available,
   `instability` refused) — zero extra forwards. `prop_delta` = GPS-S's per-substitution term
   applied to site choice. Both against `random` at matched m, both ends of the axis (§28).

## §66 PREREGISTRATION — part 3, biologically-conditioned flows: annotation grafting (2026-12-03, written before any cell runs)

The paper is three parts: (1) interpretability — probing, possibly autointerp; (2)
on-manifold steering — GPS, spine in `docs/icml_extension_plan.md` §3b; (3) this. Part 3
asks what the **conditioning path** of the cross-flow (§58) buys over a steering vector.
Nothing here is measured.

### 66.1 Why the target cannot be a property like hydrophobicity

GRAVY is (a) a global scalar and (b) compositional: it has a difference-of-means direction
and a closed-form oracle. A vector does that job, so conditioning on it can at best tie —
which is what §58's own hydropathy framing was, and it is a weak test by construction.
Conditioning can only win where the target is one of three things a scalar `α·v` cannot
express: **positional**, a **conjunction**, or **without closed form but with an external
oracle**. The chosen use case is the only one on the table that is all three.

### 66.2 The use case: annotation grafting

Given a protein that does not carry annotation *c*, produce one that carries it **in the
requested span** and nowhere else, leaving the rest of the protein intact. Two candidates,
both chosen because §58's own slice shows they are the vocabulary's best-populated columns:

| concept | residues in the 2.4M slice | external oracle |
|---|---|---|
| `Transmembrane_Helical` (col 1) | 147,332 | DeepTMHMM / TMbed |
| `Signal peptide` (col 18) | 78,192 | SignalP |

Three reasons this is the right target, in order of weight:

1. **A vector cannot say "here and not there".** `α·v` is one global direction with one
   scalar. The cross-flow's interface is per-token (up to 16 of 880), so placing a concept
   is its native API rather than a trick played on it.
2. **The oracle is external and independent** of both the prior and our probes. That is the
   circularity Huang et al.'s Reviewer Vbjw raised against *their* evaluation
   (ESM-2-generated, ESM-2-scored), and it would land on us if concepts were scored with our
   own probes. §65 records that exchange.
3. **It is a real engineering task** (secretion tag, membrane anchor) with a strong trivial
   baseline — graft a canonical signal peptide. That baseline is an asset: it is the ceiling.

**Three axes, none optional.** (i) did it appear — external-oracle recall; (ii) **is it where
asked** — IoU of the predicted span against the requested one, the only axis conditioning
can win that a vector cannot contest; (iii) did the rest survive — sequence identity outside
the span, pLDDT, and the degeneracy gate reported gated **and** ungated (§13 finding 6).

### 66.2b Two facts from the code that change the design (checked 2026-12-03)

**1. The cross-flow is PER-RESIDUE.** `eval_crossfm.py:49` sets `VOCAB, CTX = 880, 16` and
`image` is `(N, D=320)` — one row per residue, each carrying its own up-to-16 concept tokens
(`tokens_from_csr` indexes the label matrix by residue). Both consequences matter:

- **For us:** positionality is **native**, not a trick played on the model. Conditioning a
  span is literally setting those rows' tokens. There is no sequence axis to fight.
- **Against us, and this goes in writing before any cell runs:** there is **no cross-residue
  coupling in the flow**. It cannot enforce helix length, periodicity or flanking charge (the
  positive-inside rule). It can only make each row look marginally like a TM-annotated
  residue; any coherence must come from ESM's LM head reading context at decode time. The
  honest hypothesis is "a bag of TM-looking residues in a window", and whether DeepTMHMM
  accepts that **is** the measurement.

This promotes a variant to primary: **conditional SDEdit** — noise the original activation to
`t_start` and denoise **with token c**. It keeps the protein's context and is the exact
analogue of our own operator (GPS's correction with a concept token instead of none). Pure
conditional generation becomes the ablation that says how much context was worth.

**2. `Transmembrane` and `Signal peptide` are NOT in the frozen 110.**
`docs/frozen_concepts.json`'s `topology_localization` is `Transit peptide` ×3 only, though
both are in the label universe (`glp_plm/data/aa_concepts.py:56,67` — SIGNAL binary, TRANSMEM
categorical, 386,381 entries). So arm B needs a **new probe**, outside the pre-registered set,
and must be declared as such. Small open question worth ten minutes: why they are absent.

### 66.2c Concept choice, the confound, and what is already built

**Transmembrane is primary; Signal peptide is the secondary validation.** Signal peptide has
two defects spotted after §66.2 was written: it is N-terminal **by definition**, so the
positional axis degenerates to one legal site and IoU measures nothing; and grafting it in
nature means **prepending**, which the in-place Gibbs loop cannot do (no length change) —
in place it overwrites residues 1–25 and destroys the native N-terminus. TM has neither: it
sits in the interior, DeepTMHMM labels **per residue** (TM / inside / outside / signal) so IoU
is direct, and it supplies the negative control (no TM elsewhere). Signal peptide stays as the
easy validation — SignalP is the most reliable oracle and the task the most standard — with its
degenerate position axis acknowledged.

**The confound is the experiment.** A TM helix is ≈20 hydrophobic residues, so the strong
baseline is neither the SAE nor the meta-neuron: it is **the GRAVY vector applied to the span
only** (arm D below). Preregistered prediction: every arm raises local GRAVY; **only the
conditioned flow yields something the oracle calls a helix**, with the right length and flanks.
**Primary metric: oracle pass rate at matched local ΔGRAVY** — matched efficacy, the same
discipline as part 2. If D passes too, part 3 dies on this use case, and that is a clean
verdict rather than a null.

**"Leave the rest intact" is already implemented**: it is §63.1's `probe` semantics — override
the span's rows, revert everything else to its original activation. Masking only the span in
the decoder means off-span residues are never resampled, so off-span identity holds by
construction and **§13 finding 5 does not apply**: the protein is not being rewritten, so the
loop's fixed point never enters.

**Start set.** Swiss-Prot entries with no TRANSMEM annotation, **verified DeepTMHMM-negative**
(absence of an annotation is not absence of the feature), length 100–250, ESMFold pLDDT ≥ 70 so
the "did the rest survive" axis has headroom, and **excluded from the cross-flow's training
pool** — CLAUDE.md's never-train-on-eval rule, checked against `bsc070459`'s pool, not ours.
n=40, one span per protein.

**Span choice must not be made by the method.** W=21 (median TM length), uniform random
interior position with ≥20 residues of margin at both ends, one seed, **identical across arms**.
Loop-vs-helix context: deferred, second-order.

### 66.3 The triangle: meta-neuron vs conditioned flow

Same concept *c*, same starts, same decoder, same oracle, **matched efficacy** (§57's rule,
not matched α):

| arm | what is moved |
|---|---|
| A | an InterPLM SAE feature for *c* — the published baseline |
| B | the **winning meta-neuron** for *c* (column *j* of `down_proj`; new probe, §66.2b) |
| C′ | **conditional SDEdit** on token *c* — primary (§66.2b) |
| C | pure conditional generation — the context ablation |
| D | `α·v_gravy` **on the span only** — the baseline that can kill it |

**Kill conditions, fixed now.** (1) D matches C′ on oracle pass rate at matched local ΔGRAVY →
no conditioning advantage on this task; report and stop. (2) No arm passes the oracle at all
(pass rate ≈0 everywhere) → the task is out of reach at 8M/layer 4, and it must be re-asked at
650M before anything is concluded about conditioning. (3) §66.4's harness gate fails → nothing
is measured.

**One definition must be fixed before the first run, because it changes the result: what
"move toward a meta-neuron" means.** Three candidates:

- (i) **column *j* of `down_proj`** — how the block writes meta-neuron *j* back into the
  residual. Linear, cheap, and the **exact analogue of SAE-feature steering**, so A and B
  differ only in the dictionary. **This is the primary.**
- (ii) `∂m_j/∂h` at *h* — local ascent, *t*-dependent. Defer; it makes B a different kind of
  object from A.
- (iii) difference-of-means over activations with high vs low `m_j` — keeps B commensurable
  with every other contrast in this repo. **Run as the control.**

This is also what ties the three parts together: part 1 builds the instrument (the winning
probe per concept), part 3 uses it as the target, part 2 corrects the edit.

### 66.4 Gate — nothing in part 3 is quotable until this passes

§58.2 stands: pool true-token loss **6.880** against the training log's **1.0333**, so the
harness and the checkpoint disagree about the same model and the detect/gen numbers are not
facts about the checkpoint. Two short items, both already named there: the **one-hot float
simplex door** (`text_simplex_embedder`, §58's correction) and the ***t* convention** of
`detect`/`gen` against `stage_loss`, which is the only stage that applies
`TIME_SHIFT_ALPHA`. Until both are resolved, part 3 has no numbers.

Also carry forward, so the checkpoint is not over-read: ESM-2-8M, layer 4, 100M activations,
**1 epoch**, and **69% of training rows were all-mask** — which means *unannotated*, not
*unconditional*, and must be said that way whenever all-mask is used as a base.

### 66.5 AMENDMENT — the use case is MOTIF INSTALLATION, and the baseline is already a hard zero (2026-12-03)

§66.2 picked annotation grafting (TM) for its positional axis. A better case was sitting in
this notebook already: **C2H2 zinc finger**, §18.5–§18.6. It is promoted to primary; TM
grafting is demoted to the extension, and §66.2c's reasoning about it stands unchanged.

**Why this is the case the conditioning path exists for, in order:**

1. **It is a mode, not an axis.** "More hydrophobic" is meaningful; "more zinc finger" is not
   — it is a discrete pattern, `C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H`. Difference-of-means
   vectors encode **axes**; conditioning encodes **modes**. That is the structural reason a
   vector cannot and a conditional flow might, and it is part 3's one-sentence claim.
2. **The vector baseline is already measured, and it is a hard zero.** 19 tracked runs,
   **0 corroborated hits over ~1800 sequences**: feature 1435 (α 0–50), its top-2, a 6-feature
   joint clamp, and `zinc_any` 5696 at F1=0.91 — across every masking variant (full / 10%
   random / confidence-frozen / relatedness), with the masking lever then declared closed.
   The comparison is paid for; any non-zero is a result.
3. **The documented failure mode is exactly what conditioning attacks.** Feature 1435 detects
   zinc fingers at F1=0.907; clamping it perturbs hard (diffusion loss 0.87 → 17.3 at α=8) and
   cysteine content moves 0.36% → 1.14%. A **detector direction is not a generator**: the
   direction can say "this looks like a zinc finger", it cannot build one. `p(h | c)` is a
   generator if anything here is.
4. **The oracle is deterministic, external and already implemented**: Pfam HMM PF00096 **+**
   PROSITE PS00028 regex, corroborated across both (regex alone produced false positives —
   §18.5). No probe circularity, no ESMFold, no fitness CNN, nothing of ours.
5. **It is in the frozen 110** (`Zinc finger_C2H2-type`, `_any`, `_RING-type`, C2H2-type 1–4),
   so the meta-neuron arm has a **pre-registered** winning probe — unlike TM (§66.2b fact 2).
6. **Per-residue conditioning is the right shape.** C2H2 needs specific residues at specific
   offsets. A global vector has no address; per-residue tokens do.

**The control that makes it an axis rather than a cell.** In the same pipeline, `Helix` with
feature 5355 gives a clean dose-response (12% → 85% by α=1), so the loop works and the zinc
null is concept-specific. Three points, preregistered as a **monotone prediction — the
conditioning advantage grows with motif rigidity** — and falsifiable at each:

| concept | shape | vector result |
|---|---|---|
| hydrophobicity | axis | works (+0.228 ΔGRAVY) |
| `Helix` | diffuse mode | works (12% → 85%) |
| `Zinc finger_C2H2-type` | rigid motif | **0 / ~1800** |

**Vocabulary check — done, and it resolves the one blocking assumption.** `eval_crossfm.py:236`
reads the vocabulary from **our own** relabel dir, so the cross-flow's 880 tokens are the same
`selected_min100` selection as our eval labels and the concepts are directly comparable to our
probes. From `$GLP_DATA_ROOT/swissprot/eval_relabel/selected_min100/concepts.tsv`:

| col | concept | pool instances | pool residues | test res / inst / proteins |
|---|---|---|---|---|
| 33 | `Zinc finger_C2H2-type` (merges types 1–10) | 11,790 | 274,557 | 6,570 / 278 / 86 |
| 1 | `Transmembrane_Helical` | 263,378 | 5,566,088 | 147,758 / 6,865 / 2,143 |
| 18 | `Signal peptide` | 29,899 | 693,153 | 37,137 / 1,613 / 1,613 |

Incidentally this answers §66.2b's open question: TM and Signal peptide are absent from the
frozen 110 by the **selection criterion** (3 per category by SAE tractability), not for want of
data.

**And the minimal cell specialises to one line:** a single residue activation conditioned on
col 33, scored by the neutral raw-activation probe, no decoder (§66.0's arms and instruments
otherwise unchanged). If that is null, nothing further needs building. If it moves, the decoder
step has HMM+regex waiting. A null is also a bound worth having — *not even a conditional
generator installs a rigid motif at one layer* — which is what a minimal experiment is for.

## §67 The §58.2 gate is CLOSED, and the cause is the conditioning door: eval fed an untrained embedding table (2026-12-03)

§58.2 left part 3 blocked on "wrong harness, not a dead checkpoint" — pool true-token loss
**6.880** against the training log's **1.0333** — with three suspects and no verdict. The
verdict is the first suspect, §58.1's caveat 1, and it is now measured rather than suspected.

All numbers below: same checkpoint, same `(z0, eps, t_act)`, 4096 rows, CPU, in the training
container with `CROSSFM_CODE=d3a88014`. Scripts in this session's scratchpad (they are
diagnostics, not pipeline).

### 67.1 What was ruled out first, so nobody re-runs it

| hypothesis | measurement | verdict |
|---|---|---|
| scaler wrong | standardized pool: mean −0.0002, std 0.9937; per-dim std 0.954–1.038 | no |
| time or sign convention | all five permutations (`t→1−t`, target `z0−eps`, flipped interpolation, two combinations) give **5.71–8.95**, against **1.987** for predicting zero | no — none beats the trivial predictor |
| EMA vs raw weights | `model` 6.922 vs `model_train` 7.062; median relative difference between them 2.1% | no |
| off-distribution corpus | the activation flow trained on **UniRef50** (`store_dir: uniref50_100m_4096/train_store`, config.yaml) while eval measures the **Swiss-Prot pool**. Measured on the UniRef50 store itself: **6.949** vs the pool's 6.922 | **no** — this was the leading benign explanation and it is dead |
| `t` not reaching the model | `t × 1000` drops cos from +0.148 to +0.036 | no, `t` is consumed in [0,1] |

What the output actually was: `|v|rms` 2.44 against the target's 1.41, `cos(v, target)` **+0.148**,
optimal rescale `a* = 0.085` (**12× too large**), and loss at that optimum 1.944 against 1.987 —
**~2% of the target's variance**. A least-squares fit of `v` on `(z0, eps, z_t, 1)` leaves
residual 5.51 of variance 5.89: the output was not even a linear function of its own input.

### 67.2 The cause, and the proof

`crossfm_trainer.py:363-369` passes **`text_tokens = x_t`** — the **noised Dirichlet simplex
point**, a float `(B, S, 880)` — and never integer ids. `eval_crossfm.py` passed integer ids,
and the model dispatches on `text_tokens.is_floating_point()` (`mmdit.py:863-868`), so **the
dtype is the door**: ids go to `nn.Embedding`, floats to `text_simplex_embedder`.

The embedding table was never trained, and the checkpoint proves it without running anything.
EMA-vs-raw relative L2 per tensor:

| tensor | relative ‖train − ema‖ | std |
|---|---|---|
| **`text_embedder.weight`** | **1.4e-05** — smallest of all, 50× below the next | **0.9990** = `nn.Embedding`'s N(0,1) init |
| `text_simplex_embedder.weight` | 7.2e-02 | 0.0236 |
| `text_simplex_embedder.bias` | 9.9e-03 | 0.0149 |
| (busiest tensors) | 1.4–1.6e-01 | — |

An EMA of a parameter that never receives a gradient equals that parameter, and an untrained
`nn.Embedding` keeps its unit-variance init. Both signatures are present.

### 67.3 The gate, re-measured through the trained door

UniRef50 store, same `(z0, eps, t_act)`, `interpolate`/`velocity_target` taken from the
snapshot rather than reimplemented:

| door | loss | cos | `a*` |
|---|---|---|---|
| integer ids — what `eval_crossfm` did | 6.897 | +0.153 | 0.091 |
| **noised simplex `x_t` + its own `t_ann` — the trainer's own call** | **1.185** | **+0.660** | **0.989** |
| clean one-hot `x0`, `t_ann = 1.0` | 1.188 | +0.658 | 0.990 |
| clean one-hot `x0`, `t_ann = 0.5` | 1.184 | +0.660 | 0.990 |

Against the training log's `loss1` **1.0320** and 2.097 for predicting zero. **The gate passes.**

Two consequences beyond the gate:

- **Every conditioning number in §58.1 is void, not merely unquotable** — `detect` AUC 0.534,
  `gen` AUC 0.420, `text_auc_test` 0.509, and the per-concept table including the zinc-finger
  cells (`Zinc finger_C2H2-type`: `p_gen_c` 0.0004 vs `p_gen_mask` 0.0012,
  `auc_gen_c_vs_gen_mask` 0.396) all conditioned on a random embedding table. The linear-probe
  ceilings in the same files are unaffected (they never touch the model): zinc finger's probe
  gets **AUC 0.9991** on real positives vs negatives, which is the neutral instrument §66.0
  asks for, already fitted.
- **§58's "continuous dial" caveat is lifted.** The trained door was fed *noised* simplex
  points, which **are** mixtures, so `0.7·c₁ + 0.3·c₂` is in-distribution rather than an
  off-manifold interpolation of embedding rows. The guidance-weight workaround §58 prescribed
  is no longer necessary. `t_ann` is near-irrelevant through this door (1.184 vs 1.188).

### 67.4 Fix and re-run

`scripts/eval_crossfm.py` gains `--text-door {simplex,ids}`, default **simplex**, applied in
one place (`text_input` inside `forward`, plus the text-copy call site) so every stage inherits
it; `ids` reproduces the pre-§67 runs. Re-run of `loss detect gen --max-concepts 40` submitted
as **job 49668859** (`crossfm_eval/simplex_door`), which is the first measurement of this
checkpoint's conditioning through the door it was trained on.

## §68 Through the trained door the conditioning works, and it works on exactly the concepts a vector failed on (2026-12-03)

Job 49668859, 8m44s, `crossfm_eval/simplex_door`, `--stages loss detect gen --max-concepts 40`,
`--text-door simplex` (§67). First measurement of this checkpoint's conditioning through the
door it was trained on. Everything here is **activation space only** — no decoder, no sequence,
no HMM.

### 68.1 The gate, in the harness rather than in a scratchpad

| | pool | test |
|---|---|---|
| true-token loss | **1.040** | 1.1175 |
| true − mask (annotated) | −0.1715 | −0.1658 |
| true − shuffled (annotated) | −0.2227 | −0.2416 |

Against the training log's `loss1` **1.0320**, and §58.2's 6.880. The conditioning value also
roughly doubles against §58.2's −0.138 / −0.052: through the wrong door the model was still
using the annotation a little, through the right one it uses it properly.

### 68.2 `detect` — the conditioning path carries real concept signal, and loses to a probe

Pooled over 40 concepts: diffusion-classifier AUC **0.849** [0.814, 0.881] (was 0.534), mean-t
0.852, against a linear probe on the identical residues at **0.957**. `crossfm − linear` =
−0.109 [−0.136, −0.084], crossfm wins **1 of 40**, Wilcoxon p=5.5e-12. A generative classifier
losing to a discriminative probe is the textbook expectation; say it that way rather than as a
failure. `text_auc_test` is **0.509** — the annotation read-out head is still null, and that is
now a separate open question rather than a symptom of the door.

### 68.3 `gen` — and this is the result

21 concepts cleared the residue minimum. Median `auc_gen_c_vs_gen_mask` **0.928**, 13/21 above
0.9 (§58.1: mean 0.420, 6 of 21 above 0.5). The ordering is the content:

| concept | gen AUC | probe ceiling | `p_gen_c` | `p_gen_mask` | FD gen vs test |
|---|---|---|---|---|---|
| `Zinc finger_C2H2-type` | **1.0000** | 0.9991 | 0.995 | 0.0014 | 173 |
| `Signal peptide` | 0.9976 | 0.9974 | 0.972 | 0.0082 | 57 |
| `Transmembrane_Helical` | 0.9920 | 0.9905 | 0.965 | 0.0320 | 161 |
| `Coiled coil` | 0.9807 | 0.9792 | 0.905 | 0.0364 | 30 |
| `Region_Disordered` | 0.9776 | 0.9804 | 0.906 | 0.0548 | 27 |
| `Beta strand` | 0.7168 | 0.8459 | 0.579 | 0.2634 | 79 |
| `Comp. bias_Low complexity` | 0.7970 | 0.9780 | 0.275 | — | 105 |
| `Helix` | 0.6688 | 0.7578 | 0.593 | 0.3486 | 65 |
| `Turn` | 0.5975 | 0.7499 | 0.466 | — | 51 |

**It reaches the ceiling on specific, localized, discrete annotations and falls short on diffuse
secondary structure and compositional bias.** `detect` agrees concept by concept (zinc finger
crossfm 1.000 vs linear 0.999; Helix 0.669 vs 0.759; Turn 0.610 vs 0.742), so §68.2's pooled
loss to the probe is an average dominated by the diffuse concepts, not a uniform deficit.

**This is §66.5's prediction, and it inverts in the predicted direction.** Vector steering
*worked* on `Helix` (12% → 85% by α=1, §18) and scored **0 of ~1800** on the C2H2 zinc finger
across 19 runs. The conditional flow is at the ceiling on the zinc finger and is **worst of all
21 concepts** on Helix and Turn. Axes and modes, measured on the same host, the same layer and
the same label set.

Quality, with its step count (CLAUDE.md): median `fd_gen_vs_test` **81.5** against
`fd_mask_vs_test` 206.3 and real-vs-real `fd_pool_vs_test` **27.5** — conditioned samples are
~3× the real-real distance, unconditioned ~7.5×, where §58.1 had 25×. **FD is converged**: on
the 50/200/1000 grid Helix moves 63.3 → 60.3 → 59.5 and Region_Disordered 27.9 → 26.5 → 26.1,
so these are model numbers, not sampler error.

### 68.4 Five things this does NOT yet say

1. **It is activation space only.** The zinc-finger 0/1800 was measured on **decoded sequences**
   against Pfam PF00096 + PROSITE PS00028. §68.3 establishes that the conditioning reaches the
   activation the decoder would read; it does **not** refute that null. The decode step is next
   and the oracle is already built.
2. **The instrument is one linear probe.** It is not circular — the probe never saw the model —
   but it is one readout. `p_gen_c` median 0.702 against real positives' 0.967 says generated
   activations are generally *less* prototypical than real ones (above real on only 2 of 21),
   which argues against probe-gaming in general; the zinc finger is one of those 2 (0.995 vs
   0.991), and at AUC 1.000 on a 0.9991 ceiling there is no headroom left to be informative.
   The specificity matrix over all concepts is the check that matters.
3. **Conditioned samples are still 3× the real-real FD.** On-manifold relative to the
   unconditioned baseline, not relative to real activations.
4. One checkpoint, ESM-2-8M layer 4, **1 epoch**, 21 concepts of 880.
5. `text_auc_test` 0.509 — the model conditions *on* annotations well and reads them *out* not
   at all. Unexplained, and it is now its own question.

## §69 Matched efficacy on charge and instability: `off_manifold` beats random on all three properties, 6/6 (2026-12-03)

No new generation — the cells were already on disk and already folded, which is the first
finding: the 9-cell R×T budget grid × 4 site rules exists for **all three** properties at
8M/prior-500M, α ∈ {0, 1, 5}, 240 rows per cell, 9/9 folded for every (property, rule).
`plot_hre_matched_efficacy.py` already took `--property`, so this was a plotting run.

### 69.1 The result

Regression offset against uniform random at matched efficacy, all cells, coherent bootstrap
over the shared held-out inits (`*` = interval excludes zero). `+comp` is the preregistered
composition-gated version:

| property | arm | `off_manifold` − random, pLDDT | `+comp` |
|---|---|---|---|
| gravy | naive | +1.84 [+0.00, +4.04] * | +1.78 [+0.04, +4.03] * |
| gravy | corrected | +2.36 [+0.72, +4.33] * | +1.78 [+0.18, +3.89] * |
| charge | naive | **+2.90** [+1.14, +4.58] * | +2.74 [+1.16, +4.38] * |
| charge | corrected | **+3.02** [+1.69, +4.25] * | +2.84 [+1.61, +4.01] * |
| instability | naive | +2.18 [+0.41, +4.59] * | +2.31 [+0.55, +4.69] * |
| instability | corrected | **+3.67** [+1.82, +5.59] * | +3.72 [+1.97, +5.55] * |

**Six of six, gated and ungated.** §38/§42's "off-manifold is the one selection rule that
wins at matched efficacy" was a gravy-only claim; it holds on all three properties and in
both arms, and the two new properties give *larger* margins than the one it was established
on. This is the selection axis's best-supported result on this branch.

Huang's own rule in the same frame: `relatedness` − random is −1.28 / −0.18 (gravy),
−0.65 / +1.32* (charge), +2.12 / +2.30* (instability) for naive / corrected, and the §39
contrast `relatedness − off_manifold` is significantly negative on gravy (−3.14*, −2.59*) and
on charge naive (−3.55*), null on instability. So off-manifold beats the published rule on two
of three properties and ties on the third.

### 69.2 Two things that do not follow, and one that is new

- **It does not close §46.1 item 1.** That item asks for the **r10 GPS-0 conjunction** on
  charge and instability. This is the 9-cell budget grid at α ∈ {1, 5} — a different cell set,
  and a site-rule comparison rather than the conjunction. The conjunction is still gravy-only.
- **pTM: mostly null, but NOT in the usual direction.** Gravy is null in both arms (−0.00 /
  +0.01), as §51 would predict. But the **corrected** arm clears zero on **charge** (+0.02
  [+0.01, +0.04] *) and **instability** (+0.03 [+0.00, +0.06] *, `+comp` [+0.01, +0.05] *).
  So the "pLDDT only, pTM does not replicate" pattern is itself gravy-specific here. Weak
  effects, but they are the preregistered gated intervals and they exclude zero.
- **The frontier table is vacuous for charge** and must not be quoted: its four targets
  (0.25/0.5/0.75/1.0) are in GRAVY units, and charge-per-residue moves ~0.1 over the whole
  grid, so every target reads "out of reach" except the smallest. The figure plots the
  **regression**, which does not use the targets, so the figure is unaffected. Making the
  targets property-relative is a real fix and is not done.

### 69.3 Figure hygiene, fixed while generating these

Three properties now share one layout and the panels were otherwise **indistinguishable** —
nothing in the PNG said which property it was. The property and the α grid are now in the
suptitle, derived from the arguments. The value labels moved from above each marker to past
the right end of each interval: `relatedness` and `composite λ=1` sit one row apart, so the
old placement drew a label straight through the bar above it.

Files: `docs/figures/hre_matched_efficacy_{charge,instability}_{plddt,ptm}.png`, with the
gravy pair regenerated unchanged in substance.

## §70 `relatedness` is NOT inverted — but ASPO's released code differs from our port in four ways (2026-12-14)

Raised in session: if our `relatedness` masks the residues most *strongly* associated with
the property, we have been comparing against the **inverse** of Huang et al.'s rule, which
would explain why it is the worst foldability cell of the fifteen (−6.33 pLDDT, §42.1).
Checked against the released code — `github.com/Long-Kai/Steering-PLMs`,
`steering_esm3_optimization.py` and `utils/opt_utils.py` — rather than against the paper
alone, since §65 was a paper-only reading.

**The premise is false and the implementation is right.** Their selection is
`F.cosine_similarity(features, scoring_vec, dim=-1)` fed to `topk_intersection_indices(...)`,
whose helper does `idx = np.argsort(list)[::order]` with `order = 1` (it is called without
`reverse`), i.e. **ascending — the T LOWEST signed cosine**. Ours is
`torch.argsort(sims[cand])[:kk]` (`run_steering.py:748`), also ascending, also lowest signed
cosine. Both are "most opposed to the target direction", which is also what §65.1 read off
Eq. 4 and what `run_steering.py:731`'s comment claims. **The −6.33 is not an inversion
artefact, and `relatedness` can continue to be cited as their rule.**

Worth stating because the distinction is not the one the challenge named: "most weakly
associated" has two readings — smallest **signed** cosine (anti-correlated) and smallest
**absolute** cosine (orthogonal/unrelated) — and these select different residues. Both the
repo and we take the signed reading. Neither takes the highest.

**Four deviations the code shows and §65 does not record.** None inverts the rule; all four
are our port's, and the first three mean our `relatedness` arm is Huang-*derived* rather
than Huang-*faithful*:

1. **They intersect the top-k of TWO adjacent layers; we score one.** `related_score[:, 2]`
   and `[:, 3]` for thermostability, `[:, 28]` and `[:, 29]` for solubility, combined by
   `topk_intersection_indices`, which takes the intersection of two ascending orders. §65.1
   recorded "a linear classifier picks ℓ per layer" from the paper; the code picks a
   **pair** and requires a site to be low in both. Our rule has no such agreement
   requirement, which makes ours the looser selector — plausibly relevant to a foldability
   gap, since the intersection is a more conservative set.
2. **Their scoring vector is property-dependent, and for one property it is not a
   difference.** `therm` scores against `pos − neg` (our diff-of-means); `sol` scores against
   `pos_steering_vectors` **alone**, and first mean-centres the features over positions
   (`features = features - features.mean(dim=0)`). We always use the difference, on raw
   activations.
3. **Their optimization loop never revisits a mutated site**, by construction: candidates are
   drawn as `args.T + len(prev_mut_sites)` and then filtered `[m for m in mut_sites if m not
   in prev_mut_sites][:args.T]`. That is site-level **without replacement**, which our
   `--mask-without-replacement` reproduces (the `pending` pool, `:721`) but which was **off
   by default for every run on this branch** — §19.1's deviation, now confirmed to hold for
   ASPO's own code and not only for AS's §4.1.1 prose.
4. **They resample greedily**: `pred_tokens(..., temperature=0.0)`. Our operating points are
   T=1.0 (30 rounds) and T=0.5 (5 rounds). §17.2 measured that lowering T mode-collapses in
   our loop and that the collapsed sequences score HIGH pTM, so this is not a free knob to
   match.

**And one scope fact that qualifies the comparison more than any of the four.** The site
rule exists in their repo **only for ESM3** (`steering_esm3_optimization.py`);
`steering_esm2_generation.py` has no selection step at all. So ASPO as released is an ESM3
method, and every `relatedness` cell on this branch — ESM-2, masked Gibbs, our decoder — is
a port of Eq. 4 to a host and a loop they did not run it in. §69's "off-manifold beats the
published rule on two of three properties" should be stated as beating **our port of** their
rule.

**Not changed.** No code edit follows from this: the rule is correct as implemented, and the
four deviations are either already-known (3), already-measured-as-harmful-to-match (4), or
unmeasured axes that would each need their own cell (1, 2). Item 1 is the only one that
looks worth a cell, and it is cheap — a two-layer agreement requirement on the same score —
but it changes what `relatedness` *is*, so it would be a new rule in the registry rather
than a fix to the existing one.

**Source note.** The repo was read through a fetch agent, which reported it could not cite
reliable line numbers from GitHub's rendered pages; the quoted code above is verbatim from
that reading and the raw files are at
`https://github.com/Long-Kai/Steering-PLMs/raw/refs/heads/main/`. `utils/esm3_utils.py`
(which holds `get_tokenwise_representations` and `pred_tokens`) was **not** read, so the
layer indices in item 1 are inferred from their position in the score array, not confirmed.

## §71 Huang's layer criterion does not transfer to our properties — but both hooked layers sit at the composition-R² minimum anyway (2026-12-14)

Huang et al. §3.3 do **not** fix the layer at which they score residues: per property and
per model they train a linear classifier on the P/N protein sets at every layer and use the
layer with the highest validation accuracy (their code scores at layers 2–3 for
thermostability and 28–29 for solubility on ESM3). We hook **layer 4 of ESM-2-8M (6 blocks,
depth 0.67)** and **layer 18 of ESM-2-650M (33 blocks, depth 0.55)**, chosen because a
released InterPLM SAE existed there. Since `off_manifold` wins at 8M and inverts at 650M
(§56, §57.1a, §63.2), differing relative depth is a live non-size explanation, so the
criterion was priced.

`scripts/probe_layer_decodability.py` (job 50108804, 4m26s, `acc_debug`), two hosts × three
properties × every layer × two probe sets = 246 rows. No GLP, no steering, no generation.
Data `docs/data/layer_probe_accuracy.csv`, figure `docs/figures/layer_probe_accuracy.png`.
Probed quantity is the **whole-sequence mean activation**, i.e. Eq. 2's own statistic, so it
bears on the steering vector rather than on some other pooling.

### 71.1 The criterion is degenerate here, by algebra

All three of our properties are closed-form functions of amino-acid composition (GRAVY
exactly, charge up to two terminal terms, instability as a dipeptide sum). ESM-2 uses
**rotary** position embeddings, so `hidden_states[0]` is a pure per-token embedding lookup
and its mean over positions is `sum_a freq(a)·e_a` — an exact linear image of the 20-dim
composition vector. Measured: **R² = 1.0000**, and a probe on composition alone reproduces
the layer-0 probe (gravy 1.000 vs 1.000, charge 0.988 vs 0.988, instability 0.863 vs 0.850).

**So the peak layer is layer 0 for every property at both hosts, and it is an identity, not
a measurement.** Applied literally, Huang's procedure would select the embedding layer,
where "steering" is editing token embeddings — i.e. rewriting composition directly, not
representation steering. Their two properties are not composition functions, which is why
their peaks land at interior layers and ours cannot. **The criterion does not transfer, and
that is the answer — neither "we are at the peak" nor "we are off the peak" is the right
sentence.**

Every row therefore carries `comp_probe_*` and `comp_r2`, and the summary prints them beside
every peak. Read accuracies against composition, never against chance.

### 71.2 Nothing beats composition, on the better-powered set

On `heldin` (the 100+100 that built the vectors, n_val=60) **no layer at either host exceeds
the composition baseline for any property**: gravy peak 1.000 vs comp 1.000; charge 1.000 vs
0.983; instability 0.850 vs 0.833 at 8M and 0.833 vs 0.833 at 650M. The margins that look
positive are one to two validation sequences.

**A result that did not replicate, recorded because it was quoted in session before the
full run landed.** On `heldout` (40+40) instability appeared to clear composition by +0.17
(0.958 vs 0.792), which read as "instability genuinely gains from processing, consistent
with being the one property with an order component". On `heldin` that collapses to +0.017.
It was an n=80 artefact. The order-component story may still be true (§14.5a bounds its
share at 6%); this probe does not support it.

### 71.3 What the depth axis actually shows, and the one clean finding

`comp_r2` — how much of a layer's means is still a linear function of composition — is the
informative coordinate, and it is **U-shaped at both hosts**, falling from 1.0 at the
embedding layer and rising again near the output. Its minimum:

| host | argmin `comp_r2` | hooked layer | R² at min / at hook |
|---|---|---|---|
| ESM-2-8M | **layer 4** (depth 0.67) | layer 4 (0.67) | 0.330 / 0.330 |
| ESM-2-650M | **layer 17** (depth 0.52) | layer 18 (0.55) | 0.169 / 0.171 |

**Both hooked layers sit at (8M) or one layer from (650M) the point where the representation
is least a linear function of composition** — 6/6 across the three properties and both probe
sets at each host, with 650M's hook within 0.008 R² of its minimum. The layers were picked
for SAE availability, and they land on the same functional landmark at both hosts anyway.
That is a defensible justification for the layer choice that owes nothing to Huang's
criterion, and it is a better sentence than any statement about relative depth.

**The two hooks are at the same landmark but not the same level**: R² 0.33 at 8M against
0.17 at 650M. And the peak→hook accuracy gap is larger at 650M on every property (heldin,
val/cv: gravy +0.167/+0.085 vs 8M's +0.050/+0.005; charge +0.100/+0.170 vs +0.017/+0.025;
instability +0.067/+0.075 vs +0.050/+0.045). So **650M's hook is further from composition
than 8M's, even though it is shallower in relative depth** (0.55 against 0.67) — relative
depth by layer index does not order the two hooks, and `comp_r2` does.

**What this does and does not say about the inversion.** It establishes that the two hooked
layers are **not at comparable representational depth** by a measured coordinate, which was
the open question. It does **not** establish that depth causes the `off_manifold` inversion:
nothing here is a steering run, and one asymmetry consistent with another is not a mechanism.
To make it a result rather than an excuse, the rule would have to be run at a 650M layer
matched to 8M on `comp_r2` (≈0.33 → layers 5–8 or 28–30 on the 650M curve) — a steering
campaign, not a probe.

### 71.4 Two things the build cost, both now guarded

- **The contrast JSONs do not store the held-in P/N**, only the vector, summary stats and the
  80 held-out starts. They are re-derivable (the pool and the split are seeded end to end:
  one reservoir pass over UniRef50, 38.8M sequences → 20,000, ~4 min), and the re-derivation
  is **gated on an exact, forward-free check**: the stored held-out sequences come out of the
  same `rng.choice` draw, so reproducing them string-for-string proves the held-in sets.
  **The check passed for all three properties.** The script refuses to probe a lookalike set
  if it ever fails, per §53.3.
- **The hook-parity assertion must be RELATIVE.** The first run (50107647) died at the twelfth
  of twelve cells: 650M layer 18 disagreed with `ActivationExtractor` by 2.4e-3 absolute,
  against a 1e-4 bar. That is ~1e-5 relative to ‖h‖≈270 — we batch with padding, the wrapper
  runs a batch of one, and fp32 reductions do not commute. The bar is now 1e-3 of mean
  |activation| plus a cosine floor; the failure it exists to catch (wrong sequence
  boundaries, i.e. averaging the wrong protein's residues) is of order the activation scale
  itself and is still refused by three orders of magnitude. Worst observed: 9.8e-4 relative.

### 71.5 Not done

The task that prompted this also asked to replace a draft sentence calling the hooked layers
"the middle-most layers". **No such phrase exists** in `docs/5pages_new.tex` or
`docs/glp-prot_icml.tex` at HEAD — they state the layer factually and credit the released
SAE — and both files are currently **deleted in the working tree**, so nothing was edited.
If the sentence exists in a draft kept outside the repo, §71.3's R²-minimum finding is the
replacement to use, not a relative-depth claim.

## §72 The `off_manifold` score is ~1/4 signal at production settings — and the missing part is the t draw, which is free (2026-12-15)

Task 0, run before anything else on the selector axis. `--mask-selection off_manifold` ranks
the L residues of a start protein by `per_sample_loss(h_p)`, and that is an **estimate**, not
a quantity: `--n-repeats` draws of (t, eps), four by default, with `sample_t` drawing an
independent **t per position** (`glp_plm/diffusion/flow_matching.py:86`, called via
`density_fn`, `scripts/run_steering.py:3815`). So residue *i* is compared against residue *j*
at two different points of the flow, and the loss depends on t far more strongly than on
which residue it is. The repo already knew this **between two states** — `paired_loss_delta`
shares the draw because "two independent `per_sample_loss` calls differ by ~sqrt(2) x the MC
standard error … that noise decides the sign outright" — but nothing shared draws **across
positions**, which is the comparison the selector actually makes.

Measured by `scripts/adhoc_selector_snr.py` (`submit_adhoc_selector_snr.sh`), 20 natural
held-out Exp-B starts, 160 independent draws per position, calling `fm._loss_at` directly so
the statistic is byte-identical to production. Both hosts, **1B prior**. Outputs:
`$GLP_RUNS_ROOT/selector_snr/{8m,650m}/selector_snr_summary.json`.

ICC = between / (between + within) for one score; `rho(rep,rep)` = Spearman between two
independent replicates of the whole score vector; `top10%` = overlap of their top-10% sets,
against the T/L = 0.100 a pair of uniform draws gives.

| host | variant | R | within_sd | between_sd | ICC | rho(rep,rep) | top10% |
|---|---|---|---|---|---|---|---|
| 8M   | per-position t | 1 | 0.314 | 0.104 | 0.112 | 0.104 | 0.168 |
| 8M   | **per-position t** | **4** | **0.158** | **0.104** | **0.319** | **0.270** | **0.308** |
| 8M   | per-position t | 16 | 0.080 | 0.104 | 0.626 | 0.573 | 0.516 |
| 8M   | **shared t** | **4** | 0.149 | 0.101 | 0.333 | **0.476** | **0.412** |
| 8M   | shared t | 16 | 0.075 | 0.100 | 0.626 | 0.750 | 0.617 |
| 650M | **per-position t** | **4** | **0.146** | **0.104** | **0.327** | **0.248** | **0.282** |
| 650M | per-position t | 16 | 0.073 | 0.104 | 0.623 | 0.533 | 0.471 |
| 650M | **shared t** | **4** | 0.142 | 0.102 | 0.326 | **0.692** | **0.590** |
| 650M | shared t | 1 | 0.287 | 0.102 | 0.121 | 0.489 | 0.424 |

1. **Within-position noise exceeds between-position signal at the production setting.** 0.158
   vs 0.104 SD at 8M, 0.146 vs 0.104 at 650M: **~68% of the variance in a production
   per-residue score is the dice, not the residue.** Two independent replicates of the score
   vector agree at rho = 0.270 / 0.248, and their top-10% sets — the only thing `off_manifold`
   does differently from `random` — overlap 30.8% / 28.2% against a 10.0% floor, i.e. **~23% /
   ~20% of the way from chance to identical.** The masked set is about a quarter signal.
2. **Repeats are a poor lever.** ICC >= 0.9 needs **R* ~ 82 (8M) / 71 (650M)**, ~20x
   production; R=16 still only reaches ICC 0.62.
3. **The noise is the t draw, and removing it is free.** One scalar t shared across all L
   positions leaves per-position variance untouched (ICC 0.333 vs 0.319 at 8M, 0.326 vs 0.327
   at 650M — identical to the third decimal) while nearly doubling rank agreement at 8M (rho
   0.476, top-10% 0.412; what per-position t needs R~11 for) and **tripling it at 650M** (rho
   0.692 vs 0.248; shared t at **R=1** already nearly matches per-position t at R=16). Why
   bigger at 650M is mechanical and worth stating: the per-position loss averages over d, so
   at d=1280 the eps component concentrates more than at d=320, leaving t the dominant share.
4. **The ICC/ranking dissociation is itself the diagnostic, and the reason ICC is the wrong
   statistic for a selector.** Common-mode noise cancels in a *comparison* but not in a
   per-position variance. A selector reads only the comparison. `paired_loss_delta`'s CRN
   logic therefore belongs **across positions**, not only across two states.
5. **It is the same ranking, not a cheaper different one.** The two variants' 160-draw means
   correlate Spearman **+0.938 / +0.939** (min +0.883) — the guard this was run with, because
   CRN buying agreement by measuring something else would look identical in rows 3.

**What this does NOT say.** Attenuation biases a contrast **toward null**, so §28/§49's +0.046
pTM at r30 is a **lower bound**, not an artifact — and `gain` runs through the same estimator
yet is null at every round count (§49), so estimator noise is not a complete account of the
selection axis being saturated. It does supply a live hypothesis for §56 (GPS-0's 650M
failure is in the cell that *adds* the density selection, and 650M is where the production
ranking is noisiest and CRN gains most) — a hypothesis, not a resolution.

**Preregistered test, before it runs:** re-run GPS-0's r30 gravy cell with a shared t (or
R=16) and the `off_manifold`-vs-`random` margin should **grow**. If it does not move, the
ranking's surviving signal is not about foldability, and no amount of estimator cleanup will
make the selection axis pay.

### §72.1 Amendment — the same question at the SET level, at the k the rule operates at (2026-12-15)

§72 measured replicate agreement as Spearman rho over all L residues. `off_manifold` does
not use all L: it masks the T **highest-loss** ones, and the main cell's T=4 of L~134 is
~**3%**, not the 10% §72 happened to report. A score can rank acceptably overall and still
have an unstable tail. `scripts/adhoc_selector_topk_overlap.py` (one job, both hosts,
`submit_adhoc_selector_topk.sh`) computes the set-level version on the same 20 proteins,
same 160 draws, same production R=4; data `docs/data/topk_overlap_reliability.csv`, figure
`docs/figures/topk_overlap_reliability.png`.

Normalised = (observed - chance) / (1 - chance), chance = T/L, computed **within each
protein** and then averaged — pooling residues across proteins would let both replicates
agree that protein A outscores protein B, which is information the rule never uses.

| k | 8M per-position t | 8M shared t | 650M per-position t | 650M shared t |
|---|---|---|---|---|
| 1%    | 0.211 | 0.270 | 0.262 | 0.592 |
| **2.5%** (~the operating T) | **0.200** | **0.343** | **0.228** | **0.542** |
| 5%    | 0.220 | 0.333 | 0.215 | 0.527 |
| 10%   | 0.231 | 0.346 | 0.202 | 0.545 |
| 20%   | 0.219 | 0.356 | 0.192 | 0.558 |

1. **§72's 31% / 28% were already per-protein, not pooled** — this reproduces them exactly
   (overlap 0.308 / 0.282 at k=10%). No correction is needed. The normalised form of those
   is 0.231 / 0.202, which is where "about a quarter signal" comes from.
2. **The tail is not worse than the bulk.** Normalised overlap is flat in k for both
   estimators at both hosts (8M production: 0.211 / 0.200 / 0.220 / 0.231 / 0.219). The
   worry that motivated this step — that the loss is most compressed where the rule reads
   it — is **not** borne out, so §72's global rho was not hiding a worse tail. It was
   nevertheless the wrong statistic to quote for a selection rule; these are the right ones.
3. **At the operating k the two hosts land in different bands.** 650M shared-t is **0.542**,
   a majority-signal selected set; 8M shared-t is **0.343**, improved (1.7x over production's
   0.200) but still minority. The inversion of §72's production ordering is preserved and
   sharpened: 650M is the noisier host at production (0.228) and the cleaner one under CRN.
4. **Shared t picks the same residues, not different ones.** The set-level form of §72's
   +0.938 guard: the two estimators' 160-draw means select 0.724 / 0.767 of the same top-T
   set (normalised) at k=2.5%, rising to ~0.83 at k=20%. That number is itself capped by
   each estimator's residual noise at 160 draws, so it is a **lower bound** on their
   agreement.

**What this licenses.** §72's preregistered margin-growth test has a basis at 650M (0.542 is
in the "expect a real margin change" band) and limited power at 8M (0.343). It does **not**
fall in the "unmoved" band at either host, so the test is interpretable rather than
cancelled. Note where that points: 650M is where GPS-0 failed (§56) and is also where the
production ranking is noisiest and CRN gains most — a sharper version of §72's hypothesis,
still a hypothesis.

**Not done, deliberately:** no `--density-shared-t` flag, no steering cell. This step was
scoped to the reliability numbers.

## §73 Feasible-set method (price floor + stop): the free checks, before any cell (2026-12-15)

A proposed method: price every candidate edit under the prior,
`d_p = ||C(E(h_p)) - E(h_p)||` (E = push by `alpha*sigma*v`, C = the SDEdit correction),
keep `eligible = {p : d_p < theta}`, order the eligible by Huang's own site score
`s_p = cos(h_p, sigma*v)` (lowest first), **stop when the eligible set empties** — so R is an
outcome, not a setting, and ASPO is its `theta = inf`, fixed-R ablation. Checks 4a (is the
price a second statistic?), 4c (is it reliable enough to threshold?) and 4b (does it track
foldability?) were specified as gates **before** any arm runs. All three are done; **nothing
from the arm table (A–F) has been launched.**

Scripts: `adhoc_feasible_set_checks.py` (4a+4c, `submit_adhoc_feasible_checks.sh`),
`adhoc_displacement_vs_fold.py` (4b, `submit_adhoc_displacement_fold.sh`). Data under
`$GLP_RUNS_ROOT/feasible_set_checks{,_a1}/`. Both hosts at the **1B prior**, gravy,
t_start 0.7, 20 steps, the same 20 held-out proteins §72/§72.1 use. Each host needs its own
contrast file (d=320 vs d=1280); the script hard-fails on a mismatch rather than running.

### §73.1 4a — two statistics at 8M, one at 650M

Per-protein Spearman (pooling over proteins would add between-protein agreement the rule
never uses — the §72 ICC point), against the 160-draw L and the production R=4 one:

| | 8M a=5 | 8M a=1 | 650M a=5 | 650M a=1 |
|---|---|---|---|---|
| rho(L, d) clean | **+0.426** | +0.252 | **+0.641** | **+0.777** |
| rho(L, d) production | +0.137 | +0.078 | +0.248 | +0.287 |
| rho(d, s_p) | +0.246 | +0.008 | +0.059 | +0.178 |
| rho(L, s_p) | +0.116 | +0.116 | +0.317 | +0.317 |

Spreads are large and the sign of `rho(d, s_p)` **flips by protein** (8M a=5: −0.52 to +0.72),
so the floor and the ordering are independent on average but not protein by protein.
Disattenuating the production value by the two scores' measured reliabilities puts the true
rho near 0.5 (8M) and 0.65–0.8 (650M).

### §73.2 4c — and the two findings are the same finding

Reliability of `d_p`, R=1 being production (one SDEdit draw per round). `nk` = normalised
top-k overlap on the **high-d tail**, the end theta declares ineligible.

| host | a | variant | R | ICC | rho(rep,rep) | nk10% |
|---|---|---|---|---|---|---|
| 8M | 5 | **per-position eps** | **1** | **0.203** | **0.208** | **0.087** |
| 8M | 5 | shared eps | 1 | 0.187 | 0.341 | 0.209 |
| 8M | 5 | shared eps | 4 | 0.461 | 0.627 | 0.423 |
| 8M | 1 | **per-position eps** | **1** | **0.103** | **0.121** | **0.030** |
| 650M | 5 | **per-position eps** | **1** | **0.440** | **0.379** | **0.234** |
| 650M | 5 | shared eps | 4 | 0.747 | 0.758 | 0.602 |
| 650M | 1 | **per-position eps** | **1** | **0.522** | **0.451** | **0.337** |

1. **At 8M `d_p` is LESS reliable than `L(h_p)`**, which §72.1 put at 0.231 normalised at
   k=10%: 0.087 at a=5 and 0.030 at a=1. ~90% of the eligibility decision would be the eps
   draw. The check's own instruction was to say so and reconsider; this says so.
2. **Across host and alpha the two checks trade off against each other.** Wherever `d_p` is
   reliable it is the loss again (650M a=1: nk10 0.337 **and** rho(L,d) 0.777); where it is a
   genuinely new statistic it is noise (8M a=1: rho 0.252, nk10 0.030). Neither cell of 4a's
   table is reached at either host — the method's two preconditions are **anti-correlated**.
3. **Why: the price has almost no dynamic range.** The correction displaces every position by
   about half its norm (d/||h|| = 0.509 at 8M, 0.483 at 650M, a=5) with a between-position
   **CV of 3.8%**. Between-position SD 0.56 against single-draw noise SD 1.04 — the quantity
   theta cuts is half the size of one measurement's error. This is §72's concentration
   argument, on the price rather than the loss.
4. **A global theta would partly threshold the PROTEIN, not the position.** Between-protein SD
   exceeds within-protein SD: 0.79 vs 0.56 at 8M (1.4x), 4.50 vs 4.05 at 650M. §3's
   calibration (theta = where X% of real residues are ineligible, one number per host) would
   make some proteins near-fully eligible and others near-fully ineligible at round 0, and
   rounds-survived would inherit that. A within-protein quantile avoids it and gives up the
   transfer-by-construction argument that motivated the global version.

### §73.3 4b — PARTIAL, by the rule written before the numbers

No run logs displacement, so it was recomputed from the 2026-12-10 trajectory runs'
per-round sequences (9,600 folded (sequence, round) rows, four mask fractions x both arms x
3 alphas x both directions, `--mask-selection random` throughout — "across rules" is **not**
tested). Within-round Spearman(d, pLDDT), which removes round index as a common cause:

| round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| rho | −0.039 | −0.080 | −0.132 | −0.151 | −0.184 | −0.200 | −0.204 | −0.192 | −0.192 | −0.198 |

Mean −0.157, same sign in both arms at every round, so by the preregistered rule
(|rho| >= 0.20 → PASS) this is **PARTIAL**: the design may proceed, and `pLDDT at stop` must
be read as the real outcome rather than assumed. Two riders:

- **pTM is not predicted at all** (within-round rho −0.02 to −0.10, pooled −0.049). The floor
  is a pLDDT surrogate only, and §19.2/§56 are the standing reminder that the two metrics
  disagree about this operator.
- **At round 0 the correlation is zero** (−0.039, p=0.23). The link appears only as the loop
  damages the sequence, so `d` reads "how far gone is this state", not "what would editing
  here cost". The arm gap barely moves when matched on displacement (−1.09 → −0.72 pLDDT),
  which is the favourable direction, but the raw gap is small enough that this is weak evidence.

### §73.4 The finding that most constrains the design, and the repair it implies

From 4b's own CSV, mean `d/||h||` by the row's alpha: **0.340 at a=0**, 0.358 at a=1, 0.556 at
a=5. **At a=0 there is no edit, so two-thirds of the a=5 "price of editing" is not the edit —
it is what SDEdit does to an untouched activation.** And across the loop the price is nearly
constant (0.4127 → 0.4223 from round 0 to 9) while pLDDT falls 71.9 → 61.6: **the quantity the
stopping rule watches barely moves while the thing it is supposed to protect collapses.** A
theta floor on this would rarely fire from state, and when it fired it would be firing on the
eps draw.

This is §13 finding 1 in a new place (the correction moves things on its own, so never quote
a raw corrected-vs-naive gap) and it has the same fix: **price the edit differentially, with
common random numbers** — `||C(E(h))-E(h)|| - ||C(h)-h||` on the SAME eps, the estimator
`paired_loss_delta` already uses for exactly this reason. That subtracts the corrector's own
displacement and leaves the edit's. It costs one extra pass per round and is untested; it is
the thing to measure before the arm table, not after.

**Status: not launched.** Arms A–F, the theta calibration, and the 650M/charge/instability
confirmations are all unstarted, per the stop condition.

### §73.5 The differential price, measured — right definition, wrong estimator, same flat curve

§73.4 ended with an untested repair: price the edit under common random numbers, so the
corrector's own displacement cancels. Run 2026-12-15 (jobs 50177524 = 4a/4c on both hosts
at alpha 5 and 1, 50179987 = 4b re-priced both ways). Every statistic of §73.1–§73.3,
recomputed for three scores with ONE eps row integrating the pushed and the unpushed
activation:

    d_p       = ||C(E(h_p)) - E(h_p)||     the raw price (§73.1/§73.2)
    d_base_p  = ||C(h_p) - h_p||           the corrector's own displacement
    delta_d_p = d_p - d_base_p             the price of the edit

**Wiring validated by construction.** At alpha=0 the push is the identity, so under a
shared eps the two integrations are the same computation: `max|delta| = 0.000e+00` over
3200 rows. The differencing is exact, not approximate.

**4a — the redundancy was `d_base`, and removing it inverts the sign.** Per-protein
Spearman against the 160-draw L, n=20:

| rho(L, .) clean   | 8M a=5 | 8M a=1 | 650M a=5 | 650M a=1 |
|-------------------|--------|--------|----------|----------|
| vs d              | +0.426 | +0.252 | +0.641   | +0.777   |
| vs d_base         | +0.285 | +0.285 | **+0.799** | **+0.799** |
| vs delta_d        | +0.117 | -0.112 | **-0.537** | **-0.466** |

§73.1's "at 650M the price is the loss again" was never about the edit: `rho(L, d_base)`
is +0.799, HIGHER than `rho(L, d)`. SDEdit displaces atypical positions further, which is
the entire correlation. Subtract it and the sign **inverts** — high-loss positions have a
LOWER marginal price for the edit. `delta_d` is also not a relabelling of `d`:
`rho(d, delta_d)` = +0.599 / -0.001 / -0.170 / -0.332 across the four cells. On 4a's own
terms the feasible set is an independent axis, with a sign nothing predicted.

**4c — and that is exactly why it is unreliable.** Normalised top-k on the high tail,
R=1 = production (compare §72.1's L: 0.231 / 0.202):

| nk10, R=1, per-position eps | 8M a=5 | 8M a=1 | 650M a=5 | 650M a=1 |
|-----------------------------|--------|--------|----------|----------|
| d                           | 0.087  | 0.030  | 0.234    | **0.337** |
| delta_d                     | **0.130** | 0.034 | 0.182  | **0.098** |

One fact, two readings. Where `d` looked reliable it was `d_base` carrying it, and
`d_base` is the component that is not about the edit; strip it and 650M a=1 falls 0.337 ->
0.098. At 8M the differential is modestly BETTER than the raw price (0.130 vs 0.087),
still far under the loss. CRN cancels the shared eps but differencing two norms adds
variance faster than it removes it (within_sd 1.04 -> 1.42 at 8M a=5). Shared eps + R=4
reaches 0.369 (8M) / 0.451 (650M) — measurable at 4x the forward cost, not at the one draw
per round the method would use.

Scale, for what theta would cut: `delta_d/||h||` = 0.178 / 0.016 / 0.191 / 0.013. **At
alpha=1 the price of the edit is ~1.5% of the activation norm** against the raw price's
~30%: at the small dose there is no price to threshold, the quantity is the corrector.
What the differential does buy is spread — CV 0.139 vs the raw price's 0.038 at 8M a=5.

**The flatness is intrinsic, not an artifact of including `d_base`.** The question §73.4
raised directly, measured within alpha x arm over the 9600 trajectory rows (round 0 -> 9):

| alpha | arm       | d_rel %   | tau    | delta_rel % | tau    | pLDDT %   |
|-------|-----------|-----------|--------|-------------|--------|-----------|
| 0     | naive     | +0.2      | +0.010 | 0 (exact)   | --     | -13.3     |
| 0     | corrected | +1.8      | +0.071 | 0 (exact)   | --     | -15.5     |
| 1     | naive     | +0.7      | +0.018 | +3.5        | +0.027 | -12.5     |
| 1     | corrected | +1.9      | +0.078 | +2.2        | +0.020 | -14.5     |
| 5     | naive     | +3.5      | +0.070 | +6.5        | +0.055 | -15.8     |
| 5     | corrected | +4.2      | +0.107 | +5.9        | +0.052 | -14.3     |

**`delta_d` rises 2-7% over ten rounds while pLDDT falls 12-16%, in every cell.** The
repair was the best available explanation for §73.4's flat curve and it does not explain
it. A floor on the differential price is as nearly blind to the trajectory's collapse as a
floor on the raw price.

**4b, the gate, is weaker on the differential.** Mean within-round rho(., pLDDT) = **-0.086**
for `delta_d` against `d`'s -0.157 on the SAME alpha>0 rows (so the comparison is not an
artifact of dropping alpha=0); pooled -0.091, pTM -0.035; both arms same sign, so still
PARTIAL by §73.3's preregistered rule, but further below the 0.20 bar. It is also
arm-asymmetric in a way the raw price is not: by round 9 the naive arm reads -0.201 while
the corrected arm reads **-0.048**, i.e. in the arm that actually runs the corrector the
differential barely tracks fold at all. The arm gap matched on `delta_d` is -0.93 pLDDT
against -1.04 raw (the raw price matched it to -0.63), so matching on the differential
equalises the arms LESS than matching on the raw price.

**Reading.** The differential is the correct definition of what the method meant by price,
and it fails on the two things the method needs. It is not reliable at one draw per round
at three of the four operating points, and it is flat along the loop, which was the
original reason to doubt a theta floor. The two surviving routes are a shared-eps R=4
price (nk10 0.37-0.45, 4x the forward cost on that step) and a within-protein quantile
instead of a globally calibrated theta (§73.2: between-protein SD exceeds within-protein
SD, so a global theta thresholds the protein) — neither free, neither measured against an
arm. **Status: still not launched.** Arms A-F, the theta calibration, and the
650M/charge/instability confirmations remain unstarted.

## §74 Six free checks on resid(L | pppl) — the premise does not survive the move to residues

Run 2026-12-15 (jobs 50181752 = checks 1/2/5/6 both hosts, 50181937 = checks 3/4 over the
9,600 trajectory rows). Scripts `adhoc_resid_site_checks.py`, `adhoc_resid_rounds.py`.
**Nothing launched.**

Two corrections to the framing, both handled rather than worked around:

* **§21.5's `resid` is a SEQUENCE-level statistic** — one loss and one pppl per generation,
  regressed across a run. A site rule needs it per RESIDUE, and a per-residue
  pseudo-perplexity exists nowhere in the record: `run_steering.pseudo_perplexity`
  (run_steering.py:1745) masks each residue one at a time and then averages the NLLs away.
  The new helper keeps that vector and **asserts** `exp(mean(nll))` equals production's
  scalar on the same sequence (8.618589 / 5.500218, exact), so this is a decomposition of
  the one definition, not an eighth copy of it.
* **alpha does not enter checks 1, 2, 5 or 6.** `L(h_p)`, `pppl_p`, `resid_p` and
  `s_p = cos(h_p, sigma*v)` are all read off the real protein BEFORE any push, so unlike
  §73's price none is a function of alpha. The alpha grid is empty there; one number per
  host, nothing to pool. (sigma = ±1 does flip `s_p`, so both directions are reported.)

### §74.1 Check 1 — there is no residue-level redundancy to remove

| per protein, n=20 | 8M | 650M |
|---|---|---|
| rho(L, pppl) **per residue** | **-0.007** | **-0.229** |
| rho(L, resid) | **+0.974** | **+0.934** |

§21.5's -0.589 is a correlation between SEQUENCES and it does not survive the move to
residues: the prior's per-residue opinion and ESM's per-residue likelihood are essentially
unrelated. So residualising removes nothing and **`resid` is `L` at rho = 0.93-0.97**. The
motivation — "isolate the part pppl does not already contain" — describes a redundancy
that exists only between sequences.

### §74.2 Check 2 — the site-rule route is closed by redundancy, not by noise

Normalised top-k overlap on the tail the rule selects, R=1 = production:

| | nk3 | nk10 | ICC | rho |
|---|---|---|---|---|
| 8M `L` shared-t | 0.146 | 0.163 | 0.107 | 0.238 |
| 8M **`resid`** | 0.144 | 0.160 | 0.192 | 0.236 |
| 650M `L` shared-t | 0.352 | 0.354 | 0.124 | 0.488 |
| 650M **`resid`** | 0.348 | 0.348 | 0.355 | 0.484 |

Not "near" L — identical to three decimals, because it is L. The prediction written before
the run (pppl is deterministic, so `resid` inherits all of L's noise and should land near
L, not above) holds, for a stronger reason than stated.

**One trap inside this, worth keeping.** `resid`'s ICC nearly triples (0.124 -> 0.355 at
650M) while every ranking statistic is unchanged: residualising per draw subtracts that
draw's intercept, which removes the between-draw level shift shared-t induces (within_sd
0.287 -> 0.137, between_sd untouched at 0.100). **ICC improves for a reason that cannot
help a site rule**, since a per-draw constant does not reorder positions. Had ICC been the
reported statistic this would have read as a win. The operative statistic is top-k overlap.

Same-run control: `L` shared-t at R=4 gives 0.342 (8M) / 0.532 (650M) at k=10%,
reproducing §72.1's 0.346 / 0.545 — the pipeline is the same one.

### §74.3 Check 3 — sequence-level `resid` is flat along the loop too

Within alpha x arm, round 0 -> 9, Kendall tau against round:

| cell | resid_pooled tau | resid_perprot tau | L_seq tau | pppl tau | pLDDT tau |
|---|---|---|---|---|---|
| a0 naive | -0.005 | -0.017 | -0.025 | +0.022 | **-0.133** |
| a1 corrected | +0.008 | -0.000 | -0.006 | +0.024 | **-0.141** |
| a5 naive | -0.027 | -0.014 | -0.060 | +0.059 | **-0.148** |
| a5 corrected | -0.015 | -0.022 | -0.046 | +0.053 | **-0.131** |

`resid` does not move, under either fit (pooled, §21.5's convention; per init protein,
§74's rule) — the two agree, so the ambiguity was immaterial. `L_seq` is flat as well,
which is §30 again. `pppl` rises +2.1..+6.2% with tau +0.022..+0.059, comparable to
`delta_d`'s +0.020..+0.055 and equally unusable. **Check 3 fails**, so by the spec's own
gating the stopping rule has to come from check 4's regression or not at all.

Presentational note: percentage change of a residual is meaningless (its mean is ~0 by
construction, which is why the script's % column prints values like -752%). Read tau and
the absolute levels, not the percentage.

### §74.4 Check 4 — R is a constant, and the constant is the whole budget

Oracle round per trajectory = the round maximising property gain subject to retaining that
trajectory's OWN round-0 pLDDT (pairing, not a pLDDT filter). Gated and ungated agree
throughout; ungated shown.

| alpha | arm | n_traj | **no qualifying round** | mean | sd | mode |
|---|---|---|---|---|---|---|
| 0 | naive | 160 | **96** | 4.80 | 2.88 | 2 |
| 1 | corrected | 160 | **88** | 5.08 | 2.99 | 9 |
| 5 | naive | 160 | **91** | 5.67 | 3.12 | 9 |
| 5 | corrected | 160 | **84** | 6.54 | 2.66 | 9 |

**In 53-61% of trajectories no round qualifies at all** — nothing in ten rounds gains
property while keeping the state's own round-0 foldability. Among those that do, the spread
is wide (sd ~3 rounds), so the oracle is not a constant.

But the constant-R baseline nearly matches it anyway:

| alpha | arm | best R | best-R gain | oracle gain | regret |
|---|---|---|---|---|---|
| 1 | corrected | **9** | 0.043 | 0.097 | 0.054 |
| 5 | naive | **9** | 0.093 | 0.135 | 0.042 |
| 5 | corrected | **9** | 0.195 | 0.243 | 0.048 |

Achieved gain rises monotonically in R in every cell and **the best constant R is the last
round available** (9, or 7-8 where the gain is near-zero anyway). Regret is 0.042-0.055
property units — about 20% of the oracle's gain at alpha=5, and ~90% of it at alpha=0 where
there is nothing to win. This is §75.2's front-loaded-damage/back-loaded-gain structure seen
from the other side, and it says the same thing: **spend the whole budget.**

And nothing predicts the oracle round except the fold itself. Spearman(signal at round 0,
oracle round): `resid` -0.32..+0.06, `L_seq` -0.28..+0.14, `pppl` -0.10..+0.35, `d_rel`
-0.21..+0.06, `delta_rel` -0.05..+0.24, composition -0.20..+0.18 — no sign is consistent
across the six cells. The one consistent predictor is **round-0 pLDDT itself** (-0.37 to
-0.45 in four of six cells), which is mechanical (a high starting pLDDT makes the constraint
harder to keep later) and requires folding, the expense the rule was meant to avoid.

### §74.5 Checks 5 and 6 — rho(L, s_p), and the intersection selects from the middle

**Check 5, rho(., s_p) per protein — first measurement of rho(L, s_p):**

| | mean | sd | range | n>0 / n<0 |
|---|---|---|---|---|
| 8M L vs s_p | +0.116 | 0.308 | -0.43..+0.65 | 13 / 7 |
| 650M **L vs s_p** | **+0.317** | 0.335 | -0.42..+0.76 | **17 / 3** |
| 650M pppl vs s_p | -0.169 | 0.206 | -0.46..+0.22 | 4 / 16 |

At 650M the loss and the relatedness score are positively correlated in 17 of 20 proteins,
so the intersection's two parents are not independent axes there. At 8M it is weak with the
sign flipping in 7 of 20 — the §73.4 pattern where a mean near zero hides flipping signs,
which is why the distribution is reported and not the mean.

**Check 6, the dry run** (both scores converted to badness first: relatedness is worst at
LOW cosine, the loss at HIGH value):

| host | dir | T% | k_final% | J vs score | J vs s_p | parent overlap (chance) |
|---|---|---|---|---|---|---|
| 8M | up | 1.0 | 9.6 | 0.100 | 0.200 | 0.075 (1%) |
| 8M | up | 10.0 | 33.6 | 0.190 | 0.228 | 0.129 (10%) |
| 650M | up | 1.0 | 17.4 | 0.133 | 0.083 | 0.000 (1%) |
| 650M | down | 10.0 | 24.7 | 0.330 | 0.288 | 0.202 (10%) |

No Jaccard exceeds 0.33, so the set is not either parent. But `k_final` is **10-17x the
budget at T=1%** and 25-40% of the protein at T=10%: to find T positions both rankings call
bad you must descend most of the way into both, so the selected set is built largely from
positions each parent ranks MEDIOCRE. Parent overlap runs at 1-2x chance, consistent with
check 5's rho. Formally this is the spec's "otherwise" box, but it is adjacent to the
`k_final ~ L/2` reading, and the intersection's structural argument (an empty pool giving a
stopping criterion for free) died with the floor in §73. **Not worth a cell**; §43's chord
verdict covers what remains.

### §74.6 Status

Closed: `resid(L | pppl)` as a site rule (§74.1/§74.2, by redundancy), `resid` as a
stopping signal (§74.3, flat), the symmetric intersection (§74.5). Established: rho(L, s_p)
is positive and non-trivial at 650M (which is what §75's S1 was built on), and **R is a
constant equal to the whole budget** (§74.4). Nothing launched.

## §75 Six candidates for site selection and stopping — the three free steps

Steps 1-3 of the §75 plan, all free (no GPU, no model, no generation): the S1 pre-check on
§74's per-protein correlations plus the finished 650M runs, and R1/R2/R3 over the 9,600
folded trajectory rows. **Nothing launched.** Scripts: `adhoc_s1_precheck.py`,
`adhoc_r_rules.py`.

### §75.1 S1's pre-check fails: the 650M inversion is not `s_p` contamination

S1 (`resid(L | s_p)`) is motivated only if `off_manifold`'s 650M foldability penalty is
driven by the loss's alignment with the property direction. Measured paired, per protein:
x = that protein's own rho(L, s_p) from §74 check 5, **signed for its own steering
direction** (run_steering.py:3087 draws `up` starts from `heldout` and `down` from
`heldout_high`, and s_p = cos(h, sigma*v), so a `down` protein's value is -rho_L_s_up --
using the unsigned column would scramble half the sample); y = mean pLDDT(off_manifold) -
mean pLDDT(random) for that protein, in the CORRECTED arm, at matched alpha, on the 1B
prior. Six matched run pairs, 22 (cell, alpha) cells, 12 of the 20 proteins present in both.

    mean Spearman(rho(L, s_p), off_manifold penalty) = +0.106  (sd 0.259, -0.413..+0.748)
    cells with S1's predicted NEGATIVE sign: 7/22
    mean penalty over cells: -2.06 pLDDT

The sign is **positive on average -- the opposite of S1's prediction** -- and one cell of
22 reaches p<0.05 (r8_t4_a7 at alpha=0.5, p=0.005), which is what 22 tests produce by
chance. **S1 loses its motivation and is not run.** This also agrees with the
counter-evidence already on record: at 650M `relatedness` costs only ~-0.8 pLDDT while
`off_manifold` costs ~-4.5, and contamination cannot make the contaminated rule worse than
its source.

Incidental, and worth keeping: the per-protein penalty is unstable across cells, from
+2.95 to -11.00 pLDDT, so §56's -3.69 is one point in a wide spread, not a constant.

### §75.2 R1's premise is refuted, and inverted in all six cells

R1 assumed marginal gain decays while marginal damage stays roughly constant, so that a
crossing exists. Per trajectory, per round, mean over 160 trajectories per cell, early
(rounds 1-3) vs late (7-9):

| cell | gain 1-3 | gain 7-9 | ratio | dmg 1-3 | dmg 7-9 | ratio |
|------|----------|----------|-------|---------|---------|-------|
| a0 naive | 0.0065 | 0.0096 | **1.47** | 1.502 | 0.772 | **0.51** |
| a0 corrected | 0.0090 | 0.0164 | 1.82 | 1.360 | 1.137 | 0.84 |
| a1 naive | 0.0055 | 0.0117 | 2.12 | 1.482 | 0.677 | 0.46 |
| a1 corrected | 0.0232 | 0.0295 | 1.27 | 1.663 | 0.659 | 0.40 |
| a5 naive | 0.0265 | 0.0407 | 1.53 | 1.702 | 0.694 | 0.41 |
| a5 corrected | 0.0570 | 0.0790 | **1.39** | 1.940 | 0.325 | **0.17** |

**Marginal gain RISES (1.27-2.12x) and marginal damage FALLS (to 0.17-0.84x), in every
cell.** The decoding loop pays its foldability up front and earns its property later. A
marginal cost-benefit rule on these curves fires at round 0 or 1 at every exchange rate
tried (lambda = 0.01-0.2 pool-SD per pLDDT point, median crossing round 0-1, 'never' 0-8%)
-- i.e. it says *do not edit at all*, which is degenerate, and it says so because round 1
is the single most expensive round in the trajectory.

Read the other way, the same two curves are the argument for the opposite policy: within
these ten rounds, **more rounds is the cost-benefit answer, not fewer.** That is §29's
incidental finding (rounds 10->30 cost no further foldability while efficacy keeps growing)
reproduced per round and per trajectory, at r10, on 160 trajectories per cell instead of a
group mean. **R1 is discarded as a stopping rule** and is retained only as this measurement.

### §75.3 R2 and R3 never fire

Both calibrated against the contrast file's own 80 real held-out proteins. R2's threshold
(L1 distance between the sequence's AA-frequency vector and the real mean) is set exactly
as the gate was -- the cut that rejects 3 of 80 real proteins, L1 = 1.0559. R3 is the
gate's own signed margin,

    m(seq) = min( (n_unique - 8)/8, (12 - max_run)/12, (0.30 - max_frac)/0.30 )

with `m < 0` asserted to agree with `is_degenerate_sequence` on all 9,680 sequences (rows +
real), so the continuous extension IS the gate and not an eighth copy of it.

| | round 0 | round 5 | round 9 | never fires |
|---|---|---|---|---|
| comp. distance (a5 corrected) | 0.4587 | 0.4439 | 0.4569 | **97.5%** |
| gate margin (a5 corrected) | 0.4907 | 0.4855 | 0.4600 | **96.9%** |
| fraction degenerate | 0.025 | 0.025 | 0.031 | -- |
| pLDDT | 71.5 | 62.6 | 61.3 | -- |

Neither moves. Composition distance is flat to the third decimal while pLDDT falls ~10
points; the degenerate fraction sits at 2.5-3.1% at EVERY round, which is the gate's
calibrated rate on our output (2.9%) and does not grow with editing. As stopping rules both
fire in 2.5-5% of trajectories, i.e. they select the few that were already degenerate
rather than detecting degradation. **R2 and R3 are discarded.**

This is the fourth statistic in a row to be flat along the loop (d, delta_d, sequence-level
resid and L_seq per §74.3, now composition and complexity) while pLDDT falls
12-16%. The pattern is now strong enough to state as a finding in its own right: **what the
decoding loop destroys is not visible in composition, in complexity, or in the prior's
price -- it is visible only in the fold.** Any stopping rule on this branch has to either
fold (expensive, and the honest option) or be abandoned in favour of a constant R.

Incidental: the gate rejects 2/80 of THIS pool's real proteins (median margin +0.535),
against the 3/80 quoted from the earlier calibration set -- a different 80 proteins, not a
contradiction, but quote the set with the rate.

### §75.4 Status

Closed by these three steps: **S1** (no mechanism), **R1**, **R2**, **R3** (none fires).
Unlaunched and now unmotivated: step 4 (S1 as a score). Still open and still the plan's own
ordering: **S2** (the displacement's direction, a scoring pass) and **S3** (`L` with
shared-t in an arm, 1-2 cells) -- S3 remains the one candidate with a credential in the
right job, and its fix has never been measured in an arm.

## §76 S3 — `off_manifold` with shared-t, in an arm: the fix is real and it does not convert

Run 2026-12-15 (jobs 50184143 = 8M, 50184700 = 650M, 50185471 = fold of both). The §72 fix
is now in production as `--density-shared-t`, OFF by default, with
`tests/test_shared_t_identity.py` pinning the default path byte-for-byte against the
pre-flag body (including the generator's post-call state) and the launcher running that
test before the cell.

**The cell.** An exact re-run of a cell already on disk, so the estimator is the only
difference: r10, mask-fraction 0.025, alphas 0/1/5, both arms, both directions, 20
held-out starts, t_start 0.7, seed 0, gibbs, 1B prior, `--n-repeats 4` (production).
f = 2.5% is where §72.1's reliability gap is widest (0.343 vs 0.200 at 8M; 0.542 vs 0.228
at 650M) and the closest grid point to the ~3% operating budget. Parents:
`..._off_manifold_gravy_r10_f2.5_n20_{8m1b_prior1b,650m1b}` and their `random` counterparts.

**The flag did change the selection.** Across the 120 matched (init, alpha, arm) cells per
host, **0% of final sequences are identical** to the per-position-t parent, at both hosts.
Whatever follows is the estimator's doing, not a null operation.

### §76.1 Efficacy (steering_attributable, never the raw gap)

| host | alpha=5 corrected | parent | **shared-t** | random |
|---|---|---|---|---|
| 8M | attributable divergence | +0.4024 | **+0.5587** | +0.4630 |
| 650M | attributable divergence | +0.2197 | **+0.2158** | +0.3714 |

At 8M the fixed selector gains **+39% efficacy over its own parent** and, unlike the
parent, lands above `random`. At 650M it is unchanged (0.216 vs 0.220) and `random` still
dominates both by a wide margin. One cell, n=20/19 per direction: a direction, not a result.

### §76.2 Foldability — null at both hosts

Paired per (init, direction, alpha, arm); gated and ungated agree throughout (the gate
fires on exactly one init, 2.5%, in every cell of every run, so it is one degenerate
starting protein and not a treatment effect).

| host | alpha | arm | contrast | delta pLDDT | +-SE | p |
|---|---|---|---|---|---|---|
| 8M | 1 | corrected | shared-t - random | **+3.29** | 1.63 | 0.026 |
| 8M | 1 | corrected | shared-t - parent | +1.96 | 1.14 | 0.179 |
| 8M | 5 | corrected | shared-t - parent | **-2.28** | 1.75 | 0.858 |
| 8M | 5 | corrected | shared-t - random | -0.05 | 2.25 | 0.858 |
| 650M | 0 | naive | shared-t - parent | +2.14 | 1.07 | **0.008** |
| 650M | 5 | corrected | shared-t - parent | -0.70 | 1.30 | 0.590 |
| 650M | 5 | corrected | shared-t - random | **-3.70** | 1.56 | 0.112 |

Nothing passes §29's preregistered p<0.01 bar except **650M alpha=0 naive**, which is the
cell with no steering at all -- a decoder-noise contrast, not a method result. Every other
margin is under the 2.31 between-run SD (§62) or the wrong sign. pTM moves nowhere
(-0.043..+0.022).

**At the operating point the fix does not pay.** 8M alpha=5 corrected is -2.28 against its
own parent while its efficacy is +39%: one axis moves, the other does not, which is exactly
the §41 criterion failing. And **the 650M inversion does not resolve** -- shared-t is still
-3.70 pLDDT against `random` there, the §56 penalty intact.

### §76.3 Reading

The estimator fix is real where it was measured (§72/§72.1: 0.20 -> 0.34/0.54 reproducible
selection, Spearman +0.938 confirming the same ranking at lower variance) and it reaches
the generation (0% identical sequences). It does not convert into either axis of
`docs/figures/ablation_2x3.png` at this cell. Three readings, in decreasing confidence:

1. **The selector's problem was never only its noise.** §42.1/§45 found all fifteen rules on
   one cell of the landscape; §49 found `gain` null at every round count; §29 found the
   selection half round-count-specific and reversing at r1. A 1.7-2.4x more reliable version
   of one of those rules landing in the same place is consistent with the axis being
   saturated for reasons that are not estimator variance.
2. **The 8M efficacy direction is worth one confirmation and no more.** +39% at alpha=5 with
   a pLDDT cost inside noise would be a trade-off, not a win, and §49 already measured
   `off_manifold` as never differing from random on efficacy -- this cell disagrees with
   that, which is itself a reason to replicate before believing either.
3. **shared-t keeps its status as a measurement contribution, not a performance one.** It is
   what makes a flow-matching prior usable as a per-position ranker at all (R* = 81.8/71.4
   repeats otherwise needed for ICC >= 0.9, against production's 4). That claim stands on
   §72/§72.1 and does not need this cell. Reporting it as a win here would be unsupported.

**Status.** S3 measured and null on foldability at both hosts. S2 (the displacement's
direction under shared eps) remains the only unrun candidate from §75. No arm of the
feasible-set design was ever launched.

## §77 §76's cell read at MATCHED EFFICACY: the fix is not a cost at 8M, and the 650M inversion sharpens (2026-12-16)

Free re-read of the three runs per host already on disk, no GPU:
`scripts/adhoc_s3_matched_efficacy.py`.

**Why the re-read.** §76 reported the two axes at fixed alpha: efficacy at alpha=5 and
pLDDT per alpha. But shared-t steers **39% harder at the same alpha**, so its fold numbers
were being read at a larger perturbation than its parent's. alpha is an input; efficacy is
what the two rules differ on. §38.3/§39.1 already settled that the defensible comparison on
this branch is foldability **at a given property change**, and §76 did not contain it.

**Method.** Each (rule, arm, host) has three alphas -- 0, 1, 5 -- hence a three-point curve
in (attributable efficacy, pLDDT), with alpha=0 pinned at efficacy 0 by construction (every
row differenced against its own arm's alpha=0 row on the same init, §13 finding 1; `down`
sign-flipped). The curve is linearly interpolated and read at targets of 50 / 75 / 99.9% of
the **lowest reach among the three rules**, so no rule is extrapolated. Intervals: coherent
bootstrap over the 39 (gated) / 40 (ungated) paired (init, direction) cells, one resample
applied to all three rules at once. Gated and ungated agree throughout; the gated numbers
are quoted.

### §77.1 8M corrected -- the alpha=5 cost disappears

Curves (efficacy / pLDDT at alpha 0, 1, 5):

| rule | a=0 | a=1 | a=5 | reach |
|---|---|---|---|---|
| parent (per-position t) | 0 / 68.53 | +0.067 / 67.82 | +0.201 / 68.22 | +0.201 |
| **shared-t** | 0 / 70.56 | +0.053 / 69.83 | **+0.279** / 65.89 | **+0.279** |
| random | 0 / 68.43 | +0.036 / 66.30 | +0.230 / 66.03 | +0.230 |

At matched efficacy, pLDDT, 95% CI:

| target | shared-t - parent | shared-t - random | parent - random |
|---|---|---|---|
| 0.101 | **+1.06** [-0.80, +3.02] | +2.70 [+0.02, +5.78] | +1.64 [-1.28, +5.14] |
| 0.151 | **+0.06** [-1.89, +1.77] | +1.94 [-0.84, +5.09] | +1.88 [-0.92, +5.32] |
| 0.201 | **-0.92** [-3.49, +1.35] | +1.18 [-2.12, +4.81] | +2.06 [-1.07, +5.81] |

pTM moves nowhere: shared-t - parent is -0.01 / -0.01 / -0.02, shared-t - random +0.01 at
every target.

**§76's -2.28 pLDDT at alpha=5 is a perturbation-size artifact.** Matched on efficacy the
same contrast is +1.06 / +0.06 / -0.92 with every interval covering zero. The amended
reading of the cell is "one axis moves, the other is **null**", not "the other is paid for".
That is a different verdict from §76.2's and it replaces it **for 8M only**.

It does **not** make shared-t a win, and §76.3 reading 2 stands unchanged: the +39%
efficacy is one cell that disagrees with §49, and it needs a replication before it is
believed. What changed is only the price attached to it.

The margin against `random` is positive at all three targets, but **the parent's is too**
(+1.64 / +1.88 / +2.06) and every one of the six values is under the 2.31 pLDDT between-run
SD (§62). That margin is the density rule's, not the estimator's.

### §77.2 650M corrected -- random dominates on BOTH axes

| rule | a=0 | a=1 | a=5 | reach |
|---|---|---|---|---|
| parent | 0 / 68.36 | +0.024 / 69.44 | +0.111 / 66.59 | +0.111 |
| shared-t | 0 / 69.76 | +0.016 / 70.33 | +0.109 / 65.98 | +0.109 |
| **random** | 0 / 71.18 | +0.099 / 70.19 | **+0.187** / 69.70 | **+0.187** |

| target | shared-t - parent | shared-t - random | parent - random |
|---|---|---|---|
| 0.054 | +0.10 [-2.70, +2.69] | -2.21 [-5.94, +1.01] | -2.30 [-5.02, +0.53] |
| 0.081 | -0.31 [-2.95, +2.19] | -2.95 [-6.57, +0.42] | -2.61 [-5.35, +0.02] |
| 0.108 | -0.60 [-3.26, +2.07] | **-3.45** [-7.02, **-0.29**] | **-2.80** [-5.55, **-0.35**] |

**The inversion does not resolve under matched efficacy; it gets worse.** At 650M `random`
reaches MORE efficacy and MORE foldability than either density rule -- simultaneous
dominance on both axes, which no 8M cell shows -- so there is no trade-off reading
available here at all. pTM agrees: parent - random is -0.03 / -0.04 / -0.04 with the
interval excluding zero at **all three** targets, making this one of the few cells on this
branch where pLDDT and pTM say the same thing about this operator (contrast §19.2, §56).

shared-t - parent is within +-0.6 pLDDT and 0.00 pTM at every target: at 650M the estimator
fix neither helps nor hurts.

### §77.3 The caveat that limits all of it

With alphas 0 / 1 / 5 the segment carrying the top target is 1->5, so the highest target is
a **linear read of a curve known not to be linear in alpha**. The script prints each rule's
three raw points beside every interpolated value for exactly this reason, and refuses a
target above a rule's reach instead of extrapolating. The lowest target (0.101 at 8M, 0.054
at 650M) sits mid-segment and is the least model-dependent of the three; the ordering of the
verdicts is the same at all three in both hosts.

**Status.** §76.2's foldability verdict is **amended at 8M** (cost -> null at matched
efficacy) and **strengthened at 650M** (the §56 penalty survives the re-read and now carries
pTM with it). Nothing here touches the selection axis's saturation or GPS-0's §49 standing.

## §78 PREREGISTRATION -- ACCEPT/REJECT: the prior as a decoder acceptance rule (2026-12-16, written before any numbers)

Every rule the selection axis has carried predicts **where** to edit, and §76/§77 close the
last open question on that axis without moving it. Accept/reject is the one live candidate
that is not on it: it proposes no site, it scores a substitution **after** it has been made,
by re-embedding the edited sequence and reading the prior's loss. The decoder proposes; the
prior accepts or rejects.

**Why it is not just a sixteenth rule, and the connection that raises its value.** §52
located the beam decoder's efficacy ceiling in its **acceptance**: edits are accepted by
`ΔPLL`, which vetoes precisely the extreme substitutions the pushed marginals propose, and
that is why the beam steers ~9x less than Gibbs. §52's own preregistered unblocking
condition (b) was "a beam whose acceptance is not `ΔPLL` alone, since that objective is what
caps the efficacy". **Accepting by the prior instead of by the host is literally that
condition.** So the two surviving candidates on this branch -- the feasible set (§73) and
GPS-D's missing acceptance (§52, §44) -- converge on the same measurement, which is the
argument for running this check before GPS-D rather than after.

**The structural reason it is worth measuring at all after §72/§73 both failed on noise.**
Those two rules compare *positions*, which differ in length-normalisation, identity and
context, and each position is scored on its own (t, eps) draw. The candidates at ONE site
are the same protein at the same length one substitution apart, so **one (t, eps) row scores
all of them** -- common random numbers, the estimator `paired_loss_delta` exists for. The
noise that put `off_manifold` at ~0.20 signal (§72.1) and `d_p` at 0.087 (§73.2) is *shared*
here and cancels in the contrast. Whether that is enough is the measurement, not an
assumption.

### §78.1 The three gates, and the stop condition

`scripts/adhoc_accept_reject_checks.py`, launched by
`launchers/submit_adhoc_accept_reject.sh`. Both hosts, 1B prior, gravy, alpha 5 and 1,
t_start 0.7, the same 20 held-out proteins as §72/§73, 8 interior sites per protein sampled
**uniformly** (accept/reject is not a site rule; drawing sites from a selector would entangle
the two axes this check exists to keep apart), 19 candidate substitutions per site, 16 draws.
`ΔPLL` comes from `_steered_marginal_matrix` under the production push + correction, so it
is the acceptance the real decoder uses, not a proxy.

- **A1 -- is there anything to accept ON?** Between-candidate SD of the prior's score at a
  site against the **CRN-paired** noise SD (the unpaired single-draw SD is printed beside
  it to show what the pairing buys). **PASS needs SNR = between/paired > 1.** This is the
  stop condition: A1 failing ends the design, as §73.2's concentration finding should have
  ended the feasible set before its arm table was written.
- **A2 -- is it the host again?** Per-site Spearman(loss, `ΔPLL`) over the candidates.
  §21.5 measured -0.589 between loss and pseudo-perplexity at the sequence level, so
  near-redundancy is the expected failure, not a remote one. An acceptance that reproduces
  `ΔPLL`'s ranking cannot lift `ΔPLL`'s ceiling by construction.
- **A3 -- does it admit what `ΔPLL` vetoes?** Normalised overlap between the prior's accept
  set (lowest loss, k = 3/5/8 of 19) and `ΔPLL`'s, the share of the prior's accept set drawn
  from `ΔPLL`'s bottom half, and the property gain each set carries
  (`sigma*(w[a] - w[x_k])` from the registry's own `substitution_weights`, exact and free
  for a compositional property). **PASS needs a DIFFERENT set (overlap near chance) AND
  `gain_prior > gain_host`.**
- **The null A3 must also clear: rho(loss, property gain).** If the prior simply prefers
  hydrophobic residues then "accept by the prior" is "accept by the property" and the prior
  is decorative -- §53's warning about mu, in a new place. A high positive rho there voids
  an A3 pass whatever the overlap says.

Also recorded, because it is §52's premise in this cell's own numbers rather than on faith:
**rho(`ΔPLL`, property gain)** -- the claim that the host vetoes what the push wants.

**Scope.** Dispersion, redundancy and disagreement only. Nothing in this check can say
accept/reject helps, and no arm follows from it automatically. Absolute loss stays banned
as a quality metric (§19.3); what is used here is a **within-site paired ranking**, which is
the one use that ban leaves open.

## §79 ACCEPT/REJECT measured: the prior ranks substitutions, agrees mildly with the host, and prefers the ones the steering does not want -- DISCARDED (2026-12-16)

Run 2026-12-16, job 50219760 (both hosts x alpha 5 and 1, one acc_debug job, ~17 min):
`scripts/adhoc_accept_reject_checks.py` under §78's gates, 160 sites on 20 held-out
proteins per host, 19 candidate substitutions per site, 16 draws, 1B prior, gravy, up.

**An internal consistency check first, because it is also a scope statement.** Every column
that depends only on the prior is byte-identical between alpha=5 and alpha=1. That is
correct and it is what the method is: the candidate's score is the prior's loss on the
**re-embedded edited sequence**, which never sees the push. Only the `ΔPLL`-dependent
columns move with alpha. So accept/reject is alpha-free by construction -- an advantage over
every rule on the selection axis, and the reason its failure below is not a dose artifact.

### §79.1 The three gates

`sharedt` variant, site-level score (the one the rule would use), with the per-site
distribution behind each mean:

| gate | 8M | 650M |
|---|---|---|
| **A1** SNR = between-candidate / CRN-paired noise | **0.72** (median 0.64, 15% of sites > 1) | **1.28** (median 1.16, 64% > 1) |
| between-candidate SD | 0.0515 | 0.0272 |
| CRN-paired noise SD | 0.0705 | 0.0214 |
| unpaired single-draw SD | 0.2332 | 0.2704 |
| **A2** rho(loss, `ΔPLL`) | **-0.308** (86% of sites negative) | **-0.221** (69%) |
| **A3 null** rho(loss, property gain) | +0.075 (54%) | **+0.259** (72%) |
| **A3** gain(prior accept) - gain(host accept), k=5 | **-0.264**, p=0.18 | **-0.993**, p=8.2e-08 |
| rho(`ΔPLL`, property gain) -- §52's premise | **-0.016** | **-0.000** |

**A1 is host-dependent and fails where the method would be cheapest.** At 8M the spread
between the 19 candidates at a site (0.0515) is *smaller* than the error bar on a
candidate-vs-candidate contrast (0.0705), at only 15% of sites above 1. At 650M it clears,
at 64% of sites. Note what the pairing bought: 0.2332 -> 0.0705 at 8M, a 3.3x noise
reduction that §72/§73 could not have, because there the compared objects were different
positions and could not share a draw. **It is still not enough at 8M.** CRN was the
structural argument for running this check at all (§78), and it works -- it is just not
large enough to lift a quantity this concentrated.

**A2 passes on magnitude and that is the wrong thing to be glad about.** |rho| = 0.22-0.31
is well under §21.5's -0.589, so the prior is not `ΔPLL` relabelled. But the sign says
*mild agreement*: low loss goes with high `ΔPLL`, at 86% / 69% of sites. The share of the
prior's accept set drawn from the host's vetoed half is 0.32-0.34 against a chance of 0.50 --
the prior accepts **less** of what the host vetoes than a coin would. An acceptance that
agrees with `ΔPLL` weakly cannot lift `ΔPLL`'s ceiling; it can only blur it.

**A3 fails, in the direction opposite to the preregistered pass, and significantly at
650M.** The prior's accept set carries *less* property gain than the host's at every k and
both hosts (k=3: +0.216 vs +0.817 at 8M; **-0.763 vs +0.600** at 650M), and at 650M it is
below the all-candidate mean of +0.400 outright, with rho(loss, gain) = +0.259 at 72% of
sites. **The prior ranks the substitutions the steering wants as more off-manifold.**
Accepting by the prior would make a beam steer *less*, which is the exact opposite of §52's
unblocking condition (b).

### §79.2 §52's premise does not appear in this measurement

rho(`ΔPLL`, property gain) is **-0.016 / -0.000** across hosts and alphas: in the steered,
corrected marginal matrix the host shows no rank-level preference against the substitutions
the push wants. §52's mechanism -- "`ΔPLL` vetoes the extreme substitutions the pushed
marginals propose" -- is not visible here.

**This does not refute §52 and must not be quoted as doing so.** Two reasons, both
structural: the veto could act through the *level* of `ΔPLL` (all hydrophobic substitutions
being low-probability in absolute terms, so the beam's global top-B never reaches them)
rather than through its ranking *within* a site, which is the only thing measured here; and
this is a one-step measurement on natural starting proteins, not a state 30 edits into a
beam trajectory. What it does establish is that the within-site rank veto is not the
mechanism, so a per-site acceptance swap cannot be the fix.

### §79.3 One tension worth leaving open

The prior's loss penalises hydrophobic substitutions on a re-embedded sequence (+0.259 at
650M), while the SDEdit correction's own drift *adds* hydrophobic residues (§13 finding 1:
Leu +5.9pp, Val +5.4pp at alpha=0). Those are two different objects -- a ranking of
re-embedded sequences against a compositional bias in the operator's output -- and §19.3
already measured that only ~5% of the activation-space gap survives re-embedding. Still,
they point opposite ways on the same amino acids, and nothing here explains it. Not a
contradiction to resolve in this section; a thing to check if either number is ever used
for anything.

**Status: DISCARDED** under §78.1's stop condition. No host passes all three gates; the one
that passes A1 fails A3 significantly, and the failure direction is the same at both hosts.
No arm, no beam variant, no build. GPS-D's acceptance remains unsolved and is **not**
solvable this way; §52's condition (b) stands open with one less candidate.

What survives as a positive measurement: **CRN across candidates at a site is a 3.3x noise
reduction** over the per-candidate draw, which is the largest estimator improvement measured
on this branch (§72's shared-t was 1.7-2.4x) and is available to any future per-substitution
quantity. Like shared-t (§76.3) it is a measurement contribution and not a performance one.

## §80 PREREGISTRATION -- GPS BY ACCEPTANCE: push and correct all L, keep only what came out on-manifold (2026-12-16, written before any numbers)

Proposed 2026-12-15, to be written up as "§76" -- that number was taken by S3 the same day,
so the candidate lives here. Its instruction to run the feasibility check "before S3" is
likewise overtaken: S3 ran (§76) and was re-read at matched efficacy (§77).

**The idea.** Every site rule on this branch tries to PREDICT which position will be a good
edit before making it: fifteen rules, plus `d_p`, `delta_d` and `resid`, all null, on the
line, or closed. This one does not predict.

    per round:
      push alpha*v at ALL L positions
      correct all of them through the prior (SDEdit)
      decode all L
      ACCEPT the rewrite only at the m positions that came out most on-manifold
      revert the rest

Selection moves from **before** the edit to **after** it -- the prior as a post-hoc ranker
over edits that have already happened, which is the one mode §31 supports. Structurally it
is a Metropolis-style acceptance with the prior as the energy, an algorithmic shape rather
than a reweighting of two scores, and it replaces the budget knob cleanly: B stops being set
by T and becomes set by m, so the budget is spent on edits that *turned out* well.

**Why it is motivated.** §63.2 measured the push-all-L scope as a real effect: +0.102 +-
0.030 dGRAVY at a cost of -3.12 +- 0.99 pLDDT and -0.038 +- 0.017 pTM. It is the only
positive on the scope axis and the only measured positive outside the correction itself.
Acceptance is the mechanism that could recover the -3.12: keep the subset of the L edits
that turned out well.

### §80.1 Three hazards, each with a measured precedent

- **H1 -- the acceptance score may have no between-position spread.** §73.2: the corrector
  displaces every position by about half its norm (d/||h|| = 0.509 / 0.483) with a
  between-position **CV of 3.8%**. After correction all positions are about equally
  on-manifold, so ranking by the corrector's displacement is ranking a near-constant. The
  alternative is the **re-embedded** activation's loss per position, which is a real
  quantity and has never been measured per position. The adjacent negative, cited rather
  than buried: after re-embedding the finished sequences the corrected arm is no more
  on-manifold than the naive one under either steering method (§19.3, sequence level).
- **H2 -- the acceptance must not be likelihood-based.** §52: the beam accepts by `dPLL`,
  which vetoes exactly the extreme substitutions the pushed marginals propose, leaving it
  steering ~9x less than Gibbs across its whole measured envelope. The energy has to come
  from the prior, not the host.
- **H3 -- the prior may carry the same veto as the host** (added 2026-12-16; the design
  predates §79 by a day). §79 measured, on exactly this score type -- the loss of a
  re-embedded edited sequence -- that the prior ranks the substitutions the steering wants
  as MORE off-manifold (rho(loss, gain) = +0.259 at 650M, 72% of sites; its accept set
  carries -0.993 less property gain, p=8e-08) and that it AGREES mildly with `dPLL`
  (rho = -0.308 / -0.221). If that carries from ranking substitutions to ranking positions,
  accepting the m most on-manifold rewrites **discards the successfully steered ones**, and
  H2's failure mode arrives through the prior instead of the host. H3 is why a pass on H1 is
  not by itself a pass.

### §80.2 The check, and the decision rule

`scripts/adhoc_acceptance_spread.py`, launched by
`launchers/submit_adhoc_acceptance_spread.sh` (job 50221436). One round, both hosts at
the 1B prior, alpha in {1, 5}, gravy up, t_start 0.7, the same 20 held-out proteins as
§72/§73/§79, 32 shared-t loss draws per position. No multi-round generation, no folding, no
arm.

**Three definitions of "decode all L", all measured, because the choice is not obvious and
a wrong guess fails the check for a reason that is not its own:**

- `maskall` -- every interior position masked, all resampled from ONE forward. Cheap, and
  what the arms would run, but the LM head then reads no residue context at all.
- `indep` -- each position masked on its own, as if it were the only edit this round
  (`_steered_marginal_matrix`, the beam's machinery), every position taking the rewrite it
  would get. L times the cost.
- `indep_nocorr` -- the same with the push but **no correction before decoding**: steer each
  position, assemble the fully steered sequence, and leave the correction to act afterwards.
  `indep` corrects inside the marginal matrix, which is the production operator; this asks
  whether a score exists at all when the corrector has not already flattened the positions
  it would rank, which is H1's mechanism. The pair is the measurement.

Scores per position: `d_p` (the §73 price, included so its failure is on the record),
`L_new` (loss of the rewritten sequence's re-embedded activation at p), and `dL = L_new -
L_old` under common random numbers. Spread per protein, **never pooled** (§72's ICC point;
§73.2's between-protein SD exceeds the within-protein one). Reliability per §72 with
**shared-t**, since the production estimator is ~1/4 signal and the check would otherwise
fail for the estimator's reason. **Top-k overlap on the LOW tail** -- the positions
acceptance KEEPS -- which is the opposite end from §73's theta.

| result | reading |
|---|---|
| no score clears the 3.8% CV and L's shared-t reliability (nk10 = 0.34 at 8M / 0.54 at 650M) | H1 holds, the candidate does not exist |
| re-embedded `L` has spread **and** reliability near those numbers | the candidate exists -> build the acceptance step, run arms A-D |
| spread but poor reliability | the `delta_d` failure again (nk10 0.130 / 0.098); spend no cell |
| **H1 clears but rho(score, achieved gain) is positive** | acceptance discards the steering's own wins; not a pass |

### §80.3 The arms, if it clears

8M, gravy, corrected arm, both directions, fold everything, m set so B matches the existing
cells.

| | push | accept | role |
|---|---|---|---|
| A | masked T only | all | the current GPS base |
| B | all L | all | §63.2's push-all cell, already measured -- the reference |
| C | all L | top m by the prior | **the method** |
| D | all L | m at random | the control: acceptance is doing the work, not the smaller budget |

**D is not optional.** Accepting fewer edits improves foldability for free, so C is compared
against a random acceptance of the same size, never against B -- the same matched-budget
discipline the branch applies to selection. Per cell: divergence differenced against the
arm's own alpha=0, pLDDT and pTM, degenerate fraction, and B computed from the generations
rather than from m.

**Constraints.** No new GLP training. Unique `--exp-name`. Never pool over alpha (§51).
Per protein, never pooled. Gated and ungated. Single-seed pLDDT margins under ~3 are
directions (§62). R stays the full budget -- §74 check 4 and §75.2 leave no stopping rule to
add here. And one thing that must be said rather than left to look wrong: **the acceptance
happens inside the loop on a prior score, which is not the banned move.** §13 finding 4 bans
filtering ROWS of the output on an outcome metric; this selects positions during generation
on a quantity that is not an outcome. It resembles the banned move and is not it.

## §81 §80's check, measured: H1 clears, and the score that survives is the PAIRED one -- a narrow pass at 8M only (2026-12-16)

Run 2026-12-16, job 50221436 (both hosts x alpha 5 and 1 x three rewrite definitions, one
acc_debug job, ~30 min), 20 held-out proteins, 32 shared-t draws per position, per protein
throughout. Applying §80.2's rule as written, which gives a split verdict.

### §81.1 H1 -- the re-embedded loss has spread; the price does not

Between-position CV within a protein, averaged over the 20 (the number to beat is §73.2's
**3.8%**):

| rewrite | 8M a=5 | 8M a=1 | 650M a=5 | 650M a=1 |
|---|---|---|---|---|
| `price` (any mode -- it is pre-rewrite) | 0.043 | 0.071 | **0.033** | 0.073 |
| `L_new` maskall | 0.061 | 0.072 | 0.064 | 0.090 |
| `L_new` **indep** | **0.109** | 0.111 | **0.127** | 0.136 |
| `L_new` indep_nocorr | **0.124** | 0.129 | **0.140** | 0.141 |

**The price fails as §80.1 predicted and §73.2's 3.8% replicates almost exactly** (0.033 at
650M alpha=5, independently measured on a different pass). The re-embedded loss clears it by
2-4x, so **H1 does not hold for `L_new`**: there is between-position spread to rank.

The spread is **ordered by how much the corrector touched the positions before the score saw
them** -- maskall 0.06, indep 0.11-0.13, indep_nocorr 0.12-0.14 -- which is H1's own
mechanism, confirmed rather than assumed.

### §81.2 Reliability -- `L_new` lands in the `delta_d` cell, `dL` does not

Normalised top-k overlap on the **LOW** tail (the positions acceptance keeps), at k=10%.
Benchmarks: L with shared-t = **0.34 (8M) / 0.54 (650M)**; L at production = 0.231 / 0.202;
`delta_d` at production = 0.130 / 0.098.

| score | R | 8M a=5 (maskall / indep / nocorr) | 650M a=5 (maskall / indep / nocorr) |
|---|---|---|---|
| `L_new` | 1 | 0.070 / 0.118 / 0.111 | 0.152 / 0.231 / 0.244 |
| `L_new` | 4 | 0.123 / 0.221 / 0.211 | 0.281 / 0.358 / 0.338 |
| `dL` | 1 | 0.180 / 0.196 / 0.199 | 0.381 / 0.327 / 0.327 |
| **`dL`** | **4** | **0.346 / 0.363 / 0.389** | **0.528 / 0.525 / 0.540** |

**`L_new` alone is the `delta_d` failure again**: spread, but 0.07-0.24 at one draw against a
0.34/0.54 bar. By §80.2's third row that would end it.

**`dL` at R=4 meets the bar at both hosts** -- 0.346-0.389 against 8M's 0.34, 0.525-0.540
against 650M's 0.54 -- and it is the first score on this branch to reach L's own shared-t
reliability. The reason is the same one §79 found: `dL` is a **paired** difference under
common random numbers, so the draw cancels instead of being noise. R=4 is four per-position
denoiser calls, not four forwards, so the cost is real but small.

**This changes which acceptance the method would use, and the design's own framing points
the same way.** §80 says "accept the m positions that came out most on-manifold", i.e. the
lowest `L_new`. What survives is `dL`: accept where the rewrite *improved* the prior's loss
most. For a Metropolis-style acceptance that is the more natural quantity anyway -- it is
the energy DIFFERENCE, not the energy -- but it is not what the proposal said, and the arms
would be testing the amended rule.

### §81.3 H3 -- the §79 host asymmetry reproduces, on a different object

rho(score, property gain actually achieved at that position); **positive means acceptance
discards the steering's own wins**, which §80.2's fourth row says voids an H1 pass.

| score | 8M a=5 | 8M a=1 | 650M a=5 | 650M a=1 |
|---|---|---|---|---|
| `L_new` (indep) | **-0.062** | -0.044 | **+0.038** | +0.075 |
| `dL` (indep) | -0.022 | -0.030 | **+0.090** | +0.109 |
| `dL` (maskall) | -0.020 | +0.027 | **+0.113** | +0.074 |
| `dL` (nocorr) | -0.018 | +0.018 | **+0.134** | +0.123 |

At 8M every value is null to mildly favourable (negative = the gains are at the positions
acceptance keeps). **At 650M every one of the six `dL` cells is positive.** That is the same
host asymmetry §79 measured across candidate substitutions (+0.259 at 650M against +0.075 at
8M), reproduced here across positions, on a different object, in an independent pass. Two
independent measurements agreeing on the sign and on which host it appears at is worth more
than either alone.

Magnitudes are small (|rho| <= 0.134), so this is not a large effect -- but §80.2's rule is
about the SIGN, it was fixed before the run, and it is applied: **at 650M the pass is void.**

### §81.4 The finding that constrains the design most

Property gain per residue achieved by the rewrite itself:

| rewrite | 8M a=5 | 650M a=5 | spread (`L_new` CV, 8M) |
|---|---|---|---|
| maskall | **+2.973** | +2.821 | 0.061 |
| indep | +1.265 | +0.835 | 0.109 |
| indep_nocorr | **+0.098** | +0.166 | **0.124** |

**The three modes trade efficacy against score spread, monotonically and in opposite
directions.** Correcting after assembly (the variant asked for in session, `indep_nocorr`)
has the most rankable score and almost no steering: at 8M alpha=5 it gains +0.098 per
residue against `indep`'s +1.265, a 13x drop. The push alone does not steer; the correction
is the efficacy source (§14.5, §51), **and it is also what flattens the acceptance score**
(§81.1's ordering). The candidate's two requirements pull on the same operator in opposite
directions, and no mode gets both.

### §81.5 Verdict, by the rule as written

- **H1: clears** for the re-embedded loss (CV 2-4x the price's), fails for the price, which
  replicates §73.2 to within 0.5pp.
- **Reliability: `L_new` fails** at production and lands in `delta_d`'s cell; **`dL` at R=4
  passes** at both hosts, the first score on this branch to reach L's shared-t numbers.
- **H3: void at 650M** (six of six `dL` cells positive, reproducing §79's asymmetry), **not
  void at 8M** (null to mildly favourable).

So the candidate exists in exactly one configuration: **`dL` as the acceptance score, R=4,
the `indep` rewrite, at 8M**. §80.3's arms are specified at 8M on gravy, so that is the cell
they were already going to run -- which is luck, not design, and should be said as such.

**What this does not license.** The arms still need **D**, the random acceptance at matched
m, because accepting fewer edits improves foldability for free; and the amended acceptance is
`dL`, not "most on-manifold", so a writeup must not describe it in §80's words. The 650M
void is the same shape as §56 and §77.2 -- a method that works at 8M and inverts at 650M --
and on this branch that pattern has never once resolved in the method's favour.

**Status: PARTIAL PASS, 8M only, with the acceptance score amended from `L_new` to `dL`.**
Arms A-D unlaunched.

## §82 AMENDMENT to §80/§81 -- the axis that decides is foldability, and §81 does not touch it (2026-12-16, raised in session)

§81 applied §80.2's rule and reported a partial pass. The rule is about the acceptance
score's **existence**: dispersion, reliability, and whether the ranking discards the
steering's own wins. **None of its gates is the foldability axis, and foldability is the
candidate's entire motivation.** §63.2 measured push-all-L as +0.102 ΔGRAVY at a cost of
**-3.12 pLDDT**; the acceptance exists to recover those -3.12. §81's check -- one round, no
multi-round generation, no folding -- could not see it, and nothing in §81 should be read as
bearing on it.

**H3's sign was over-read, in the direction §77 had just warned about.** §80.2 fixed a
positive rho(score, gain) as voiding the pass, and §81 applied that as written. But a
positive rho is the **price side of a trade-off, not a verdict**: it says the acceptance
costs efficacy, and under §41 the question is whether the foldability it buys exceeds what it
costs. §77 is this exact mistake in the other direction -- reading an axis at fixed input
rather than at matched efficacy inverted S3's verdict a day earlier. So:

- **§81.3's "void at 650M" is withdrawn as a verdict** and kept as a measurement: at 650M the
  acceptance would discard some of the steering's wins (rho +0.09 to +0.13), which is a cost
  to be weighed, not a stop.
- §81's other two findings stand as measured: `L_new` is unreliable at one draw, `dL` at R=4
  reaches L's shared-t bar, and the three rewrite modes trade efficacy against score spread
  monotonically (§81.4, which is a trade-off statement and is unaffected).

### §82.1 A three-way cell mismatch that has to be fixed before anything is built

| what | where it lives |
|---|---|
| the motivation (+0.102 ΔGRAVY / **-3.12 pLDDT**) | **650M** host + 1B prior, R8xT4, **alpha=5 only** (§63.2) |
| H3's unfavourable sign | **650M** (§81.3) |
| §80.3's arms A-D, as specified | **8M** |

The push-all cells (`..._sall2`) exist in the 650M family and **nowhere else** -- there is no
8M push-all reference on disk. So arms at 8M would measure a candidate whose motivating cost
has never been established at that host, against a cell B that does not exist there. §80.3's
"8M, gravy, corrected arm" is wrong for this candidate and should be read as 650M.

### §82.2 And the motivation itself is a fixed-alpha number

§63.2's square is **alpha=5 only**. The -3.12 pLDDT is therefore read at one input, which is
precisely the reading §77 showed can inverse a verdict: S3's -2.28 pLDDT at alpha=5 became
+1.06 / +0.06 / -0.92 at matched efficacy, every interval covering zero. Push-all-L both
steers more AND folds worse than the masked default, so it is a textbook trade rather than a
cost -- and it cannot be read as one, because the masked arm tops out at +0.126 at its own
alpha=5 and never brackets push-all's +0.228. **The masked and push-all arms do not overlap
in efficacy on the grid that exists**, which is the §4-of-the-brief bracketing failure again
(memory: matched-efficacy bracketing), and its known fix is the alpha axis.

**So the step before the arms is not an arm.** Put the push-all scope on the seven-alpha grid
at 650M -- the grid `random` and `off_manifold` already have there (`..._a7`) -- and read
§63.2's -3.12 at matched efficacy. Two outcomes, both decisive and neither requiring the
acceptance step to be built:

- the -3.12 survives matched efficacy -> there is a real foldability deficit for acceptance
  to recover, and arms C/D are worth their cost;
- it does not -> push-all is a trade, not a cost, the candidate's motivation dissolves, and
  no acceptance mechanism is needed to fix a cost that was a perturbation size.

### §82.3 What the arms must then report, if they run

Both axes, never one (§41). **D (random acceptance at matched m) is not optional**: accepting
fewer edits improves foldability for free, so C-vs-B is uninterpretable and only C-vs-D
isolates the prior's aim -- the same matched-budget discipline the branch applies to
selection (§59's dose control). And C-vs-B must be read at **matched efficacy**, not matched
budget, since accepting m of L is a smaller perturbation than accepting all L and will fold
better for that reason alone.

**Status: §81's verdict is narrowed to what it measured (the score exists, as `dL` at R=4).
The decision now belongs to a foldability reading that does not exist yet, and the cheapest
route to it is the alpha grid on the REFERENCE, not the arms.**

## §83 The Huang-regime cell -- step 0, free, and it re-specifies the cell (2026-12-16)

Proposed in session, to be written up as "§82"; that number went to the foldability
amendment an hour earlier, so the campaign lives here. Step 0 asked one question and
answering it needed no GPU: the twenty landscape runs all hold alpha = 0, 1 and 5 and are
all folded, so the fifteen-rule landscape can be re-read at any of them for free.
`plot_nu_tradeoff.per_init` now takes `alpha` (default 5.0, which reproduces every
published verdict byte-for-byte -- verified against §42.1's own numbers: relatedness
-6.330, GPS-L -3.190, off_manifold +0.666) and `plot_selector_landscape.py` takes
`--alpha`.

**Standing caveat on everything in §83.1-§83.3: this grid is at the retired 500M prior.**
The re-read is exactly as valid as the alpha=5 verdict it amends and no more; it is here to
test the campaign's premise at zero cost, not to be quoted as a result.

### §83.1 The landscape does not pool alpha -- the suspicion is unfounded for this figure

`per_init` reads the alpha=5 row and differences it against the same init's alpha=0 row,
per direction, and nothing else enters. So the fifteen-rule verdict is an **alpha=5
verdict**, correctly labelled, not a pooled one. (§38.4's flagged p=4.9e-09 is a different
script and is untouched by this.)

### §83.2 At raw alpha=1 the selection axis has nothing to select for

Corrected arm, same cell, n=39 paired inits, 4000 coherent resamples:

| | efficacy | d(eff) vs random |
|---|---|---|
| gain (nu=0) | +0.042 [-0.019, +0.103] | -0.015 [-0.112, +0.081] |
| off_manifold | +0.054 [-0.005, +0.116] | -0.002 [-0.071, +0.065] |
| relatedness | +0.028 [-0.033, +0.085] | -0.028 [-0.121, +0.061] |
| **random** | **+0.056** [-0.009, +0.126] | -- |
| (the other twelve) | -0.002 to +0.090 | all intervals cover zero |

**Every rule's efficacy interval covers zero, random's included, and not one rule differs
from random.** Against alpha=5, where `gain` reaches +0.323 and random +0.200. At this dose
on this cell there is no property movement for a site rule to shift, which is the campaign's
own Step 3 row three -- "alpha=1 and alpha=0 within noise at this B, also a result" --
already true on data that was on disk, at B=24%.

### §83.3 The alpha=1 foldability pattern is the REFERENCE CELL, not the rules

At alpha=1 all fifteen rules sit **above** random on pLDDT by +1.5 to +7.7, thirteen with
intervals excluding zero, and the same on pTM (+0.025 to +0.082). Read naively that is
"every rule buys foldability at Huang's dose". It is not, and the tell is in the table:

- there is **no efficacy difference to pay for it** (§83.2: no rule differs from random), so
  fifteen different rules -- including `relatedness` and GPS-L, which are the two worst
  cells at alpha=5 -- would all have to be buying foldability through fifteen different
  mechanisms at once;
- the sign **reverses** for exactly those two (relatedness -6.33 -> +1.51, GPS-L -3.19 ->
  +2.97), which is what a moved reference looks like, not what a dose response looks like;
- **random's own alpha=1 pLDDT (64.96) is BELOW its alpha=5 (67.41)**, and no dose effect
  explains folding worse at a smaller perturbation;
- the gap is ~2.5 pLDDT, and §62 measured one cell swinging **2.9 pLDDT across seeds**.

Fifteen rules beating one reference by a common margin with no mechanism is a statement
about the reference. **Do not report §83.3 as a foldability finding**; it is recorded so
that the next reader of the alpha=1 landscape does not rediscover it as one.

### §83.4 The campaign's dose is not gentle, and at 8M it does not run

The design specifies **alpha = 1 in relative units** and describes the cell as "a very
gentle intervention". Relative mode rescales the vector by `mean_act_norm / vector_norm`
(`run_steering.py:3022`). At 650M that factor is **269.66 / 27.30 = 9.88**, so:

> **relative alpha=1 at 650M is raw alpha ~= 9.9 -- about twice the raw alpha=5 that sits at
> the top of every grid on this branch.**

The code's own comment says as much ("alpha=1 adds a vector as long as ||h|| itself").
So the cell as specified probes the **over-steering** end, not Huang et al.'s gentle one,
and it is the opposite end of the regime the campaign means to open. Note also that
"relative alpha=1 is Huang's alpha=1" is an assumption: their alpha multiplies *their*
difference-of-means vector, whose norm depends on their contrast build, so neither of our
two modes is automatically theirs.

Practical blocker alongside it: **the 8M gravy contrast has no `mean_act_norm`**, so
`--alpha-mode relative` hard-errors there ("rebuild the contrast with --restart"). Any
relative-dose cell at 8M needs a contrast rebuild first, and a rebuilt contrast is a
different vector unless `--restart` reproduces it.

### §83.5 What step 0 leaves of the campaign

Its two premises separate cleanly, and they do not survive equally:

- **the alpha premise** ("every verdict was measured at alpha=5 and §51 forbids assuming it
  holds elsewhere") is now tested at raw alpha=1 and comes back as §83.2: not a different
  verdict, **no verdict at all**, because nothing steers. A dose between 1 and 5 is
  untested, and relative alpha=1 is above 5 rather than below it.
- **the budget premise** ("at B=4.5% which six residues determines the whole gain, and
  nothing has been measured there") is **untouched by step 0** and remains the real question.
  §60.3's counter-argument also still stands: `off_manifold`'s foldability advantage GROWS
  with budget at 8M (+0.13 to +2.21 at 32 edits, +6.28 at 64), so property leverage and
  foldability leverage pull opposite ways in B and the net at low B is genuinely unknown.

**So the cell to run is the low-B one, at a dose that actually steers.** Which dose that is
is the open specification: raw alpha=5 keeps it comparable with every existing cell;
relative 0.506 is the same perturbation expressed in the units the campaign asked for; and
relative 1.0 is a new, larger regime that is worth a cell for its own reasons but is not the
one the design argues for.

**Status: step 0 done, no GPU spent. Step 1 unlaunched pending the dose specification.**

## §84 The Huang-regime cell -- step 1 measured at B = 4.5%, and the leverage is real in the wrong arm (2026-12-16)

The campaign's step 1 (§83), run as specified except for the dose: raw alpha 0,5 rather
than relative 1, because §83.4 measured relative 1 at 650M to be raw alpha ~ 9.9, twice
the top of every grid on this branch, and §83.2 measured raw alpha=1 to steer nothing at
all. Raw alpha=5 is the choice that leaves **B as the only thing that moves** against the
B ~ 24% cells, which is the contrast the design argues for.

The cell: ESM-2-650M, 1B prior, gravy, R=3 x T=2, `--mask-without-replacement`,
`--density-shared-t`, alphas 0 and 5, both arms, both directions, 20 starts per direction,
every generation folded. Four rules: `random`, `relatedness`, `off_manifold`,
**`intersection`** (built for this cell -- see the commit; it is the conjunction shape,
where `composite` was the sum and `--mask-prescreen` the filter). Jobs 50226937
(generation, 17m29s) and 50228287 (folding, 27m42s). Analysis:
`scripts/adhoc_lowb_site_rules.py`.

**B is measured, not nominal: 4.5% in all eight cells, with `sites_edits == sites_unique`**,
so `--mask-without-replacement` took and every rule spent its six residues on six distinct
positions. L-bar = 137.

### §84.1 The result, both arms, gated (ungated agrees to ~0.002 efficacy and ~0.1 pLDDT)

|                        | efficacy | pLDDT | pTM |
|---|---|---|---|
| random \| naive        | -0.021 | 72.51 | 0.466 |
| relatedness \| naive   | +0.017 | 70.63 | 0.452 |
| off_manifold \| naive  | +0.032 | 71.78 | 0.450 |
| intersection \| naive  | +0.036 | 71.74 | 0.472 |
| random \| corrected    | +0.021 | 73.62 | 0.483 |
| relatedness \| corrected | +0.045 | 71.61 | 0.464 |
| off_manifold \| corrected | +0.021 | 70.47 | 0.443 |
| intersection \| corrected | +0.050 | 71.76 | 0.477 |

Paired against `random` within arm, coherent bootstrap over the 39 shared inits:

| contrast | efficacy | pLDDT | pTM |
|---|---|---|---|
| relatedness - random (naive)  | **+0.038** [+0.003, +0.075] | -1.73 [-4.57, +0.29] | -0.013 |
| off_manifold - random (naive) | **+0.054** [+0.020, +0.090] | -0.70 [-2.50, +0.89] | -0.015 |
| intersection - random (naive) | **+0.057** [+0.024, +0.093] | -0.68 [-3.07, +1.26] | +0.006 |
| relatedness - random (corrected)  | +0.023 [-0.008, +0.056] | **-1.86** [-4.53, -0.21] | -0.018 |
| off_manifold - random (corrected) | -0.001 [-0.034, +0.033] | **-3.05** [-6.03, -0.94] | **-0.040** [-0.073, -0.014] |
| intersection - random (corrected) | +0.028 [-0.008, +0.067] | **-1.76** [-4.10, -0.03] | -0.006 |

### §84.2 The leverage exists at low budget, and it is in the arm without the prior

**In the naive arm all three site rules separate from `random` on efficacy**, every
interval excluding zero, and no foldability margin that comes with it: all three pLDDT
deltas fall **below §62's 2.31 between-run SD** and all three intervals cover zero, as do
all three on pTM. That is the first cell on this branch where a site rule beats a uniform
draw on the property axis at all -- §49 measured `gain` null against random at r1/r10/r30
and the fifteen-rule landscape put every rule on one cell, all of it at B ~ 24%. The
design's own first row of step 3 is therefore **satisfied, at low budget, in the naive
arm**.

**In the corrected arm not one rule differs from `random` on efficacy**, and all three
cost pLDDT. So the two sources of the property gain are **substitutes at this budget, not
complements**: whatever the site rule buys is what the correction was already buying, and
adding the second to the first returns nothing. §46 forbids calling GPS-0's two halves
additive; at B = 4.5% they are not even disjoint.

Two things keep this from being a method:

- **Part of the naive margin is that `random` does not steer there.** -0.021 at alpha=5
  naive, pointing the wrong way. A rule that recovers a null control to +0.03 is a
  different claim from a rule that improves a working one.
- **The absolute size.** +0.05 attributable dGRAVY against +0.32 for `gain` at B ~ 24%:
  a 5x smaller budget bought a ~6x smaller gain. The property-vs-B curve at this host
  **scales, it does not bend** -- no rule reaches the B ~ 24% gain at B = 4.5%, and the
  one-dimensional estimand the design asks for ("does any rule reach a given gain at lower
  B") answers **no** at the only gain both budgets can be compared at.

### §84.3 GPS-0's 650M foldability cost reproduces at one fifth of the budget

`off_manifold` + corrected against `random` + corrected is the §56 contrast, and it comes
out **-3.05 pLDDT [-6.03, -0.94] and -0.040 pTM [-0.073, -0.014]**, both excluding zero,
pLDDT above the seed line. §56 measured -3.69 pLDDT and -0.037 pTM for the same contrast at
B ~ 24%. **Nearly the same number at 19% of the edit budget.** The efficacy delta here is
-0.001 [-0.034, +0.033], i.e. exactly null, so this is the one place in this cell where
§41 licenses reading matched-budget foldability as a cost rather than as perturbation size.

That is evidence against the hope recorded in the GPS-0 dose chain that the 650M failure is
budget-dependent: at the smallest budget Huang et al. report, the density selection still
costs the corrected arm about three points of pLDDT and it is still the only contrast
significant on both metrics at that host. It does not refute budget-dependence elsewhere on
the grid -- this is one cell -- but it removes "run it at their budget" as the fix.

### §84.4 The intersection had almost nothing to do, and was the best rule anyway

`k_final` (mean over rounds, per protein): **18.1 of L = 137, i.e. 13% of the sequence,
with a max of 67 (49%)**. To find two positions that both parents call bad, the expansion
loop has to reach an eighth of the protein. That replicates §74 check 6 (9.6% at 8M / 17.4%
at 650M at T=1%) in a live run, and it means the selected pair is much closer to
"arbitrary among the jointly-mediocre" than to "the joint tail". The rule that steers most
in both arms is the rule whose own diagnostic says it barely acted -- which is an argument
that what separates these rules from `random` at low B is **not the specific residues**,
and the next thing to test on this axis is a rule-free one (any non-uniform concentration
at all), not a sixteenth score.

### §84.5 Verdict against step 3's table

Row one (a rule reaches the target at lower B) -- **no**, on the estimand as written.
Row two (all rules land together, closing the axis across the regime) -- **no**, and this
is the only place the campaign changed the picture: the rules do NOT land together at low
budget in the naive arm. Row three (nothing clears the noise at their operating point) --
**partly**: it is true of the dose (§83.2, raw alpha=1) and false of the budget, where
effects are small but real.

So the selection axis is **not closed across the regime**, which is weaker than the current
claim and in the awkward direction: what opens at low budget opens only where the prior is
absent, and closes again as soon as the correction is switched on. Status: step 1 done,
both stages. The optional B ~ 17% secondary is unrun and is now the one cell that would say
whether §84.2's substitution is a low-budget phenomenon or the whole curve.

## §85 The B ~ 17% secondary -- two points on the property-vs-B curve, and the site axis has no power there (2026-12-16)

§84's optional secondary, run as specified: the same cell at R=6 x T=4, everything else
identical (650M, 1B prior, gravy, raw alphas 0 and 5, no revisiting, `--density-shared-t`,
both arms, both directions, 20 starts, all folded). Jobs 50229203 (generation, 23m04s) and
50229951 (folding, 28m09s). Measured budget **18.1%**, `sites_edits == sites_unique` again.

### §85.1 No rule separates from random at this budget, in either arm

All six efficacy intervals cover zero (naive: +0.008 / +0.054 / +0.032 for relatedness /
off_manifold / intersection; corrected: +0.029 / +0.015 / +0.001). **Do not read this as
the low-B separation vanishing**, which is the §77 mistake in a new costume:

| contrast | B = 4.5% | B = 18.1% |
|---|---|---|
| off_manifold - random (naive), efficacy | +0.054 [+0.020, +0.090] * | +0.054 [-0.026, +0.134] |

**The point estimate is identical to three decimals and the interval is 2.4x wider.** What
changed is the measurement, not the effect: at B = 18% every arm steers ~6x harder, the
between-protein spread grows with the gain, and a +0.05 difference stops being resolvable
because it is no longer the whole effect. The honest statement is that **this cell has no
power to resolve the site axis at B = 18%**, not that the axis closes there. A cell that
would settle it needs either more starts or the matched-efficacy reading, not another rule.

### §85.2 The curve the campaign set out to measure, for the reference arm

Two budgets, `random` + corrected, the cell every rule is differenced against:

| B | attributable efficacy | pLDDT | pTM |
|---|---|---|---|
| 4.5% | +0.021 | 73.62 | 0.483 |
| 18.1% | +0.126 | 69.87 | 0.430 |

**4x the budget buys 6x the property and costs 3.75 pLDDT / 0.053 pTM.** That is the
property-vs-B curve on this branch's own objective ("minimise B subject to dproperty >=
target"), and it is super-linear in the property -- the opposite of what a saturating curve
would do, and the reason a low-B operating point is not free. Against §62's 2.31 seed SD
the 3.75 is above the line; the efficacy ratio is nowhere near it.

The correction's gain scales with B (+0.021 -> +0.126) while the site rules' margin does
not (+0.054 at both). On this evidence the two axes are not the same kind of knob: **the
correction is budget-elastic and the site rule is not.**

### §85.3 off_manifold's foldability cost moves the other way with B, and pTM is where it shows

| contrast | B = 4.5% | B = 18.1% |
|---|---|---|
| off_manifold - random (corrected), pLDDT | **-3.05** [-6.03, -0.94] * | -2.33 [-5.96, +0.62] |
| off_manifold - random (naive), pTM | -0.015 [-0.040, +0.005] | **-0.070** [-0.106, -0.039] * |

Two different statements and both matter:

- The §56 contrast (corrected arm, pLDDT) is **bigger at the smaller budget** and loses
  its interval at the larger one. Together with §84.3 that is the point: GPS-0's 650M
  failure is not something a smaller edit budget repairs -- if anything it is sharpest
  there.
- At B = 18% the damage appears on **pTM in the NAIVE arm**: off_manifold folds at 0.369
  against random's 0.439, -0.070 [-0.106, -0.039], the only contrast in this cell
  significant on any foldability metric. Its efficacy interval covers zero (+0.054
  [-0.026, +0.134]), so §41's licence to read matched-budget foldability as a cost is
  satisfied on the interval and violated on the point estimate. Quote it as a cost with
  that caveat attached, never bare.

This is also the mirror of §60.3 at the other host. There, `off_manifold`'s foldability
**advantage** grew with budget at 8M (+0.13 at 32 edits, +6.28 at 64). Here its
**disadvantage** shrinks with budget at 650M. Same direction of change in B, opposite sign
of the level -- which is the §70-era finding that the site-rule ordering inverts between
the two hosts, now visible on the budget axis as well.

### §85.4 Where the campaign ends

Both steps and the secondary are done, five jobs, no result requiring another. The
selection axis is **not closed across the regime** (§84.2) and **not shown to be open
either** at the budget where Huang et al. actually report their main result (§85.1) --
because at that budget this design cannot resolve the size of effect the low-budget cell
found. The two unresolved items the campaign leaves, in order:

1. The naive-arm separation at B = 4.5% is real, small, and in the arm with no prior in
   it. Whether it survives against a **non-uniform-but-rule-free control** -- any
   concentration of the budget, random with a clumping constraint -- is the test §84.4's
   k_final argues for, and it is one more generation cell.
2. The matched-efficacy reading at B = 18%, which needs the alpha axis rather than another
   rule, and is what §85.1 says is missing rather than another budget.
