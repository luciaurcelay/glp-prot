# Preregistration: does the pppl-orthogonal component of GLP loss select good generations?

> **RESOLVED — kept as the record that this was registered before it ran.** The
> junk-removal half replicated out of sample and is GLP-specific (§48: `resid_high` at
> k=0.20, 0.8% degenerate, p=1.7e-05, clean pLDDT +2.8); the foldability half did not
> replicate at the tight operating point. The method this unblocked, **GPS-O, is
> discarded — null on both axes** (§54). Summary: `docs/gps.md` section 9.3.
>
> **Nothing below this box has been edited.** Two of the files it names are gone:
> `scripts/analyze_typicality_selector.py` and `launchers/submit_typicality_baselines.sh`
> were deleted 2026-12-21 once the question closed — recover them from git history to
> re-run the procedure as registered.

**Written 2026-10-16, BEFORE looking at any held-out number.** Committed as its own file so
the timestamp and content are in git history ahead of the result. If the result contradicts
what is written here, this file does not get edited — the result section says so.

## Why this needs preregistering

`docs/steering_history.md` §21.5 found that `resid_high` — the component of the GLP
diffusion loss orthogonal to pseudo-perplexity — selects generations that are
simultaneously free of low-complexity junk (0.00% vs a 2.2% pool rate) and better-folding
(clean pLDDT 59.3 vs 53.3), which neither raw metric achieves alone:

| selector | %degen | clean pLDDT |
|---|---|---|
| `pppl_high` (inverted) | 0.00% | 46.4 — unfoldable |
| `pppl_low` (as published) | 9.52% | 61.9 — junk 4.3x |
| `glp_low` | 0.45% | 44.8 |
| `glp_high` | 4.32% | 61.1 |
| **`resid_high`** | **0.00%** | **59.3** |

That selector was found by **searching roughly six selectors x two keep rates on the same
three runs that produced every other number in §21**. With a ~2% base rate and that much
freedom, the probability of finding something that looks this good by chance is not
negligible. It is a hypothesis, not a result, until it survives data it was not chosen on.

## Held-out data (chosen before running; not used in any §21 number)

The three ESM-2 **650M** steering runs under
`$GLP_RUNS_ROOT/esm650m_100m_4096_d24_steer/`:

- `steering_diffmean_hydro_650m_hydro_up_n40`
- `steering_diffmean_charge_650m_charge_bidir_n40`
- `steering_diffmean_instability_650m_instability_bidir_n40`

1,120 rows each (3,360 total), each with `diffusion_loss`, `naturalness_score`, and a
`fold_confidence.csv` sidecar of 1,120 rows. These are a **different model scale** (650M,
layer 18) from the 8M runs §21 used, so this is a stronger test than a fresh draw at the
same scale: it asks whether the effect transfers at all, not merely whether it replicates.

## Exact procedure (no free parameters left)

1. `scripts/analyze_typicality_selector.py --runs <the three above> --arm all`, which
   computes every selector from the same code §21 used, including `resid_high`.
2. Residual definition, fixed: ordinary least squares of `diffusion_loss` on
   `naturalness_score` within the pool, selector score `= -residual`.
3. Selection is **stratified** by (property, alpha, corrected, direction), same as §21.
4. Outcome metrics, both required:
   - `%degenerate` by `is_degenerate_row` (the one definition), vs the parent pool;
   - mean pLDDT on **gate-passing rows only**, vs the parent pool's gate-passing rows.
5. Primary keep rate **k = 0.10**; k = 0.20 reported as secondary.
6. Significance: one-sided Fisher for degeneracy, Mann-Whitney for pLDDT.

## Decision rule

**Confirmed** — and reportable as a result — if at k=0.10 the `resid_high` selection is
*both*:
- not worse than the pool on degeneracy (its rate <= the pool rate), **and**
- better than the pool on clean pLDDT by >= +3 points with p < 0.01.

**Partially confirmed** if it clears one of those two and not the other. The paper then
reports it as a one-sided selector with the failing axis stated, not as resolving the
trade-off.

**Refuted** if it clears neither. §21.5 is then recorded as a search artifact of the 8M
runs, the "orthogonal signal" claim is dropped, and the honest summary becomes: the GLP
loss is largely pseudo-perplexity with a flipped sign, with no selector use beyond it.

**Null-by-absence** if the 650M pool's degeneracy base rate is so low (< 10 degenerate
rows in 3,360) that the degeneracy half cannot be tested; the pLDDT half is then reported
alone and the degeneracy half stays open.

## What this cannot settle either way

- Whether a GLP is *needed*: that is the Mahalanobis comparison (Step 2), pending.
- Whether the selector helps against an unsteered baseline — it selects within a steered
  pool and cannot manufacture candidates.
- Absolute diffusion loss stays banned as a quality score (§19.3). Everything here is a
  within-pool, within-stratum ranking.
