# GPS — Generative Prior Steering

**The method, written once.** `docs/steering_history.md` is the lab notebook: 54 sections,
chronological, and the algorithm has to be reconstructed from it. This file is the
reconstruction, and it is the one the paper and the notebook should both point at. It
states what GPS *is*, what each part is for, the cell that supports each claim, where the
evidence stops, and what is explicitly not claimed.

It is **not** a results log — no new numbers are introduced here, every one is a pointer
into the notebook — and it is **not** the variant registry, which stays at
`steering_history.md` §44 and is append-only.

---

## 0. The name, resolved

"GPS" has meant three different things on this branch, and conflating them makes discarded
verdicts read as if they were about the method:

| used for | where | status |
|---|---|---|
| the **selection-rule family** (`gain + ν·z(density)`) | §41 | the ν axis is **discarded** (§40) |
| the **baseline conjunction**, named GPS-0 | §46 | **this is the method** |
| the whole research programme, in conversation | — | ambiguous; avoid |

**From here on, GPS means GPS-0.** The lettered variants (GPS-1, -2, -R, -I, -B, -D, -M,
-O, -S, -G, -W, -P, -A) are attempts to change one component of it; eleven are discarded,
blocked, or unrun, and *none of those verdicts is about GPS itself*. See §44 for the table.

---

## 1. The algorithm

GPS edits a real protein's activations at one layer of a protein language model, so that a
chosen whole-sequence property moves while the sequence stays protein-like. It is a
**conjunction of four steps**, not a blended objective — a point §46 makes at length,
because two of the discarded variants are exactly the attempt to blend two of these steps
into one score.

Given a start protein `x` of length `L`, a target property with a contrast direction `v`, a
strength `α`, a site budget `T`, and `R` rounds:

```
repeat R times:
    h        <- ESM-2 layer-4 activations of the current sequence     # clean, unmasked
    S        <- top-T positions by  density(h_i)                      # 1. SELECT
    h~_i     <- renorm( h_i + α·v )              for i in S           # 2. PUSH
    ĥ_i      <- SDEdit( h~_i ; t_start )         for i in S           # 3. CORRECT
    x_S      <- sample from ESM's marginals with ĥ substituted at S    # 4. DECODE
```

Each step, precisely:

**1. Select — where to edit.** Rank all `L` positions by the GLP's per-position
flow-matching loss on the *clean* activations, descending, and take the top `T`. High loss
means "this residue's activation is atypical for real proteins", so the budget is spent
rewriting the sequence's own least protein-like positions. This is `--mask-selection
off_manifold`; `run_steering.py:767-786`. The budget `T` is identical to the `random`
control's, so this changes **which** positions move, never how many.

**2. Push — move the property.** `h̃ = (h + α·v)` rescaled to `‖h‖`, i.e. the edit is
renormalised to preserve the activation's norm. This is Huang et al. (arXiv:2509.07983)
Eq. 1 unchanged; `diffmean_clamp`, `run_steering.py:166`. `v` is a difference-of-means
contrast between the property's top and bottom UniRef50 quartiles
(`scripts/build_property_contrast.py`). `α=0` is exactly the identity.

**3. Correct — put it back on the manifold.** SDEdit through the GLP: standardize, noise to
`t_start`, reverse-integrate the flow-matching velocity field to 0, destandardize.

```
z      = standardize(h̃)
z_t    = (1 − t_start)·z + t_start·ε,     ε ~ N(0, I)
ĥ      = destandardize( ODE_solve(z_t → 0) )
```

`glp_correct` → `sample_on_manifold`, `run_steering.py:308`,
`glp_plm/diffusion/sampler.py:52`. **`t_start = 0.7` for the steering experiments**, 20
Euler steps. (0.5–0.6 is a pathological band — most drift, +11pp composition damage, and
the *best* pseudo-perplexity, which is the tell; §13.)

**4. Decode — write the residues.** The `T` positions are masked and resampled from ESM's
marginals computed with `ĥ` substituted at layer 4, then the loop repeats.
`masked_gibbs_generate`.

**The prior appears twice, doing two different jobs** — once as a *density* that ranks
positions (step 1) and once as a *generator* that repairs activations (step 3). That is the
whole content of the method, and §3 below is the evidence that they are in fact two jobs.

### 1.1 Reference configuration

The cells behind §2 and §3 are `steering_diffmean_hydro_3a_{random,off_manifold}_gravy_n20`
(and their `_r1_`/`_r10_` siblings), read from their own `summary.json`:

| | value | note |
|---|---|---|
| model | `facebook/esm2_t6_8M_UR50D`, layer 4 residual stream | hook parity with InterPLM's SAE |
| property | `gravy` (Kyte-Doolittle mean hydropathy) | **the only property GPS-0 is measured on** |
| rounds `R` | **30** (also measured at 1 and 10) | see §3.1 — the choice is not innocent |
| sites per round | **`mask_fraction` = 0.1**, i.e. ~10% of `L` (~14 at L=140) | *with* replacement |
| `t_start` | 0.7 | 20 Euler steps |
| α grid | raw 0 / 1 / 5 | relative mode is required for cross-property comparison |
| n | 20 held-out starts per direction, 240 rows/cell | both directions, both arms |

> **Two different quantities are called `T` in this project.** In §13 and the operating-point
> discussion `T` is the **decoding temperature** (as in "30 rounds / T=1.0"); in the §38 HRE
> grid (`r8_t4_n20`) `T` is **Huang et al.'s site count per round**. The reference
> configuration above uses neither spelling — it masks a *fraction*, not a fixed count — and
> the `r4/r8/r16 × t2/t4/t8` grid is a **different family of cells**, Huang's own regime,
> not the cells §38.4's 2×2 is computed on. Do not merge the two when quoting.

Baseline it is compared against: **`naive + random`** — no correction, uniform site choice
— which is the Huang-style default, i.e. the method with the prior removed from both of its
jobs.

---

## 2. What is claimed

> At 30 rounds on hydrophobicity, against `naive + random`, GPS moves **both** axes:
> **53.4 → 62.9 pLDDT** and **+1.308 → +3.113** property effect (§38.4, clean rows,
> paired).

This is the only configuration on the branch for which both coordinates improve against the
default, and it is why GPS is the baseline the variants extend rather than one more point in
a sweep.

**The criterion it satisfies** (§41): a method must move both the property axis and the
foldability axis. Fifteen site-selection rules and three edit-score terms have been measured
against this bar and none of the others clears it.

---

## 3. What each ingredient buys — and what limits it

The 2×2 at 30 rounds (§38.4) separates the two uses of the prior cleanly:

| | pLDDT | efficacy | composition damage |
|---|---|---|---|
| naive + random | 53.4 | +1.308 | 42.1pp |
| naive + off_manifold | **63.9** | +1.328 | 48.9pp |
| corrected + random | 56.5 | +2.818 | 51.2pp |
| **corrected + off_manifold (GPS)** | 62.9 | **+3.113** | 56.6pp |

### 3.1 Selection buys foldability at identical efficacy

+10.5 pLDDT (p=1.2e-08) for +1.328 vs +1.308 — efficacy unchanged. The prior's density is
doing real work as a *ranking* signal.

**Limit — it is round-count-specific and reverses** (§29, vs random):

| rounds | Δ pLDDT | Δ pTM |
|---|---|---|
| r1 | −0.18 (p=0.14) | **−0.0093** (p=4.2e-03) |
| r10 | **+6.01** (p=4.9e-09) | +0.0182 (p=0.02) |
| r30 | **+8.47** (p=8.3e-12) | **+0.0463** (p=6.2e-08) |

The r10 cell — the one §41 calls the defensible operating point — **failed §29's own
preregistered p<0.01 bar on pTM**. Quote both halves of that sentence or neither.

### 3.2 Correction buys efficacy at no foldability cost — at r30

+1.51 efficacy, no pLDDT change.

**Limit — the foldability effect changes sign with α** (§51, pLDDT only; pTM does not
replicate it). At α=0 it is a cost, at high α a benefit. §38.4's "+3.1 pLDDT for the
correction" is a high-α average and §19.2's pooled null is cancellation across its grid.
Neither was wrong; **pooling over α was**. Always quote this effect with its α attached.

**Limit — the cost depends on the decoding budget.** At 30 rounds both arms sit on the
foldability floor, so there is nothing left for the correction to cost. At 5 rounds / T=0.5
the same paired test gives **−8.4 pLDDT** (p=1.8e-35), present already at α=0. State it as a
**trade-off at matched decoding budget**, never as a free lunch.

### 3.3 They do not stack

Selection alone 63.9, both together 62.9. The selection effect *survives* the corrector
(+6.43, p=9.6e-05) but the combination adds nothing on that axis.

**Never write "additive" or "synergistic".** GPS means each component keeps its own effect
under the other — a conjunction.

### 3.4 Composition damage is a third axis, and it does add

42.1 → 48.9 → 51.2 → **56.6pp**. Both ingredients cost composition and the costs accumulate.
Reporting two axes is a choice, not a complete accounting.

---

## 4. Scope — where the evidence stops

Everything in §2–3 is measured at: **hydrophobicity only**, ESM-2-8M, **one layer**,
**masked positions only**, one GLP scale, n=40 held-out starts per cell.

Not measured:

- **charge and instability for the conjunction.** The density rule alone has the full
  9-cell (R,T) grid on all three properties; the 2×2 and the r10 operating point do not.
  This is the first gap to close (§46.1 item 1).
- **all layers / all tokens.** Huang et al. §3.2 steer every layer and every token; we steer
  one layer on masked positions. Untested, and it is the only open item that could
  invalidate existing numbers rather than add new ones (GPS-W, §47.5).
- **larger models** for the steering claim. (The *probing* claim does reproduce at 650M.)

---

## 5. What is NOT claimed

- **Not that GPS produces natural proteins.** Every clean generation is structurally
  mediocre (pTM ~0.28 against ~0.74 for a natural protein), and the decoding loop lands at
  a **start-independent fixed point** reached by round 10 — `post = 0.171 + 0.200·start`,
  fixed point 0.214 (§13 finding 5, §30). Both arms land there, so **the naturalness claim
  fails for a reason unrelated to the prior.** Known cause; not fixed by GPS.
- **Not that the two ingredients are additive** (§3.3).
- **Not that steering reaches sequence order.** It acts on composition. The order-specific
  share of the instability effect is 6%, 95% CI [−2%, 13%] — a bounded null.
- **Not that any naturalness metric is safe.** pLDDT and pseudo-perplexity are gamed on all
  three properties; pTM's behaviour depends on whether the junk happens to be foldable.
  Read the per-metric verdict every run. **Never filter on pLDDT** — a ≥70 cut takes a set
  from 8% to 38% junk.
- **Not that absolute diffusion loss measures quality.** Banned as a quality metric, within
  trajectories too (§19.3, §30); only paired within-α comparisons, as an operator
  diagnostic.
- **Not that the prior *acts*.** Across §28–§31 and §54, the prior ranks well and intervenes
  poorly: the same density statistic that selects sites usefully does nothing as a term
  inside a decoder's edit score. **"The prior ranks, it does not act"** is the most robust
  generalisation this branch has produced, and GPS is built to use it that way.

---

## 6. Variants

All thirteen are catalogued in `steering_history.md` §44, with flags and verdicts. The
one-line summary: **eleven are discarded, blocked, or unrun; one is in flight (GPS-S); none
of their verdicts touches GPS-0.** Two structural findings explain most of the failures:

- **The site-selection axis is saturated.** Fifteen rules on one cell, one interval clear of
  zero and it points down (§45.1); `gain` is null against random at r1/r10/r30 (§49).
  GPS keeps `off_manifold` because nothing beats it, not because it was optimised.
- **The beam decoder cannot be compared at matched efficacy.** Its efficacy envelope is ~9×
  below Gibbs's and saturates in α (§52), so the natural "fix the decoder" route is blocked
  at the entrance.

---

## 7. Where GPS lives in the paper

`docs/glp-prot_icml.tex`, consolidated 2026-10-28 so that **one section covers on-manifold
steering**. Before that, `\subsection{On-manifold property steering}` and
`\subsection{Generative Prior Steering}` sat side by side, which split one method across two
headings and implied the second was an addendum to the first.

| | where | note |
|---|---|---|
| the method | `\subsection{Generative Prior Steering}` (`sec:method-gps`) | four numbered steps; `sec:method-steering` kept as an alias label |
| the algorithm | Algorithm 1 (`alg:steer`) | a `\textsc{select}` flag chooses which $k$ positions move, never how many |
| **the conjunction** | `\section{GPS results}` (`sec:gps-results`) | the 2×2 ablation, the round-count range, the scope disclaimer |
| correction component | **As a density corrector** (`sec:steering-results`) | the three-property divergence table |
| post-hoc ranking | **As a selector** (`sec:parity`) | ranks finished generations; parity vs a fitted Gaussian |

`GPS results` sits **after** `Three roles for one prior`, which is what lets it open with
"the two roles that pay are the two components of GPS": the reader has met the ranking and
the correction separately by then, so the section is about what they do together rather
than a re-introduction. `As a selector` keeps one sentence pointing forward — the post-hoc
bound is about *when* the ranking is applied, not about the ranking — and the evidence
itself lives in `GPS results`, not in both.

**The consolidation exposed a real gap, which is the useful part.** Making GPS the only
steering section meant its two components had to point at their evidence, and the
site-selection half **was reported nowhere in the paper** — not in Results, not in the
appendix, only in the algorithm. The Method's forward reference was therefore pointing at a
section that did not contain the claim.

It was added to **As a selector** rather than to the corrector section, because that is
where it belongs argumentatively: that section's own stated bound is that "selection is post
hoc, so it can only choose among samples the decoder already produced". Site selection is
the *same ranking applied inside the loop*, so it converts that bound from a limit on the
ranking into a limit on *when the ranking was applied* — which is a stronger claim for that
section than the one it replaced, and it is the paper-side statement of §5's "the prior
ranks, it does not act".

**Two protocol facts the merge forced into the open.** The correction is measured on three
properties (40 starts/direction, 7 strengths, 1,120 generations each); the selection and
hence the conjunction are measured on **hydrophobicity only** (20 starts/direction, three
strengths, over a grid of round counts). The old single section described only the first
sweep, so a merged section that said nothing would have implied the 2×2 ran on all three.
The `\paragraph{Protocol.}` now states both and disclaims the other two properties, and the
selection paragraph quotes its round-count *range* (−0.2 / +6.0 / +8.5 pLDDT at r1/r10/r30,
with pTM negative at r1) rather than its best cell.

**Not compiled.** The cluster's texlive lacks `microtype` and `subfigure`. The
`algorithmic` block's `\If/\Else/\EndIf`, `\For/\EndFor` and `\Function/\EndFunction` were
checked by hand and a label/ref audit reports no dangling references and no duplicate
labels, but the PDF has not been built.

### 7.1 Framing: the paper sells the prior, not the method

Recorded because it was nearly got wrong. The paper's thesis is **the GLP as a tool for
interpretability and steering** — the abstract's "what is it good for?" and its closing
line, *"the prior reads an activation far better than it acts on the output."* GPS is
**evidence for that thesis, not the product**. Three consequences for anything written
about GPS in the paper:

- **The prior is the subject of the sentence, GPS is the demonstration.** `GPS results`
  opens by asking whether the role-by-role answers *compose*, and its ablation paragraph
  says what is held fixed (vector, layer, budget, decoder) so that the two uses of the
  density account for the whole difference. An earlier draft said the 2×2 "is the result
  the method is for", which centres the method and was cut.
- **Do not remove the three-roles framing.** It was briefly considered — two of the three
  roles are steering findings, so the section looks redundant next to GPS. But it is the
  device that sells the prior as a general-purpose tool, and it is what lets `GPS results`
  open on "the two roles that pay". GPS results sits *after* it for that reason.
- **GPS inherits the paper's asymmetry and should say so.** Its larger, more robust
  component is the one where the density is *read* (ranking positions); the component where
  it *acts* is the one whose sign depends on steering strength. That is the same asymmetry
  the abstract and conclusions close on, which is why GPS strengthens the thesis instead of
  competing with it.

Placed in the paper at: contribution **(v)** in the introduction, `\section{GPS results}`,
and one paragraph in the conclusions after the three-roles paragraph. The abstract is
**unchanged** — it already ends on the asymmetry, and adding GPS there is a call for the
author, not a mechanical edit.
