# Autointerp for GLP meta-neurons — strategy, pipeline, and what would kill each claim

Authoritative task list for the autointerp port. Written 2026-11-16, after the three
reference implementations were read in the clones rather than recalled. Companion docs:
`docs/steering_history.md` (the lab notebook, read first), `docs/plan_650m_scaling.md`
(the probing side), `docs/INTERPLM_MAP.md` (what to reuse).

Status at the time of writing: Stage A is built and queued, Stage B is built and queued
behind it as a positive control only, Stage C is designed and unbuilt, Stage D is designed
and unbuilt. Nothing below is a result.

**Current status and the next session's starting point: §9 (session log), at the end.**

---

## 0. The gap this has to fill, given what the workshop paper already concedes

The accepted Interp4Discovery paper (NeurIPS 2026) makes two contributions and weakens
both itself. The target is ICML main track, so the question is not "what else can we
measure" but **what survives the paper's own counter-arguments.**

**On the lens side the paper's falsification test already explains the result away.** Table
1 gives GLP 0.903 vs SAE 0.845 at 8M and 0.932 vs 0.872 at 650M over the 110 frozen
concepts — but §4.2 then reports that each winning meta-neuron is largely a linear read-out
of the SAE dictionary (median R² 0.76 / 0.73) and that a joint probe over 20 SAE features
matches it on **94 of 104** and **101 of 105** concepts. The paper's own conclusion: *"the
single-unit advantage seems to be concentration"*, not new information. A main-track
reviewer will apply that same argument to any new probing number, and should.

So **more probing cannot be the extension**. What the concentration result does not touch
is everything it never tested:

- it was run only on the **110 curated concepts** and only on the **110 winning units**.
  Nothing is known about the other 122,770 units, which is where a monosemanticity claim
  actually lives — and it is why Luo et al.'s headline is a **1000-unit random sample**,
  not the probe winners;
- a concept can be separated *pooled over the corpus* by a unit that fires over whole
  proteins which merely **contain** the annotated region. Probing scores both the same, so
  "the meta-neuron isolates the concept" is, as stated, unsupported at residue level;
- most importantly, the falsification test is only runnable **where an annotation exists**.
  A unit whose content has no Swiss-Prot column cannot be probed, so it cannot be shown to
  be spanned by the dictionary either. That is the one place where "concentration" is not
  an available rebuttal — and the paper names it as future work: *"automated interpretation
  of individual units and of the manifold's local geometry could characterise what they
  encode beyond them."*

**The extension is therefore describability, not detectability**: under one protocol, are
GLP meta-neurons describable in natural language — and more so than SAE features — on units
nobody selected? That is a different axis from Table 1, and §6.5 below says how to stop the
concentration argument from eating it too.

Secondary, and cheap because it falls out of the same pass: the **locality** check that
turns "isolates a concept" from a pooled claim into a per-residue one (§3).

---

## 1. The three tiers, which must never be conflated

| tier | units | vocabulary | what it is |
|---|---|---|---|
| **1 confirmation** | the 110 probing winners | their own concept, given | not discovery; checks localization |
| **2 coverage** | 1000 seeded random units | best of 224 kept columns (114 never probed) | bounded discovery, inside the annotation vocabulary |
| **3 discovery** | units that fail tier 2 | none — free text | the only tier where something outside the vocabulary can appear; needs the LLM |

`--all-columns` widens tier 2 to all **364** parsed columns (the 140 extra were dropped
for rarity, not irrelevance).

**20 of the 224 kept columns are `amino_acid_*`** — the identity of the residue itself. A
unit that fires on lysines localizes `amino_acid_K` perfectly while encoding nothing
biological. Every tier-2 number is therefore reported twice: `best_*` over all 224 (what a
monosemanticity claim would count) and `bestbio_*` over the 204 that are not composition,
each against a null maxed over the **same** columns. Never quote one as the other.

---

## 2. Pipeline

```
                      ┌─────────────────────────── on the GPU, inside a job ──┐
 probing_partial.jsonl│                                                        │
 (winners, by val AUC)│   STAGE A  autointerp_localization.py                  │
          │           │   ───────────────────────────────────                  │
          ├──────────▶│   meta-neuron bank at u  ──▶ per-residue activations   │
          │           │        (1 seeded draw, fp16, one pass per u)           │
 aa_concepts.npz      │                    │                                   │
 (per-residue labels) ├───────────────────▶│  rank residues, score every       │
          │           │                    │  concept: AUC + AP                │
 protein_data.tsv     │                    ▼                                   │
 + 10 properties      │   localization.csv        explainer_bundle.json         │
          └──────────▶│   (the measurement)       (proteins at 5 levels,        │
                      │                            marked residues, annots)     │
                      └────────┬──────────────────────────┬────────────────────┘
                               │                          │
                   ┌───────────▼──────────┐    ┌──────────▼─────────────────────┐
                   │ GATE 1  read 20 rows │    │ STAGE B  autointerp_explain.py │
                   │ positive control:    │◀───│ local gemma-3-27b-it, greedy   │
                   │ known concept vs     │    │ ──▶ description + locus +      │
                   │ the description      │    │     confidence                 │
                   └───────────┬──────────┘    └──────────┬─────────────────────┘
                               │ pass                      │
                               ▼                           ▼
                   ┌───────────────────────────────────────────────────────────┐
                   │ STAGE C  simulate  (held-out proteins the explainer never │
                   │ saw).  protein level: predict 0-10  ──▶ Pearson/Spearman  │
                   │        residue level: predict WHICH positions ──▶ AUC     │
                   │        (reuses Stage A's rank_metrics)                    │
                   └───────────────────────┬───────────────────────────────────┘
                                           ▼
                   ┌───────────────────────────────────────────────────────────┐
                   │ STAGE D  the same B+C on InterPLM SAE features.           │
                   │ identical prompts, identical model, simulator blind to    │
                   │ the arm  ──▶ two correlation distributions                │
                   └───────────────────────────────────────────────────────────┘
```

Splits, because selection otherwise hides inside the number: the bundle's proteins
**explain** (A), a second set **chooses** among candidate descriptions (B, only if
`--n-candidates > 1`, which is Banerjee et al.'s design), a third set **reports** (C).

---

## 3. Stage A — localization (built, queued)

`scripts/autointerp_localization.py`, `tests/test_autointerp_localization.py`,
`scripts/launchers/submit_autointerp_localization.sh`. Job 49106347.

**Metric.** Within a protein, rank residues by the unit's activation and ask whether the
concept's annotated residues sit on top: AUC (`0.5` = chance) and AP (which penalizes the
same miss harder when positives are rare — a 2-residue active site in a 400-residue
protein makes AUC look optimistic). Both read the whole ranking, so there is **no top-k and
no activation threshold to choose**, and both are invariant to monotone per-protein
rescaling, which means Luo et al.'s divide-by-the-max is already absorbed.

**Three aggregations**, because "the ranking" is ambiguous:

| name | protein set | selected on activation? |
|---|---|---|
| `global` | every residue of every protein, pooled | no — and for a winner it is directly comparable to its probing AUC, so it doubles as a cross-check |
| `random_proteins` | 50 drawn at random from those containing the concept | no |
| `top_proteins` | the 20 the unit activates most (Luo et al.'s pool) | **yes** — answers "inside the proteins it likes", nothing more |

The best concept is searched on `global` **only**, so the per-protein numbers never pick
the concept they then report.

**Null.** `best_*` is a max over hundreds of concepts and is inflated by construction. The
search is repeated on `--n-perm` permutations of the ranking and reported as a z. The CPU
smoke earns the warning: on 8 proteins the permuted null was already **0.88**, with one
random unit scoring 0.93 *below* its own null. Own-concept AUC has a null of exactly 0.5
and needs no permutation.

**Timestep.** Winners at the `u` that won them **and** at `u=0.9`; random units at 0.9
only. Compare winners-vs-random at the matched pass; quote own-u separately. Reading the
two groups at different `u` would confound unit with timestep.

**Ties are mid-ranked**, and that is load-bearing: activations are fp16, ties are common,
and ordinal ranks leak a residue's sequence position into its AUC (measured before the
fix: a permutation null of 0.384 instead of 0.5 for a concept in the protein's first half).

---

## 4. Stage B — explain (built, queued as a control only)

`scripts/autointerp_explain.py`, `scripts/llm_local.py`. Job 49106787, `MODE=control`.

**Input per unit** (the bundle): proteins at five activation **levels** — `top`, `high`,
`mid`, `low`, `inactive` — each with the window around its peak, residues marked `<<…>>`,
the Swiss-Prot features covering the marked residues, the protein's condensed annotations
and its ten computed properties.

Four decisions and why:

- **Levels, not just the top.** InterPLM's load-bearing choice
  (`InterPLM/interplm/dashboard/help_notes.py:16`): given only top proteins an explainer
  writes "fires on X" and the simulator has no gradation left to predict, so the
  correlation it scores is vacuous.
- **Marking normalized by the unit's CORPUS max**, not each protein's own. Luo et al.
  divide per document, which is right when every document shown is a top one; here the low
  bands exist on purpose and per-protein normalization would stamp confident marks on a
  protein that barely activates.
- **Both granularities in one prompt**, with the model told to choose: `<locus>RESIDUE` if
  the marks fall in a kind of region, `PROTEIN` if the activation tracks a whole-protein
  property, `NEITHER` otherwise. Resolves the per-residue/per-protein dilemma by measuring
  it instead of assuming it.
- **Composition separated.** `amino_acid_*` features are shown as "amino acids at the
  marked residues", not as Swiss-Prot concepts, because telling the explainer that a marked
  K carries the concept `amino_acid_K` is a tautology dressed as evidence.

Excluded from the prompt on purpose, after reading a raw one: `/evidence="ECO:…|PDB:…"`
(≈1000 chars/protein of accession numbers) and the `HELIX/STRAND/TURN/MOD_RES` coordinate
dumps — whatever of them overlaps the activating residues is already stated explicitly.
The bundle keeps both, so this is revisitable without another GPU pass.

**Judge.** `gemma-3-27b-it`, already on scratch (52 GB bf16, from the nla_sae project),
greedy. Declare the deviation: Luo et al. use GPT-4o-mini, Banerjee et al. GPT-4.1-nano,
InterPLM Claude — so absolute describability is not comparable to theirs; the GLP-vs-SAE
comparison is, as long as both arms get the identical model, prompt and decoding.

---

## 5. Stage C — simulate (BUILT 2026-11-17)

The protocol InterPLM and Banerjee et al. share, and the reason to prefer them over Luo et
al. here: Luo's judge returns consistency/complexity 1–5, which is an opinion; a simulator
returns a correlation, which is a measurement.

| level | the simulator is asked | scored by | precedent |
|---|---|---|---|
| protein | "how strongly does this neuron activate on this protein, 0–10" | Pearson + Spearman vs the real per-protein activation | InterPLM, Banerjee et al. |
| residue | "which positions does it activate on" | AUC of the predicted set against the real per-residue ranking | **none — ours** |

The residue level is the point of doing this per residue at all, and it is free: it reuses
`rank_metrics` from Stage A. Neither reference can do it, because their features are
described from protein-level properties.

The simulator never sees activations, marks, bands, the arm, the group, or any probing
number — pinned by `test_simulator_prompt_hides_activations`.

**Built 2026-11-17**: `autointerp_explain.py simulate`,
`scripts/launchers/submit_autointerp_simulate.sh`, 6 tests. The held-out sampler is
`--bundle-heldout-per-band` in Stage A (default 4 → 20 per unit, half `select` half
`report`, no extra GPU); the candidate loop is Stage B's `--n-candidates`; the driver
scores and summarizes. Two things it refuses to do, both because they would look like
results: it **exits** on a bundle with no `heldout_proteins` rather than scoring on the
proteins the explainer was shown, and it reports `nan` rather than 0.0 for a unit whose
held-out spread has no gradation to predict.

**One blocker to run it: the existing 650M bundle predates the flag**, so Stage A's
bundle-writing must run again. `bundle_unit` was deliberately restructured so the SHOWN
proteins do not depend on `heldout_per_band` (pinned by test) — therefore the 20
descriptions already in `docs/autointerp/650m_explain/` stay valid and Stage B does
**not** need re-running.

Cost: the 20-unit control is ~400 calls, minutes. The 1000-unit random sample is ~20k
calls ≈ 17M prefill tokens, one to one and a half hours of H100 on a 27B model, so either
two 2 h jobs or `--bundle-heldout-per-band 2`.

---

## 6. Stage D — the comparison that is the publishable result (designed, unbuilt)

Run B+C unchanged on InterPLM's SAE features and compare the two correlation
distributions. Their released `LLM_Autointerp.csv` carries `(Feature, Summary,
Correlation)` and their dashboard treats `Correlation > 0.5` as usable
(`InterPLM/interplm/dashboard/app.py:128`), which is an external check — but the number we
report must be recomputed by our own pipeline, or it compares our judge to Claude.

Three requirements, each of which can silently void the comparison:

1. **Identical prompt shape.** Nothing in the prompt builder reads the arm; pinned by
   `test_explainer_prompt_is_level_ordered_and_arm_blind`.
2. **The same unit sample discipline.** Random samples of the same size from each bank,
   plus each side's own probing winners, reported separately.
3. **Matched describability input.** An SAE feature is sparse and a meta-neuron is dense,
   so the five bands are not the same object on both sides. This is the one place the
   comparison may be unfair by construction, and it has to be addressed before the run, not
   after: either match on activation quantiles (what the bands already do) and say so, or
   report both and show the conclusion does not turn on it.
   **Measured on the pilot bundle (2026-11-20), before any SAE simulation.** The bands
   are rank-based, so both arms are matched on quantiles. Even so, SAE held-out truths
   are **~35% exactly 0** (bands `low` and `inactive`: median 0.0; `mid` 0.06–0.08). GLP
   truths are **never 0** (`inactive` 0.06–0.08, `low` 0.15–0.19). A zero-inflated target
   makes the SAE's Pearson closer to a binary "is it family X" call, which favours the
   SAE. **Preregistered, so it is fixed before the numbers:** Stage D reports both
   (a) Pearson on all 20 held-out proteins and (b) Pearson on the `top`/`high`/`mid`
   bands only (12 proteins, graded on both arms). Each arm is also read against its own
   permuted-description null. A GLP-vs-SAE conclusion is quoted only if (a) and (b)
   agree in sign; otherwise it is reported as depending on the zero-inflation.

**Pilot (2026-11-20):** `--arm sae` on the 650M SAE (layer 18, 10,240 features). The
units are 87 unique SAE winners (110 concepts, `method=sae` rows of
`probing_partial_frozen110.jsonl`) plus 100 random features, seed 0, in
`650m_sae_localization_pilot100/`. Stage B and C use the GLP arm's exact flags, into
`650m_sae_explain_pilot100/` and `650m_sae_simulate_pilot100/`. The GLP arm's
comparison set is its 101 winners plus a 100-unit random subset (it has 1000).

---

## 6.5 The falsification test, on the describability axis — do not skip this

§4.2 of the paper killed its own lens result by regressing the winning meta-neuron on the
SAE dictionary. The identical move is available against a describability result — *"your
unit is describable because the dictionary already spans it"* — and if we do not run it
first, a reviewer will, and the extension dies exactly like Table 1 did.

So the falsification is part of the experiment, not a rebuttal held in reserve. Three
tests, in increasing strength, on the **random** sample (not the winners):

1. **Linear recoverability, as in §4.2 but on unprobed units.** Regress each described
   meta-neuron on the full 10,240-feature SAE dictionary and report held-out R². The
   paper's 0.76/0.73 was measured on units that *won an annotated concept*, i.e. on units
   selected to be annotation-aligned, which is the most favourable case for the dictionary.
   The honest prediction, to write down before running it: R² on random units will be
   **lower**, because there is no annotation steering the selection toward the dictionary's
   own basis. If it is not lower, the concentration verdict generalises and the lens
   contribution is finished — say so.
2. **Description transfer.** Take the description our pipeline writes for a GLP unit and
   ask the simulator to predict the activation of the **best-matching SAE feature** from it.
   If a GLP unit's description predicts an SAE feature as well as it predicts the GLP unit,
   the two carry the same thing and GLP only renamed it.
3. **k-feature describability.** The analogue of the paper's `k*`: how many SAE features
   must be shown to the explainer jointly before its description of them predicts the GLP
   unit as well as the GLP unit's own description does. A `k*` of 1 means the dictionary
   holds it as one atom; a large or unreachable `k*` is the describability version of
   concentration — and, unlike Table 1's version, it is a *positive* claim about the
   meta-neuron being the unit of description.

Test 3 is the one worth the compute, because it is the only one that can produce a result
the concentration argument cannot absorb. Build 1 and 2 first anyway: they are cheap and
they bound what 3 can mean.

---

## 6.6 What this changes in the paper

| paper location | change |
|---|---|
| §4.2 (lens) | add a describability subsection: random-unit coverage and the GLP-vs-SAE correlation distributions; keep the concentration finding, now bounded to annotation-aligned winners |
| §3.2 (methods) | add the localization metric and the explain→simulate→correlate protocol, with the judge declared as an open model |
| new table | per-arm describability: n units, parsed-contract rate, mean simulator correlation (protein and residue level), fraction above InterPLM's 0.5 usability bar |
| Appendix D (falsification) | extend with §6.5's three tests, on random units |
| §5 (conclusions) | the future-work sentence about automated interpretation becomes a result, or an explicit null |

What this does **not** fix, and what main track will also ask about, is the editing side:
the naturalness failure is traced to the decoder (§4.3), the beam decoder is measured but
weakly steering, and step 4 (in-sampler guidance) has never run. Autointerp strengthens the
lens half only. If the describability result comes out null, the lens half has no
counter-argument left and the submission has to stand on the editing half — which is
currently a negative result. Worth deciding that order of risk **before** spending the
compute.

---

## 7. Preregistered decision rules

Written before the numbers exist, in this repo's §53 style. Each is a gate: failing it
stops the stage rather than reframing it.

- **Gate 1 (Stage B, the positive control).** 20 winners with near-perfect own-concept
  localization. If a human reading the 20 rows judges fewer than **12** descriptions as
  naming the right biology, the judge is the bottleneck: stop, and either change model or
  abandon Stage C. The `hint_mentions_concept` flag is a skim aid, **not** the criterion —
  paraphrases miss it ("linker histone" for `Domain_H15`).
  **AMENDED 2026-11-17 after the first run, which it mis-scores — see §7.1.**
- **Gate 2 (Stage A, tier 1).** If the winners' own-concept `global` AUC does not
  reproduce their probing AUC to within ~0.05, the pass is mis-wired (wrong `u`, wrong
  column join) and nothing downstream is interpretable.
  **PASSES (2026-11-17), but only read folded.** Raw, the 110 winners' own-concept
  `global_auc` is 0.449 against a probe mean of 0.932, which looks like a catastrophic
  miss and is not one: meta-neurons are **signed** where SAE features are not, so a unit
  can carry its concept in either tail, and `AUC(-v) = 1 - AUC(v)`. The distribution is
  bimodal around 0.5, not centred on it. `max(auc, 1-auc)` reproduces the probe to **0.042
  mean absolute**, inside the ~0.05 tolerance. Direction is therefore a property of the
  *reading*, not of the pass, and `*_global_auc_folded` is the column to read.
  **This is not licence to orient units.** Flipping a unit by its own probed concept was
  tried and reverted twice (`fca1a2b`, `d082a0f`): the probed concept is the LABEL, so
  orienting by it leaks into Stage D asymmetrically, since SAE features cannot be flipped
  at all. Luo et al. touch sign in exactly one place, `glp/script_probe.py:73`, and it
  decides which unit *wins*, not how to read one.
- **Gate 3 (Stage A, tier 2).** The claim "meta-neurons are monosemantic in general"
  requires the random sample's `bestbio` z to be positive and separated from zero. A
  positive `best` z with a null `bestbio` z means we found composition detectors, and must
  be reported as exactly that.
- **Gate 4 (Stage D).** A GLP-vs-SAE difference counts only if it survives on **both**
  simulator levels, or is explicitly reported as level-specific. One level moving is a
  half-result, in this project's own idiom (`§41`: a method must move both axes).
- **Gate 5 (§6.5, the one that decides whether this is publishable).** A describability
  lead over the SAE counts as a NEW contribution only if it is not absorbed by the
  concentration argument: random-unit R² on the SAE dictionary must come out below the
  paper's 0.76/0.73, or `k*` for describability must exceed 1 for a clear majority. If
  neither holds, the honest report is "the concentration verdict extends to describability"
  and the lens half of the ICML story is a null. Decide that before the compute, not
  after.

What would make the whole thing a null and should be said plainly if so: random units
score at their permutation null, the winners localize no better than `top_proteins`
selection explains, and the SAE and GLP describability distributions overlap.

---

## 7.1 Gate 1, as written, scores label-copying — the 2026-11-17 amendment

Gate 1 ran on 20 gemma-3-27b-it rows (`docs/autointerp/650m_explain/explanations.jsonl`,
20/20 met the output contract, no placeholders, median description 66 chars — the run
itself is clean). By the gate's own criterion it **fails**: 9 descriptions clearly name the
right biology and 1 is partial, against a threshold of 12.

The gate should not be read that way, because of what decides those 10. Following
InterPLM §3.5, the prompt prints the Swiss-Prot features on the marked residues, and for
**7 of the 20** units the probed concept is itself one of them. Split on that:

| true concept in the prompt | n | correct |
|---|---|---|
| yes | 7 | **7/7** |
| no | 13 | **2/13** |

Those are two different measurements wearing one number. Where the answer is printed the
model gets it every time; where it is not, it is near the floor. So "fewer than 12 → change
model or abandon Stage C" acts on a quantity that is mostly **whether the annotation
happened to be in the prompt**, which is a property of Swiss-Prot coverage on those
proteins, not of the judge and not of the meta-neuron.

Two things this is **not**:

- **not a prompt bug.** Printing the annotations is InterPLM's released protocol (§3.5,
  "the Swiss-Prot concept information including text information not applicable for
  classification"), and it is not a leak for their metric, whose target is predicting the
  annotation columns on held-out data. It is a leak for *ours*, because Gate 1 asks the
  judge to *name* the concept.
- **not evidence that a bigger explainer fixes it.** The alternative tested the same day
  (Qwen3.8-27B, `650m_explain_qwen38`) measured nothing: it is a reasoning model whose
  chain-of-thought exhausts `--max-new-tokens 256`, so no tagged answer ever arrives. The
  group's shared space tops out at the 27B class, so "use a stronger model" buys a tie on
  size at best.

### What replaces it

**The annotations stay in the prompt.** Both references print them and we follow them;
nothing in this amendment changes the pipeline's inputs. What was wrong is narrower, and
it is ours alone: Gate 1 is the only place in this project that scores a description by
**whether it names the concept**, and that is the one scoring rule the printed annotation
can satisfy for free.

Neither reference scores naming. InterPLM and Banerjee et al. both score by **simulation**
(§5): hand the description to a second model, ask it to predict the activation on
**held-out** proteins, and correlate against the truth. Under that rule an annotation in
the explainer's prompt gives nothing away, because the answer is a number about proteins
the simulator never saw. That is why they can print the concept and still measure
something. InterPLM says as much from the other direction (§3.5): there is "only a weak
dependence between a feature's Swiss-Prot concept prediction performance and its LLM
description accuracy".

So Gate 1 is not re-specified to fix the prompt. It is **cut back to what it was for**:

- **Gate 1 (as amended) — contract and judge sanity, annotations included.** On the 20
  unblinded control rows: ≥ 18/20 must meet the output contract, and on the subset where
  the concept IS printed, ≥ 6/7 must name it. That is the whole gate, and it is all the
  original could actually detect — "is the judge wired up and does it read the prompt it
  is given", asked before paying for Stage C. Measured: **20/20 and 7/7 — passes.**
- **Describability is Stage C's measurement, not Gate 1's.** The original gate was
  overloaded: a 12/20 naming threshold was asked to stand in for a correlation that only
  the simulator can produce. The honest sequencing consequence is therefore that **Stage C
  is not abandoned, and is the thing actually blocking** — it is designed and unbuilt.
- **`--blind` is a diagnostic, demoted.** It withholds the marked-residue features and the
  annotation block while keeping sequence, activations, composition and properties. It has
  one real job, in **Stage D**: the GLP and SAE arms must not receive the printed-concept
  hint at different rates, since a difference in hint rate would read as a difference in
  describability. Measure the hint rate per arm first (it is free, computed from the
  bundle); run the blinded arm only if the two arms differ. Do **not** treat a blinded
  naming score as the headline describability number — that would be a metric no
  reference uses, on a prompt no reference runs.

For the record, since it is a real measurement even if it is not the gate: blinded naming
performance on these 20 is **unrun**, and the unblinded 2/13 on unprinted concepts is the
nearest thing to a floor we have.

### Harness defect this uncovered

`parse_explanation` reported `parsed_ok=True` for 9 rows containing no answer — 8 the
literal `...` placeholder, 1 the instruction line echoed back — in a function whose own
comment says it is strict "because a silently mis-parsed answer becomes a fake
measurement". Fixed 2026-11-17 (`_is_nondescription`): both modes now return `None`. The
qwen file goes 9 → 0 parsed, the gemma file stays 20 → 20. Any explainer rerun predating
that fix must be re-parsed before its counts are quoted.

---

## 8. Known risks, recorded now

- **The judge is a confound.** A weak judge degrades both arms and compresses the
  difference. Gate 1 bounds it; a sanity re-run of a subset on a stronger model is the fix
  if a key ever appears.
- **The prompt contains the answer for some units, and nothing in the original gates
  noticed.** The annotations printed on the marked residues include the probed concept for
  7/20 controls, which inflates any score that rewards naming it (§7.1). This is the
  bigger risk for **Stage D** than for Stage B: the SAE arm's winners are selected on the
  same Swiss-Prot columns, so both arms get the hint, but not necessarily at the same rate
  — and a difference in hint rate would read as a difference in describability. Measure the
  hint rate per arm and report it beside the comparison, or run Stage D blinded.
- **`top_proteins` is selected on activation** and will flatter every unit. It is reported
  because it is Luo et al.'s reading, next to two unselected aggregations.
- **Tier 3 has no metric.** A description of something outside the vocabulary cannot be
  scored against annotations at all; the only honest score for it is the simulator
  correlation, which is why Stage C is not optional.
- **Queue, not compute, is the bottleneck.** `acc_debug` rejects every submission with
  `QOSMaxSubmitJobPerUserLimit` on an empty queue — a leaked per-user counter, most likely
  from the 2026-11-13 `scontrol update qos=acc_debug` promote followed by a cancel. It
  needs a slurmctld restart or a BSC ticket; until then everything runs on `acc_bsccs`
  with ~20 h waits.

---

## 9. Session log — resume here

### 2026-11-23: Luo et al. Table 5, reproduced on all 110 probe winners — it does not pass

Job 49331851 (13 min, 3 draws, `docs/autointerp/650m_frozen110_full/`). Same protocol as
Luo et al. §5.3: the 650M GLP winner per frozen concept, top-3 test proteins by max
activation, top residues marked. Two additions over their eyeball check:
`carries_concept` (the protein has >= 1 residue labelled with the concept) and a sign fix
(`top_proteins_oriented`: 61/110 units sit higher OFF their concept, so ranking on the raw
value, as Luo et al. do, cannot show it).

| ranking | top-3 proteins carrying the concept | peak residue on the concept |
|---|---|---|
| raw (Luo-faithful) | 0.158 | 0.115 |
| oriented | 0.303 | 0.239 |
| chance (share of proteins carrying it) | 0.033 | — |

- About 9x chance, but **58% of units have 0/3 top proteins carrying their concept** and
  only 18% have 3/3. It does not improve with probe AUC: units at AUC >= 0.97 (n=57) score
  0.31, the same as those under 0.9. Of the top 12 by AUC (all >= 0.995), 10 have 0/3.
- **Why AUC ~1.0 and still the wrong top proteins:** the probe draws its negatives from
  the **same proteins** that carry the concept (`balanced_indices`,
  `glp_plm/eval/probing_1d.py:63`). Its AUC measures *where inside the right protein* the
  unit fires, and never sees a protein without the concept. Max-activation over the
  corpus asks the other question. Table 1's AUC is a within-protein localization score,
  not "this unit fires on the concept".
- The misses are often **neighbouring families**: Effector region -> septins (also
  GTPases), NMP -> GET3 / G proteins (P-loop NTPases), H15 -> histone H2A, MADS-box -> HLH
  transcription factors. Read by eye, as Luo et al. do, several would pass as
  "consistent". With the labels checked, they do not carry the concept. That is the
  weakness of an eyeball Table 5.
- **The SAE arm is measured** (job 49334980, `docs/autointerp/650m_sae_frozen110_full/`),
  same 110 concepts, same corpus, same protocol. **The SAE wins Luo et al.'s own check**,
  paired per concept over all 110:

  | ranking | GLP | SAE | diff | Wilcoxon p |
  |---|---|---|---|---|
  | raw (Luo-faithful) | 0.158 | **0.467** | +0.309 | 3.4e-08 |
  | oriented | 0.303 | **0.448** | +0.145 | 0.0032 |

  SAE better on 35% of concepts and worse on 17% (oriented); 3/3 for 30% of SAE units vs
  18% of GLP's, 0/3 for 43% vs 58%. And the GLP's probe AUC on these same concepts is
  **higher** (0.932 vs 0.872) — the dissociation in one line: the GLP localizes better
  inside the right protein, the SAE picks the right proteins.
- **Signed vs rectified is most of the orientation gap:** 55% of GLP winners sit higher OFF
  their concept against 4% of SAE features. A ReLU SAE feature is "fires on X" by
  construction; a meta-neuron is `SiLU(gate.time).up_proj` and takes both signs, so a
  raw-ranked Table 5 is the wrong reading for half of them. Luo et al. have no analogue of
  this and rank raw; that choice costs the GLP arm 0.158 -> 0.303 here.
- This is the third measurement pointing the same way (Stage C protein-level, Stage D
  winners, and now Table 5): **probing favours the GLP, every describability check favours
  the SAE.** None of them contradicts Table 1, because Table 1's negatives come from the
  same proteins as its positives.

### 2026-11-20: Stage C on all 1101 units; Gate 3's null is anti-conservative

- **Stage C, protein level, finished** (job 49243892, 59 min at `BATCH_SIZE=4`, so
  batching beat the 6–7 h estimate roughly 6×). It scored 1098/1101 units, n=20 each, in
  `650m_simulate_ho1000/`. Mean Pearson **0.233**, median 0.222, and 243/1098 above 0.5.
  By group: random (n=997) **0.230** (median 0.223, q10/q90 −0.18/0.67, 22% > 0.5);
  winners (n=101) **0.267** (median 0.219, 24% > 0.5). The winners barely beat random
  units. **Not quotable yet:** there is no null beside it.
- **Permuted-description null, built and submitted.** The new flag `simulate
  --permute-descriptions SEED` (env `PERMUTE_SEED` in the launcher) scores unit A on its
  own held-out proteins with unit B's description, using a seeded derangement within
  `group`. Each row records `description_from`. The run refuses to resume into a dir
  whose rows have a different seed. This is pinned by
  `test_simulate_permuted_null_derangement_and_resume_guard`. **Job 49263629**
  (`acc_debug`, same flags as 49243892, seed 1) writes to `650m_simulate_ho1000_perm1/`.
  Read the true 0.230 against the null mean, paired per unit. If the null comes out well
  above 0, generic descriptions are tracking a protein-level factor (length,
  composition) that is shared across units.
- **Gate 3 verdict: as computed it passes, and it cannot be read.** Random-unit `bestbio`
  z (in `650m_localization/localization.csv`): mean 1.22, median 1.23, sd 0.63. 97% of
  units are above 0 (t = 61), but only 21% are above 1.645, 9% above 2 and 1% above 3.
  Winners: mean 1.40, 12% above 2. Three things say the null is wrong, not the units:
  (i) the best concept rests on a **median of 5 proteins** (q10: 1; 68% ≤ 5; none ≥ 50);
  (ii) **148/1000** random units pick the same concept (`Active site_S-palmitoyl
  cysteine intermediate`), and the next ones are similarly rare PTMs; (iii) the null
  (`global_auc_torch`) **shuffles the ranking over all ~630k residues**. That destroys
  the within-protein clustering the real labels have, so any unit whose activation
  varies by protein beats it on some few-protein concept. On a synthetic corpus with no
  concept signal, the residue null is about **9× narrower** than the real AUC's spread
  (`test_circular_null_prices_protein_clustered_labels`). So z ≈ 1.2 everywhere is what
  this null produces with no monosemanticity at all.
- **Fix, built:** `autointerp_localization.py --null-kind circular` rolls the ranking by
  a random offset, which keeps the protein blocks. `residue` stays the default so earlier
  runs reproduce. **Not run yet** (one `acc_debug` job at a time). Next, after 49263629:
  Stage A with the 49148707 args, no `--bundle`, plus `--null-kind circular`, into
  `650m_localization_circ/` (about 11 min). Gate 3 is decided on that. If the random
  units' z collapses, the honest report is "random meta-neurons localize no better than
  protein-level variance explains", which is §7's null clause. A remaining caveat even
  with the circular null: a best concept on 1–5 proteins is protein identity, not
  biology. Consider a support floor (e.g. ≥ 20 proteins) for the `bestbio` search.
- **Permuted null, measured** (49263629, 63 min, `650m_simulate_ho1000_perm1/`).
  Null mean Pearson **0.021** (3.5% > 0.5). Paired per unit, true − null: random
  **+0.205 [0.179, 0.229]** (n=990, Wilcoxon p=1e-44, true > null for 69% of units);
  winners **+0.290 [0.216, 0.372]** (n=99, p=4e-9, 78%). 27% of units beat the null's
  95th percentile (0.464). The shared-protein-factor worry is **refuted**: other units'
  descriptions predict nothing. So the 0.23 is unit-specific signal. It is real, and weak.
- **Why 0.23 sits so far under InterPLM's median 0.72.** None of these is measured
  separately. (i) Their SAE features are sparse, and they excluded those with < 20
  proteins in the top bins, which makes the prediction almost binary ("is this family X")
  and readable from the protein name. Our meta-neurons are dense and we sample them at
  random. (ii) Their judge is Claude-3.5 Sonnet; gemma-3-27b gives a median of 4 distinct
  values per unit (6 is its default answer; corr(pred sd, Pearson) = 0.54). (iii) The
  pipeline can produce high numbers: the hinted controls scored 0.875. **Stage D** (SAE
  features through this exact pipeline) is what separates "harsher pipeline" from "less
  describable".
- Circular-null Stage A was submitted by the chain as **job 49266254**.

### 2026-11-20 (later): Stage D pilot — the SAE is MORE describable than GLP meta-neurons

Chain finished: Stage A circular (49266254, 10 min) → SAE Stage B (49266949, 52 min,
187/187 parsed) → SAE Stage C (49269659, 12 min). Both arms used identical prompts and
flags; `explain` mode prints no concept, so neither arm is hinted (the `hint_*` fields
exist only on `positive-control` rows).

Protein level, both preregistered readings of §6 ((a) all 20 held-out proteins, (b) the
`top`/`high`/`mid` bands only, which are graded on both arms). GLP random units are a
seeded 100-unit subset, to match the SAE arm's 100:

| set | reading | GLP | SAE | diff | Mann-Whitney p |
|---|---|---|---|---|---|
| random (100 vs 100) | (a) all 20 | 0.243 (26% > 0.5) | **0.369** (33%) | −0.126 | 0.008 |
| random | (b) graded | 0.239 | 0.272 | −0.033 | **0.46** |
| winners (101 vs 87) | (a) all 20 | 0.267 (24%) | **0.589** (68%) | −0.322 | 5.1e-10 |
| winners | (b) graded | 0.232 | **0.490** (62%) | −0.258 | 2.5e-05 |

- **The signs agree in both sets, so §6's rule permits quoting it**, with two
  qualifications. The **random-unit** gap is mostly the zero-inflation the preregistration
  predicted: it drops from −0.126 to −0.033 and goes null under reading (b). The
  **winners'** gap survives both readings and is large.
- **This is the opposite of the hoped-for direction** (§0: "GLP meta-neurons describable
  in natural language — and more so than SAE features"). On this pilot the SAE's
  annotation-aligned features are **more** simulator-predictable than the GLP's, by
  +0.26 Pearson on the conservative reading, and 62% of them clear InterPLM's 0.5 bar
  against 26%.
- **Level-specific, so Gate 4 is not satisfied either way.** Only the protein level ran;
  the residue level is the broken one (it measures LLM counting, see above). Gate 4 wants
  both levels or an explicit level-specific report. This is the latter.
- It also explains the InterPLM gap honestly: our pipeline is harsher (gemma, random
  units), **and** SAE features really are easier to describe. 0.589 on the SAE winners
  with our own judge is within reach of InterPLM's 0.72 median.
- **The SAE arm's permuted null is measured** (49270203, 16 min,
  `650m_sae_simulate_pilot100_perm1/`), and it does not rescue the GLP. Both arms clear
  their own null, the SAE by more:

  | arm | set | true | null | diff | Wilcoxon p | true > null |
  |---|---|---|---|---|---|---|
  | GLP | random (990) | 0.229 | 0.025 | +0.205 | 1.4e-44 | 69% |
  | GLP | winners (99) | 0.268 | −0.022 | +0.290 | 4.0e-09 | 78% |
  | SAE | random (100) | 0.369 | 0.080 | +0.289 | 2.2e-10 | 76% |
  | SAE | winners (87) | **0.589** | 0.087 | **+0.501** | 1.1e-12 | 85% |

  The SAE's null sits slightly higher (0.08 vs 0.02), consistent with its zero-inflation
  giving generic descriptions something to predict, but the margin over null is still
  +0.501 against the GLP's +0.290 on winners. Reading the gap as null-relative does not
  change the direction.
- **Still owed before this goes in the paper:** the 1000-unit
  SAE random sample (this is 100), and §6.5's concentration tests, which now matter more
  — a describability lead for the SAE is exactly what Gate 5 was written to catch.
- **CORRECTION: the circular null changes nothing, and my "anti-conservative" claim above
  was wrong for this data.** Job 49266254 (`650m_localization_circ/`, 10 min). Random
  units: null mean 0.871 → 0.885, `bestbio` z 1.22 → **1.16**, and 8% above 2. Winners:
  1.40 → 1.28. The synthetic test labels **whole proteins**. The concepts that win here
  are **single-residue** annotations, and labels on isolated residues are not clustered,
  so a roll prices them like a shuffle. Keep `--null-kind circular` (it is the right
  null for region-level concepts), but the residue null was not Gate 3's problem.
- **Gate 3 verdict: FAILS as a monosemanticity claim. Random meta-neurons are
  residue-identity detectors.** Measured from the label matrix: for **61% of random units**
  the winning `bestbio` concept's labelled residues are ≥ 90% one amino acid (median
  purity **1.00**, median **8** labelled residues; S-palmitoyl cysteine is 5/5 C,
  PolyADP-ribosyl Glu is 1/1 E). These are composition columns under a PTM name, picked
  as the max over tiny samples. The `bestbio` filter excludes only the `amino_acid_*`
  columns, so this is §7's own failure clause ("we found composition detectors")
  arriving through the back door. The z for the pure and impure subsets is similar (1.24
  vs 1.03), so the impure 39% are not clearly better either. Winners: purity median
  0.61, 47% ≥ 0.9. **Before Gate 3 can be re-asked,** `bestbio` must also exclude
  concepts with residue purity ≥ 0.9 and apply a support floor (e.g. ≥ 20 labelled
  proteins; only 29/1000 random units' best concept clears it, at z 0.86). Not built.
- The SAE-arm edits in `autointerp_localization.py` (`sae_unit_bank`,
  `best_sae_units`, `--arm sae`) predated this session. They were smoke-tested on alogin4 (24 s) and committed with the Stage D pilot. That pilot (§6) is chained after 49266254: Stage B, then C.

### 2026-11-19: acc_debug is back; bundle for the 1000-unit run submitted

- **The leaked `acc_debug` counter has cleared.** The user's row is gone from the
  `assoc_mgr` listing, and a submit was accepted.
- **Job 49231740** (`acc_debug`, 1 h) runs Stage A with `--bundle-only` on winners + 1000
  random units (seed 0, `--bundle-heldout-per-band 4`). Output goes to
  `docs/autointerp/650m_localization_ho1000/explainer_bundle.json`, a **new** dir, because
  the broken 49162214/49162215 (`acc_bsccs`) are still queued and write to
  `650m_localization_ho`. Cancelling them was not done this session, and they are
  harmless: 49162214 writes no bundle, and 49162215 exits on the default bundle. They
  should still be cancelled.
- **Option B is implemented.** With one candidate per unit, Stage C now scores on all 20
  held-out proteins (`"on": "all"`). With several candidates it still selects on `select`
  and reports on `report`. This is pinned by
  `test_simulate_single_candidate_scores_on_all_heldout`. The 11-18 numbers in
  `650m_simulate_login/` remain n=10 (`"on": "report"`). Do not resume into that dir: the
  rows would mix. Re-run the controls to a new dir if a like-for-like n=20 is wanted.

**Later the same day.**
- Stage B finished on all 1101 units (jobs 49232730, 49236341, 49241590), with 1101/1101
  parsed. `locus` came out RESIDUE for 1099 and PROTEIN for 2, so it carries no signal.
- Stage C ran on the login node on 10 random units (seed 0), n=20 each, into
  `650m_simulate_ho1000_sub10/`. Protein-level mean Pearson was **0.188** (1/10 above 0.5);
  residue-level mean AUC was **0.469**. The specific descriptions (peptidase S1, EF-hand,
  zinc finger) scored best; the generic "disordered, K/R-rich" ones scored at or below 0.
- **The residue level is broken by design, not by indexing.** Truth and sequence are
  aligned. (130/22020 rows have a `peak_position` that disagrees with the argmax of the
  window profile; probably ties, not checked.) But the simulator cannot locate positions
  in a 121-residue string. Its predicted positions hit the amino acids its own description
  names at the chance rate (e.g. R/K 0.17 vs 0.12, C/L 0.12 vs 0.14), and its answers are
  arithmetic runs ("6, 9, 11, 13, 16, ..."). Residue AUC measures LLM counting. Fix this
  before quoting it: number each residue in the prompt, or have the simulator mark the
  sequence instead of listing positions.
- **Job 49243892** runs protein-level Stage C on all 1101 units (`LEVELS=protein`,
  `BATCH_SIZE=4`, which is untested at this size) into `650m_simulate_ho1000/`. Rate
  estimate from the login run: ~55 calls/min at batch 1, i.e. ~22k calls ≈ 6-7 h at batch
  1. So it needs several resumed 2 h jobs unless batching speeds it up.
- Still owed before quoting describability: the permuted-description null (unit A scored
  with unit B's description), and the Gate 3 verdict.

**Next, one debug job at a time:** (1) once 49231740 finishes, check its bundle has
1000 `random` units, each with 20 `heldout_proteins`. (2) Run Stage B with `MODE=explain`
on that bundle, into a new dir (it resumes, so expect 2 h chunks). (3) Run Stage C on its
output. (4) Write the Gate 3 verdict, which is still owed from 11-17.

### 2026-11-18: Stage C's first number, run on the login node

**The queued jobs were left alone, and 49162214 is broken as submitted.** Its submit line
has no `--bundle` (the 2026-11-16 run 49148707 passed it as arg 5), so it will write
`localization.csv` but no `explainer_bundle.json`, and 49162215 will exit on the missing
input. Its `localization.csv` is still the same-seed identity check from the entry below.

**Stage A, winners only, on `alogin4`:** new `--bundle-only` flag (writes the bundle and
nothing else: skips the own-u passes and all per-unit scoring, which is what exceeded the
300 s CPU cap). 3 min wall / ~245 s CPU. Output `650m_localization_ho_login/` (untracked,
like the original bundle). **Checked:** `proteins` and `corpus_percentiles` identical to
`650m_localization/` for 101/101 units; every control has 20 held-out (10/10), all with
properties. A first version of the flag dropped `properties` (it set `--bundle` after they
were computed); caught by that diff, fixed before Stage C ran.

**Stage C on the 20 controls** (`650m_simulate_login/`, same flags as 49162215: gemma-3-27b,
batch 1, greedy, n=10 `report`). Three login-node launches, resumed per (unit, level):

| level | n | mean | median | threshold |
|---|---|---|---|---|
| protein Pearson | 19 | 0.369 | 0.453 | >0.5: 7/19 |
| residue AUC | 19 | 0.536 | 0.555 | >0.6: 5/19 |

- **The simulator works**; this is not a near-0 pipeline failure. Unit 84548 is NaN because
  the simulator answered 6 for all 10 proteins (constant prediction), not a parse failure.
- **The protein-level signal is carried by the hinted controls.** Split by
  `hint_mentions_concept`: True (5 units) mean Pearson **0.875**, all ≥0.80; False (10
  scored) **0.174**; None (4) 0.224. That is §7.1's label-copying worry reappearing at
  Stage C: the five best descriptions are the five whose prompt printed the concept. Do not
  quote 0.369 as describability without that split.
- **Residue level is near chance** (0.536), and 6 units score on ≤6 of 10 proteins, so it
  rests on even less than n=10. Of the 200 residue answers, 146 were scored, **50 were
  `NONE`** (the simulator says the unit fires nowhere, which leaves no ranking to score),
  and 4 gave only positions outside the window (counting from 1 when the window started
  at 65–150; dropped, not clipped, by design). A `NONE` is currently a silent drop. It
  should probably count as a prediction (all-negative → AUC 0.5, or a separate
  "abstained" rate), or the unit mean is computed only over the proteins where the
  simulator committed.

**Next:** the n=10 vs n=20 decision (option B below) is more pressing now, since n=10 and
a 5-vs-10 hint split is all these numbers rest on. Then the 1000-unit run.

### 2026-11-17 (evening): Stage C's first run is queued

**Where it stands.** Stage A ran on 110 winners and 1000 random units (job 49148707).
Gate 2 passes when folded (§7). Stage B has run for the **20 positive controls only**, and
the amended Gate 1 passes (20/20, 7/7). Stage C has **never produced a number**. Gate 3's
inputs are in `650m_localization/localization_summary.json`, but **no verdict has been
written**: random `best` z is 1.22 against the winners' 1.37, both nulls are 0.871, and the
composition share is 0.0. Record a verdict, with the per-unit spread and not only the mean,
before the 1000-unit run.

**In the queue (submitted 2026-11-17, both on `acc_bsccs`).** `acc_debug` was tried first
and still rejects with `QOSMaxSubmitJobPerUserLimit`, the leaked counter, day 5.

| job | what | output |
|---|---|---|
| 49162214 | Stage A re-run, defaults + `--bundle-heldout-per-band 4` (the default), so the bundle carries 20 held-out proteins per unit (10 `select`, 10 `report`) | `docs/autointerp/650m_localization_ho/` (a **new** dir; the original `650m_localization/` is untouched) |
| 49162215 | Stage C on the 20 controls, `--dependency=afterok:49162214`, protein + residue level | `docs/autointerp/650m_simulate/` |

The shown proteins are independent of the held-out flag (pinned by test), so the 20
descriptions in `650m_explain/explanations.jsonl` stay valid against the new bundle.
**Check first:** that the new `localization.csv` matches the old one (same seed, so it
should be identical; a difference means something changed). Then read
`650m_simulate`. When both jobs were submitted, SLURM gave no start estimate.

**If the queue stalls: the login node is a partial fallback.** `alogin4` has H100s, but a
process is killed at 300 s of CPU time (see `scripts/launchers/README.md`). Stage C resumes
per (unit, level), so it can be finished in about 10–15 relaunches. Stage A at full size
will not fit; a winners-only version (`--n-random 0 --n-perm 0`) might, and is all the
controls need. **Not measured.** If it is done this way, cancel the queued jobs.

**The 20-control result is a pipeline check, not the describability number.** These are
the best-localizing winners, selected twice over. If their simulator correlations are
near 0, stop and debug the simulator before the ~20k-call 1000-unit run.

**Decide before the 1000-unit run: n=10 vs n=20 per unit.** With `--n-candidates 1` (the
default), `cmd_simulate` scores only the 10 `report` proteins and the 10 `select` ones go
unused, so each unit's Pearson rests on n=10, which is very noisy. The two options:

- **A.** Several candidate descriptions (Banerjee et al.): `select` chooses, `report`
  measures. This costs more calls and is still n=10.
- **B.** With one candidate, score on all 20 held-out proteins. There is no selection, so
  there is no bias to guard against. This is a one-line change in `cmd_simulate`'s
  reporting step, and no re-run is needed. **Recommended.**

**Then, in order:** Stage B + C on the 1000 random units (two 2 h jobs, or
`--bundle-heldout-per-band 2`). Then Stage D, starting with the per-arm hint rate, which
is free from the bundle. Then §6.5 tests 1 and 2, then test 3 (k*), which decides Gate 5.

