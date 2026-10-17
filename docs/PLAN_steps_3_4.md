# Plan — steps 3 and 4: giving the prior a job the Gaussian cannot do

User spec, pasted 2026-10-17. This is the authoritative task list for these two steps;
it is recorded verbatim in intent (lightly reformatted) so the decision rules cannot be
rewritten after seeing results.

**Why this plan exists now.** §24–§25 showed a Mahalanobis distance ties the GLP as a
post-hoc *selector* at both scales, and the agreed framing is that parity there is fine
(see memory `selector-parity-framing`): the prior's distinct value has to come from
things a covariance cannot do — deciding *where* to edit, *when* to stop, and steering
*inside* the sampler. Steps 3 and 4 are exactly those three.

---

## Step 3A — the GLP decides WHERE to edit

Changes only how the k positions are chosen (Algorithm 1, line 3). Everything else
identical.

- [x] Compute a per-position GLP density signal
- [x] Variant A: mask the k most off-manifold positions
- [x] Variant B: mask the k most typical positions
- [x] Control: uniform random mask (current behaviour), same k
- [x] GRAVY only, 3 alphas, 20 starts per direction
- [x] Report divergence, %degenerate and pTM **at matched edit budget**

**Decision rule (fixed in advance):**
- If either variant beats random at the same budget → extend.
- If neither beats it → discard, and report that alongside Huang's relatedness result.

**RESULT (2026-10-17): mixed, then DISCARD on the rounds grid.** At 30 rounds
`off_manifold` wins (+0.046 pTM, +8.5 pLDDT, efficacy matched) -- §28. Extended to
rounds 1 and 10, the effect shrinks monotonically and reverses sign (-0.009 / +0.018 /
+0.046 pTM), so r1 LOSES and r10 is not significant, and the mirror arm's symmetry does
not replicate at r10 -- §29. Quote §28 as 30-round-specific. Charge and instability not
yet run.

## Step 3B — the GLP decides WHEN to stop

Does not change the algorithm: adds a per-sequence stopping criterion.

- [x] Monitor the GLP diffusion loss round by round, per sequence
- [x] Define the stopping criterion (threshold, or change of slope)
- [x] Record each sequence's stopping round and compute the mean
- [x] **Indispensable control:** stop at a random round, with the same mean
- [x] Control: fixed 30 rounds (current behaviour)
- [x] GRAVY only, 3 alphas, 20 starts per direction
- [x] Report divergence, %degenerate and pTM for all three arms

**Decision rule:**
- If adaptive does not beat random-at-the-same-mean-round → the GLP signal adds nothing,
  there were merely spare rounds. Say it that way.
- If it wins → the GLP knows when a sequence is breaking. Extend to all three properties.

---

**RESULT (2026-10-17): NO WIN -- see §31.** Adaptive stops at 7.76/30 rounds; against a
stop-round permutation control (exactly matched, complete derangement) clean pTM is
+0.008 (p=0.14) and pLDDT +0.54 (p=0.29). Do NOT use the "merely spare rounds" wording:
the gain over fixed-30 is itself only +0.029 pTM at p=0.18, because §29 put the loop's
damage as complete by round 10 and the stop rounds all sit past it. The finding worth
keeping is a dissociation -- within the adaptive arm stop_round predicts pTM (rho=-0.246)
and pLDDT (rho=-0.316) while the control is null, and length is ruled out (rho=-0.009
with stop_round; partials unchanged). The prior's loss RANKS but does not ACT.

## Step 4 — in-sampler guidance

Instead of editing then repairing, modify the velocity at each Euler step:

    z <- z - Delta * [ u_theta(z, t) + eta * g(z, t) ]

The rest of SDEdit is unchanged. Hypothesis: spreading the push along the trajectory
costs less off-manifoldness than one hard push followed by a repair.

**Design decisions, before implementing:**
- [x] Starting point: keep t0 = 0.7. (Starting from pure noise is a different
      experiment — that is generating from scratch, not steering an existing protein.)
- [x] **Redefine the control:** eta=0 is NO LONGER the identity, because SDEdit still
      runs. Decide which arm is the control *before* launching — this is exactly where
      the Leu/Val drift appeared last time (§14.5, finding 1).

**SETTLED 2026-10-17, before any 4A generation exists.**

*The control is eta=0 inside the guided operator itself*, i.e.
`sample_on_manifold_guided(..., guidance_scale=0)`, which reproduces plain
`sample_on_manifold` bit for bit given the same generator (the function is written so it
shares the noising; `tests/test_guided_sampler.py` guards it). Not the un-noised
activation, and not the naive arm.

Why this one and not something else: `glp_correct` at alpha=0 *is* SDEdit on an unedited
activation, and `glp_guide` at eta=0 is the same SDEdit on the same activation. The two
experiments therefore share one control operator, so 4A's `steering_attributable`
differencing is the same quantity as the clamp arm's and the two are directly comparable.
Any other choice would reintroduce exactly the §14.5 error of crediting the operator's own
compositional drift to steering.

*The naive arm is dropped* (`--arms corrected`, added for this). In guided mode the push
lives inside the integration, so with correction off nothing steers at any eta and all
etas collapse to the same unsteered decode. Running it would double the job for a constant.
The decoder-only reference it would have provided already exists at eta=0 and in the
canonical clamp run. `--arms` errors out if passed in clamp mode, where naive is what makes
the corrected arm mean anything.

*eta is not alpha and no `--alpha-mode` applies.* The guidance step is direction-normalized
(`grad/||grad||`, scaled by `eta * dt * ||z|| / sqrt(d)`), so ||v|| never enters and eta is
already in property-independent units: a fraction of the state's norm per unit time.
`run_steering.py` rejects `--alpha-mode` in guided mode rather than silently ignoring it.

*The eta grid is unvalidated and must be piloted.* The default 20.0 comes from the adhoc
guided-generation pilots, which is a different task. `PILOT=1` sweeps a wide grid at 3
starts/direction and reports divergence only — the real run's 3 etas get chosen from it,
to bracket the clamp arm's divergence, because the plan's comparison is **at matched
divergence, not matched eta**.

### 4A — fixed-direction guidance (start here)

`g = v`, the diff-of-means vector that already exists. Ten lines to implement.

- [ ] Spread alpha*v along the trajectory instead of adding it before SDEdit
- [ ] GRAVY only, 3 etas, 20 starts per direction
- [ ] Report divergence, %degenerate and GLP diffusion loss
- [ ] Compare against the current corrected arm **at matched divergence, not matched eta**

**Decision rule:**
- If at the same effect it is less off-manifold or less degenerate → it works, extend.
- If not → discard; distributing the push is not the problem.

### 4B — classifier guidance (only if 4A shows signal)

`g = grad_z log p(y|z)`. Classical classifier guidance; viable without DPLM's Taylor
trick because the space is continuous.

- [ ] Train a high/low classifier on activations, time-aware (conditioned on t)
- [ ] Same protocol as 4A

### 4C — meta-neuron guidance (speculative, last)

Clamp a meta-neuron to a target value during sampling. Connects to §3.2: the natural
targets are the concepts on the k*=never list.

- [ ] Pick 2–3 concepts from that list
- [ ] Clamp their meta-neuron during integration
- [ ] Measure whether the concept appears in the decoded sequence

---

## Standing constraints that apply to every run above

From CLAUDE.md and the steering history — these are not optional:

- **t_start = 0.7** for Exp B. 0.5–0.6 is a pathological band.
- **Every generation is scored on all three properties**, whichever was steered.
- **Unique `--exp-name` per run**, or RunLogger silently clobbers the previous run's
  metrics and figures (keyed on the leaf directory alone).
- **Never quote the raw corrected-vs-naive gap**; difference per init against that arm's
  own alpha=0 run (`steering_attributable`), because the correction moves the concept on
  its own (+1.15 ΔGRAVY at alpha=0).
- **Quote effects gated and ungated.** Do not tighten the degeneracy gate on complexity.
- **Do not filter on pLDDT**; use pass rates as an outcome, never as a selection step.
- **No naturalness metric is safe**, and which one fails depends on the property. Read
  the per-metric verdict every run, on the REJECTED rows too.
- Folding is a separate stage in its own venv (`submit_fold.sh`).
- All jobs in `acc_debug` (2h cap, one job at a time).
