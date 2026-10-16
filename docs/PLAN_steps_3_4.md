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

- [ ] Compute a per-position GLP density signal
- [ ] Variant A: mask the k most off-manifold positions
- [ ] Variant B: mask the k most typical positions
- [ ] Control: uniform random mask (current behaviour), same k
- [ ] GRAVY only, 3 alphas, 20 starts per direction
- [ ] Report divergence, %degenerate and pTM **at matched edit budget**

**Decision rule (fixed in advance):**
- If either variant beats random at the same budget → extend.
- If neither beats it → discard, and report that alongside Huang's relatedness result.

## Step 3B — the GLP decides WHEN to stop

Does not change the algorithm: adds a per-sequence stopping criterion.

- [ ] Monitor the GLP diffusion loss round by round, per sequence
- [ ] Define the stopping criterion (threshold, or change of slope)
- [ ] Record each sequence's stopping round and compute the mean
- [ ] **Indispensable control:** stop at a random round, with the same mean
- [ ] Control: fixed 30 rounds (current behaviour)
- [ ] GRAVY only, 3 alphas, 20 starts per direction
- [ ] Report divergence, %degenerate and pTM for all three arms

**Decision rule:**
- If adaptive does not beat random-at-the-same-mean-round → the GLP signal adds nothing,
  there were merely spare rounds. Say it that way.
- If it wins → the GLP knows when a sequence is breaking. Extend to all three properties.

---

## Step 4 — in-sampler guidance

Instead of editing then repairing, modify the velocity at each Euler step:

    z <- z - Delta * [ u_theta(z, t) + eta * g(z, t) ]

The rest of SDEdit is unchanged. Hypothesis: spreading the push along the trajectory
costs less off-manifoldness than one hard push followed by a repair.

**Design decisions, before implementing:**
- [ ] Starting point: keep t0 = 0.7. (Starting from pure noise is a different
      experiment — that is generating from scratch, not steering an existing protein.)
- [ ] **Redefine the control:** eta=0 is NO LONGER the identity, because SDEdit still
      runs. Decide which arm is the control *before* launching — this is exactly where
      the Leu/Val drift appeared last time (§14.5, finding 1).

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
