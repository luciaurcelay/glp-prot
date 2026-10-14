# Data, pool and label filters for conditional flow matching (UniSteer replication)

What the per-residue `(activation, concept labels)` training set is, where every filter is
applied and what each one costs. Written from the built artefacts, not from the scripts'
intent — every number below is read off `summary.json`, `metadata.json` or
`concepts.tsv` under the pool directory.

**Pool root:** `$GLP_DATA_ROOT/swissprot/pool/` (245 GB, built 2026-10-01/02)
**Builders:** `scripts/build_swissprot_pool.py` → `scripts/extract_swissprot_pool_activations.py`
→ `scripts/build_pool_concepts.py`; loaded by `glp_plm/data/concept_dataset.py`.

---

## 1. Source

| | |
|---|---|
| Annotated Swiss-Prot TSV | `(reviewed:true)`, the 26 `_ANNOT_FIELDS`, **575,748 rows**, downloaded 2026-09-29 |
| Extra feature fields | `swissprot_full_extra_ft.tsv.gz`, 19 further feature columns, joined on `Entry` |
| Eval set held out | `swissprot_annotated_eval_20000.tsv`, **20,000 proteins** |

The pool build keeps the *same columns* as the source TSV, so InterPLM's
`extract_annotations` parses the output unchanged. That is deliberate: the label parser is
InterPLM's, not ours, and the pool is an input to it rather than a reformatting of it.

## 2. Pool filters — three, in this order

| # | filter | dropped | why |
|---|---|---|---|
| 1 | length > 1022 | 18,483 | ESM-2's context is 1024 tokens including cls/eos. InterPLM's embedder truncates a longer protein but then slices `1:len+1`, so rows would silently **misalign with residues** — this is a correctness filter for row addressing, not a convenience cut. |
| 2 | accession in the eval TSV | 20,000 | CLAUDE.md's hard rule: never train on eval proteins. Leaves 537,265 candidates. |
| 3 | MMseqs2 hit to any eval protein at ≥30% identity and ≥80% bidirectional coverage (e-value 1e-3, `cov_mode 0`) | **157,266** | Exact-accession exclusion alone leaves close homologs — orthologs and paralogs — on both sides of the split. |

**Filter 3 is the one that matters and it is not a formality: it removed 29.3% of
everything that had already survived accession exclusion.** Nearly a third of the
"disjoint" candidate set was a close homolog of an eval protein. Any version of this
dataset built with only filter 2 is contaminated at that rate.

**Result: 379,999 proteins (66.0% of the source) / 136,094,172 residues.**

Artefacts for auditing the homology step: `eval.fasta`, `candidates.fasta`,
`eval_hits.m8`, `summary.json`.

## 3. Activations

One forward pass per protein serves every layer.

| | |
|---|---|
| Model | `facebook/esm2_t6_8M_UR50D` (the canonical repo, never the `nv_esm` repackaging) |
| Layers stored | **2, 4, 6** — each a full `ActivationStore` directory |
| Shape per layer | fp16 memmap, `(136,094,172 , 320)` |
| Row addressing | `index.tsv` → `(accession, offset, length)` |

Two properties of the layout that matter when writing a loader:

- **Rows are contiguous per protein** (`offset`, `offset+length`), so a dataloader that
  does not shuffle produces batches drawn from one or two proteins.
- **Rows are stored length-sorted, so offsets are NOT monotonic in `index.tsv` order.**
  Label row `r` is defined by `index.tsv` offsets, **not** by `pool.tsv.gz` row order;
  joining on the TSV order silently mislabels everything.

Hook parity is enforced, not assumed: extraction goes through InterPLM's
`extract_embeddings_multiple_layers` (the same call `ActivationExtractor` wraps), and the
job ends by re-embedding a few proteins one at a time with `ActivationExtractor` and
comparing.

## 4. Label parsing

36 feature families (`glp_plm/data/aa_concepts.py:FAMILIES`): **20 categorical** (one
column per subtype plus an `_any` union), **15 binary** (presence only) and **1 paired**
(disulfide bonds).

- **Positions**, following InterPLM's rules exactly: `start..end` ranges with `<`/`>`
  stripped, single positions as-is, and any entry whose location contains `:` or `?`
  dropped.
- **Subtype** = the first `;`-separated token of `/note=`.
- **Stored value = the 1-based instance index**, per column, counted across the whole
  pool — InterPLM's convention, where `res.max(axis=0)` is the number of occurrences of a
  concept and `np.count_nonzero` the number of positive residues. The values are not
  booleans; code that treats them as counts-per-residue is wrong.
- **No threshold at build time.** Every subtype that occurs is kept: **21,431 columns**,
  246,365,391 nonzeros. Which of them become label channels is a *load-time* decision
  (§5), so changing the filter never needs a re-run of the 245 GB build.

### Four deviations from InterPLM, recorded in `concepts/metadata.json`

1. **Binding site subtypes are read from `/ligand=`, not `/note=`.** InterPLM hard-codes
   `/note=`, which leaves all 97 of its `Binding site_*` columns **empty**. This is the
   reason `Binding site_ATP` (101,147 instances) exists here at all, and it is a fix, not
   a divergence of taste.
2. `_any` counts entries whose subtype did not parse (Active site: 31% of them).
3. Signal peptide is treated as binary, not categorical — only 1.7% of entries carry a
   note.
4. Cofactor is dropped: `cc_cofactor` is a positionless comment, not a residue feature.

## 5. Load-time selection — the filters that define the trainable label set

`ConceptSelection` (`glp_plm/data/concept_dataset.py`), applied in this order: drop by
kind (`_any`, provenance) → restrict families → merge ordinal series → threshold on the
**merged** instance count → drop `exclude`.

| knob | default | what it does |
|---|---|---|
| `min_instances` | 100 | InterPLM's `min_required_instances` criterion for "is a concept". Thresholds instances, not residues. |
| `merge_ordinals` | `True` | `Repeat_WD 3` + `Repeat_WD 4` + … → `Repeat_WD`. A base counts as an ordinal series only if it has ordinal 1 **and** at least two ordinals, so a lone `Foo 7` is left alone. Merging sums instances, which is exact because each UniProt entry lands in exactly one column. |
| `include_any` | `False` | the `_any` unions are excluded by default |
| `include_provenance` | `False` | excludes the 9 provenance families |

**The provenance exclusion** covers `Chain`, `Natural variant`, `Mutagenesis`,
`Alternative sequence`, `Sequence conflict`, `Sequence uncertainty`, `Non-adjacent
residues`, `Non-terminal residue`, `Non-standard residue`. These record *what was studied
or mis-sequenced*, not protein biology. They are kept in the store as presence-only, so
they remain available as **controls** — a conditioning signal that works as well on
`Mutagenesis` as on `Binding site_ATP` is not reading biology.

They are presence-only rather than subtyped because their `/note=` is near-unique per
entry: enumerating subtypes would add roughly 360k single-instance columns that cannot be
trained or evaluated on. Measured subtype counts: Chain 132,891, Natural variant 90,615,
Mutagenesis 89,308, Alternative sequence 24,786, Sequence conflict 22,475.

### The standard selection, `concepts/selected_min100/`

**879 concepts** (4.10% of the 21,431 stored columns), uint8, 49,640,316 nonzeros over
136,094,172 residues.

Largest channels (`concepts.tsv`, instances / positive residues):

| concept | family | instances | residues |
|---|---|---|---|
| Helix | Helix | 272,123 | 2,400,487 |
| Transmembrane_Helical | Transmembrane | 263,378 | 5,566,088 |
| Beta strand | Beta strand | 238,916 | 1,383,750 |
| Disulfide bond | Disulfide bond | 137,784 | 137,080 |
| Region_Disordered | Region | 126,749 | 6,530,877 |
| Binding site_ATP | Binding site | 101,147 | 360,662 |
| Binding site_Zn(2+) | Binding site | 81,685 | 80,205 |
| Glycosylation_N-linked (GlcNAc…) asparagine | Glycosylation | 72,472 | 72,472 |

## 6. What this implies for a conditional trainer

**Label density is 0.0415%** — 49.6M nonzeros in a 136.1M × 879 matrix, i.e. **0.365
labels per residue** on average. Under uniform shuffled sampling, most batches contain
**no positive at all** for any given channel. Uniform sampling is statistically correct
but will need stratified sampling or loss weighting to be trainable; `balanced_indices`
in `glp_plm/eval/probing_1d.py` is the existing precedent in this repo.

**Shuffle residues, split by protein.** `protein_split` splits on an md5 hash of
`(seed, accession)`, so the split is stable across runs and independent of row order —
adding proteins never reshuffles it. A split taken over shuffled *residues* instead would
put residues of the same protein on both sides, and since protein-level annotations are
identical on every residue of that protein, validation becomes close to a copy of
training.

**Shuffling loses no sequential information**, because the stored activation is the
residual stream after an attention block: position *i* has already attended over the whole
sequence. What a per-residue model cannot represent is the *joint* distribution across
positions — and that limit is measured, not argued: the order-specific share of the
instability-steering effect is 6%, 95% CI [−2%, 13%] (`scripts/analyze_instability_mechanism.py`,
CLAUDE.md finding 6). Order-level claims need a model over sequences of activations, in
which case the unit to shuffle is the protein and residues keep their order.

**The split the UniSteer plan is actually blocked on** is not this one. Per the 2026-09-29
session, the annotated proteins used for probing are all on the eval side; this pool is the
eval-disjoint training side built for exactly that reason, and its 379,999 proteins are
what a conditional model may train on. Nothing in §5's filters can manufacture a training
split out of eval proteins.
