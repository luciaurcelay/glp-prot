#!/usr/bin/env python
"""Does a meta-neuron LOCALIZE a Swiss-Prot concept? Measured, no LLM.

This is the measurement half of the autointerp port; `autointerp_max_examples.py` is the
illustration half (Luo et al. Table 5). Nothing here calls a model to describe anything:
the numbers come from the per-residue annotations we already have, and an LLM would only
write labels afterwards, for units that pass.

WHAT IT ANSWERS, in three tiers that must not be conflated:

  1. CONFIRMATION (winners). 1-D probing says "the best of N meta-neurons separates
     concept C with test AUC 0.94", pooled over the corpus. It does not say the unit fires
     *on the residues of C*: a unit that fires over a whole protein which merely CONTAINS a
     DHHC domain scores the same. For each probed concept we take the unit that won it (by
     val AUC -- the probing join) and ask whether it ranks that concept's annotated
     residues above the rest. The concept is given, so nothing is selected here.
  2. COVERAGE (a seeded random sample of the bank, as in Luo et al.'s 1000 judged
     neurons). No concept is assigned, so the best-scoring concept is searched for. Note
     the vocabulary is the split's KEPT concepts (224 here), of which only ~110 were ever
     probed -- so this tier already asks "are there meta-neurons aligned with concepts we
     never probed?", which is not confirmation. `--all-columns` widens it to every parsed
     column (364), including the ones dropped for rarity.
  3. DISCOVERY of anything outside the vocabulary is NOT measurable this way, by
     construction: a unit encoding something no column annotates scores as noise. That
     tier needs the LLM, and it is not in this script.

THE MEASURE. Rank residues by the unit's activation and ask whether a concept's annotated
residues sit at the top:

  AUC = P(annotated residue ranks above a non-annotated one); 0.5 = chance.
  AP  = average precision, which penalizes the same miss harder when positives are rare
        (a 2-residue active site in a 400-residue protein makes AUC look optimistic).

Both read the WHOLE ranking, so there is no top-k and no activation threshold to pick, and
both are invariant to monotone per-protein rescaling -- Luo et al.'s "divide by the
protein's max" is already absorbed. Their 0.4 (table) and 0.7 (prompt) cuts are
presentation and live in `autointerp_max_examples.py`.

THREE AGGREGATIONS, because "the ranking" can mean three different things:

  global          every residue of every protein in the corpus, pooled. NOTHING is
                  selected. For a winner this is directly comparable to its probing AUC
                  (same quantity, one timestep, one draw), so it doubles as a cross-check.
  random_proteins mean within-protein AUC over up to `--n-random-proteins` proteins drawn
                  at random from those CONTAINING the concept. Unbiased localization: it
                  does not look at the activation to choose the proteins.
  top_proteins    mean within-protein AUC over the `--top-proteins` proteins the unit
                  activates most (Luo et al. pool 20, display 3). This one IS selected on
                  activation; it answers "inside the proteins it likes", nothing more.

The best concept is searched on `global` only, so the per-protein numbers are never used
to pick what they then report.

THE NULL, the one statistical trap. For a winner the concept is given and AUC's null is
exactly 0.5. For a random unit the statistic is a MAX over hundreds of concepts, which is
inflated by construction -- an arbitrary unit always "finds" something. So the best-concept
search is repeated on `--n-perm` permutations of the ranking (which preserves concept
prevalence and corpus composition and destroys only the alignment) and reported as a z
against that null. NEVER compare a best-concept AUC to 0.5.

TIMESTEP. A meta-neuron includes the time factor, so the same index at another `u` is a
different function. Winners are read at the `u` that won them AND at `--u-random` (0.9,
Luo et al.'s global choice), because random units have no "own" u and a winners-vs-random
gap read at different `u` would confound unit with timestep. Compare at the matched pass;
quote own-u separately.

DRAWS. Activations are stochastic. Luo et al. use one seeded draw, which is the default.

Usage (needs a GPU):
    python scripts/autointerp_localization.py \
      --config configs/esm650m_100m_4096_d24.yaml \
      --eval-dir $GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed \
      --probing  $GLP_RUNS_ROOT/esm650m_100m_4096_d24/metrics/probing_partial_frozen110.jsonl \
      --n-random 1000 --out docs/autointerp/650m_localization
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402

import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data import swissprot_labels as sl  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.eval.meta_neurons import meta_neuron_bank  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402

from autointerp_max_examples import META_COLS, best_glp_units  # noqa: E402


# ---------------------------------------------------------------------------------
#  ranking metrics
# ---------------------------------------------------------------------------------
def rank_metrics(v: np.ndarray, labels: np.ndarray,
                 want_ap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per-concept (AUC, AP) of the residue ranking induced by `v` against `labels`.

    v: (L,) activations of one unit. labels: (L, C) 0/1 per-residue annotations. Returns
    two (C,) arrays, NaN where the concept is absent or covers every residue (AUC needs
    both classes). Vectorized over concepts: AUC from the rank-sum identity (one matvec),
    AP from a cumulative sum over the descending order.

    TIES ARE MID-RANKED, and that is not cosmetic. Activations are stored fp16, so exact
    ties are common; breaking them by index (what `argsort` does) leaks a residue's
    POSITION in the sequence into its rank, and the permutation null then comes out at
    0.384 instead of 0.5 for a concept sitting in the protein's first half. Caught by the
    null check in tests/test_autointerp_localization.py -- do not replace `rankdata`.
    """
    from scipy.stats import rankdata

    L = v.shape[0]
    npos = labels.sum(axis=0).astype(np.float64)
    ok = (npos > 0) & (npos < L)

    ranks = rankdata(v, method="average")
    pos_rank_sum = ranks @ labels
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (pos_rank_sum - npos * (npos + 1.0) / 2.0) / (npos * (L - npos))
        if want_ap:
            # AP is needed only on real rankings, never on the permutation null, and it is
            # the expensive half (an (L, C) cumsum against one matvec).
            order = np.argsort(v, kind="stable")[::-1]
            ys = labels[order].astype(np.float64)
            cum = np.cumsum(ys, axis=0)
            prec = cum / np.arange(1, L + 1, dtype=np.float64)[:, None]
            ap = (prec * ys).sum(axis=0) / npos
        else:
            ap = np.full_like(auc, np.nan)
    auc[~ok] = np.nan
    ap[~ok] = np.nan
    return auc, ap


def mid_ranks_torch(v: torch.Tensor) -> torch.Tensor:
    """Tie-corrected (average) ranks of `v`, on whatever device it lives on.

    The GPU analogue of `scipy.stats.rankdata(method="average")` -- same reason: fp16
    activations tie, and ordinal ranks would leak residue position into the AUC.
    """
    n = v.numel()
    sorted_v, idx = torch.sort(v)
    _, inv, counts = torch.unique_consecutive(sorted_v, return_inverse=True,
                                              return_counts=True)
    ends = counts.cumsum(0)                       # 1-indexed last position per tie group
    starts = ends - counts + 1
    mid = (starts + ends).to(torch.float64) / 2.0
    ranks = torch.empty(n, dtype=torch.float64, device=v.device)
    ranks[idx] = mid[inv]
    return ranks


def global_auc_torch(v: torch.Tensor, labels_t: torch.Tensor, npos: torch.Tensor,
                     n_perm: int, gen: torch.Generator,
                     null_kind: str = "residue") -> tuple[np.ndarray, np.ndarray]:
    """Corpus-wide AUC per concept for one unit, plus the permuted null PER CONCEPT.

    The null is returned per concept, not already maxed, because the max has to be taken
    over the same column subset as the statistic it prices: a best-of-204 is a smaller
    maximum than a best-of-224, so reusing one null for both would misprice one of them.

    null_kind: "residue" shuffles the ranking over all N residues. That destroys the
    within-protein clustering real labels have, so for a concept on ~5 proteins it is
    ANTI-CONSERVATIVE: any unit whose activation varies by protein beats it (2026-11-20,
    autointerp_plan.md §9). "circular" rolls the ranking by a random offset instead, which
    keeps the autocorrelation and the protein blocks and only breaks their alignment with
    the labels. "residue" stays the default so earlier runs reproduce.

    labels_t: (N, C) float32 on the same device. Pooling every residue of every protein is
    the aggregation with no selection in it, which is why the best-concept SEARCH runs
    here and the per-protein aggregations only report the concept this picked.
    """
    N = v.numel()
    ranks = mid_ranks_torch(v)
    denom = npos * (N - npos)
    corr = npos * (npos + 1.0) / 2.0

    auc = ((ranks.float() @ labels_t).double() - corr) / denom
    nulls = []
    for _ in range(n_perm):
        if null_kind == "circular":
            # keep the offset away from 0 and N so the roll moves blocks across proteins
            off = int(torch.randint(N // 20, N - N // 20, (1,), generator=gen,
                                    device=v.device))
            r = torch.roll(ranks, off)
        elif null_kind == "residue":
            r = ranks[torch.randperm(N, generator=gen, device=v.device)]
        else:
            raise ValueError(f"null_kind {null_kind!r}")
        a = ((r.float() @ labels_t).double() - corr) / denom
        nulls.append(a.cpu().numpy())
    return auc.cpu().numpy(), (np.stack(nulls) if nulls
                               else np.zeros((0, auc.numel())))


# ---------------------------------------------------------------------------------
#  corpus
# ---------------------------------------------------------------------------------
def load_labels(processed: Path, split: str, n_shards: int, all_columns: bool,
                n_res_cap: int | None):
    """(labels (n_aa, C) uint8, concept_names) -- the split's kept concepts, or all.

    `load_split` restricts to `indices_of_concepts_to_keep`; `--all-columns` keeps every
    parsed column instead (the dropped ones went for rarity, not irrelevance), which is
    what widens tier 2 beyond the probed vocabulary.
    """
    from scipy import sparse

    meta = json.loads((processed / split / "metadata.json").read_text())
    shard_ids = list(meta["shard_source"])[:n_shards] if n_shards else list(meta["shard_source"])
    if all_columns:
        names = (processed / "uniprotkb_aa_concepts_columns.txt").read_text().splitlines()
        kept = None
    else:
        names = (processed / split / "aa_concepts_columns.txt").read_text().splitlines()
        kept = meta["indices_of_concepts_to_keep"]
    blocks = []
    for i in shard_ids:
        y = sparse.load_npz(processed / f"shard_{i}" / "aa_concepts.npz")
        blocks.append((y if kept is None else y[:, kept]).toarray())
        if n_res_cap and sum(b.shape[0] for b in blocks) >= n_res_cap:
            break
    labels = np.concatenate(blocks, axis=0)
    labels = (labels > 0).astype(np.uint8)
    if kept is not None and len(names) != labels.shape[1]:
        names = [names[k] for k in kept] if len(names) > labels.shape[1] else names
    return labels, names


def unit_bank_pass(model, z0: torch.Tensor, units: np.ndarray, u: float, draws: int,
                   device: str, batch_size: int, seed: int) -> np.ndarray:
    """(n_residues, n_units) fp16 activations of `units` at timestep `u`.

    `meta_neuron_bank` materializes the whole bank per batch and we slice it, so the cost
    is set by the corpus and the batch size, NOT by how many units are asked for -- which
    is why every unit of a given `u` goes in one pass instead of being chunked.
    """
    cols = torch.as_tensor(units, dtype=torch.long)
    acc = np.zeros((z0.shape[0], len(units)), dtype=np.float32)
    for d in range(draws):
        gen = torch.Generator(device=device).manual_seed(seed + d)
        for i in range(0, z0.shape[0], batch_size):
            chunk = z0[i:i + batch_size]
            b = meta_neuron_bank(model, chunk, u, batch_size=batch_size,
                                 device=device, generator=gen)
            acc[i:i + chunk.shape[0]] += b[:, cols].numpy()
        print(f"[loc] u={u} draw {d + 1}/{draws} done", flush=True)
    acc /= draws
    return acc.astype(np.float16)


def sae_unit_bank(sae, acts: torch.Tensor, units: np.ndarray, device: str,
                  batch_size: int) -> np.ndarray:
    """(n_residues, n_units) fp16 InterPLM SAE activations of `units` on RAW activations.

    The same encoding the probing used (`glp_plm.eval.baselines.sae_bank`):
    `encode_feat_subset` applies the SAE's own input normalization, and
    `normalize_features=True` divides by the released per-feature max. Only the asked
    columns are encoded, so the cost does not scale with the 10,240-feature dictionary.
    """
    feats = [int(x) for x in units]
    out = np.zeros((acts.shape[0], len(feats)), dtype=np.float16)
    with torch.no_grad():
        for i in range(0, acts.shape[0], batch_size):
            chunk = acts[i:i + batch_size].float().to(device)
            out[i:i + chunk.shape[0]] = sae.encode_feat_subset(
                chunk, feats, normalize_features=True).cpu().numpy()
    print(f"[loc] sae pass: {len(feats)} features done", flush=True)
    return out


def best_sae_units(probing_jsonl: Path, u_label: float) -> pd.DataFrame:
    """The SAE feature that won each concept, selected on val_auc like the GLP winners.

    SAE features have no timestep; `u` is set to the run's `u_random` only so the single
    pass below treats every unit alike. It is a label, not a parameter of the SAE.
    """
    rows = [json.loads(l) for l in probing_jsonl.read_text().splitlines() if l.strip()]
    best: dict[str, dict] = {}
    for r in rows:
        if r["method"] != "sae":
            continue
        if r["concept"] not in best or r["val_auc"] > best[r["concept"]]["val_auc"]:
            best[r["concept"]] = r
    if not best:
        sys.exit(f"no method=sae rows in {probing_jsonl}")
    df = pd.DataFrame(best.values())
    df["u"] = float(u_label)
    return df[["concept", "feature_index", "u", "val_auc", "test_auc"]]


def per_protein_auc(v: np.ndarray, labels_col: np.ndarray, spans: pd.DataFrame,
                    rows: np.ndarray) -> tuple[float, float, int]:
    """Mean (AUC, AP) of one concept over the given protein rows, and how many were usable.

    A protein is skipped when the concept is absent from it or covers all of it -- so the
    count returned is the real n behind the mean, not the number asked for.
    """
    aucs, aps = [], []
    for pi in rows:
        s, e = int(spans.start.iloc[pi]), int(spans.end.iloc[pi])
        a, p = rank_metrics(v[s:e].astype(np.float32), labels_col[s:e, None])
        if not np.isnan(a[0]):
            aucs.append(float(a[0])); aps.append(float(p[0]))
    if not aucs:
        return float("nan"), float("nan"), 0
    return float(np.mean(aucs)), float(np.mean(aps)), len(aucs)


def top_protein_accessions(v: np.ndarray, spans: pd.DataFrame, meta: pd.DataFrame,
                           k: int) -> list[dict]:
    """The unit's k highest proteins by max activation, contiguous ranks 1..k.

    For the family-diversity diagnostic: the bundle's bands are not contiguous (shown,
    then held-out, then extra), so they cannot say how many families a unit's top 1%
    spans. Accession and max only; annotations are joined offline.
    """
    starts = spans.start.to_numpy(); ends = spans.end.to_numpy()
    pmax = np.array([v[s:e].max() for s, e in zip(starts, ends)])
    order = np.argsort(-pmax)[:k]
    return [{"accession": str(meta["Entry"].iloc[pi]), "max_activation": float(pmax[pi])}
            for pi in order]


# ---------------------------------------------------------------------------------
#  the explainer bundle: what an LLM needs, assembled by the pass that has the GPU
# ---------------------------------------------------------------------------------
BANDS = (("top", 0.0), ("high", 0.01), ("mid", 0.10), ("low", 0.50), ("inactive", 0.90))


def bundle_unit(v: np.ndarray, spans: pd.DataFrame, labels: np.ndarray,
                concept_names: list[str], meta: pd.DataFrame, meta_cols: list[str],
                per_band: int, window: int, mark_frac: float,
                props: pd.DataFrame | None,
                heldout_per_band: int = 0,
                extra_per_band: int = 0,
                extra_bands: tuple[str, ...] = ("top", "high")) -> tuple[list[dict], list[dict]]:
    """Proteins at several activation levels, with marked residues and annotations.

    LEVELS, not just the top, because that is InterPLM's load-bearing design choice
    (`InterPLM/interplm/dashboard/help_notes.py:16`: proteins "that activate the feature
    at different levels"). Given only top-activating proteins an explainer writes "fires
    on X" and a simulator has no gradation left to predict, so the correlation it scores
    would be vacuous.

    Returns (shown, heldout). `heldout` is Stage C's target set and the explainer never
    sees it: `heldout_per_band` further proteins are taken from each band, disjoint from
    the shown ones by the same `seen` set. Without it Stage C has nothing to score --
    the simulator would be asked to predict activations on the very proteins whose
    activations were printed in the prompt that produced the description, which measures
    recall of the prompt, not describability.

    Heldout rows carry the TRUTH (`window_activations_normalized`,
    `max_activation_normalized`) because the scorer needs it, and deliberately omit
    `marked_positions_1idx` / `concepts_at_marked_residues`: `simulator_prompt` reads
    neither, so omitting them means a future edit there cannot leak the answer even by
    accident. `tests/test_autointerp_explain.py::test_simulator_prompt_hides_activations`
    is the standing guard.

    Each heldout row is tagged `split`: `select` chooses among candidate descriptions
    (Banerjee et al.'s design, only when --n-candidates > 1) and `report` is what gets
    reported. The two never mix, because selection otherwise hides inside the number.

    MARKING IS NORMALIZED BY THE UNIT'S CORPUS MAXIMUM, not by each protein's own max.
    Luo et al. divide by the document max, which is right when every document shown is a
    top one; here the low bands exist on purpose, and per-protein normalization would
    stamp confident marks onto a protein that barely activates at all. Recorded as
    `marking` in the bundle so the deviation is visible where the prompts are built.

    EXTRA SHOWN PROTEINS (`extra_per_band`, only in `extra_bands`) are drawn in a THIRD
    pass, after the held-out one, so the held-out set -- Stage C's target -- is
    byte-identical to the bundle without them and a variant that shows the explainer
    more examples is scored on exactly the baseline's proteins. They are tagged
    `extra: True`. Built for units whose top proteins fall into several families: with
    2 per band the explainer can see only one of them (the RING/kinase unit 57394).
    """
    starts = spans.start.to_numpy(); ends = spans.end.to_numpy()
    pmax = np.array([v[s:e].max() for s, e in zip(starts, ends)])
    order = np.argsort(-pmax)
    scale = float(np.abs(pmax[order[0]])) or 1.0
    out, heldout, seen = [], [], set()
    # TWO PASSES OVER THE BANDS, shown first, and this ordering is load-bearing: `seen`
    # is shared across bands, so interleaving would let the `top` band's held-out picks
    # consume the proteins the `high` band would otherwise SHOW. The shown set would then
    # depend on heldout_per_band -- i.e. turning Stage C on would silently change Stage
    # B's prompts and invalidate every description already written. Caught by
    # test_heldout_proteins_are_disjoint_and_stripped, which pins shown == shown at
    # heldout_per_band 0 and 4.
    for want_heldout, n_want, is_extra in ((False, per_band, False),
                                           (True, heldout_per_band, False),
                                           (False, extra_per_band, True)):
        if n_want <= 0:
            continue
        for band, frac in BANDS:
            if is_extra and band not in extra_bands:
                continue
            at = int(frac * (len(order) - 1))
            # walk forward past proteins an earlier band already took: with a small
            # corpus the band offsets collide (0.01 * 14 == 0), and the same protein
            # showing up as both `top` and `high` would tell the explainer the levels
            # are meaningless. A corpus too small for the LAST band simply yields fewer
            # proteins there; it never duplicates.
            picked = 0
            for pi in order[at:]:
                if picked >= n_want:
                    break
                if int(pi) in seen:
                    continue
                seen.add(int(pi))
                is_heldout = want_heldout
                # alternate, so neither subset is systematically the higher-activating
                # one within its band
                ho_split = "select" if picked % 2 == 0 else "report"
                picked += 1
                s, e = int(starts[pi]), int(ends[pi])
                seq = str(spans.sequence.iloc[pi])
                loc = v[s:e].astype(np.float32)
                norm = loc / scale
                peak = int(np.argmax(loc))
                half = window // 2
                w0, w1 = max(0, peak - half), min(len(seq), peak + half + 1)
                marked = np.flatnonzero(norm[w0:w1] >= mark_frac) + w0
                at_marked: dict[str, int] = {}
                if len(marked):
                    hits = labels[s + marked].sum(axis=0)
                    at_marked = {concept_names[c]: int(hits[c])
                                 for c in np.flatnonzero(hits)}
                row = {
                    "accession": str(meta["Entry"].iloc[pi]), "band": band,
                    "protein_rank_by_activation": int(np.where(order == pi)[0][0]) + 1,
                    "max_activation": float(loc[peak]),
                    "max_activation_normalized": float(norm[peak]),
                    "peak_position_1idx": peak + 1,
                    "window_start_1idx": w0 + 1,
                    "window_sequence": seq[w0:w1],
                    "window_activations_normalized": [round(float(x), 3) for x in norm[w0:w1]],
                    "marked_positions_1idx": [int(p) + 1 for p in marked],
                    "concepts_at_marked_residues": at_marked,
                    "protein_annotations": {c: (None if c not in meta.columns
                                                or pd.isna(meta[c].iloc[pi])
                                                else str(meta[c].iloc[pi]))
                                            for c in meta_cols},
                }
                if is_heldout:
                    # Drop what only the explainer needs. The truth stays (the scorer reads
                    # it); the marks and the concepts covering them go, so no future edit to
                    # `simulator_prompt` can print the answer by accident.
                    for k in ("marked_positions_1idx", "concepts_at_marked_residues"):
                        row.pop(k)
                    row["split"] = ho_split
                if is_extra:
                    row["extra"] = True
                if props is not None:
                    acc = row["accession"]
                    if acc in props.index:
                        row["properties"] = {k: float(x) for k, x in
                                             props.loc[acc].items() if np.isfinite(x)}
                (heldout if is_heldout else out).append(row)
    return out, heldout


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--config", required=True)
    ap_.add_argument("--eval-dir", required=True)
    ap_.add_argument("--probing", required=True)
    ap_.add_argument("--ckpt", default=None)
    ap_.add_argument("--scaler", default=None)
    ap_.add_argument("--split", default="test", choices=["valid", "test"])
    ap_.add_argument("--n-shards", type=int, default=1)
    ap_.add_argument("--all-columns", action="store_true",
                     help="score against every parsed concept column, not just the "
                          "split's kept ones (widens tier 2)")
    ap_.add_argument("--n-random", type=int, default=1000,
                     help="random units, as in Luo et al.'s 1000-neuron judged sample")
    ap_.add_argument("--u-random", type=float, default=0.9,
                     help="timestep for the random sample and the matched winner pass")
    ap_.add_argument("--top-proteins", type=int, default=20,
                     help="activation-selected proteins for the top_proteins aggregation")
    ap_.add_argument("--n-random-proteins", type=int, default=50,
                     help="proteins drawn at random from those containing the concept")
    ap_.add_argument("--n-perm", type=int, default=10,
                     help="permutations of the ranking for the best-concept null")
    ap_.add_argument("--null-kind", choices=["residue", "circular"], default="residue",
                     help="residue: shuffle residues (anti-conservative for few-protein "
                          "concepts); circular: random roll, keeps protein structure")
    ap_.add_argument("--draws", type=int, default=1, help="Luo et al. use one seeded draw")
    ap_.add_argument("--batch-size", type=int, default=1024)
    ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--max-units", type=int, default=0, help="smoke knob: cap winners")
    ap_.add_argument("--max-residues", type=int, default=0, help="smoke knob: cap corpus")
    ap_.add_argument("--bundle", action="store_true",
                     help="also write explainer_bundle.json: per unit, proteins at "
                          "several activation levels with marked residues and the "
                          "annotations covering them (input for autointerp_explain.py)")
    ap_.add_argument("--bundle-only", action="store_true",
                     help="write explainer_bundle.json and nothing else: skip the "
                          "own-u passes and every per-unit score. Bundle rows are "
                          "byte-identical to a full run's (they read only the u_random "
                          "bank). For the login node, whose 300 s CPU cap the scoring "
                          "exceeds; implies --bundle")
    ap_.add_argument("--bundle-per-band", type=int, default=2)
    ap_.add_argument("--bundle-heldout-per-band", type=int, default=4,
                     help="further proteins per band, written to heldout_proteins and "
                          "NEVER shown to the explainer: Stage C's target set. 4 gives "
                          "20 per unit, half tagged `select` (choosing among candidate "
                          "descriptions) and half `report`. 0 reproduces the pre-Stage-C "
                          "bundle. Costs no extra GPU -- the activations are already in "
                          "hand when this runs.")
    ap_.add_argument("--bundle-extra-per-band", type=int, default=0,
                     help="further SHOWN proteins in the top and high bands, drawn after "
                          "the held-out ones so the held-out set is unchanged (see "
                          "bundle_unit). 0 reproduces the earlier bundles")
    ap_.add_argument("--bundle-dump-top", type=int, default=0,
                     help="also record each unit's top-K proteins by max activation "
                          "(contiguous ranks) under top_proteins_dump, for the "
                          "family-diversity diagnostic. 0 = off")
    ap_.add_argument("--bundle-window", type=int, default=121)
    ap_.add_argument("--bundle-mark-frac", type=float, default=0.7,
                     help="mark residues at >= this fraction of the unit's CORPUS max "
                          "(Luo et al. use 0.7 of the document max; see bundle_unit)")
    ap_.add_argument("--arm", choices=["glp", "sae"], default="glp",
                     help="whose units to localize/bundle: GLP meta-neurons, or InterPLM's "
                          "SAE features at the same layer (Stage D's other arm). Everything "
                          "downstream of the activation bank is identical")
    ap_.add_argument("--out", required=True)
    args = ap_.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processed = Path(args.eval_dir)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # ---- corpus -------------------------------------------------------------------
    acts, _, _ = sl.load_split(processed, args.split, cfg.data.layer,
                               n_shards=args.n_shards, binarize=True)
    labels, concept_names = load_labels(processed, args.split, args.n_shards,
                                        args.all_columns,
                                        args.max_residues or None)
    spans = sl.protein_spans(processed, args.split, args.n_shards)
    n_res = int(spans["end"].iloc[-1])
    if args.max_residues:
        spans = spans[spans["end"] <= args.max_residues].reset_index(drop=True)
        n_res = int(spans["end"].iloc[-1])
    acts = acts[:n_res]; labels = labels[:n_res]
    assert labels.shape[1] == len(concept_names), \
        f"{labels.shape[1]} label columns vs {len(concept_names)} names"
    print(f"[loc] corpus: {len(spans)} proteins, {n_res} residues, "
          f"{labels.shape[1]} concepts ({'all parsed' if args.all_columns else 'kept'})",
          flush=True)

    # Which proteins contain each concept -- needed for the unbiased random-protein
    # aggregation, and computed once for every concept.
    starts = spans.start.to_numpy(); ends = spans.end.to_numpy()
    contains = np.zeros((len(spans), labels.shape[1]), dtype=bool)
    for pi, (s, e) in enumerate(zip(starts, ends)):
        contains[pi] = labels[s:e].any(axis=0)
    print(f"[loc] concept presence: median {int(np.median(contains.sum(0)))} proteins "
          f"per concept", flush=True)

    # Swiss-Prot metadata in the SAME order protein_spans builds (shard, then tsv row),
    # so a positional join to `spans` is the alignment contract, not a guess -- the same
    # one autointerp_max_examples.py asserts.
    prot_meta = pd.concat(
        [pd.read_csv(processed / f"shard_{i}" / "protein_data.tsv", sep="\t")
         for i in sl.split_shards(processed, args.split, args.n_shards)],
        ignore_index=True).iloc[:len(spans)].reset_index(drop=True)
    assert len(prot_meta) == len(spans), \
        f"metadata/spans mismatch: {len(prot_meta)} vs {len(spans)}"
    props = None
    args.bundle = args.bundle or args.bundle_only
    if args.bundle:
        from glp_plm.eval.continuous_properties import properties_for_proteins
        props = properties_for_proteins(prot_meta["Entry"].astype(str).tolist(),
                                        spans.sequence.astype(str).tolist())
        props = props.set_index(props.columns[0]) if props.index.name is None else props
        print(f"[loc] properties for {len(props)} proteins", flush=True)

    # ---- unit sample: probing winners + a seeded random draw of the bank ----------
    sel = (best_sae_units(Path(args.probing), args.u_random) if args.arm == "sae"
           else best_glp_units(Path(args.probing)))
    if args.max_units:
        sel = sel.sort_values("test_auc", ascending=False).head(args.max_units)
    name_to_col = {c: i for i, c in enumerate(concept_names)}
    missing = sorted(set(sel.concept) - set(name_to_col))
    if missing:
        print(f"[loc] WARNING {len(missing)} probed concepts absent from this "
              f"vocabulary; own-concept scores skipped: {missing[:5]}", flush=True)

    sae = None
    if args.arm == "sae":
        from interplm.sae.inference import load_sae_from_hf
        plm = "esm2-8m" if "8M" in cfg.data.model_name else "esm2-650m"
        sae = load_sae_from_hf(plm, cfg.data.layer).to(device).eval()
        n_units_total = int(sae.dict_size)
    else:
        n_units_total = cfg.model.n_blocks * cfg.model.d_mlp
    rng = np.random.default_rng(args.seed)
    winners = {int(x) for x in sel.feature_index}
    pool = np.setdiff1d(np.arange(n_units_total), np.array(sorted(winners)))
    random_units = np.sort(rng.choice(pool, size=min(args.n_random, len(pool)),
                                      replace=False))
    print(f"[loc] {len(sel)} winners ({len(winners)} unique units), "
          f"{len(random_units)} random units out of {n_units_total}", flush=True)

    # ---- model --------------------------------------------------------------------
    if sae is not None:
        z0 = acts          # the SAE reads RAW activations; never the GLP's standardized ones
    else:
      ckpt_dir = Path(cfg.output_dir) / "checkpoints"
      if os.environ.get("GLP_RUNS_ROOT"):
          ckpt_dir = Path(os.environ["GLP_RUNS_ROOT"]) / Path(cfg.output_dir).name / "checkpoints"
      scaler = Scaler.load(args.scaler or ckpt_dir / "rep_statistics.pt")
      model = GLPDenoiser(cfg.model).to(device).eval()
      model.load_state_dict(torch.load(args.ckpt or ckpt_dir / "glp_final.pt",
                                       map_location=device))
      z0 = scaler.standardize(acts.float())
    del acts

    # `amino_acid_*` columns annotate the identity of the residue itself, so a unit that
    # fires on lysines localizes `amino_acid_K` perfectly without encoding any biological
    # concept at all. They are 20 of this split's 224 columns. Both numbers are reported:
    # `best_*` over every column (what a monosemanticity claim would count) and
    # `bestbio_*` over the 204 that are not composition. Never quote one as the other.
    is_comp = np.array([c.startswith("amino_acid") for c in concept_names])
    print(f"[loc] {int(is_comp.sum())} of {len(concept_names)} columns are "
          f"composition-only (amino_acid_*)", flush=True)

    labels_t = torch.from_numpy(labels.astype(np.float32)).to(device)
    npos_t = labels_t.sum(0).double()
    own_u = {int(r.feature_index): float(r.u) for r in sel.itertuples()}

    # ---- passes: each winner's own u, plus u_random for winners AND random units ---
    passes: dict[float, np.ndarray] = {}
    for u in sorted(sel.u.unique()):
        passes[float(u)] = np.array(
            sorted({int(x) for x in sel[sel.u == u].feature_index}), dtype=np.int64)
    ur = float(args.u_random)
    passes[ur] = np.unique(np.concatenate(
        [np.array(sorted(winners), dtype=np.int64), random_units,
         passes.get(ur, np.array([], dtype=np.int64))]))

    if args.bundle_only:
        passes = {ur: passes[ur]}
    rows: list[dict] = []
    bundles: list[dict] = []
    for u, units in sorted(passes.items()):
        print(f"[loc] pass u={u}: {len(units)} units", flush=True)
        bank = (sae_unit_bank(sae, z0, units, device, args.batch_size)
                if sae is not None else
                unit_bank_pass(model, z0, units, u, args.draws, device,
                               args.batch_size, args.seed))
        matched = abs(u - ur) < 1e-9
        for n, unit in enumerate(units):
            unit = int(unit)
            v_np = bank[:, n]
            v_t = torch.from_numpy(v_np.astype(np.float32)).to(device)
            gen = torch.Generator(device=device).manual_seed(args.seed + unit)
            auc_g, nulls = global_auc_torch(v_t, labels_t, npos_t, args.n_perm, gen,
                                            args.null_kind)
            del v_t
            if np.all(np.isnan(auc_g)):
                continue
            is_winner = unit in winners

            # NO per-unit orientation here, deliberately: `fca1a2b` settled that and
            # settled it against us. Flipping a unit by its tails was OUR convention, not
            # Luo et al.'s, whose released code touches sign in exactly one place --
            # `glp/script_probe.py:73`, abs() on the diff-of-means -- which decides which
            # unit WINS, not how to read one. The ranking stays on the raw value and the
            # inverted case is made VISIBLE instead, by `corpus_percentiles`
            # (p0.1 / median / p99.9) in each bundle entry.
            #
            # Orienting winners by their own probed concept would be worse than the
            # convention already rejected, because that concept is the LABEL: it would let
            # the describability pipeline see the annotation before the explainer does, and
            # asymmetrically, since SAE features are non-negative and have no orientation
            # to gain. Stage D's GLP-vs-SAE comparison is the publishable result and it
            # cannot afford that. Direction belongs in the AUC READING (`*_global_auc_folded`
            # below), which is analysis, never in the activations the pipeline consumes.
            base = {
                "unit_index": unit, "u": u,
                "group": "winner" if is_winner else "random",
                "own_u": own_u.get(unit), "matched_u_pass": bool(matched),
                "block": None if sae is not None else unit // cfg.model.d_mlp,
                "neuron_in_block": unit if sae is not None else unit % cfg.model.d_mlp,
                "arm": args.arm,
            }
            # max over the full vocabulary and over the non-composition columns, each
            # against a null maxed over the SAME columns
            nb_all = (np.nanmax(np.where(np.isnan(nulls), -np.inf, nulls), axis=1)
                      if len(nulls) else np.zeros(0))
            nn = np.where(is_comp[None, :], -np.inf, nulls) if len(nulls) else nulls
            nb_bio = (np.nanmax(np.where(np.isnan(nn), -np.inf, nn), axis=1)
                      if len(nulls) else np.zeros(0))
            base |= {
                "null_best_global_auc_mean": float(np.mean(nb_all)) if len(nb_all) else None,
                "null_best_global_auc_sd": float(np.std(nb_all)) if len(nb_all) else None,
                "null_bestbio_global_auc_mean": float(np.mean(nb_bio)) if len(nb_bio) else None,
                "null_bestbio_global_auc_sd": float(np.std(nb_bio)) if len(nb_bio) else None,
            }

            # the activation-selected protein set, once per unit (not once per concept)
            pmax = np.array([v_np[s:e].max() for s, e in zip(starts, ends)])
            top = np.argsort(-pmax)[:args.top_proteins]

            def report(col: int, prefix: str) -> dict:
                """The three aggregations for one concept, all off the same activations."""
                lab = labels[:, col]
                pres = np.flatnonzero(contains[:, col])
                r = np.random.default_rng(args.seed + unit + col)
                samp = (r.choice(pres, size=min(args.n_random_proteins, len(pres)),
                                 replace=False) if len(pres) else pres)
                a_r, p_r, n_r = per_protein_auc(v_np, lab, spans, samp)
                a_t, p_t, n_t = per_protein_auc(v_np, lab, spans, top)
                return {
                    f"{prefix}_concept": concept_names[col],
                    f"{prefix}_global_auc": float(auc_g[col]),
                    # Direction-agnostic reading of the SAME number, reported beside it and
                    # never substituted for it. Gate 2 compares this pass against a 1-D
                    # probe whose logistic coefficient may be negative, so the probe is
                    # direction-agnostic and a raw ascending rank is not: an inhibitory
                    # unit scores near 0, which is perfect localization read as failure.
                    # On the 2026-11-16 650M pass the raw own-concept AUC had median 0.229
                    # against the probe's 0.971 and correlation +0.012, while this folded
                    # column lands within 0.042 mean absolute, 125/168 inside 0.05 -- i.e.
                    # Gate 2 passes and only the reading was missing. Folding here keeps
                    # that fact in the analysis without flipping any activation.
                    f"{prefix}_global_auc_folded": float(max(auc_g[col], 1.0 - auc_g[col])),
                    f"{prefix}_global_ap": float(average_precision_score(lab, v_np.astype(np.float32))),
                    f"{prefix}_n_proteins_with_concept": int(len(pres)),
                    f"{prefix}_random_proteins_auc": a_r,
                    f"{prefix}_random_proteins_ap": p_r,
                    f"{prefix}_random_proteins_n": n_r,
                    f"{prefix}_top_proteins_auc": a_t,
                    f"{prefix}_top_proteins_ap": p_t,
                    f"{prefix}_top_proteins_n": n_t,
                }

            if args.bundle and matched:
                bundles.append({
                    **{k: base[k] for k in ("unit_index", "u", "group", "own_u",
                                            "block", "neuron_in_block", "arm")},
                    "corpus_percentiles": {
                        "p0_1": float(np.percentile(v_np.astype(np.float32), 0.1)),
                        "median": float(np.median(v_np.astype(np.float32))),
                        "p99_9": float(np.percentile(v_np.astype(np.float32), 99.9))},
                    **dict(zip(("proteins", "heldout_proteins"), bundle_unit(
                        v_np.astype(np.float32), spans, labels, concept_names,
                        prot_meta, META_COLS, args.bundle_per_band,
                        args.bundle_window, args.bundle_mark_frac, props,
                        args.bundle_heldout_per_band,
                        args.bundle_extra_per_band))),
                    **({"top_proteins_dump": top_protein_accessions(
                        v_np.astype(np.float32), spans, prot_meta,
                        args.bundle_dump_top)} if args.bundle_dump_top else {}),
                })

            if args.bundle_only:
                continue
            b = int(np.nanargmax(auc_g))
            auc_bio = np.where(is_comp, np.nan, auc_g)
            row = {**base, **report(b, "best"),
                   "best_is_composition": bool(is_comp[b])}
            if not np.all(np.isnan(auc_bio)):
                bb = int(np.nanargmax(auc_bio))
                row |= report(bb, "bestbio")
                if len(nb_bio) and np.std(nb_bio) > 0:
                    row["bestbio_global_auc_z"] = float(
                        (auc_g[bb] - np.mean(nb_bio)) / np.std(nb_bio))
            if len(nb_all) and np.std(nb_all) > 0:
                row["best_global_auc_z"] = float(
                    (auc_g[b] - np.mean(nb_all)) / np.std(nb_all))
            if is_winner:
                for r in sel[sel.feature_index == unit].itertuples():
                    c = name_to_col.get(r.concept)
                    extra = ({} if c is None or np.isnan(auc_g[c])
                             else report(c, "own"))
                    rows.append({**row, "probed_concept": r.concept,
                                 "probe_val_auc": float(r.val_auc),
                                 "probe_test_auc": float(r.test_auc), **extra})
            else:
                rows.append(row)
            if (n + 1) % 50 == 0:
                print(f"[loc] u={u}: {n + 1}/{len(units)} units scored", flush=True)
        del bank

    df = pd.DataFrame(rows)
    if not args.bundle_only:
        df.to_csv(out / "localization.csv", index=False, float_format="%.6f")
    if args.bundle:
        (out / "explainer_bundle.json").write_text(json.dumps({
            "meta": {"config": args.config, "split": args.split, "arm": args.arm,
                     "u": ur, "draws": args.draws, "seed": args.seed,
                     "n_proteins": int(len(spans)), "n_residues": n_res,
                     "bands": [b for b, _ in BANDS],
                     "per_band": args.bundle_per_band,
                     "window": args.bundle_window,
                     "mark_frac": args.bundle_mark_frac,
                     "heldout_per_band": args.bundle_heldout_per_band,
                     "extra_per_band": args.bundle_extra_per_band,
                     "dump_top": args.bundle_dump_top,
                     "marking": "fraction of the UNIT'S CORPUS max, not the "
                                "protein max -- see bundle_unit()"},
            "units": bundles}, indent=1))
        print(f"[loc] wrote {out / 'explainer_bundle.json'} "
              f"({len(bundles)} units)")
    if args.bundle_only:
        return

    # ---- the comparison this script exists for ------------------------------------
    m = df[df.matched_u_pass]
    summary = {
        "config": args.config, "arm": args.arm, "split": args.split,
        "n_shards": args.n_shards,
        "n_proteins": int(len(spans)), "n_residues": n_res,
        "n_concepts": int(labels.shape[1]), "all_columns": bool(args.all_columns),
        "n_probed_concepts": int(len(sel)), "draws": args.draws, "seed": args.seed,
        "u_random": ur, "top_proteins": args.top_proteins,
        "n_random_proteins": args.n_random_proteins, "n_perm": args.n_perm,
        "null_kind": args.null_kind,
        "note": ("best_* is a MAX over concepts: read it against "
                 "null_best_global_auc_*, never against 0.5. own_* is confirmatory "
                 "(concept given) and its null IS 0.5. *_top_proteins_* selects "
                 "proteins on activation; *_random_proteins_* and *_global_* do not."),
    }
    aggs = ["global_auc", "global_ap", "random_proteins_auc", "top_proteins_auc"]
    for g in ("winner", "random"):
        s = m[m.group == g]
        if len(s):
            summary[f"{g}_best"] = {
                "n": int(len(s)),
                **{a: float(s[f"best_{a}"].mean()) for a in aggs if f"best_{a}" in s},
                "null_best_global_auc": float(s.null_best_global_auc_mean.mean()),
                "z_mean": (float(s.best_global_auc_z.mean())
                           if "best_global_auc_z" in s else None),
                "frac_best_is_composition": (float(s.best_is_composition.mean())
                                             if "best_is_composition" in s else None),
            }
            if "bestbio_global_auc" in s:
                summary[f"{g}_bestbio"] = {
                    "n": int(len(s)),
                    **{a: float(s[f"bestbio_{a}"].mean())
                       for a in aggs if f"bestbio_{a}" in s},
                    "null_bestbio_global_auc": float(s.null_bestbio_global_auc_mean.mean()),
                    "z_mean": (float(s.bestbio_global_auc_z.mean())
                               if "bestbio_global_auc_z" in s else None),
                }
    if "own_global_auc" in df.columns:
        for tag, sub in (("own_u", df[df.own_u == df.u]), ("matched_u", m)):
            s = sub[(sub.group == "winner")].dropna(subset=["own_global_auc"])
            if len(s):
                summary[f"winners_own_concept_{tag}"] = {
                    "n": int(len(s)),
                    **{a: float(s[f"own_{a}"].mean()) for a in aggs if f"own_{a}" in s},
                    "frac_global_above_chance": float((s.own_global_auc > 0.5).mean()),
                    "probe_test_auc_mean": float(s.probe_test_auc.mean()),
                }
    (out / "localization_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"[loc] wrote {out / 'localization.csv'} and "
          f"{out / 'localization_summary.json'}")


if __name__ == "__main__":
    main()
