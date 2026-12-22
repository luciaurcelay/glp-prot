#!/usr/bin/env python
"""Describe a meta-neuron in natural language, then MEASURE the description.

Stage B and C of the autointerp port. Stage A (`autointerp_localization.py`) measures
whether a unit localizes an annotated concept and writes `explainer_bundle.json`; this
script turns that bundle into prompts, gets a description, and scores it by how well the
description predicts activation on proteins the explainer never saw.

THE PROTOCOL IS THE ONE ALL THREE PAPERS SHARE: explain -> simulate -> correlate.

  InterPLM (`InterPLM/interplm/dashboard/help_notes.py:16`): give the LLM proteins that
    activate the feature AT DIFFERENT LEVELS, ask for a summary, then use the summary to
    predict activation on new proteins; the score is the correlation. Their dashboard
    treats Correlation > 0.5 as a usable description (`app.py:128`), and their released
    `LLM_Autointerp.csv` carries exactly (Feature, Summary, Correlation).
  Banerjee et al. (Appendix B): the explainer sees top-activating sequences plus UniProt
    annotations and computed biochemical features; m candidate hypotheses are sampled at
    T=0.9 and the one maximizing the simulator's Pearson correlation is kept.
  Luo et al. (`integrations/meta_neurons/meta_neurons.py`): marked tokens and an
    LlamaScope judge returning consistency/complexity 1-5. No simulator, so no
    correlation -- their scores are the judge's opinion, which is why this script follows
    the other two for the number and borrows only the marking from them.

WHAT THIS ADDS, and it is the reason to do it per residue. Swiss-Prot annotations are
PER RESIDUE, and so is our probing, so a description can be asked to predict not just how
much a protein activates but WHICH residues do. That is scored with the same ranking AUC
Stage A uses, against the real per-residue activations. Neither InterPLM nor Banerjee can
do this -- their features are described from protein-level properties -- and it is the
honest test of a per-residue description.

So each unit gets two scores:
  protein-level: Spearman/Pearson of predicted vs real per-protein activation (replicates
                 InterPLM and Banerjee, and is comparable to their numbers)
  residue-level: AUC of the predicted activating positions against the real ranking
                 (new, and only meaningful for units whose description names a location)

THREE SPLITS, because selection is otherwise hidden in the number. Banerjee samples m
hypotheses and keeps the best by simulator correlation; if that choice and the reported
score come from the same proteins, the score is selected. Here the bundle's proteins
explain (A), `--select-split` proteins choose among candidates (B), and `--report-split`
proteins produce the number (C). With `--n-candidates 1` B is empty and A/C still split.

BLINDNESS. For a GLP-vs-SAE comparison the prompts must be byte-identically shaped and
the simulator must not be told which model a unit came from; `--arm` only labels the
output. A difference in prompt shape between arms would make the comparison measure the
prompt. Nothing in the prompt builder reads `--arm`.

Usage:
    # read a prompt before spending a token
    python scripts/autointerp_explain.py prompt --bundle .../explainer_bundle.json --unit 0
    # then, with a key in the environment (login node -- compute nodes have no network)
    python scripts/autointerp_explain.py explain --bundle ... --out ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _bootstrap  # noqa: F401,E402

# Kept verbatim-ish from Banerjee et al. Appendix B (their best-performing explainer
# system prompt), with the protein-level feature list extended to the per-residue
# annotations we have and they do not. Their wording for the output contract is kept so
# the parser below is theirs too: a single sentence in <neuron_description> tags.
EXPLAINER_SYSTEM = """You are an AI researcher investigating a specific neuron inside a protein language model. Your task is to describe the biological features of protein sequences that cause the neuron to strongly activate, and to explain what distinguishes the proteins it activates on strongly from those it activates on weakly.

You will be given several proteins spanning the full range of this neuron's activation, from its strongest to proteins it does not activate on at all. For each protein you get:
- the amino-acid sequence of a window around its most-activating residue, with the residues the neuron activates on marked <<like this>>;
- the activation values, normalized so 1.00 is the neuron's maximum over the whole corpus;
- the Swiss-Prot annotations that cover the marked residues, if any;
- the protein's Swiss-Prot annotations and computed biochemical properties.

Analyze the data:
1. Compare the strongly-activating proteins against the weakly-activating ones, and say what the strong ones share that the weak ones lack.
2. Look at WHERE in the sequence the neuron activates. If the marked residues consistently fall inside a particular kind of region, domain, motif or site, say so.
3. If instead the activation tracks a whole-protein property (composition, charge, hydrophobicity, length) rather than a location, say that.
4. Disregard features that vary across the strongly-activating proteins.

Then output, in this order:
<neuron_description>one sentence, as few words as possible, no introductory phrase</neuron_description>
<locus>one of: RESIDUE (activation marks a specific kind of position, region or domain) or PROTEIN (activation reflects a whole-protein property) or NEITHER (no consistent pattern)</locus>
<confidence>an integer 1-5, where 5 means a clear pattern with no deviating examples and 1 means no discernible pattern</confidence>

Example descriptions of the expected register:
"Strongly activates on the globular domain of linker histones."
"Strongly activates for secreted proteins with low to negative GRAVY scores."
"Strongly activates on cysteine pairs within zinc-finger motifs."
"""

# Banerjee et al.'s simulator prompt, which is deliberately terse and number-only; the
# per-residue variant below is ours, since they have no analogue.
SIMULATOR_PROTEIN_SYSTEM = """Task: predict how strongly the described neuron activates on this protein. ONLY ANSWER WITH A NUMBER BETWEEN 0 AND 10, where 0 means the neuron does not activate at all and 10 means it activates as strongly as it ever does."""

SIMULATOR_RESIDUE_SYSTEM = """Task: given a description of a neuron inside a protein language model and one protein sequence, predict WHICH residues the neuron activates on.

Answer with nothing but a comma-separated list of 1-indexed positions, at most 25 of them, ordered from the position you are most confident about to the least. If the neuron would not activate anywhere in this sequence, answer NONE."""


# The two bullets of EXPLAINER_SYSTEM that promise annotations, and what replaces them
# under --blind. The system message MUST be edited alongside the user message: a prompt
# that announces inputs it then withholds is a different prompt from both arms, and the
# model will hunt for the missing lines instead of reasoning from the sequence.
EXPLAINER_ANNOTATION_BULLETS = """- the Swiss-Prot annotations that cover the marked residues, if any;
- the protein's Swiss-Prot annotations and computed biochemical properties."""

EXPLAINER_BLIND_BULLETS = """- the amino-acid composition at the marked residues and the protein's computed
  biochemical properties.

No database annotations are provided: identify what the neuron responds to from the
sequences and activations alone."""


# --prompt multi: the same prompt with two lines changed, so the description may name
# MORE THAN ONE group of strongly-activating proteins. Built for units whose top proteins
# span two unrelated families (unit 57394: RING E3 ligases AND protein kinases), where the
# single-pattern instruction ("disregard features that vary") makes the explainer name
# whichever family happened to dominate the few proteins it saw. Everything else --
# inputs, register, output tags, parser -- is untouched, and the instruction text the
# echo-detector looks for is kept as a prefix, so `_is_nondescription` still catches it.
EXPLAINER_SINGLE_RULE = "4. Disregard features that vary across the strongly-activating proteins."
EXPLAINER_MULTI_RULE = ("4. The strongly-activating proteins may fall into more than one distinct group "
                        "(for example two unrelated domains or protein families). If they do, describe "
                        "EACH group that accounts for several strongly-activating proteins, not only the "
                        "most frequent one. Disregard features seen in only one protein.")
EXPLAINER_SINGLE_TAG = "<neuron_description>one sentence, as few words as possible, no introductory phrase</neuron_description>"
EXPLAINER_MULTI_TAG = ("<neuron_description>one sentence, as few words as possible, no introductory phrase; "
                       "if there are several groups, name each one, separated by semicolons (at most three)"
                       "</neuron_description>")
EXPLAINER_MULTI_EXAMPLE = ('"Strongly activates on cysteine pairs within zinc-finger motifs."\n'
                           '"Strongly activates on C2H2 zinc-finger motifs; also on homeobox DNA-binding helices."\n')


def explainer_system(blind: bool = False, prompt: str = "single") -> str:
    text = EXPLAINER_SYSTEM
    if blind:
        text = text.replace(EXPLAINER_ANNOTATION_BULLETS, EXPLAINER_BLIND_BULLETS)
    if prompt == "multi":
        for old, new in ((EXPLAINER_SINGLE_RULE, EXPLAINER_MULTI_RULE),
                         (EXPLAINER_SINGLE_TAG, EXPLAINER_MULTI_TAG),
                         ('"Strongly activates on cysteine pairs within zinc-finger motifs."\n',
                          EXPLAINER_MULTI_EXAMPLE)):
            assert old in text, f"multi prompt: anchor not found: {old[:40]!r}"
            text = text.replace(old, new)
    elif prompt != "single":
        raise ValueError(f"unknown prompt {prompt!r}")
    return text


def mark_sequence(seq: str, acts: list[float], marked_1idx: list[int]) -> str:
    """The window with activating residues wrapped in <<>>, Luo et al.'s convention.

    Marks come from the bundle (a fraction of the unit's CORPUS maximum, not the
    protein's own maximum -- see `bundle_unit`), so a weakly-activating protein shown in
    a low band correctly carries no marks at all. Luo et al. normalize per document,
    which would stamp marks on every protein and destroy the gradation the levels exist
    to show.
    """
    marks = {p - 1 for p in marked_1idx}          # 1-indexed WITHIN the window
    out, inside = [], False
    for i, aa in enumerate(seq):
        hit = i in marks
        if hit and not inside:
            out.append("<<"); inside = True
        elif not hit and inside:
            out.append(">>"); inside = False
        out.append(aa)
    if inside:
        out.append(">>")
    return "".join(out)


# Protein-level columns worth putting in a prompt. Deliberately NOT every column the
# bundle carries: `Helix`, `Turn`, `Beta strand` and `Modified residue` are coordinate
# dumps ("STRAND 24..26; STRAND 36..39; ...") that ran to a thousand characters per
# protein and crowded out the biology, and whatever of them overlaps the activating
# residues is already stated explicitly on the "features on the marked residues" line.
# The bundle keeps them so this choice can be revisited without another GPU pass.
PROMPT_ANNOTATION_COLS = ["Protein names", "Length", "EC number", "Active site",
                          "Binding site", "Cofactor", "Signal peptide",
                          "Transit peptide", "Domain [CC]", "Domain [FT]", "Motif",
                          "Region", "Zinc finger", "Compositional bias"]


def prompt_annotations(p: dict) -> dict:
    """The condensed, prompt-sized subset of a protein's annotations."""
    raw = p.get("protein_annotations") or {}
    out = {}
    for c in PROMPT_ANNOTATION_COLS:
        v = raw.get(c)
        if v:
            t = condense_annotation(str(v))
            if t:
                out[c] = t
    return out


def condense_annotation(text: str, limit: int = 260) -> str:
    """Strip the provenance out of a Swiss-Prot feature string, keep the biology.

    Raw columns carry `/evidence="ECO:0007829|PDB:5GPG"` after every single feature, so a
    protein's annotation block reaches thousands of characters of accession numbers and
    buries the one thing that matters (the `/note=`). Read a raw prompt once and this is
    the first thing that is obviously wrong. Truncation happens at a `;` boundary, not
    mid-token, so the explainer never sees a half-written feature.
    """
    t = re.sub(r'/evidence="[^"]*"', "", text)
    t = re.sub(r"ECO:[0-9|A-Za-z:._-]+", "", t)
    t = re.sub(r"/note=", "", t)
    t = re.sub(r'["\\]', "", t)
    t = re.sub(r"\s*;\s*;+", ";", t)
    t = re.sub(r"\s+", " ", t).strip(" ;")
    if len(t) <= limit:
        return t
    cut = t[:limit].rfind(";")
    return (t[:cut] if cut > limit // 2 else t[:limit]).strip(" ;") + " ..."


def split_concepts(at_marked: dict) -> tuple[dict, dict]:
    """(biological, composition) -- `amino_acid_*` columns annotate the residue itself.

    Telling the explainer "the marked residues carry the concept amino_acid_K" is a
    tautology dressed as evidence, and it pushes the description towards "activates on
    lysine" whatever else is there. They are kept, separately labelled as composition, so
    a genuinely compositional unit can still be described as one.
    """
    bio = {k: v for k, v in at_marked.items() if not k.startswith("amino_acid")}
    comp = {k.replace("amino_acid_", ""): v for k, v in at_marked.items()
            if k.startswith("amino_acid")}
    return bio, comp


def protein_block(p: dict, window_start: int | None = None, blind: bool = False) -> str:
    """One protein as the explainer sees it. Same shape for every arm and every unit.

    `blind=True` withholds every line that could NAME the biology -- the Swiss-Prot
    features on the marked residues and the protein-level annotation block -- and keeps
    everything the model would have to reason from: the marked sequence, the activation
    profile, the amino-acid composition at the marks, and the whole-sequence properties.
    It exists because Gate 1 asks the judge to name the concept while the unblinded prompt
    prints that concept for 7 of the 20 controls (§7.1 of `docs/autointerp_plan.md`):
    unblinded scores 7/7 where the name is printed and 2/13 where it is not, so one
    number was measuring two different things. Blinding is OUR arm, not InterPLM's -- they
    print the annotations on purpose (§3.5) and are right to, because their target is
    predicting the annotation columns, not naming them.
    """
    w0 = p.get("window_start_1idx", 1)
    seq = p["window_sequence"]
    rel = [q - w0 + 1 for q in p.get("marked_positions_1idx", [])]
    marked = mark_sequence(seq, p.get("window_activations_normalized", []), rel)
    acts = p.get("window_activations_normalized", [])
    peak = p.get("max_activation_normalized")
    lines = [
        f"- Protein {p['accession']} [{p['band']}] "
        f"activation {peak:.2f} of the neuron's corpus maximum"
        if peak is not None else f"- Protein {p['accession']} [{p['band']}]",
        f"  window at residue {w0}: {marked}",
    ]
    if acts:
        top = sorted(range(len(acts)), key=lambda i: -acts[i])[:8]
        lines.append("  highest residues: " + ", ".join(
            f"{seq[i]}{i + w0}={acts[i]:.2f}" for i in sorted(top, key=lambda i: -acts[i])))
    bio, comp = split_concepts(p.get("concepts_at_marked_residues") or {})
    if not blind:
        lines.append("  Swiss-Prot features on the marked residues: "
                     + (", ".join(f"{k} ({v} residues)" for k, v in
                                  sorted(bio.items(), key=lambda kv: -kv[1])) or "none"))
    if comp:
        lines.append("  amino acids at the marked residues: " + ", ".join(
            f"{k}x{v}" for k, v in sorted(comp.items(), key=lambda kv: -kv[1])))
    ann = {} if blind else prompt_annotations(p)
    if ann:
        lines.append("  protein annotations: " + "; ".join(
            f"{k}: {v}" for k, v in ann.items()))
    pr = p.get("properties") or {}
    if pr:
        lines.append("  properties: " + ", ".join(f"{k}={v:.3g}" for k, v in pr.items()))
    return "\n".join(lines)


def explainer_prompt(unit: dict, blind: bool = False, prompt: str = "single") -> list[dict]:
    """(system, user) messages for one unit. Reads nothing about which model it came from."""
    ps = sorted(unit["proteins"],
                key=lambda p: -(p.get("max_activation_normalized") or 0.0))
    body = "\n".join(protein_block(p, blind=blind) for p in ps)
    user = ("The proteins below span this neuron's activation range, strongest first.\n\n"
            f"{body}\n\nDescribe the neuron.")
    return [{"role": "system", "content": explainer_system(blind, prompt)},
            {"role": "user", "content": user}]


def simulator_prompt(description: str, p: dict, level: str) -> list[dict]:
    """(system, user) for one held-out protein. The simulator never sees activations."""
    w0 = p.get("window_start_1idx", 1)
    seq = p["window_sequence"]
    ann = prompt_annotations(p)
    pr = p.get("properties") or {}
    parts = [f"Neuron description: {description}", "",
             f"Protein {p['accession']}",
             f"Sequence (position {w0} is the first residue shown): {seq}"]
    if ann:
        parts.append("Annotations: " + "; ".join(f"{k}: {v}" for k, v in ann.items()))
    if pr:
        parts.append("Properties: " + ", ".join(f"{k}={v:.3g}" for k, v in pr.items()))
    sysmsg = (SIMULATOR_RESIDUE_SYSTEM if level == "residue"
              else SIMULATOR_PROTEIN_SYSTEM)
    if level == "residue":
        parts.append(f"Positions run from {w0} to {w0 + len(seq) - 1}.")
    return [{"role": "system", "content": sysmsg},
            {"role": "user", "content": "\n".join(parts)}]


# ---------------------------------------------------------------------------------
#  parsers -- strict, because a silently mis-parsed answer becomes a fake measurement
# ---------------------------------------------------------------------------------
def _is_nondescription(text: str) -> bool:
    """True when the tags are present but hold no answer.

    Two failure modes, both observed on 2026-11-17 with a reasoning model
    (`docs/autointerp/650m_explain_qwen38`): the model returned the literal `...`
    placeholder (8 of 9 "parsed" rows) or echoed the instruction line from the template
    back verbatim (the 9th). Both came out of `parse_explanation` as `parsed_ok=True`,
    i.e. nine fake measurements in the file this stage's gate is read from. Anything that
    survives this check is a claim the model made; anything caught here is not.
    """
    t = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if not t:                                    # empty, or punctuation/ellipsis only
        return True
    instruction = re.sub(r"[^a-z0-9]+", " ",
                         "one sentence, as few words as possible, "
                         "no introductory phrase").strip()
    if t == instruction or instruction in t:
        return True
    # A substring of the instruction is an echo too (models truncate it), but only test
    # that for something long enough that the overlap cannot be coincidence: a real
    # one-word answer like "zinc" must not be thrown away.
    return len(t) >= 20 and t in instruction


def parse_explanation(raw: str) -> dict | None:
    """-> {description, locus, confidence} or None if the contract was not met."""
    d = re.search(r"<neuron_description>(.*?)</neuron_description>", raw, re.S)
    if not d:
        return None
    desc = " ".join(d.group(1).split())
    if _is_nondescription(desc):
        return None
    locus = re.search(r"<locus>\s*(RESIDUE|PROTEIN|NEITHER)\s*</locus>", raw, re.I)
    conf = re.search(r"<confidence>\s*([1-5])\s*</confidence>", raw)
    return {"description": desc,
            "locus": locus.group(1).upper() if locus else None,
            "confidence": int(conf.group(1)) if conf else None}


def parse_protein_level(raw: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", raw)
    if not m:
        return None
    v = float(m.group(0))
    return v if 0.0 <= v <= 10.0 else None


def parse_residue_positions(raw: str, lo: int, hi: int) -> list[int] | None:
    """Positions in [lo, hi]; NONE -> empty list; anything unparseable -> None.

    Out-of-range positions are dropped rather than clipped: a simulator that answers
    outside the window it was given is wrong, and clipping would hide that.
    """
    if re.search(r"\bNONE\b", raw, re.I):
        return []
    nums = [int(x) for x in re.findall(r"\d+", raw)]
    if not nums:
        return None
    keep = [n for n in nums if lo <= n <= hi][:25]
    return keep


def score_residue_prediction(predicted_1idx: list[int], acts: list[float],
                             window_start: int) -> float:
    """AUC of the predicted positions against the real per-residue activation ranking.

    The predicted set is a ranking (most to least confident); the target is the real
    activation. Scored as AUC of "predicted" as a binary label against the real values,
    i.e. P(a predicted residue outranks a non-predicted one) -- the same quantity Stage A
    reports, with the roles of prediction and annotation swapped.
    """
    from scripts.autointerp_localization import rank_metrics  # the Stage A definition

    n = len(acts)
    y = np.zeros(n, dtype=np.int8)
    idx = [p - window_start for p in predicted_1idx if 0 <= p - window_start < n]
    if not idx or len(idx) == n:
        return float("nan")
    y[idx] = 1
    auc, _ = rank_metrics(np.asarray(acts, dtype=np.float64),
                          y.reshape(-1, 1), want_ap=False)
    return float(auc[0])


# ---------------------------------------------------------------------------------
#  Stage C -- simulate: the number that makes a description a measurement
# ---------------------------------------------------------------------------------
def heldout_rows(unit: dict, split: str | None = None) -> list[dict]:
    """The unit's Stage C target proteins, optionally one `split` of them.

    Empty for a bundle written before `--bundle-heldout-per-band` existed; the driver
    treats that as a hard error rather than scoring on the shown proteins, because
    scoring a description on the proteins that produced it measures recall of the
    prompt and would look like a result.
    """
    ho = unit.get("heldout_proteins") or []
    return [p for p in ho if split is None or p.get("split") == split]


def simulate_targets(p: dict, level: str) -> tuple[list[float], tuple[int, int]]:
    """(truth, window bounds) for one held-out protein at one level.

    protein level: a single number, the peak activation as a fraction of the unit's
    corpus maximum -- the same scale the explainer's prompt used, so "10" means "as
    strongly as this unit ever fires".
    residue level: the per-residue profile, scored by ranking, so its scale is free.
    """
    w0 = p.get("window_start_1idx", 1)
    acts = p.get("window_activations_normalized") or []
    hi = w0 + len(acts) - 1
    if level == "protein":
        return [float(p.get("max_activation_normalized") or 0.0)], (w0, hi)
    return [float(x) for x in acts], (w0, hi)


def score_unit_level(rows: list[dict], level: str) -> dict:
    """Aggregate one unit's per-protein simulator answers into Stage C's score.

    protein level: Pearson AND Spearman of predicted-vs-true across the unit's held-out
    proteins, which is InterPLM's and Banerjee et al.'s metric. It needs >= 3 answered
    proteins and non-constant truth; a unit whose held-out band spread collapsed to one
    value has no gradation to predict and is reported as nan, never as 0.
    residue level: the mean per-protein ranking AUC, our addition, with the count of
    proteins it averaged over -- a mean over 2 proteins is not the same measurement as
    a mean over 10, and the n must travel with it.
    """
    from scipy.stats import pearsonr, spearmanr

    ok = [r for r in rows if r.get("parsed_ok")]
    if level == "protein":
        pred = [r["predicted"] for r in ok]
        true = [r["true"] for r in ok]
        out = {"n_proteins": len(ok), "n_asked": len(rows),
               "pearson": float("nan"), "spearman": float("nan")}
        if len(ok) >= 3 and len(set(true)) > 1 and len(set(pred)) > 1:
            out["pearson"] = float(pearsonr(pred, true).statistic)
            out["spearman"] = float(spearmanr(pred, true).statistic)
        return out
    aucs = [r["auc"] for r in ok if r.get("auc") is not None
            and not math.isnan(r["auc"])]
    return {"n_proteins": len(aucs), "n_asked": len(rows),
            "residue_auc": float(np.mean(aucs)) if aucs else float("nan"),
            "residue_auc_median": float(np.median(aucs)) if aucs else float("nan")}


def simulate_one(chat, description: str, prots: list[dict], level: str,
                 batch_size: int, temperature: float, seed: int) -> list[dict]:
    """Ask the simulator about every protein in `prots` and score each answer."""
    rows: list[dict] = []
    for i in range(0, len(prots), batch_size):
        chunk = prots[i:i + batch_size]
        raws = chat.chat([simulator_prompt(description, p, level) for p in chunk],
                         temperature=temperature, seed=seed)
        for p, raw in zip(chunk, raws):
            truth, (lo, hi) = simulate_targets(p, level)
            rec = {"accession": p["accession"], "band": p.get("band"),
                   "split": p.get("split"), "level": level, "raw": raw}
            if level == "protein":
                v = parse_protein_level(raw)
                rec.update(parsed_ok=v is not None, predicted=v, true=truth[0])
            else:
                pos = parse_residue_positions(raw, lo, hi)
                rec.update(parsed_ok=pos is not None,
                           n_predicted=None if pos is None else len(pos))
                rec["auc"] = (score_residue_prediction(pos, truth, lo)
                              if pos else float("nan"))
            rows.append(rec)
    return rows


def run_simulate(args) -> None:
    """Stage C driver. Scores descriptions Stage B already wrote; writes no descriptions.

    SELECTION IS SEPARATED FROM REPORTING, which is the whole reason the held-out set is
    split in two. With several candidate descriptions per unit (Banerjee et al. sample m
    at T=0.9), the `select` proteins choose the winner and the `report` proteins score
    it. Choosing and reporting on one set would report the maximum of m noisy
    correlations as if it were one measurement -- upward-biased by construction, and the
    bias grows with m, so it would reward sampling harder rather than describing better.
    """
    from llm_local import LocalChat, resolve_model

    bundle = json.loads(Path(args.bundle).read_text())
    by_index = {u["unit_index"]: u for u in bundle["units"]}
    exp = [json.loads(l) for l in
           Path(args.explanations).read_text().splitlines() if l.strip()]
    kept = [r for r in exp if r.get("parsed_ok") and r.get("description")]
    if not kept:
        sys.exit(f"no parsed descriptions in {args.explanations} -- Stage B first")
    print(f"[sim] {len(kept)}/{len(exp)} descriptions usable")

    cands: dict[int, list[dict]] = {}
    for r in kept:
        cands.setdefault(r["unit_index"], []).append(r)
    missing = [i for i in cands if not heldout_rows(by_index.get(i, {}))]
    if missing:
        sys.exit(f"{len(missing)} units have no heldout_proteins (e.g. {missing[:3]}). "
                 "This bundle predates --bundle-heldout-per-band; re-run Stage A with "
                 "it. Refusing to score on the proteins the explainer was shown.")

    # ---- permuted-description null -----------------------------------------------------
    # Unit A is scored on ITS held-out proteins with unit B's description. A generic
    # description ("disordered, K/R-rich") can correlate with many units at once through a
    # shared protein-level factor, so the true-description Pearson only means something
    # against this. Derangement within `group`, so random units draw random descriptions.
    desc_from: dict[int, int] = {}
    perm_seed = getattr(args, "permute_descriptions", None)
    if perm_seed is not None:
        rng = np.random.default_rng(perm_seed)
        by_group: dict[str, list[int]] = {}
        for i in sorted(cands):
            by_group.setdefault(by_index[i].get("group"), []).append(i)
        for g, idxs in by_group.items():
            if len(idxs) < 2:
                sys.exit(f"group {g!r} has {len(idxs)} unit(s); cannot derange")
            # a random cyclic shift of a random order is a derangement by construction
            order = list(rng.permutation(idxs))
            for a, b in zip(order, order[1:] + order[:1]):
                desc_from[int(a)] = int(b)
        cands = {a: cands[b] for a, b in desc_from.items()}
        print(f"[sim] PERMUTED-DESCRIPTION NULL, seed {perm_seed}: every unit scored "
              f"with another unit's description (within group)")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    per_protein = out / "simulations.jsonl"
    per_unit = out / "simulation_scores.jsonl"
    done: set[tuple] = set()
    if per_unit.exists() and not args.restart:
        prev = [json.loads(l) for l in per_unit.read_text().splitlines() if l.strip()]
        seeds = {r.get("permute_seed") for r in prev}
        if prev and seeds != {perm_seed}:
            sys.exit(f"{per_unit} holds rows with permute_seed {seeds}, this run is "
                     f"{perm_seed}; resuming would mix true and null rows. New --out.")
        done = {(r["unit_index"], r["level"]) for r in prev}
        print(f"[sim] resuming, {len(done)} (unit, level) pairs already scored")
    elif args.restart:
        for f in (per_protein, per_unit):
            f.unlink(missing_ok=True)

    levels = args.levels.split(",")
    todo = [(i, lv) for i in sorted(cands) for lv in levels if (i, lv) not in done]
    print(f"[sim] model={resolve_model(args.model)}  units={len(cands)}  "
          f"levels={levels}  to do={len(todo)}", flush=True)
    if not todo:
        return

    chat = LocalChat(model_path=args.model or "",
                     max_new_tokens=args.max_new_tokens).load()
    for n, (idx, level) in enumerate(todo, 1):
        unit = by_index[idx]
        group = cands[idx]
        # ---- selection, only when there is something to select among ----------------
        chosen, selection = group[0], None
        if len(group) > 1:
            sel_prots = heldout_rows(unit, "select")
            scored = []
            for c in group:
                rows = simulate_one(chat, c["description"], sel_prots, "protein",
                                    args.batch_size, args.sim_temperature, args.seed)
                s = score_unit_level(rows, "protein")
                scored.append((s["pearson"], c, s))
            # nan-safe: a candidate the simulator could not score never wins
            scored.sort(key=lambda t: (-1e9 if math.isnan(t[0]) else t[0]),
                        reverse=True)
            chosen = scored[0][1]
            selection = {"n_candidates": len(group), "on": "select",
                         "pearson_by_candidate": [
                             {"candidate": c.get("candidate"), **s}
                             for _, c, s in scored],
                         "chosen_candidate": chosen.get("candidate")}
        # ---- reporting ---------------------------------------------------------------
        # With ONE candidate nothing is selected, so the `select` half carries no bias to
        # guard against and holding it out would only halve n (20 -> 10 per unit, which
        # is what the 2026-11-18 control numbers rest on). Score on every held-out
        # protein then; with several candidates, `report` alone, as above.
        on = "report" if selection else "all"
        rep_prots = heldout_rows(unit, "report" if selection else None)
        rows = simulate_one(chat, chosen["description"], rep_prots, level,
                            args.batch_size, args.sim_temperature, args.seed)
        score = score_unit_level(rows, level)
        with open(per_protein, "a") as f:
            for r in rows:
                f.write(json.dumps({"unit_index": idx, **r}) + "\n")
        rec = {"unit_index": idx, "level": level, "group": unit.get("group"),
               "u": unit.get("u"), "block": unit.get("block"),
               "neuron_in_block": unit.get("neuron_in_block"),
               "description": chosen["description"],
               "locus": chosen.get("locus"), "confidence": chosen.get("confidence"),
               "explainer_model": chosen.get("model"),
               "explainer_blind": chosen.get("blind"),
               "simulator_model": chat.model_path,
               "sim_temperature": args.sim_temperature, "seed": args.seed,
               "on": on, **score}
        if selection:
            rec["selection"] = selection
        if desc_from:
            rec["permute_seed"] = perm_seed
            rec["description_from"] = desc_from[idx]
        if "_control" in unit:
            rec["control"] = unit["_control"]
        with open(per_unit, "a") as f:
            f.write(json.dumps(rec) + "\n")
        key = "pearson" if level == "protein" else "residue_auc"
        print(f"[sim] {n}/{len(todo)}  unit {idx} {level}: {key}="
              f"{score.get(key):.3f} on {score['n_proteins']}/{score['n_asked']}",
              flush=True)

    summarize_simulations(per_unit, levels)


def summarize_simulations(per_unit: Path, levels: list[str]) -> None:
    """Print the distributions, and InterPLM's own usability threshold beside them."""
    recs = [json.loads(l) for l in per_unit.read_text().splitlines() if l.strip()]
    print("\n=== STAGE C ===")
    for level in levels:
        rs = [r for r in recs if r["level"] == level]
        if not rs:
            continue
        if level == "protein":
            v = np.array([r["pearson"] for r in rs], dtype=float)
            v = v[~np.isnan(v)]
            if not len(v):
                print(f"{level}: no scorable units"); continue
            # InterPLM's dashboard calls a description usable at Correlation > 0.5
            # (`InterPLM/interplm/dashboard/app.py:128`). Quoted as THEIR threshold on a
            # different model and corpus, so it is a reference line, not our criterion.
            print(f"{level}: n={len(v)}  mean Pearson {v.mean():.3f}  "
                  f"median {np.median(v):.3f}  >0.5: {int((v > 0.5).sum())}/{len(v)}")
            s = np.array([r["spearman"] for r in rs], dtype=float)
            s = s[~np.isnan(s)]
            print(f"{'':9} mean Spearman {s.mean():.3f}  median {np.median(s):.3f}")
        else:
            v = np.array([r["residue_auc"] for r in rs], dtype=float)
            v = v[~np.isnan(v)]
            if not len(v):
                print(f"{level}: no scorable units"); continue
            print(f"{level}: n={len(v)}  mean AUC {v.mean():.3f}  "
                  f"median {np.median(v):.3f}  >0.6: {int((v > 0.6).sum())}/{len(v)}  "
                  f"(0.5 is chance)")
    byloc: dict = {}
    for r in recs:
        if r["level"] == "protein" and not math.isnan(r.get("pearson", float("nan"))):
            byloc.setdefault(r.get("locus"), []).append(r["pearson"])
    if len(byloc) > 1:
        print("\nby the explainer's own locus call (does it know what it described?):")
        for k, vs in sorted(byloc.items(), key=lambda kv: -len(kv[1])):
            print(f"  {str(k):8} n={len(vs):3}  mean Pearson {np.mean(vs):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prompt = sub.add_parser("prompt", help="print the prompt for one unit and stop")
    p_prompt.add_argument("--bundle", required=True)
    p_prompt.add_argument("--unit", type=int, default=0,
                          help="index into the bundle's unit list, not a unit id")
    p_prompt.add_argument("--unit-index", type=int, default=None,
                          help="select by the unit's own index instead")
    p_prompt.add_argument("--simulator", choices=["protein", "residue"], default=None,
                          help="also print a simulator prompt for the first protein")
    p_prompt.add_argument("--description", default="EXAMPLE DESCRIPTION",
                          help="description to put in the simulator prompt")
    p_prompt.add_argument("--blind", action="store_true",
                          help="print the blinded prompt (Gate 1b) instead")

    for name, helptext in (("positive-control",
                            "describe the units whose concept localization is already "
                            "near-perfect, and print the known concept beside the "
                            "description -- run this BEFORE anything else"),
                           ("explain", "describe every unit in the bundle")):
        q = sub.add_parser(name, help=helptext)
        q.add_argument("--bundle", required=True)
        q.add_argument("--model", default=None,
                       help="key in llm_local.MODELS or a path (default: $GLP_LLM_PATH "
                            "or gemma3-27b-it, already on scratch)")
        q.add_argument("--out", required=True)
        q.add_argument("--batch-size", type=int, default=4)
        q.add_argument("--max-new-tokens", type=int, default=256)
        q.add_argument("--temperature", type=float, default=0.0)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--restart", action="store_true",
                       help="ignore an existing explanations.jsonl instead of resuming")
        q.add_argument("--prompt", choices=["single", "multi"], default="single",
                       help="multi: allow the description to name up to three groups of "
                            "strongly-activating proteins (see EXPLAINER_MULTI_RULE). "
                            "single reproduces every earlier run")
        q.add_argument("--n-candidates", type=int, default=1,
                       help="sample this many descriptions per unit and let Stage C's "
                            "`select` proteins choose among them -- Banerjee et al.'s "
                            "design (Appendix B: m hypotheses at T=0.9, keep the one "
                            "maximizing the simulator's Pearson). >1 forces a sampling "
                            "temperature, since m greedy draws are m copies.")
        q.add_argument("--blind", action="store_true",
                       help="withhold the Swiss-Prot features on the marked residues and "
                            "the protein annotation block, so the judge cannot read the "
                            "concept name off the prompt. This is Gate 1b (plan §7.1): "
                            "unblinded, the concept is printed for 7/20 controls and the "
                            "model scores 7/7 there against 2/13 elsewhere. Write it to a "
                            "DIFFERENT --out than the unblinded run: the two are not "
                            "comparable row by row and must never land in one file.")
        if name == "positive-control":
            q.add_argument("--localization", required=True,
                           help="localization.csv from Stage A, for own_* AUCs")
            q.add_argument("--n", type=int, default=20)
            q.add_argument("--rank-by", default="own_random_proteins_auc",
                           help="column to take the top --n winners on; the default is "
                                "the unbiased per-protein aggregation, not the "
                                "activation-selected one")
    p_sim = sub.add_parser("simulate",
                           help="Stage C: score the descriptions by how well they "
                                "predict activation on HELD-OUT proteins")
    p_sim.add_argument("--bundle", required=True,
                       help="must carry heldout_proteins (Stage A with "
                            "--bundle-heldout-per-band)")
    p_sim.add_argument("--explanations", required=True,
                       help="explanations.jsonl from Stage B")
    p_sim.add_argument("--out", required=True)
    p_sim.add_argument("--model", default=None,
                       help="simulator model. Default is the explainer's model, which "
                            "is the comparable choice (all three references use one "
                            "model for both); point it elsewhere only to test judge "
                            "sensitivity, and say so when quoting the number.")
    p_sim.add_argument("--levels", default="protein,residue",
                       help="protein (InterPLM/Banerjee's metric), residue (ours), or "
                            "both. Gate 4 wants a difference to survive on both.")
    p_sim.add_argument("--batch-size", type=int, default=1)
    p_sim.add_argument("--max-new-tokens", type=int, default=64,
                       help="the simulator answers a number or a short position list, "
                            "so this is far smaller than the explainer's budget")
    p_sim.add_argument("--sim-temperature", type=float, default=0.0,
                       help="greedy: the simulator is a measuring instrument, and "
                            "sampling it would add variance to the score itself")
    p_sim.add_argument("--seed", type=int, default=0)
    p_sim.add_argument("--restart", action="store_true",
                       help="discard existing simulation files instead of resuming")
    p_sim.add_argument("--permute-descriptions", type=int, default=None, metavar="SEED",
                       help="NULL RUN: score each unit with another unit's description "
                            "(seeded derangement within group). Write to its own --out.")

    args = ap.parse_args()

    if args.cmd == "prompt":
        bundle = json.loads(Path(args.bundle).read_text())
        units = bundle["units"]
        if args.unit_index is not None:
            units = [u for u in units if u["unit_index"] == args.unit_index]
            if not units:
                sys.exit(f"unit {args.unit_index} not in bundle")
            unit = units[0]
        else:
            unit = units[args.unit]
        print(f"### bundle meta: {json.dumps(bundle['meta'])}\n")
        print(f"### unit {unit['unit_index']} (block {unit['block']}, neuron "
              f"{unit['neuron_in_block']}, group {unit['group']}, u={unit['u']}), "
              f"{len(unit['proteins'])} proteins\n")
        for m in explainer_prompt(unit, blind=args.blind):
            print(f"===== {m['role'].upper()} =====\n{m['content']}\n")
        if args.simulator:
            print(f"===== SIMULATOR ({args.simulator}) =====")
            for m in simulator_prompt(args.description, unit["proteins"][0],
                                      args.simulator):
                print(f"----- {m['role']} -----\n{m['content']}\n")
    elif args.cmd in ("explain", "positive-control"):
        run_explain(args)
    elif args.cmd == "simulate":
        run_simulate(args)


def _select_units(bundle: dict, args) -> list[dict]:
    """Which units to describe. For the positive control: the best-localized winners.

    Ranked on Stage A's UNBIASED per-protein aggregation by default, not the
    activation-selected one, so the control is not stacked by the same selection twice.
    """
    units = bundle["units"]
    if args.cmd != "positive-control":
        return units
    import pandas as pd

    loc = pd.read_csv(args.localization)
    if args.rank_by not in loc.columns:
        sys.exit(f"{args.rank_by} not in {args.localization}; columns: "
                 f"{sorted(c for c in loc.columns if c.startswith('own_'))}")
    w = (loc[(loc.group == "winner")].dropna(subset=[args.rank_by])
         .sort_values(args.rank_by, ascending=False))
    if not len(w):
        sys.exit("no winner rows with that column -- was Stage A run with winners?")
    by_unit = {u["unit_index"]: u for u in units}
    picked, seen = [], set()
    for r in w.itertuples():
        ui = int(r.unit_index)
        if ui in seen or ui not in by_unit:
            continue
        seen.add(ui)
        u = dict(by_unit[ui])
        u["_control"] = {"probed_concept": getattr(r, "probed_concept", None),
                         args.rank_by: float(getattr(r, args.rank_by)),
                         "own_global_auc": (float(r.own_global_auc)
                                            if hasattr(r, "own_global_auc") else None),
                         "probe_test_auc": (float(r.probe_test_auc)
                                            if hasattr(r, "probe_test_auc") else None)}
        picked.append(u)
        if len(picked) >= args.n:
            break
    return picked


def _mentions_concept(description: str, concept: str | None) -> bool | None:
    """Weak HINT, never a metric: do the concept's own words appear in the description?

    A concept column is named like `Domain_DHHC` or `Region_Disordered`, so this catches
    the easy agreements and misses every paraphrase ("linker histone" for `Domain_H15`).
    It exists so a 20-row control table can be skimmed, and it is recorded as `hint_*` so
    nobody later averages it into a score.
    """
    if not concept:
        return None
    # Drop the column-TYPE prefix: `Domain_H15` must not match on the word "domain",
    # which almost every description contains. Only the specific part counts.
    GENERIC = {"domain", "region", "motif", "site", "active", "binding", "zinc",
               "finger", "modified", "residue", "compositional", "bias", "strand",
               "beta", "helix", "turn", "peptide", "transit", "signal", "amino", "acid"}
    words = [w.lower() for w in re.split(r"[_\s\[\]]+", concept) if len(w) > 3]
    words = [w for w in words if w not in GENERIC]
    d = description.lower()
    return any(w in d for w in words) if words else None


def run_explain(args) -> None:
    from llm_local import LocalChat, resolve_model

    bundle = json.loads(Path(args.bundle).read_text())
    units = _select_units(bundle, args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "explanations.jsonl"
    # m candidate descriptions per unit (Banerjee et al.); m greedy draws would be m
    # identical strings, so >1 requires sampling. Raise temperature rather than silently
    # producing duplicates the selector then "chooses" between.
    m = max(1, args.n_candidates)
    prompt = getattr(args, "prompt", "single")
    temperature = args.temperature
    if m > 1 and temperature <= 0.0:
        temperature = 0.9
        print(f"[explain] --n-candidates {m} with greedy decoding would give {m} "
              f"identical draws; using temperature 0.9 (Banerjee et al.'s value)")

    done: set[tuple[int, int]] = set()
    if jsonl.exists() and not args.restart:
        done = {(json.loads(l)["unit_index"], json.loads(l).get("candidate", 0))
                for l in jsonl.read_text().splitlines() if l.strip()}
        print(f"[explain] resuming, {len(done)} (unit, candidate) pairs already done")
    elif args.restart and jsonl.exists():
        jsonl.unlink()
    # Candidate-major, so an interrupted run leaves every unit with the same number of
    # candidates rather than the first few units with all m and the rest with none.
    todo = [(u, c) for c in range(m) for u in units
            if (u["unit_index"], c) not in done]
    print(f"[explain] model={resolve_model(args.model)}  units={len(units)}  "
          f"candidates={m}  prompts={len(todo)}  temperature={temperature}", flush=True)
    if not todo:
        return

    chat = LocalChat(model_path=args.model or "",
                     max_new_tokens=args.max_new_tokens).load()
    for i in range(0, len(todo), args.batch_size):
        chunk = todo[i:i + args.batch_size]
        # Each candidate gets its own seed, or sampling with a fixed seed returns the
        # same draw m times and the selection step becomes a no-op dressed as a choice.
        raws: list[str] = []
        for cand in sorted({c for _, c in chunk}):
            part = [u for u, c in chunk if c == cand]
            raws += chat.chat([explainer_prompt(u, blind=args.blind, prompt=prompt)
                               for u in part],
                              temperature=temperature, seed=args.seed + cand)
        chunk = sorted(chunk, key=lambda uc: uc[1])
        with open(jsonl, "a") as f:
            for (u, cand), raw in zip(chunk, raws):
                parsed = parse_explanation(raw)
                rec = {"unit_index": u["unit_index"], "u": u["u"],
                       "group": u["group"], "block": u["block"],
                       "neuron_in_block": u["neuron_in_block"],
                       "model": chat.model_path, "temperature": temperature,
                       "seed": args.seed + cand, "candidate": cand,
                       "blind": bool(args.blind),
                       "prompt": prompt,
                       "parsed_ok": parsed is not None,
                       **(parsed or {}), "raw": raw}
                if "_control" in u:
                    rec["control"] = u["_control"]
                    rec["hint_mentions_concept"] = _mentions_concept(
                        (parsed or {}).get("description", ""),
                        u["_control"].get("probed_concept"))
                f.write(json.dumps(rec) + "\n")
        print(f"[explain] {min(i + args.batch_size, len(todo))}/{len(todo)}", flush=True)

    recs = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    ok = sum(r["parsed_ok"] for r in recs)
    print(f"[explain] {ok}/{len(recs)} answers met the output contract")
    if args.cmd == "positive-control":
        print("\n=== POSITIVE CONTROL: known concept vs the model's description ===")
        for r in recs:
            c = r.get("control") or {}
            print(f"\nunit {r['unit_index']} | concept {c.get('probed_concept')} | "
                  f"own AUC {c.get(args.rank_by)} | probe test AUC "
                  f"{c.get('probe_test_auc')}")
            print(f"  -> {r.get('description')!r} [locus={r.get('locus')}, "
                  f"confidence={r.get('confidence')}, "
                  f"hint_mentions_concept={r.get('hint_mentions_concept')}]")
        hints = [r.get("hint_mentions_concept") for r in recs
                 if r.get("hint_mentions_concept") is not None]
        if hints:
            print(f"\nhint: {sum(hints)}/{len(hints)} descriptions reuse a word from "
                  f"the concept name -- a floor, not a score (paraphrases miss)")


if __name__ == "__main__":
    main()
