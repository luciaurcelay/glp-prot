"""Prompt assembly and answer parsing for the LLM stages.

These are the parts that fail silently. A mis-parsed simulator answer becomes a number in
a results table, and a prompt that differs in shape between the GLP and SAE arms makes the
comparison measure the prompt -- so both are pinned here. No network, no key, no model.
"""
import json

import numpy as np
import pytest

from scripts.autointerp_explain import (condense_annotation, explainer_prompt,
                                        mark_sequence, parse_explanation,
                                        parse_protein_level, parse_residue_positions,
                                        score_residue_prediction, simulator_prompt,
                                        split_concepts)


def _protein(band="top", peak=1.0, marked=(3, 4, 5)):
    return {
        "accession": "P00001", "band": band, "max_activation": 5.0,
        "max_activation_normalized": peak, "peak_position_1idx": 4,
        "window_start_1idx": 1, "window_sequence": "ACDEFGHIK",
        "window_activations_normalized": [0.1, 0.2, 0.9, 1.0, 0.8, 0.1, 0.0, 0.0, 0.0],
        "marked_positions_1idx": list(marked),
        "concepts_at_marked_residues": {"Domain_X": 3, "amino_acid_D": 1},
        "protein_annotations": {"Protein names": "Test protein",
                                "Domain [FT]": 'DOMAIN 1..9; /note="X"; '
                                               '/evidence="ECO:0007829|PDB:1ABC"'},
        "properties": {"gravy": -0.5, "molecular_weight": 1234.0},
    }


def test_marking_is_window_relative():
    seq = "ACDEFGHIK"
    assert mark_sequence(seq, [], [3, 4, 5]) == "AC<<DEF>>GHIK"
    assert mark_sequence(seq, [], []) == seq
    assert mark_sequence(seq, [], [1, 9]) == "<<A>>CDEFGHI<<K>>"


def test_condense_strips_provenance_not_biology():
    raw = ('DOMAIN 128..224; /note="PPIase FKBP-type"; '
           '/evidence="ECO:0000255|PROSITE-ProRule:PRU00277"')
    out = condense_annotation(raw)
    assert "128..224" in out and "PPIase FKBP-type" in out
    assert "ECO" not in out and "evidence" not in out
    # truncation lands on a boundary, never mid-feature
    long = "; ".join(f"DOMAIN {i}..{i + 5}; note X{i}" for i in range(80))
    cut = condense_annotation(long, limit=120)
    assert len(cut) <= 140 and cut.endswith("...") and "DOMAIN" in cut


def test_composition_columns_are_separated():
    bio, comp = split_concepts({"Beta strand": 6, "amino_acid_K": 4, "Motif_Y": 1})
    assert bio == {"Beta strand": 6, "Motif_Y": 1}
    assert comp == {"K": 4}


def test_explainer_prompt_is_level_ordered_and_arm_blind():
    unit = {"unit_index": 7, "u": 0.9, "group": "random", "block": 0,
            "neuron_in_block": 7,
            "proteins": [_protein("low", 0.2), _protein("top", 1.0),
                         _protein("mid", 0.6)]}
    msgs = explainer_prompt(unit)
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    # strongest first, which is what the system prompt promises
    assert user.index("[top]") < user.index("[mid]") < user.index("[low]")
    # the prompt must not leak which model the unit came from, nor its probing result
    for leak in ("glp", "GLP", "sae", "SAE", "winner", "probe", "auc", "AUC"):
        assert leak not in user
    assert "amino_acid_D" not in user and "D x" not in user
    assert "ECO" not in user


def test_simulator_prompt_hides_activations():
    msgs = simulator_prompt("activates on X", _protein(), "residue")
    user = msgs[1]["content"]
    assert "ACDEFGHIK" in user and "activates on X" in user
    for banned in ("<<", "0.9", "1.00", "max_activation", "[top]"):
        assert banned not in user, banned


@pytest.mark.parametrize("raw,expect", [
    ("<neuron_description>Fires on zinc fingers.</neuron_description>"
     "<locus>RESIDUE</locus><confidence>4</confidence>",
     ("Fires on zinc fingers.", "RESIDUE", 4)),
    ("prose\n<neuron_description>\n  Two   spaces\n</neuron_description>\n"
     "<locus>protein</locus>\n<confidence>1</confidence>", ("Two spaces", "PROTEIN", 1)),
])
def test_parse_explanation(raw, expect):
    got = parse_explanation(raw)
    assert (got["description"], got["locus"], got["confidence"]) == expect


def test_parse_explanation_rejects_broken_contract():
    assert parse_explanation("Fires on zinc fingers, confidence 4.") is None


def test_parse_protein_level():
    assert parse_protein_level("7") == 7.0
    assert parse_protein_level("about 3.5 out of 10") == 3.5
    assert parse_protein_level("11") is None          # out of range, not clipped
    assert parse_protein_level("no idea") is None


def test_parse_residue_positions():
    assert parse_residue_positions("12, 14, 15", 1, 20) == [12, 14, 15]
    assert parse_residue_positions("NONE", 1, 20) == []
    assert parse_residue_positions("5, 99, 7", 1, 20) == [5, 7]   # dropped, not clipped
    assert parse_residue_positions("maybe somewhere", 1, 20) is None
    assert len(parse_residue_positions(",".join(str(i) for i in range(1, 60)),
                                       1, 100)) == 25


def test_score_residue_prediction_matches_perfect_and_null():
    acts = [0.1, 0.2, 1.0, 0.9, 0.3]
    assert score_residue_prediction([3, 4], acts, window_start=1) == pytest.approx(1.0)
    assert score_residue_prediction([1, 2], acts, window_start=1) == pytest.approx(0.0)
    # positions are absolute, so the window offset has to be subtracted
    assert score_residue_prediction([103, 104], acts,
                                    window_start=101) == pytest.approx(1.0)
    # a prediction covering everything is undefined, not 0.5
    assert np.isnan(score_residue_prediction([1, 2, 3, 4, 5], acts, window_start=1))


def test_ties_raise_the_floor_of_the_residue_score():
    """With ties the worst possible score is not 0, and that is correct, not a bug.

    acts = [0,0,1,1,0] and a prediction of the first two positions: both predicted
    residues tie with an unpredicted one, so mid-ranks give 1/6 rather than 0. Pinned
    because a future reader will otherwise "fix" it towards 0.
    """
    acts = [0.0, 0.0, 1.0, 1.0, 0.0]
    assert score_residue_prediction([1, 2], acts,
                                    window_start=1) == pytest.approx(1.0 / 6.0)


# ---------------------------------------------------------------------------------
#  the local chat client: templating and the mock path, with no weights and no GPU
# ---------------------------------------------------------------------------------
class _StubTok:
    """A tokenizer whose chat template rejects a system turn, like Gemma's does."""

    pad_token_id = 0
    eos_token = "</s>"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        if any(m["role"] == "system" for m in msgs):
            raise ValueError("System role not supported")
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs)


def test_render_folds_system_into_the_first_user_turn():
    from scripts.llm_local import LocalChat

    chat = LocalChat(mock=lambda m: "")
    chat._tok = _StubTok()
    out = chat.render([{"role": "system", "content": "SYS"},
                       {"role": "user", "content": "USR"}])
    assert out == "user:SYS\n\nUSR"
    # and a template that accepts system is left alone
    class _OK(_StubTok):
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "|".join(f"{m['role']}:{m['content']}" for m in msgs)

    chat._tok = _OK()
    assert chat.render([{"role": "system", "content": "SYS"},
                        {"role": "user", "content": "USR"}]) == "system:SYS|user:USR"


def test_mock_chat_needs_no_model():
    from scripts.llm_local import LocalChat

    chat = LocalChat(mock=lambda msgs: f"saw {len(msgs)} messages").load()
    assert chat.chat([[{"role": "user", "content": "x"}]]) == ["saw 1 messages"]


def test_mentions_concept_is_a_floor_not_a_score():
    from scripts.autointerp_explain import _mentions_concept

    assert _mentions_concept("Activates on disordered regions.", "Region_Disordered")
    # a paraphrase is missed on purpose -- documented as a hint, never averaged
    assert not _mentions_concept("Fires on linker histone globular domains.",
                                 "Domain_H15")
    assert _mentions_concept("anything", None) is None


def test_explain_end_to_end_with_a_mock_model(tmp_path, monkeypatch):
    """run_explain writes a parseable jsonl and resumes without re-describing."""
    import types

    import scripts.autointerp_explain as ax
    from scripts.llm_local import LocalChat

    answer = ("<neuron_description>Fires on X.</neuron_description>"
              "<locus>RESIDUE</locus><confidence>5</confidence>")
    fake = types.SimpleNamespace(
        LocalChat=lambda **kw: LocalChat(mock=lambda msgs: answer, **{
            k: v for k, v in kw.items() if k in ("model_path", "max_new_tokens")}),
        resolve_model=lambda p: "MOCK")
    monkeypatch.setitem(__import__("sys").modules, "llm_local", fake)

    unit = {"unit_index": 5, "u": 0.9, "group": "random", "block": 0,
            "neuron_in_block": 5, "proteins": [_protein()]}
    bundle = tmp_path / "b.json"
    bundle.write_text(json.dumps({"meta": {}, "units": [unit]}))
    out = tmp_path / "o"
    args = types.SimpleNamespace(cmd="explain", bundle=str(bundle), out=str(out),
                                 model=None, batch_size=2, max_new_tokens=32,
                                 temperature=0.0, seed=0, restart=False,
                                 blind=False, n_candidates=1)
    ax.run_explain(args)
    recs = [json.loads(l) for l in (out / "explanations.jsonl").read_text().splitlines()]
    assert len(recs) == 1 and recs[0]["parsed_ok"] and recs[0]["locus"] == "RESIDUE"
    ax.run_explain(args)          # resume: nothing new
    assert len((out / "explanations.jsonl").read_text().strip().splitlines()) == 1


# ---------------------------------------------------------------------------------
#  Stage C -- the scoring is where a wrong number looks like a result
# ---------------------------------------------------------------------------------
def _heldout(band="top", peak=1.0, split="report", acc="P00002"):
    """A held-out row as `bundle_unit` writes it: truth kept, marks and concepts gone."""
    return {"accession": acc, "band": band, "max_activation": 5.0,
            "max_activation_normalized": peak, "peak_position_1idx": 4,
            "window_start_1idx": 11, "window_sequence": "ACDEFGHIK",
            "window_activations_normalized": [0.1, 0.2, 0.9, 1.0, 0.8,
                                              0.1, 0.0, 0.0, 0.0],
            "protein_annotations": {"Protein names": "Held out"},
            "properties": {"gravy": 0.1}, "split": split}


def test_heldout_rows_filter_by_split_and_default_to_empty():
    from scripts.autointerp_explain import heldout_rows

    unit = {"heldout_proteins": [_heldout(split="select"), _heldout(split="report")]}
    assert len(heldout_rows(unit)) == 2
    assert [p["split"] for p in heldout_rows(unit, "report")] == ["report"]
    # a pre-Stage-C bundle must come back empty, so the driver can refuse rather than
    # silently fall back to the proteins the explainer was shown
    assert heldout_rows({"proteins": [_protein()]}) == []


def test_simulate_targets_scale_matches_the_explainer_prompt():
    from scripts.autointerp_explain import simulate_targets

    p = _heldout(peak=0.42)
    truth, (lo, hi) = simulate_targets(p, "protein")
    assert truth == [0.42]            # fraction of the unit's CORPUS max, as shown
    assert (lo, hi) == (11, 19)       # window bounds, 1-indexed, inclusive
    prof, _ = simulate_targets(p, "residue")
    assert len(prof) == len(p["window_activations_normalized"])


def test_score_unit_level_refuses_to_score_without_gradation():
    from scripts.autointerp_explain import score_unit_level
    import math as _m

    # constant truth: nothing to correlate with, and 0.0 would read as "failed"
    flat = [{"parsed_ok": True, "predicted": float(i), "true": 1.0} for i in range(5)]
    assert _m.isnan(score_unit_level(flat, "protein")["pearson"])
    # too few answers
    few = [{"parsed_ok": True, "predicted": 1.0, "true": 0.1},
           {"parsed_ok": True, "predicted": 9.0, "true": 0.9}]
    assert _m.isnan(score_unit_level(few, "protein")["pearson"])
    # a perfect monotone description scores 1.0, and n_asked keeps the unparsed rows
    good = [{"parsed_ok": True, "predicted": v * 10, "true": v}
            for v in (0.1, 0.3, 0.5, 0.9)] + [{"parsed_ok": False}]
    s = score_unit_level(good, "protein")
    assert s["pearson"] == pytest.approx(1.0) and s["spearman"] == pytest.approx(1.0)
    assert s["n_proteins"] == 4 and s["n_asked"] == 5


def test_score_unit_level_residue_mean_carries_its_n():
    from scripts.autointerp_explain import score_unit_level

    rows = [{"parsed_ok": True, "auc": 1.0}, {"parsed_ok": True, "auc": 0.5},
            {"parsed_ok": True, "auc": float("nan")}, {"parsed_ok": False}]
    s = score_unit_level(rows, "residue")
    assert s["residue_auc"] == pytest.approx(0.75)
    assert s["n_proteins"] == 2 and s["n_asked"] == 4


def test_simulate_end_to_end_selects_on_one_set_and_reports_on_the_other(tmp_path,
                                                                        monkeypatch):
    """Two candidates, and the one chosen on `select` is the one reported on `report`.

    The mock simulator answers with the candidate's own number, so candidate 1 correlates
    perfectly with the truth and candidate 0 anti-correlates. If selection ever leaked
    into reporting, the reported Pearson would be the max of the two by construction.
    """
    import types

    import scripts.autointerp_explain as ax
    from scripts.llm_local import LocalChat

    peaks = [0.1, 0.4, 0.7, 1.0]
    ho = ([_heldout(peak=v, split="select", acc=f"S{i}") for i, v in enumerate(peaks)]
          + [_heldout(peak=v, split="report", acc=f"R{i}")
             for i, v in enumerate(peaks)])
    unit = {"unit_index": 7, "u": 0.9, "group": "random", "block": 0,
            "neuron_in_block": 7, "proteins": [_protein()], "heldout_proteins": ho}
    bundle = tmp_path / "b.json"
    bundle.write_text(json.dumps({"meta": {}, "units": [unit]}))

    exp = tmp_path / "explanations.jsonl"
    exp.write_text("\n".join(json.dumps(
        {"unit_index": 7, "candidate": c, "parsed_ok": True,
         "description": f"CAND{c}", "locus": "PROTEIN", "confidence": 3,
         "model": "MOCK"}) for c in (0, 1)) + "\n")

    def mock(msgs):
        user = msgs[-1]["content"]
        acc = [w for w in user.split() if w.startswith(("S", "R"))][0]
        rank = int(acc[1])
        # CAND1 tracks the truth; CAND0 runs backwards
        return str(rank * 2.5) if "CAND1" in user else str(10 - rank * 2.5)

    fake = types.SimpleNamespace(
        LocalChat=lambda **kw: LocalChat(mock=mock, **{
            k: v for k, v in kw.items() if k in ("model_path", "max_new_tokens")}),
        resolve_model=lambda p: "MOCK")
    monkeypatch.setitem(__import__("sys").modules, "llm_local", fake)

    out = tmp_path / "o"
    args = types.SimpleNamespace(cmd="simulate", bundle=str(bundle),
                                 explanations=str(exp), out=str(out), model=None,
                                 levels="protein", batch_size=2, max_new_tokens=16,
                                 sim_temperature=0.0, seed=0, restart=False)
    ax.run_simulate(args)
    recs = [json.loads(l) for l in
            (out / "simulation_scores.jsonl").read_text().splitlines()]
    assert len(recs) == 1
    r = recs[0]
    assert r["selection"]["chosen_candidate"] == 1
    assert r["description"] == "CAND1"
    assert r["on"] == "report" and r["n_proteins"] == 4
    assert r["pearson"] == pytest.approx(1.0)
    # the per-protein file must hold the REPORT accessions, not the select ones
    rows = [json.loads(l) for l in (out / "simulations.jsonl").read_text().splitlines()]
    assert {x["accession"] for x in rows} == {"R0", "R1", "R2", "R3"}

    ax.run_simulate(args)         # resume: nothing re-scored
    assert len((out / "simulation_scores.jsonl").read_text().strip().splitlines()) == 1


def test_simulate_refuses_a_bundle_without_heldout_proteins(tmp_path, monkeypatch):
    """The failure mode that would look like a result: scoring on the shown proteins."""
    import types

    import scripts.autointerp_explain as ax

    unit = {"unit_index": 1, "proteins": [_protein()]}
    bundle = tmp_path / "b.json"
    bundle.write_text(json.dumps({"meta": {}, "units": [unit]}))
    exp = tmp_path / "e.jsonl"
    exp.write_text(json.dumps({"unit_index": 1, "parsed_ok": True,
                               "description": "Fires on X."}) + "\n")
    args = types.SimpleNamespace(cmd="simulate", bundle=str(bundle),
                                 explanations=str(exp), out=str(tmp_path / "o"),
                                 model=None, levels="protein", batch_size=1,
                                 max_new_tokens=16, sim_temperature=0.0, seed=0,
                                 restart=False)
    with pytest.raises(SystemExit) as e:
        ax.run_simulate(args)
    assert "heldout" in str(e.value)


def test_simulate_single_candidate_scores_on_all_heldout(tmp_path, monkeypatch):
    """One candidate: no selection, so both halves are scored (n=20 per unit, not 10)."""
    import types

    import scripts.autointerp_explain as ax
    from scripts.llm_local import LocalChat

    peaks = [0.1, 0.4, 0.7, 1.0]
    ho = ([_heldout(peak=v, split="select", acc=f"S{i}") for i, v in enumerate(peaks)]
          + [_heldout(peak=v, split="report", acc=f"R{i}")
             for i, v in enumerate(peaks)])
    unit = {"unit_index": 7, "u": 0.9, "group": "random", "block": 0,
            "neuron_in_block": 7, "proteins": [_protein()], "heldout_proteins": ho}
    bundle = tmp_path / "b.json"
    bundle.write_text(json.dumps({"meta": {}, "units": [unit]}))
    exp = tmp_path / "explanations.jsonl"
    exp.write_text(json.dumps({"unit_index": 7, "candidate": 0, "parsed_ok": True,
                               "description": "CAND0", "locus": "PROTEIN",
                               "confidence": 3, "model": "MOCK"}) + "\n")

    def mock(msgs):
        user = msgs[-1]["content"]
        acc = [w for w in user.split() if w.startswith(("S", "R"))][0]
        return str(int(acc[1]) * 2.5)

    fake = types.SimpleNamespace(
        LocalChat=lambda **kw: LocalChat(mock=mock, **{
            k: v for k, v in kw.items() if k in ("model_path", "max_new_tokens")}),
        resolve_model=lambda p: "MOCK")
    monkeypatch.setitem(__import__("sys").modules, "llm_local", fake)

    out = tmp_path / "o"
    args = types.SimpleNamespace(cmd="simulate", bundle=str(bundle),
                                 explanations=str(exp), out=str(out), model=None,
                                 levels="protein", batch_size=2, max_new_tokens=16,
                                 sim_temperature=0.0, seed=0, restart=False)
    ax.run_simulate(args)
    r = json.loads((out / "simulation_scores.jsonl").read_text().splitlines()[0])
    assert r["on"] == "all" and r["n_asked"] == 8 and "selection" not in r
    rows = [json.loads(l) for l in (out / "simulations.jsonl").read_text().splitlines()]
    assert {x["accession"] for x in rows} == {f"{s}{i}" for s in "SR" for i in range(4)}


def test_simulate_permuted_null_derangement_and_resume_guard(tmp_path, monkeypatch):
    """--permute-descriptions: no unit keeps its own description, groups never mix,
    and a null run refuses to resume into a true-description dir."""
    import types

    import pytest

    import scripts.autointerp_explain as ax
    from scripts.llm_local import LocalChat

    units, exps = [], []
    for i in range(6):
        grp = "winner" if i < 2 else "random"
        ho = [_heldout(peak=v, split="report", acc=f"R{k}")
              for k, v in enumerate([0.1, 0.5, 0.9])]
        units.append({"unit_index": i, "u": 0.9, "group": grp, "block": 0,
                      "neuron_in_block": i, "proteins": [_protein()],
                      "heldout_proteins": ho})
        exps.append(json.dumps({"unit_index": i, "candidate": 0, "parsed_ok": True,
                                "description": f"DESC{i}", "locus": "RESIDUE",
                                "confidence": 3, "model": "MOCK"}))
    bundle = tmp_path / "b.json"
    bundle.write_text(json.dumps({"meta": {}, "units": units}))
    exp = tmp_path / "explanations.jsonl"
    exp.write_text("\n".join(exps) + "\n")
    fake = types.SimpleNamespace(
        LocalChat=lambda **kw: LocalChat(mock=lambda m: "3", **{
            k: v for k, v in kw.items() if k in ("model_path", "max_new_tokens")}),
        resolve_model=lambda p: "MOCK")
    monkeypatch.setitem(__import__("sys").modules, "llm_local", fake)

    def args(out, seed):
        return types.SimpleNamespace(
            cmd="simulate", bundle=str(bundle), explanations=str(exp), out=str(out),
            model=None, levels="protein", batch_size=3, max_new_tokens=16,
            sim_temperature=0.0, seed=0, restart=False, permute_descriptions=seed)

    out = tmp_path / "null"
    ax.run_simulate(args(out, 1))
    recs = [json.loads(l) for l in (out / "simulation_scores.jsonl").read_text().splitlines()]
    grp = {u["unit_index"]: u["group"] for u in units}
    assert len(recs) == 6
    for r in recs:
        src = r["description_from"]
        assert src != r["unit_index"] and grp[src] == grp[r["unit_index"]]
        assert r["description"] == f"DESC{src}" and r["permute_seed"] == 1
    assert sorted(r["description_from"] for r in recs) == list(range(6))  # a bijection

    true = tmp_path / "true"
    ax.run_simulate(args(true, None))
    with pytest.raises(SystemExit):
        ax.run_simulate(args(true, 1))


def test_multi_prompt_changes_only_the_grouping_lines():
    """--prompt multi must differ from single in the rule, the tag and one example only,
    keep the echo-detector's instruction text, and leave single byte-identical."""
    from scripts.autointerp_explain import (EXPLAINER_SYSTEM, _is_nondescription,
                                            explainer_system)

    assert explainer_system() == EXPLAINER_SYSTEM
    multi = explainer_system(prompt="multi")
    assert "describe EACH group" in multi and "separated by semicolons" in multi
    assert "Disregard features that vary" not in multi
    a, b = EXPLAINER_SYSTEM.splitlines(), multi.splitlines()
    assert sum(x not in b for x in a) == 2          # rule and tag replaced
    assert sum(x not in a for x in b) == 3          # ...plus one added example
    # an echoed multi tag is still recognised as a non-answer
    assert _is_nondescription("one sentence, as few words as possible, no introductory "
                              "phrase; if there are several groups, name each one")
    # blind and multi compose
    bm = explainer_system(blind=True, prompt="multi")
    assert "No database annotations" in bm and "describe EACH group" in bm
