"""§63: `--steer-scope all` — push every residue, repair a subset chosen from all of them,
and §63.1: `--steer-scope probe` — the same push and the same repair, but the push is only a
PROBE and every residue the correction did not pick reverts to its original activation.

Every run before §63 steered only the T positions masked that round, leaving the context
the LM head reads untouched. Huang et al. §3.2 steer every token; CLAUDE.md carries that
as the untested deviation. `--steer-scope all` implements it, and the correction is then
aimed with `--correct-selection`/`--n-correct` at a subset chosen from the whole protein
rather than from the T masked ones — which is the candidate pool §59 never had (at R8xT4
it chose m of T=4, where a null could not be told from insufficient power).

Five properties, each a way the branch could be silently wrong:

1. **The default is untouched.** `masked` must write exactly the T masked rows, as before.
2. **`all` writes every residue row** and leaves cls/eos alone.
3. **The correction reaches only `n_correct` rows, chosen from L**, and `correct_fn` is
   *called* on only those — the cost asymmetry against §59.5, where it ran on all T and
   the unchosen results were discarded, is the whole point of this branch.
4. **Both ends pick opposite rows** of the steered state (§28's rule).
5. **The unchosen rows keep the STEERED value, not the original** — reverting them would
   make the arm partially-steered, a different experiment with the same name.

And four more for `probe`, where reverting them IS the experiment (§63.1), so what has to
be pinned is exactly which rows survive into the override:

6. **`probe` reverts every unselected, unmasked row** to its original activation.
7. **The masked T are exempt** from that revert and keep the push — they are the only rows
   whose tokens are resampled, so reverting them too would leave the push reaching the
   decoder through context alone and make a null uninterpretable.
8. **A row that is both masked and selected keeps the REPAIR**, not the bare push.
9. **`probe` and `all` write different overrides** — the two cells are not duplicates, which
   is why run_steering.py refuses `probe` with `--correct-selection all` (repairing
   everything leaves nothing to revert, i.e. it IS `all`).

Reuses `_FakeSteerer`/`_FakeTok` from test_masked_gibbs_selection, as
test_targeted_correction does: one fake, not three.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "scripts", ROOT / "InterPLM"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_steering as rs  # noqa: E402
from tests.test_masked_gibbs_selection import _FakeSteerer, _FakeTok  # noqa: E402

L, VOCAB, D = 12, 23, 4
T = 3
STEER, CORRECT = 100.0, 1.0


def _tokens():
    tokens = torch.zeros(1, L + 2, dtype=torch.long)
    tokens[0, 0], tokens[0, -1] = _FakeTok.cls_token_id, _FakeTok.eos_token_id
    return tokens


def _steerer():
    logits = torch.full((1, L + 2, VOCAB), -10.0)
    logits[:, :, 0] = 10.0
    return _FakeSteerer(logits, torch.zeros(1, L + 2, D))


def _run(scope, corr_selection="all", n_correct=None, density=None, seed=0):
    """One round. Returns (corrected tensor handed to the override, rows correct_fn saw)."""
    seen, got = [], []

    def diag(round_idx, clamped, corrected):
        seen.append(corrected.clone())

    def correct_fn(a):
        got.append(a.clone())
        return a + CORRECT

    rs.masked_gibbs_generate(
        _steerer(), _tokens(),
        steer_fn=lambda a: a + STEER,
        correct_fn=correct_fn,
        mask_fraction=T / L, n_rounds=1, stabilize_tol=0.0,
        sample_mode="argmax", temperature=1.0,
        generator=torch.Generator().manual_seed(seed), device="cpu",
        selection="random",
        density_fn=(None if density is None else (lambda a: density.clone())),
        diag_fn=diag,
        corr_selection=corr_selection, n_correct=n_correct, steer_scope=scope)
    assert len(seen) == 1
    return seen[0], got


#: Position i gets density i, so the highest-density (least protein-like under the
#: convention §59 fixed) are the LAST rows.
DENSITY_L = torch.arange(float(L))


class _CapturingSteerer(_FakeSteerer):
    """`_FakeSteerer` ignores the override; `probe` is DEFINED by what it writes there, so
    these tests read the tensor itself rather than the `corrected` rows diag_fn sees (which
    are all L in both scopes, deliberately — see run_steering.py's note at the diag call)."""

    def __init__(self, logits, hidden):
        super().__init__(logits, hidden)
        self.overrides = []

    def forward(self, token_ids, attn_mask, override=None):
        if override is not None:
            self.overrides.append(override.clone())
        return super().forward(token_ids, attn_mask, override)


def _run_override(scope, corr_selection="off_manifold", n_correct=4, density=DENSITY_L,
                  seed=0):
    """One round. Returns (residue rows of the override, masked 0-based sites)."""
    st = _CapturingSteerer(torch.full((1, L + 2, VOCAB), -10.0).index_fill_(
        2, torch.tensor([0]), 10.0), torch.zeros(1, L + 2, D))
    sites = []
    rs.masked_gibbs_generate(
        st, _tokens(),
        steer_fn=lambda a: a + STEER,
        correct_fn=lambda a: a + CORRECT,
        mask_fraction=T / L, n_rounds=1, stabilize_tol=0.0,
        sample_mode="argmax", temperature=1.0,
        generator=torch.Generator().manual_seed(seed), device="cpu",
        selection="random",
        density_fn=(None if density is None else (lambda a: density.clone())),
        site_fn=lambda r, p: sites.append(set(p.tolist())),
        corr_selection=corr_selection, n_correct=n_correct, steer_scope=scope)
    assert len(st.overrides) == 1 and len(sites) == 1
    return st.overrides[0][0, 1:L + 1, 0], sites[0]


def _provenance(rows):
    """row -> 'orig' | 'pushed' | 'repaired', from the markers the fakes write."""
    out = {}
    for r, v in enumerate(rows.tolist()):
        if abs(v - (STEER + CORRECT)) < 1e-4:
            out[r] = "repaired"
        elif abs(v - STEER) < 1e-4:
            out[r] = "pushed"
        else:
            assert abs(v) < 1e-4, f"row {r} is neither original nor steered: {v}"
            out[r] = "orig"
    return out


def test_probe_reverts_every_unselected_unmasked_row():
    m = 4
    rows, sites = _run_override("probe", n_correct=m)
    prov = _provenance(rows)
    repaired = set(range(L - m, L))                 # off_manifold on a monotone density
    expect_orig = set(range(L)) - sites - repaired
    assert {r for r, c in prov.items() if c == "orig"} == expect_orig, prov
    assert {r for r, c in prov.items() if c == "repaired"} == repaired, prov


def test_probe_exempts_the_masked_positions_from_the_revert():
    m = 4
    rows, sites = _run_override("probe", n_correct=m)
    prov = _provenance(rows)
    # Every masked row is steered — pushed, or repaired when it was also selected. None
    # reverts: that is the §63.1 exemption, and without it the decoder reads no steered site.
    assert all(prov[r] in ("pushed", "repaired") for r in sites), prov
    assert {r for r, c in prov.items() if c == "pushed"} == sites - set(range(L - m, L)), prov


def test_probe_keeps_the_repair_on_a_row_that_is_both_masked_and_selected():
    m = 4
    repaired = set(range(L - m, L))
    for seed in range(40):
        rows, sites = _run_override("probe", n_correct=m, seed=seed)
        overlap = sites & repaired
        if overlap:
            prov = _provenance(rows)
            assert all(prov[r] == "repaired" for r in overlap), (seed, prov)
            return
    pytest.fail("no seed in 0..39 masked a selected row; the corner went untested")


def test_probe_and_all_are_not_the_same_cell():
    a, _ = _run_override("all", n_correct=4)
    p, _ = _run_override("probe", n_correct=4)
    assert not torch.allclose(a, p)
    # And the difference is exactly the background: `all` leaves no row at its original value.
    assert "orig" not in _provenance(a).values()
    assert "orig" in _provenance(p).values()


def test_probe_with_the_full_correction_degenerates_to_all():
    """Why run_steering.py refuses `probe` + `--correct-selection all` at parse time: with
    every row repaired there is nothing left to revert, so the cell is `all` under a name
    that would make the two look like a contrast."""
    a, _ = _run_override("all", corr_selection="all", n_correct=None, density=None)
    p, _ = _run_override("probe", corr_selection="all", n_correct=None, density=None)
    assert torch.allclose(a, p)


def test_masked_scope_writes_only_the_masked_rows():
    out, _ = _run("masked")
    assert out.shape[0] == T, "the default must still hand the override T rows"


def test_all_scope_writes_every_residue():
    out, _ = _run("all")
    assert out.shape[0] == L, "the push must cover every residue, not just the masked T"


def test_correction_reaches_only_n_correct_rows_chosen_from_L():
    m = 4
    out, got = _run("all", corr_selection="off_manifold", n_correct=m,
                    density=DENSITY_L)
    # §59.5's cost asymmetry inverted: correct_fn is CALLED on m rows, not on L and then
    # subset. If this ever regresses to calling it on all L, m<L stops being cheaper and
    # the whole point of choosing from the full protein is lost.
    assert got[0].shape[0] == m, f"correct_fn saw {got[0].shape[0]} rows, expected {m}"
    corrected = (out[:, 0] - STEER).round().long() == int(CORRECT)
    assert int(corrected.sum()) == m
    # off_manifold takes the HIGHEST density, i.e. the last m rows.
    assert corrected[-m:].all(), "off_manifold must repair the least protein-like rows"


def test_unchosen_rows_keep_the_steered_value():
    m = 4
    out, _ = _run("all", corr_selection="off_manifold", n_correct=m, density=DENSITY_L)
    untouched = (out[:, 0] - STEER).round().long() == 0
    assert int(untouched.sum()) == L - m
    # and NOT the original value: steered-but-uncorrected, never reverted.
    assert not torch.isclose(out[untouched][:, 0], torch.zeros(L - m)).any()


def test_both_ends_pick_opposite_rows():
    m = 4
    off, _ = _run("all", corr_selection="off_manifold", n_correct=m, density=DENSITY_L)
    on, _ = _run("all", corr_selection="on_manifold", n_correct=m, density=DENSITY_L)
    c_off = (off[:, 0] - STEER).round().long() == int(CORRECT)
    c_on = (on[:, 0] - STEER).round().long() == int(CORRECT)
    assert c_off[-m:].all() and c_on[:m].all()
    assert not (c_off & c_on).any(), "the two ends must be disjoint on a monotone density"


def test_targeted_rule_without_a_density_source_is_refused():
    with pytest.raises(ValueError, match="density source"):
        _run("all", corr_selection="off_manifold", n_correct=3, density=None)


def test_m_at_or_above_L_is_the_full_correction():
    out, got = _run("all", corr_selection="off_manifold", n_correct=L, density=DENSITY_L)
    assert got[0].shape[0] == L
    assert ((out[:, 0] - STEER).round().long() == int(CORRECT)).all()
