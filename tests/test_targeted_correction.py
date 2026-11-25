"""§59: `--correct-selection` / `--n-correct` — WHERE the correction is applied.

Every rule in §44 chooses where to EDIT. This one chooses where to REPAIR: the T steered
positions are ranked by the prior's score of the STEERED state, and only `n_correct` of
them get `correct_fn`. The rest stay at `steer_fn`'s output — steered but uncorrected.

Four things the obvious implementation gets wrong, one test each:

1. **The identity.** `n_correct >= T` must leave the result bit-identical to the pre-§59
   path, or every existing run's reproducibility claim dies quietly. §43's own identity
   smoke (GPS-2's m=1.0) caught a real bug; this is the same discipline.
2. **Which end.** `off_manifold` repairs the LEAST protein-like steered positions (highest
   density_fn), `on_manifold` its mirror. Getting this backwards would invert the
   experiment's conclusion while looking perfectly healthy.
3. **The unchosen positions keep the STEERED value, not the original.** If they silently
   reverted to `acts`, the arm would be a partial-steering control rather than a
   partial-correction one — a different experiment with the same name.
4. **It ranks the steered state, not the pre-steering state.** `--mask-selection
   off_manifold` ranks `density_fn(acts)`; this must rank `density_fn(steer_fn(acts))`.
   With a steer_fn that reorders which position is worst, the two pick differently.

No GLP and no ESM: density_fn is a callback, so a hand-crafted score makes the intended
positions unambiguous (same approach as test_masked_gibbs_selection / test_edit_price).
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "scripts", ROOT / "InterPLM"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_steering as rs  # noqa: E402
from tests.test_masked_gibbs_selection import _FakeSteerer, _FakeTok  # noqa: E402

L, VOCAB, D = 8, 23, 4
T = 4  # masked positions per round


def _tokens():
    tokens = torch.zeros(1, L + 2, dtype=torch.long)
    tokens[0, 0], tokens[0, -1] = _FakeTok.cls_token_id, _FakeTok.eos_token_id
    return tokens


def _steerer():
    logits = torch.full((1, L + 2, VOCAB), -10.0)
    logits[:, :, 0] = 10.0
    return _FakeSteerer(logits, torch.zeros(1, L + 2, D))


def _run(corr_selection, n_correct, density, steer_add=100.0, correct_add=1.0, seed=0):
    """One round; returns the (T, D) tensor actually written into the override.

    `steer_fn` adds `steer_add`, `correct_fn` adds a further `correct_add`, so a position's
    value says exactly what happened to it: steered-only vs steered-and-corrected.
    """
    seen = []

    def diag(round_idx, clamped, corrected):
        seen.append(corrected.clone())

    rs.masked_gibbs_generate(
        _steerer(), _tokens(),
        steer_fn=lambda a: a + steer_add,
        correct_fn=lambda a: a + correct_add,
        mask_fraction=T / L, n_rounds=1, stabilize_tol=0.0,
        sample_mode="argmax", temperature=1.0,
        generator=torch.Generator().manual_seed(seed), device="cpu",
        selection="random",
        density_fn=lambda a: density.clone(),
        diag_fn=diag,
        corr_selection=corr_selection, n_correct=n_correct)
    assert len(seen) == 1
    return seen[0]


# Position i gets density i, so the highest-density (least protein-like) are the LAST ones.
DENSITY = torch.arange(float(T))


def _corrected_mask(out, steer_add=100.0, correct_add=1.0):
    """True where the correction was applied (value carries the extra `correct_add`)."""
    return (out[:, 0] - steer_add).round().long() == int(correct_add)


def test_identity_when_correcting_all():
    """n_correct >= T is the pre-§59 path, bit for bit — and so is corr_selection='all'."""
    base = _run("all", None, DENSITY)
    for n in (T, T + 1, 99):
        for rule in ("off_manifold", "on_manifold", "random"):
            out = _run(rule, n, DENSITY)
            assert torch.equal(out, base), f"{rule} n_correct={n} is not the identity"
    assert _corrected_mask(base).all(), "the baseline must correct every position"


def test_off_manifold_repairs_the_worst_steered_positions():
    out = _run("off_manifold", 2, DENSITY)
    got = set(torch.nonzero(_corrected_mask(out)).flatten().tolist())
    assert got == {T - 2, T - 1}, f"expected the two highest-density positions, got {got}"


def test_on_manifold_is_the_mirror():
    out = _run("on_manifold", 2, DENSITY)
    got = set(torch.nonzero(_corrected_mask(out)).flatten().tolist())
    assert got == {0, 1}, f"expected the two lowest-density positions, got {got}"
    off = set(torch.nonzero(_corrected_mask(_run("off_manifold", 2, DENSITY)))
              .flatten().tolist())
    assert got.isdisjoint(off), "the two ends must not pick the same positions"


def test_uncorrected_positions_keep_the_steered_value():
    """Not the original: this is a partial-CORRECTION arm, not partial steering."""
    out = _run("off_manifold", 1, DENSITY)
    uncorrected = out[~_corrected_mask(out)]
    assert torch.allclose(uncorrected, torch.full_like(uncorrected, 100.0)), \
        "unchosen positions must carry steer_fn's output, not the raw activation"
    assert _corrected_mask(out).sum().item() == 1


def test_ranks_the_steered_state_not_the_original():
    """The whole point of §59: density is read AFTER steering.

    `density_fn` here returns a fixed vector, so to separate the two the test asserts the
    call actually receives the steered tensor.
    """
    seen = {}

    def density(a):
        seen["value"] = a.clone()
        return DENSITY.clone()

    rs.masked_gibbs_generate(
        _steerer(), _tokens(),
        steer_fn=lambda a: a + 100.0, correct_fn=lambda a: a + 1.0,
        mask_fraction=T / L, n_rounds=1, stabilize_tol=0.0,
        sample_mode="argmax", temperature=1.0,
        generator=torch.Generator().manual_seed(0), device="cpu",
        selection="random", density_fn=density,
        corr_selection="off_manifold", n_correct=2)
    assert "value" in seen, "the density callback was never called"
    assert torch.allclose(seen["value"], torch.full_like(seen["value"], 100.0)), \
        "density must be scored on the STEERED activation, not the pre-steering one"


def test_random_control_corrects_the_right_number():
    """The dose control: same m, positions chosen by the loop's own RNG."""
    for m in (1, 2, 3):
        out = _run("random", m, DENSITY)
        assert _corrected_mask(out).sum().item() == m
