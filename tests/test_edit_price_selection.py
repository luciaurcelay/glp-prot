"""GPS-L: `--mask-selection edit_price` / `edit_price_hi` and the paired estimator under it.

Three things the obvious implementation gets wrong, each pinned by one test:

1. The price of an edit is the SIGN of a difference between two nearby points, so the two
   terms must share their (t, eps) draw. With independent draws the identity edit — the
   alpha=0 control — scores a nonzero, randomly-signed price at every position.
2. Which end of the axis is masked. `edit_price` is the CHEAP end (the "property and prior
   agree" hypothesis), `edit_price_hi` its mirror.
3. At alpha=0 `steer_fn` IS the identity, so every price is exactly zero and `argsort`
   would hand back 0,1,2,...,T — turning the control arm into an N-terminus artefact. The
   rule has to fall back to a uniform draw and say so, the same way the `gain` family does.

No GLP and no ESM: the loop takes `price_fn` as a callback, so a hand-crafted price vector
makes the intended positions unambiguous (same approach as test_masked_gibbs_selection).
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "scripts", ROOT / "InterPLM"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_steering as rs  # noqa: E402
from glp_plm.diffusion import flow_matching as fm  # noqa: E402
from tests.test_masked_gibbs_selection import _FakeSteerer, _FakeTok  # noqa: E402

L, VOCAB, D = 8, 23, 4


def _tokens():
    tokens = torch.zeros(1, L + 2, dtype=torch.long)
    tokens[0, 0], tokens[0, -1] = _FakeTok.cls_token_id, _FakeTok.eos_token_id
    return tokens


def _steerer():
    # Every position's argmax is id 0 ('A'), so resampling never changes a letter and the
    # test reads WHICH positions were picked off site_fn rather than off the sequence.
    logits = torch.full((1, L + 2, VOCAB), -10.0)
    logits[:, :, 0] = 10.0
    return _FakeSteerer(logits, torch.zeros(1, L + 2, D))


def _run(selection, price, n_rounds=1, seed=0):
    """Returns (masked positions per round, rounds flagged structurally degenerate)."""
    sites, degen = [], []
    rs.masked_gibbs_generate(
        _steerer(), _tokens(),
        steer_fn=lambda a: a, correct_fn=lambda a: a,
        mask_fraction=2 / L, n_rounds=n_rounds, stabilize_tol=0.0,
        sample_mode="argmax", temperature=1.0,
        generator=torch.Generator().manual_seed(seed), device="cpu",
        selection=selection,
        price_fn=lambda a: price.clone(),
        site_fn=lambda r, pos: sites.append(sorted(int(p) for p in pos)),
        degen_fn=lambda r: degen.append(r),
    )
    return sites, degen


# A price vector whose cheap and expensive ends are both unambiguous and neither is at the
# sequence start — so a rule that silently fell back to argsort-on-constant would fail.
PRICE = torch.tensor([0.5, 0.4, 0.9, -0.2, 0.3, 1.0, -0.1, 0.6])
CHEAPEST_2 = [3, 6]          # -0.2, -0.1
DEAREST_2 = [2, 5]           # 0.9, 1.0


def test_edit_price_masks_the_cheapest_edits():
    sites, degen = _run("edit_price", PRICE)
    assert sites == [CHEAPEST_2]
    assert degen == []


def test_edit_price_hi_masks_the_most_expensive_edits():
    sites, degen = _run("edit_price_hi", PRICE)
    assert sites == [DEAREST_2]
    assert degen == []


def test_flat_price_falls_back_to_a_uniform_draw_and_records_it():
    """The alpha=0 condition. A deterministic argsort on a constant key would mask the same
    first k positions every round, so the discriminating assertion is that 20 rounds cover
    MORE than k distinct residues."""
    rounds = 20
    sites, degen = _run("edit_price", torch.zeros(L), n_rounds=rounds, seed=1)
    assert degen == list(range(rounds)), "every flat round must be recorded as degenerate"
    covered = {p for r in sites for p in r}
    assert len(covered) > 2, f"uniform fallback never varied its draw: {sorted(covered)}"


def test_price_rules_are_the_registry_and_the_cli_agrees():
    """The guard that keeps a new rule from being half-wired: PRICE_RULES is what the loop
    branches on, and a name in one place but not the other fails silently as `random`."""
    assert rs.PRICE_RULES == {"edit_price", "edit_price_hi"}
    assert rs.PRICE_RULES.isdisjoint(rs.GAIN_RULES)


# --- the paired estimator itself -------------------------------------------------------

class _Scaler:
    """Identity scaler: this file tests the estimator's noise handling, not standardization."""

    @staticmethod
    def standardize(x):
        return x


def _model(z, t):
    """Deterministic, non-trivial in both arguments, so a nonzero delta is detectable."""
    return torch.tanh(z) * (1.0 + t.unsqueeze(-1))


def test_identity_edit_prices_exactly_zero_under_common_random_numbers():
    acts = torch.randn(16, D)
    dl = fm.paired_loss_delta(_model, _Scaler, acts, acts.clone(), n_repeats=4,
                              generator=torch.Generator().manual_seed(0))
    assert dl.shape == (16,)
    assert torch.equal(dl, torch.zeros(16)), (
        "the identity edit must price at exactly 0, not approximately: alpha=0's "
        f"degeneracy test keys on it. Got max |dL| = {dl.abs().max():.3e}")


def test_independent_draws_would_not_give_zero():
    """Why the pairing is load-bearing: the same identity edit measured with two separate
    `per_sample_loss` calls prices nonzero at every position, with a random sign."""
    acts = torch.randn(16, D)
    g = torch.Generator().manual_seed(0)
    a = fm.per_sample_loss(_model, _Scaler, acts, n_repeats=4, generator=g)
    b = fm.per_sample_loss(_model, _Scaler, acts, n_repeats=4, generator=g)
    naive = b - a
    assert naive.abs().max() > 1e-3, "noise too small to make the point; raise d or lower n_repeats"
    assert (naive < 0).any() and (naive > 0).any(), "unpaired noise should scatter in sign"


def test_paired_delta_is_signed_and_shape_checked():
    acts = torch.randn(32, D)
    g = torch.Generator().manual_seed(0)
    up = fm.paired_loss_delta(_model, _Scaler, acts, acts * 1.5, n_repeats=8, generator=g)
    down = fm.paired_loss_delta(_model, _Scaler, acts * 1.5, acts, n_repeats=8, generator=g)
    # Not an exact antisymmetry (each call draws its own (t, eps)), but the sign must flip.
    assert up.mean() * down.mean() < 0, f"up {up.mean():.4f} down {down.mean():.4f}"
    try:
        fm.paired_loss_delta(_model, _Scaler, acts, acts[:4], generator=g)
    except ValueError as exc:
        assert "matching shapes" in str(exc)
    else:
        raise AssertionError("mismatched shapes must raise, not broadcast")
