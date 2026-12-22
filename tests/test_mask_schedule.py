"""The masking schedule, tested without ESM.

`masked_gibbs_generate` is the one place where "with replacement" vs "without
replacement" is decided, and that choice is not a tuning knob: drawing from all L
every round makes the loop a Gibbs chain that mixes away from the starting protein
(the measured start-independent foldability fixed point), while drawing from the
not-yet-resampled pool makes it a bounded one-pass edit. These tests pin the
coverage arithmetic of both, and that the default is byte-identical to what the
loop did before the flag existed.

The real loop needs ESM + the GLP; here a stub steerer records which positions each
round masked, which is the only thing under test.
"""
from collections import Counter

import pytest
import torch

from scripts.run_steering import masked_gibbs_generate


class _StubTokenizer:
    mask_token_id = 32

    def convert_ids_to_tokens(self, i):  # single id -> single letter
        return "ACDEFGHIKLMNPQRSTVWY"[int(i) % 20]


class _StubSteerer:
    """Minimal stand-in: records the masked positions per round, returns flat logits.

    Hidden size and vocab are tiny; the loop only ever indexes them, and `valid_aa_ids`
    is what `_sample_positions` restricts to.
    """

    def __init__(self, length, hidden=8, vocab=33):
        self.tokenizer = _StubTokenizer()
        self.length = length
        self.hidden = hidden
        self.vocab = vocab
        self.valid_aa_ids = torch.arange(20)
        self.rounds = []  # list of sorted 0-indexed interior positions per round

    def forward(self, token_ids, attn_mask, override=None):
        n = token_ids.shape[1]
        if override is None:
            # a mask token in the interior marks this round's selection; the loop calls
            # forward(override=None) first, so that is where we read the schedule off
            masked = (token_ids[0, 1:n - 1] == self.tokenizer.mask_token_id)
            if masked.any():
                self.rounds.append(sorted(masked.nonzero().flatten().tolist()))
        logits = torch.zeros(1, n, self.vocab)
        hidden = torch.zeros(1, n, self.hidden)
        return logits, hidden


def _run(length, n_rounds, mask_fraction, no_revisit, seed=0, selection="random"):
    steerer = _StubSteerer(length)
    init = torch.zeros(1, length + 2, dtype=torch.long)
    masked_gibbs_generate(
        steerer, init,
        steer_fn=lambda a: a, correct_fn=lambda a: a,
        mask_fraction=mask_fraction, n_rounds=n_rounds, stabilize_tol=0.0,
        sample_mode="multinomial", temperature=1.0,
        generator=torch.Generator().manual_seed(seed), device="cpu",
        selection=selection, no_revisit=no_revisit,
    )
    return steerer.rounds


def test_without_replacement_covers_every_position_exactly_once():
    """10 rounds x 10% = every position once, none twice (Zhang et al. App. A)."""
    rounds = _run(length=100, n_rounds=10, mask_fraction=0.10, no_revisit=True)
    assert len(rounds) == 10
    counts = Counter(p for r in rounds for p in r)
    assert set(counts) == set(range(100)), "some position was never resampled"
    assert set(counts.values()) == {1}, "some position was resampled twice"


def test_without_replacement_stops_once_the_pool_is_empty():
    """n_rounds past 1/mask_fraction is inert, not a second pass over the protein."""
    rounds = _run(length=100, n_rounds=30, mask_fraction=0.10, no_revisit=True)
    assert len(rounds) == 10, "the loop kept going after every position was used"
    counts = Counter(p for r in rounds for p in r)
    assert set(counts.values()) == {1}


def test_without_replacement_handles_a_ragged_final_round():
    """L not divisible by the per-round budget: the last round takes what is left."""
    rounds = _run(length=37, n_rounds=20, mask_fraction=0.10, no_revisit=True)
    counts = Counter(p for r in rounds for p in r)
    assert set(counts) == set(range(37))
    assert set(counts.values()) == {1}
    assert sum(len(r) for r in rounds) == 37


def test_with_replacement_revisits_and_misses():
    """The default: ~3 passes per position over 30 rounds, and ~0.9^30 never touched.

    This is the schedule every run before 2026-10-14 used, and the arithmetic here is
    why the loop behaves as a Markov chain rather than an edit.
    """
    rounds = _run(length=100, n_rounds=30, mask_fraction=0.10, no_revisit=False)
    assert len(rounds) == 30
    counts = Counter(p for r in rounds for p in r)
    assert sum(counts.values()) == 300
    assert max(counts.values()) > 1, "expected at least one position rewritten twice"
    never = 100 - len(counts)
    assert never > 0, "expected some position never resampled (0.9^30 = 4.2%)"


def test_default_draw_is_unchanged_by_the_flag_machinery():
    """no_revisit=False must consume the RNG exactly as the pre-flag loop did.

    The flag added a `cand` indirection to every selection branch. With the full pool
    `cand` is `arange(L)`, so `randperm(cand.numel())` is literally `randperm(L)` and
    the stream is untouched — which is what lets existing runs reproduce. Only round 1
    is checked against a fresh generator: the loop shares this generator with token
    sampling (`_sample_positions`), so later rounds depend on how many draws the
    sampler took in between and reconstructing them here would test the stub, not the
    schedule. Determinism across the whole run is covered separately.
    """
    g = torch.Generator().manual_seed(0)
    first = sorted(torch.randperm(100, generator=g)[:10].tolist())
    assert _run(length=100, n_rounds=5, mask_fraction=0.10, no_revisit=False, seed=0)[0] == first


@pytest.mark.parametrize("no_revisit", [False, True])
def test_schedule_is_deterministic_given_the_seed(no_revisit):
    a = _run(length=100, n_rounds=10, mask_fraction=0.10, no_revisit=no_revisit, seed=7)
    b = _run(length=100, n_rounds=10, mask_fraction=0.10, no_revisit=no_revisit, seed=7)
    assert a == b
    c = _run(length=100, n_rounds=10, mask_fraction=0.10, no_revisit=no_revisit, seed=8)
    assert a != c, "different seeds gave the same schedule"


@pytest.mark.parametrize("selection", ["random", "confidence"])
def test_flag_is_orthogonal_to_the_selection_rule(selection):
    """--mask-without-replacement changes the pool, not the ranking rule.

    'confidence' ranks by model endorsement; under the flag it must rank only among
    positions still pending, and still exhaust the protein exactly once.
    """
    rounds = _run(length=50, n_rounds=10, mask_fraction=0.20, no_revisit=True,
                  selection=selection)
    counts = Counter(p for r in rounds for p in r)
    assert set(counts) == set(range(50))
    assert set(counts.values()) == {1}
