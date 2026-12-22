"""The composite selector's endpoints must BE the two rules it combines.

`--mask-selection composite` is only worth running as a lambda sweep because its
endpoints reproduce the existing arms: lambda=0 is `relatedness` and a large lambda is
`off_manifold`. That is what makes every composite cell paired with two cells already on
disk instead of a third unpaired arm, so it is a property to pin, not a comment to trust.

Everything here runs without ESM or the GLP: a stub steerer returns fixed hidden states,
the "steering vector" and the "density" are chosen so the two rankings are known in
advance and, deliberately, point at DIFFERENT residues -- which is the case the composite
exists for and the case where a sign slip would otherwise pass unnoticed.
"""
from collections import Counter

import torch

from scripts.run_steering import masked_gibbs_generate


class _StubTokenizer:
    mask_token_id = 32

    def convert_ids_to_tokens(self, i):
        return "ACDEFGHIKLMNPQRSTVWY"[int(i) % 20]


class _StubSteerer:
    """Returns a FIXED hidden state per position, so the rankings are deterministic."""

    def __init__(self, hidden_rows):
        self.tokenizer = _StubTokenizer()
        self.H = hidden_rows                      # (L, d)
        self.valid_aa_ids = torch.arange(20)
        self.rounds = []

    def forward(self, token_ids, attn_mask, override=None):
        n = token_ids.shape[1]
        if override is None:
            masked = (token_ids[0, 1:n - 1] == self.tokenizer.mask_token_id)
            if masked.any():
                self.rounds.append(sorted(masked.nonzero().flatten().tolist()))
        hidden = torch.zeros(1, n, self.H.shape[1])
        hidden[0, 1:n - 1, :] = self.H
        return torch.zeros(1, n, 33), hidden


#: 6 residues in 2-D, ordered by their ANGLE to v = [1, 0]: cosine is scale-invariant, so
#: rows that differ only in magnitude all score +-1 and the ranking is a coin flip between
#: ties. Each row here has a distinct cosine (1.00, 0.89, 0.71, 0.45, 0.20, 0.00), which is
#: what makes the expected selections below well defined at all.
HID = torch.tensor([[1.0, 0.0],      # 0: most aligned with v -> relatedness LAST
                    [2.0, 1.0],      # 1
                    [1.0, 1.0],      # 2
                    [1.0, 2.0],      # 3
                    [1.0, 5.0],      # 4
                    [0.0, 1.0]])     # 5: least aligned      -> relatedness FIRST
#: density: highest for residue 0, descending -- the reverse of the relatedness order, as
#: the two rules are on real residues (Spearman -0.446, top-4 overlap at chance).
DENS = torch.tensor([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])


def _run(selection, sel_lambda=1.0, n_mutations=2, seed=0):
    steerer = _StubSteerer(HID)
    init = torch.zeros(1, HID.shape[0] + 2, dtype=torch.long)
    masked_gibbs_generate(
        steerer, init,
        steer_fn=lambda a: a, correct_fn=lambda a: a,
        mask_fraction=0.5, n_rounds=1, stabilize_tol=0.0,
        sample_mode="multinomial", temperature=1.0,
        generator=torch.Generator().manual_seed(seed), device="cpu",
        selection=selection, n_mutations=n_mutations,
        score_vec=torch.tensor([1.0, 0.0]),
        density_fn=lambda a: DENS[: a.shape[0]],
        sel_lambda=sel_lambda,
    )
    return steerer.rounds[0]


def test_lambda_zero_is_relatedness():
    assert _run("composite", sel_lambda=0.0) == _run("relatedness")
    assert _run("composite", sel_lambda=0.0) == [4, 5], "should mask the most opposed"


def test_large_lambda_is_off_manifold():
    assert _run("composite", sel_lambda=1e6) == _run("off_manifold")
    assert _run("composite", sel_lambda=1e6) == [0, 1], "should mask the least typical"


def test_lambda_moves_the_selection_toward_the_prior():
    """The knob has to actually travel between the two rules.

    NOT asserted here: that a middling lambda picks neither extreme. With two exactly
    reversed rankings every residue's rank sum is identical, so what a middling lambda
    picks is a tie-break, not a property of the design -- on real residues the two are
    only anti-correlated (-0.446), not reversed. Testing it on synthetic data would be
    testing arithmetic chosen to make it pass.
    """
    off = set(_run("off_manifold"))
    assert len(set(_run("composite", sel_lambda=0.0)) & off) < \
        len(set(_run("composite", sel_lambda=1e6)) & off)


def test_budget_is_identical_to_the_rules_it_combines():
    """Matched edit budget is the whole basis of the comparison: same k, different k."""
    for lam in (0.0, 0.5, 1.0, 1e6):
        assert len(_run("composite", sel_lambda=lam, n_mutations=3)) == 3


def test_rank_fn_reports_where_the_picks_landed():
    seen = []
    steerer = _StubSteerer(HID)
    masked_gibbs_generate(
        steerer, torch.zeros(1, HID.shape[0] + 2, dtype=torch.long),
        steer_fn=lambda a: a, correct_fn=lambda a: a,
        mask_fraction=0.5, n_rounds=1, stabilize_tol=0.0,
        sample_mode="multinomial", temperature=1.0,
        generator=torch.Generator().manual_seed(0), device="cpu",
        selection="composite", n_mutations=2,
        score_vec=torch.tensor([1.0, 0.0]),
        density_fn=lambda a: DENS[: a.shape[0]],
        sel_lambda=0.0,
        rank_fn=lambda r, p, d: seen.append((p, d)),
    )
    assert len(seen) == 1
    prop, dens = seen[0]
    # lambda=0 picks the two most opposed residues, i.e. the top of the property axis
    # and, because the two rankings are opposed here, the bottom of the density axis.
    assert prop > 0.8, f"property rank should be near 1.0, got {prop}"
    assert dens < 0.2, f"density rank should be near 0.0, got {dens}"
