"""`--density-shared-t` must change the estimator and nothing else (§72 -> §76).

Three things are guarded, in the order they can break:

1. **The default path is byte-identical to the pre-flag code.** Every steering run on disk
   used the per-position estimator, and §43's prescreen taught that an identity smoke on a
   "m=1.0 reproduces the parent" claim catches real bugs. The old body is reproduced inline
   here and must agree bit-for-bit, which also pins the order of generator consumption
   (t before eps) -- a reordering would silently reshuffle every existing run's RNG stream.
2. **`shared_t=True` really shares t.** Checked against `_loss_at` called with one scalar t
   broadcast, on the same seed, rather than by eyeballing the variance.
3. **It is the same ranking, at lower variance.** The §72 result in miniature: with a
   deterministic velocity field whose loss surface depends on position, the shared-t
   estimator's between-replicate Spearman must beat the per-position one.

No GPU and no trained prior: an oracle denoiser stands in for the model, so this runs
anywhere `torch` does.
"""

import torch
from scipy.stats import spearmanr

from glp_plm.diffusion import flow_matching as fm


class _IdentityScaler:
    """`per_sample_loss` only calls `.standardize`."""

    @staticmethod
    def standardize(x):
        return x


def _oracle(z, t):
    """A velocity field whose error is position-dependent AND timestep-dependent.

    Both parts are needed to reproduce §72's structure. The position term (i/L) is the
    between-position signal a selector is trying to read. The timestep term is what makes
    the ESTIMATOR matter at all: with a per-position t, each position is scored at a
    different point of the surface, which adds a systematic offset that differs by position
    and swamps the ranking; with one shared t every position takes the same offset and the
    ranking survives.

    A first version of this oracle ignored `t` (it returned the position bias alone), so
    the loss did not depend on t and the two estimators were identical up to noise -- the
    variance-reduction test then failed by a coin flip (rho 0.725 vs 0.734) while saying
    nothing about the real prior. The toy has to contain the effect for the test to be
    about anything.
    """
    L = z.shape[0]
    bias = torch.linspace(0.0, 1.0, L, device=z.device).unsqueeze(-1)
    t_term = t.reshape(-1, *([1] * (z.ndim - 1))) * 3.0
    return z * 0.0 + bias + t_term


def _old_per_sample_loss(model, scaler, acts_raw, n_repeats, device, generator):
    """The body of `per_sample_loss` BEFORE the flag was added, verbatim."""
    z0 = scaler.standardize(acts_raw.float().to(device))
    losses = []
    for _ in range(n_repeats):
        t = fm.sample_t(z0.shape[0], device=device, generator=generator)
        eps = torch.randn(z0.shape, device=device, generator=generator, dtype=z0.dtype)
        losses.append(fm._loss_at(model, z0, t, eps))
    return torch.stack(losses).mean(0).cpu()


def _acts(L=37, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(L, d, generator=g)


def test_default_path_is_byte_identical_to_pre_flag_code():
    acts = _acts()
    scaler = _IdentityScaler()
    for n_repeats in (1, 4, 8):
        g_old = torch.Generator().manual_seed(1234)
        g_new = torch.Generator().manual_seed(1234)
        old = _old_per_sample_loss(_oracle, scaler, acts, n_repeats, "cpu", g_old)
        new = fm.per_sample_loss(_oracle, scaler, acts, n_repeats=n_repeats,
                                 device="cpu", generator=g_new)
        assert torch.equal(old, new), (
            f"default path diverged from the pre-flag body at n_repeats={n_repeats}: "
            f"max |delta| = {(old - new).abs().max().item():.3e}")
        # the generator must also be left in the same state, or the REST of the run drifts
        assert torch.equal(torch.randn(4, generator=g_old),
                           torch.randn(4, generator=g_new)), \
            "generator consumption differs, so downstream draws would diverge"


def test_explicit_false_matches_default():
    acts = _acts()
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    a = fm.per_sample_loss(_oracle, _IdentityScaler(), acts, n_repeats=4, device="cpu",
                           generator=g1)
    b = fm.per_sample_loss(_oracle, _IdentityScaler(), acts, n_repeats=4, device="cpu",
                           generator=g2, shared_t=False)
    assert torch.equal(a, b)


def test_shared_t_uses_one_broadcast_timestep():
    acts = _acts()
    scaler = _IdentityScaler()
    g = torch.Generator().manual_seed(99)
    got = fm.per_sample_loss(_oracle, scaler, acts, n_repeats=1, device="cpu",
                             generator=g, shared_t=True)

    g_ref = torch.Generator().manual_seed(99)
    z0 = scaler.standardize(acts)
    t = fm.sample_t(1, generator=g_ref).expand(z0.shape[0])
    eps = torch.randn(z0.shape, generator=g_ref, dtype=z0.dtype)
    want = fm._loss_at(_oracle, z0, t, eps).cpu()

    assert torch.equal(got, want), "shared_t did not draw exactly one broadcast timestep"
    assert torch.unique(t).numel() == 1


def test_shared_t_is_the_same_ranking_with_less_variance():
    """§72's result in miniature: better replicate agreement, same underlying order."""
    acts = _acts(L=60, d=16, seed=3)
    scaler = _IdentityScaler()

    def replicates(shared, n=12, n_repeats=4):
        out = []
        for k in range(n):
            g = torch.Generator().manual_seed(500 + k)
            out.append(fm.per_sample_loss(_oracle, scaler, acts, n_repeats=n_repeats,
                                          device="cpu", generator=g, shared_t=shared))
        return torch.stack(out)

    per_pos, shared = replicates(False), replicates(True)
    rho_pp = float(torch.tensor(
        [spearmanr(per_pos[i], per_pos[i + 1]).statistic
         for i in range(0, per_pos.shape[0] - 1, 2)]).mean())
    rho_sh = float(torch.tensor(
        [spearmanr(shared[i], shared[i + 1]).statistic
         for i in range(0, shared.shape[0] - 1, 2)]).mean())
    assert rho_sh > rho_pp, (f"shared-t did not reduce ranking variance: "
                             f"rho {rho_sh:.3f} vs per-position {rho_pp:.3f}")
    # and it is the SAME ranking: the two estimators' many-draw means must agree
    assert spearmanr(per_pos.mean(0), shared.mean(0)).statistic > 0.9
