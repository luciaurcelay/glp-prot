"""The ranking metrics behind concept localization, checked against sklearn and a null.

Why these four tests and not others: the metric itself is the claim. If `rank_metrics`
disagrees with `roc_auc_score` the localization numbers are simply wrong, and the tie
test is load-bearing -- activations are stored fp16, so ties are common, and ordinal ranks
would leak a residue's sequence position into its AUC (measured: a permutation null at
0.384 instead of 0.5 for a concept in the protein's first half).

CPU only, no model and no GPU: the GPU path is checked by equality against the numpy one.
"""
import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.autointerp_localization import (global_auc_torch, mid_ranks_torch,
                                             rank_metrics)


def test_auc_and_ap_match_sklearn():
    rng = np.random.default_rng(0)
    L, C = 160, 6
    v = rng.normal(size=L)
    y = (rng.random((L, C)) < 0.15).astype(np.uint8)
    y[:, 0] = 0                                  # absent -> undefined
    y[:, 1] = 1                                  # covers everything -> undefined
    auc, ap = rank_metrics(v, y)
    assert np.isnan(auc[0]) and np.isnan(auc[1])
    for c in range(2, C):
        assert auc[c] == pytest.approx(roc_auc_score(y[:, c], v), abs=1e-12)
        assert ap[c] == pytest.approx(average_precision_score(y[:, c], v), abs=1e-12)


def test_ties_are_mid_ranked_like_sklearn():
    """fp16 storage makes exact ties common; they must not be broken by index."""
    rng = np.random.default_rng(1)
    L = 200
    v = np.round(rng.normal(size=L), 1).astype(np.float16).astype(np.float32)
    assert len(np.unique(v)) < L // 2, "test needs a tie-heavy vector"
    y = (rng.random((L, 4)) < 0.2).astype(np.uint8)
    auc, _ = rank_metrics(v, y)
    for c in range(4):
        assert auc[c] == pytest.approx(roc_auc_score(y[:, c], v), abs=1e-12)


def test_perfect_and_permuted_localization():
    L = 120
    y = np.zeros((L, 1), np.uint8); y[40:50] = 1
    v = np.zeros(L); v[40:50] = 5.0              # all ties outside the concept
    assert rank_metrics(v, y)[0][0] == pytest.approx(1.0)
    assert rank_metrics(-v, y)[0][0] == pytest.approx(0.0)

    # the null of a permuted ranking is 0.5 -- this is what ordinal ranks broke
    rng = np.random.default_rng(2)
    nulls = [rank_metrics(v[rng.permutation(L)], y, want_ap=False)[0][0]
             for _ in range(2000)]
    assert np.mean(nulls) == pytest.approx(0.5, abs=0.01)


def test_torch_paths_match_numpy():
    from scipy.stats import rankdata

    rng = np.random.default_rng(3)
    N, C = 500, 5
    v = np.round(rng.normal(size=N), 1).astype(np.float32)      # with ties
    y = (rng.random((N, C)) < 0.2).astype(np.uint8)

    assert np.allclose(mid_ranks_torch(torch.from_numpy(v)).numpy(),
                       rankdata(v, method="average"))

    labels_t = torch.from_numpy(y.astype(np.float32))
    auc_t, nulls = global_auc_torch(torch.from_numpy(v), labels_t,
                                    labels_t.sum(0).double(), n_perm=3,
                                    gen=torch.Generator().manual_seed(0))
    auc_np, _ = rank_metrics(v, y, want_ap=False)
    assert np.allclose(auc_t, auc_np, atol=1e-6)
    assert len(nulls) == 3 and np.all(nulls <= 1.0)
