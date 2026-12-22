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


def test_heldout_proteins_are_disjoint_and_stripped():
    """Stage C's target set: no overlap with what the explainer sees, and no answers.

    An overlap would have the simulator predict activations that were printed in the
    prompt that produced the description, which scores recall of the prompt. A surviving
    `concepts_at_marked_residues` would hand the simulator the concept outright. Both
    would look like a strong result, so both are pinned here rather than in review.
    """
    import pandas as pd

    from scripts.autointerp_localization import BANDS, bundle_unit

    n_prot, L = 100, 12
    rng = np.random.default_rng(0)
    # distinct per-protein peaks, so the band offsets land on different proteins
    v = np.concatenate([np.full(L, 1.0 - i / n_prot) for i in range(n_prot)])
    spans = pd.DataFrame({"start": np.arange(n_prot) * L,
                          "end": (np.arange(n_prot) + 1) * L,
                          "sequence": ["ACDEFGHIKLMN"] * n_prot})
    labels = (rng.random((n_prot * L, 3)) < 0.3).astype(np.uint8)
    meta = pd.DataFrame({"Entry": [f"P{i:05d}" for i in range(n_prot)],
                         "Protein names": ["x"] * n_prot})

    shown, held = bundle_unit(v, spans, labels, ["Domain_A", "Domain_B", "Region_C"],
                              meta, ["Protein names"], per_band=2, window=11,
                              mark_frac=0.7, props=None, heldout_per_band=4)
    assert len(shown) == 2 * len(BANDS)
    assert len(held) == 4 * len(BANDS)
    assert not ({p["accession"] for p in shown} & {p["accession"] for p in held})
    assert len({p["accession"] for p in held}) == len(held)      # no internal repeats

    for p in held:
        assert "marked_positions_1idx" not in p
        assert "concepts_at_marked_residues" not in p
        # the truth the scorer needs must survive the stripping
        assert p["window_activations_normalized"] and "max_activation_normalized" in p
    # both subsets exist and are balanced, so selection never eats the whole set
    counts = {s: sum(p["split"] == s for p in held) for s in ("select", "report")}
    assert counts == {"select": 2 * len(BANDS), "report": 2 * len(BANDS)}

    # 0 reproduces the pre-Stage-C bundle exactly
    shown0, held0 = bundle_unit(v, spans, labels, ["Domain_A", "Domain_B", "Region_C"],
                                meta, ["Protein names"], per_band=2, window=11,
                                mark_frac=0.7, props=None, heldout_per_band=0)
    assert held0 == [] and shown0 == shown

    # extra shown proteins leave the held-out set byte-identical (they are drawn after
    # it), add only to the requested bands, and never overlap anything
    shownx, heldx = bundle_unit(v, spans, labels, ["Domain_A", "Domain_B", "Region_C"],
                                meta, ["Protein names"], per_band=2, window=11,
                                mark_frac=0.7, props=None, heldout_per_band=4,
                                extra_per_band=5)
    assert heldx == held
    assert shownx[:len(shown)] == shown
    extra = shownx[len(shown):]
    assert len(extra) == 10 and all(p.get("extra") for p in extra)
    assert {p["band"] for p in extra} == {"top", "high"}
    accs = [p["accession"] for p in shownx + heldx]
    assert len(accs) == len(set(accs))
    for p in extra:          # shown rows keep the explainer's fields
        assert "marked_positions_1idx" in p and "split" not in p


    # A SMALL CORPUS UNDER-FILLS THE LAST BAND, quietly. `inactive` starts at 90% of the
    # corpus, so per_band + heldout_per_band = 6 needs >= 6 proteins in the final 10%,
    # i.e. >= 60 proteins. Below that the bundle is simply shorter -- it does not
    # duplicate or crash. Pinned because the 650M test split has 2416 proteins and the
    # smoke configs have a handful, so this only ever bites on a smoke run.
    small = pd.DataFrame({"start": np.arange(20) * L, "end": (np.arange(20) + 1) * L,
                          "sequence": ["ACDEFGHIKLMN"] * 20})
    sh_s, he_s = bundle_unit(v[:20 * L], small, labels[:20 * L],
                             ["Domain_A", "Domain_B", "Region_C"],
                             meta.iloc[:20], ["Protein names"], per_band=2, window=11,
                             mark_frac=0.7, props=None, heldout_per_band=4)
    assert len(he_s) < 4 * len(BANDS)
    assert len({p["accession"] for p in sh_s} & {p["accession"] for p in he_s}) == 0


def test_circular_null_prices_protein_clustered_labels():
    """Activation = per-protein level + noise, labels = whole proteins, NO relation.
    The residue-shuffle null is far too narrow for that (anti-conservative); the
    circular null keeps the protein blocks and is about as wide as the real spread."""
    import numpy as np
    import torch

    from scripts.autointerp_localization import global_auc_torch

    rng = np.random.default_rng(0)
    P, L = 200, 50
    N = P * L
    gen = torch.Generator().manual_seed(0)
    real, sd = [], {"residue": [], "circular": []}
    for rep in range(30):
        v = torch.tensor(np.repeat(rng.normal(size=P), L) + 0.1 * rng.normal(size=N),
                         dtype=torch.float32)
        lab = np.zeros((N, 1), np.float32)
        for p in rng.choice(P, 5, replace=False):
            lab[p * L:(p + 1) * L] = 1
        lab_t = torch.tensor(lab)
        npos = lab_t.sum(0).double()
        for kind in sd:
            auc, nulls = global_auc_torch(v, lab_t, npos, 20, gen, null_kind=kind)
            sd[kind].append(nulls[:, 0].std())
        real.append(auc[0])
    spread = np.std(real)
    assert np.mean(sd["residue"]) < 0.2 * spread       # residue null: ~9x too narrow
    assert 0.5 * spread < np.mean(sd["circular"]) < 2 * spread


def test_top_protein_dump_is_contiguous_ranks():
    import pandas as pd

    from scripts.autointerp_localization import top_protein_accessions

    L = 5
    peaks = np.array([0.2, 0.9, 0.5, 0.7, 0.1])
    v = np.repeat(peaks, L)
    spans = pd.DataFrame({"start": np.arange(5) * L, "end": (np.arange(5) + 1) * L})
    meta = pd.DataFrame({"Entry": ["A", "B", "C", "D", "E"]})
    got = top_protein_accessions(v, spans, meta, 3)
    assert [g["accession"] for g in got] == ["B", "D", "C"]
