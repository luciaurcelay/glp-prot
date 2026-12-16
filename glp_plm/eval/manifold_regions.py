"""Manifold Region Discovery — Steps 1-4 core logic (region-level interpretation of
GLP meta-neurons, as opposed to the single-unit 1-D probing the paper already does).

We do NOT have InterPLM's own SAE-feature labels available, so nothing here depends
on them existing. Steering/causal validation is explicitly out of scope; this module
stops at semantic interpretation (clustering + stability + top-k example selection for
autointerp + an optional SAE-dictionary regression cross-check).

Pipeline (one call site each, in `scripts/`):
  0. discover_density_regions.py  -> boundary_of_typicality_mask() + density_ridge_clusters()
                                      + loss_barrier_distance() + topological_signature()
                                      (this module) — GLP-native, unsupervised discovery
                                      directly from the diffusion loss (GLP's own density
                                      estimate — the one signal InterPLM/raw-h can't
                                      provide). Independent of Step 2's neuron clustering
                                      (doesn't need it and can run without it); candidates
                                      from here still go through Step 3/3b like anything
                                      from Step 2 — this only PROPOSES, it doesn't validate.
  1. extract_manifold_regions.py   -> average_meta_neuron_bank()      (this module;
                                       `--source glp|sae|rawh` picks the arm)
  2. cluster_manifold_regions.py   -> fit_conditional_graph() + graph_embedding() +
                                       run_hdbscan() / grid_search()  (this module) —
                                       clusters NEURONS (columns of the Step-1 matrix)
                                       via their conditional co-activation graph, NOT
                                       proteins via raw activation distance. Run once
                                       per arm (glp/sae/rawh) for Step 2b's parallel
                                       validation and Step 3b's 3-arm comparison.
  3. bootstrap_manifold_stability.py -> bootstrap_stability()         (this module)
     validate_manifold_regions.py  -> pca_subspace_overlap() +
                                       shuffle_columns_independent() +
                                       held_out_generalization()      (this module)
  3b. project_and_fit_manifold.py  -> glp_plm.eval.manifold_shape (curve/loop/simplex/
                                       hierarchy fits) + path_plausibility()  (this
                                       module) for the GLP-diffusion-loss on-manifold
                                       check along a fitted path.
  4. prep_manifold_autointerp.py   -> top_k_activating()              (this module, method 1)
     regress_manifold_on_sae.py    -> cluster_activation_score() +
                                       glp_plm.eval.falsification.regress_on_sae_dict (method 3)
  compare_manifold_methods.py      -> cluster_activation_score() applied to two arms'
                                       stable clusters over the same proteins, for
                                       Step 2b's convergence/divergence comparison.

Method 2 (a ProteinCLIP/ProtST-style text bridge, NEURRATOR-style) is deliberately not
implemented here — it's flagged in the spec as the more expensive second generative
method, not a prerequisite for method 1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from glp_plm.eval.meta_neurons import meta_neuron_bank


# --------------------------------------------------------------------------- #
#  Step 0 — density-driven discovery (unsupervised, GLP-native). Proposes candidate
#  regions directly from GLP's own density estimate (diffusion loss) instead of
#  Step 2's neuron co-activation graph — the one signal InterPLM/raw-h cannot
#  provide, since neither has a density estimate at all. Independent of Step 2: can
#  run without it, and candidates from here still go through the same Step 3/3b
#  validation battery as anything Step 2 proposes — this section only PROPOSES.
# --------------------------------------------------------------------------- #
def boundary_of_typicality_mask(losses: np.ndarray, low_q: float = 0.4, high_q: float = 0.9
                                 ) -> np.ndarray:
    """Boolean mask over the INTERMEDIATE diffusion-loss band: neither very low
    (trivially typical — already the mode every method would find) nor very high
    (likely off-manifold/noise — the steering off-manifold diagnostic, PLAN §11 Part
    0, shows loss rises monotonically with distance from the manifold, so high loss
    there means "unrealistic," not "novel"). The band in between is where
    undiscovered-but-plausible structure would live. Quantile-based, not a fixed loss
    value, so one call works across blocks/u levels whose loss scale differs.

    Works identically whether `losses` came from real proteins or from activations
    sampled directly from GLP with no real data at all (`sampler.sample` followed by
    `flow_matching.per_sample_loss` on the result) — this function only sees the
    scores, not where they came from."""
    losses = np.asarray(losses, dtype=np.float64)
    lo, hi = np.quantile(losses, [low_q, high_q])
    return (losses > lo) & (losses < hi)


def density_ridge_clusters(X: np.ndarray, losses: np.ndarray, min_cluster_size: int,
                            min_samples: Optional[int] = None, low_loss_quantile: float = 0.5,
                            metric: str = "euclidean") -> Dict:
    """Density ridges/modes with NO co-activation criterion proposing them in advance
    (contrast Step 2, which fixes a neuron subspace first and only then looks at
    which proteins land where): keep the lowest-loss (highest-density)
    `low_loss_quantile` fraction of rows and HDBSCAN-cluster THOSE directly in the
    ambient meta-neuron space (`X`'s own columns, no neuron pre-selection). A stable
    density-connected component within the typical band is a candidate region — Step
    3/3b still has to validate it like any other candidate.

    Returns full-length labels aligned to `X`'s rows: -2 = excluded (loss above the
    threshold, not a density-ridge candidate), -1 = HDBSCAN noise within the typical
    band, >=0 = ridge cluster id."""
    losses = np.asarray(losses, dtype=np.float64)
    threshold = float(np.quantile(losses, low_loss_quantile))
    typical = losses <= threshold
    labels = np.full(len(losses), -2, dtype=int)
    if typical.sum() >= max(min_cluster_size, 2):
        res = run_hdbscan(X[typical], min_cluster_size, min_samples, metric=metric)
        labels[typical] = res.labels
    return {"labels": labels.tolist(), "loss_threshold": threshold,
            "n_typical": int(typical.sum()), "n_total": int(len(losses)),
            "n_clusters": int(len(set(l for l in labels if l >= 0)))}


def loss_barrier_distance(model, scaler, raw_acts: torch.Tensor, n_interp: int = 3,
                           n_repeats: int = 2, device: str = "cpu",
                           generator: Optional[torch.Generator] = None) -> np.ndarray:
    """Pairwise distance where `distance(i,j)` = the MAX diffusion loss encountered
    along the linearly-interpolated path between `raw_acts[i]` and `raw_acts[j]`
    (same interpolate-and-score primitive as Step 3b's `path_plausibility`,
    generalized from one ordered path to every pair) — a mountain-pass/bottleneck
    distance that respects GLP's OWN generative geometry: two points are "close" here
    if a low-loss path connects them, even when far apart in raw Euclidean terms, and
    "far" if every straight path between them must cross a high-loss barrier. This is
    what lets `topological_signature` below see the manifold's actual topology
    instead of the ambient space's.

    `raw_acts` is RAW (un-standardized), like `flow_matching.per_sample_loss` expects
    — e.g. a `rawh` extraction's rows, row-aligned to whatever meta-neuron matrix the
    caller is characterizing.

    O(n^2 * (n_interp+2)) diffusion-loss evaluations — quadratic, so callers must
    subsample to tens/low-hundreds of points, never a full extraction."""
    from glp_plm.diffusion import flow_matching as fm

    acts = raw_acts.float()
    n = acts.shape[0]
    fracs = torch.linspace(0.0, 1.0, n_interp + 2, device=acts.device)[1:-1]  # interior only
    endpoint_loss = fm.per_sample_loss(model, scaler, acts, n_repeats=n_repeats,
                                        device=device, generator=generator).numpy()
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = acts[i], acts[j]
            seg = torch.stack([a * (1 - f) + b * f for f in fracs], dim=0) if len(fracs) else \
                torch.empty(0, *acts.shape[1:])
            barrier = max(float(endpoint_loss[i]), float(endpoint_loss[j]))
            if len(seg):
                seg_loss = fm.per_sample_loss(model, scaler, seg, n_repeats=n_repeats,
                                               device=device, generator=generator).numpy()
                barrier = max(barrier, float(seg_loss.max()))
            D[i, j] = D[j, i] = barrier
    return D


def persistent_homology_from_distance(distance_matrix: np.ndarray, maxdim: int = 1) -> Dict:
    """H0/H1 persistence diagrams from a PRECOMPUTED distance matrix (the loss-barrier
    metric above, or plain Euclidean as the null/baseline in `topological_signature`).
    Wraps `ripser` (precomputed-distance-matrix mode). H1 = loops/holes — the
    topological feature Step 3b's shape classification (which tests ONE hypothesis at
    a time: curve/loop/simplex/hierarchy) doesn't search for automatically."""
    from ripser import ripser

    result = ripser(np.asarray(distance_matrix, dtype=np.float64), distance_matrix=True,
                     maxdim=maxdim)
    summary = []
    for dim, dgm in enumerate(result["dgms"]):
        finite = dgm[np.isfinite(dgm[:, 1])] if len(dgm) else dgm
        persistence = finite[:, 1] - finite[:, 0] if len(finite) else np.array([])
        summary.append({"dim": dim, "n_features": int(len(dgm)),
                         "max_persistence": float(persistence.max()) if len(persistence) else 0.0,
                         "mean_persistence": float(persistence.mean()) if len(persistence) else 0.0})
    return {"diagrams": [dgm.tolist() for dgm in result["dgms"]], "summary": summary}


def topological_signature(points: np.ndarray, loss_distance: np.ndarray) -> Dict:
    """Persistent homology under the loss-barrier metric vs. the SAME points' plain-
    Euclidean null. A long-lived H1 bar (a loop) under the loss metric that the
    Euclidean baseline doesn't show is a property of GLP's generative geometry, not
    just the ambient point cloud's shape — real topology the density-respecting
    metric can see and raw distance cannot (spec: "respects the generative space's
    actual geometry rather than the ambient space's")."""
    from scipy.spatial.distance import pdist, squareform

    euclidean = squareform(pdist(np.asarray(points, dtype=np.float64)))
    return {"loss_metric": persistent_homology_from_distance(loss_distance, maxdim=1),
            "euclidean_null": persistent_homology_from_distance(euclidean, maxdim=1)}


# --------------------------------------------------------------------------- #
#  Step 1 — extraction, fixed block, N-noise-draw averaging
# --------------------------------------------------------------------------- #
@torch.no_grad()
def average_meta_neuron_bank(model, z0: torch.Tensor, u: float, block: int,
                              n_noise: int = 8, seed: int = 0, batch_size: int = 8192,
                              device: str = "cpu") -> torch.Tensor:
    """One GLP block's meta-neurons for standardized activations `z0`, averaged over
    `n_noise` independent noise draws at schedule fraction `u` (`n_noise=1` = a single
    fixed-seed draw — the spec's other option).

    Each of the `n_noise` draws uses its own `torch.Generator` seeded from
    `(seed, draw_index)`, so re-running with the same `seed`/`n_noise`/row order is
    exactly reproducible, and every row in `z0` gets an independent noise vector per
    draw (the generator produces one full-batch `randn` per call inside
    `meta_neuron_bank`, not a single shared vector broadcast across rows).
    """
    if not (0 <= block < model.cfg.n_blocks):
        raise ValueError(f"block {block} out of range for n_blocks={model.cfg.n_blocks}")
    d_mlp = model.cfg.d_mlp
    acc = torch.zeros(z0.shape[0], d_mlp)
    for k in range(n_noise):
        gen = torch.Generator(device=device).manual_seed(int(seed) * 1_000_003 + k)
        bank = meta_neuron_bank(model, z0, u, batch_size=batch_size, device=device, generator=gen)
        acc += bank[:, block * d_mlp:(block + 1) * d_mlp]
    return acc / n_noise


# --------------------------------------------------------------------------- #
#  Step 2a — conditional co-activation graph over NEURONS (columns of the Step-1
#  matrix), NOT proteins/residues (rows) and NOT raw marginal correlation. This
#  selects candidate SUBSPACES; the manifold itself is only characterized in Step 3b
#  by projecting proteins into a subspace a neuron cluster defines.
# --------------------------------------------------------------------------- #
def fit_conditional_graph(X: np.ndarray, alpha: Optional[float] = None,
                           alpha_grid=None, max_iter: int = 200
                           ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Pairwise maximum-entropy model over neurons (source-agnostic: meta-neurons,
    SAE features, or raw-h dims all work — whatever `extract_manifold_regions.py`
    wrote to `X`'s columns). For continuous activations, the max-entropy distribution
    matching the empirical mean/covariance IS Gaussian, so its sparse inverse
    covariance (precision matrix) gives conditional co-activation — the continuous
    analogue of the Ising-style approach Bhalla et al. use on binary/sparse SAE
    features (their paper isn't in `docs/papers/`; this is the standard technique the
    spec describes, not a reproduction of their exact recipe).

    `X`: (n_items, n_neurons), rows = proteins/residues, cols = neurons. Columns are
    z-scored first (GraphicalLasso is scale-sensitive: a neuron with larger raw
    variance would otherwise dominate the regularization path for reasons unrelated
    to dependence structure).

    `alpha=None` (default): cross-validate (`GraphicalLassoCV`, `alpha_grid` overrides
    the candidate grid, default sklearn's own 4-point one) — for a ONE-OFF canonical
    fit. `alpha=<float>`: skip CV and fit at that fixed value directly
    (`GraphicalLasso`) — for the hundreds of resample refits in Step 3's bootstrap,
    where re-running a full CV search every time is both wasteful (measured: a
    1280-neuron CV refit per resample didn't finish 15 resamples inside a 90-minute
    debug job) and not what you want anyway — you're testing whether the SAME fitted
    structure reproduces, not letting alpha drift resample to resample. Callers doing
    repeated refits should pick alpha ONCE from a canonical `alpha=None` fit and pass
    it as the fixed `alpha` on every subsequent call (see `bootstrap_stability`'s use
    in `scripts/bootstrap_manifold_stability.py`).

    Returns (precision, partial_corr, alpha_used): `partial_corr[i,j] =
    -precision[i,j] / sqrt(precision[i,i]*precision[j,j])` is the edge weight used
    downstream; entries GraphicalLasso's L1 penalty zeroed ARE the
    conditional-independence cutoff (no separate threshold needed). `alpha_used` is
    the float actually fit at — either the fixed `alpha` given, or the CV-selected one.
    """
    from sklearn.covariance import GraphicalLasso, GraphicalLassoCV, LedoitWolf
    from sklearn.preprocessing import StandardScaler

    Xs = StandardScaler().fit_transform(np.asarray(X, dtype=np.float64))
    try:
        if alpha is not None:
            model = GraphicalLasso(alpha=alpha, max_iter=max_iter)
            model.fit(Xs)
            alpha_used = alpha
        else:
            model = GraphicalLassoCV(alphas=alpha_grid if alpha_grid is not None else 4,
                                      max_iter=max_iter)
            model.fit(Xs)
            alpha_used = float(model.alpha_)
        precision = model.precision_
    except FloatingPointError:
        # A bootstrap/shuffled resample can be small/degenerate enough (few rows
        # relative to neurons, or near-duplicate rows from with-replacement
        # resampling) that the chosen alpha is too weak to stay SPD there. Escalate
        # regularization instead of letting one bad resample crash a ~200-iteration
        # bootstrap: a single strongly-regularized GraphicalLasso fit, and if even
        # that fails, Ledoit-Wolf shrinkage (always SPD, just less sparse/
        # interpretable than the lasso's — a degraded but still-valid conditional-
        # independence estimate for this one resample).
        try:
            precision = GraphicalLasso(alpha=1.0, max_iter=max_iter).fit(Xs).precision_
            alpha_used = 1.0
        except FloatingPointError:
            precision = LedoitWolf().fit(Xs).precision_
            alpha_used = float("nan")
    d = np.sqrt(np.clip(np.diag(precision), 1e-12, None))
    partial_corr = -precision / np.outer(d, d)
    np.fill_diagonal(partial_corr, 0.0)
    return precision, partial_corr, alpha_used


def graph_embedding(partial_corr: np.ndarray, n_components: int = 10,
                     random_state: int = 0) -> np.ndarray:
    """Laplacian-eigenmap embedding of the conditional co-activation graph (spec:
    "HDBSCAN over the graph's embedding", not the graph's raw adjacency or k-means).
    Affinity = |partial correlation| (a similarity, not a distance — larger = more
    connected)."""
    from sklearn.manifold import SpectralEmbedding

    affinity = np.abs(np.asarray(partial_corr))
    n_components = max(1, min(n_components, affinity.shape[0] - 1))
    embedder = SpectralEmbedding(n_components=n_components, affinity="precomputed",
                                  random_state=random_state)
    return embedder.fit_transform(affinity)


# --------------------------------------------------------------------------- #
#  Step 2b — cluster the graph embedding (or, in Step 3b, a projected point cloud —
#  these are generic over any (n_items, k) matrix, not specific to raw meta-neuron
#  vectors: what's clustered depends on what the caller passes in)
# --------------------------------------------------------------------------- #
@dataclass
class ClusterResult:
    labels: np.ndarray          # (N,) int; -1 = noise/unassigned
    probabilities: np.ndarray   # (N,) HDBSCAN membership strength
    n_clusters: int
    sizes: Dict[int, int]
    noise_fraction: float

    def to_summary(self) -> Dict:
        return {"n_clusters": self.n_clusters, "sizes": self.sizes,
                "noise_fraction": self.noise_fraction, "n_rows": int(len(self.labels))}


def run_hdbscan(X: np.ndarray, min_cluster_size: int, min_samples: Optional[int] = None,
                 metric: str = "euclidean") -> ClusterResult:
    """Density-based clustering on any `(n_items, k)` matrix — the Step-2 neuron
    graph embedding, or (Step 3b) a projected protein point cloud when an unsupervised
    coordinate is being discovered. Uses `sklearn.cluster.HDBSCAN` (sklearn>=1.3, no
    extra `hdbscan` package dependency)."""
    from sklearn.cluster import HDBSCAN

    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                         metric=metric, copy=True)
    labels = clusterer.fit_predict(np.asarray(X, dtype=np.float64))
    probs = getattr(clusterer, "probabilities_", np.ones(len(labels), dtype=float))
    uniq = sorted(int(c) for c in np.unique(labels) if c != -1)
    sizes = {c: int((labels == c).sum()) for c in uniq}
    return ClusterResult(labels=labels, probabilities=np.asarray(probs), n_clusters=len(uniq),
                          sizes=sizes, noise_fraction=float((labels == -1).mean()))


def grid_search(X: np.ndarray, min_cluster_size_grid: List[int],
                 min_samples_grid: List[Optional[int]], metric: str = "euclidean") -> List[Dict]:
    """Sweep (min_cluster_size, min_samples) and report cluster count/sizes/noise
    fraction for each — NOT a selection rule by itself (Step 3: pick on bootstrap
    stability, not cluster count/size alone)."""
    rows = []
    for mcs in min_cluster_size_grid:
        for ms in min_samples_grid:
            res = run_hdbscan(X, mcs, ms, metric=metric)
            rows.append({"min_cluster_size": mcs, "min_samples": ms, **res.to_summary()})
    return rows


def membership_lists(labels: np.ndarray, ids: List) -> Dict[str, List]:
    """cluster_id (str; "-1" = noise) -> list of member ids, in `ids`' order."""
    out: Dict[str, List] = {}
    labels = np.asarray(labels)
    for c in sorted(set(int(l) for l in labels)):
        members = [ids[i] for i in np.where(labels == c)[0]]
        out[str(c)] = members
    return out


# --------------------------------------------------------------------------- #
#  Step 3 — bootstrap stability. Resamples the ROWS used to FIT the clustering
#  (proteins, grouped so residues from the same protein resample together — they
#  aren't independent draws), while the CLUSTERED AXIS itself (Step 2: neurons —
#  fixed columns of X) keeps a constant identity across resamples: neuron j is always
#  present, so "recovery" is a direct per-item label comparison against the canonical
#  run, unlike the old row-clustering bootstrap this replaces (which had to track
#  which resampled proteins were even present).
# --------------------------------------------------------------------------- #
def bootstrap_stability(X: np.ndarray, group_ids: np.ndarray,
                         cluster_fn: Callable[[np.ndarray], np.ndarray],
                         n_resamples: int = 200, seed: int = 0) -> Dict:
    """Bootstrap membership-recovery of `cluster_fn`'s output under protein-level
    resampling-with-replacement (~200x default per spec).

    `cluster_fn(X_subset) -> labels`: `labels` has length `X.shape[1]` (one label per
    neuron) regardless of how many ROWS `X_subset` has — e.g.
    `lambda Xs: run_hdbscan(graph_embedding(fit_conditional_graph(Xs)[1]), mcs, ms).labels`.
    `group_ids`: per-row protein id (for residue-level `X`, many rows share an id; for
    protein-level `X`, pass e.g. `np.arange(len(X))`).

    This is our best-effort implementation of the spec's "mirror the paper's Appendix
    A.8/D methodology" — that appendix isn't machine-readable in this repo (only the
    PDF is), so treat the exact numbers as this repo's own bootstrap protocol, not a
    verified reproduction of the paper's.
    """
    canonical_labels = np.asarray(cluster_fn(X))
    canonical_clusters = sorted(int(c) for c in np.unique(canonical_labels) if c != -1)
    sizes = {c: int((canonical_labels == c).sum()) for c in canonical_clusters}
    noise_fraction = float((canonical_labels == -1).mean())

    groups = np.asarray(group_ids)
    unique_groups = np.unique(groups)
    group_rows = {g: np.where(groups == g)[0] for g in unique_groups}

    recovery: Dict[int, List[float]] = {c: [] for c in canonical_clusters}
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        resample_idx = np.concatenate([group_rows[g] for g in sampled_groups])
        labels_here = np.asarray(cluster_fn(X[resample_idx]))
        for c in canonical_clusters:
            is_member = canonical_labels == c
            sub = labels_here[is_member]
            sub = sub[sub != -1]
            if len(sub) == 0:
                recovery[c].append(0.0)
                continue
            _, counts = np.unique(sub, return_counts=True)
            recovery[c].append(float(counts.max()) / int(is_member.sum()))

    per_cluster = {}
    for c in canonical_clusters:
        r = np.asarray(recovery[c], dtype=float)
        per_cluster[c] = {
            "canonical_size": sizes[c],
            "n_resamples_present": int(len(r)),
            "mean_recovery": float(r.mean()) if len(r) else float("nan"),
            "median_recovery": float(np.median(r)) if len(r) else float("nan"),
            "frac_resamples_recovery_ge_0.5": float((r >= 0.5).mean()) if len(r) else float("nan"),
        }
    return {
        "n_resamples": n_resamples, "seed": seed,
        "canonical_labels": canonical_labels.tolist(),
        "n_canonical_clusters": len(canonical_clusters),
        "canonical_noise_fraction": noise_fraction,
        "per_cluster": per_cluster,
    }


def held_out_generalization(X_fit: np.ndarray, X_heldout: np.ndarray,
                             cluster_fn: Callable[[np.ndarray], np.ndarray]) -> Dict:
    """Step 3's held-out-generalization control: refit `cluster_fn` independently on a
    disjoint protein split (e.g. `--split valid` vs `--split test` extractions of the
    SAME (u, block, unit, source) config, so `X_fit`/`X_heldout` share the same neuron
    axis) and report per-canonical-cluster recovery against the fit split's own
    clustering. A single held-out replicate, not a resample-with-replacement —
    contrast with `bootstrap_stability`."""
    canonical_labels = np.asarray(cluster_fn(X_fit))
    heldout_labels = np.asarray(cluster_fn(X_heldout))
    canonical_clusters = sorted(int(c) for c in np.unique(canonical_labels) if c != -1)
    per_cluster = {}
    for c in canonical_clusters:
        is_member = canonical_labels == c
        sub = heldout_labels[is_member]
        sub = sub[sub != -1]
        if len(sub) == 0:
            per_cluster[c] = {"canonical_size": int(is_member.sum()), "recovery": 0.0}
            continue
        _, counts = np.unique(sub, return_counts=True)
        per_cluster[c] = {"canonical_size": int(is_member.sum()),
                           "recovery": float(counts.max()) / int(is_member.sum())}
    return {"canonical_labels": canonical_labels.tolist(), "heldout_labels": heldout_labels.tolist(),
            "n_canonical_clusters": len(canonical_clusters), "per_cluster": per_cluster}


def shuffle_columns_independent(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Independently permutes each neuron's (column's) values across rows — destroys
    cross-neuron co-activation while preserving each neuron's own marginal
    distribution. The unsupervised generalization of Step 3's "shuffled-label
    control" for a fully unsupervised clustering step (there are no labels to shuffle
    here — this is the closest well-defined null): if the real run's neuron
    communities aren't meaningfully stronger/more stable than this null's, the real
    result is generic activation density, not real conditional structure."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        out[:, j] = rng.permutation(X[:, j])
    return out


def pca_subspace_overlap(X: np.ndarray, cluster_neuron_idx: Sequence[int]) -> Dict:
    """Step 3's linear/PCA baseline: mean canonical correlation (CCA) between the
    cluster's own coordinate subspace (`X` restricted to its member neurons) and a
    matched-budget PCA subspace (same number of components) of the FULL `X`. Near 1 =>
    a plain variance-ranked linear method already spans what the cluster captures (not
    evidence of real combinatorial structure); near 0 => the cluster picked out
    directions a linear baseline at the same dimensionality misses."""
    from sklearn.cross_decomposition import CCA
    from sklearn.decomposition import PCA

    idx = np.asarray(cluster_neuron_idx)
    k = max(1, min(len(idx), X.shape[1] - 1, X.shape[0] - 2))
    cluster_sub = X[:, idx[:k]]
    pca_sub = PCA(n_components=k, random_state=0).fit_transform(np.asarray(X, dtype=np.float64))
    cca = CCA(n_components=k)
    Xc, Yc = cca.fit_transform(cluster_sub, pca_sub)
    canon_corrs = [float(np.corrcoef(Xc[:, i], Yc[:, i])[0, 1]) for i in range(k)]
    return {"n_components": k, "canonical_correlations": canon_corrs,
            "mean_abs_canonical_correlation": float(np.mean(np.abs(canon_corrs)))}


def stable_cluster_ids(stability_report: Dict, min_mean_recovery: float = 0.5) -> List[int]:
    """Clusters that survive bootstrap — Step 3: don't interpret the rest."""
    return sorted(
        int(c) for c, s in stability_report["per_cluster"].items()
        if s["mean_recovery"] >= min_mean_recovery
    )


# --------------------------------------------------------------------------- #
#  Step 3b — GLP diffusion-loss path plausibility. This is what gives GLP an actual
#  role in the interpretation itself, not just as a source of activations any other
#  method could substitute: GLP is the only one of the three arms with a native,
#  cheap density estimate (no sampling/decoding needed), and the paper's own Appendix
#  C.5 already uses exactly this quantity (diffusion loss) to check whether a
#  correction "restores" the manifold. A fitted curve/loop can interpolate real
#  protein points exactly and still cut through low-density regions no real protein
#  occupies (the "shortcut through the sea" failure) — predictive-fit validation
#  (linear baseline / shuffle / held-out, above) cannot see this because it only ever
#  evaluates at real points. Applies to open-curve/loop shapes (a path is well-defined
#  along the fitted coordinate's ordering); not applicable to simplex/hierarchy shapes
#  (no natural path between class centroids).
# --------------------------------------------------------------------------- #
def path_plausibility(model, scaler, ordered_raw_acts: torch.Tensor, n_interp: int = 5,
                       n_repeats: int = 4, device: str = "cpu",
                       generator: Optional[torch.Generator] = None,
                       reference_loss: Optional[float] = None) -> Dict:
    """`ordered_raw_acts`: REAL raw activations for the proteins defining a fitted
    curve, in fitted-coordinate order — from ANY arm's ordering (GLP's density
    estimate is the oracle regardless of which method produced the ordering, so this
    can referee the SAE or raw-h arms' curves too, not just GLP's own).

    For each consecutive pair of real points, linearly interpolates `n_interp`
    intermediate points and evaluates `flow_matching.per_sample_loss` at every real +
    interpolated point. A mid-segment loss spike well above the segment's own
    endpoints means the fitted path leaves the manifold between the real points it
    was fit to, even though it connects them exactly.
    """
    from glp_plm.diffusion import flow_matching as fm

    acts = ordered_raw_acts.float()
    n = acts.shape[0]
    if n < 2:
        raise ValueError("need >=2 ordered points to interpolate a path")
    fracs = np.linspace(0.0, 1.0, n_interp + 2)  # includes both segment endpoints

    endpoint_losses = fm.per_sample_loss(model, scaler, acts, n_repeats=n_repeats,
                                          device=device, generator=generator).numpy()
    per_segment = []
    for i in range(n - 1):
        a, b = acts[i], acts[i + 1]
        seg_points = torch.stack([a * (1 - f) + b * f for f in fracs], dim=0)
        seg_losses = fm.per_sample_loss(model, scaler, seg_points, n_repeats=n_repeats,
                                        device=device, generator=generator).numpy()
        interior = seg_losses[1:-1]
        per_segment.append({
            "segment": i,
            "endpoint_a_loss": float(seg_losses[0]), "endpoint_b_loss": float(seg_losses[-1]),
            "max_interior_loss": float(interior.max()) if len(interior) else None,
            "mean_interior_loss": float(interior.mean()) if len(interior) else None,
        })
    interior_max = [s["max_interior_loss"] for s in per_segment if s["max_interior_loss"] is not None]
    interior_mean = [s["mean_interior_loss"] for s in per_segment if s["mean_interior_loss"] is not None]
    return {
        "n_points": n, "n_interp_per_segment": n_interp,
        "mean_endpoint_loss": float(endpoint_losses.mean()),
        "max_interior_loss_overall": float(max(interior_max)) if interior_max else None,
        "mean_interior_loss_overall": float(np.mean(interior_mean)) if interior_mean else None,
        "reference_loss": reference_loss,
        "per_segment": per_segment,
    }


# --------------------------------------------------------------------------- #
#  Step 4 method 1 — top-k activating examples per stable cluster (autointerp input).
#
#  NOTE: Step 2 now clusters NEURONS (columns), not proteins/residues (rows), so a
#  "cluster" here is a SET OF NEURON INDICES, not a row-membership label. These
#  replace the old row-label-based `cluster_direction`/`cluster_activation_score`
#  (which assumed `labels` indexed rows) — every item gets scored against a
#  neuron-subspace direction, there's no "the cluster's own members" to rank within
#  anymore (that was Step 3b's protein point cloud, not this).
# --------------------------------------------------------------------------- #
def subspace_direction(d_total: int, neuron_idx: Sequence[int]) -> np.ndarray:
    """Unit-norm direction supported on `neuron_idx` (a Step-2 neuron cluster),
    equal-weighted across member neurons — the "concept direction" for a
    neuron-cluster subspace. Projecting any item's activation onto this direction
    (`subspace_score`) ranks items by how strongly they activate the subspace,
    generalizing "top-activating examples" from a single unit to a multi-unit region."""
    direction = np.zeros(d_total)
    idx = np.asarray(neuron_idx)
    direction[idx] = 1.0 / np.sqrt(len(idx))
    return direction


def subspace_score(X: np.ndarray, neuron_idx: Sequence[int]) -> np.ndarray:
    """Projection of every row of `X` onto the neuron-cluster subspace's direction —
    the continuous "how much does this item activate this subspace" signal used both
    for top-k ranking, the regression target in method 3, and Step 2b's cross-method
    comparison."""
    return X @ subspace_direction(X.shape[1], neuron_idx)


def top_k_activating(X: np.ndarray, neuron_idx: Sequence[int], k: int = 20
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """(row indices, scores) of the top-`k` items (proteins/residues) most activating
    a neuron-cluster subspace, ranked by projection onto its direction."""
    scores = subspace_score(X, neuron_idx)
    order = np.argsort(-scores)[:k]
    return order, scores[order]


# --------------------------------------------------------------------------- #
#  Step 4 reporting frame — compact capture / shattering / dilution. A stronger,
#  more informative report than "found / didn't find": for a concept explained by one
#  or more stable clusters, classifies whether it's a compact_capture (one small
#  stable neuron group spans it), shattering (disjoint neuron groups each explain
#  part of it), or dilution (no small stable group explains it, or nothing crosses
#  the AUC threshold at all). Reuses each cluster's `subspace_score` against the
#  concept's binary labels (same AUC computation as glp_plm.eval.probing_1d, applied
#  to a subspace projection instead of one meta-neuron).
# --------------------------------------------------------------------------- #
def classify_capture_pattern(cluster_scores: Dict[int, Dict], threshold: float = 0.75,
                              overlap_threshold: float = 0.2, small_frac: float = 0.1,
                              d_total: Optional[int] = None) -> str:
    """`cluster_scores`: {cluster_id: {"auc": float, "neuron_idx": set[int]}} for ONE
    concept, over all stable clusters. This is a reporting heuristic, not a hard
    rule — spot-check before trusting it on any individual concept, per the spec's
    own "manual inspection first" guidance."""
    hits = {c: s for c, s in cluster_scores.items() if s["auc"] >= threshold}
    if not hits:
        return "dilution"
    if len(hits) == 1:
        c, s = next(iter(hits.items()))
        is_small = (len(s["neuron_idx"]) / d_total) <= small_frac if d_total else True
        return "compact_capture" if is_small else "dilution"
    ids = list(hits)
    max_overlap = 0.0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = hits[ids[i]]["neuron_idx"], hits[ids[j]]["neuron_idx"]
            union = len(a | b)
            max_overlap = max(max_overlap, len(a & b) / union if union else 0.0)
    return "shattering" if max_overlap <= overlap_threshold else "dilution"


AUTOINTERP_PROMPT_TEMPLATE = """You are analyzing a candidate biological "concept region" \
found by clustering a protein language model's internal activations (no assumption that \
it corresponds to any pre-existing feature label). Below are the top-{k} protein/residue \
examples that activate this region most strongly, each with its surrounding sequence \
context (and protein name/description where available).

Task: describe, in one or two sentences, the common biological pattern (if any) shared \
by these examples — think residue chemistry, local motif, secondary-structure context, \
domain type, or protein family. If the examples look incoherent or contradictory, say so \
explicitly rather than forcing a description.

Then rate your own confidence (low/medium/high) based on whether the pattern stays \
consistent across the examples or is vague/contradictory.

Examples:
{examples_block}
"""
