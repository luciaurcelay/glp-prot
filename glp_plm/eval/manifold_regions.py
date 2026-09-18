"""Manifold Region Discovery — Steps 1-4 core logic (region-level interpretation of
GLP meta-neurons, as opposed to the single-unit 1-D probing the paper already does).

We do NOT have InterPLM's own SAE-feature labels available, so nothing here depends
on them existing. Steering/causal validation is explicitly out of scope; this module
stops at semantic interpretation (clustering + stability + top-k example selection for
autointerp + an optional SAE-dictionary regression cross-check).

Pipeline (one call site each, in `scripts/`):
  1. extract_manifold_regions.py   -> average_meta_neuron_bank()      (this module)
  2. cluster_manifold_regions.py   -> run_hdbscan() / grid_search()   (this module)
  3. bootstrap_manifold_stability.py -> bootstrap_stability()         (this module)
  4. prep_manifold_autointerp.py   -> top_k_activating()              (this module, method 1)
     regress_manifold_on_sae.py    -> cluster_activation_score() +
                                       glp_plm.eval.falsification.regress_on_sae_dict (method 3)

Method 2 (a ProteinCLIP/ProtST-style text bridge, NEURRATOR-style) is deliberately not
implemented here — it's flagged in the spec as the more expensive second generative
method, not a prerequisite for method 1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from glp_plm.eval.meta_neurons import meta_neuron_bank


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
#  Step 2 — HDBSCAN clustering (raw activation vectors, no PCA/UMAP pre-reduction)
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
    """Density-based clustering directly on raw meta-neuron activation vectors.
    Uses `sklearn.cluster.HDBSCAN` (available on this cluster's venv, sklearn>=1.3 —
    no extra `hdbscan` package dependency needed)."""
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
#  Step 3 — bootstrap stability (resample PROTEINS with replacement, not rows —
#  residue-level rows from the same protein aren't independent draws)
# --------------------------------------------------------------------------- #
def bootstrap_stability(X: np.ndarray, group_ids: np.ndarray, min_cluster_size: int,
                         min_samples: Optional[int] = None, n_resamples: int = 200,
                         seed: int = 0, metric: str = "euclidean") -> Dict:
    """Bootstrap cluster-membership recovery.

    Standard Jaccard/mode-based bootstrap stability (protein-level resampling with
    replacement, rerun clustering, per canonical cluster: for each resample where at
    least one of its members is present, find the resampled cluster that recovers the
    largest share of those members and record that share). This is our best-effort
    implementation of the spec's "mirror the paper's Appendix A.8/D methodology" —
    that appendix isn't machine-readable in this repo (only the PDF is), so treat the
    exact numbers as this repo's own bootstrap protocol, not a verified reproduction
    of the paper's, unless someone checks the two against each other.

    `group_ids`: per-row protein id (for residue-level `X`, many rows share an id; for
    protein-level `X`, pass e.g. `np.arange(len(X))` — each row is its own group).
    """
    canonical = run_hdbscan(X, min_cluster_size, min_samples, metric=metric)
    canonical_clusters = sorted(canonical.sizes)
    groups = np.asarray(group_ids)
    unique_groups = np.unique(groups)
    group_rows = {g: np.where(groups == g)[0] for g in unique_groups}

    recovery: Dict[int, List[float]] = {c: [] for c in canonical_clusters}
    rng = np.random.default_rng(seed)
    for _ in range(n_resamples):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        resample_orig_idx = np.concatenate([group_rows[g] for g in sampled_groups])
        res = run_hdbscan(X[resample_orig_idx], min_cluster_size, min_samples, metric=metric)
        canonical_here = canonical.labels[resample_orig_idx]
        for c in canonical_clusters:
            is_member = canonical_here == c
            present = int(is_member.sum())
            if present == 0:
                continue
            labels_here = res.labels[is_member]
            labels_here = labels_here[labels_here != -1]
            if len(labels_here) == 0:
                recovery[c].append(0.0)
                continue
            _, counts = np.unique(labels_here, return_counts=True)
            recovery[c].append(float(counts.max()) / present)

    per_cluster = {}
    for c in canonical_clusters:
        r = np.asarray(recovery[c], dtype=float)
        per_cluster[c] = {
            "canonical_size": canonical.sizes[c],
            "n_resamples_present": int(len(r)),
            "mean_recovery": float(r.mean()) if len(r) else float("nan"),
            "median_recovery": float(np.median(r)) if len(r) else float("nan"),
            "frac_resamples_recovery_ge_0.5": float((r >= 0.5).mean()) if len(r) else float("nan"),
        }
    return {
        "min_cluster_size": min_cluster_size, "min_samples": min_samples, "metric": metric,
        "n_resamples": n_resamples, "seed": seed,
        "canonical_labels": canonical.labels.tolist(),
        "canonical_probabilities": canonical.probabilities.tolist(),
        "n_canonical_clusters": len(canonical_clusters),
        "canonical_noise_fraction": canonical.noise_fraction,
        "per_cluster": per_cluster,
    }


def stable_cluster_ids(stability_report: Dict, min_mean_recovery: float = 0.5) -> List[int]:
    """Clusters that survive bootstrap — Step 3: don't interpret the rest."""
    return sorted(
        int(c) for c, s in stability_report["per_cluster"].items()
        if s["mean_recovery"] >= min_mean_recovery
    )


# --------------------------------------------------------------------------- #
#  Step 4 method 1 — top-k activating examples per stable cluster (autointerp input)
# --------------------------------------------------------------------------- #
def cluster_direction(X: np.ndarray, labels: np.ndarray, cluster_id: int) -> np.ndarray:
    """Unit-norm centroid direction of a cluster's raw activation vectors — the
    "concept direction" whose projection ranks members by how strongly they
    activate it (generalizes SAE/meta-neuron "top-activating examples" from a single
    unit to a multi-unit region)."""
    centroid = X[labels == cluster_id].mean(axis=0)
    norm = np.linalg.norm(centroid)
    return centroid / norm if norm > 0 else centroid


def cluster_activation_score(X: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Projection of every row (in- or out-of-cluster) onto a cluster's direction —
    the continuous "how much does this row look like this cluster" signal used both
    for top-k ranking and as the regression target in method 3."""
    return X @ direction


def top_k_activating(X: np.ndarray, labels: np.ndarray, cluster_id: int, k: int = 20
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """(row indices, scores) of the top-`k` most-activating members of `cluster_id`,
    ranked by projection onto the cluster's own centroid direction."""
    members = np.where(labels == cluster_id)[0]
    direction = cluster_direction(X, labels, cluster_id)
    scores = cluster_activation_score(X[members], direction)
    order = np.argsort(-scores)[:k]
    return members[order], scores[order]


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
