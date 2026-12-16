"""Manifold Region Discovery Step 3b — geometry of a projected point cloud.

Everything upstream (Step 2/2b: neuron-graph clustering, Step 3: bootstrap/PCA-
baseline/shuffle/held-out validation) only selects and validates a candidate
SUBSPACE. This module is where the manifold itself gets characterized: given the
point cloud of proteins/residues PROJECTED onto a validated subspace (just
`X[:, neuron_idx]` — see `project_and_fit_manifold.py`), fit and validate an
intrinsic coordinate, then classify which of four shapes it matches (spec: "don't
default to treating every validated coordinate as a generic curve"):

  open curve   — fit_open_curve / predict_open_curve (the default)
  loop         — fit_circular_coords / project_circular / wraparound_test
  simplex      — simplex_fit_score (categorical concept, k class centroids)
  hierarchy    — hierarchical_orthogonality_test (known parent/child annotation)

Pure numpy/scipy/sklearn — no torch, no model dependency (the GLP-diffusion-loss
path-plausibility check that pairs with the curve/loop shapes lives in
glp_plm.eval.manifold_regions.path_plausibility instead, since it needs the model).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np


# --------------------------------------------------------------------------- #
#  Open curve (default) — supervised spline through the known variable
# --------------------------------------------------------------------------- #
def fit_open_curve(points: np.ndarray, t: np.ndarray, smoothing: Optional[float] = None) -> Dict:
    """Smoothing spline through `points` ordered by a known variable `t` (spec:
    "spline through concept centroids" for a categorical concept — few unique `t`
    values, each averaged into one centroid before fitting — or a continuous
    property's own values directly, which this handles the same way: ties in `t` are
    averaged first, so a continuous property with mostly-distinct values just gets
    one "centroid" per observed value)."""
    from scipy.interpolate import UnivariateSpline

    t = np.asarray(t, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    uniq_t, inv = np.unique(t, return_inverse=True)
    if len(uniq_t) < 2:
        raise ValueError("need >=2 distinct t values to fit an open curve")
    centroids = np.array([points[inv == i].mean(axis=0) for i in range(len(uniq_t))])
    k = min(3, len(uniq_t) - 1)
    splines = []
    for d in range(points.shape[1]):
        s = smoothing if smoothing is not None else len(uniq_t) * (np.var(centroids[:, d]) + 1e-12) * 0.1
        splines.append(UnivariateSpline(uniq_t, centroids[:, d], k=k, s=s))
    return {"splines": splines, "knot_t": uniq_t.tolist(), "knot_points": centroids.tolist()}


def predict_open_curve(fit: Dict, t_new: np.ndarray) -> np.ndarray:
    t_new = np.asarray(t_new, dtype=np.float64)
    cols = [spl(t_new) for spl in fit["splines"]]
    return np.stack(cols, axis=1)


def held_out_reconstruction_error(points_fit: np.ndarray, t_fit: np.ndarray,
                                   points_heldout: np.ndarray, t_heldout: np.ndarray,
                                   seed: int = 0) -> Dict:
    """Step 3b's held-out validation for the open-curve fit: fit on (points_fit,
    t_fit), reconstruct held-out points from t_heldout, and report normalized
    reconstruction error against (a) a plain linear-regression baseline of the same
    points~t relationship and (b) a shuffled-coordinate control (t_heldout permuted).
    Error = mean Euclidean distance between predicted and actual held-out points,
    normalized by the held-out points' own spread (comparable across subspaces of
    different scale/dimensionality)."""
    from sklearn.linear_model import LinearRegression

    fit = fit_open_curve(points_fit, t_fit)
    pred = predict_open_curve(fit, t_heldout)
    scale = float(np.linalg.norm(points_heldout - points_heldout.mean(axis=0), axis=1).mean()) + 1e-12
    own_error = float(np.linalg.norm(pred - points_heldout, axis=1).mean() / scale)

    lin = LinearRegression().fit(np.asarray(t_fit).reshape(-1, 1), points_fit)
    lin_pred = lin.predict(np.asarray(t_heldout).reshape(-1, 1))
    lin_err = float(np.linalg.norm(lin_pred - points_heldout, axis=1).mean() / scale)

    rng = np.random.default_rng(seed)
    t_shuffled = rng.permutation(np.asarray(t_heldout))
    shuf_pred = predict_open_curve(fit, t_shuffled)
    shuf_err = float(np.linalg.norm(shuf_pred - points_heldout, axis=1).mean() / scale)

    return {"own_normalized_error": own_error, "linear_baseline_normalized_error": lin_err,
            "shuffled_control_normalized_error": shuf_err,
            "beats_linear_baseline": bool(own_error < lin_err),
            "beats_shuffled_control": bool(own_error < shuf_err)}


# --------------------------------------------------------------------------- #
#  Loop / circular topology
# --------------------------------------------------------------------------- #
def fit_circular_coords(points: np.ndarray) -> Dict:
    """Unsupervised circular parameterization: center the point cloud, take its top-2
    PCs, and set theta = atan2(pc2, pc1). Returns theta per point plus the fitted
    center/basis so new points project consistently (`project_circular`)."""
    from sklearn.decomposition import PCA

    points = np.asarray(points, dtype=np.float64)
    mu = points.mean(axis=0)
    Xc = points - mu
    pca = PCA(n_components=2, random_state=0).fit(Xc)
    proj = pca.transform(Xc)
    theta = np.arctan2(proj[:, 1], proj[:, 0])
    return {"center": mu, "components": pca.components_, "theta": theta,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist()}


def project_circular(fit: Dict, points: np.ndarray) -> np.ndarray:
    Xc = np.asarray(points, dtype=np.float64) - fit["center"]
    proj = Xc @ fit["components"].T
    return np.arctan2(proj[:, 1], proj[:, 0])


def wraparound_test(points: np.ndarray, theta: np.ndarray) -> Dict:
    """Tests whether sorting points by fitted angle `theta` and connecting them in
    that order reconnects at the END back to the START at a gap consistent with the
    OTHER gaps already present along that ordering — a real loop's tell, vs. an open
    curve forced into a circular fit (spec: "an open-curve fit on a real loop gets
    the dimension right and the topology wrong", and the converse failure — an open
    curve's two true, unrelated endpoints getting placed next to each other by an
    arbitrary angular branch cut — is what this test catches).

    Compared against the MAX of the interior gaps, not their median: for a genuine
    loop, the wraparound gap is just one more gap among n equally-spaced-in-
    expectation samples, so it is NOT expected to be unusually large (any one of the
    n gaps is, by chance, about as likely as any other to be the largest — comparing
    to the median would flag most real loops as failing, since a single random gap
    routinely exceeds the median of the rest). For an open curve, the wraparound gap
    spans the curve's two true, far-apart endpoints and dwarfs every real interior
    step along the curve.

    Caveat (checked against synthetic cases before use): this can misfire on an open
    curve that doesn't enclose the PCA center, where the angular fit itself is
    poorly-posed. Apply it when periodicity is already SUSPECTED (spec: "for
    periodic/cyclic variables"), not as a general automatic classifier over
    arbitrary curves, and don't treat its output as the sole evidence either way."""
    points = np.asarray(points, dtype=np.float64)
    order = np.argsort(theta)
    pts_sorted = points[order]
    interior_gaps = np.linalg.norm(np.diff(pts_sorted, axis=0), axis=1)
    max_interior_gap = float(interior_gaps.max()) if len(interior_gaps) else float("nan")
    wrap_gap = float(np.linalg.norm(pts_sorted[-1] - pts_sorted[0]))
    ratio = wrap_gap / max_interior_gap if max_interior_gap > 0 else float("inf")
    return {"max_interior_gap": max_interior_gap, "wraparound_gap": wrap_gap,
            "wraparound_ratio": ratio, "looks_like_loop": bool(ratio <= 1.5)}


# --------------------------------------------------------------------------- #
#  Polytope / simplex — categorical concept with k discrete class means
# --------------------------------------------------------------------------- #
def simplex_fit_score(class_centroids: np.ndarray) -> Dict:
    """For k class means, checks whether they sit near a regular (k-1)-simplex:
    roughly equal pairwise angles (cosine, from the grand mean) AND roughly equal
    pairwise distances — not just that the classes are separated."""
    class_centroids = np.asarray(class_centroids, dtype=np.float64)
    k = class_centroids.shape[0]
    if k < 3:
        raise ValueError("need >=3 class centroids to test simplex structure")
    grand_mean = class_centroids.mean(axis=0)
    centered = class_centroids - grand_mean
    norms = np.linalg.norm(centered, axis=1)
    cos_target = -1.0 / (k - 1)
    cosines, dists = [], []
    for i in range(k):
        for j in range(i + 1, k):
            cosines.append(float(np.dot(centered[i], centered[j]) / (norms[i] * norms[j] + 1e-12)))
            dists.append(float(np.linalg.norm(class_centroids[i] - class_centroids[j])))
    cosines, dists = np.array(cosines), np.array(dists)
    max_cos_dev = float(np.max(np.abs(cosines - cos_target)))
    dist_cv = float(dists.std() / dists.mean()) if dists.mean() > 0 else float("inf")
    return {"k": k, "target_cosine": cos_target, "mean_cosine": float(cosines.mean()),
            "max_abs_cosine_deviation": max_cos_dev, "distance_cv": dist_cv,
            "looks_like_simplex": bool(max_cos_dev < 0.25 and dist_cv < 0.25)}


# --------------------------------------------------------------------------- #
#  Hierarchical orthogonality — known parent/child annotation structure
# --------------------------------------------------------------------------- #
def hierarchical_orthogonality_test(parent_mean: np.ndarray, child_means: np.ndarray,
                                     n_shuffles: int = 200, seed: int = 0) -> Dict:
    """Tests whether the parent's own direction (from the origin/grand mean) is
    orthogonal to each child's (child - parent) direction — the signature of a
    hierarchical annotation structure (e.g. Pfam superfamily -> family -> domain).
    Reports the real |cosine| distribution against a null of random unit directions
    of the same dimensionality, rather than an arbitrary fixed cutoff."""
    parent_mean = np.asarray(parent_mean, dtype=np.float64)
    child_means = np.asarray(child_means, dtype=np.float64)
    parent_dir = parent_mean / (np.linalg.norm(parent_mean) + 1e-12)
    child_dirs = child_means - parent_mean[None, :]
    child_dirs = child_dirs / (np.linalg.norm(child_dirs, axis=1, keepdims=True) + 1e-12)
    cosines = np.abs(child_dirs @ parent_dir)

    rng = np.random.default_rng(seed)
    d = len(parent_mean)
    null_cosines = np.empty(n_shuffles)
    for i in range(n_shuffles):
        v = rng.normal(size=d)
        v /= np.linalg.norm(v) + 1e-12
        null_cosines[i] = abs(float(v @ parent_dir))

    return {"cosines": cosines.tolist(), "mean_abs_cosine": float(cosines.mean()),
            "null_mean_abs_cosine": float(null_cosines.mean()),
            "null_p95_abs_cosine": float(np.percentile(null_cosines, 95)),
            "looks_orthogonal": bool(cosines.mean() <= np.percentile(null_cosines, 95))}
