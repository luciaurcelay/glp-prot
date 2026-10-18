#!/usr/bin/env python
"""Manifold steering and pullback (Wurgaft et al. 2026, arXiv:2605.05115) on ESM-2.

WHAT THEY DO, AND WHAT IT BECOMES HERE
--------------------------------------
They pick a concept domain Z with known ordering (weekdays), fit an activation manifold
M_h through per-concept activation centroids and a behavior manifold M_y through the
corresponding output distributions, and show (i) the two are approximately isometric,
(ii) interpolating along M_h induces behavior that follows M_y while the chord
"teleports", and (iii) optimizing an activation path to follow M_y recovers M_h.

Their Z is a small ordered token set and their endpoints are centroids of the same prompt
template. Two proteins have different lengths and different content, so there is no
position-wise interpolation between them. The translation that does work:

  their concept centroid  ->  our PROPERTY-QUANTILE centroid.

Bin real UniRef50 proteins by a whole-sequence property, average the hook-layer activation
over proteins and residues in each bin, and the curve through those centroids is M_h. The
diff-of-means steering vector every Exp B run uses is exactly c_high - c_low, i.e. the
CHORD between two points of this curve, so the comparison lands on the operator we already
report rather than beside it.

Behavior space is the model's output distribution over the 20 amino acids, averaged over
positions. That is the right Z here: it is what the head actually emits, and all three
steerable properties are functions of it.

THE THIRD ARM, WHICH IS OURS
----------------------------
Their M_h is a spline through LABELLED centroids: it needs the conceptual ordering, which
they name as their method's main limitation (their SS8). A GLP supplies E(h) = -log p(h)
directly, so this script adds a `glp` arm whose path is a geodesic under the density metric
G_E with no spline, no centroids and no ordering. The three arms are then the three
geometries of their Defn. 1: G_I (chord), G_E (glp), and the fitted-manifold proxy.

Stages (run with --stage):
  isometry  their SS2: is M_h <-> M_y an isometry for a biochemical property?
            This is the precondition for everything else. A continuous property need not
            have the ordered discrete structure their concepts have, and if the isometry
            fails that is itself the result.
  steering  their SS3.2: chord vs spline vs glp path, scored by cumulative Bhattacharyya
            distance of the induced behavior trajectory to M_y (their Eq. 3).

Usage:
  python scripts/adhoc_manifold_pullback.py --stage isometry \
      --config configs/configs_lucia/esm8m_500m_4096_d24.yaml \
      --ckpt <run>/checkpoints/glp_final.pt --scaler <run>/checkpoints/rep_statistics.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from adhoc_geodesic_steering import AA20, _HeadForward, glp_energy  # noqa: E402
from glp_plm.config import load_config  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402


# ---------------------------------------------------------------- manifolds
def fit_curve(points: np.ndarray, n_out: int) -> np.ndarray:
    """Natural cubic spline through `points` (B, d), resampled to `n_out` waypoints.

    Their protocol is a cubic spline through the centroids in a PCA subspace, with the
    ordinal index of each concept as the intrinsic coordinate; a property quantile is
    ordinal in exactly the same way, so the index is the coordinate here too.
    """
    from scipy.interpolate import CubicSpline
    u = np.arange(len(points), dtype=float)
    cs = CubicSpline(u, points, axis=0, bc_type="natural")
    return cs(np.linspace(0, len(points) - 1, n_out))


def arc_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def hellinger_embed(p: np.ndarray) -> np.ndarray:
    """Simplex -> sphere. Hellinger distance becomes Euclidean/sqrt(2) after this map,
    which is what lets a spline be fitted with ordinary tools (their SS2.2)."""
    return np.sqrt(np.clip(p, 0.0, None))


def bhattacharyya(p: np.ndarray, q: np.ndarray) -> float:
    return float(-np.log(np.clip((np.sqrt(p) * np.sqrt(q)).sum(), 1e-12, None)))


# ---------------------------------------------------------------- centroids
def build_centroids(head: _HeadForward, seqs_by_bin, device):
    """Activation centroid (mean over proteins and residues) and behavior centroid (mean
    output distribution over the 20 AAs) per property bin."""
    acts, behs = [], []
    for bi, seqs in enumerate(seqs_by_bin):
        A, B = [], []
        for s in seqs:
            tok = head.tokens(s)
            with torch.no_grad():
                H = head.hidden(tok)                       # (1, L+2, d)
                h = H[0, 1:-1, :]                          # real residues
                lg = head.logits_from(H, tok)[0, 1:-1, :][:, head.aa_ids]
                p = torch.softmax(lg, dim=-1).mean(0)      # (20,) mean over positions
            A.append(h.mean(0).float().cpu().numpy())
            B.append(p.float().cpu().numpy())
        acts.append(np.mean(A, axis=0))
        behs.append(np.mean(B, axis=0))
        print(f"  bin {bi}: n={len(seqs)}", flush=True)
    return np.stack(acts), np.stack(behs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["isometry", "steering"], default="isometry")
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scaler", default=None)
    ap.add_argument("--property", default="gravy",
                    choices=["gravy", "charge", "instability"])
    ap.add_argument("--n-raw", type=int, default=4000, help="UniRef50 sequences to sample")
    ap.add_argument("--n-bins", type=int, default=8)
    ap.add_argument("--per-bin", type=int, default=25)
    ap.add_argument("--min-len", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--n-pca", type=int, default=64, help="their subspace dimension")
    ap.add_argument("--n-way", type=int, default=50, help="waypoints per path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-ref", type=int, default=8, help="proteins per end bin for the corrector")
    ap.add_argument("--n-eval-per-bin", type=int, default=3)
    ap.add_argument("--eta", type=float, default=0.05)
    ap.add_argument("--t-energy", type=float, default=0.1)
    ap.add_argument("--n-rep", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = load_config(args.config)

    # ---- pool, binned by the property ------------------------------------------------
    from build_property_contrast import sample_property_pool
    pool = sample_property_pool(args.n_raw, args.min_len, args.max_len, args.seed)
    pool = sorted(pool, key=lambda t: t[1][args.property])
    vals = np.array([p[args.property] for _, p in pool])
    print(f"[pool] n={len(pool)}  {args.property} range "
          f"{vals.min():+.3f} .. {vals.max():+.3f}")

    edges = np.quantile(vals, np.linspace(0, 1, args.n_bins + 1))
    seqs_by_bin, bin_vals = [], []
    for b in range(args.n_bins):
        lo, hi = edges[b], edges[b + 1]
        idx = [i for i, v in enumerate(vals) if (lo <= v < hi or (b == args.n_bins - 1 and v == hi))]
        if len(idx) > args.per_bin:
            idx = list(rng.choice(idx, args.per_bin, replace=False))
        seqs_by_bin.append([pool[i][0] for i in idx])
        bin_vals.append(float(np.mean([vals[i] for i in idx])))
    print(f"[bins] mean {args.property} per bin: "
          + " ".join(f"{v:+.3f}" for v in bin_vals))

    scaler = Scaler.load(args.scaler).to(device)
    glp = GLPDenoiser(cfg.model).to(device).eval()
    glp.load_state_dict(torch.load(args.ckpt, map_location=device))
    for q in glp.parameters():
        q.requires_grad_(False)

    head = _HeadForward(cfg.data.model_name, cfg.data.layer, device, args.property)
    head.validate(seqs_by_bin[0][0])

    print("[centroids]")
    C_act, C_beh = build_centroids(head, seqs_by_bin, device)

    # ---- PCA subspace (their SS A.3: fit the manifold in 64 PCA dims) ----------------
    mu = C_act.mean(0)
    X = C_act - mu
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(args.n_pca, Vt.shape[0])
    P = Vt[:k]                                        # (k, d)
    C_act_p = X @ P.T                                 # (B, k)

    # ---- the two manifolds ------------------------------------------------------------
    Mh = fit_curve(C_act_p, args.n_way)
    My = fit_curve(hellinger_embed(C_beh), args.n_way)
    My = My / np.linalg.norm(My, axis=1, keepdims=True)   # keep the fit on the sphere

    if args.stage == "isometry":
        # their SS2.3: geodesic distance on M_h vs on M_y, against the chord baseline
        rows = []
        for i in range(args.n_bins):
            for j in range(i + 1, args.n_bins):
                ti = i * (args.n_way - 1) / (args.n_bins - 1)
                tj = j * (args.n_way - 1) / (args.n_bins - 1)
                a, b = int(round(ti)), int(round(tj))
                d_mh = arc_length(Mh[a:b + 1])
                d_my = arc_length(My[a:b + 1]) / np.sqrt(2)      # -> Hellinger units
                d_chord = float(np.linalg.norm(C_act_p[i] - C_act_p[j]))
                rows.append((d_mh, d_my, d_chord, i, j))
        R = np.array([r[:3] for r in rows])
        from scipy import stats
        r_mf = stats.pearsonr(R[:, 0], R[:, 1])
        r_ch = stats.pearsonr(R[:, 2], R[:, 1])
        print(f"\n[isometry] n_pairs={len(R)}")
        print(f"  on-manifold activation  vs behavior manifold : r={r_mf.statistic:+.3f}  p={r_mf.pvalue:.1e}")
        print(f"  chord (Euclidean) activation vs behavior mfld: r={r_ch.statistic:+.3f}  p={r_ch.pvalue:.1e}")
        print(f"\n  Their weekdays: manifold r=0.99, linear r=0.89. An isometry here means "
              f"\n  the property-ordered activation curve and the output-distribution curve "
              f"\n  are two views of the same structure; a weak r means a continuous "
              f"\n  biochemical property does not carry the ordered structure their "
              f"\n  discrete concepts do, which bounds the whole programme.")
        if args.out:
            np.savez(args.out, pairs=R, bin_vals=np.array(bin_vals),
                     C_act=C_act, C_beh=C_beh, Mh=Mh, My=My,
                     r_manifold=r_mf.statistic, r_chord=r_ch.statistic)
            print(f"\n[saved] {args.out}")
        return

    # =================================================================== steering
    # Their SS3.2: traverse the curve from the first bin to the last by three different
    # geometries and score the behaviour each one induces.
    #
    # How a waypoint is APPLIED. They replace the activation outright, which works because
    # their endpoints are centroids of one prompt template. A protein's activation carries
    # its own sequence, so replacing it destroys the protein. We apply the waypoint as an
    # OFFSET instead, h_i -> h_i + (w - c_0) at every residue. That is not a weaker
    # analogue: at t=1 the offset is exactly c_last - c_first, i.e. the diff-of-means
    # vector every Exp B run already uses, so the chord arm IS our canonical steering and
    # the other two arms are alternative routes to the same destination.
    c0, c1 = C_act[0], C_act[-1]

    # ---- arm 1: chord, the operator we report -----------------------------------------
    ts = np.linspace(0, 1, args.n_way)
    chord = np.stack([c0 + t * (c1 - c0) for t in ts])

    # ---- arm 2: the fitted manifold, which needs the property ordering ----------------
    manifold = fit_curve(C_act_p, args.n_way) @ P + mu        # back to activation space

    # ---- arm 3: the GLP density geodesic, which needs nothing -------------------------
    # Predictor-corrector on the OFFSET, with the corrector gradient taken on real
    # per-residue activations shifted by that offset: the GLP was trained on residues, and
    # a position-averaged centroid is not a sample from the distribution it learned.
    ref = []
    for seqs in seqs_by_bin[:1] + seqs_by_bin[-1:]:
        for s_ in seqs[:args.n_ref]:
            with torch.no_grad():
                ref.append(head.hidden(head.tokens(s_))[0, 1:-1, :])
    REF = torch.cat(ref, 0)                                    # (sum L, d)
    print(f"[glp arm] corrector gradient on {REF.shape[0]} real residues")

    step = torch.tensor((c1 - c0) / (args.n_way - 1), dtype=torch.float32, device=device)
    delta = torch.zeros_like(step)
    glp_path = [c0.copy()]
    for _ in range(args.n_way - 1):
        delta = delta + step                                   # predictor
        d = delta.detach().requires_grad_(True)
        z = scaler.standardize(REF + d)
        g = torch.autograd.grad(glp_energy(glp, z, args.t_energy, args.n_rep).mean(), d)[0]
        delta = (d - args.eta * g).detach()                    # corrector
        glp_path.append(c0 + delta.float().cpu().numpy())
    glp_path = np.stack(glp_path)

    # ---- score each arm ----------------------------------------------------------------
    eval_seqs = [s_ for seqs in seqs_by_bin for s_ in seqs[:args.n_eval_per_bin]]
    print(f"[eval] {len(eval_seqs)} proteins x {args.n_way} waypoints x 3 arms")
    My_sq = My ** 2                                            # back to the simplex
    out = {}
    for name, path in [("chord", chord), ("manifold", manifold), ("glp", glp_path)]:
        E_bc, E_glp, traj = [], [], []
        for wi, w in enumerate(path):
            off = torch.tensor(w - c0, dtype=torch.float32, device=device)
            ps = []
            for s_ in eval_seqs:
                tok = head.tokens(s_)
                with torch.no_grad():
                    H = head.hidden(tok)
                    H[0, 1:-1, :] = H[0, 1:-1, :] + off
                    lg = head.logits_from(H, tok)[0, 1:-1, :][:, head.aa_ids]
                    ps.append(torch.softmax(lg, -1).mean(0).float().cpu().numpy())
            p_mean = np.mean(ps, axis=0)
            E_bc.append(min(bhattacharyya(p_mean, q) for q in My_sq))
            traj.append(p_mean)
            with torch.no_grad():
                z = scaler.standardize(REF + off)
                E_glp.append(float(glp_energy(glp, z, args.t_energy, 16).mean()))
        out[name] = dict(E_bc=np.array(E_bc), E_glp=np.array(E_glp),
                         traj=np.stack(traj), path=path)
        print(f"  {name:9s} cumulative behaviour energy {np.sum(E_bc):8.3f}   "
              f"mean GLP energy {np.mean(E_glp):.4f}   path length {arc_length(path):8.3f}")

    print("\n[read] cumulative behaviour energy is their Eq. 3: how far the induced output")
    print("  trajectory strays from what the model emits naturally. Lower is better, and")
    print("  it is the only column none of the three arms optimises. The GLP arm is the")
    print("  unsupervised one: no spline, no centroid ordering.")
    if args.out:
        np.savez(args.out, bin_vals=np.array(bin_vals), C_act=C_act, C_beh=C_beh,
                 My=My, **{f"{k}_{m}": v[m] for k, v in out.items()
                           for m in ("E_bc", "E_glp", "traj", "path")})
        print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
