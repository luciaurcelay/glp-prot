#!/usr/bin/env python
"""Does the straight line between two real activations leave the manifold?

This is the base claim under every geometry-aware steering result (Wurgaft et al.,
arXiv:2605.05115): linear steering assumes a flat metric, so it interpolates along a chord
that can cut through regions where no real activation lives. If the chord does NOT leave
the manifold here, nothing built on top of that premise is worth running, so this measures
it first and cheaply, with no decoder in the loop.

The density geometry
--------------------
Their Definition 1 gives the density metric G_E(h) = (alpha*exp(-E(h)) + beta)^-1 * I with
E(h) ∝ -log p(h): movement is cheap where activations concentrate and expensive where they
are sparse, so geodesics prefer high-density routes. We do not fit a surface. A path is K
free waypoints between two fixed real endpoints, and we minimise the discrete path energy

    L(path) = sum_k  w(h_k) * ||h_{k+1} - h_k||^2 ,      w(h) = 1 / (alpha*exp(-E(h)) + beta)

by gradient descent on the interior waypoints. That is the whole method.

Why this matters for us: Wurgaft et al. fit the manifold with splines through concept
centroids, SUPERVISED by a known conceptual ordering (Monday->Tuesday->...), and name an
unsupervised protocol as the limitation of their work. A GLP IS p(h), so it supplies E(h)
with no centroids, no ordering and no surface fit. The `--energy` flag therefore also
offers the Gaussian (Mahalanobis) energy as the control this project always runs: if the
covariance bends the path the same way, the prior has bought nothing here either.

Energy proxy: we use the GLP's own flow-matching loss at a fixed t, which is the typicality
statistic this project already uses as the off-manifold diagnostic. It is a monotone proxy
for -log p, not a calibrated density, which is fine because the metric only needs a cost
landscape -- but it means absolute energies are not comparable across models.

Usage (GPU):
  python scripts/adhoc_density_geodesic.py --contrast <...>/gravy_contrast.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _bootstrap  # noqa: F401,E402

from glp_plm.config import load_config  # noqa: E402
from glp_plm.data.activation_extractor import ActivationExtractor  # noqa: E402
from glp_plm.diffusion import flow_matching as fm  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402


def glp_energy(model, scaler, z, t_fix, n_repeats, generator=None):
    """E(h) proxy: flow-matching loss at a fixed t, on STANDARDIZED z. Differentiable."""
    t = torch.full((z.shape[0],), t_fix, device=z.device)
    loss = 0.0
    for _ in range(n_repeats):
        eps = torch.randn(z.shape, device=z.device, generator=generator, dtype=z.dtype)
        tb = t.unsqueeze(-1)
        z_t = (1 - tb) * z + tb * eps
        loss = loss + ((model(z_t, t) - (eps - z)) ** 2).mean(-1)
    return loss / n_repeats


def gauss_energy(z, mu, prec):
    """Control: Mahalanobis energy, i.e. the Gaussian's own -log density up to a constant."""
    d = z - mu
    return 0.5 * ((d @ prec) * d).sum(-1)


def path_energy(path, w):
    """sum_k w_k * ||h_{k+1} - h_k||^2, with w evaluated at the segment midpoints."""
    seg = path[1:] - path[:-1]
    wmid = 0.5 * (w[1:] + w[:-1])
    return (wmid * (seg ** 2).sum(-1)).sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scaler", default=None)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--energy", default="glp", choices=["glp", "gauss"],
                    help="glp: the prior. gauss: Mahalanobis, the parity control.")
    ap.add_argument("--n-pairs", type=int, default=24,
                    help="(low-GRAVY, high-GRAVY) residue pairs to average over")
    ap.add_argument("--k-waypoints", type=int, default=15, help="interior waypoints")
    ap.add_argument("--steps", type=int, default=300, help="Adam steps per path")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--t-energy", type=float, default=0.1,
                    help="fixed diffusion time the energy proxy is read at")
    ap.add_argument("--n-repeats", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.05,
                    help="metric floor; caps how expensive the emptiest region can be")
    ap.add_argument("--knn-referee", type=int, default=0, metavar="K",
                    help="NEUTRAL REFEREE. Both arms are scored by the GLP above, which "
                         "the GLP arm also optimised -- so it wins partly by construction, "
                         "and all the GLP-vs-Gaussian comparison establishes on its own is "
                         "that the two DISAGREE about whether the chord is on-manifold. "
                         "This scores every waypoint by its mean distance to its K nearest "
                         "neighbours among real held-out activations instead: no model, no "
                         "fit, no stake in the answer. Use K~10.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    for p in model.parameters():
        p.requires_grad_(False)

    gd = json.load(open(args.contrast))
    lo = [h["sequence"] for h in gd["heldout"]]            # low-GRAVY held-out
    hi = [h["sequence"] for h in gd["heldout_high"]]       # high-GRAVY held-out
    extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)

    # Endpoints: real residue activations, one from a low-GRAVY protein and one from a
    # high-GRAVY protein. Both are genuine samples of p(h) by construction, so anything
    # the chord does between them is the chord's doing, not the endpoints'.
    rng = np.random.default_rng(args.seed)
    A, B = [], []
    for i in range(args.n_pairs):
        za = torch.as_tensor(extractor.extract_single(lo[i % len(lo)]),
                             dtype=torch.float32, device=device)
        zb = torch.as_tensor(extractor.extract_single(hi[i % len(hi)]),
                             dtype=torch.float32, device=device)
        A.append(scaler.standardize(za)[rng.integers(za.shape[0])])
        B.append(scaler.standardize(zb)[rng.integers(zb.shape[0])])
    A, B = torch.stack(A), torch.stack(B)
    print(f"[geo] {args.n_pairs} endpoint pairs, d={A.shape[-1]}, energy={args.energy}")

    if args.energy == "gauss":
        # Fit the Gaussian on the same standardized space; z is already whitened per-dim,
        # so the covariance is the residual correlation structure, not the identity.
        pool = torch.cat([scaler.standardize(
            torch.as_tensor(extractor.extract_single(s), dtype=torch.float32, device=device))
            for s in (lo + hi)[:40]], dim=0)
        mu = pool.mean(0)
        cov = torch.cov(pool.T) + 1e-3 * torch.eye(pool.shape[-1], device=device)
        prec = torch.linalg.inv(cov)
        print(f"[geo] Gaussian fitted on {pool.shape[0]} rows, cond={torch.linalg.cond(cov):.3g}")
        energy = lambda z: gauss_energy(z, mu, prec)                       # noqa: E731
    else:
        energy = lambda z: glp_energy(model, scaler, z, args.t_energy,     # noqa: E731
                                      args.n_repeats)

    K = args.k_waypoints
    ts = torch.linspace(0, 1, K + 2, device=device)[1:-1].unsqueeze(-1)

    straight_prof, geo_prof, lengths = [], [], []
    for i in range(args.n_pairs):
        a, b = A[i], B[i]
        mid0 = a + ts * (b - a)                     # straight-line initialisation
        mid = mid0.clone().requires_grad_(True)
        opt = torch.optim.Adam([mid], lr=args.lr)
        for _ in range(args.steps):
            opt.zero_grad()
            path = torch.cat([a.unsqueeze(0), mid, b.unsqueeze(0)], dim=0)
            w = 1.0 / (torch.exp(-energy(path)) + args.beta)
            path_energy(path, w).backward()
            opt.step()
        with torch.no_grad():
            p_str = torch.cat([a.unsqueeze(0), mid0, b.unsqueeze(0)], dim=0)
            p_geo = torch.cat([a.unsqueeze(0), mid.detach(), b.unsqueeze(0)], dim=0)
            # Always SCORE with the GLP, whichever energy shaped the path: the question is
            # whether the route is on the data manifold, not whether it minimised its own
            # objective (which it does by construction).
            straight_prof.append(glp_energy(model, scaler, p_str, args.t_energy, 16).cpu())
            geo_prof.append(glp_energy(model, scaler, p_geo, args.t_energy, 16).cpu())
            lengths.append((
                float((p_str[1:] - p_str[:-1]).norm(dim=-1).sum()),
                float((p_geo[1:] - p_geo[:-1]).norm(dim=-1).sum())))

    if args.knn_referee:
        # A model-free bank of real activations to measure "is this point where real
        # activations are?" without asking either density model.
        bank = torch.cat([scaler.standardize(torch.as_tensor(
            extractor.extract_single(s_), dtype=torch.float32, device=device))
            for s_ in (lo + hi)[:60]], dim=0)
        print(f"\n[referee] k-NN bank: {bank.shape[0]} real held-out activations, "
              f"K={args.knn_referee}")

        def knn(path):
            d = torch.cdist(path, bank)                       # (K+2, N)
            return d.topk(args.knn_referee, largest=False).values.mean(-1).cpu()

        with torch.no_grad():
            ks = torch.stack([knn(torch.cat([A[i].unsqueeze(0),
                                             A[i] + ts * (B[i] - A[i]),
                                             B[i].unsqueeze(0)], 0))
                              for i in range(args.n_pairs)]).numpy()
        kend = 0.5 * (ks[:, 0] + ks[:, -1])
        print(f"[referee] straight line, mean distance to the {args.knn_referee} nearest "
              f"real activations:")
        print(f"[referee]   endpoints {kend.mean():.4f} -> interior "
              f"{ks[:,1:-1].mean():.4f}  (bulge {ks[:,1:-1].mean()-kend.mean():+.4f})")
        print("[referee] A positive bulge here is model-free evidence that the chord does")
        print("          leave the data, which is what the GLP claims and the Gaussian denies.")

    S = torch.stack(straight_prof).numpy()      # (pairs, K+2)
    G = torch.stack(geo_prof).numpy()
    L = np.array(lengths)
    print(f"\n{'pos':>6} {'straight':>10} {'geodesic':>10} {'diff':>9}")
    for k in range(S.shape[1]):
        print(f"{k/(S.shape[1]-1):>6.2f} {S[:,k].mean():>10.4f} {G[:,k].mean():>10.4f} "
              f"{G[:,k].mean()-S[:,k].mean():>+9.4f}")
    ends = 0.5 * (S[:, 0] + S[:, -1])
    print(f"\n[geo] endpoints (real activations): GLP energy {ends.mean():.4f}")
    print(f"[geo] straight-line interior mean:   {S[:,1:-1].mean():.4f}  "
          f"(bulge over endpoints {S[:,1:-1].mean()-ends.mean():+.4f})")
    print(f"[geo] geodesic interior mean:        {G[:,1:-1].mean():.4f}  "
          f"(bulge {G[:,1:-1].mean()-ends.mean():+.4f})")
    rec = 1 - (G[:,1:-1].mean()-ends.mean()) / max(S[:,1:-1].mean()-ends.mean(), 1e-9)
    print(f"[geo] bulge removed by the geodesic: {100*rec:.1f}%")
    print(f"[geo] path length straight {L[:,0].mean():.3f} -> geodesic {L[:,1].mean():.3f} "
          f"({100*(L[:,1].mean()/L[:,0].mean()-1):+.1f}% detour)")
    print("\n[geo] If the straight-line bulge is ~0 the premise of geometry-aware steering")
    print("      does not hold here and nothing further is worth running.")


if __name__ == "__main__":
    main()
