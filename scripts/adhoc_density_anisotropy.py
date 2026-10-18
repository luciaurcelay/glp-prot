#!/usr/bin/env python
"""Is the GLP's density radial, or does the shared offset cancel its anisotropy?

SS34 found that along every path tested, the GLP's energy is a near-perfect function of
how far the offset has moved and almost blind to its direction (r = 0.88-0.996). A radial
energy has a radial gradient, which cannot curve a path -- it can only shorten it, and a
2% shortening is exactly what the geodesic arm produced. That would explain SS32 and SS34
together.

Two explanations, and they call for different fixes:

  (a) The GLP's density really is close to isotropic around the data in this subspace.
      Then geodesic steering has nothing to work with on this host, full stop.
  (b) It is an artifact of the PROBE. A single offset shared by ~2000 residues averages
      their gradients; if each residue's density is anisotropic but in a different
      direction, the mean gradient keeps only the common radial component. Then the fix
      is per-residue offsets, or a manifold fitted on residues rather than on
      position-averaged centroids.

The discriminating statistic is the cancellation ratio

    ||mean_i grad_i||  /  mean_i ||grad_i||

which is 1 when every residue pulls the same way and ~1/sqrt(N) when they pull
independently. Reported against that sqrt(N) null.

Also measures, at several displacements along the property direction:
  - anisotropy of the per-residue gradient (how much of ||grad|| is radial vs tangential)
  - whether the corrector direction is parallel to the offset (radial) or not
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

from adhoc_geodesic_steering import _HeadForward, glp_energy  # noqa: E402
from glp_plm.config import load_config  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True)
    ap.add_argument("--property", default="gravy")
    ap.add_argument("--n-seqs", type=int, default=12)
    ap.add_argument("--t-energy", type=float, default=0.1)
    ap.add_argument("--n-rep", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    glp = GLPDenoiser(cfg.model).to(device).eval()
    glp.load_state_dict(torch.load(args.ckpt, map_location=device))
    for q in glp.parameters():
        q.requires_grad_(False)

    gd = json.load(open(args.contrast))
    v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
    vhat = v / v.norm()
    seqs = [h["sequence"] for h in gd["heldout"][:args.n_seqs]]

    head = _HeadForward(cfg.data.model_name, cfg.data.layer, device, args.property)
    H = []
    for s in seqs:
        with torch.no_grad():
            H.append(head.hidden(head.tokens(s))[0, 1:-1, :])
    REF = torch.cat(H, 0)                                   # (N, d)
    N, d = REF.shape
    hnorm = REF.norm(dim=-1).mean()
    print(f"[probe] {N} residues, d={d}, mean ||h|| = {hnorm:.3f}")
    print(f"[null]  independent residues would give a cancellation ratio ~ "
          f"1/sqrt(N) = {1/np.sqrt(N):.4f}\n")

    rows = []
    print(f"{'alpha':>7s} {'||mean g||':>11s} {'mean||g||':>11s} {'cancel':>8s} "
          f"{'x sqrtN null':>13s} {'radial frac':>12s} {'cos(g,offset)':>14s}")
    for alpha in [0.0, 0.1, 0.257, 0.5, 1.0]:
        off = (alpha * hnorm / v.norm()) * v
        x = (REF + off).detach().requires_grad_(True)
        z = scaler.standardize(x)
        # per-residue gradients: energy is a per-row scalar, so sum() gives each row its own
        g = torch.autograd.grad(glp_energy(glp, z, args.t_energy, args.n_rep).sum(), x)[0]
        gmean = g.mean(0)
        cancel = float(gmean.norm() / g.norm(dim=-1).mean())
        # how much of the MEAN gradient lies along the offset direction (radial)?
        if alpha > 0:
            u = off / off.norm()
            radial = float((gmean @ u).abs() / gmean.norm())
            cos = float((gmean @ u) / gmean.norm())
        else:
            radial, cos = float("nan"), float("nan")
        print(f"{alpha:7.3f} {float(gmean.norm()):11.4f} {float(g.norm(dim=-1).mean()):11.4f} "
              f"{cancel:8.4f} {cancel*np.sqrt(N):13.2f} {radial:12.3f} {cos:14.3f}")
        rows.append((alpha, float(gmean.norm()), float(g.norm(dim=-1).mean()), cancel, radial, cos))

    print("\n[read]")
    print("  cancel ~ 1/sqrt(N) (x sqrtN null ~ 1): residues pull in unrelated directions,")
    print("     the shared offset averages them away, and the probe -- not the GLP -- is")
    print("     what looks isotropic. Fix: per-residue offsets.")
    print("  cancel >> 1/sqrt(N): the residues agree, the mean gradient is real, and then")
    print("     'radial frac' decides. Near 1 means the density truly is radial here and")
    print("     a geodesic has nothing to exploit on this host.")
    if args.out:
        np.savez(args.out, rows=np.array(rows), n_residues=N, dim=d)
        print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
