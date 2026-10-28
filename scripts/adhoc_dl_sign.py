#!/usr/bin/env python
"""Does the steering edit make some positions MORE typical, and are those positions useful?

The question behind this: a selection rule that picks where the property and the prior
agree would move both axes at once, instead of trading one for the other the way all
fifteen rules in §42.1/§45 do. Such positions are the ones where

    dL_k = L(steer(h_k)) - L(h_k)  <  0,

i.e. where installing the property moves the activation TOWARD the manifold. On
hydrophobicity those should be under-packed hydrophobic pockets; on charge, exposed
positions that ought to be charged. The rule needs no per-property biology: the property
enters through `v` and the context is already in `h`, since layer-4 activations are
contextual.

**This script only answers whether such positions exist and whether they carry any
property gain.** It does not say they fold better; the GLP scores one residue's activation
at a time and has no model of the joint configuration, which is why §30 found the loss flat
while pTM collapsed. Nothing here licenses a foldability claim.

Three things it gets right that the obvious version gets wrong:

1. **Common random numbers.** `glp_energy` draws fresh noise per call, so L(h) and
   L(steer(h)) measured independently differ by ~sqrt(2) x the MC standard error of a
   4-repeat estimate. We are asking for the SIGN of their difference, so that noise can
   decide the answer outright. Here one `eps` is drawn per repeat and used for both terms,
   which cancels the shared noise exactly. `--independent-noise` reproduces the naive
   version so the size of the mistake is visible rather than argued.

2. **The real operator.** Steering is `diffmean_clamp`: `h + alpha*v` RENORMALISED to
   ||h|| (Huang et al. Eq. 1, `run_steering.py:166`). Adding `alpha*v` without the
   renormalisation inflates the norm, which can push a residue off-manifold for a reason
   that has nothing to do with direction. `scripts/adhoc_selector_rank_overlap.py` computes
   its `glp_dL` without the renormalisation, so §42.3's rho(glp_dL, off_manifold) = -0.713
   is measured on an operator the pipeline does not use; `--operator raw` reproduces it and
   the default `renorm` is what actually runs.

3. **A null direction.** "x% of positions have dL < 0" means nothing on its own: a
   direction that did nothing at all would give ~50%. Each real contrast is therefore
   compared against directions matched on norm --- `shuffle` permutes v's coordinates
   (same norm, same marginal, no direction) and `gauss` draws an isotropic vector of the
   same norm. A real effect is the real contrast's fraction departing from theirs.

Usage (CPU, no queue):
  python scripts/adhoc_dl_sign.py --ckpt ... --scaler ... \
      --contrast $GLP_RUNS_ROOT/steering_crg/steering_diffmean_hydro/gravy_contrast.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from adhoc_geodesic_steering import _HeadForward  # noqa: E402
from adhoc_selector_rank_overlap import gain_norepair_scores, spearman  # noqa: E402
from glp_plm.config import load_config  # noqa: E402
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402


def steer(h: torch.Tensor, v: torch.Tensor, alpha: float, operator: str) -> torch.Tensor:
    """The pipeline's edit. `renorm` is `diffmean_clamp` (run_steering.py:166)."""
    out = h + alpha * v
    if operator == "renorm":
        out = out * (h.norm(dim=-1, keepdim=True)
                     / out.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    return out


def paired_dL(glp, scaler, h: torch.Tensor, h_edit: torch.Tensor, t_fix: float,
              n_rep: int, generator: torch.Generator, shared: bool) -> torch.Tensor:
    """L(edit) - L(clean) with COMMON RANDOM NUMBERS across the two terms.

    The flow-matching loss at a fixed t is E_eps ||u(z_t, t) - (eps - z)||^2 with
    z_t = (1-t) z + t eps. The same `eps` is used for both z's, so the estimator of the
    DIFFERENCE has variance from the edit alone, not from two independent noise draws.
    """
    z0, z1 = scaler.standardize(h), scaler.standardize(h_edit)
    t = torch.full((z0.shape[0],), t_fix, device=z0.device)
    tb = t.unsqueeze(-1)
    tot0 = torch.zeros(z0.shape[0], device=z0.device)
    tot1 = torch.zeros(z0.shape[0], device=z0.device)
    for _ in range(n_rep):
        eps0 = torch.randn(z0.shape, generator=generator, device=z0.device)
        eps1 = eps0 if shared else torch.randn(z0.shape, generator=generator,
                                               device=z0.device)
        tot0 += ((glp((1 - tb) * z0 + tb * eps0, t) - (eps0 - z0)) ** 2).mean(-1)
        tot1 += ((glp((1 - tb) * z1 + tb * eps1, t) - (eps1 - z1)) ** 2).mean(-1)
    return (tot1 - tot0) / n_rep


def null_directions(v: torch.Tensor, kinds: List[str], generator: torch.Generator
                    ) -> Dict[str, torch.Tensor]:
    """Directions matched to `v` on norm but carrying no property information."""
    out: Dict[str, torch.Tensor] = {}
    n = v.norm()
    if "shuffle" in kinds:
        perm = torch.randperm(v.shape[0], generator=generator, device=v.device)
        out["shuffle"] = v[perm]
    if "gauss" in kinds:
        g = torch.randn(v.shape, generator=generator, device=v.device)
        out["gauss"] = g * (n / g.norm().clamp_min(1e-8))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--contrast", required=True, nargs="+",
                    help="one or more <property>_contrast.json; the property is read from "
                         "the file so several can be swept in one run")
    ap.add_argument("--alphas", default="0.25,1,5")
    ap.add_argument("--operator", default="renorm", choices=["renorm", "raw", "both"])
    ap.add_argument("--independent-noise", action="store_true",
                    help="reproduce the naive estimator (fresh eps per term) to show how "
                         "much of the answer the MC noise was deciding")
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--t-energy", type=float, default=0.1)
    ap.add_argument("--n-rep", type=int, default=16,
                    help="MC repeats; higher than the usual 4 because this reads a SIGN")
    ap.add_argument("--with-gain", action="store_true",
                    help="also score the expected property change per position and "
                         "cross-tabulate it against the sign of dL (the trap check: "
                         "dL<0 positions with no gain are 'edit where nothing changes')")
    ap.add_argument("--gain-chunk", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/dl_sign/dl_sign.json")
    args = ap.parse_args()

    device = args.device
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    glp = GLPDenoiser(cfg.model).to(device).eval()
    glp.load_state_dict(torch.load(args.ckpt, map_location=device))
    for q in glp.parameters():
        q.requires_grad_(False)

    alphas = [float(a) for a in args.alphas.split(",")]
    operators = ["renorm", "raw"] if args.operator == "both" else [args.operator]
    shared = not args.independent_noise
    report: dict = {"shared_noise": shared, "n_rep": args.n_rep, "results": []}

    print("=" * 94)
    print("dL = L(steer(h)) - L(h) per residue.  dL < 0 = the edit makes the activation "
          "MORE typical.")
    print(f"noise: {'COMMON random numbers' if shared else 'INDEPENDENT (naive)'}   "
          f"n_rep={args.n_rep}   t={args.t_energy}")
    print("A fraction only means something against the matched-norm nulls beside it.")
    print("=" * 94)

    for contrast_path in args.contrast:
        gd = json.load(open(contrast_path))
        prop = gd.get("property") or Path(contrast_path).stem.replace("_contrast", "")
        v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
        seqs = [h["sequence"] for h in gd["heldout"][:args.n_seqs]]
        head = _HeadForward(cfg.data.model_name, cfg.data.layer, device,
                            prop if prop in ("gravy", "charge", "instability") else "gravy")
        with torch.no_grad():
            per_seq = [head.hidden(head.tokens(s))[0, 1:-1, :] for s in seqs]
        H = torch.cat(per_seq, 0)
        print(f"\n### {prop}   {len(seqs)} sequences, {H.shape[0]} residues, "
              f"||v||={float(v.norm()):.3f}, mean ||h||={float(H.norm(dim=-1).mean()):.3f}")

        gen = torch.Generator(device=device).manual_seed(args.seed)
        nulls = null_directions(v, ["shuffle", "gauss"], gen)
        directions = {"real": v, **nulls}

        for operator in operators:
            print(f"\n  operator = {operator}"
                  + ("   <- the pipeline's" if operator == "renorm" else "   (no renorm)"))
            print(f"    {'alpha':>7} {'direction':>10} {'% dL<0':>9} {'mean dL':>11} "
                  f"{'median':>11} {'||edit||/||h||':>15}")
            for alpha in alphas:
                for name, vec in directions.items():
                    g = torch.Generator(device=device).manual_seed(args.seed)
                    with torch.no_grad():
                        He = steer(H, vec, alpha, operator)
                        d = paired_dL(glp, scaler, H, He, args.t_energy, args.n_rep,
                                      g, shared)
                    frac = float((d < 0).float().mean()) * 100.0
                    ratio = float((He.norm(dim=-1) / H.norm(dim=-1)).mean())
                    print(f"    {alpha:>7.3g} {name:>10} {frac:>8.1f}% {float(d.mean()):>11.4f} "
                          f"{float(d.median()):>11.4f} {ratio:>15.3f}")
                    report["results"].append(
                        {"property": prop, "operator": operator, "alpha": alpha,
                         "direction": name, "pct_negative": frac,
                         "mean": float(d.mean()), "median": float(d.median()),
                         "norm_ratio": ratio, "n": int(d.shape[0])})

        if args.with_gain and prop in ("gravy", "charge"):
            # The trap: positions where the edit is free because it changes nothing.
            alpha = alphas[len(alphas) // 2]
            g = torch.Generator(device=device).manual_seed(args.seed)
            with torch.no_grad():
                d = paired_dL(glp, scaler, H, steer(H, v, alpha, operators[0]),
                              args.t_energy, args.n_rep, g, shared)
            gain = np.concatenate([gain_norepair_scores(head, s, v, alpha, args.gain_chunk)
                                   for s in seqs])
            dn = d.cpu().numpy()
            neg, pos = dn < 0, dn >= 0
            rho = spearman(dn, gain)
            print(f"\n  TRAP CHECK at alpha={alpha} ({operators[0]}): expected property "
                  f"change of the edit, against dL")
            # The CORRELATION is the test and is always defined; the sign cross-tab needs
            # dL<0 positions to exist and usually they do not, which is itself the answer.
            # An earlier version printed rho only inside the cross-tab branch, so the one
            # number that decides the question was silently skipped for gravy.
            print(f"    Spearman(dL, gain) = {rho:+.3f}   (n={dn.size})")
            print("    POSITIVE means the positions that gain the most property are the "
                  "ones that\n    lose the most typicality -- i.e. ranking by low dL ranks "
                  "by low gain, and\n    'where the property fits' is 'where nothing "
                  "happens'.")
            entry = {"property": prop, "alpha": alpha, "operator": operators[0],
                     "n": int(dn.size), "n_neg": int(neg.sum()),
                     "spearman_dL_gain": rho}
            if neg.sum() and pos.sum():
                print(f"    dL < 0  (n={int(neg.sum()):>5}):  mean gain {gain[neg].mean():+.5f}")
                print(f"    dL >= 0 (n={int(pos.sum()):>5}):  mean gain {gain[pos].mean():+.5f}")
                entry.update(gain_neg=float(gain[neg].mean()),
                             gain_pos=float(gain[pos].mean()))
            else:
                print(f"    (no dL<0 positions at this alpha: n_neg={int(neg.sum())})")
            report.setdefault("trap_check", []).append(entry)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
