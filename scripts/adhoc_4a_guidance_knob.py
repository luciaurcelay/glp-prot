#!/usr/bin/env python
"""Does step 4A's guidance knob actually move the activation along v?

The 4A pilot (eta 0/1/5/20/50, 3 starts/direction) produced no usable operating window:
the attributable divergence is ~0 at eta<=20 and at eta=50 the sequences collapse
(pseudo-perplexity 2.4-3.3, composition distance 69pp). Its only mechanistic column,
`target_projection_mean`, goes DOWN with eta in BOTH directions -- but that column is
measured on the RE-EMBEDDED final sequence, so it cannot separate

  (a) the guidance never moved the activation (a bug, or eta mis-scaled), from
  (b) the guidance moved it and the decoding loop ate the result

and SS19.3 already measured that re-embedding keeps only ~5% of an activation-space gap,
so (b) alone would mostly erase it.

This measures the operator ALONE, with no decoder in the loop: take real held-out
activations, run `glp_guide` at each eta with the SAME generator seed, and report the mean
projection onto the unit contrast direction. Everything except the push is held fixed, so
the eta=0 row is the exact control (`sample_on_manifold_guided` at eta=0 reproduces plain
SDEdit bit for bit) and each row's difference from it is the push's whole effect.

Read it as a monotonicity check, not an effect size:
  * projection rises with eta, symmetric in sign  -> the operator works, 4A's null is the
    decoder, and that is a finding parallel to SS19.3 rather than a failed experiment;
  * projection is flat, or falls in both signs    -> the knob is broken or mis-scaled and
    no full 4A run means anything until it is fixed.

Usage (GPU):
  python scripts/adhoc_4a_guidance_knob.py --contrast <...>/gravy_contrast.json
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
from glp_plm.diffusion.sampler import sample_on_manifold_guided  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--run", default=None, help="trained GLP run dir (for ckpt + scaler)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scaler", default=None)
    ap.add_argument("--contrast", required=True, help="<run>/gravy_contrast.json")
    ap.add_argument("--etas", default="0,1,5,20,50")
    ap.add_argument("--clamp-alphas", default="",
                    help="also run the CLAMP operator (h+alpha*v renormalized, then "
                         "glp_correct) at these alphas, on the same sequences and seeds. "
                         "This is what puts the two operators on one activation-space "
                         "axis: without it, 'guided moves the activation but the decoded "
                         "sequence does not change' cannot be told apart from 'guided "
                         "pushes far less than the clamp does'.")
    ap.add_argument("--n-seqs", type=int, default=8, help="held-out starts to average over")
    ap.add_argument("--t-start", type=float, default=0.7)
    ap.add_argument("--sde-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.config)
    run = Path(args.run) if args.run else None
    ckpt = args.ckpt or (run / "checkpoints/glp_final.pt" if run else None)
    scal = args.scaler or (run / "checkpoints/rep_statistics.pt" if run else None)
    scaler = Scaler.load(scal).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device))

    gd = json.load(open(args.contrast))
    v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
    vhat = v / v.norm()
    # The low-GRAVY held-out starts: the same proteins the `up` direction steers from.
    starts = [h["sequence"] for h in gd["heldout"][:args.n_seqs]]
    print(f"[knob] {len(starts)} held-out starts, d={v.numel()}, ||v||={v.norm():.4f}")
    print(f"[knob] t_start={args.t_start} sde_steps={args.sde_steps} "
          f"(dt={args.t_start / args.sde_steps:.4f})")

    extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)
    etas = [float(x) for x in args.etas.split(",")]

    rows = {}
    for eta in etas:
        projs, losses, moved = [], [], []
        for si, seq in enumerate(starts):
            acts = torch.as_tensor(extractor.extract_single(seq),
                                   dtype=torch.float32, device=device)
            z0 = scaler.standardize(acts)

            def target_fn(z, t):
                return (scaler.destandardize(z) * v).sum(dim=-1)

            # One generator per (sequence, eta), seeded identically across etas: the
            # SDEdit noise draw is then the same, so the eta=0 row is this sequence's own
            # control and the difference is the push and nothing else.
            g = torch.Generator(device=device).manual_seed(args.seed * 1000 + si)
            z = sample_on_manifold_guided(model, z0, target_fn, num_steps=args.sde_steps,
                                          t_start=args.t_start, guidance_scale=eta,
                                          generator=g)
            out = scaler.destandardize(z).detach()
            projs.append(float((out @ vhat).mean()))
            moved.append(float((out - acts).norm() / acts.norm()))
            with torch.no_grad():
                losses.append(float(fm.per_sample_loss(model, scaler, out, n_repeats=16,
                                                       device=device).mean()))
        rows[eta] = (float(np.mean(projs)), float(np.mean(moved)), float(np.mean(losses)))

    # The clamp operator on the same starts and seeds: h + alpha*v with the norm
    # preserved (run_steering's line `steer`), then plain SDEdit, which is what
    # `glp_correct` is. Same measurement, so the two operators share one axis.
    clamp_rows = {}
    for alpha in [float(x) for x in args.clamp_alphas.split(",") if x.strip()]:
        projs, losses, moved = [], [], []
        for si, seq in enumerate(starts):
            acts = torch.as_tensor(extractor.extract_single(seq),
                                   dtype=torch.float32, device=device)
            edited = acts + alpha * v
            edited = edited * (acts.norm(dim=-1, keepdim=True)
                               / edited.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            g = torch.Generator(device=device).manual_seed(args.seed * 1000 + si)
            with torch.no_grad():
                z = sample_on_manifold_guided(model, scaler.standardize(edited),
                                              lambda z, t: (z * 0).sum(dim=-1),
                                              num_steps=args.sde_steps,
                                              t_start=args.t_start, guidance_scale=0.0,
                                              generator=g)
            out = scaler.destandardize(z).detach()
            projs.append(float((out @ vhat).mean()))
            moved.append(float((out - acts).norm() / acts.norm()))
            with torch.no_grad():
                losses.append(float(fm.per_sample_loss(model, scaler, out, n_repeats=16,
                                                       device=device).mean()))
        clamp_rows[alpha] = (float(np.mean(projs)), float(np.mean(moved)),
                             float(np.mean(losses)))

    base = rows[0.0][0] if 0.0 in rows else float("nan")
    print()
    print(f"{'eta':>7} {'proj(out,vhat)':>15} {'vs eta=0':>10} {'||dz||/||z||':>13} {'GLP loss':>9}")
    for eta in etas:
        p, m, l = rows[eta]
        print(f"{eta:>7g} {p:>15.4f} {p - base:>10.4f} {m:>13.4f} {l:>9.4f}")
    for alpha in sorted(clamp_rows):
        p, m, l = clamp_rows[alpha]
        print(f"{('clamp a=' + format(alpha, 'g')):>7} {p:>15.4f} {p - base:>10.4f} "
              f"{m:>13.4f} {l:>9.4f}")
    print()
    print("[knob] `vs eta=0` is the push's whole effect in activation space, before any")
    print("       decoding. If it does not grow with eta, the full 4A run cannot be read.")
    if clamp_rows:
        print("[knob] The clamp rows share the measurement, the starts and the seeds, so")
        print("       a guided eta whose projection MATCHES a clamp alpha is a matched")
        print("       push in activation space -- and if that eta's decoded effect is")
        print("       null while the clamp alpha's is large, the decoder is what differs.")


if __name__ == "__main__":
    main()
