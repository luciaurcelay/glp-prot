#!/usr/bin/env python
"""Meta-neuron attribution: who moved this activation, where, and when?

1-D probing asks what a meta-neuron CORRELATES with. This asks what it DOES, which the
architecture lets us answer exactly rather than by regression.

The decomposition
-----------------
The denoiser is `u = out_proj(LN(in_proj(z) + sum_b down_proj_b(m_b)))`, i.e. a purely
additive residual stream read out by a linear map. LayerNorm centers (linear), scales by
gamma (linear) and divides by sigma (ONE scalar per row). So writing

    omega_{b,i} = W_out @ (gamma * center(W_down^b[:, i]))      in R^{d_in}

the velocity is EXACTLY

    u(z,t) = (1/sigma) * [ base(z) + sum_{b,i} m_{b,i}(z,t) * omega_{b,i} ] + const

with no approximation: the nonlinearity decides how large each scalar m_{b,i} is, never
where it writes. `--validate` checks this against the model's own forward pass, and the
whole method is void if that check fails, so it runs first and prints the residual.

Because SDEdit's trajectory integrates u, the displacement decomposes the same way:

    z(0) - z(t0) = sum_steps dt * u  =  sum_{b,i} [ sum_steps dt * m_{b,i}/sigma ] * omega_{b,i}

so each meta-neuron gets an exact signed contribution to the final activation, and
projecting onto a concept direction v-hat gives an exact budget for how much of the move
along that concept each neuron caused, resolved by diffusion time.

What this is for
----------------
Applied at alpha=0 -- the plain correction, no steering -- the move along the GRAVY
direction IS the compositional drift of steering_history §14.5 finding 1 (Leu +5.9pp,
+1.15 dGRAVY, unexplained since). This localises it: which units write it, and at which t.

It is also decoder-free. Every number here lives in activation space, so none of it is
subject to the decoding-loop fixed point (§13 finding 5) that bounds every steering
result in this project.

Usage (GPU):
  python scripts/adhoc_meta_neuron_attribution.py --contrast <...>/gravy_contrast.json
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
from glp_plm.diffusion.scaler import Scaler  # noqa: E402
from glp_plm.model.glp import GLPDenoiser  # noqa: E402


def write_directions(model) -> torch.Tensor:
    """omega: (n_blocks*d_mlp, d_in) -- where each meta-neuron writes, in activation space.

    center() is LayerNorm's mean subtraction, which is linear and so folds in here; the
    1/sigma factor is per-row and cannot, so it is applied at attribution time.
    """
    gamma = model.ln.weight.detach()                     # (d_model,)
    w_out = model.out_proj.weight.detach()               # (d_in, d_model)
    cols = []
    for blk in model.blocks:
        w = blk.down_proj.weight.detach()                # (d_model, d_mlp)
        w = w - w.mean(dim=0, keepdim=True)              # center() per meta-neuron
        cols.append((w_out @ (gamma.unsqueeze(1) * w)).T)   # (d_mlp, d_in)
    return torch.cat(cols, dim=0)


def forward_parts(model, z, t):
    """(u, m, inv_sigma) for standardized z at scalar time t, in one pass."""
    t_vec = t.expand(z.shape[0]) if t.ndim == 0 else t
    t_emb = model.time_embed(t_vec.to(z.device))
    x = model.in_proj(z)
    ms = []
    for blk in model.blocks:
        x, m = blk(x, t_emb, return_meta_neuron=True)
        ms.append(m)
    # LayerNorm's own sigma, recomputed on the final residual stream
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    inv_sigma = 1.0 / torch.sqrt(var + model.ln.eps)
    u = model.out_proj(model.ln(x))
    return u, torch.cat(ms, dim=-1), inv_sigma.squeeze(-1)


def base_term(model, z, inv_sigma):
    """The part of u that is NOT written by any meta-neuron: in_proj(z) and the biases."""
    gamma, beta = model.ln.weight.detach(), model.ln.bias.detach()
    w_out, b_out = model.out_proj.weight.detach(), model.out_proj.bias.detach()
    x = model.in_proj(z)
    for blk in model.blocks:
        x = x + blk.down_proj.bias.detach()
    x = x - x.mean(dim=-1, keepdim=True)
    return inv_sigma.unsqueeze(-1) * (gamma * x) @ w_out.T + beta @ w_out.T + b_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/configs_lucia/esm8m_500m_4096_d24.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scaler", default=None)
    ap.add_argument("--contrast", required=True, help="<run>/gravy_contrast.json")
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--t-start", type=float, default=0.7)
    ap.add_argument("--sde-steps", type=int, default=20)
    ap.add_argument("--top", type=int, default=15, help="meta-neurons to list")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the per-neuron budget as .npz")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(args.config)
    scaler = Scaler.load(args.scaler).to(device)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    gd = json.load(open(args.contrast))
    v = torch.tensor(gd["vector"], dtype=torch.float32, device=device)
    vhat = v / v.norm()
    starts = [h["sequence"] for h in gd["heldout"][:args.n_seqs]]

    omega = write_directions(model)                       # (n_mn, d_in)
    n_blocks, d_mlp = len(model.blocks), model.blocks[0].d_mlp
    omega_v = omega @ vhat                                # (n_mn,) write along the concept
    print(f"[attr] {n_blocks} blocks x {d_mlp} = {omega.shape[0]} meta-neurons, "
          f"d_in={omega.shape[1]}")
    print(f"[attr] |omega . vhat|: mean {omega_v.abs().mean():.5f}, "
          f"max {omega_v.abs().max():.5f}")

    extractor = ActivationExtractor(cfg.data.model_name, cfg.data.layer, device=device)

    # ---- 1. the decomposition must reproduce the model's own forward pass -----------
    acts0 = torch.as_tensor(extractor.extract_single(starts[0]),
                            dtype=torch.float32, device=device)
    z0 = scaler.standardize(acts0)
    with torch.no_grad():
        t_probe = torch.tensor(0.5, device=device)
        u_true, m, inv_s = forward_parts(model, z0, t_probe)
        u_rec = base_term(model, z0, inv_s) + inv_s.unsqueeze(-1) * (m @ omega)
    err = (u_true - u_rec).abs().max().item()
    rel = err / u_true.abs().max().item()
    print(f"\n[validate] max|u_model - u_decomposed| = {err:.3e}  (relative {rel:.2e})")
    if rel > 1e-4:
        print("[validate] FAILED -- the decomposition does not reproduce the model. "
              "Every number below would be meaningless; stopping.")
        sys.exit(1)
    print("[validate] OK: the velocity is exactly a sum of gated fixed write directions.\n")

    # ---- 2. attribution along the SDEdit trajectory ---------------------------------
    ts = torch.linspace(args.t_start, 0.0, args.sde_steps + 1, device=device)
    budget = torch.zeros(omega.shape[0], device=device)       # per-neuron, along vhat
    per_step = torch.zeros(args.sde_steps, device=device)     # total move along vhat
    base_move = 0.0
    measured = 0.0
    for si, seq in enumerate(starts):
        acts = torch.as_tensor(extractor.extract_single(seq),
                               dtype=torch.float32, device=device)
        z = scaler.standardize(acts)
        g = torch.Generator(device=device).manual_seed(args.seed * 1000 + si)
        eps = torch.randn(z.shape, device=device, generator=g, dtype=z.dtype)
        z_t = (1.0 - args.t_start) * z + args.t_start * eps
        z_begin = z_t.clone()
        with torch.no_grad():
            for i in range(args.sde_steps):
                dt = (ts[i + 1] - ts[i])                      # negative: t decreases
                u, m, inv_s = forward_parts(model, z_t, ts[i])
                contrib = dt * (inv_s.unsqueeze(-1) * m)      # (P, n_mn)
                budget += (contrib * omega_v).sum(dim=0)
                per_step[i] += float((dt * (u @ vhat)).sum())
                base_move += float(dt * (base_term(model, z_t, inv_s) @ vhat).sum())
                z_t = z_t + dt * u
        measured += float(((z_t - z_begin) @ vhat).sum())

    attributed = float(budget.sum()) + base_move
    print(f"[budget] measured move along v-hat (sum over residues): {measured:+.4f}")
    print(f"[budget] attributed (neurons + base):                   {attributed:+.4f}")
    print(f"[budget]   of which meta-neurons: {float(budget.sum()):+.4f}  "
          f"base/bias: {base_move:+.4f}")
    print(f"[budget] closure error: {abs(measured - attributed):.3e}\n")

    # ---- 3. where in t, and which units ---------------------------------------------
    print("Attribution by diffusion time (total move along v-hat per step):")
    print(f"{'t':>8} {'move':>12} {'cum %':>8}")
    tot = float(per_step.sum())
    cum = 0.0
    for i in range(args.sde_steps):
        cum += float(per_step[i])
        print(f"{float(ts[i]):>8.3f} {float(per_step[i]):>12.4f} "
              f"{100 * cum / tot if tot else float('nan'):>7.1f}%")

    order = budget.abs().argsort(descending=True)[:args.top]
    print(f"\nTop {args.top} meta-neurons by |contribution| along v-hat:")
    print(f"{'block':>6} {'unit':>6} {'contribution':>14} {'% of total':>11} {'omega.vhat':>11}")
    for idx in order.tolist():
        b, i = divmod(idx, d_mlp)
        print(f"{b:>6} {i:>6} {float(budget[idx]):>14.4f} "
              f"{100 * float(budget[idx]) / tot if tot else float('nan'):>10.1f}% "
              f"{float(omega_v[idx]):>11.5f}")

    frac = budget.abs().sort(descending=True).values.cumsum(0) / budget.abs().sum()
    for q in (10, 100, 1000):
        print(f"[concentration] top {q:>5} of {omega.shape[0]} units carry "
              f"{100 * float(frac[q - 1]):.1f}% of |attribution|")

    if args.out:
        np.savez(args.out, budget=budget.cpu().numpy(),
                 omega_v=omega_v.cpu().numpy(), per_step=per_step.cpu().numpy(),
                 ts=ts.cpu().numpy(), d_mlp=d_mlp, n_blocks=n_blocks)
        print(f"\n[attr] wrote {args.out}")


if __name__ == "__main__":
    main()
