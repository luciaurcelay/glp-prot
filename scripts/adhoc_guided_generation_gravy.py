#!/usr/bin/env python
"""Minimal smoke test: does manifold-guided steering (per-step gradient nudge on the
GRAVY meta-neuron, block 3 unit 980 of the 24-block/500M checkpoint -- feature_index
4820, test rho=0.815) raise REAL decoded-sequence GRAVY, the way the existing
diffmeans+SDEdit correction does?

Reuses the project's own masked-Gibbs decode loop (scripts/run_steering.py) UNCHANGED
-- `masked_gibbs_generate`'s `correct_fn` slot is swapped for a guided sampler instead
of plain SDEdit, `steer_fn` is identity (no diffmean push; guidance does the pushing).
Same 10 real held-out low-GRAVY starting proteins the canonical hydro run used
(gravy_contrast.json), same Exp B recipe (mask_fraction=0.10, n_rounds=30, t_start=0.7,
T=1.0, sample_mode='sample'). Two arms: plain SDEdit correction (existing baseline,
re-run here on the SAME 10 starts for a fair paired comparison) vs guided correction.
"""
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from run_steering import (ESMSteerer, glp_correct, masked_gibbs_generate,
                          seq_to_init_tokens)
from glp_plm.config import load_config
from glp_plm.diffusion.scaler import Scaler
from glp_plm.eval.steering_properties import gravy_score, is_degenerate_sequence
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device

CKPT = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/glp_final.pt"
SCALER = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/rep_statistics.pt"
CONFIG = "configs/configs_lucia/esm8m_500m_4096_d24.yaml"
CONTRAST = "runs/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json"
N_SEQS = 10
GUIDANCE_SCALE = 20.0   # the "sweet spot" from the activation-space smoke test
GRAVY_D_MLP, GRAVY_FEATURE_INDEX = 1280, 4820
GRAVY_BLOCK, GRAVY_UNIT = GRAVY_FEATURE_INDEX // GRAVY_D_MLP, GRAVY_FEATURE_INDEX % GRAVY_D_MLP


def target_activation(model, z_t, t):
    flat, _ = model._flatten(z_t)
    t_emb = model.time_embed(model._prep_t(t, flat.shape[0]))
    x = model.in_proj(flat)
    for i, block in enumerate(model.blocks):
        x, mn = block(x, t_emb, return_meta_neuron=True)
        if i == GRAVY_BLOCK:
            return mn[:, GRAVY_UNIT]
    raise RuntimeError


def guided_correct(model, scaler, acts_raw, t_start, num_steps, guidance_scale, device):
    z0 = scaler.standardize(acts_raw.detach().float().to(device))
    ts = torch.linspace(t_start, 0.0, num_steps + 1, device=device)
    eps = torch.randn(z0.shape, device=device)
    z = (1.0 - t_start) * z0 + t_start * eps
    for i in range(num_steps):
        t_cur, t_next = ts[i], ts[i + 1]
        with torch.no_grad():
            v = model(z, t_cur)
        z = z + (t_next - t_cur) * v
        if guidance_scale != 0.0:
            z = z.detach().requires_grad_(True)
            act = target_activation(model, z, t_cur)
            grad = torch.autograd.grad(act.sum(), z)[0]
            with torch.no_grad():
                gnorm = grad.flatten(-1).norm(dim=-1, keepdim=True).clamp_min(1e-8)
                znorm = z.flatten(-1).norm(dim=-1, keepdim=True)
                step_size = (t_cur - t_next).abs()
                z = (z + guidance_scale * step_size * znorm / z.shape[-1] ** 0.5
                     * grad / gnorm).detach()
        else:
            z = z.detach()
    return scaler.destandardize(z).cpu()


def main():
    device = get_device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    cfg = load_config(CONFIG)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(CKPT, map_location=device))
    scaler = Scaler.load(SCALER).to(device)

    steerer = ESMSteerer(cfg.data.model_name, cfg.data.layer, device)
    identity = lambda x: x  # noqa: E731

    contrast = json.load(open(CONTRAST))
    starts = contrast["heldout"][:N_SEQS]
    print(f"{len(starts)} real held-out low-GRAVY starting proteins "
         f"(mean natural GRAVY {sum(s['gravy'] for s in starts) / len(starts):.3f})")

    results = []
    for arm, correct_fn in [
        ("naive_sdedit", lambda a: glp_correct(model, scaler, a, t_start=0.7, num_steps=20,
                                               device=device)),
        ("guided", lambda a: guided_correct(model, scaler, a, t_start=0.7, num_steps=20,
                                            guidance_scale=GUIDANCE_SCALE, device=device)),
    ]:
        for s in starts:
            tokens = seq_to_init_tokens(steerer.tokenizer, s["sequence"])
            gen = torch.Generator().manual_seed(hash((arm, s["id"])) % 2**31)
            seq = masked_gibbs_generate(
                steerer, tokens, steer_fn=identity, correct_fn=correct_fn,
                mask_fraction=0.10, n_rounds=30, stabilize_tol=0.0,
                sample_mode="sample", temperature=1.0, generator=gen, device=device,
            )
            g0 = s["gravy"]
            g1 = gravy_score(seq)
            deg = is_degenerate_sequence(seq)
            results.append(dict(arm=arm, id=s["id"], gravy_init=g0, gravy_final=g1,
                                delta=g1 - g0, degenerate=deg, seq=seq))
            print(f"[{arm}] id={s['id']:>2} gravy {g0:+.3f} -> {g1:+.3f}  "
                 f"(delta {g1 - g0:+.3f})  degenerate={deg}")

    print("\n=== summary ===")
    import statistics as st
    for arm in ["naive_sdedit", "guided"]:
        rows = [r for r in results if r["arm"] == arm]
        clean = [r for r in rows if not r["degenerate"]]
        print(f"{arm}: n={len(rows)}  degenerate={len(rows) - len(clean)}/{len(rows)}  "
             f"mean_delta_gravy(all)={st.mean(r['delta'] for r in rows):+.3f}  "
             f"mean_delta_gravy(non-degenerate, n={len(clean)})="
             f"{(st.mean(r['delta'] for r in clean) if clean else float('nan')):+.3f}")

    out_path = Path("runs/adhoc_scripts/guided_generation_gravy_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
