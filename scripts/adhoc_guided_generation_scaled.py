#!/usr/bin/env python
"""Scaled-up version of adhoc_guided_generation_{gravy,diffmean}.py: all 40 real held-out
low-GRAVY starting proteins (the full "up" pool `steering_diffmean_hydro_bidir_n40` used),
three arms sharing the SAME starts and SAME per-(arm,id) seeds:

  naive_sdedit       -- plain SDEdit correction (existing baseline)
  guided_metaneuron  -- manifold-guided steering on the GRAVY meta-neuron (block 3 unit 980)
  guided_diffmean    -- manifold-guided steering on the validated diff-of-means GRAVY vector

Unlike the two n=10 pilots this fully seeds every random draw (including SDEdit's own
noise, previously left to the global RNG -- see the two pilots' docstrings/results for why
that made their naive-arm numbers non-reproducible run-to-run), so all three arms are a
clean paired comparison over the same 40 starts.

Not part of the paper -- proof of concept only, scaled up from the two n=10 smoke tests
that motivated it (adhoc_guided_generation_gravy.py, adhoc_guided_generation_diffmean.py).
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
N_SEQS = 40
GUIDANCE_SCALE = 20.0
GRAVY_D_MLP, GRAVY_FEATURE_INDEX = 1280, 4820
GRAVY_BLOCK, GRAVY_UNIT = GRAVY_FEATURE_INDEX // GRAVY_D_MLP, GRAVY_FEATURE_INDEX % GRAVY_D_MLP


def make_metaneuron_target():
    def target_activation(model, z_t, t):
        flat, _ = model._flatten(z_t)
        t_emb = model.time_embed(model._prep_t(t, flat.shape[0]))
        x = model.in_proj(flat)
        for i, block in enumerate(model.blocks):
            x, mn = block(x, t_emb, return_meta_neuron=True)
            if i == GRAVY_BLOCK:
                return mn[:, GRAVY_UNIT]
        raise RuntimeError
    return target_activation


def make_vector_target(v: torch.Tensor, scaler: Scaler):
    def target_activation(model, z_t, t):
        raw = scaler.destandardize(z_t)
        return (raw * v.to(raw.device)).sum(dim=-1)
    return target_activation


def guided_correct(model, scaler, acts_raw, t_start, num_steps, guidance_scale, device,
                   target_fn, generator=None):
    z0 = scaler.standardize(acts_raw.detach().float().to(device))
    ts = torch.linspace(t_start, 0.0, num_steps + 1, device=device)
    eps = torch.randn(z0.shape, device=device, generator=generator)
    z = (1.0 - t_start) * z0 + t_start * eps
    for i in range(num_steps):
        t_cur, t_next = ts[i], ts[i + 1]
        with torch.no_grad():
            v_field = model(z, t_cur)
        z = z + (t_next - t_cur) * v_field
        if guidance_scale != 0.0:
            z = z.detach().requires_grad_(True)
            act = target_fn(model, z, t_cur)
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
    v = torch.tensor(contrast["vector"], dtype=torch.float32)
    metaneuron_fn = make_metaneuron_target()
    diffmean_fn = make_vector_target(v, scaler)
    print(f"diffmean vector: dim={v.shape[0]} norm={v.norm().item():.4f}  "
         f"metaneuron: block={GRAVY_BLOCK} unit={GRAVY_UNIT}")

    starts = contrast["heldout"][:N_SEQS]
    print(f"{len(starts)} real held-out low-GRAVY starting proteins "
         f"(mean natural GRAVY {sum(s['gravy'] for s in starts) / len(starts):.3f})")

    def make_correct_fn(arm, g_dev):
        if arm == "naive_sdedit":
            return lambda a: glp_correct(model, scaler, a, t_start=0.7, num_steps=20,
                                         device=device, generator=g_dev)
        target_fn = metaneuron_fn if arm == "guided_metaneuron" else diffmean_fn
        return lambda a: guided_correct(model, scaler, a, t_start=0.7, num_steps=20,
                                        guidance_scale=GUIDANCE_SCALE, device=device,
                                        target_fn=target_fn, generator=g_dev)

    results = []
    for arm in ["naive_sdedit", "guided_metaneuron", "guided_diffmean"]:
        for s in starts:
            seed_i = hash((arm, s["id"])) % 2**31
            gen = torch.Generator().manual_seed(seed_i)
            g_dev = torch.Generator(device=device).manual_seed(seed_i)
            correct_fn = make_correct_fn(arm, g_dev)
            tokens = seq_to_init_tokens(steerer.tokenizer, s["sequence"])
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
                 f"(delta {g1 - g0:+.3f})  degenerate={deg}", flush=True)

    print("\n=== summary ===")
    import statistics as st
    for arm in ["naive_sdedit", "guided_metaneuron", "guided_diffmean"]:
        rows = [r for r in results if r["arm"] == arm]
        clean = [r for r in rows if not r["degenerate"]]
        print(f"{arm}: n={len(rows)}  degenerate={len(rows) - len(clean)}/{len(rows)}  "
             f"mean_delta_gravy(all)={st.mean(r['delta'] for r in rows):+.3f}  "
             f"mean_delta_gravy(non-degenerate, n={len(clean)})="
             f"{(st.mean(r['delta'] for r in clean) if clean else float('nan')):+.3f}")

    out_path = Path("runs/adhoc_scripts/guided_generation_scaled_n40_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
