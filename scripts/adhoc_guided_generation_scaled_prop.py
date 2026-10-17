#!/usr/bin/env python
"""Generalizes adhoc_guided_generation_scaled.py to any of the three steerable properties
(gravy, charge, instability): all 40 real held-out "up"-direction starts, three arms
(naive SDEdit, guided by the property's winning GLP meta-neuron, guided by the validated
diff-of-means vector for that property), fully seeded.

Not part of the paper -- proof of concept only.

Usage: python scripts/adhoc_guided_generation_scaled_prop.py --property {gravy,charge,instability}
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from run_steering import (ESMSteerer, glp_correct, masked_gibbs_generate,
                          seq_to_init_tokens)
from glp_plm.config import load_config
from glp_plm.diffusion.scaler import Scaler
from glp_plm.eval.steering_properties import PROPERTIES, is_degenerate_sequence
from glp_plm.model import GLPDenoiser
from glp_plm.utils import get_device

CKPT = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/glp_final.pt"
SCALER = "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24/checkpoints/rep_statistics.pt"
CONFIG = "configs/configs_lucia/esm8m_500m_4096_d24.yaml"
N_SEQS = 40
GUIDANCE_SCALE = 20.0
D_MLP = 1280

# Contrast files: gravy's predates the newer <output_dir>/steering_diffmean_<leaf> default
# and lives under runs/steering_crg/; charge/instability were built fresh under the
# config's own output_dir (scripts/build_property_contrast.py defaults).
CONTRAST_PATHS = {
    "gravy": "runs/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json",
    "charge": "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24_steering/"
              "steering_diffmean_charge/charge_contrast.json",
    "instability": "/gpfs/projects/bsc70/bsc070332/glp-prot-runs/uniref50_500m_4096_d24_steering/"
                   "steering_diffmean_instability/instability_contrast.json",
}

# Winning GLP meta-neuron per property (24-block/500M checkpoint), from
# metrics/probing_continuous.json's glp rows (feature_index, u -- the noising fraction the
# meta-neuron is read at). block = feature_index // D_MLP, unit = feature_index % D_MLP.
WINNING_METANEURON = {
    "gravy": dict(feature_index=4820, u=0.5, test_spearman=0.815),
    "instability": dict(feature_index=3053, u=0.5, test_spearman=0.546),
    "charge": dict(feature_index=1002, u=0.9, test_spearman=0.577),
}


def make_metaneuron_target(feature_index: int):
    block, unit = feature_index // D_MLP, feature_index % D_MLP

    def target_activation(model, z_t, t):
        flat, _ = model._flatten(z_t)
        t_emb = model.time_embed(model._prep_t(t, flat.shape[0]))
        x = model.in_proj(flat)
        for i, blk in enumerate(model.blocks):
            x, mn = blk(x, t_emb, return_meta_neuron=True)
            if i == block:
                return mn[:, unit]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--property", required=True, choices=["gravy", "charge", "instability"])
    args = ap.parse_args()
    prop = PROPERTIES[args.property]

    device = get_device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  property={args.property}")

    cfg = load_config(CONFIG)
    model = GLPDenoiser(cfg.model).to(device).eval()
    model.load_state_dict(torch.load(CKPT, map_location=device))
    scaler = Scaler.load(SCALER).to(device)

    steerer = ESMSteerer(cfg.data.model_name, cfg.data.layer, device)
    identity = lambda x: x  # noqa: E731

    contrast_path = CONTRAST_PATHS[args.property]
    contrast = json.load(open(contrast_path))
    v = torch.tensor(contrast["vector"], dtype=torch.float32)
    mn = WINNING_METANEURON[args.property]
    metaneuron_fn = make_metaneuron_target(mn["feature_index"])
    diffmean_fn = make_vector_target(v, scaler)
    print(f"[{args.property}] contrast={contrast_path} vector dim={v.shape[0]} "
         f"norm={v.norm().item():.4f}  metaneuron feature_index={mn['feature_index']} "
         f"(block={mn['feature_index'] // D_MLP} unit={mn['feature_index'] % D_MLP}, "
         f"test_spearman={mn['test_spearman']})")

    starts = contrast["heldout"][:N_SEQS]
    score = prop.score
    print(f"{len(starts)} real held-out low-{args.property} starting proteins "
         f"(mean natural {args.property} {sum(score(s['sequence']) for s in starts) / len(starts):.4f})")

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
            seed_i = hash((args.property, arm, s["id"])) % 2**31
            gen = torch.Generator().manual_seed(seed_i)
            g_dev = torch.Generator(device=device).manual_seed(seed_i)
            correct_fn = make_correct_fn(arm, g_dev)
            tokens = seq_to_init_tokens(steerer.tokenizer, s["sequence"])
            seq = masked_gibbs_generate(
                steerer, tokens, steer_fn=identity, correct_fn=correct_fn,
                mask_fraction=0.10, n_rounds=30, stabilize_tol=0.0,
                sample_mode="sample", temperature=1.0, generator=gen, device=device,
            )
            s0 = score(s["sequence"])
            s1 = score(seq)
            deg = is_degenerate_sequence(seq)
            results.append(dict(arm=arm, id=s["id"], property=args.property,
                                score_init=s0, score_final=s1, delta=s1 - s0,
                                degenerate=deg, seq=seq))
            print(f"[{arm}] id={s['id']:>2} {args.property} {s0:+.4f} -> {s1:+.4f}  "
                 f"(delta {s1 - s0:+.4f})  degenerate={deg}", flush=True)

    print("\n=== summary ===")
    import statistics as st
    for arm in ["naive_sdedit", "guided_metaneuron", "guided_diffmean"]:
        rows = [r for r in results if r["arm"] == arm]
        clean = [r for r in rows if not r["degenerate"]]
        print(f"{arm}: n={len(rows)}  degenerate={len(rows) - len(clean)}/{len(rows)}  "
             f"mean_delta(all)={st.mean(r['delta'] for r in rows):+.4f}  "
             f"mean_delta(non-degenerate, n={len(clean)})="
             f"{(st.mean(r['delta'] for r in clean) if clean else float('nan')):+.4f}")

    out_path = Path(f"runs/adhoc_scripts/guided_generation_scaled_{args.property}_n40_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
