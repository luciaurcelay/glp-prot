#!/usr/bin/env python
"""Evaluate a trained CrossFM (MMDiT) model: generate N synthetic (activation,
annotation) pairs and compare them against N real rows from the paired dataset.

Generation is JOINT over the model's two distributions, mirroring how
glp_plm/train/crossfm_trainer.py trains them:
  - continuous (activations): condOT path, z ~ N(0, I) reverse-integrated with
    Euler steps (glp_plm/diffusion/sampler.sample's loop, but the velocity is
    the MMDiT image head conditioned on the CURRENT annotation tokens);
  - discrete (annotations): Dirichlet path, x on the simplex initialised from a
    Dirichlet(alpha=1) prior, reverse-integrated with Euler steps against the
    (mean-centered) text head's velocity, re-tokenized to argmax tokens after
    every step so the model always receives token ids, as during training.

A single model forward per step serves both modalities (shared t grid:
sampler.num_steps; num_steps_discrete is reserved per its config note).
Activations are de-standardized with the training scaler before comparison.

Metrics (n_generated == n_real == eval.n_samples):
  - continuous: Fréchet distance on the raw (de-standardized) activations —
    the activations ARE the representation, so the Gaussian FD runs directly on
    them (per-dim mean + full covariance, glp_plm/eval/frechet.py) plus
    per-dim mean/std discrepancies;
  - discrete: annotations are categorical SETS (concept ids padded with mask),
    so they are compared as sets rather than through a feature network:
    multi-hot Fréchet distance (PCA -> Gaussian FD, the set analog of FD),
    pairwise-Jaccard histogram KL within each population (diversity shape),
    set-size (concepts/row) histogram KL, marginal token KL(real || gen),
    mask rate, unique concepts, and unique-row rate.

Outputs land in <output_dir>/eval/: generated_samples.pt (float activations +
token ids), real_samples.pt, metrics.json.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch

from glp_plm.config import load_config
from glp_plm.data.paired_dataset import ConceptVocab, PairedDataset
from glp_plm.diffusion import dirichlet_flow
from glp_plm.diffusion.flow_matching import shift_t
from glp_plm.diffusion.scaler import Scaler
from glp_plm.eval.frechet import frechet_distance
from glp_plm.train.crossfm_trainer import build_cross_model
from glp_plm.utils import get_device, resolve_config_data_dir, resolve_storage_dir, set_seed


def _resolve_ckpt(cfg) -> Path:
    if cfg.eval.ckpt_path:
        p = Path(cfg.eval.ckpt_path)
        if not p.exists():
            raise FileNotFoundError(f"eval.ckpt_path={p} does not exist")
        return p
    out = Path(cfg.output_dir)
    ckpt_dir = resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False)
    final = ckpt_dir / f"crossfm_final_num_epochs_{cfg.train.num_epochs}.pt"
    if final.exists():
        return final
    periodic = ckpt_dir / "crossfm_ckpt.pt"
    if periodic.exists():
        return periodic
    raise FileNotFoundError(
        f"no checkpoint under {ckpt_dir} (looked for {final.name}, {periodic.name}); "
        f"pass --ckpt or set eval.ckpt_path")


def _load_ema(model, ckpt_path: Path, device) -> None:
    ck = torch.load(ckpt_path, map_location="cpu")
    sd = ck.get("model", ck.get("model_train")) if isinstance(ck, dict) else ck
    model.load_state_dict(sd)
    print(f"[eval_crossflow] loaded EMA weights from {ckpt_path}", flush=True)


@torch.no_grad()
def joint_sample(model, n: int, *, device, num_steps: int, time_shift_alpha,
                 batch_size: int, seed: int):
    """Joint condOT + Dirichlet reverse integration from t=1 to 0.

    Returns (activations standardized (n, d), token ids (n, S) long)."""
    act_dim = model.image_final_layer.linear.out_features
    vocab_size = model.text_final_layer.linear.out_features
    context_len = model.text_pos_embed.num_embeddings
    gen = torch.Generator(device="cpu").manual_seed(seed)

    z_out, tok_out = [], []
    for start in range(0, n, batch_size):
        b = min(batch_size, n - start)
        z = torch.randn(b, act_dim, generator=gen).to(device)
        # Discrete path starts at the Dirichlet prior: x_1 = g (t=1 kills the
        # (nonexistent) x0 term). First token guess = argmax of the prior draw.
        x = dirichlet_flow.sample_dirichlet_prior((b, context_len, vocab_size),
                                                  device=device)
        tokens = x.argmax(dim=-1)
        ts = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        if time_shift_alpha:
            ts = shift_t(ts, time_shift_alpha)
        for i in range(num_steps):
            t_cur, t_next = ts[i], ts[i + 1]
            t_b = torch.full((b,), float(t_cur), device=device)
            img_pred, txt_logits = model(text_tokens=tokens, image=z,
                                         text_time_cond=t_b, image_time_cond=t_b)
            # Continuous velocity (condOT): image head output.
            z = z + (t_next - t_cur) * img_pred.squeeze(1)
            # Discrete velocity on the simplex (Dirichlet): the trainer scores
            # v_in_simplex = logits - mean(logits); integrate x with it and
            # re-tokenize so the next step sees ids, as in training.
            v_txt = txt_logits - txt_logits.mean(dim=-1, keepdim=True)
            x = x + (t_next - t_cur) * v_txt
            tokens = x.argmax(dim=-1)
        z_out.append(z.cpu())
        tok_out.append(tokens.cpu())
        print(f"[eval_crossflow] generated {min(start + b, n):,}/{n:,}", flush=True)
    return torch.cat(z_out), torch.cat(tok_out)


def _hist_kl(counts_a: np.ndarray, counts_b: np.ndarray, eps: float = 1e-12) -> float:
    """KL(p_a || p_b) between two count histograms over the same bins, nats."""
    p = counts_a.astype(np.float64)
    q = counts_b.astype(np.float64)
    p /= p.sum()
    q /= q.sum()
    return float((p * np.log(p + eps)).sum() - (p * np.log(q + eps)).sum())


def _kl_marginal(real_toks: torch.Tensor, gen_toks: torch.Tensor, vocab_size: int) -> float:
    """KL(real || gen) over the marginal per-token distribution, nats."""
    def hist(toks):
        h = torch.bincount(toks.reshape(-1), minlength=vocab_size).double()
        return h.numpy()
    return _hist_kl(hist(real_toks), hist(gen_toks))


def _multi_hot(toks: torch.Tensor, vocab_size: int, mask_id: int) -> torch.Tensor:
    """(N, S) token ids -> (N, vocab) binary set rows (mask positions dropped)."""
    mh = torch.zeros(toks.shape[0], vocab_size, dtype=torch.float32)
    mh.scatter_(1, toks.clamp(0, vocab_size - 1), 1.0)
    mh[:, mask_id] = 0.0
    return mh


def _ann_frechet(real_toks: torch.Tensor, gen_toks: torch.Tensor,
                 vocab_size: int, mask_id: int, pca_dim: int) -> float:
    """Fréchet distance between the real and generated annotation SET
    distributions: rows embedded as multi-hot concept vectors, PCA-reduced
    (fit on real), then the Gaussian FD on the reduced coords."""
    r = _multi_hot(real_toks, vocab_size, mask_id)
    g = _multi_hot(gen_toks, vocab_size, mask_id)
    k = min(pca_dim, vocab_size - 1, r.shape[0], g.shape[0])
    mean = r.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(r - mean, q=k)
    r_pca = (r - mean) @ v
    g_pca = (g - mean) @ v
    return frechet_distance(g_pca, r_pca)


def _pairwise_jaccard_kl(real_toks: torch.Tensor, gen_toks: torch.Tensor,
                         vocab_size: int, mask_id: int,
                         n_rows: int = 2000, bins: int = 50,
                         seed: int = 0) -> float:
    """Diversity-shape comparison: distribution of pairwise Jaccard distances
    WITHIN each population (sampled row pairs), as a histogram KL(real || gen)."""
    rng = np.random.default_rng(seed)

    def sample_pairs(mh: torch.Tensor) -> np.ndarray:
        idx = rng.choice(len(mh), size=min(n_rows, len(mh)), replace=False)
        m = mh[idx].numpy().astype(bool)
        inter = m @ m.T
        sizes = m.sum(1)
        union = sizes[:, None] + sizes[None, :] - inter
        iu = np.triu_indices(len(m), k=1)
        jac = inter[iu] / np.maximum(union[iu], 1)
        return jac

    r = sample_pairs(_multi_hot(real_toks, vocab_size, mask_id))
    g = sample_pairs(_multi_hot(gen_toks, vocab_size, mask_id))
    edges = np.linspace(0.0, 1.0, bins + 1)
    return _hist_kl(np.histogram(r, edges)[0], np.histogram(g, edges)[0])


def _mean_jaccard(real_toks: torch.Tensor, gen_toks: torch.Tensor,
                  mask_id: int, n_pairs: int = 10_000, seed: int = 0) -> float:
    """Mean Jaccard between real/gen concept sets (mask padding excluded)."""
    rng = np.random.default_rng(seed)

    def sets(toks):
        return [set(row[row != mask_id].tolist()) for row in toks.numpy()]
    real_sets, gen_sets = sets(real_toks), sets(gen_toks)
    idx = rng.integers(0, len(real_sets), size=(n_pairs, 2))
    jac = []
    for i, j in idx:
        a, b = real_sets[int(i)], gen_sets[int(j)]
        union = a | b
        jac.append(len(a & b) / len(union) if union else 1.0)
    return float(np.mean(jac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", help="override eval.ckpt_path")
    ap.add_argument("--n", type=int, help="override eval.n_samples")
    ap.add_argument("--steps", type=int, help="override sampler.num_steps")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.device)
    set_seed(cfg.seed)
    n = args.n or cfg.eval.n_samples
    num_steps = args.steps or cfg.sampler.num_steps
    if args.ckpt:
        cfg.eval.ckpt_path = args.ckpt

    # --- model ---
    model = build_cross_model(cfg).to(device).eval()
    _load_ema(model, _resolve_ckpt(cfg), device)
    vocab_size = model.text_final_layer.linear.out_features
    context_len = model.text_pos_embed.num_embeddings
    mask_id = vocab_size - 1

    # --- data: same paired store + annotations as training ---
    store_dir = Path(cfg.data.cross_store_dir) / f"layer_{cfg.data.layer}"
    if not store_dir.exists():
        raise FileNotFoundError(f"{store_dir} does not exist (data.layer={cfg.data.layer})")
    vocab = ConceptVocab.from_tsv(cfg.data.metadata_tsv) if cfg.data.metadata_tsv else None
    dataset = PairedDataset(store_dir, cfg.data.annotations_tsv,
                            d=cfg.model.activation_dim, dtype=cfg.data.activation_dtype,
                            vocab=vocab, skip_empty=cfg.data.skip_empty_annotations)
    scaler = Scaler.load(store_dir / "rep_statistics.pt") \
        if (store_dir / "rep_statistics.pt").exists() else None
    if scaler is None:
        # train_crossflow saves it under <output_dir>/checkpoints instead
        scaler = Scaler.load(resolve_storage_dir(Path(cfg.output_dir), "checkpoints",
                                                 "GLP_RUNS_ROOT", symlink=False)
                             / "rep_statistics.pt")
    print(f"[eval_crossflow] dataset: {len(dataset):,} paired rows, "
          f"{dataset.n_concepts:,} concepts, store {store_dir}", flush=True)

    # --- real subsample ---
    from glp_plm.train.crossfm_trainer import tokenize_annotations
    g = torch.Generator().manual_seed(cfg.eval.real_seed)
    real_idx = torch.randperm(len(dataset), generator=g)[:n]
    real_z, real_toks = [], []
    for i in range(0, n, cfg.eval.batch_size):
        z0, ann_rows = dataset[real_idx[i:i + cfg.eval.batch_size]]
        real_z.append(scaler.destandardize(z0.float()))
        # tokenize exactly as the trainer does (truncate to context_len, pad mask)
        real_toks.append(tokenize_annotations(ann_rows, context_len, mask_id))
    real_z = torch.cat(real_z)
    real_toks = torch.cat(real_toks)
    print(f"[eval_crossflow] real subsample: {real_z.shape} activations, "
          f"{real_toks.shape} tokens", flush=True)

    # --- generate ---
    gen_z_std, gen_toks = joint_sample(model, n, device=device, num_steps=num_steps,
                                       time_shift_alpha=cfg.sampler.time_shift_alpha,
                                       batch_size=cfg.eval.batch_size, seed=cfg.seed)
    gen_z = scaler.destandardize(gen_z_std)

    # --- continuous metrics (raw / de-standardized space) ---
    metrics = {
        "n_samples": n,
        "num_steps": num_steps,
        "frechet_distance_raw": frechet_distance(gen_z, real_z),
        "mean_l2_dim": float((gen_z.mean(0) - real_z.mean(0)).norm()),
        "std_l2_dim": float((gen_z.std(0) - real_z.std(0)).norm()),
    }

    # --- discrete metrics: annotations are sets, so compare them as sets ---
    non_mask = lambda t: t != mask_id  # noqa: E731
    real_sizes = non_mask(real_toks).sum(1).numpy()
    gen_sizes = non_mask(gen_toks).sum(1).numpy()
    size_bins = np.arange(0, context_len + 2)
    metrics.update({
        "mask_rate_real": 1.0 - float(non_mask(real_toks).float().mean()),
        "mask_rate_gen": 1.0 - float(non_mask(gen_toks).float().mean()),
        "concepts_per_row_real": float(real_sizes.mean()),
        "concepts_per_row_gen": float(gen_sizes.mean()),
        "set_size_hist_kl_nats": _hist_kl(np.histogram(real_sizes, size_bins)[0],
                                          np.histogram(gen_sizes, size_bins)[0]),
        "unique_concepts_real": int(torch.unique(real_toks[non_mask(real_toks)]).numel()),
        "unique_concepts_gen": int(torch.unique(gen_toks[non_mask(gen_toks)]).numel()),
        "token_marginal_kl_real_given_gen_nats": _kl_marginal(real_toks, gen_toks, vocab_size),
        "ann_frechet_multihot_pca": _ann_frechet(real_toks, gen_toks, vocab_size,
                                                 mask_id, cfg.eval.ann_fd_pca_dim),
        "pairwise_jaccard_hist_kl_nats": _pairwise_jaccard_kl(
            real_toks, gen_toks, vocab_size, mask_id, seed=cfg.eval.real_seed),
        "mean_jaccard_real_gen": _mean_jaccard(real_toks, gen_toks, mask_id,
                                               seed=cfg.eval.real_seed),
        "unique_row_rate_real": float(torch.unique(real_toks, dim=0).shape[0]) / n,
        "unique_row_rate_gen": float(torch.unique(gen_toks, dim=0).shape[0]) / n,
    })

    # --- save ---
    out = Path(cfg.output_dir) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"activations": gen_z, "tokens": gen_toks}, out / "generated_samples.pt")
    torch.save({"activations": real_z, "tokens": real_toks}, out / "real_samples.pt")
    import json
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    for k, v in metrics.items():
        print(f"[eval_crossflow] {k}: {v}", flush=True)
    print(f"[eval_crossflow] artifacts in {out}", flush=True)


if __name__ == "__main__":
    main()
