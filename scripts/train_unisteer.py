#!/usr/bin/env python
"""Train the UniSteer (classical CFG-guided flow matching) model on paired
activations + annotations.

Activations come from the memmap store built by scripts/extract_activations.py
(same handling as train_glp.py: lazy fp16, per-batch standardization).
Annotations are a raw (N, S) integer token-ID tensor via --annotations, or dummy
"none" strings when the flag is omitted (tokenized to all-mask rows). In the
normal paired mode (config data.annotations_tsv) they come from the sparse
concept matrix + concepts vocab, tokenized to fixed context_len with a mask
token padding out ragged rows (glp_plm/train/unisteer_trainer.py).
Trains via glp_plm/train/unisteer_trainer.py: ONE probability path (condOT on
activations), MSE on the velocity (= reconstructed-activation) target, with
classifier-free guidance trained in by randomly replacing annotation token
rows with all-mask rows (cond_dropout). The denoiser is the UniSteerDenoiser
(glp_plm/model/unisteer.py) — the GLP/CrossFlow continuous backbone plus an
annotation-embedding conditioning pathway; checkpoints (EMA + live weights)
land under cfg.output_dir/checkpoints.
`--activations <.pt>` is also accepted as a raw-tensor fallback.
"""
import argparse
from functools import partial
from pathlib import Path
import random

import _bootstrap  # noqa: F401
import torch

from glp_plm.config import load_config
from glp_plm.data.activation_store import ActivationStore
from glp_plm.diffusion.scaler import Scaler
from glp_plm.experiments import RunLogger, make_report
from glp_plm.train.unisteer_trainer import fit
from glp_plm.model.unisteer import UniSteerDenoiser
from glp_plm.utils import get_device, resolve_config_data_dir, resolve_storage_dir, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store-dir", help="ActivationStore dir (default: <output_dir>/train_store)")
    ap.add_argument("--activations", help="raw (N,d) .pt fallback instead of a store dir")
    ap.add_argument("--annotations", default=None,
                    help="(N, S) integer token-ID tensor (.pt), aligned row-for-row with activations. "
                         "Omit to train on dummy 'none' annotations (tokenized to all-mask rows).")
    ap.add_argument("--restart", action="store_true", help="ignore any periodic checkpoint")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.check_supported()
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    # Redirected to $GLP_RUNS_ROOT on cluster, NOT symlinked back under runs/ (kept
    # off the local tree on purpose — only metrics/figures live there; see
    # resolve_storage_dir's docstring).
    ckpt_dir = resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False)

    # Keep activations LAZY (fp16, memmap-backed) and standardize per batch — a 25M
    # store is 16 GB and this machine has 16 GB RAM, so nothing here may materialize
    # the full array in float32.
    if args.activations:
        raw = torch.load(args.activations, map_location="cpu")
        print(f"[train_unisteer] activations: {args.activations} "
              f"({raw.shape[0]:,} x {raw.shape[1]}, torch tensor)")
        scaler = Scaler.fit(raw[:min(len(raw), 500_000)].float())
        scaler.save(ckpt_dir / "rep_statistics.pt")
    else:
        # Store precedence: CLI --store-dir > config data.cross_store_dir (paired pool)
        # > data.store_dir (reuse a shared store) > per-run <output_dir>/train_store default.
        if args.store_dir:
            store_dir = Path(args.store_dir)
        elif cfg.data.cross_store_dir:
            # POOL layout: <cross_store_dir>/layer_{2,4,6}/activations.dat. Row i of
            # the annotations aligns with row i of the layer set in data.layer —
            # picking any other layer pairs activations with the wrong labels.
            store_dir = Path(cfg.data.cross_store_dir) / f"layer_{cfg.data.layer}"
            if not store_dir.exists():
                sibs = sorted(p.name for p in Path(cfg.data.cross_store_dir).glob("layer_*"))
                raise FileNotFoundError(
                    f"{store_dir} does not exist (data.layer={cfg.data.layer}); "
                    f"layer_* subdirs present under {cfg.data.cross_store_dir}: "
                    f"{sibs or 'NONE'}")
        elif cfg.data.store_dir:
            store_dir = resolve_config_data_dir(cfg.data.store_dir)
        else:
            store_dir = resolve_storage_dir(out, "train_store", "GLP_DATA_ROOT", symlink=False)
        store = ActivationStore(store_dir, d=cfg.model.activation_dim, dtype=cfg.data.activation_dtype)
        raw = store.load()                      # lazy memmap view, fp16
        print(f"[train_unisteer] activations: {store_dir} ({raw.shape[0]:,} x "
              f"{raw.shape[1]}, {cfg.data.activation_dtype}, layer {cfg.data.layer}, "
              f"lazy memmap)", flush=True)
        try:
            scaler = store.load_scaler()
        except FileNotFoundError:
            scaler = store.fit_scaler()
        scaler.save(ckpt_dir / "rep_statistics.pt")

    if args.annotations:
        annotations = torch.load(args.annotations, map_location="cpu")
        if annotations.shape[0] != raw.shape[0]:
            raise ValueError(f"annotations ({annotations.shape[0]:,} rows) and activations "
                             f"({raw.shape[0]:,} rows) must be row-aligned")
        fit_args = (raw, annotations)
        ann_desc = tuple(annotations.shape)
    elif cfg.data.annotations_tsv:
        # Paired mode: lazy fp16 activations + CSR sparse concept matrix, row-aligned.
        # fit() is called with the dataset alone (annotations=None). If the matrix
        # holds annotation names, metadata_tsv is the vocab that tokenizes them to
        # integer column indices at load (one-time; the dataset only sees ints).
        from glp_plm.data.paired_dataset import ConceptVocab, PairedDataset
        vocab = (ConceptVocab.from_tsv(cfg.data.metadata_tsv)
                 if cfg.data.metadata_tsv else None)
        dataset = PairedDataset(store_dir, cfg.data.annotations_tsv,
                                d=cfg.model.activation_dim, dtype=cfg.data.activation_dtype,
                                vocab=vocab, skip_empty=cfg.data.skip_empty_annotations)
        print(f"[train_unisteer] annotations: {dataset.annotations.tsv_path} "
              f"({len(dataset):,} rows x {dataset.n_concepts:,} concepts, sparse CSR)",
              flush=True)
        if dataset.keep is not None:
            print(f"[train_unisteer] skip_empty_annotations: ignoring "
                  f"{len(dataset.annotations) - len(dataset):,} rows with no concepts "
                  f"({100.0 * (1 - len(dataset) / len(dataset.annotations)):.1f}%); "
                  f"training on {len(dataset):,}", flush=True)
        print(f"[train_unisteer] dataset constructed: {len(dataset):,} paired rows "
              f"(activations row-aligned with annotations)", flush=True)
        # Show what the conditioning pathway actually receives: a few real rows,
        # decoded names on the left, the padded token ids on the right (mask id =
        # one past every real concept id; an all-mask row is the CFG uncond).
        from glp_plm.train.crossfm_trainer import tokenize_annotations
        ctx, mask_id = cfg.unisteer.context_len, cfg.unisteer.vocab_size - 1
        sample_idx = sorted(random.Random(cfg.seed).sample(
            range(len(dataset)), k=min(3, len(dataset))))
        sample_toks = tokenize_annotations(dataset.annotations.rows(sample_idx), ctx, mask_id)
        for pos, i in enumerate(sample_idx):
            ids = dataset.annotations.rows([i])[0].tolist()
            names = [dataset.annotations.name_for_index(j) for j in ids]
            warn = ("  <-- ALL-MASK: this row's annotations were all dropped "
                    "(see [annotations] raw/vocab lines above)") if not ids else ""
            print(f"[train_unisteer] sample {i}: {len(ids)} concepts {names} "
                  f"-> tokens {sample_toks[pos].tolist()}{warn}", flush=True)
        fit_args = (dataset, None)
        ann_desc = f"(paired tsv, {dataset.n_concepts:,} concepts)"
    else:
        # Dummy annotations: "none" strings — tokenize_annotations turns these into
        # all-mask rows, i.e. the CFG unconditional condition, until real annotations land.
        annotations = ["none"] * raw.shape[0]
        fit_args = (raw, annotations)
        ann_desc = f'(dummy "none" x {raw.shape[0]:,})'
    print(f"[train_unisteer] training on {raw.shape[0]:,} activations (d={raw.shape[1]}) "
          f"+ annotations {ann_desc} on {device}")

    run_logger = RunLogger(out)
    run_logger.log_config(cfg)
    u = cfg.unisteer
    activation_dim = u.activation_dim or cfg.model.activation_dim
    model = UniSteerDenoiser(cfg.model, vocab_size=u.vocab_size,
                             context_len=u.context_len, cond_dim=u.cond_dim,
                             cond_dropout=u.cond_dropout)
    if u.load_from_ckpt:
        # Warm start. Prefer the live training weights ("model_train") so the run
        # continues optimization; fall back to "model" (EMA) or a bare state_dict.
        ck = torch.load(u.load_from_ckpt, map_location="cpu")
        sd = ck.get("model_train", ck.get("model")) if isinstance(ck, dict) else ck
        model.load_state_dict(sd)
        print(f"[train_unisteer] warm start: loaded weights from {u.load_from_ckpt} "
              f"({'model_train' if isinstance(ck, dict) and 'model_train' in ck else 'model'})",
              flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_unisteer] starting training: {n_params:,} params "
          f"(activation_dim={activation_dim}), batch {cfg.train.batch_size}, "
          f"{cfg.train.num_epochs} epoch(s), device={device}", flush=True)
    result = fit(model, *fit_args, lr=cfg.train.lr, batch_size=cfg.train.batch_size,
                 num_epochs=cfg.train.num_epochs, warmup_ratio=cfg.train.warmup_ratio,
                 lr_initial_factor=cfg.train.lr_initial_factor,
                 lr_final_factor=cfg.train.lr_final_factor, grad_clip=cfg.train.grad_clip,
                 device=device, log_every_n_steps=cfg.train.log_every_n_steps, seed=cfg.seed,
                 run_logger=run_logger, scaler=scaler,
                 ckpt_path=ckpt_dir / 'unisteer_ckpt.pt', ckpt_every=cfg.train.ckpt_every,
                 ema_decay=cfg.train.ema_decay, lr_schedule=cfg.train.lr_schedule,
                 t_start=cfg.sampler.t_start, t_end=cfg.sampler.t_end,
                 time_shift_alpha=cfg.sampler.time_shift_alpha,
                 loss=torch.nn.MSELoss(),
                 resume=not args.restart,
                 logger=partial(print, flush=True))
    final_path = ckpt_dir / f"unisteer_final_num_epochs_{cfg.train.num_epochs}.pt"
    torch.save({"model": result["ema"].state_dict(),          # EMA — the deliverable
                "model_train": model.state_dict(), "num_epochs": cfg.train.num_epochs},
               final_path)
    (ckpt_dir / 'unisteer_ckpt.pt').unlink(missing_ok=True)   # final model supersedes it
    run_logger.log_summary(final_loss=run_logger.load_series("train")[-1]["loss"],
                           n_params=sum(p.numel() for p in model.parameters()),
                           n_blocks=cfg.model.n_blocks)
    make_report(out)
    print(f"[train_unisteer] saved checkpoint to {final_path} (EMA weights)", flush=True)


if __name__ == "__main__":
    main()
