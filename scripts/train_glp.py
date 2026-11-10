#!/usr/bin/env python
"""Train GLP on the standardized activation store (PLAN §11).

Reads the memmap store built by scripts/extract_activations.py (default
cfg.output_dir/train_store), standardizes with its fitted Scaler, trains the
GLPDenoiser via flow matching, saves ckpt + scaler under cfg.output_dir/checkpoints.
`--activations <.pt>` is also accepted as a raw-tensor fallback.
"""
import argparse
import os
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from glp_plm.config import load_config
from glp_plm.data.activation_store import ActivationStore
from glp_plm.data.producer_consumer import ShardStream, wait_for_scaler
from glp_plm.diffusion.scaler import Scaler
from glp_plm.experiments import RunLogger, make_report
from glp_plm.model import GLPDenoiser
from glp_plm.train.trainer import fit, fit_stream
from glp_plm.utils import get_device, resolve_config_data_dir, resolve_storage_dir, set_seed


def _init_distributed():
    """(rank, world_size, device) under torchrun, else (0, 1, None)."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return 0, 1, None
    import datetime
    local = int(os.environ["LOCAL_RANK"])
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if backend == "nccl":
        torch.cuda.set_device(local)
    # Long timeout: rank 0 writes a multi-GB checkpoint while the others wait at a barrier.
    torch.distributed.init_process_group(backend, timeout=datetime.timedelta(minutes=30))
    dev = f"cuda:{local}" if backend == "nccl" else "cpu"
    return torch.distributed.get_rank(), world, dev


def train_stream(args, cfg, out, ckpt_dir, device, rank=0, world=1):
    """Consumer half of the producer-consumer pipeline (see produce_activations.py).

    Under torchrun it trains data-parallel (see fit_stream); rank 0 owns every write."""
    buffer_dir = resolve_storage_dir(out, "act_buffer", "GLP_DATA_ROOT", symlink=False)
    deadline = time.time() + args.stop_after_seconds if args.stop_after_seconds else None
    ckpt_every = 2000
    shards_per_ckpt = ckpt_every * cfg.train.batch_size / cfg.data.buffer_acts_per_shard
    if cfg.data.buffer_max_shards < shards_per_ckpt + 2:
        # Shards are freed only by a checkpoint, so a smaller buffer would deadlock.
        raise ValueError(f"data.buffer_max_shards must be at least {int(shards_per_ckpt) + 2}")

    scaler = wait_for_scaler(buffer_dir, deadline)
    if scaler is None:
        print("[train_glp] deadline reached before the producer published statistics")
        return
    if rank == 0:
        scaler.save(ckpt_dir / "rep_statistics.pt")

    total_steps = cfg.data.n_train_activations // cfg.train.batch_size * cfg.train.num_epochs
    if rank == 0:
        print(f"[train_glp] streaming {cfg.data.n_train_activations:,} activations "
              f"from {buffer_dir} ({total_steps:,} steps) on {device}, world_size={world} "
              f"(per-rank batch {cfg.train.batch_size // world})")
    run_logger = None
    if rank == 0:
        run_logger = RunLogger(out)
        run_logger.log_config(cfg)
    model = GLPDenoiser(cfg.model)
    result = fit_stream(
        model,
        lambda shard, offset: ShardStream(buffer_dir, cfg.train.batch_size, seed=cfg.seed,
                                          start_shard=shard, start_offset=offset,
                                          deadline=deadline, rank=rank, world_size=world),
        total_steps, lr=cfg.train.lr, warmup_ratio=cfg.train.warmup_ratio,
        lr_initial_factor=cfg.train.lr_initial_factor,
        lr_final_factor=cfg.train.lr_final_factor, grad_clip=cfg.train.grad_clip,
        scaler=scaler, device=device, log_every_n_steps=cfg.train.log_every_n_steps,
        seed=cfg.seed, run_logger=run_logger, ckpt_path=ckpt_dir / "glp_ckpt.pt",
        ckpt_every=ckpt_every, resume=not args.restart, deadline=deadline,
        logger=print if rank == 0 else (lambda *a, **k: None))
    if rank != 0:
        return
    if not result["finished"]:
        print(f"[train_glp] stopped at step {result['step']:,}/{total_steps:,}; resubmit to continue")
        return
    torch.save(model.state_dict(), ckpt_dir / "glp_final.pt")
    (ckpt_dir / "glp_ckpt.pt").unlink(missing_ok=True)
    run_logger.log_summary(final_loss=run_logger.load_series("train")[-1]["loss"],
                           n_params=model.num_parameters(), n_blocks=cfg.model.n_blocks)
    make_report(out)
    print(f"[train_glp] saved checkpoint to {ckpt_dir / 'glp_final.pt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store-dir", help="ActivationStore dir (default: <output_dir>/train_store)")
    ap.add_argument("--activations", help="raw (N,d) .pt fallback instead of a store dir")
    ap.add_argument("--restart", action="store_true", help="ignore any periodic checkpoint")
    ap.add_argument("--stop-after-seconds", type=float,
                    help="stream mode: checkpoint and exit cleanly after this long")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.check_supported()
    set_seed(cfg.seed)
    rank, world, ddp_device = _init_distributed()
    device = ddp_device or get_device(cfg.device)
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    # Redirected to $GLP_RUNS_ROOT on cluster, NOT symlinked back under runs/ (kept
    # off the local tree on purpose — only metrics/figures live there; see
    # resolve_storage_dir's docstring).
    ckpt_dir = resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False)

    if cfg.data.store_mode == "stream":
        try:
            train_stream(args, cfg, out, ckpt_dir, device, rank, world)
        finally:
            if world > 1:
                torch.distributed.destroy_process_group()
        return
    if world > 1:
        raise SystemExit("torchrun/DDP is only implemented for data.store_mode: stream")

    # Keep activations LAZY (fp16, memmap-backed) and standardize per batch — a 25M
    # store is 16 GB and this machine has 16 GB RAM, so nothing here may materialize
    # the full array in float32.
    if args.activations:
        raw = torch.load(args.activations, map_location="cpu")
        scaler = Scaler.fit(raw[:min(len(raw), 500_000)].float())
        scaler.save(ckpt_dir / "rep_statistics.pt")
    else:
        # Store precedence: CLI --store-dir > config data.store_dir (reuse a shared store)
        # > per-run <output_dir>/train_store default.
        if args.store_dir:
            store_dir = Path(args.store_dir)
        elif cfg.data.store_dir:
            store_dir = resolve_config_data_dir(cfg.data.store_dir)
        else:
            store_dir = resolve_storage_dir(out, "train_store", "GLP_DATA_ROOT", symlink=False)
        store = ActivationStore(store_dir, d=cfg.model.activation_dim, dtype=cfg.data.activation_dtype)
        raw = store.load()                      # lazy memmap view, fp16
        try:
            scaler = store.load_scaler()
        except FileNotFoundError:
            scaler = store.fit_scaler()
        scaler.save(ckpt_dir / "rep_statistics.pt")
    print(f"[train_glp] training on {raw.shape[0]:,} activations (d={raw.shape[1]}) on {device}")

    run_logger = RunLogger(out)
    run_logger.log_config(cfg)
    model = GLPDenoiser(cfg.model)
    fit(model, raw, lr=cfg.train.lr, batch_size=cfg.train.batch_size,
        num_epochs=cfg.train.num_epochs, warmup_ratio=cfg.train.warmup_ratio,
        lr_initial_factor=cfg.train.lr_initial_factor,
        lr_final_factor=cfg.train.lr_final_factor, grad_clip=cfg.train.grad_clip,
        device=device, log_every_n_steps=cfg.train.log_every_n_steps, seed=cfg.seed,
        run_logger=run_logger, scaler=scaler,
        ckpt_path=ckpt_dir / 'glp_ckpt.pt', resume=not args.restart)
    torch.save(model.state_dict(), ckpt_dir / "glp_final.pt")
    (ckpt_dir / 'glp_ckpt.pt').unlink(missing_ok=True)   # final model supersedes it
    run_logger.log_summary(final_loss=run_logger.load_series("train")[-1]["loss"],
                           n_params=model.num_parameters(), n_blocks=cfg.model.n_blocks)
    make_report(out)
    print(f"[train_glp] saved checkpoint to {ckpt_dir / 'glp_final.pt'}")


if __name__ == "__main__":
    main()
