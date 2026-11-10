#!/usr/bin/env python
"""Throughput benchmark for the producer-consumer pipeline at a given host/config.

Answers one question before a long streamed run: how fast is each half, and does a
second trainer GPU (DDP) pay? Nothing here writes to a run directory or the buffer.

  producer:  activations/s from ActivationExtractor on real pool sequences, per
             embed batch size (the same call produce_activations.py makes).
  train:     seconds per optimizer step of the config's GLPDenoiser on synthetic
             standardized batches (data content does not affect speed). Under
             torchrun, wraps in DDP and uses a per-rank batch of
             train.batch_size / WORLD_SIZE, so the GLOBAL batch is unchanged.

Precision is the config's (fp32); TF32 is left at PyTorch's default (off).
Each measurement appends one JSON line to --out.
"""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from glp_plm.config import load_config


def _emit(out, rec):
    rec["host"] = os.uname().nodename
    line = json.dumps(rec)
    print(line, flush=True)
    if out:
        with open(out, "a") as f:
            f.write(line + "\n")


def bench_producer(cfg, args):
    from glp_plm.data.activation_extractor import ActivationExtractor
    from glp_plm.utils import resolve_shared_dir

    pool = resolve_shared_dir("uniref50", "GLP_DATA_ROOT") / f"pool_{cfg.data.pool_n_seqs}_seed{cfg.seed}.txt.gz"
    seqs = []
    with gzip.open(pool, "rt") as f:
        for line in f:
            seqs.append(line.strip())
            if len(seqs) >= args.n_seqs:
                break
    ex = ActivationExtractor(cfg.data.model_name, layer=cfg.data.layer, device="cuda")
    ex.extract_many(seqs[:16], batch_size=16)          # warm-up (weights, kernels)
    torch.cuda.synchronize()
    for bs in [int(b) for b in args.embed_batch_sizes.split(",")]:
        n_acts, i, t0 = 0, 0, time.time()
        while time.time() - t0 < args.seconds and i < len(seqs):
            acts = ex.extract_many(seqs[i:i + bs], batch_size=bs)
            a = acts.detach().cpu().numpy() if torch.is_tensor(acts) else acts   # as the producer does
            n_acts += a.shape[0]
            i += bs
        dt = time.time() - t0
        _emit(args.out, {"bench": "producer", "model": cfg.data.model_name, "layer": cfg.data.layer,
                         "embed_batch_size": bs, "n_seqs": i, "n_acts": n_acts,
                         "seconds": round(dt, 1), "acts_per_s": round(n_acts / dt),
                         "label": args.label})


def bench_train(cfg, args):
    from glp_plm.diffusion import flow_matching
    from glp_plm.model import GLPDenoiser

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda")
    torch.manual_seed(cfg.seed + rank)
    global_bs = cfg.train.batch_size
    bs = global_bs // world
    model = GLPDenoiser(cfg.model).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
    # Pinned host batch copied each step, as fit_stream does with its CPU shard batches.
    host = torch.randn(bs, cfg.model.activation_dim).half().pin_memory()

    def step():
        z0 = host.to(dev, non_blocking=True).float()
        loss, _ = flow_matching.flow_matching_loss(model, z0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        return loss

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    t0, n = time.time(), 0
    while n < args.steps and time.time() - t0 < args.seconds:
        step()
        n += 1
    torch.cuda.synchronize()
    dt = time.time() - t0
    if rank == 0:
        s = dt / n
        _emit(args.out, {"bench": "train", "world_size": world, "per_rank_batch": bs,
                         "global_batch": bs * world, "n_params": n_params, "steps": n,
                         "sec_per_step": round(s, 4), "acts_per_s": round(bs * world / s),
                         "max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                         "label": args.label})
    if world > 1:
        torch.distributed.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["producer", "train"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="append JSON lines here")
    ap.add_argument("--label", default="")
    ap.add_argument("--seconds", type=float, default=180, help="time budget per measurement")
    ap.add_argument("--n-seqs", type=int, default=20000, help="producer: pool prefix to read")
    ap.add_argument("--embed-batch-sizes", default="32,64,128")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()
    cfg = load_config(args.config)
    (bench_producer if args.mode == "producer" else bench_train)(cfg, args)


if __name__ == "__main__":
    main()
