"""Data-parallel streamed training: same data, same cursor, same checkpoint as 1 process.

Runs DDP on CPU (gloo) with 2 spawned ranks, so it needs no GPU.
"""
import os
import socket
import time

import numpy as np
import torch
import torch.multiprocessing as mp

from glp_plm.config import ModelConfig
from glp_plm.data.producer_consumer import ShardStream, ShardWriter
from glp_plm.diffusion.scaler import Scaler
from glp_plm.model import GLPDenoiser
from glp_plm.train.trainer import fit_stream

D = 4


def _write(buffer_dir, n_batches, per_batch=10, acts_per_shard=40, start=0):
    w = ShardWriter(buffer_dir, d=D, dtype="float32", acts_per_shard=acts_per_shard,
                    max_shards=100, poll_seconds=0.01)
    for b in range(n_batches):
        a = np.random.default_rng(b).normal(size=(per_batch, D)).astype(np.float32)
        a[:, 0] = np.arange(start + b * per_batch, start + (b + 1) * per_batch)  # row id
        w.add(a, next_seq=b + 1)
    return w


def _stream(buf, rank=0, world=1, s=0, o=0, wait=0.3):
    return ShardStream(buf, batch_size=8, seed=5, start_shard=s, start_offset=o,
                       deadline=time.time() + wait, poll_seconds=0.01, rank=rank, world_size=world)


def test_ranks_partition_each_global_batch_with_identical_cursors(tmp_path):
    _write(tmp_path, n_batches=12)
    full = list(_stream(tmp_path))
    r0, r1 = list(_stream(tmp_path, 0, 2)), list(_stream(tmp_path, 1, 2))
    assert len(full) == len(r0) == len(r1) > 0
    for (g, cg), (a, ca), (b, cb) in zip(full, r0, r1):
        assert cg == ca == cb
        assert a.shape[0] == b.shape[0] == 4
        assert torch.equal(torch.cat([a, b]), g)


def test_indivisible_batch_is_rejected(tmp_path):
    _write(tmp_path, n_batches=4)
    try:
        ShardStream(tmp_path, batch_size=8, world_size=3)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def _model():
    cfg = ModelConfig(activation_dim=D, n_blocks=1)
    cfg.resolve()
    torch.manual_seed(0)
    return GLPDenoiser(cfg)


def _fit(buf, total_steps, rank=0, world=1):
    model = _model()
    res = fit_stream(
        model, lambda s, o: _stream(buf, rank, world, s, o),
        total_steps, lr=1e-3, warmup_ratio=0.1, lr_initial_factor=0.1, lr_final_factor=0.1,
        grad_clip=1.0, scaler=Scaler(torch.zeros(D), torch.ones(D)), device="cpu",
        logger=lambda *_: None, ckpt_path=buf / "ckpt.pt", ckpt_every=3)
    return model, res


def _worker(rank, world, port, buf, total_steps):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world)
    model, res = _fit(buf, total_steps, rank, world)
    torch.save({"res": res, "params": [p.detach().clone() for p in model.parameters()]},
               buf / f"rank{rank}.pt")
    torch.distributed.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ddp_trains_checkpoints_and_resumes_single_process(tmp_path):
    # 12 batches of 10 rows, 40-row shards -> 3 shards x 5 global batches of 8 = 15 steps.
    _write(tmp_path, n_batches=12)
    single = [c for _, c in _stream(tmp_path)][14]   # before training releases shards
    mp.spawn(_worker, args=(2, _free_port(), tmp_path, 20), nprocs=2, join=True)
    out = [torch.load(tmp_path / f"rank{r}.pt") for r in range(2)]

    # Stream ran dry at step 15: both ranks stopped together, unfinished.
    assert out[0]["res"] == out[1]["res"] == {"finished": False, "step": 15}
    # DDP kept the replicas identical.
    for a, b in zip(out[0]["params"], out[1]["params"]):
        assert torch.equal(a, b)
    # Rank 0 wrote a single-process-format checkpoint at the same cursor 1 process reaches.
    state = torch.load(tmp_path / "ckpt.pt")
    assert state["step"] == 15
    assert tuple(state["cursor"]) == single
    for p, q in zip(state["model"].values(), _model().state_dict().values()):
        assert p.shape == q.shape                 # unwrapped (no "module." prefix)
    assert set(state["model"]) == set(_model().state_dict())

    # Cross world-size resume: more data arrives, one process finishes the run.
    w = ShardWriter(tmp_path, d=D, dtype="float32", acts_per_shard=40, max_shards=100)
    for b in range(12, 20):
        a = np.zeros((10, D), np.float32); a[:, 0] = np.arange(b * 10, b * 10 + 10)
        w.add(a, next_seq=b + 1)
    _, res = _fit(tmp_path, 20)
    assert res == {"finished": True, "step": 20}
