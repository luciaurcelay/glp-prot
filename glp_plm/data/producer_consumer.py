"""Streaming producer-consumer activation buffer (PLAN §5/§6.1).

Port of the GLP release's dynamic pipeline (`glp_dataset.py`, not vendored in our
submodule): a producer process on one GPU embeds proteins and commits fixed-size shards
into a bounded on-disk buffer; a trainer on another GPU consumes each shard once and the
shard is then deleted. Disk use is `buffer_max_shards` shards, not the whole run.

Shard lifecycle, under `buffer_dir/`:
    shard_00000012.tmp     being written by the producer (discarded on restart)
    shard_00000012.ready   committed, waiting for the trainer
    shard_00000012.active  being read by the trainer
    shard_00000012.done    fully read, deleted once a checkpoint covers it

Deliberate differences from the release, all forced by MN5's 2 h job cap (the release
assumes one uninterrupted run):
  * Shard ids are sequential, not timestamps, so "where was I" is one integer.
  * Producer state (position in the sequence pool) is persisted with every commit.
  * The trainer's cursor (shard, offset) is stored in its checkpoint, and each shard's
    permutation is a pure function of (seed, shard id), so a resume continues from the
    exact next batch: no activation is skipped or trained on twice.
  * The trainer, not the producer, deletes shards, and only after a checkpoint. In the
    release ejection targets the oldest shard, which in steady state is one the trainer
    has already read, so the effective behaviour (back-pressure) is the same.
  * A shard holds whole embed batches, so the sequence cursor is exact; shards are
    therefore slightly over `acts_per_shard`.
  * Shards are read into RAM rather than memmapped: random page faults on GPFS are the
    I/O contention the 650M depth scan hit, and a shard is only a few GB.

The sequence pool is shuffled once up front. UniRef50's file order is by cluster size,
so without that the training stream would be non-stationary over the run.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np
import torch

from glp_plm.diffusion.scaler import Scaler

_SHARD_RE = re.compile(r"^shard_(\d{8})\.(tmp|ready|active|done)$")
_COMMITTED = ("ready", "active", "done")
STATS_NAME = "rep_statistics.pt"
STATE_NAME = "producer_state.json"


def _shard_stem(shard_id: int) -> str:
    return f"shard_{shard_id:08d}"


def _write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def _scan(buffer_dir: Path, suffixes=_COMMITTED) -> dict:
    """{shard_id: path} of shards on disk whose state is in `suffixes`."""
    found = {}
    for p in Path(buffer_dir).iterdir():
        m = _SHARD_RE.match(p.name)
        if m and m.group(2) in suffixes:
            found[int(m.group(1))] = p
    return found


# ------------------------------------------------------------------ #
#  Sequence pool                                                      #
# ------------------------------------------------------------------ #
def load_or_build_pool(pool_path: Path, build: Callable[[], List[str]], seed: int) -> List[str]:
    """Shuffled training sequences, one per line in `pool_path` (built once).

    The file is what makes the producer's integer cursor meaningful across jobs, so it
    is never rebuilt once it exists.
    """
    pool_path = Path(pool_path)
    if not pool_path.exists():
        seqs = list(build())
        random.Random(seed).shuffle(seqs)
        pool_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = pool_path.with_suffix(pool_path.suffix + ".tmp")
        with gzip.open(tmp, "wt", compresslevel=1) as f:
            f.write("\n".join(seqs) + "\n")
        os.replace(tmp, pool_path)
        return seqs
    with gzip.open(pool_path, "rt") as f:
        return [line.strip() for line in f if line.strip()]


# ------------------------------------------------------------------ #
#  Producer side                                                      #
# ------------------------------------------------------------------ #
class ShardWriter:
    def __init__(self, buffer_dir, d: int, dtype: str = "float16",
                 acts_per_shard: int = 1_000_000, max_shards: int = 64,
                 poll_seconds: float = 5.0):
        self.dir = Path(buffer_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.d, self.dtype = d, dtype
        self.acts_per_shard, self.max_shards = acts_per_shard, max_shards
        self.poll_seconds = poll_seconds

        meta = {"d": d, "dtype": dtype}
        meta_path = self.dir / "meta.json"
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            if old != meta:
                raise ValueError(f"{self.dir} was built with {old}, this run wants {meta}")
        else:
            _write_json_atomic(meta_path, meta)

        # A .tmp is an uncommitted shard from a killed job; its sequences are re-embedded.
        for p in _scan(self.dir, ("tmp",)).values():
            shutil.rmtree(p)
        self.state = self._recover_state()
        self._file = None
        self._n = 0

    def _recover_state(self) -> dict:
        state = {"next_shard": 0, "next_seq": 0, "total_acts": 0}
        path = self.dir / STATE_NAME
        if path.exists():
            state = json.loads(path.read_text())
        # A kill between a shard's rename and the state write leaves the state one
        # commit behind; the newest shard's own record is authoritative in that case.
        committed = _scan(self.dir)
        if committed:
            newest = json.loads((committed[max(committed)] / "meta.json").read_text())
            if newest["next_shard"] > state["next_shard"]:
                state = {k: newest[k] for k in state}
        return state

    @property
    def next_seq(self) -> int:
        return self.state["next_seq"]

    @property
    def total_acts(self) -> int:
        return self.state["total_acts"]

    def _wait_for_room(self) -> None:
        # The trainer frees room, so this is back-pressure, not an error.
        while len(_scan(self.dir)) >= self.max_shards:
            time.sleep(self.poll_seconds)

    def add(self, acts: np.ndarray, next_seq: int) -> None:
        """Append one embed batch; `next_seq` is the pool index after this batch."""
        acts = np.asarray(acts).reshape(-1, self.d)
        if self._file is None:
            self._wait_for_room()
            self._tmp = self.dir / f"{_shard_stem(self.state['next_shard'])}.tmp"
            self._tmp.mkdir()
            self._file = open(self._tmp / "acts.dat", "wb")
            self._n = 0
        acts.astype(self.dtype, copy=False).tofile(self._file)
        self._n += len(acts)
        if self._n >= self.acts_per_shard:
            self._commit(next_seq)

    def _commit(self, next_seq: int) -> None:
        self._file.close()
        self._file = None
        shard_id = self.state["next_shard"]
        new_state = {"next_shard": shard_id + 1, "next_seq": next_seq,
                     "total_acts": self.state["total_acts"] + self._n}
        _write_json_atomic(self._tmp / "meta.json", {"n": self._n, **new_state})
        # Stats must exist before the first shard is visible: the trainer waits on them.
        stats = self.dir / STATS_NAME
        if not stats.exists():
            arr = np.fromfile(self._tmp / "acts.dat", dtype=self.dtype).reshape(-1, self.d)
            tmp_stats = self.dir / (STATS_NAME + ".tmp")
            Scaler.fit(torch.from_numpy(arr.astype(np.float32))).save(tmp_stats)
            os.replace(tmp_stats, stats)
        os.rename(self._tmp, self.dir / f"{_shard_stem(shard_id)}.ready")
        _write_json_atomic(self.dir / STATE_NAME, new_state)
        self.state = new_state


# ------------------------------------------------------------------ #
#  Consumer side                                                      #
# ------------------------------------------------------------------ #
class ShardStream:
    """Yields `(batch, (shard_id, offset))`; the cursor addresses the NEXT batch.

    Iteration ends only when `deadline` (time.time() value) passes while waiting for
    a shard; the trainer decides how many steps it wants.

    Data-parallel training (`world_size > 1`): every rank walks the SAME global batch
    sequence (same per-shard permutation, same cursor) and yields only its contiguous
    1/world_size slice of each global batch. The cursor therefore means exactly what it
    means single-process, so a checkpoint resumes under any world size that divides
    `batch_size`. Only rank 0 renames or deletes shards; the other ranks only read.
    """

    def __init__(self, buffer_dir, batch_size: int, seed: int = 0, start_shard: int = 0,
                 start_offset: int = 0, deadline: Optional[float] = None,
                 poll_seconds: float = 1.0, rank: int = 0, world_size: int = 1):
        self.dir = Path(buffer_dir)
        meta = json.loads((self.dir / "meta.json").read_text())
        self.d, self.dtype = meta["d"], meta["dtype"]
        if batch_size % world_size:
            raise ValueError(f"batch_size {batch_size} is not divisible by world_size {world_size}")
        self.batch_size, self.seed = batch_size, seed
        self.rank, self.world_size = rank, world_size
        self.start_shard, self.start_offset = start_shard, start_offset
        self.deadline, self.poll_seconds = deadline, poll_seconds
        self.release_before(start_shard)   # a kill can land between checkpoint and delete

    def release_before(self, shard_id: int) -> None:
        """Delete shards a saved checkpoint no longer needs (rank 0 only)."""
        if self.rank != 0:
            return
        for sid, path in _scan(self.dir).items():
            if sid < shard_id:
                shutil.rmtree(path, ignore_errors=True)

    def _wait_for_shard(self, shard_id: int) -> Optional[Path]:
        while True:
            committed = _scan(self.dir)
            if shard_id in committed:
                return committed[shard_id]
            if committed and min(committed) > shard_id:
                raise RuntimeError(
                    f"shard {shard_id} is gone but {min(committed)} exists: the buffer in "
                    f"{self.dir} does not match this checkpoint (restarted training "
                    f"without clearing the buffer?)")
            if self.deadline is not None and time.time() >= self.deadline:
                return None
            time.sleep(self.poll_seconds)

    def _load_shard(self, shard_id: int):
        """(path, array) for a committed shard, or (None, None) on deadline.

        Rank 0 marks a .ready shard .active before reading. The other ranks never rename,
        and retry if rank 0 renamed the directory between their scan and their read.
        """
        while True:
            path = self._wait_for_shard(shard_id)
            if path is None:
                return None, None
            if self.rank == 0 and path.suffix == ".ready":
                active = path.with_suffix(".active")
                os.rename(path, active)
                path = active
            try:
                arr = np.fromfile(path / "acts.dat", dtype=self.dtype).reshape(-1, self.d)
            except FileNotFoundError:
                if self.rank == 0:
                    raise
                continue
            return path, arr

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, Tuple[int, int]]]:
        shard_id, offset = self.start_shard, self.start_offset
        while True:
            path, arr = self._load_shard(shard_id)
            if arr is None:
                return
            perm = np.random.default_rng([self.seed, shard_id]).permutation(len(arr))
            bs = self.batch_size
            per = bs // self.world_size
            lo, hi = self.rank * per, (self.rank + 1) * per
            # The sub-batch tail of each shard is dropped (< batch_size of ~1M).
            while offset + bs <= len(arr):
                idx = perm[offset:offset + bs][lo:hi]
                offset += bs
                yield torch.from_numpy(arr[idx].astype(np.float32)), (shard_id, offset)
            if self.rank == 0 and path.suffix == ".active":
                os.rename(path, path.with_suffix(".done"))
            del arr
            shard_id, offset = shard_id + 1, 0


def wait_for_scaler(buffer_dir, deadline: Optional[float] = None,
                    poll_seconds: float = 5.0) -> Optional[Scaler]:
    """Block until the producer has published the standardizer (None on deadline)."""
    path = Path(buffer_dir) / STATS_NAME
    while not path.exists():
        if deadline is not None and time.time() >= deadline:
            return None
        time.sleep(poll_seconds)
    return Scaler.load(path)
