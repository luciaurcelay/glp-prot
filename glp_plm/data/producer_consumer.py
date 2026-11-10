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


def partition_pool(n_seqs: int, prior: dict, target: int, rank: int, nproc: int):
    """Split the REMAINING pool and the remaining act budget across `nproc` producers.

    `prior` is the frozen global producer state at the cutover (`next_seq`, `total_acts`);
    with one producer the whole pool and the whole budget come back unchanged. Returns
    `(lo, stop_at, rank_target)`:
      - `[lo, stop_at)` is this rank's contiguous slice of the pool past the cutover. The
        pool is shuffled once at build time, so a contiguous slice is already a random
        sample, and contiguous slices stay disjoint when the embed batch size changes
        between jobs (a strided split would not).
      - `rank_target` is an ABSOLUTE goal for this rank's own activation counter, which
        starts at zero at the cutover. The last rank takes the pool remainder and rank 0
        the activation remainder.
    """
    if not 0 <= rank < nproc:
        raise ValueError(f"rank {rank} out of range for nproc {nproc}")
    if nproc == 1:
        return 0, n_seqs, target
    base, done = prior.get("next_seq", 0), prior.get("total_acts", 0)
    span = (n_seqs - base) // nproc
    if span <= 0:
        raise ValueError(f"pool has {n_seqs - base:,} sequences left past the cutover, "
                         f"too few to split across {nproc} producers")
    lo = base + rank * span
    stop_at = n_seqs if rank == nproc - 1 else lo + span
    share = (target - done) // nproc
    return lo, stop_at, share + ((target - done) % nproc if rank == 0 else 0)


# ------------------------------------------------------------------ #
#  Producer side                                                      #
# ------------------------------------------------------------------ #
class ShardWriter:
    """Writes shards into the buffer; `nproc > 1` splits the work across producers.

    One producer saturates ~6.6k acts/s on an H100 while a 2-GPU DDP trainer consumes
    8.2k, so a single-producer pipeline is producer-bound. With `nproc` producers each
    rank owns a strided slice of the shard ids (rank r takes its own ids, stepping by
    `nproc`) and keeps its own `producer_state_r<rank>.json`, so the ranks never race on
    a cursor. Which POOL sequences a rank embeds is the caller's business
    (`produce_activations.py` gives each rank a disjoint contiguous range).

    `nproc == 1` is byte-for-byte the old behaviour, including the state file name, so
    an in-flight run resumes unchanged.
    """

    def __init__(self, buffer_dir, d: int, dtype: str = "float16",
                 acts_per_shard: int = 1_000_000, max_shards: int = 64,
                 poll_seconds: float = 5.0, rank: int = 0, nproc: int = 1,
                 start_seq: Optional[int] = None):
        self.dir = Path(buffer_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.d, self.dtype = d, dtype
        self.acts_per_shard, self.max_shards = acts_per_shard, max_shards
        self.poll_seconds = poll_seconds
        if not 0 <= rank < nproc:
            raise ValueError(f"rank {rank} out of range for nproc {nproc}")
        self.rank, self.nproc = rank, nproc
        self.state_name = STATE_NAME if nproc == 1 else f"producer_state_r{rank}.json"
        self.start_seq = start_seq

        meta = {"d": d, "dtype": dtype}
        meta_path = self.dir / "meta.json"
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            if old != meta:
                raise ValueError(f"{self.dir} was built with {old}, this run wants {meta}")
        else:
            _write_json_atomic(meta_path, meta)

        # A .tmp is an uncommitted shard from a killed job; its sequences are re-embedded.
        # With several producers a rank must only clear ITS OWN .tmp — another rank's is
        # a shard currently being written, and removing it would destroy live work.
        for sid, p in _scan(self.dir, ("tmp",)).items():
            if self.nproc == 1 or self._owns_tmp(p):
                shutil.rmtree(p)
        self.state = self._recover_state()
        # Publish the cursor at startup, not only on commit: the consumer reads these
        # files to tell "this shard is still being produced" from "this shard is gone"
        # (see ShardStream._producers_still_owe), and a rank that has not committed yet
        # is exactly the case that distinction is for.
        _write_json_atomic(self.dir / self.state_name, self.state)
        self._file = None
        self._n = 0

    def _recover_state(self) -> dict:
        state = {"next_shard": 0, "next_seq": 0, "total_acts": 0}
        path = self.dir / self.state_name
        if path.exists():
            state = json.loads(path.read_text())
        elif self.nproc > 1:
            # First job after a single -> multi producer cutover: this rank has no state
            # of its own yet, so derive its start from the frozen global state. Rank r
            # takes shard id base + r and then steps by nproc, and counts its own acts
            # from zero (the pre-cutover total stays in the global file). Deterministic
            # from on-disk state, so a crash before this rank's first commit recomputes
            # exactly the same start.
            #
            # `next_seq` must be THIS RANK'S pool start, not the global cursor: the
            # caller splits the remaining pool into disjoint per-rank ranges and only
            # rank 0's begins at the global cursor. Taking the global cursor for every
            # rank made every rank re-embed rank 0's range, silently duplicating rows
            # in the buffer instead of dividing the work.
            g = self.dir / STATE_NAME
            base = (json.loads(g.read_text()) if g.exists()
                    else {"next_shard": 0, "next_seq": 0, "total_acts": 0})
            if self.start_seq is None and self.rank != 0:
                raise ValueError(
                    f"rank {self.rank} has no state in {self.dir} and no start_seq; "
                    "pass the rank's own pool start or it would re-embed rank 0's range")
            state = {"next_shard": base["next_shard"] + self.rank,
                     "next_seq": base["next_seq"] if self.start_seq is None
                                 else self.start_seq,
                     "total_acts": 0}
        # A kill between a shard's rename and the state write leaves the state one
        # commit behind; the newest shard's own record is authoritative in that case.
        # Only THIS rank's shards can speak for this rank's cursor, hence the filter.
        mine = {}
        for sid, p in _scan(self.dir).items():
            try:
                m = json.loads((p / "meta.json").read_text())
            except OSError:
                continue
            if m.get("rank", 0) == self.rank:
                mine[sid] = m
        if mine:
            newest = mine[max(mine)]
            if newest["next_shard"] > state["next_shard"]:
                state = {k: newest[k] for k in state}
        return state

    def _owns_tmp(self, p: Path) -> bool:
        """True if this rank wrote the uncommitted shard at `p`.

        A .tmp has no meta.json yet (meta is written at commit), so `add()` drops an
        `owner` file naming the rank as soon as it opens one. A .tmp with no owner file
        predates this and can only have come from a single-producer run.
        """
        try:
            return int((p / "owner").read_text().strip()) == self.rank
        except (OSError, ValueError):
            return self.rank == 0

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
            # Owner marker first: a crash between mkdir and this would leave a .tmp that
            # _owns_tmp attributes to rank 0, which is the safe direction (rank 0 clears
            # it) as long as it is written before any data.
            (self._tmp / "owner").write_text(str(self.rank))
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
        new_state = {"next_shard": shard_id + self.nproc, "next_seq": next_seq,
                     "total_acts": self.state["total_acts"] + self._n}
        _write_json_atomic(self._tmp / "meta.json",
                           {"n": self._n, "rank": self.rank, **new_state})
        # Stats must exist before the first shard is visible: the trainer waits on them.
        # Rank 0 alone writes them, so several producers can't race to fit the scaler on
        # different shards (the value would be near-identical either way, but the loser's
        # os.replace could land after a reader has opened the winner's).
        stats = self.dir / STATS_NAME
        if self.rank == 0 and not stats.exists():
            arr = np.fromfile(self._tmp / "acts.dat", dtype=self.dtype).reshape(-1, self.d)
            tmp_stats = self.dir / (STATS_NAME + ".tmp")
            Scaler.fit(torch.from_numpy(arr.astype(np.float32))).save(tmp_stats)
            os.replace(tmp_stats, stats)
        os.rename(self._tmp, self.dir / f"{_shard_stem(shard_id)}.ready")
        _write_json_atomic(self.dir / self.state_name, new_state)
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

    def _producers_still_owe(self, shard_id: int) -> bool:
        """True if some producer's cursor has not yet reached `shard_id`.

        With several producers the shard ids interleave, so one rank can be several
        commits ahead of another and the buffer legitimately holds 208 and 210 while 207
        is still being written. "Lowest committed id exceeds the one I want" therefore
        stops meaning "that shard is gone" — the producers' own cursors do.

        Only the LIVE cursors count. After a single -> multi cutover the global
        `producer_state.json` is deliberately frozen at the cutover shard, so globbing
        `producer_state*.json` picked it up and pinned `min(nexts)` there forever, which
        makes this return True for every later shard and turns a genuine buffer/checkpoint
        mismatch into a silent wait until the wall-clock kill instead of a clear error.
        """
        live = sorted(self.dir.glob("producer_state_r*.json")) or [self.dir / STATE_NAME]
        nexts = []
        for p in live:
            if not p.exists():
                continue
            try:
                nexts.append(json.loads(p.read_text())["next_shard"])
            except (OSError, KeyError, json.JSONDecodeError):
                return True  # mid-write state file: assume it is still coming, retry
        return bool(nexts) and shard_id >= min(nexts)

    def _wait_for_shard(self, shard_id: int) -> Optional[Path]:
        while True:
            committed = _scan(self.dir)
            if shard_id in committed:
                return committed[shard_id]
            if committed and min(committed) > shard_id and not self._producers_still_owe(shard_id):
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
