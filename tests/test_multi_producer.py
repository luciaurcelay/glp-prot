"""Disjointness guarantees when several producers share one activation buffer.

The streamed pipeline was single-producer until the 650M run turned out to be
producer-bound (6.6k acts/s produced vs 8.2k consumed by a 2-GPU DDP trainer). Splitting
the producer across GPUs is only sound if the ranks never embed the same pool sequence:
a duplicate is not an error anywhere downstream, it just quietly puts the same rows in
the buffer twice, so a "1B activations, one epoch" run trains on fewer unique rows than
it reports. Hence these tests, which assert disjointness by content rather than by
inspecting cursors.

The pool-sequence -> activations mapping is faked here (one row per sequence, carrying
the sequence index) so the guarantees can be checked without running ESM.
"""
import json
import shutil
import time

import numpy as np
import pytest

from glp_plm.data.producer_consumer import ShardStream, ShardWriter, partition_pool

D = 4


def _rows(ids):
    """One row per pool sequence, first column = the sequence index that produced it."""
    a = np.zeros((len(ids), D), dtype=np.float32)
    a[:, 0] = np.asarray(ids, dtype=np.float32)
    return a


def _writer(buffer_dir, rank, nproc, start_seq=None, acts_per_shard=10):
    return ShardWriter(buffer_dir, d=D, dtype="float32", acts_per_shard=acts_per_shard,
                       max_shards=1000, poll_seconds=0.01, rank=rank, nproc=nproc,
                       start_seq=start_seq)


def _produce(buffer_dir, rank, nproc, n_seqs, prior, target, batch=3):
    """Run one rank the way produce_activations.py does, over a faked pool."""
    lo, stop_at, rank_target = partition_pool(n_seqs, prior, target, rank, nproc)
    w = _writer(buffer_dir, rank, nproc, start_seq=lo if nproc > 1 else None)
    assert lo <= w.next_seq <= stop_at, "cursor escaped this rank's range"
    i = w.next_seq
    while w.total_acts < rank_target and i < stop_at:
        ids = list(range(i, min(i + batch, stop_at)))
        i += len(ids)
        w.add(_rows(ids), next_seq=i)
    return w


def _committed_ids(buffer_dir):
    """Every activation in the buffer, as the pool index that produced it."""
    out = []
    for p in sorted(buffer_dir.glob("*.ready")):
        meta = json.loads((p / "meta.json").read_text())
        arr = np.fromfile(p / "acts.dat", dtype="float32").reshape(-1, D)
        assert len(arr) == meta["n"]
        out += [int(x) for x in arr[:, 0]]
    return out


def _seed_single_producer(buffer_dir, n_seqs):
    """A run that started single-producer, as every in-flight run did."""
    w = _writer(buffer_dir, rank=0, nproc=1)
    i = 0
    while i < n_seqs:
        ids = list(range(i, min(i + 5, n_seqs)))
        i += len(ids)
        w.add(_rows(ids), next_seq=i)
    return w


# ------------------------------------------------------------------ #
#  The bug this module exists for                                     #
# ------------------------------------------------------------------ #
def test_cutover_to_two_producers_embeds_no_sequence_twice(tmp_path):
    """The regression: both ranks used to start at the global cursor.

    Rank 1's range is [lo1, n), but it took its `next_seq` from the frozen global state
    like rank 0 did, so it re-embedded the whole of rank 0's range before reaching its
    own. Every row in [cutover, lo1) landed in the buffer twice.
    """
    _seed_single_producer(tmp_path, n_seqs=30)
    prior = json.loads((tmp_path / "producer_state.json").read_text())
    assert prior["next_seq"] == 30

    before = _committed_ids(tmp_path)
    for rank in (0, 1):
        _produce(tmp_path, rank, nproc=2, n_seqs=100, prior=prior, target=10_000)

    produced = _committed_ids(tmp_path)[len(before):]
    assert sorted(produced) == sorted(set(produced)), "a pool sequence was embedded twice"
    assert set(produced) == set(range(30, 100)), "the two ranks did not cover the pool"


def test_a_rank_that_resumes_stays_inside_its_own_range(tmp_path):
    """Second and later jobs read the rank's OWN state, not the frozen global one."""
    _seed_single_producer(tmp_path, n_seqs=30)
    prior = json.loads((tmp_path / "producer_state.json").read_text())
    lo1, stop1, _ = partition_pool(100, prior, 10_000, rank=1, nproc=2)

    # job 1: rank 1 gets partway through its range, then the job is killed
    w = _produce(tmp_path, 1, 2, n_seqs=100, prior=prior, target=prior["total_acts"] + 12)
    mid = w.next_seq
    assert lo1 < mid < stop1

    # job 2: same partition, but the rank now has state of its own
    w2 = _produce(tmp_path, 1, 2, n_seqs=100, prior=prior, target=10_000)
    assert w2.next_seq >= mid
    ids = _committed_ids(tmp_path)
    assert sorted(ids) == sorted(set(ids))


def test_rank_without_state_or_start_seq_is_refused(tmp_path):
    """Rather than silently defaulting to the global cursor, which is rank 0's start."""
    _seed_single_producer(tmp_path, n_seqs=10)
    with pytest.raises(ValueError, match="no start_seq"):
        _writer(tmp_path, rank=1, nproc=2, start_seq=None)


# ------------------------------------------------------------------ #
#  Partition arithmetic                                               #
# ------------------------------------------------------------------ #
def test_partition_is_a_disjoint_cover_of_the_remaining_pool():
    prior = {"next_seq": 714_368, "total_acts": 213_000_198}   # the live 650M buffer
    n, target = 4_999_997, 1_008_192_000
    spans = [partition_pool(n, prior, target, r, 4) for r in range(4)]
    assert spans[0][0] == prior["next_seq"]
    assert spans[-1][1] == n
    for (_, hi, _), (lo, _, _) in zip(spans, spans[1:]):
        assert hi == lo, "ranges must abut exactly: no gap, no overlap"
    assert sum(t for _, _, t in spans) == target - prior["total_acts"]


def test_single_producer_partition_is_the_whole_job():
    lo, stop, target = partition_pool(1000, {"next_seq": 50, "total_acts": 7}, 999, 0, 1)
    assert (lo, stop, target) == (0, 1000, 999)


def test_rank_target_is_absolute_not_an_increment():
    """It is compared against the rank's own counter, which restarts at 0 at cutover.

    Adding the rank's accumulated total to it made the goal recede by a further share on
    every job, so a producer never reached its target and never exited 0.
    """
    prior = {"next_seq": 0, "total_acts": 400}
    targets = [partition_pool(100, prior, 1000, r, 2)[2] for r in (0, 1)]
    assert targets == [300, 300]
    assert sum(targets) == 1000 - 400


def test_too_small_a_remainder_is_an_error_not_a_silent_empty_range():
    with pytest.raises(ValueError, match="too few to split"):
        partition_pool(100, {"next_seq": 99, "total_acts": 0}, 1000, 0, 4)


# ------------------------------------------------------------------ #
#  Shard bookkeeping                                                  #
# ------------------------------------------------------------------ #
def test_ranks_take_strided_shard_ids_and_never_collide(tmp_path):
    _seed_single_producer(tmp_path, n_seqs=30)       # shards 0..2, next_shard 3
    prior = json.loads((tmp_path / "producer_state.json").read_text())
    for rank in (0, 1):
        _produce(tmp_path, rank, nproc=2, n_seqs=100, prior=prior, target=10_000)

    owners = {}
    for p in sorted(tmp_path.glob("*.ready")):
        meta = json.loads((p / "meta.json").read_text())
        sid = int(p.name.split("_")[1].split(".")[0])
        assert sid not in owners, f"shard {sid} written twice"
        owners[sid] = meta.get("rank", 0)
    new = {s: r for s, r in owners.items() if s >= prior["next_shard"]}
    assert new, "no new shards were committed"
    for sid, rank in new.items():
        assert (sid - prior["next_shard"]) % 2 == rank, "shard ids are not strided by rank"


def test_each_rank_keeps_its_own_state_file(tmp_path):
    _seed_single_producer(tmp_path, n_seqs=30)
    prior = json.loads((tmp_path / "producer_state.json").read_text())
    for rank in (0, 1):
        _produce(tmp_path, rank, nproc=2, n_seqs=100, prior=prior, target=10_000)
    assert (tmp_path / "producer_state_r0.json").exists()
    assert (tmp_path / "producer_state_r1.json").exists()
    # The pre-cutover global file is frozen: the partition is recomputed from it on
    # every job, so a rank advancing it would move the ranges under the other rank.
    assert json.loads((tmp_path / "producer_state.json").read_text()) == prior


def test_a_missing_shard_is_still_an_error_after_the_cutover(tmp_path):
    """The frozen global state file must not pin the "still owed" cursor forever.

    `_producers_still_owe` globbed `producer_state*.json`, which also matched the global
    file left frozen at the cutover shard. min(nexts) then stuck there, every later shard
    read as "still being produced", and a buffer that genuinely no longer matches the
    checkpoint would hang until the wall-clock kill instead of saying so.
    """
    _seed_single_producer(tmp_path, n_seqs=30)
    prior = json.loads((tmp_path / "producer_state.json").read_text())
    for rank in (0, 1):
        _produce(tmp_path, rank, nproc=2, n_seqs=100, prior=prior, target=10_000)

    stream = ShardStream(tmp_path, batch_size=2, deadline=time.time() + 5,
                         poll_seconds=0.01)
    # Both ranks have run past the cutover shard, so nothing is owed at or below it.
    assert not stream._producers_still_owe(prior["next_shard"])

    # A shard the buffer has genuinely dropped must still fail fast rather than wait.
    shutil.rmtree(tmp_path / "shard_00000000.ready")
    with pytest.raises(RuntimeError, match="is gone"):
        list(ShardStream(tmp_path, batch_size=2, start_shard=0,
                         deadline=time.time() + 5, poll_seconds=0.01))


def test_single_producer_path_is_byte_for_byte_unchanged(tmp_path, tmp_path_factory):
    """nproc == 1 must not notice any of this: in-flight runs resume unchanged."""
    other = tmp_path_factory.mktemp("single")
    a = _seed_single_producer(tmp_path, n_seqs=30)
    b = _seed_single_producer(other, n_seqs=30)
    assert a.state == b.state
    assert _committed_ids(tmp_path) == _committed_ids(other) == list(range(30))
    assert not list(tmp_path.glob("producer_state_r*.json"))
