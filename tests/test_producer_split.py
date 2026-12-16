"""Multi-producer sharding of the streaming buffer (glp_plm/data/producer_consumer.py).

A second producer exists because the 1-producer pipeline is producer-bound (bench: one
producer ~6.6k acts/s against a 2-GPU DDP trainer's 8.2k). These tests pin the three
things that have to hold for two producers to share one buffer, all without a GPU:
  * `nproc=1` is unchanged, including the state file name (an in-flight run resumes);
  * the ranks' shard ids and sequence cursors never collide, and each rank recovers its
    own cursor after a kill;
  * the consumer tolerates interleaved ids — one rank being ahead of another is normal,
    and used to trip the "shard is gone" guard.
"""
import json

import numpy as np
import pytest

from glp_plm.data.producer_consumer import STATE_NAME, ShardStream, ShardWriter

D = 8
PER_SHARD = 100


def _writer(tmp_path, rank=0, nproc=1):
    return ShardWriter(tmp_path, d=D, dtype="float16", acts_per_shard=PER_SHARD,
                       max_shards=64, poll_seconds=0.01, rank=rank, nproc=nproc)


def _acts(tag, n=PER_SHARD):
    """Rows carrying their own provenance in column 0, so duplicates are detectable."""
    a = np.zeros((n, D), dtype=np.float32)
    a[:, 0] = tag
    return a


def test_single_producer_layout_unchanged(tmp_path):
    w = _writer(tmp_path)
    assert w.state_name == STATE_NAME
    for i in range(3):
        w.add(_acts(i), next_seq=(i + 1) * 10)
    assert sorted(p.name for p in tmp_path.glob("shard_*")) == [
        "shard_00000000.ready", "shard_00000001.ready", "shard_00000002.ready"]
    assert json.loads((tmp_path / STATE_NAME).read_text()) == {
        "next_shard": 3, "next_seq": 30, "total_acts": 3 * PER_SHARD}


def test_ranks_do_not_collide(tmp_path):
    a, b = _writer(tmp_path, 0, 2), _writer(tmp_path, 1, 2)
    assert (a.state["next_shard"], b.state["next_shard"]) == (0, 1)
    for i in range(3):
        a.add(_acts(i), next_seq=10 + i)
        b.add(_acts(100 + i), next_seq=500 + i)
    ids = sorted(int(p.name[6:14]) for p in tmp_path.glob("shard_*.ready"))
    assert ids == [0, 1, 2, 3, 4, 5]
    # each rank keeps its own state file; the shared one is never touched
    assert json.loads((tmp_path / "producer_state_r0.json").read_text())["next_shard"] == 6
    assert json.loads((tmp_path / "producer_state_r1.json").read_text())["next_shard"] == 7
    assert not (tmp_path / STATE_NAME).exists()
    # no row was produced twice
    rows = []
    for p in sorted(tmp_path.glob("shard_*.ready")):
        rows.append(np.fromfile(p / "acts.dat", dtype=np.float16).reshape(-1, D)[0, 0])
    assert len(set(rows)) == 6


def test_cutover_from_single_producer(tmp_path):
    """A run that started with one producer hands both ranks a consistent start."""
    w = _writer(tmp_path)
    for i in range(3):
        w.add(_acts(i), next_seq=(i + 1) * 10)

    a, b = _writer(tmp_path, 0, 2), _writer(tmp_path, 1, 2)
    # ids continue past the single-producer run; both resume at its sequence cursor
    # (produce_activations.py then gives each a disjoint slice of the pool from there)
    assert (a.state["next_shard"], b.state["next_shard"]) == (3, 4)
    assert a.state["next_seq"] == b.state["next_seq"] == 30
    # acts are counted from zero per rank; the pre-cutover total stays in the global file
    assert a.state["total_acts"] == b.state["total_acts"] == 0
    assert json.loads((tmp_path / STATE_NAME).read_text())["total_acts"] == 3 * PER_SHARD


def test_rank_recovers_its_own_cursor(tmp_path):
    a, b = _writer(tmp_path, 0, 2), _writer(tmp_path, 1, 2)
    a.add(_acts(0), next_seq=11)
    b.add(_acts(1), next_seq=77)
    b.add(_acts(2), next_seq=88)
    # rank 0 restarts: it must pick up ITS cursor, not the one rank 1 advanced further
    a2 = _writer(tmp_path, 0, 2)
    assert a2.state == {"next_shard": 2, "next_seq": 11, "total_acts": PER_SHARD}


def test_rank_clears_only_its_own_tmp(tmp_path):
    a = _writer(tmp_path, 0, 2)
    b = _writer(tmp_path, 1, 2)
    b.add(_acts(9, n=PER_SHARD // 2), next_seq=5)        # rank 1 mid-shard -> .tmp
    live = list(tmp_path.glob("shard_*.tmp"))
    assert len(live) == 1
    _writer(tmp_path, 0, 2)                               # rank 0 restarts
    assert list(tmp_path.glob("shard_*.tmp")) == live, "rank 0 deleted rank 1's live shard"
    assert a.rank == 0


def test_consumer_waits_through_an_id_gap(tmp_path):
    """Rank 1 ahead of rank 0 leaves a hole; that is not a corrupt buffer."""
    a, b = _writer(tmp_path, 0, 2), _writer(tmp_path, 1, 2)
    b.add(_acts(1), next_seq=1)      # commits shard 1
    b.add(_acts(3), next_seq=2)      # commits shard 3; shard 0 still missing
    s = ShardStream(tmp_path, batch_size=10, seed=0, start_shard=0, deadline=0.0)
    assert s._producers_still_owe(0), "rank 0 has not reached shard 0 yet"
    assert s._wait_for_shard(0) is None, "should time out waiting, not raise"

    a.add(_acts(0), next_seq=1)      # rank 0 catches up
    assert s._wait_for_shard(0) is not None


def test_consumer_still_detects_a_stale_buffer(tmp_path):
    """The guard must keep firing when the shard really is gone."""
    w = _writer(tmp_path)
    for i in range(3):
        w.add(_acts(i), next_seq=i + 1)
    for p in sorted(tmp_path.glob("shard_*.ready"))[:2]:
        for f in p.iterdir():
            f.unlink()
        p.rmdir()
    s = ShardStream(tmp_path, batch_size=10, seed=0, start_shard=0, deadline=0.0)
    with pytest.raises(RuntimeError, match="does not match this checkpoint"):
        s._wait_for_shard(0)
