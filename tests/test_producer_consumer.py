"""Exactly-once and restart guarantees of the streaming activation buffer."""
import threading
import time

import numpy as np
import torch

import glp_plm.data.swissprot_labels as sl
from glp_plm.config import ModelConfig
from glp_plm.data.producer_consumer import ShardStream, ShardWriter, wait_for_scaler
from glp_plm.diffusion.scaler import Scaler
from glp_plm.model import GLPDenoiser
from glp_plm.train.trainer import fit_stream

D = 4


def _rows(start, n):
    """Rows whose first column is a unique id, representable exactly in float32."""
    a = np.zeros((n, D), dtype=np.float32)
    a[:, 0] = np.arange(start, start + n)
    return a


def _write(buffer_dir, n_batches, per_batch=10, acts_per_shard=30, start=0):
    w = ShardWriter(buffer_dir, d=D, dtype="float32", acts_per_shard=acts_per_shard,
                    max_shards=100, poll_seconds=0.01)
    for b in range(n_batches):
        w.add(_rows(start + b * per_batch, per_batch), next_seq=b + 1)
    return w


def _ids(batches):
    return sorted(int(x) for b in batches for x in b[:, 0])


def test_every_row_is_seen_exactly_once_across_shards(tmp_path):
    _write(tmp_path, n_batches=9)
    stream = ShardStream(tmp_path, batch_size=10, deadline=time.time() + 0.2, poll_seconds=0.01)
    assert _ids([b for b, _ in stream]) == list(range(90))


def test_resume_from_cursor_continues_exactly(tmp_path):
    _write(tmp_path, n_batches=9)
    full = [(b.clone(), c) for b, c in ShardStream(
        tmp_path, batch_size=10, seed=3, deadline=time.time() + 0.2, poll_seconds=0.01)]
    k = 4  # mid-way through the second shard
    resumed = list(ShardStream(tmp_path, batch_size=10, seed=3, start_shard=full[k][1][0],
                               start_offset=full[k][1][1], deadline=time.time() + 0.2,
                               poll_seconds=0.01))
    assert len(resumed) == len(full) - k - 1
    for (a, _), (b, _) in zip(resumed, full[k + 1:]):
        assert torch.equal(a, b)


def test_uncommitted_shard_is_replayed_after_producer_restart(tmp_path):
    w = _write(tmp_path, n_batches=4)            # 1 shard committed, 1 batch uncommitted
    assert (w.next_seq, w.total_acts) == (3, 30)
    assert len(list(tmp_path.glob("*.tmp"))) == 1
    w2 = ShardWriter(tmp_path, d=D, dtype="float32", acts_per_shard=30, max_shards=100)
    assert (w2.next_seq, w2.total_acts) == (3, 30)
    assert not list(tmp_path.glob("*.tmp"))


def test_producer_recovers_when_state_write_was_lost(tmp_path):
    _write(tmp_path, n_batches=6)
    state = tmp_path / "producer_state.json"
    state.write_text('{"next_shard": 1, "next_seq": 3, "total_acts": 30}')
    w = ShardWriter(tmp_path, d=D, dtype="float32", acts_per_shard=30, max_shards=100)
    assert (w.state["next_shard"], w.next_seq, w.total_acts) == (2, 6, 60)


def test_full_buffer_blocks_until_a_shard_is_released(tmp_path):
    w = ShardWriter(tmp_path, d=D, dtype="float32", acts_per_shard=10, max_shards=2,
                    poll_seconds=0.01)
    w.add(_rows(0, 10), 1)
    w.add(_rows(10, 10), 2)
    t = threading.Thread(target=lambda: w.add(_rows(20, 10), 3), daemon=True)
    t.start()
    time.sleep(0.1)
    assert t.is_alive()
    ShardStream(tmp_path, batch_size=10, start_shard=1)   # releases shard 0
    t.join(timeout=2)
    assert not t.is_alive()


def test_missing_shard_is_an_error_not_a_silent_skip(tmp_path):
    _write(tmp_path, n_batches=6)
    ShardStream(tmp_path, batch_size=10, start_shard=1)   # shard 0 deleted
    try:
        next(iter(ShardStream(tmp_path, batch_size=10, start_shard=0)))
    except RuntimeError as e:
        assert "does not match" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def _train(tmp_path, total_steps, deadline=None):
    cfg = ModelConfig(activation_dim=D, n_blocks=1)
    cfg.resolve()
    model = GLPDenoiser(cfg)
    res = fit_stream(
        model,
        lambda s, o: ShardStream(tmp_path, batch_size=10, start_shard=s, start_offset=o,
                                 deadline=time.time() + 0.5, poll_seconds=0.01),
        total_steps, lr=1e-3, warmup_ratio=0.1, lr_initial_factor=0.1, lr_final_factor=0.1,
        grad_clip=1.0, scaler=Scaler(torch.zeros(D), torch.ones(D)),
        logger=lambda *_: None, ckpt_path=tmp_path / "ckpt.pt", ckpt_every=2, deadline=deadline)
    return res


def test_fit_stream_stops_saves_and_resumes_to_completion(tmp_path):
    _write(tmp_path, n_batches=12, acts_per_shard=20)
    assert _train(tmp_path, total_steps=4, deadline=time.time() - 1) == {"finished": False, "step": 0}
    first = _train(tmp_path, total_steps=4)
    second = _train(tmp_path, total_steps=4)
    assert first["finished"] and second == {"finished": True, "step": 4}


def test_eval_sequences_are_dropped_by_content_not_accession(tmp_path):
    """The accession filter misses an eval protein whose UniRef representative is
    registered under a different accession. Measured on the real 5M seed-0 pool: 3
    got through, two of them in the probing TEST split. Guards the content filter.
    """
    tsv = tmp_path / "eval.tsv"
    tsv.write_text("Entry\tSequence\nP00001\tMKVLAA\nP00002\tGGWWYY\n")
    hashes = sl.read_eval_sequence_hashes(tsv)
    assert len(hashes) == 2

    # "mkvlaa" is the same protein under a different accession and in lower case:
    # an accession-keyed filter keeps it, a content-keyed one must not.
    pool = ["AAACCC", "mkvlaa", "DDDEEE", "GGWWYY"]
    kept, dropped = sl.drop_eval_sequences(pool, hashes)
    assert kept == ["AAACCC", "DDDEEE"] and dropped == 2

    # Order must survive, or a producer resuming at a persisted cursor would read a
    # different sequence than the one its already-written shards came from.
    kept_only_tail, _ = sl.drop_eval_sequences(["AAACCC", "DDDEEE", "GGWWYY"], hashes)
    assert kept_only_tail == ["AAACCC", "DDDEEE"]
