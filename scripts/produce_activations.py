#!/usr/bin/env python
"""Producer half of the producer-consumer pipeline (`data.store_mode: stream`).

Embeds a shuffled UniRef50 pool at the hooked layer through the same ActivationExtractor
as extract_activations.py (hook parity) and commits shards into the run's bounded buffer.
Restartable: continues from the pool position recorded with the last committed shard.
The trainer is `train_glp.py`; `scripts/launchers/submit_train_stream.sh` runs both.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from glp_plm.config import load_config
from glp_plm.data import swissprot_labels as sl
from glp_plm.data.activation_extractor import ActivationExtractor
from glp_plm.data.producer_consumer import (ShardWriter, load_or_build_pool,
                                            partition_pool)
from glp_plm.utils import resolve_shared_dir, resolve_storage_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exclude-from", required=True,
                    help="UniProt TSV of eval proteins, which must never be trained on")
    ap.add_argument("--embed-batch-size", type=int, default=64,
                    help="32 measured fastest on H100 (7.2k vs 6.5k acts/s at 64/128); "
                         "padding waste grows with batch size. Does not change the "
                         "activations — ESM masks pad positions — only the throughput.")
    ap.add_argument("--producer-rank", type=int, default=0)
    ap.add_argument("--producers", type=int, default=1,
                    help="number of producer processes sharing this buffer; each rank "
                         "gets a disjoint contiguous slice of the remaining pool and "
                         "its own strided shard ids")
    args = ap.parse_args()
    if not 0 <= args.producer_rank < args.producers:
        raise SystemExit(f"--producer-rank {args.producer_rank} out of range for "
                         f"--producers {args.producers}")

    cfg = load_config(args.config)
    cfg.check_supported()
    if cfg.data.store_mode != "stream":
        raise SystemExit("produce_activations.py needs data.store_mode: stream")
    if cfg.data.train_fasta != "uniref50":
        raise SystemExit("produce_activations.py needs data.train_fasta: uniref50")

    out = Path(cfg.output_dir)
    buffer_dir = resolve_storage_dir(out, "act_buffer", "GLP_DATA_ROOT", symlink=False)
    shared = resolve_shared_dir("uniref50", "GLP_DATA_ROOT")
    n_pool = cfg.data.pool_n_seqs
    pool_path = shared / f"pool_{n_pool}_seed{cfg.seed}.txt.gz"
    exclude = sl.read_accessions(Path(args.exclude_from))
    print(f"[produce] excluding {len(exclude):,} eval accessions", flush=True)
    seqs = load_or_build_pool(
        pool_path,
        lambda: sl.read_fasta_slice(shared / "uniref50.fasta.gz", n_seqs=n_pool,
                                    exclude=exclude, seed=cfg.seed),
        seed=cfg.seed)
    # Second, content-addressed exclusion pass. The accession filter above only drops
    # clusters whose UniRef representative carries an eval accession; identical
    # sequences registered under a different accession survive it (3 did, two in the
    # probing TEST split — see sl.read_eval_sequence_hashes). Done here rather than at
    # pool-build time so a pool file built before this existed is still protected, and
    # before write_train_manifest so the manifest the probing leakage gate reads
    # describes the filtered set.
    seqs, n_dropped = sl.drop_eval_sequences(seqs, sl.read_eval_sequence_hashes(Path(args.exclude_from)))
    print(f"[produce] dropped {n_dropped} pool sequences matching an eval sequence "
          f"by content hash; {len(seqs):,} remain", flush=True)

    manifest = buffer_dir / "train_manifest.json"
    if not manifest.exists():
        sl.write_train_manifest(seqs, manifest)

    # The trainer drops each shard's sub-batch tail, so produce slightly more than n.
    margin = 2 * cfg.train.batch_size / cfg.data.buffer_acts_per_shard
    target = int(cfg.data.n_train_activations * (1 + margin))

    # Pool partition. With one producer this is the whole pool and `target` is the whole
    # job, exactly as before. With several, the remaining pool is cut into contiguous
    # per-rank ranges from the cutover point: the pool was shuffled once at build time
    # (`load_or_build_pool`), so a contiguous range is already a random sample of it, and
    # contiguous ranges are the only partition that stays disjoint when the embed batch
    # size changes between jobs. The already-produced acts stay in the global state file,
    # so each rank counts only what it adds and owes its share of what is left.
    #
    # Computed BEFORE the writer, because `lo` is what a rank with no state of its own
    # must start embedding at. The writer cannot derive it: only the caller knows how
    # the pool was split.
    # Each rank's own counter starts at zero at the cutover, so partition_pool returns an
    # absolute goal, not an increment on what the rank has already done: adding
    # writer.total_acts to it made the target recede by another share every job, so a
    # rank could never reach it and never exit 0.
    prior = json.loads((buffer_dir / "producer_state.json").read_text()) \
        if (buffer_dir / "producer_state.json").exists() else {"next_seq": 0, "total_acts": 0}
    lo, stop_at, target = partition_pool(len(seqs), prior, target,
                                         args.producer_rank, args.producers)

    writer = ShardWriter(buffer_dir, d=cfg.model.activation_dim,
                         dtype=cfg.data.activation_dtype,
                         acts_per_shard=cfg.data.buffer_acts_per_shard,
                         max_shards=cfg.data.buffer_max_shards,
                         rank=args.producer_rank, nproc=args.producers,
                         start_seq=lo if args.producers > 1 else None)
    if args.producers > 1:
        # A resumed rank is past `lo`; a fresh one is exactly at it. Either way it must
        # be inside its own range, or two ranks are embedding the same sequences.
        if not lo <= writer.next_seq <= stop_at:
            raise SystemExit(
                f"rank {args.producer_rank} cursor {writer.next_seq:,} is outside its "
                f"pool range [{lo:,}, {stop_at:,}) -- refusing to run, as this either "
                "duplicates another rank's work or skips its own. Check that "
                f"--producers {args.producers} matches the run that wrote the state.")
        print(f"[produce] rank {args.producer_rank}/{args.producers}: pool range "
              f"[{lo:,}, {stop_at:,}), at {writer.next_seq:,}, owes {target:,} acts "
              f"(has {writer.total_acts:,})", flush=True)
    print(f"[produce] pool {len(seqs):,} seqs, starting at {writer.next_seq:,}; "
          f"committed {writer.total_acts:,}/{target:,} activations", flush=True)

    extractor = ActivationExtractor(cfg.data.model_name, layer=cfg.data.layer, device=cfg.device)
    bs, i, last_log = args.embed_batch_size, writer.next_seq, writer.total_acts
    while writer.total_acts < target:
        batch = seqs[i:min(i + bs, stop_at)]
        if not batch:
            raise RuntimeError(f"pool exhausted after {writer.total_acts:,} activations; "
                               "raise data.pool_n_seqs and start a new run")
        acts = extractor.extract_many(batch, batch_size=bs)
        i += len(batch)
        writer.add(acts.detach().cpu().numpy() if torch.is_tensor(acts) else acts, next_seq=i)
        if writer.total_acts >= last_log + 10_000_000:
            last_log = writer.total_acts
            print(f"[produce] committed {last_log:,}/{target:,} activations", flush=True)
    print(f"[produce] done: {writer.total_acts:,} activations", flush=True)


if __name__ == "__main__":
    main()
