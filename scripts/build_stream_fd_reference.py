#!/usr/bin/env python
"""Build an FD reference ActivationStore from a streamed run's own retained shards.

Why this exists (PLAN §6.4; Luo et al. §3.1): the paper computes FD against "50k
activations sampled from the dataset used to train GLP". A `store_mode: stream` run has
no persistent training store — the producer-consumer buffer deletes each shard once the
trainer has read it (`glp_plm/data/producer_consumer.py`). So `eval_generation.py` was
pointed at a *different* run's precached store, which grades the model against a
distribution it was not trained on and inflates the mean term of FD.

The buffer's last `buffer_max_shards` shards survive the run, which is enough for a 50k
reference. This script concatenates them into the flat ActivationStore layout
(`activations.dat` + `meta.json`) that `ActivationStore` and `eval_generation.py` expect.

Note the shards are the END of the stream, but the sequence pool is shuffled once up
front (`load_or_build_pool`), so a contiguous run of shards is a random sample of the
pool, not a biased slice. Shards whose state is `.ready` were produced but never consumed
by the trainer, i.e. they are held out from training; `.done`/`.active` ones were trained
on. `--only-unseen` keeps just the held-out ones.

Usage:
  python scripts/build_stream_fd_reference.py \
      --buffer $GLP_DATA_ROOT/esm8m_1b_stream_d24/act_buffer \
      --out    $GLP_DATA_ROOT/esm8m_1b_stream_d24/fd_ref_store
"""
import argparse
import json
import re
from pathlib import Path

import _bootstrap  # noqa: F401  (puts repo root on sys.path)
import numpy as np

SHARD_RE = re.compile(r"^shard_(\d{8})\.(ready|active|done)$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", required=True, help="a run's act_buffer/ directory")
    ap.add_argument("--out", required=True, help="ActivationStore dir to create")
    ap.add_argument("--only-unseen", action="store_true",
                    help="keep only .ready shards (produced but never trained on)")
    ap.add_argument("--max-acts", type=int, default=0, help="0 = all available")
    args = ap.parse_args()

    buf, out = Path(args.buffer), Path(args.out)
    meta = json.loads((buf / "meta.json").read_text())
    d, dtype = int(meta["d"]), meta["dtype"]

    shards = []
    for p in sorted(buf.iterdir()):
        m = SHARD_RE.match(p.name)
        if not m:
            continue
        if args.only_unseen and m.group(2) != "ready":
            continue
        if (p / "acts.dat").exists():
            shards.append((int(m.group(1)), m.group(2), p))
    if not shards:
        raise SystemExit(f"no usable shards under {buf}")

    np_dtype = np.dtype(dtype)
    itemsize = np_dtype.itemsize * d
    total = sum((s / "acts.dat").stat().st_size // itemsize for _, _, s in shards)
    if args.max_acts:
        total = min(total, args.max_acts)

    out.mkdir(parents=True, exist_ok=True)
    dat = out / "activations.dat"
    # Write the data BEFORE meta.json: a crash then leaves a dir with no meta, which
    # ActivationStore rejects outright, rather than a meta that overstates the row count.
    dst = np.memmap(dat, dtype=np_dtype, mode="w+", shape=(total, d))
    off = 0
    for sid, state, s in shards:
        if off >= total:
            break
        src = np.memmap(s / "acts.dat", dtype=np_dtype, mode="r").reshape(-1, d)
        take = min(len(src), total - off)
        dst[off:off + take] = src[:take]
        off += take
        print(f"  shard {sid:08d} [{state}] +{take:,} -> {off:,}", flush=True)
        del src
    dst.flush()
    del dst

    (out / "meta.json").write_text(json.dumps({"n": int(off), "d": d, "dtype": dtype}))
    print(f"wrote {out} with n={off:,} d={d} dtype={dtype}")


if __name__ == "__main__":
    main()
