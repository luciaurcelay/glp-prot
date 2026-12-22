#!/usr/bin/env python
"""Train the UniSteer (classical CFG-guided flow matching) model, conditioned on
continuous protein properties (the "steerfields" run).

Two data modes:

1. STORE (option 1, unchanged): activations come from the memmap store built by
   scripts/extract_activations.py; annotations from --annotations / paired tsv /
   dummy "none" rows (tokenized annotation concept ids, as in train_unisteer.py).

2. STREAM (cluster / 1B-scale activations, `data.store_mode: stream` in the
   config): a producer thread embeds sequences from `data.train_fasta` on the fly
   with ActivationExtractor, computes WHOLE-SEQUENCE properties for each sequence
   (glp_plm/eval/continuous_properties.py convention: BioPython ProteinAnalysis,
   canonical-AA filter), broadcasts each sequence's property row onto its residue
   (token) activation rows, and pushes (activations, property tokens) into a
   bounded queue. The training loop consumes fixed-size batches and DISCARDS them
   — nothing is materialized on disk or in RAM (PLAN §6.1 producer-consumer).

   The properties are scalars at sequence level but the conditioning pathway of
   UniSteerDenoiser is a token-ID sequence (embedding lookup + mean-pool), so
   each property is standardized with a running mean/std and quantized into
   `n_bins` equal-width z-bins (fixed edges in [-z_clip, z_clip]); token id =
   p * n_bins + bin, one token per property, mask-padded to context_len. The
   mask id (vocab_size - 1) remains the CFG unconditional condition, and
   cond_dropout still works (whole row -> all-mask). Requires
   vocab_size >= n_props * n_bins + 1.

   Because unisteer_trainer.fit assumes a static row count (torch.randperm over
   N), the stream mode implements its training loop here, mirroring that
   trainer's semantics (condOT target, CFG dropout, warmup/schedule, grad clip,
   EMA, atomic resumable checkpoints) and reusing its pieces by import. The
   running Scaler and property statistics travel inside every checkpoint so a
   resume — or a later steering/eval run — reproduces the exact quantization.

Stream-specific config lives in a top-level `steering:` YAML section, read here
directly (config.py's schema does not declare it and may not be modified).
"""
import argparse
from collections import deque
from dataclasses import fields
from functools import partial
from pathlib import Path
import gzip
import queue
import random
import threading
import time

import _bootstrap  # noqa: F401
import torch
import yaml

from glp_plm.config import Config, _from_dict, _merge_dicts, _to_raw
from glp_plm.data.activation_store import ActivationStore
from glp_plm.diffusion import flow_matching
from glp_plm.diffusion.scaler import Scaler
from glp_plm.experiments import RunLogger, make_report
from glp_plm.train.crossfm_trainer import (
    ModelEMA, _save_checkpoint_atomic, lr_multiplier,
)
from glp_plm.train.unisteer_trainer import fit
from glp_plm.model.unisteer import UniSteerDenoiser
from glp_plm.utils import (
    get_device, resolve_config_data_dir, resolve_shared_dir, resolve_storage_dir,
    set_seed,
)

# -- conditioning signal: whole-sequence properties (BioPython ProteinAnalysis).
# Same convention as glp_plm/eval/continuous_properties.py: the Kyte-Doolittle /
# EMBOSS scales have no entry for ambiguous/nonstandard codes, so sequences
# containing them are skipped entirely (properties returns None).
CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
CHARGE_PH = 7.0


def properties(seq: str):
    """Las tres propiedades de una secuencia. None si tiene residuos no canónicos."""
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    if not seq or set(seq) - CANONICAL_AA:
        return None  # X, B, Z, U: las escalas no están definidas
    pa = ProteinAnalysis(seq)
    return {
        "gravy": float(pa.gravy()),                                    # hidrofobicidad (Kyte-Doolittle)
        "charge": float(pa.charge_at_pH(CHARGE_PH)) / len(seq),        # carga neta pH 7, POR RESIDUO
        "instability": float(pa.instability_index()),                  # Guruprasad
    }


class RunningStats:
    """Welford running mean/var (per-dim). Used for the stream-mode Scaler and
    for standardizing properties before quantization; state rides in ckpts."""

    def __init__(self, dim: int):
        self.dim = dim
        self.n = 0
        self.mean = torch.zeros(dim)
        self.m2 = torch.zeros(dim)

    def update(self, x: torch.Tensor) -> None:
        x = x.float()
        n_b = x.shape[0]
        if n_b == 0:
            return
        batch_mean = x.mean(dim=0)
        batch_m2 = ((x - batch_mean) ** 2).sum(dim=0)
        delta = batch_mean - self.mean
        self.mean += delta * n_b / (self.n + n_b)
        self.m2 += batch_m2 + delta ** 2 * self.n * n_b / (self.n + n_b)
        self.n += n_b

    @property
    def std(self) -> torch.Tensor:
        return (self.m2 / max(self.n - 1, 1)).clamp_min(1e-12).sqrt()

    def state_dict(self) -> dict:
        return {"dim": self.dim, "n": self.n, "mean": self.mean, "m2": self.m2}

    def load_state_dict(self, sd: dict) -> None:
        self.dim, self.n = int(sd["dim"]), int(sd["n"])
        self.mean, self.m2 = sd["mean"].clone(), sd["m2"].clone()


def quantize_props(props_vec: torch.Tensor, stats: RunningStats,
                   n_bins: int, z_clip: float, context_len: int,
                   mask_id: int) -> torch.Tensor:
    """(n_props,) raw property values -> (context_len,) token ids.

    z-score with the running stats, clip to [-z_clip, z_clip], equal-width bins
    over that range; token id = prop_idx * n_bins + bin. Mask-pad the rest.
    """
    z = ((props_vec - stats.mean) / stats.std).clamp(-z_clip, z_clip)
    edges = torch.linspace(-z_clip, z_clip, n_bins + 1)
    bins = torch.bucketize(z, edges[1:-1].to(z.dtype)).clamp(0, n_bins - 1)
    ids = torch.arange(z.shape[0]) * n_bins + bins
    out = torch.full((context_len,), mask_id, dtype=torch.long)
    out[:z.shape[0]] = ids.long()
    return out


def iter_fasta(path):
    """Stream (name, sequence) pairs from a (possibly gzipped) FASTA, constant RAM."""
    open_fn = gzip.open if str(path).endswith(".gz") else open
    name, chunks = None, []
    with open_fn(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks).upper()
                name, chunks = line[1:], []
            else:
                chunks.append(line)
    if name is not None:
        yield name, "".join(chunks).upper()


def load_config_with_extras(path):
    """load_config, but keeping top-level YAML sections outside the Config schema.

    config.py's dataclass tree rejects unknown keys and its check_supported()
    rejects store_mode: stream — both may not be modified here — so the stream
    mode parses the YAML itself, hands the declared keys to the same _from_dict
    machinery, and returns the leftover sections (e.g. `steering:`) separately.
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base = raw.pop("_base_", None)
    if base:
        raw = _merge_dicts(_to_raw(path.parent / base), raw)
    known = {f.name for f in fields(Config)}
    extras = {k: raw.pop(k) for k in list(raw) if k not in known}
    return _from_dict(Config, raw).resolve(), extras


def build_model(cfg):
    u = cfg.unisteer
    activation_dim = u.activation_dim or cfg.model.activation_dim
    model = UniSteerDenoiser(cfg.model, vocab_size=u.vocab_size,
                             context_len=u.context_len, cond_dim=u.cond_dim,
                             cond_dropout=u.cond_dropout)
    if u.load_from_ckpt:
        # Warm start. Prefer the live training weights ("model_train") so the run
        # continues optimization; fall back to "model" (EMA) or a bare state_dict.
        ck = torch.load(u.load_from_ckpt, map_location="cpu")
        sd = ck.get("model_train", ck.get("model")) if isinstance(ck, dict) else ck
        model.load_state_dict(sd)
        print(f"[train_steerfields] warm start: loaded weights from {u.load_from_ckpt} "
              f"({'model_train' if isinstance(ck, dict) and 'model_train' in ck else 'model'})",
              flush=True)
    return model, activation_dim


# --------------------------------------------------------------------- #
#  Stream mode: producer thread extracts activations + properties on   #
#  the fly; consumer trains and discards.                              #
# --------------------------------------------------------------------- #

def producer_loop(fasta_path, extractor, prop_names, stats, steering, cfg,
                  n_target_rows, q: queue.Queue):
    """Embed producer batches, attach per-residue property tokens, push to q.

    Each item is (acts (L, d) fp16 cpu, tokens (L, context_len) long cpu). A
    None sentinel marks stream end (or carries a producer exception).
    """
    bs = steering["producer_batch_size"]
    ctx = cfg.unisteer.context_len
    mask_id = cfg.unisteer.vocab_size - 1
    n_bins, z_clip = steering["n_bins"], steering["z_clip"]
    n_rows = 0
    n_seqs = n_skipped = 0
    n_long_dropped = n_long_cropped = 0
    batch_seqs, batch_tokrows = [], []
    # Sequences with more residues than the embedder's max_length are over its
    # 1024-token context. drop_above_max_len: true  -> skip them entirely
    # (every trained protein is complete); false -> keep them as sliding-
    # window crops of max_length-1 residues (stride steering.crop_stride),
    # each crop carrying the whole-sequence property.
    max_len = int(getattr(getattr(extractor, "_embedder", None), "max_length",
                          1024))
    drop_above = bool(steering.get("drop_above_max_len", True))
    crop_stride = int(steering.get("crop_stride", max_len // 2))
    try:
        for _name, seq in iter_fasta(fasta_path):
            if n_rows >= n_target_rows:
                break
            props = properties(seq)
            if props is None:
                n_skipped += 1
                continue
            if len(seq) >= max_len:
                if drop_above:
                    n_long_dropped += 1
                    continue
                # windowed crops: cover the whole sequence with max_len-1
                # residue windows at crop_stride, always ending at the tail.
                w = max_len - 1
                starts = list(range(0, len(seq) - w + 1, crop_stride))
                if starts[-1] != len(seq) - w:
                    starts.append(len(seq) - w)
                windows = [seq[i:i + w] for i in starts]
                n_long_cropped += 1
            else:
                windows = [seq]
            n_seqs += 1
            stats.update(torch.tensor([props[p] for p in prop_names]))
            tok = quantize_props(torch.tensor([props[p] for p in prop_names]),
                                 stats, n_bins, z_clip, ctx, mask_id)
            for win in windows:
                # residue rows: L activation rows for this window (cls/eos
                # dropped by the extractor), each conditioned on the SAME
                # sequence property.
                batch_seqs.append(win)
                batch_tokrows.append(tok.expand(len(win), ctx))
            if len(batch_seqs) >= bs:
                n_rows += _extract_and_push(batch_seqs, batch_tokrows, extractor,
                                            cfg, q, n_rows, n_target_rows)
                batch_seqs, batch_tokrows = [], []
        if batch_seqs:
            _extract_and_push(batch_seqs, batch_tokrows, extractor, cfg, q,
                              n_rows, n_target_rows)
        print(f"[producer] done: {n_seqs:,} sequences embedded, "
              f"{n_skipped:,} skipped (non-canonical residues), "
              f"{n_long_dropped:,} dropped and {n_long_cropped:,} windowed "
              f"(>= embedder max_length)", flush=True)
        q.put(None)
    except Exception as e:  # surface producer failures in the consumer
        q.put(("error", e))


def _extract_and_push(batch_seqs, batch_tokrows, extractor, cfg, q,
                      n_rows, n_target_rows):
    acts = extractor.extract_many(batch_seqs, batch_size=len(batch_seqs))
    acts = torch.as_tensor(acts)
    tokens = torch.cat(list(batch_tokrows), dim=0)
    if acts.shape[0] != tokens.shape[0]:
        # The ESM tokenizer truncates sequences at max_length (1024) tokens,
        # so a batch with over-long sequences yields fewer activation rows
        # than residues. The extractor keeps the FIRST rows of each sequence
        # and the token rows are built in the same order, so trimming the
        # longer side preserves row alignment.
        m = min(acts.shape[0], tokens.shape[0])
        acts, tokens = acts[:m], tokens[:m]
    assert acts.shape[0] == tokens.shape[0]
    n_rows += acts.shape[0]
    if n_rows > n_target_rows:  # trim the overshoot of the last chunk
        keep = acts.shape[0] - (n_rows - n_target_rows)
        acts, tokens = acts[:keep], tokens[:keep]
        n_rows = n_target_rows
    q.put((acts.to(getattr(torch, cfg.data.activation_dtype)), tokens))
    return tokens.shape[0]


def fit_stream(model, cfg, steering, fasta_path, device, run_logger, ckpt_dir, args):
    """Streaming training loop (store_mode: stream).

    Semantics mirror glp_plm/train/unisteer_trainer.py: one condOT path, MSE on
    the velocity target, CFG via cond_dropout (whole row -> all-mask), AdamW +
    warmup/schedule via lr_multiplier, grad clip, ModelEMA, atomic resumable
    checkpoints. Differences forced by the stream: batches are sliced from a
    live row buffer (rows may span sequence boundaries — fine, conditioning is
    per-row), the Scaler is a running Welford estimate updated per batch, and
    total_steps comes from the activation budget instead of epochs x rows.
    """
    from glp_plm.data.activation_extractor import ActivationExtractor

    t = cfg.train
    prop_names = list(steering.get("properties", ["gravy", "charge", "instability"]))
    n_bins = int(steering["n_bins"])
    mask_id = cfg.unisteer.vocab_size - 1
    if cfg.unisteer.vocab_size < len(prop_names) * n_bins + 1:
        raise ValueError(f"unisteer.vocab_size={cfg.unisteer.vocab_size} too small for "
                         f"{len(prop_names)} properties x {n_bins} bins + mask")
    if cfg.unisteer.context_len < len(prop_names):
        raise ValueError(f"unisteer.context_len={cfg.unisteer.context_len} < "
                         f"{len(prop_names)} properties")
    if cfg.precision != "fp32":
        raise NotImplementedError(f"precision={cfg.precision!r} not implemented (only 'fp32')")

    n_target_rows = int(steering.get("n_target_rows") or cfg.data.n_train_activations)
    total_steps = int(steering.get("max_steps") or max(1, n_target_rows // t.batch_size))
    print(f"[train_steerfields] STREAM mode: {fasta_path}, target {n_target_rows:,} "
          f"activations, {total_steps:,} steps (batch {t.batch_size}) on {device}; "
          f"conditioning: {prop_names} x {n_bins} bins, CFG cond_dropout="
          f"{cfg.unisteer.cond_dropout}", flush=True)

    scaler_stats = RunningStats(cfg.model.activation_dim)
    prop_stats = RunningStats(len(prop_names))
    ckpt_path = ckpt_dir / "unisteer_ckpt.pt"

    opt = torch.optim.AdamW(model.parameters(), lr=t.lr)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    start_step, history = 0, []
    if ckpt_path.exists() and not args.restart:
        try:
            state = torch.load(ckpt_path, map_location="cpu")
            if state.get("total_steps") not in (None, total_steps):
                raise ValueError(
                    f"checkpoint was written for total_steps={state['total_steps']} but "
                    f"this run computes {total_steps}; use the original config or --restart")
            sd = state.get("model_train")
            if sd is None:
                sd = state["model"]
            model.load_state_dict(sd)
            opt.load_state_dict(state["optimizer"])
            scaler_stats.load_state_dict(state["scaler_stats"])
            prop_stats.load_state_dict(state["property_stats"]["stats"])
            start_step = int(state["step"])
            history = list(state.get("history", []))
            print(f"[train_steerfields] resuming from {ckpt_path} at step "
                  f"{start_step}/{total_steps}", flush=True)
        except ValueError:
            raise
        except Exception as e:
            print(f"[train_steerfields] WARNING: checkpoint unreadable "
                  f"({type(e).__name__}: {e}); starting from scratch", flush=True)
    run_logger.reset_series("train")
    for r in history:
        run_logger.log_step("train", r)

    model = model.to(device).train()
    # EMA clones the weights at construction — build it AFTER the move to
    # device so the shadow params live on the same device as the model.
    ema = ModelEMA(model, t.ema_decay)

    extractor = ActivationExtractor(cfg.data.model_name, layer=cfg.data.layer,
                                    device=device)
    q = queue.Queue(maxsize=int(steering.get("queue_size", 64)))
    prod = threading.Thread(target=producer_loop,
                            args=(fasta_path, extractor, prop_names, prop_stats,
                                  steering, cfg, n_target_rows, q),
                            daemon=True)
    prod.start()

    buf = deque()          # unconsumed (acts, tokens) tail rows
    step, n_consumed = start_step, 0
    t_clock = time.perf_counter()
    logger = partial(print, flush=True)
    while step < total_steps:
        # drain the buffer up to one batch (rows may span sequences)
        while sum(x[0].shape[0] for x in buf) < t.batch_size:
            item = q.get()
            if item is None:
                break
            if isinstance(item, tuple) and item and item[0] == "error":
                raise RuntimeError("producer thread failed") from item[1]
            buf.append(item)
        if not buf:
            break                       # stream exhausted before the step budget
        acts = torch.cat([x[0] for x in buf], dim=0)
        toks = torch.cat([x[1] for x in buf], dim=0)
        buf.clear()
        z0 = acts[:t.batch_size].float()
        tokens = toks[:t.batch_size]
        if acts.shape[0] > t.batch_size:        # keep the tail for the next batch
            buf.append((acts[t.batch_size:], toks[t.batch_size:]))
        scaler_stats.update(z0)                  # running standardizer
        z0 = ((z0 - scaler_stats.mean) / scaler_stats.std).to(device)
        tokens = tokens.to(device)

        if cfg.unisteer.cond_dropout > 0:        # CFG: whole row -> all-mask
            # gen is a CPU generator; draw on CPU and move (torch requires the
            # generator's device to match the tensor's).
            drop = torch.rand(tokens.shape[0], generator=gen).to(device) \
                < cfg.unisteer.cond_dropout
            tokens = tokens.masked_fill(drop[:, None], mask_id)

        # draw on CPU with the seeded generator, then move to device
        tb = flow_matching.sample_t(z0.shape[0], generator=gen,
                                    t_start=cfg.sampler.t_start,
                                    t_end=cfg.sampler.t_end).to(device)
        if cfg.sampler.time_shift_alpha:
            tb = flow_matching.shift_t(tb, cfg.sampler.time_shift_alpha)
        eps = torch.randn(z0.shape, generator=gen).to(device)
        z_t = flow_matching.interpolate(z0, eps, tb)
        target = flow_matching.velocity_target(z0, eps)

        pred = model(z_t, tb, tokens=tokens)
        l = torch.nn.functional.mse_loss(pred, target)

        opt.zero_grad(set_to_none=True)
        l.backward()
        if t.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        mult = lr_multiplier(step, total_steps, t.warmup_ratio,
                             t.lr_initial_factor, t.lr_final_factor, t.lr_schedule)
        for g in opt.param_groups:
            g["lr"] = t.lr * mult
        opt.step()
        ema.update(model)
        n_consumed += z0.shape[0]

        rec = {"step": step, "loss": l.item(), "lr": t.lr * mult}
        history.append(rec)
        run_logger.log_step("train", rec)
        if step % t.log_every_n_steps == 0:
            done = step - start_step
            elapsed = time.perf_counter() - t_clock
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total_steps - step) / rate if rate > 0 else float("inf")
            logger(f"[stream] step {step}/{total_steps} loss {l.item():.4f} "
                   f"lr {t.lr * mult:.2e} rows {n_consumed:,} "
                   f"({rate:.2f} steps/s, ETA {eta / 3600:.1f} h)")
        step += 1
        if t.ckpt_every and step % t.ckpt_every == 0 and step < total_steps:
            _save_checkpoint_atomic({
                "step": step, "total_steps": total_steps,
                "model_train": model.state_dict(), "model": ema.state_dict(),
                "optimizer": opt.state_dict(),
                "ema": ema.state_dict(), "history": history,
                "scaler_stats": scaler_stats.state_dict(),
                "property_stats": {"names": prop_names,
                                   "n_bins": n_bins,
                                   "z_clip": float(steering["z_clip"]),
                                   "stats": prop_stats.state_dict()},
            }, ckpt_path)

    prod.join(timeout=5)
    # materialize the Scaler (glp_plm.diffusion.scaler.Scaler) for downstream use
    scaler = Scaler(mean=scaler_stats.mean.clone(),
                    var=(scaler_stats.std ** 2 - 1e-8).clamp_min(0.0))
    scaler.save(ckpt_dir / "rep_statistics.pt")
    final_path = ckpt_dir / f"unisteer_final_num_epochs_{cfg.train.num_epochs}.pt"
    torch.save({"model": ema.state_dict(),          # EMA — the deliverable
                "model_train": model.state_dict(),
                "num_epochs": cfg.train.num_epochs,
                "property_stats": {"names": prop_names, "n_bins": n_bins,
                                   "z_clip": float(steering["z_clip"]),
                                   "stats": prop_stats.state_dict()}},
               final_path)
    ckpt_path.unlink(missing_ok=True)   # final model supersedes it
    print(f"[train_steerfields] stream done at step {step}/{total_steps}, "
          f"{n_consumed:,} activations consumed; saved {final_path}", flush=True)
    return final_path, sum(p.numel() for p in model.parameters())


def resolve_fasta(cfg):
    if cfg.data.train_fasta == "uniref50":
        return resolve_shared_dir("uniref50", "GLP_DATA_ROOT") / "uniref50.fasta.gz"
    p = Path(cfg.data.train_fasta)
    return p if p.exists() else resolve_config_data_dir(cfg.data.train_fasta)


# --------------------------------------------------------------------- #
#  Store mode (option 1) — identical to train_unisteer.py's handling.  #
# --------------------------------------------------------------------- #

def run_store(cfg, args, device, out, ckpt_dir, run_logger):
    # Keep activations LAZY (fp16, memmap-backed) and standardize per batch — a 25M
    # store is 16 GB and this machine has 16 GB RAM, so nothing here may materialize
    # the full array in float32.
    if args.activations:
        raw = torch.load(args.activations, map_location="cpu")
        print(f"[train_steerfields] activations: {args.activations} "
              f"({raw.shape[0]:,} x {raw.shape[1]}, torch tensor)")
        scaler = Scaler.fit(raw[:min(len(raw), 500_000)].float())
        scaler.save(ckpt_dir / "rep_statistics.pt")
    else:
        # Store precedence: CLI --store-dir > config data.cross_store_dir (paired pool)
        # > data.store_dir (reuse a shared store) > per-run <output_dir>/train_store default.
        if args.store_dir:
            store_dir = Path(args.store_dir)
        elif cfg.data.cross_store_dir:
            # POOL layout: <cross_store_dir>/layer_{2,4,6}/activations.dat. Row i of
            # the annotations aligns with row i of the layer set in data.layer —
            # picking any other layer pairs activations with the wrong labels.
            store_dir = Path(cfg.data.cross_store_dir) / f"layer_{cfg.data.layer}"
            if not store_dir.exists():
                sibs = sorted(p.name for p in Path(cfg.data.cross_store_dir).glob("layer_*"))
                raise FileNotFoundError(
                    f"{store_dir} does not exist (data.layer={cfg.data.layer}); "
                    f"layer_* subdirs present under {cfg.data.cross_store_dir}: "
                    f"{sibs or 'NONE'}")
        elif cfg.data.store_dir:
            store_dir = resolve_config_data_dir(cfg.data.store_dir)
        else:
            store_dir = resolve_storage_dir(out, "train_store", "GLP_DATA_ROOT", symlink=False)
        store = ActivationStore(store_dir, d=cfg.model.activation_dim, dtype=cfg.data.activation_dtype)
        raw = store.load()                      # lazy memmap view, fp16
        print(f"[train_steerfields] activations: {store_dir} ({raw.shape[0]:,} x "
              f"{raw.shape[1]}, {cfg.data.activation_dtype}, layer {cfg.data.layer}, "
              f"lazy memmap)", flush=True)
        try:
            scaler = store.load_scaler()
        except FileNotFoundError:
            scaler = store.fit_scaler()
        scaler.save(ckpt_dir / "rep_statistics.pt")

    if args.annotations:
        annotations = torch.load(args.annotations, map_location="cpu")
        if annotations.shape[0] != raw.shape[0]:
            raise ValueError(f"annotations ({annotations.shape[0]:,} rows) and activations "
                             f"({raw.shape[0]:,} rows) must be row-aligned")
        fit_args = (raw, annotations)
        ann_desc = tuple(annotations.shape)
    elif cfg.data.annotations_tsv:
        # Paired mode: lazy fp16 activations + CSR sparse concept matrix, row-aligned.
        # fit() is called with the dataset alone (annotations=None). If the matrix
        # holds annotation names, metadata_tsv is the vocab that tokenizes them to
        # integer column indices at load (one-time; the dataset only sees ints).
        from glp_plm.data.paired_dataset import ConceptVocab, PairedDataset
        vocab = (ConceptVocab.from_tsv(cfg.data.metadata_tsv)
                 if cfg.data.metadata_tsv else None)
        dataset = PairedDataset(store_dir, cfg.data.annotations_tsv,
                                d=cfg.model.activation_dim, dtype=cfg.data.activation_dtype,
                                vocab=vocab, skip_empty=cfg.data.skip_empty_annotations)
        print(f"[train_steerfields] annotations: {dataset.annotations.tsv_path} "
              f"({len(dataset):,} rows x {dataset.n_concepts:,} concepts, sparse CSR)",
              flush=True)
        if dataset.keep is not None:
            print(f"[train_steerfields] skip_empty_annotations: ignoring "
                  f"{len(dataset.annotations) - len(dataset):,} rows with no concepts "
                  f"({100.0 * (1 - len(dataset) / len(dataset.annotations)):.1f}%); "
                  f"training on {len(dataset):,}", flush=True)
        print(f"[train_steerfields] dataset constructed: {len(dataset):,} paired rows "
              f"(activations row-aligned with annotations)", flush=True)
        fit_args = (dataset, None)
        ann_desc = f"(paired tsv, {dataset.n_concepts:,} concepts)"
    else:
        # Dummy annotations: "none" strings — tokenize_annotations turns these into
        # all-mask rows, i.e. the CFG unconditional condition, until real annotations land.
        annotations = ["none"] * raw.shape[0]
        fit_args = (raw, annotations)
        ann_desc = f'(dummy "none" x {raw.shape[0]:,})'
    print(f"[train_steerfields] training on {raw.shape[0]:,} activations (d={raw.shape[1]}) "
          f"+ annotations {ann_desc} on {device}")

    u = cfg.unisteer
    model, activation_dim = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_steerfields] starting training: {n_params:,} params "
          f"(activation_dim={activation_dim}), batch {cfg.train.batch_size}, "
          f"{cfg.train.num_epochs} epoch(s), device={device}", flush=True)
    result = fit(model, *fit_args, lr=cfg.train.lr, batch_size=cfg.train.batch_size,
                 num_epochs=cfg.train.num_epochs, warmup_ratio=cfg.train.warmup_ratio,
                 lr_initial_factor=cfg.train.lr_initial_factor,
                 lr_final_factor=cfg.train.lr_final_factor, grad_clip=cfg.train.grad_clip,
                 device=device, log_every_n_steps=cfg.train.log_every_n_steps, seed=cfg.seed,
                 run_logger=run_logger, scaler=scaler,
                 ckpt_path=ckpt_dir / 'unisteer_ckpt.pt', ckpt_every=cfg.train.ckpt_every,
                 ema_decay=cfg.train.ema_decay, lr_schedule=cfg.train.lr_schedule,
                 t_start=cfg.sampler.t_start, t_end=cfg.sampler.t_end,
                 time_shift_alpha=cfg.sampler.time_shift_alpha,
                 loss=torch.nn.MSELoss(),
                 resume=not args.restart,
                 logger=partial(print, flush=True))
    final_path = ckpt_dir / f"unisteer_final_num_epochs_{cfg.train.num_epochs}.pt"
    torch.save({"model": result["ema"].state_dict(),          # EMA — the deliverable
                "model_train": model.state_dict(), "num_epochs": cfg.train.num_epochs},
               final_path)
    (ckpt_dir / 'unisteer_ckpt.pt').unlink(missing_ok=True)   # final model supersedes it
    return final_path, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store-dir", help="ActivationStore dir (default: <output_dir>/train_store)")
    ap.add_argument("--activations", help="raw (N,d) .pt fallback instead of a store dir")
    ap.add_argument("--annotations", default=None,
                    help="(N, S) integer token-ID tensor (.pt), aligned row-for-row with activations. "
                         "Omit to train on dummy 'none' annotations (tokenized to all-mask rows).")
    ap.add_argument("--restart", action="store_true", help="ignore any periodic checkpoint")
    args = ap.parse_args()

    cfg, extras = load_config_with_extras(args.config)

    # Explicit CLI data inputs force store mode even if the config says stream.
    if (args.activations or args.annotations or args.store_dir) \
            and cfg.data.store_mode == "stream":
        cfg.data.store_mode = "precache"

    if cfg.data.store_mode == "stream":
        steering = extras.get("steering")
        if not steering:
            raise KeyError("stream mode needs a top-level `steering:` section in the config")
    else:
        cfg.check_supported()
        steering = None

    set_seed(cfg.seed)
    device = get_device(cfg.device)
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    # Redirected to $GLP_RUNS_ROOT on cluster, NOT symlinked back under runs/ (kept
    # off the local tree on purpose — only metrics/figures live there; see
    # resolve_storage_dir's docstring).
    ckpt_dir = resolve_storage_dir(out, "checkpoints", "GLP_RUNS_ROOT", symlink=False)

    run_logger = RunLogger(out)
    run_logger.log_config(cfg)

    if steering is not None:
        model, _ = build_model(cfg)
        fasta_path = resolve_fasta(cfg)
        print(f"[train_steerfields] streaming activations from {fasta_path} "
              f"({cfg.data.model_name}, layer {cfg.data.layer})", flush=True)
        final_path, n_params = fit_stream(model, cfg, steering, fasta_path, device,
                                          run_logger, ckpt_dir, args)
    else:
        final_path, n_params = run_store(cfg, args, device, out, ckpt_dir, run_logger)

    run_logger.log_summary(final_loss=run_logger.load_series("train")[-1]["loss"],
                           n_params=n_params,
                           n_blocks=cfg.model.n_blocks)
    make_report(out)
    print(f"[train_steerfields] saved checkpoint to {final_path} (EMA weights)", flush=True)


if __name__ == "__main__":
    main()
