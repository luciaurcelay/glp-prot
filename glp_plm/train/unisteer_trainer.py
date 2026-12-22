"""UniSteer trainer: classical classifier-free-guided flow matching.

One probability path (condOT on activations, glp_plm/diffusion/flow_matching.py)
and one loss: MSE between the predicted velocity and the condOT target
(eps - z0). Conditioning is the tokenized annotation sequence; for
classifier-free guidance the trainer randomly replaces token rows with
all-mask rows (the learned unconditional condition, cond_dropout) so a single
network learns both v_cond and v_uncond. Checkpoints, EMA, LR schedule, resume
are shared with the CrossFM trainer (imported from crossfm_trainer).
"""

from __future__ import annotations

import datetime
import math
import time
from pathlib import Path

import torch

from glp_plm.diffusion import flow_matching
from glp_plm.train.crossfm_trainer import (
    ModelEMA,
    _save_checkpoint_atomic,
    lr_multiplier,
    tokenize_annotations,
)


def fit(
    model: torch.nn.Module,             # UniSteerDenoiser (glp_plm/model/unisteer.py)
    activations,                        # (N, activation_dim) tensor/memmap view, OR a
                                        # PairedDataset (glp_plm.data.paired_dataset);
                                        # pass annotations=None in the latter case
    annotations=None,                   # (N, ...) raw annotations (tensor or list of
                                        # concept-id rows; see tokenize_annotations)
    *,
    vocab_size: int = None,             # annotation vocab; default read off ann_embed
    cond_dropout: float = None,         # CFG dropout; default read off the model
    t_start: float = 0.0,               # probability-path t ~ U(t_start, t_end)
    t_end: float = 1.0,
    time_shift_alpha: float = None,     # RAE shift on the path; null = off
    loss=None,                          # (pred, velocity target) -> scalar; default MSE
    lr: float,
    batch_size: int,
    num_epochs: int,
    warmup_ratio: float,
    lr_initial_factor: float,
    lr_final_factor: float,
    lr_schedule: str = "cosine",        # "cosine" (GLP reference) or "constant"
    grad_clip: float,
    device: str = "cpu",
    log_every_n_steps: int = 10,
    seed: int = 0,
    logger=print,
    run_logger=None,
    scaler=None,
    ckpt_path=None,
    ckpt_every: int = 2000,
    ema_decay: float = 0.999,
    resume: bool = True,
) -> dict:
    """Train `model` on paired (activations, annotations) with CFG dropout.

    Returns {"history": {...}, "ema": ModelEMA}. `activations` may be a lazy
    memmap-backed tensor larger than RAM — batches are indexed, cast to float32
    and moved to device ONE AT A TIME; pass `scaler` to standardize per batch.

    If `run_logger` (experiments.RunLogger) is given, appends {step, loss, lr}
    to the "train" series each step. Checkpoints are atomic and resumable; see
    crossfm_trainer.fit for the full contract.
    """
    torch.manual_seed(seed)
    model = model.to(device).train()
    logger(f"[trainer] true parameter count: {sum(p.numel() for p in model.parameters()):,}")
    if run_logger is not None:
        run_logger.reset_series("train")

    if vocab_size is None:
        vocab_size = model.ann_embed.num_embeddings
    if cond_dropout is None:
        cond_dropout = model.cond_dropout

    paired = not torch.is_tensor(activations)      # PairedDataset: one source, both modalities
    if paired:
        n = len(activations)
    else:
        assert annotations is not None, "pass annotations, or a PairedDataset as `activations`"
        n = activations.shape[0]
        n_ann = annotations.shape[0] if torch.is_tensor(annotations) else len(annotations)
        assert n_ann == n, "activations/annotations length mismatch"
    if loss is None:
        loss = torch.nn.MSELoss()
    steps_per_epoch = max(1, n // batch_size)
    total_steps = steps_per_epoch * num_epochs
    logger(f"[trainer] data: {n:,} rows, batch {batch_size}, {steps_per_epoch:,} "
           f"steps/epoch x {num_epochs} epoch(s) = {total_steps:,} total steps "
           f"on {device}")
    shift_desc = f", t-shift alpha={time_shift_alpha}" if time_shift_alpha else ""
    logger(f"[trainer] condOT path, t ~ U({t_start}, {t_end}){shift_desc}, "
           f"CFG cond_dropout={cond_dropout}")
    if not (0.0 <= t_start < t_end <= 1.0):
        raise ValueError(
            f"probability-path t range must lie inside [0, 1] (got t_start={t_start}, "
            f"t_end={t_end}). Check the sampler.t_start/t_end values in the config.")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    start_step = 0
    state = None
    if ckpt_path is not None and resume and Path(ckpt_path).exists():
        try:
            state = torch.load(ckpt_path, map_location=device)
        except Exception as e:
            logger(f"[trainer] WARNING: checkpoint {ckpt_path} is unreadable "
                   f"({type(e).__name__}: {e}); starting from scratch.")
            state = None
        if state is not None:
            ckpt_total = state.get("total_steps")
            if ckpt_total is not None and ckpt_total != total_steps:
                raise ValueError(
                    f"checkpoint {ckpt_path} was written for total_steps={ckpt_total} but "
                    f"this run computes total_steps={total_steps} (n={n}, batch={batch_size}, "
                    f"epochs={num_epochs}). Resuming would use a mismatched LR schedule. "
                    f"Use the original config, or pass --restart to train from scratch.")
            model.load_state_dict(state.get("model_train", state["model"]))
            opt.load_state_dict(state["optimizer"])
            start_step = int(state["step"])
            logger(f"[trainer] resuming from {ckpt_path} at step {start_step}/{total_steps}")
            if run_logger is not None:
                run_logger.reset_series("train")
                for r in state.get("history", []):
                    run_logger.log_step("train", r)

    ema = ModelEMA(model, ema_decay)
    ema_src = state.get("ema", state.get("model")) if state is not None else None
    if ema_src is not None:
        ema.load_state_dict(ema_src)
        logger(f"[trainer] EMA shadow restored from checkpoint (decay {ema_decay})")
    else:
        logger(f"[trainer] EMA shadow initialized from current weights (decay {ema_decay})")

    history = {"loss": [], "lr": []}
    step = 0
    t_start_clock = time.perf_counter()    # ETA clock: excludes the resume fast-forward
    for epoch in range(num_epochs):
        perm = torch.randperm(n, generator=gen)
        for b in range(steps_per_epoch):
            if step < start_step:               # fast-forward without recomputing
                step += 1
                continue
            idx = perm[b * batch_size:(b + 1) * batch_size]
            # index -> float32 -> device, one batch at a time (store may exceed RAM)
            if paired:
                z0, batch_ann = activations[idx]
                z0 = z0.float()
            else:
                z0 = activations[idx].float()
                batch_ann = annotations[idx] if torch.is_tensor(annotations) \
                    else [annotations[int(i)] for i in idx]
            if scaler is not None:
                z0 = scaler.standardize(z0)
            z0 = z0.to(device)
            assert z0.ndim == 2, f"expected (B, activation_dim) batches, got {z0.shape}"
            # mask_token_id = vocab_size - 1: one embedding row past every real
            # concept id; an all-mask row is the CFG unconditional condition.
            tokens = tokenize_annotations(
                batch_ann, context_len=model.ann_pos.num_embeddings,
                mask_token_id=vocab_size - 1).to(device)
            assert tokens.shape[1] <= model.ann_pos.num_embeddings, \
                f"annotation sequence {tokens.shape[1]} exceeds context_len"
            if cond_dropout > 0:
                drop = torch.rand(tokens.shape[0], device=device) < cond_dropout
                tokens = tokens.masked_fill(
                    drop[:, None], vocab_size - 1)   # whole row -> all-mask

            # condOT path — z_t = (1-t) z0 + t eps in R^d, target eps - z0.
            t = flow_matching.sample_t(z0.shape[0], device=device,
                                       t_start=t_start, t_end=t_end)
            if time_shift_alpha:
                t = flow_matching.shift_t(t, time_shift_alpha)
            eps = torch.randn_like(z0)
            z_t = flow_matching.interpolate(z0, eps, t)
            target = flow_matching.velocity_target(z0, eps)

            pred = model(z_t, t, tokens=tokens)
            l = loss(pred, target)

            opt.zero_grad(set_to_none=True)
            l.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            mult = lr_multiplier(step, total_steps, warmup_ratio,
                                 lr_initial_factor, lr_final_factor, lr_schedule)
            for g in opt.param_groups:
                g["lr"] = lr * mult
            opt.step()
            ema.update(model)

            history["loss"].append(l.item())
            history["lr"].append(lr * mult)
            if run_logger is not None:
                run_logger.log_step("train", {"step": step, "loss": l.item(),
                                              "lr": lr * mult})
            if step % log_every_n_steps == 0:
                done = step - start_step
                elapsed = time.perf_counter() - t_start_clock
                rate = done / elapsed if elapsed > 0 else 0.0
                remaining = (total_steps - step) / rate if rate > 0 else float("inf")

                def fmt(s):     # H:MM:SS; "--:--:--" until the rate is measurable
                    return str(datetime.timedelta(seconds=int(s))) \
                        if math.isfinite(s) else "--:--:--"

                logger(f"[trainer] epoch {epoch} step {step}/{total_steps} "
                       f"eta {fmt(remaining)} ({rate:.2f} it/s, {fmt(elapsed)} elapsed) "
                       f"loss {l.item():.4f} lr {lr * mult:.2e}")
            step += 1
            if ckpt_path is not None and ckpt_every and step % ckpt_every == 0:
                _save_checkpoint_atomic(
                    {"model": ema.state_dict(),          # EMA — what generation/eval loads
                     "model_train": model.state_dict(),  # live weights — what resume continues
                     "optimizer": opt.state_dict(),
                     "step": step, "total_steps": total_steps,
                     "history": (run_logger.load_series("train") if run_logger else [])},
                    ckpt_path)
                logger(f"[trainer] checkpoint saved: {ckpt_path} (step {step}/{total_steps})")
    wall = datetime.timedelta(seconds=int(time.perf_counter() - t_start_clock))
    last_loss = history["loss"][-1] if history["loss"] else float("nan")  # resume of a completed run
    logger(f"[trainer] training done: {step:,}/{total_steps:,} steps in {wall}, "
           f"final loss {last_loss:.4f}")
    return {"history": history, "ema": ema}
