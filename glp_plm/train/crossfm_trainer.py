"""CrossFM trainer.

Starts as a copy of glp_plm/train/trainer.py (flow-matching MSE, cosine LR w/
warmup, grad clip, atomic checkpoints w/ resume) — CrossFM-specific training
changes land here. `fit` keeps the same signature so callers swap module only.
"""

from __future__ import annotations

import datetime
import math
import os
import time
from pathlib import Path
from typing import Iterable, Optional

import torch

from glp_plm.diffusion import dirichlet_flow, flow_matching

# MMDiTModel.__init__ parameters; everything else in cross_expl is forwarded
# as an MMDiT block kwarg (depth, dim_head, heads, ff_kwargs, ...). load_from_ckpt
# is NOT a model parameter — train_crossflow consumes it to warm-start weights.
_MMDIT_MODEL_KEYS = ("activation_dim", "vocab_size", "context_len", "text_depth",
                     "image_depth", "project_hidden", "load_from_ckpt")


def build_cross_model(cfg) -> "torch.nn.Module":
    """Build the cross-modal exploration model (mmdit.MMDiTModel) from cfg.cross_expl.

    The import is deferred: mmdit pulls in einops / x_transformers, which the
    plain GLP training path doesn't need. dim_modalities / dim_conds arrive as
    YAML lists and are converted to the tuples MMDiT expects. A null
    cross_expl.activation_dim falls back to cfg.model.activation_dim (the size
    of the flattened activation-vector input).
    """
    from glp_plm.model.mmdit import MMDiTModel

    expl = {k: v for k, v in vars(cfg.cross_expl).items()}
    model_kwargs = {k: expl.pop(k) for k in list(expl) if k in _MMDIT_MODEL_KEYS}
    model_kwargs.pop("load_from_ckpt", None)      # consumed by train_crossflow, not the model
    if model_kwargs["activation_dim"] is None:
        model_kwargs["activation_dim"] = cfg.model.activation_dim
    model_kwargs["dim_modalities"] = tuple(expl.pop("dim_modalities"))
    model_kwargs["dim_conds"] = tuple(expl.pop("dim_conds"))
    return MMDiTModel(**model_kwargs, **expl)


def _save_checkpoint_atomic(state: dict, ckpt_path: Path) -> None:
    """Write a checkpoint so a kill mid-save can't corrupt the live one.

    SLURM sends SIGKILL at the wall-clock TimeLimit; if that lands inside a plain
    in-place `torch.save` of a multi-hundred-MB checkpoint, the file is left
    truncated and the *next* resume crashes on `torch.load` — losing the whole run
    (exactly the failure mode a time-capped run like uniref50_500m is exposed to).
    Writing to a sidecar then `os.replace` (atomic rename on the same filesystem)
    means the live checkpoint is only ever swapped as a complete file: a kill during
    the save leaves the previous good checkpoint intact, costing at most `ckpt_every`
    steps, never everything.
    """
    ckpt_path = Path(ckpt_path)
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, ckpt_path)


def lr_multiplier(step: int, total_steps: int, warmup_ratio: float,
                  initial_factor: float, final_factor: float,
                  schedule: str = "cosine") -> float:
    """Multiplier on base lr (matches the GLP reference schedule shape, docs/INTERPLM_MAP.md).

    Warmup is shared: linear from initial_factor -> 1 over warmup_ratio of the run.
    After warmup:
      "cosine"   — decay 1 -> final_factor on a cosine (the GLP reference).
      "constant" — stay at 1 (warmup into a flat lr; final_factor unused).
    """
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return initial_factor + (1.0 - initial_factor) * step / warmup_steps
    if schedule == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_factor + (1.0 - final_factor) * cosine


class ModelEMA:
    """Exponential moving average of model weights (the "shadow" copy).

    Updated after every optimizer step; the shadow is what gets saved as
    "model" in checkpoints and what generation/eval should load — EMA weights
    are measurably better for sampling than the live ones. Non-float state
    (buffers, int tensors) is copied, not averaged.
    """

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                s.copy_(v)

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict) -> None:
        for k, v in sd.items():
            self.shadow[k].copy_(v)


def tokenize_annotations(annotations, context_len: int, mask_token_id: int) -> torch.Tensor:
    """Variable-length concept-id rows -> fixed (B, context_len) long tokens.

    Each row keeps its concept ids up to context_len, padded with mask_token_id
    (the last row of the text head's embedding table — a real token the model can
    learn, BERT-style — so ragged annotation lists batch together). Rows with no
    concepts (empty lists or the dummy "none" strings) come out all-mask.
    mask_token_id must NOT collide with a real concept id: the caller guarantees
    max concept id < mask_token_id. Pre-tokenized (B, S) tensors pass through
    unchanged (asserted <= context_len by the caller).
    """
    if torch.is_tensor(annotations):
        return annotations.long()
    rows = []
    for r in annotations:
        if isinstance(r, str):
            rows.append([])                       # dummy annotation: all-mask row
        else:
            rows.append([int(x) for x in r][:context_len])
    out = torch.full((len(rows), context_len), mask_token_id, dtype=torch.long)
    for i, r in enumerate(rows):
        if r:
            out[i, :len(r)] = torch.tensor(r, dtype=torch.long)
    return out


def fit(
    model: torch.nn.Module,
    activations,                        # (N, activation_dim) tensor/memmap view, OR a
                                        # PairedDataset (glp_plm.data.paired_dataset);
                                        # pass annotations=None in the latter case
    annotations=None,                   # (N, ...) raw annotations (tensor or list of
                                        # concept-id rows; see tokenize_annotations)
    *,
    vocab_size: int = None,             # annotation vocab; default read off the text head
    dirichlet_alpha: float = 1.0,       # concentration of the Dirichlet prior
    t_start: float = 0.0,               # probability-path t ~ U(t_start, t_end); also
    t_end: float = 1.0,                 #   the sampler config keys (train_crossflow wires them)
    time_shift_alpha: float = None,     # RAE shift on the CONTINUOUS path only; null = off
    loss1=None,                         # (img_pred, act_target) -> scalar; default MSE
    loss2=None,                         # (txt_logits, ann_target) -> scalar; default MSE
    lr: float,
    batch_size: int,
    num_epochs: int,
    warmup_ratio: float,
    lr_initial_factor: float,
    lr_final_factor: float,
    lr_schedule: str = "cosine",        # "cosine" (GLP reference) or "constant" (warmup -> flat)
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
    """Train `model` (an MMDiTModel from build_cross_model) on paired
    (activations, annotations). Returns {"history": {...}, "ema": ModelEMA}.

    Two probability paths per step:
      activations  — condOT (flow_matching.py): z_t = (1-t) z0 + t eps in R^d,
                     target eps - z0.
      annotations  — Dirichlet (dirichlet_flow.py): one-hot x0 noised toward a
                     Dirichlet(alpha) prior on the simplex, target g - x0.

    The MMDiT forward consumes the noised activations (`image`) and the noised
    simplex point x_t as `text_tokens` (Dirichlet FM: the network conditions on
    (x_t, t), never on the clean tokens — those only build the target via
    one_hot_simplex/dirichlet_path below), and returns both outputs, which are
    scored by loss1 / loss2. In this mode the text head emits a raw simplex
    velocity (the model skips its log_softmax for float text input).
      loss1 default: MSE(img_pred, velocity target).
      loss2 default: velocity matching on the simplex — MSE between the text
                    head's (mean-centered) output and the Dirichlet transport
                    target g - x0.

    `activations` may be a lazy memmap-backed tensor larger than RAM — batches are
    indexed, moved to device, and cast to float32 ONE AT A TIME. Pass `scaler` to
    standardize per batch (never standardize the whole store: at 25M x 320 that is
    32 GB in float32). No flattening is needed here: store rows are already the
    flattened (activation_dim,) vectors the model takes.

    If `run_logger` (experiments.RunLogger) is given, appends {step, loss, loss1,
    loss2, lr} to the "train" series each step so figures.training_loss can plot it.

    `ckpt_path` enables periodic {model, model_train, ema, optimizer, step,
    total_steps, history} checkpoints every `ckpt_every` steps and, with
    `resume=True`, auto-picks up from the last one (resubmit a timed-out job and
    it continues). "model" holds the EMA shadow weights — what generation/eval
    loads; "model_train" holds the live weights — what a resume continues from.
    Without this a killed run loses everything — a 19.5k-step run died at step
    16k during development, and cluster runs are far longer. Saves are atomic
    (temp + os.replace) so a SIGKILL at the SLURM TimeLimit can't corrupt the
    live checkpoint; an unreadable checkpoint is warned-through as a fresh start
    rather than crashing; and a resume whose total_steps disagrees with the
    checkpoint (i.e. a changed n/epochs, which would desync the LR schedule) is
    refused with a clear error.

    `ema_decay` sets the EMA horizon (~1/(1-decay) steps); the shadow is updated
    every step and restored from the checkpoint on resume.
    """
    torch.manual_seed(seed)
    model = model.to(device).train()
    logger(f"[trainer] true parameter count: {sum(p.numel() for p in model.parameters()):,}")
    if run_logger is not None:
        run_logger.reset_series("train")

    if vocab_size is None:
        if not hasattr(model, "text_final_layer"):
            raise ValueError("model has no text head (text_depth=0); pass vocab_size explicitly")
        vocab_size = model.text_final_layer.linear.out_features

    paired = not torch.is_tensor(activations)      # PairedDataset: one source, both modalities
    if paired and activations.n_concepts >= vocab_size:
        raise ValueError(
            f"{activations.n_concepts:,} concepts don't fit the text head "
            f"(vocab_size={vocab_size:,}): concept ids would collide with the mask "
            f"token (id {vocab_size - 1}). Set cross_expl.vocab_size >= "
            f"{activations.n_concepts + 1:,} in the config.")
    if paired:
        n = len(activations)
    else:
        assert annotations is not None, "pass annotations, or a PairedDataset as `activations`"
        n = activations.shape[0]
        n_ann = annotations.shape[0] if torch.is_tensor(annotations) else len(annotations)
        assert n_ann == n, "activations/annotations length mismatch"
    steps_per_epoch = max(1, n // batch_size)
    total_steps = steps_per_epoch * num_epochs
    logger(f"[trainer] data: {n:,} rows, batch {batch_size}, {steps_per_epoch:,} "
           f"steps/epoch x {num_epochs} epoch(s) = {total_steps:,} total steps "
           f"on {device}")
    shift_desc = f", continuous-only t-shift alpha={time_shift_alpha}" if time_shift_alpha else ""
    logger(f"[trainer] t ~ U({t_start}, {t_end}) per modality, independent draws"
           f"{shift_desc}")
    if not (0.0 <= t_start < t_end <= 1.0):
        raise ValueError(
            f"probability-path t range must lie inside [0, 1] (got t_start={t_start}, "
            f"t_end={t_end}). t > 1 pushes x_t = (1-t) x0 + t g off the simplex — "
            f"x_t gains large NEGATIVE entries, and the annotation loss "
            f"-(x_t * log_softmax).sum() explodes into the millions. Check the "
            f"sampler.t_start/t_end values in the config actually being run.")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss1 = loss1 if loss1 is not None else torch.nn.MSELoss()  # condOT velocity matching
    loss2 = loss2 if loss2 is not None else torch.nn.MSELoss()  # simplex velocity matching
    gen = torch.Generator(device="cpu").manual_seed(seed)

    start_step = 0
    state = None
    if ckpt_path is not None and resume and Path(ckpt_path).exists():
        try:
            state = torch.load(ckpt_path, map_location=device)
        except Exception as e:
            # A pre-atomic-write checkpoint (or any other corruption) shouldn't be a
            # hard crash — warn loudly and start fresh rather than wedge every resume.
            logger(f"[trainer] WARNING: checkpoint {ckpt_path} is unreadable "
                   f"({type(e).__name__}: {e}); starting from scratch.")
            state = None
        if state is not None:
            # Guard against silently resuming into a different LR schedule: total_steps
            # depends on n (activation count) and num_epochs, so a resume under a
            # changed config would recompute lr_multiplier on a different total
            # and desync the schedule from the step counter. Older checkpoints predate
            # this field — skip the check for them (they carry no total_steps).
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
            if run_logger is not None:      # don't duplicate the series we already logged
                run_logger.reset_series("train")
                for r in state.get("history", []):
                    run_logger.log_step("train", r)

    ema = ModelEMA(model, ema_decay)       # shadow starts from the (possibly resumed) weights
    # Our checkpoints store the shadow AS "model"; a dedicated "ema" key (or an old
    # pre-EMA checkpoint, where "model" is live weights) also works as the source.
    ema_src = state.get("ema", state.get("model")) if state is not None else None
    if ema_src is not None:
        ema.load_state_dict(ema_src)
        logger(f"[trainer] EMA shadow restored from checkpoint (decay {ema_decay})")
    else:
        logger(f"[trainer] EMA shadow initialized from current weights (decay {ema_decay})")

    history = {"loss": [], "loss1": [], "loss2": [], "lr": []}
    step = 0
    time_started = time.perf_counter()          # ETA clock: excludes the resume fast-forward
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
            # concept id, so padding never collides with a concept.
            tokens = tokenize_annotations(
                batch_ann, context_len=model.text_pos_embed.num_embeddings,
                mask_token_id=vocab_size - 1).to(device)
            assert tokens.shape[1] <= model.text_pos_embed.num_embeddings, \
                f"annotation sequence {tokens.shape[1]} exceeds context_len"

            # Path 1: condOT for activations — z_t in R^d, target eps - z0.
            # t is drawn independently of the Dirichlet path below; the RAE/SD3
            # time shift (if configured) applies to THIS (continuous) path only.
            t_act = flow_matching.sample_t(z0.shape[0], device=device,
                                           t_start=t_start, t_end=t_end)
            if time_shift_alpha:
                t_act = flow_matching.shift_t(t_act, time_shift_alpha)
            eps = torch.randn_like(z0)
            z_t = flow_matching.interpolate(z0, eps, t_act)
            act_target = flow_matching.velocity_target(z0, eps)

            # Path 2: Dirichlet for annotations — x_t on the simplex, target g - x0.
            # Own independent t draw from the same [t_start, t_end] range, unshifted.
            x0 = dirichlet_flow.one_hot_simplex(tokens, vocab_size)
            x_t, ann_target, t_ann = dirichlet_flow.dirichlet_path(
                x0, alpha=dirichlet_alpha, t_start=t_start, t_end=t_end)

            # Both MMDiT outputs are captured: (B, 1, act_dim) and (B, S, vocab).
            # text_tokens=x_t: Dirichlet FM input is the noised simplex point, not
            # the clean token IDs (the model's linear simplex path is dtype-dispatched).
            img_pred, txt_logits = model(
                text_tokens=x_t,
                image=z_t,
                text_mask=None,
                text_time_cond=t_ann,
                image_time_cond=t_act,
            )
            img_pred = img_pred.squeeze(1)

            l1 = loss1(img_pred, act_target)
            v_in_simplex = txt_logits - txt_logits.mean(dim=-1, keepdim=True)
            l2 = loss2(v_in_simplex, ann_target)
            loss = l1 + 100 * l2

            if step == start_step:  # one-shot decomposition: which factor is huge?
                with torch.no_grad():
                    logger(f"[trainer][diag] step0: tokens [{tokens.min().item()}, "
                           f"{tokens.max().item()}] | x_t [{x_t.min().item():.4f}, "
                           f"{x_t.max().item():.4f}] rowsum {x_t.sum(-1).mean().item():.4f} | "
                           f"txt_logits absmax {txt_logits.abs().max().item():.1f} "
                           f"(last-col {txt_logits[:, :, -1].abs().max().item():.1f}) | "
                           f"ann_target [{ann_target.min().item():.4f}, "
                           f"{ann_target.max().item():.4f}]")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            mult = lr_multiplier(step, total_steps, warmup_ratio,
                                 lr_initial_factor, lr_final_factor, lr_schedule)
            for g in opt.param_groups:
                g["lr"] = lr * mult
            opt.step()
            ema.update(model)

            history["loss"].append(loss.item())
            history["loss1"].append(l1.item())
            history["loss2"].append(l2.item())
            history["lr"].append(lr * mult)
            if run_logger is not None:
                run_logger.log_step("train", {"step": step, "loss": loss.item(),
                                              "loss1": l1.item(), "loss2": l2.item(),
                                              "lr": lr * mult})
            if step % log_every_n_steps == 0:
                done = step - start_step
                elapsed = time.perf_counter() - time_started
                rate = done / elapsed if elapsed > 0 else 0.0
                remaining = (total_steps - step) / rate if rate > 0 else float("inf")

                def fmt(s):     # H:MM:SS; "--:--:--" until the rate is measurable
                    return str(datetime.timedelta(seconds=int(s))) \
                        if math.isfinite(s) else "--:--:--"

                logger(f"[trainer] epoch {epoch} step {step}/{total_steps} "
                       f"eta {fmt(remaining)} ({rate:.2f} it/s, {fmt(elapsed)} elapsed) "
                       f"loss {loss.item():.4f} (act {l1.item():.4f} ann {l2.item():.4f}) "
                       f"lr {lr * mult:.2e}")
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
    wall = datetime.timedelta(seconds=int(time.perf_counter() - time_started))
    last_loss = history["loss"][-1] if history["loss"] else float("nan")  # resume of a completed run
    logger(f"[trainer] training done: {step:,}/{total_steps:,} steps in {wall}, "
           f"final loss {last_loss:.4f}")
    return {"history": history, "ema": ema}
