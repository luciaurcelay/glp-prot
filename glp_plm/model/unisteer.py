"""UniSteer denoiser: classical guided Flow Matching on activations.

Same backbone as CrossFlowDenoiser (glp_plm/model/cross_flow.py): in_proj ->
n_blocks x SwiGLUBlock (multiplicative timestep conditioning) -> LayerNorm ->
out_proj. On top of the plain time embedding, the (tokenized, mask-padded)
annotation sequence is embedded and mean-pooled, then projected into d_model
and ADDED to the timestep embedding — that is the only conditioning pathway.

Classifier-free guidance (CFG) needs an unconditional input: a row of
all-mask tokens (mask id = vocab_size - 1, the same convention as the CrossFM
text branch) makes the pooled embedding the learned mask embedding, i.e. the
"no annotation" condition. During training the trainer randomly replaces
token rows with all-mask rows (cond_dropout), so both the conditional and the
unconditional velocity are learned by one network; at sampling time,
    v_cfg = v_uncond + w * (v_cond - v_uncond).

Interface contract mirrors CrossFlowDenoiser: forward(z_t, t, tokens) ->
velocity, meta_neurons(), num_parameters().
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from glp_plm.config import ModelConfig
from glp_plm.model.swiglu_block import SwiGLUBlock
from glp_plm.model.timestep_embed import TimestepEmbed


class UniSteerDenoiser(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int, context_len: int,
                 cond_dim: int = 64, cond_dropout: float = 0.1):
        super().__init__()
        cfg = cfg.resolve()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.cond_dropout = cond_dropout
        d_in, d_model, d_mlp = cfg.activation_dim, cfg.d_model, cfg.d_mlp

        self.in_proj = nn.Linear(d_in, d_model)
        self.blocks = nn.ModuleList(
            [SwiGLUBlock(d_model, d_mlp) for _ in range(cfg.n_blocks)]
        )
        self.ln = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_in)
        self.time_embed = TimestepEmbed(d_model)

        # Annotation conditioning: token embedding (mask id = vocab_size - 1 is
        # a real row the model learns = the unconditional condition), mean-pooled
        # over the fixed context and projected into d_model to join t_emb.
        self.ann_embed = nn.Embedding(vocab_size, cond_dim)
        self.ann_pos = nn.Embedding(context_len, cond_dim)
        self.cond_proj = nn.Linear(cond_dim, d_model)

    # -- shape helpers: collapse (B,S,d) -> (N,d), remember how to restore -----
    @staticmethod
    def _flatten(z: torch.Tensor):
        if z.ndim == 3:
            b, s, d = z.shape
            return z.reshape(b * s, d), (b, s)
        assert z.ndim == 2, f"expected (N,d) or (B,S,d), got {z.shape}"
        return z, None

    @staticmethod
    def _restore(z: torch.Tensor, shape) -> torch.Tensor:
        if shape is None:
            return z
        b, s = shape
        return z.reshape(b, s, -1)

    def _prep_t(self, t: torch.Tensor, n: int) -> torch.Tensor:
        if t.ndim == 0:
            t = t.expand(n)
        return t.reshape(-1).to(self.in_proj.weight.device)

    def pooled_cond(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, context_len) token ids -> (B, d_model) conditioning vector.

        An all-mask row (ids == vocab_size - 1 everywhere) is the CFG
        unconditional condition. Callers pass tokens=None to get it for a batch.
        """
        if tokens is None:
            tokens = torch.full((1, self.context_len), self.vocab_size - 1,
                                dtype=torch.long, device=self.ann_embed.weight.device)
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        emb = self.ann_embed(tokens.long()) + self.ann_pos(pos)[None, :, :]
        return self.cond_proj(emb.mean(dim=1))          # (B, d_model)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor,
                tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict velocity û for noisy latents z_t at time t in [0,1].

        tokens: (B, context_len) annotation token ids (mask-padded). None (or an
        all-mask row) yields the unconditional velocity for CFG.
        """
        flat, shape = self._flatten(z_t)
        t_emb = self.time_embed(self._prep_t(t, flat.shape[0]))
        t_emb = t_emb + self.pooled_cond(tokens).to(t_emb.dtype)
        x = self.in_proj(flat)
        for block in self.blocks:
            x = block(x, t_emb)
        x = self.out_proj(self.ln(x))
        return self._restore(x, shape)

    @torch.no_grad()
    def meta_neurons(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Per-block down_proj-input tensor -> (N, n_blocks * d_mlp).

        Same GLP "meta-neuron" bank read at probing time; the conditioning
        pathway is included (time_embed + pooled annotation) as in forward.
        """
        flat, _ = self._flatten(z_t)
        t_emb = self.time_embed(self._prep_t(t, flat.shape[0]))
        t_emb = t_emb + self.pooled_cond(None).to(t_emb.dtype)
        x = self.in_proj(flat)
        neurons: List[torch.Tensor] = []
        for block in self.blocks:
            x, mn = block(x, t_emb, return_meta_neuron=True)
            neurons.append(mn)
        return torch.cat(neurons, dim=-1)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
