#!/usr/bin/env python
"""A local chat model, loaded from disk, for the autointerp explainer and simulator.

WHY LOCAL AND NOT AN API. Compute nodes have no network (the login node does), so an API
judge would have to run on the login node, which is not for compute. Weights already on
scratch work inside the job and cost nothing. The deviation to state in the paper: the
three papers we follow use GPT-4o-mini (Luo et al.), GPT-4.1-nano (Banerjee et al.) and
Claude (InterPLM); we use an open model, so absolute describability numbers are not
comparable to theirs. The GLP-vs-SAE comparison is unaffected as long as both arms get
the identical model, prompt and decoding -- which is the whole point of the comparison.

THE RISK THIS FILE CANNOT FIX. A weaker explainer degrades BOTH arms and compresses the
difference between them, so a null result could be a fact about the judge. That is why
`autointerp_explain.py positive-control` exists and should be run first: if the model
cannot describe units whose concept localization is already measured as near-perfect, the
pipeline is unusable and ~20 units are enough to find out.

DETERMINISM. Greedy by default (`temperature=0`), because an explanation that changes
between runs makes every downstream number unreproducible. Sampling is used only where a
paper calls for it -- Banerjee et al. draw m candidate hypotheses at T=0.9 and keep the
one the simulator scores best -- and then the seed is recorded.

OFFLINE. `local_files_only=True` always: a silent reach for the hub would fail inside a
job anyway, and a path typo should raise here rather than look like a download.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Sequence

# Weights already on disk, from the user's own nla_sae project -- nothing is downloaded.
# Override with GLP_LLM_PATH; `MODELS` is a convenience for the two that are complete.
MODELS = {
    "gemma3-27b-it": "/gpfs/scratch/bsc70/bsc070332/nla_sae/models/gemma-3-27b-it",
    "gemma2-2b-it": "/gpfs/scratch/bsc70/bsc070332/nla_sae/models/gemma-2-2b-it",
}
DEFAULT_MODEL = "gemma3-27b-it"


def resolve_model(name_or_path: str | None) -> str:
    p = name_or_path or os.environ.get("GLP_LLM_PATH") or DEFAULT_MODEL
    return MODELS.get(p, p)


@dataclass
class LocalChat:
    """Batched chat generation from a local checkpoint.

    `mock` replaces the model with a function from a message list to a string, so prompt
    assembly and answer parsing are testable without weights, a GPU or a network.
    """

    model_path: str = ""
    device: str = "auto"
    max_new_tokens: int = 256
    mock: Callable[[list[dict]], str] | None = None
    _tok: object = field(default=None, repr=False)
    _model: object = field(default=None, repr=False)

    def load(self) -> "LocalChat":
        if self.mock is not None:
            return self
        import torch
        from transformers import AutoProcessor, AutoTokenizer

        path = resolve_model(self.model_path)
        self.model_path = path
        # Gemma 3 ships as a multimodal checkpoint (Gemma3ForConditionalGeneration), so
        # the text-only auto class does not always map it; try the image-text class
        # first and fall back, rather than hardcoding one architecture.
        last = None
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
            try:
                import transformers

                cls = getattr(transformers, cls_name)
                self._model = cls.from_pretrained(
                    path, dtype=torch.bfloat16, device_map=self.device,
                    local_files_only=True).eval()
                break
            except Exception as e:                      # noqa: BLE001
                last = e
        if self._model is None:
            raise RuntimeError(f"could not load {path}: {last}")
        try:
            self._tok = AutoProcessor.from_pretrained(path, local_files_only=True)
        except Exception:                               # noqa: BLE001
            self._tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return self

    # ---- chat templating -------------------------------------------------------
    def _tokenizer(self):
        return getattr(self._tok, "tokenizer", self._tok)

    def render(self, messages: Sequence[dict]) -> str:
        """Messages -> a prompt string via the checkpoint's own chat template.

        Gemma's template has no separate system turn: it raises on `role: system`. The
        system text is therefore folded into the first user turn when that happens, which
        is what Gemma's own model card prescribes -- and it must be done identically for
        every arm, so it lives here and not in a caller.
        """
        tok = self._tokenizer()
        msgs = [dict(m) for m in messages]
        try:
            return tok.apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)
        except Exception:                               # noqa: BLE001
            folded, carry = [], ""
            for m in msgs:
                if m["role"] == "system":
                    carry += m["content"].rstrip() + "\n\n"
                    continue
                if carry and m["role"] == "user":
                    m = {**m, "content": carry + m["content"]}
                    carry = ""
                folded.append(m)
            if carry:
                folded.append({"role": "user", "content": carry.strip()})
            return tok.apply_chat_template(folded, tokenize=False,
                                           add_generation_prompt=True)

    # ---- generation ------------------------------------------------------------
    def chat(self, batch: Sequence[Sequence[dict]], temperature: float = 0.0,
             seed: int = 0, max_new_tokens: int | None = None) -> list[str]:
        if self.mock is not None:
            return [self.mock(list(m)) for m in batch]
        import torch

        tok = self._tokenizer()
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        prompts = [self.render(m) for m in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left",
                  add_special_tokens=False).to(self._model.device)
        kw = dict(do_sample=False)
        if temperature and temperature > 0:
            torch.manual_seed(seed)
            kw = dict(do_sample=True, temperature=temperature, top_p=0.95)
        with torch.no_grad():
            out = self._model.generate(
                **enc, max_new_tokens=max_new_tokens or self.max_new_tokens,
                pad_token_id=tok.pad_token_id, **kw)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [tok.decode(g, skip_special_tokens=True).strip() for g in gen]
