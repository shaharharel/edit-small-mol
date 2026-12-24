"""Generation backends: the only place a model is actually run.

Everything above this file -- prompts, parsing, attempt accounting, the prediction contract -- is
exercised on CPU with a 112k-parameter stand-in long before any real weights exist. That is the
point of the split: when a 30 GB checkpoint finally lands, the only untested code is the forty
lines in ``HFCausalBackend`` that load it, and the chain it feeds has already been verified end to
end against the evaluation CLI.

WHAT A BACKEND GUARANTEES

* One call, one generation. There is no ``num_return_sequences`` and no beam search anywhere in
  this module, because either would hand a single attempt several candidates and the caller would
  then have to choose -- which is the budget violation the whole design exists to prevent.
* The seed is per attempt and derived from the full tuple. ``torch.manual_seed`` is set
  immediately before each ``generate`` call, so attempt 7 of seed 2 reproduces on its own rather
  than only as part of a replayed sequence.
* A prompt longer than the configured limit is REFUSED, not truncated. Truncation silently drops
  the end of the prompt, which is where the answer-format instruction and often the design goal
  live, and the resulting format failures would be charged to the model.
* Failure is returned, not raised. A backend that raises mid-stream loses the attempts that had
  already succeeded and the record of the one that failed; both must survive.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence

from .decoding import DecodingConfig


@dataclass
class GenerationResult:
    """One generation. ``text`` is None only when the call itself failed."""

    text: Optional[str]
    n_prompt_tokens: int = 0
    n_new_tokens: int = 0
    runtime_s: float = 0.0
    hit_token_limit: bool = False
    error: str = ""           # non-empty means the backend failed, not the model


class Backend(Protocol):
    checkpoint_id: str
    is_stand_in: bool

    def generate(self, prompt: str, *, decoding: DecodingConfig, seed: int) -> GenerationResult:
        ...


def attempt_seed(query_id: str, condition_id: str, seed: int, attempt_index: int,
                 *, paired_arms: bool = True) -> int:
    """A reproducible 32-bit seed for one attempt.

    Derived from the whole tuple rather than from a single advancing generator: two seeds must
    not share a stream, or the three replicate runs are correlated and their spread understates
    the real variance.

    ``condition_id`` IS DELIBERATELY EXCLUDED when ``paired_arms`` is set, which is the default.
    The intervention conditions are matched arms over the same queries: control and h_a differ in
    the intervention and in nothing else. Mixing the condition into the hash reseeded every arm,
    so an observed control-minus-intervention difference was the sum of the intervention and a
    fresh set of draws, and the intervention was not identified. With the condition excluded,
    attempt 7 of seed 2 is the SAME draw in every arm and the arms differ only in their prompt.

    Attempts within an arm stay independent, replicate seeds stay independent, and queries stay
    independent, because all three remain in the hash. ``LMAttempt.attempt_uid`` still carries
    ``condition_id`` and the checkpoint, so the duplicate-attempt and mixed-checkpoint guards are
    untouched: this changes which NOISE an attempt draws, never which attempt it is.

    ``paired_arms=False`` restores the independent-arm behaviour, for a design where the arms are
    genuinely meant to be independent samples rather than a matched comparison.
    """
    key = (f"{query_id}|{seed}|{attempt_index}" if paired_arms
           else f"{query_id}|{condition_id}|{seed}|{attempt_index}")
    h = hashlib.sha256(key.encode()).hexdigest()
    return int(h[:8], 16)


class ScriptedBackend:
    """Returns pre-written strings. No model, no torch, no network.

    This is how the parser, the attempt accounting and the prediction contract are tested against
    outputs that a real run produces rarely -- a refusal, a truncated think block, six candidates
    in one breath. Waiting for an A100 to observe those would be waiting for a rare event.
    """

    is_stand_in = True

    def __init__(self, outputs: Sequence[Optional[str]], checkpoint_id: str = "scripted@0"):
        self.checkpoint_id = checkpoint_id
        self._outputs = list(outputs)
        self.calls: List[dict] = []

    def generate(self, prompt: str, *, decoding: DecodingConfig, seed: int) -> GenerationResult:
        i = len(self.calls)
        self.calls.append({"prompt": prompt, "seed": seed, "index": i})
        if i >= len(self._outputs):
            return GenerationResult(text=None, error="scripted backend exhausted")
        out = self._outputs[i]
        return GenerationResult(text=out, n_prompt_tokens=len(prompt.split()),
                                n_new_tokens=len((out or "").split()), runtime_s=0.0)


class HFCausalBackend:
    """A transformers causal LM. CPU by default; the same code path on a GPU.

    Loading is lazy so that constructing an adapter -- and therefore building and checking every
    prompt -- costs nothing and needs no weights. A great deal can be verified before the model
    is ever materialised, and this is what makes that possible.
    """

    def __init__(
        self,
        model_id: str,
        *,
        revision: Optional[str] = None,
        checkpoint_id: Optional[str] = None,
        device: str = "cpu",
        dtype: Optional[str] = None,
        is_stand_in: bool = False,
        local_files_only: bool = False,
    ):
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self.is_stand_in = is_stand_in
        self.local_files_only = local_files_only
        self.checkpoint_id = checkpoint_id or (
            f"{model_id}@{revision[:12]}" if revision else model_id)
        self._tok = None
        self._model = None

    # ---- lazy loading ------------------------------------------------------------------

    @property
    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(
                self.model_id, revision=self.revision,
                local_files_only=self.local_files_only)
            if self._tok.pad_token_id is None:
                self._tok.pad_token = self._tok.eos_token
        return self._tok

    @property
    def model(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM
            kw = {}
            if self.dtype:
                # No bfloat16 on Volta (compute capability 7.0): it is emulated and slow, and on
                # some kernels silently wrong. Any V100 work is fp16 or fp32.
                kw["torch_dtype"] = getattr(torch, self.dtype)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, revision=self.revision,
                local_files_only=self.local_files_only, **kw)
            self._model.to(self.device)
            self._model.eval()
        return self._model

    # ---- generation --------------------------------------------------------------------

    def generate(self, prompt: str, *, decoding: DecodingConfig, seed: int) -> GenerationResult:
        import torch
        t0 = time.time()
        try:
            tok = self.tokenizer
            enc = tok(prompt, return_tensors="pt")
            n_prompt = int(enc["input_ids"].shape[1])
            if n_prompt > decoding.max_prompt_tokens:
                return GenerationResult(
                    text=None, n_prompt_tokens=n_prompt, runtime_s=time.time() - t0,
                    error=(f"prompt is {n_prompt} tokens, over the pinned limit of "
                           f"{decoding.max_prompt_tokens}. Refusing to truncate: the end of the "
                           "prompt carries the answer format and the design goal, and losing it "
                           "would be charged to the model as a format failure."))
            enc = {k: v.to(self.device) for k, v in enc.items()}
            kw = decoding.to_generate_kwargs(eos_token_id=tok.eos_token_id)
            kw["pad_token_id"] = tok.pad_token_id
            torch.manual_seed(seed)
            with torch.no_grad():
                out = self.model.generate(**enc, **kw)
            new_ids = out[0][n_prompt:]
            text = tok.decode(new_ids, skip_special_tokens=True)
            return GenerationResult(
                text=text, n_prompt_tokens=n_prompt, n_new_tokens=int(new_ids.shape[0]),
                runtime_s=round(time.time() - t0, 3),
                hit_token_limit=int(new_ids.shape[0]) >= decoding.max_new_tokens,
            )
        except Exception as exc:                       # returned, never raised: see module docstring
            return GenerationResult(text=None, runtime_s=round(time.time() - t0, 3),
                                    error=f"{type(exc).__name__}: {exc}")
