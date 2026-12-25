"""Pinned decoding settings, recorded with every run.

Sampling settings are part of a method, not part of the harness. The same checkpoint at
temperature 0.2 and at 1.2 is two different generators with two different validity rates and two
different diversities, so a benchmark number that does not carry its decoding settings is not
reproducible even when the weights are.

THREE RULES, each of which exists because the obvious alternative is a measurement error.

1. **The numbers come from upstream, and their source is recorded.** Every config below cites
   where its values came from -- the model card, the shipped ``generation_config.json``, or an
   explicit decision of ours. "Reasonable defaults" chosen here would make the baselines weaker
   than their authors intended, and a weak baseline flatters whatever it is compared against.

2. **Greedy decoding with a budget above 1 is refused.** With ``do_sample=False`` every one of K
   attempts returns the SAME string: the budget is nominally K and effectively 1, while Hit@K and
   uniqueness are computed against K. That is not a conservative choice, it is a silently wrong
   denominator, so it raises unless a caller states ``allow_degenerate_budget=True`` and accepts
   that the budget is 1.

3. **Settings are frozen per method and fingerprinted.** The fingerprint goes in the run record
   next to the checkpoint id, so a stream generated under changed settings cannot be pooled with
   an earlier one by accident.

WHAT IS DELIBERATELY NOT HERE: any notion of "generate n and keep the best". Candidate selection
is not a decoding parameter, it is a budget violation, and there is nowhere in this module to
express it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple


class DecodingError(RuntimeError):
    pass


@dataclass(frozen=True)
class DecodingConfig:
    """One frozen sampling configuration."""

    #: Where these numbers came from. Required: an unsourced setting is an invented one.
    source: str
    do_sample: bool = True
    temperature: float = 0.9
    top_p: float = 0.9
    top_k: int = 20
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    max_new_tokens: int = 256
    #: Explicit, because several of these repositories ship a generation_config whose eos
    #: disagrees with their own chat template (see checkpoints.CHEMDFM_BASE.notes).
    eos_token_ids: Tuple[int, ...] = ()
    eos_from_tokenizer: bool = True
    stop_strings: Tuple[str, ...] = ()
    #: Qwen3 only: thinking mode changes both the prompt and the recommended sampling.
    enable_thinking: Optional[bool] = None
    #: Refuses a prompt longer than this rather than truncating it. A truncated prompt can lose
    #: the goal or the answer-format instruction, which turns a prompt bug into a method result.
    max_prompt_tokens: int = 3072

    def __post_init__(self) -> None:
        if not self.source:
            raise DecodingError("a decoding config must record where its values came from")
        if self.do_sample and self.temperature <= 0:
            raise DecodingError("sampling with temperature <= 0 is greedy decoding in disguise")
        if self.max_new_tokens < 8:
            raise DecodingError("max_new_tokens below 8 cannot hold a SMILES answer")

    def check_budget(self, k: int, *, allow_degenerate_budget: bool = False) -> None:
        """Refuse a K-attempt budget that cannot produce K distinct draws."""
        if k > 1 and not self.do_sample and not allow_degenerate_budget:
            raise DecodingError(
                f"greedy decoding with k={k}: every attempt returns the same string, so the "
                "effective budget is 1 while Hit@K, uniqueness and diversity would be computed "
                "against K. Sample, or set allow_degenerate_budget=True and report the budget "
                "as 1."
            )

    def to_generate_kwargs(self, eos_token_id: Optional[int] = None) -> Dict[str, Any]:
        """Keyword arguments for ``transformers`` ``generate``.

        ``eos_token_id`` is the tokenizer's, supplied by the backend. When
        ``eos_from_tokenizer`` is set it is used in preference to anything the repository's
        generation_config declares -- which is the ChemDFM fix, applied by construction rather
        than remembered.
        """
        kw: Dict[str, Any] = {
            "do_sample": self.do_sample,
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
        }
        if self.do_sample:
            kw.update(temperature=self.temperature, top_p=self.top_p, top_k=self.top_k)
            if self.min_p:
                kw["min_p"] = self.min_p
        ids = list(self.eos_token_ids)
        if self.eos_from_tokenizer and eos_token_id is not None and eos_token_id not in ids:
            ids.append(eos_token_id)
        if ids:
            kw["eos_token_id"] = ids if len(ids) > 1 else ids[0]
        return kw

    def as_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------
# Per-method configurations. Each cites its source.
# ---------------------------------------------------------------------------------------------

#: Exactly the upstream model card's example, which is the only documented setting the authors
#: give. max_new_tokens is cut from 1024 to 192 because this task asks for one SMILES and a short
#: rationale, and 1024 tokens of a 14B model per attempt x 50 attempts x hundreds of queries is
#: the difference between a feasible A100 run and an infeasible one. That IS a change from
#: upstream and is recorded as one, with the reason, rather than presented as the card's setting.
CHEMDFM_DECODING = DecodingConfig(
    source=(
        "OpenDFM/ChemDFM-v2.0-14B model card, revision b3b1d214 (do_sample, top_k, top_p, "
        "temperature, repetition_penalty verbatim; eos from tokenizer as the card does, NOT from "
        "the shipped generation_config.json which declares <|endoftext|>); max_new_tokens reduced "
        "1024 -> 192 by us, for run cost, recorded as our change"
    ),
    do_sample=True, temperature=0.9, top_p=0.9, top_k=20,
    repetition_penalty=1.05, max_new_tokens=192,
    eos_from_tokenizer=True,
    stop_strings=("<|im_end|>",),
)

#: Qwen3 in NON-thinking mode. Thinking mode would spend the whole token budget inside
#: <think>...</think> before reaching an answer, and the card's own thinking-mode settings differ
#: (0.6/0.95), so the mode is pinned rather than left at the template's default of True.
QWEN3_DECODING = DecodingConfig(
    source=(
        "Qwen/Qwen3-8B model card, revision b968826d, 'Best Practices' for enable_thinking=False "
        "(Temperature=0.7, TopP=0.8, TopK=20, MinP=0). The repository's generation_config.json "
        "carries the THINKING defaults (0.6/0.95) and is deliberately not used. max_new_tokens "
        "set by us."
    ),
    do_sample=True, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0,
    repetition_penalty=1.0, max_new_tokens=192,
    enable_thinking=False,
    eos_from_tokenizer=True,
    stop_strings=("<|im_end|>",),
)

#: DrugAssist ships no documented sampling settings, so ours are an explicit decision rather than
#: an upstream one -- which is exactly why the distinction is recorded in `source`.
DRUGASSIST_DECODING = DecodingConfig(
    source=(
        "blazerye/DrugAssist-7B publishes no recommended decoding settings (model card and "
        "generation_config.json checked, revision 83337f83). These are OUR choice: Llama-2 "
        "community defaults (temperature 0.7, top_p 0.9, top_k 40) with no repetition penalty. "
        "Flagged as a confound: a weak DrugAssist result may be ours and not the model's."
    ),
    do_sample=True, temperature=0.7, top_p=0.9, top_k=40,
    repetition_penalty=1.0, max_new_tokens=192,
    eos_from_tokenizer=True,
    stop_strings=("</s>",),
)

#: MolOptAgent's own generation_config.json, which is complete and internally consistent.
MOLACT_DECODING = DecodingConfig(
    source=(
        "little1d/MolOptAgent-7B generation_config.json, revision 9873d266 (do_sample, "
        "temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05, eos [151645, 151643]). "
        "max_new_tokens set by us."
    ),
    do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
    repetition_penalty=1.05, max_new_tokens=192,
    eos_token_ids=(151645, 151643),
    eos_from_tokenizer=True,
    stop_strings=("<|im_end|>",),
)

#: For the CPU plumbing tests. The values are arbitrary because the model is noise; what matters
#: is that they are pinned and that `source` says so out loud.
STAND_IN_DECODING = DecodingConfig(
    source="ARBITRARY -- stand-in model only, these numbers describe no real method",
    do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
    max_new_tokens=32, max_prompt_tokens=1024,
    eos_from_tokenizer=True,
)

BY_METHOD = {
    "chemdfm_base": CHEMDFM_DECODING,
    "qwen3": QWEN3_DECODING,
    "drugassist": DRUGASSIST_DECODING,
    "molopt_single_turn": MOLACT_DECODING,
    "molact_agentic": MOLACT_DECODING,
    "stand_in": STAND_IN_DECODING,
}
