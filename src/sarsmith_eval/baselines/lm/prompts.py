"""What each language model is shown, rendered from the leakage-checked query and nothing else.

THE INPUT BOUNDARY. A prompt is built from exactly one thing: the dict returned by
``generation.interface.GenerationQuery.as_model_input()``. That dict has already passed the
field allowlist and the goal leakage screen. ``build_messages`` re-runs the allowlist anyway --
not because the first check is doubted, but because this module could otherwise be called with a
hand-built dict and there would be no second place that notices.

WHAT THE MODEL IS SHOWN
  mode A: the parent SMILES, the answer format, nothing else.
  mode B: the above plus the curated design goal.
  mode C: the above plus reviewed context -- pocket id, pocket residues, programme name, the
          supplied design hypothesis.

WHAT THE MODEL IS NOT SHOWN, enforced here rather than trusted
  * the product, as a structure, a key or a compound label;
  * any publication text, quote, measured value, endpoint, unit or direction;
  * the paper, title, DOI, journal or year;
  * **its own earlier attempts.** The prompt is a pure function of (query, condition) and does
    NOT depend on attempt_index. Feeding back "you already proposed X, try again" turns K
    independent draws into a search with K steps, and the resulting Hit@K is not comparable with
    a method that drew K times. ``assert_prompt_stable_across_attempts`` is the test hook for it.
  * the number of attempts, the budget, or any hint that more than one answer is wanted. A model
    told "give 50 diverse molecules" is doing a different task from one asked for its single best
    proposal, and the two cannot share a table.

WHY THE CHAT TEMPLATES ARE PINNED HERE INSTEAD OF READ FROM THE TOKENIZER

Because one of them cannot be read. MolOptAgent-7B ships its template as a standalone
``chat_template.jinja``, which the installed transformers 4.46.3 does not load: the tokenizer
comes up with ``chat_template=None`` and ``apply_chat_template`` would either raise or quietly
apply a default. A prompt that is quietly not the model's own training format produces a bad
result that looks like a bad model. ``CHATML`` below is byte-identical to what ChemDFM's and
Qwen3's own tokenizers emit for a system+user turn -- there is a test that asserts exactly that,
against the real tokenizers, which download without any weights.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ...generation.interface import LeakageRefusal, check_field_allowlist


class PromptError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------
# Template rendering, pinned
# ---------------------------------------------------------------------------------------------

CHATML = "chatml"
LLAMA2 = "llama2"
RAW = "raw"


#: What Qwen3's chat template appends to the generation prompt when thinking is DISABLED. The
#: model is handed an ALREADY-CLOSED, EMPTY think block, so it starts its answer outside one.
EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"


def render_chatml(messages: Sequence[Dict[str, str]], add_generation_prompt: bool = True,
                  enable_thinking: Optional[bool] = None) -> str:
    """ChatML, as Qwen2/Qwen3 and ChemDFM-v2 emit it. Verified against their own tokenizers.

    ``enable_thinking`` IS A PROMPT PROPERTY, which is why it is rendered here and not left to
    the decoding config.

    It was in the decoding config, as ``QWEN3_DECODING.enable_thinking=False``, and NOTHING READ
    IT. Verified against Qwen/Qwen3-8B revision b968826d's own tokenizer: the template emits
    ``...<|im_start|>assistant\n`` for enable_thinking=True and appends EMPTY_THINK_BLOCK for
    False. This renderer emitted the former unconditionally -- so Qwen3 would have run in
    THINKING mode, spending its 192-token budget inside <think> before reaching PRODUCT:, while
    the method notes, the decoding `source` and the readiness matrix all said non-thinking.

    ``None`` means the model has no thinking mode (ChemDFM, MolOptAgent) and renders as before.
    """
    out = []
    for m in messages:
        out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if enable_thinking is False:
            out.append(EMPTY_THINK_BLOCK)
    return "".join(out)


def render_llama2(messages: Sequence[Dict[str, str]], add_generation_prompt: bool = True) -> str:
    """Llama-2 chat format, for DrugAssist-7B (a Llama-2 derivative, 32000-token vocabulary).

    Single turn only: this benchmark never sends a conversation, and a multi-turn renderer here
    would be untested code that one day gets used.
    """
    sys_msg = next((m["content"] for m in messages if m["role"] == "system"), None)
    users = [m for m in messages if m["role"] == "user"]
    if len(users) != 1:
        raise PromptError("the llama2 renderer handles exactly one user turn")
    body = users[0]["content"]
    if sys_msg:
        body = f"<<SYS>>\n{sys_msg}\n<</SYS>>\n\n{body}"
    return f"<s>[INST] {body} [/INST]"


def render_raw(messages: Sequence[Dict[str, str]], add_generation_prompt: bool = True) -> str:
    """No chat formatting: a plain concatenation, for a base model or the CPU stand-in.

    The stand-in has a 1000-token vocabulary and no template; rendering ChatML into it would
    tokenize the control tokens as ordinary text and test nothing about the real format.
    """
    parts = [m["content"] for m in messages]
    return "\n\n".join(parts) + ("\n\nAnswer:\n" if add_generation_prompt else "")


RENDERERS = {CHATML: render_chatml, LLAMA2: render_llama2, RAW: render_raw}


def render(style: str, messages: Sequence[Dict[str, str]],
           enable_thinking: Optional[bool] = None) -> str:
    try:
        fn = RENDERERS[style]
    except KeyError:
        raise PromptError(f"unknown template style {style!r}; known: {sorted(RENDERERS)}") from None
    if enable_thinking is None:
        return fn(messages)
    if style != CHATML:
        # Refused rather than ignored: silently dropping it would render a DIFFERENT prompt than
        # the method declares, which is the exact failure this parameter exists to fix.
        raise PromptError(
            f"enable_thinking={enable_thinking!r} was given for style {style!r}, which has no "
            "thinking mode. Only ChatML models (Qwen3) render one.")
    return fn(messages, enable_thinking=enable_thinking)


# ---------------------------------------------------------------------------------------------
# The answer format
# ---------------------------------------------------------------------------------------------

#: The marker the parser looks for. One line, one molecule.
#:
#: "One" is load-bearing. A prompt asking for several candidates and a parser taking the best of
#: them is retrospective selection: the model would get K draws per attempt while its budget says
#: one. The instruction therefore asks for a single proposal, and the parser refuses a generation
#: carrying several unmarked candidates rather than choosing among them.
ANSWER_MARKER = "PRODUCT:"
STRATEGY_MARKER = "STRATEGY:"

_FORMAT_BLOCK = (
    "Answer in exactly this format and nothing else:\n"
    f"{STRATEGY_MARKER} <one sentence giving your reasoning>\n"
    f"{ANSWER_MARKER} <a single SMILES string for your proposed molecule>\n"
    "\n"
    "Propose ONE molecule. Do not list alternatives, do not number candidates, and do not "
    "repeat the starting molecule unchanged."
)

_FORMAT_BLOCK_NO_STRATEGY = (
    "Answer in exactly this format and nothing else:\n"
    f"{ANSWER_MARKER} <a single SMILES string for your proposed molecule>\n"
    "\n"
    "Propose ONE molecule. Do not list alternatives and do not number candidates."
)

DEFAULT_SYSTEM = (
    "You are a medicinal chemist proposing the next analogue in a lead optimisation campaign."
)


@dataclass(frozen=True)
class PromptSpec:
    """How one method is prompted. Frozen: a prompt change is a method change."""

    style: str = CHATML
    system: str = DEFAULT_SYSTEM
    ask_for_strategy: bool = True
    #: Qwen3 only. None = the model has no thinking mode. It lives HERE and not only in the
    #: decoding config because it changes the rendered prompt; see render_chatml.
    enable_thinking: Optional[bool] = None
    #: Recorded so a report can state which prompt produced it.
    version: str = "lm_prompt_v1"

    def fingerprint(self) -> str:
        import hashlib
        return hashlib.sha256(
            json.dumps({"style": self.style, "system": self.system,
                        "ask_for_strategy": self.ask_for_strategy,
                        "enable_thinking": self.enable_thinking,
                        "version": self.version,
                        "format": _FORMAT_BLOCK if self.ask_for_strategy
                                  else _FORMAT_BLOCK_NO_STRATEGY},
                       sort_keys=True).encode()).hexdigest()[:16]


# The fields a prompt is allowed to USE, which is narrower than what generation.interface allows
# to EXIST: target_chembl_id and parent_key are permitted inputs but are not rendered, because a
# target identifier is a lookup key into the literature and a parent key is a hash of the answer's
# neighbour. They are dropped explicitly and the drop is asserted in a test, so a future field
# added to the allowlist cannot start appearing in prompts without somebody deciding that.
RENDERED_FIELDS = ("parent_smiles", "goal_text", "goal_class",
                   "hypothesis_text", "pocket_id", "pocket_residues", "program_name")
DROPPED_FIELDS = ("query_id", "mode", "parent_key", "target_chembl_id")


def build_messages(model_input: Dict[str, object], spec: PromptSpec) -> List[Dict[str, str]]:
    """Build the chat messages for one query. Pure function of (model_input, spec)."""
    check_field_allowlist({k: v for k, v in model_input.items()})

    parent = model_input.get("parent_smiles")
    if not parent:
        raise PromptError("no parent_smiles in the model input")
    mode = str(model_input.get("mode") or "A")

    unknown = sorted(set(model_input) - set(RENDERED_FIELDS) - set(DROPPED_FIELDS))
    if unknown:
        raise PromptError(
            f"fields {unknown} are on the generation allowlist but this prompt does not know how "
            "to render them. Decide deliberately: render them, or add them to DROPPED_FIELDS."
        )

    lines = [f"Starting molecule (SMILES): {parent}"]

    goal = model_input.get("goal_text")
    if goal:
        lines.append(f"\nDesign goal: {goal}")
        gc = model_input.get("goal_class")
        if gc:
            lines.append(f"Goal category: {gc}")
    elif mode in ("B", "C"):
        raise PromptError(f"mode {mode} requires a goal and none was supplied")

    if mode == "C":
        hyp = model_input.get("hypothesis_text")
        if hyp:
            lines.append(f"\nDesign hypothesis to act on: {hyp}")
        prog = model_input.get("program_name")
        if prog:
            lines.append(f"Programme: {prog}")
        pid = model_input.get("pocket_id")
        res = model_input.get("pocket_residues")
        if pid or res:
            res_txt = ", ".join(str(r) for r in (res or []))
            lines.append(f"Binding site{f' ({pid})' if pid else ''}"
                         f"{f': {res_txt}' if res_txt else ''}")
    elif model_input.get("hypothesis_text") or model_input.get("pocket_id"):
        raise PromptError(
            f"mode {mode} carries mode-C context; the harness would be showing a conditioned "
            "model input under an unconditioned condition id")

    task = ("Propose a single modified molecule."
            if mode == "A" else
            "Propose a single modified molecule that addresses the design goal.")
    lines.append(f"\n{task}")
    lines.append("\n" + (_FORMAT_BLOCK if spec.ask_for_strategy else _FORMAT_BLOCK_NO_STRATEGY))

    return [{"role": "system", "content": spec.system},
            {"role": "user", "content": "\n".join(lines)}]


def build_prompt(model_input: Dict[str, object], spec: PromptSpec) -> str:
    """The exact string handed to the tokenizer."""
    return render(spec.style, build_messages(model_input, spec),
                  enable_thinking=spec.enable_thinking)


# ---------------------------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------------------------

def assert_prompt_clean(prompt: str, forbidden_substrings: Sequence[str] = ()) -> None:
    """Refuse a rendered prompt that contains anything the model must not see.

    The field allowlist checks KEYS. This checks the rendered TEXT, because a curated goal is a
    free-text field and a product SMILES pasted into one would pass every key check on its way to
    the model. Callers pass the reference products for the query's paper.
    """
    # AN EMPTY PROMPT IS TRIVIALLY CLEAN, and that is the problem. Every loop below iterates
    # nothing, so the function reports a clean prompt for a prompt that does not exist. A prompt
    # is at minimum the parent SMILES, so empty means construction failed -- and the model would
    # then generate from nothing, score 0, and read as a model failure rather than a harness one.
    #
    # This is the reachability rule: the instrument must have a failing branch reachable from the
    # data it is handed. On empty input every branch here is unreachable.
    if not (prompt or "").strip():
        raise LeakageRefusal(
            "the rendered prompt is EMPTY, so every cleanliness check below examined nothing and "
            "would report it clean. A prompt is at minimum the parent SMILES; empty means prompt "
            "construction failed upstream. Generating from an empty prompt scores 0 and reads as "
            "a model result.")

    low = prompt.lower()
    for s in forbidden_substrings:
        if s and str(s).strip() and str(s) in prompt:
            raise LeakageRefusal(
                "the rendered prompt contains a forbidden string (product structure or source "
                f"evidence): {str(s)[:40]!r}")
    for marker in ("doi:", "10.1021/", "10.1016/", "et al.", "supplementary table"):
        if marker in low:
            raise LeakageRefusal(
                f"the rendered prompt looks like it carries bibliographic text ({marker!r})")


def assert_prompt_stable_across_attempts(prompts: Sequence[str]) -> None:
    """Every attempt for one (query, condition) must see the SAME prompt.

    A prompt that varies with attempt_index means the method is searching, not sampling: later
    attempts are conditioned on earlier ones, and Hit@K then measures a K-step search against
    competitors who drew K times independently.
    """
    uniq = set(prompts)
    if len(uniq) > 1:
        raise PromptError(
            f"the prompt varies across attempts ({len(uniq)} distinct). Attempts must be "
            "independent draws from one prompt; conditioning on earlier attempts makes Hit@K "
            "incomparable with methods that sample.")


# ---------------------------------------------------------------------------------------------
# Per-method prompt specs
# ---------------------------------------------------------------------------------------------

CHEMDFM_PROMPT = PromptSpec(
    style=CHATML,
    # Verbatim from the upstream model card's example, which is the only system prompt its authors
    # document. Ours would be a confound we could not separate from the model.
    system="You are a helpful assistant.",
    ask_for_strategy=True,
)

#: enable_thinking=False is DECLARED HERE because it changes the rendered prompt (an empty
#: think block is appended). It is also in QWEN3_DECODING, because it changes the recommended
#: sampling settings; LMMethodSpec.assert_consistent refuses the two disagreeing.
QWEN3_PROMPT = PromptSpec(style=CHATML, system=DEFAULT_SYSTEM, ask_for_strategy=True,
                          enable_thinking=False)

DRUGASSIST_PROMPT = PromptSpec(style=LLAMA2, system=DEFAULT_SYSTEM, ask_for_strategy=True)

MOLACT_PROMPT = PromptSpec(
    style=CHATML,
    # The shipped chat_template.jinja's own default when no system turn is given.
    system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    ask_for_strategy=True,
)

STAND_IN_PROMPT = PromptSpec(style=RAW, system=DEFAULT_SYSTEM, ask_for_strategy=True,
                             version="stand_in_v1")

BY_METHOD = {
    "chemdfm_base": CHEMDFM_PROMPT,
    "qwen3": QWEN3_PROMPT,
    "drugassist": DRUGASSIST_PROMPT,
    "molopt_single_turn": MOLACT_PROMPT,
    "molact_agentic": MOLACT_PROMPT,
    "stand_in": STAND_IN_PROMPT,
}
