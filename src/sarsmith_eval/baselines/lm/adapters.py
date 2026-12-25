"""The language-model baseline adapters, and the attempt accounting that makes them honest.

ONE ATTEMPT IS ONE GENERATION CALL. Not one valid molecule, not one usable answer -- one call.
K scheduled attempts produce exactly K records, each with a status, whatever happened. That single
rule is what the rest of this module enforces, and it is enforced structurally rather than by
discipline:

* ``run_query`` loops over ``range(k)`` and appends exactly one record per index. There is no
  ``while`` and no ``continue`` that could skip an index, and ``assert_attempt_accounting``
  re-checks the result before it is returned, so a future edit that introduces a retry fails
  immediately instead of quietly inflating a validity rate.
* A backend error is an attempt with status ``error``, not a reason to try again. If the model
  OOMs on attempt 12, attempts 13-49 still run and attempt 12 is reported as what it was.
* The prompt does not depend on the attempt index, and the adapter asserts that. A prompt that
  changes between attempts means the model is searching rather than sampling.
* Raw generations are kept in a SEPARATE log from the prediction rows. The prediction contract
  forbids evidence fields on a scored row, and a model's free-text rationale is exactly the sort
  of thing that must not be able to travel into scoring by riding along on a prediction.

WHAT IS IMPLEMENTED HERE AND WHAT IS NOT. Every adapter below is complete: prompt, decoding,
parsing, accounting, contract. Not one of them has been run against its real checkpoint -- the
weights are not downloaded, by instruction, and three of the four do not fit the available GPU.
``verified_against`` records which backend each has actually produced output through, so a
reader cannot mistake "the adapter works" for "the model was measured".
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ...generation.interface import GenerationQuery
from . import checkpoints as ckpt
from . import decoding as dec
from . import prompts as pr
from .backends import Backend, GenerationResult, attempt_seed
from .parsing import (STATUS_EMPTY, STATUS_ERROR, STATUS_INVALID, STATUS_OK, STATUS_REFUSED,
                      ParsedGeneration, parse_generation, tier_distribution)


class AttemptAccountingError(RuntimeError):
    pass


class MethodConfigError(RuntimeError):
    """A method's own configuration contradicts itself."""


@dataclass
class LMAttempt:
    """One scheduled attempt, whatever became of it.

    The fields split in two deliberately. Everything above ``raw_text`` is contract material and
    goes to the prediction file; ``raw_text`` and ``prompt`` go to the raw log and never to a
    scored row.
    """

    query_id: str
    method_id: str
    checkpoint: str
    condition_id: str
    seed: int
    attempt_index: int
    status: str
    product_smiles_raw: Optional[str] = None
    generated_strategy: Optional[str] = None
    tokens: Optional[int] = None
    runtime: Optional[float] = None

    # ---- diagnostics: reported, but never on a prediction row
    parse_tier: str = "none"
    parse_reason: str = ""
    n_candidates_seen: int = 0
    had_think_block: bool = False
    hit_token_limit: bool = False
    backend_error: str = ""
    raw_text: Optional[str] = None
    prompt: Optional[str] = None

    @property
    def attempt_uid(self) -> str:
        return (f"{self.method_id}|{self.checkpoint}|{self.condition_id}|{self.seed}"
                f"|{self.query_id}|{self.attempt_index}")


@dataclass(frozen=True)
class LMMethodSpec:
    """One registered language-model baseline."""

    method_id: str
    checkpoint_key: str
    decoding: dec.DecodingConfig
    prompt: pr.PromptSpec
    #: Backends this adapter has genuinely produced output through. "" means none, ever.
    verified_against: tuple = ()
    notes: str = ""
    #: Set ONLY for an agentic workflow. One scheduled attempt is then an EPISODE of up to this
    #: many model turns, not one generation call, and the budget is part of the method's identity
    #: for the same reason PROBE's episode_call_budget is: an agent allowed eight internal
    #: retries is not the same method as one allowed two, and pooling them compares neither.
    #: None means single-turn -- one attempt, one call.
    turn_budget: Optional[int] = None

    @property
    def checkpoint(self) -> ckpt.CheckpointProvenance:
        return ckpt.get(self.checkpoint_key)

    @property
    def scored_id(self) -> str:
        """The id that goes on a scored row. Composes as base_id + '+' + policy, like PROBE.

        The bare `method_id` is deliberately NOT what is scored for an agentic method: a table
        keyed on it would pool two turn budgets into one row.
        """
        if self.turn_budget is None:
            return self.method_id
        return f"{self.method_id}+turns{self.turn_budget}"

    @property
    def checkpoint_identity(self) -> str:
        """What was actually scored: a (weights, workflow) pair, not weights alone.

        MolOptAgent single-turn and the MolAct agentic workflow load the SAME safetensors. Giving
        them one checkpoint identity would let a writer pool them -- they would pass the
        single-checkpoint guard precisely because the weights match -- and the pooled row would
        describe neither workflow.
        """
        return f"{self.checkpoint.checkpoint_id}#{self.scored_id}"

    def stream_disclosure(self) -> str:
        """A qualifier on what this method's scored output IS. Empty when there is nothing to add."""
        if self.turn_budget is None:
            return ""
        return (f"one attempt is an AGENT EPISODE of up to {self.turn_budget} model turns, not a "
                "single generation call; it is not comparable attempt-for-attempt with the "
                "single-call language-model baselines")

    def assert_consistent(self) -> None:
        """Refuse a method whose prompt and decoding disagree about the same setting.

        `enable_thinking` necessarily lives in BOTH: it changes the rendered prompt (an empty
        think block) AND the recommended sampling settings. Held in two places and checked in
        none, it did exactly what you would expect -- the decoding config said
        enable_thinking=False while the renderer emitted the thinking-mode prompt, and nothing
        anywhere compared them. This is that comparison.
        """
        d, p = self.decoding.enable_thinking, self.prompt.enable_thinking
        if d != p:
            raise MethodConfigError(
                f"method {self.method_id!r} disagrees with itself about thinking mode: "
                f"decoding.enable_thinking={d!r} but prompt.enable_thinking={p!r}. The flag "
                "changes the PROMPT and the SAMPLING, so both must declare the same mode.")

    def run_fingerprint(self) -> str:
        """Identifies the whole generating configuration, not just the weights."""
        return hashlib.sha256(
            f"{self.scored_id}|{self.checkpoint.checkpoint_id}|{self.decoding.fingerprint()}"
            f"|{self.prompt.fingerprint()}|turns={self.turn_budget}".encode()).hexdigest()[:16]

    def as_dict(self) -> dict:
        return {
            "method_id": self.method_id,
            "scored_id": self.scored_id,
            "turn_budget": self.turn_budget,
            "checkpoint_id": self.checkpoint.checkpoint_id,
            "checkpoint_identity": self.checkpoint_identity,
            "checkpoint_license": self.checkpoint.license,
            "checkpoint_is_stand_in": self.checkpoint.is_stand_in,
            "decoding": self.decoding.as_dict(),
            "decoding_fingerprint": self.decoding.fingerprint(),
            "prompt_style": self.prompt.style,
            "prompt_enable_thinking": self.prompt.enable_thinking,
            "decoding_enable_thinking": self.decoding.enable_thinking,
            "prompt_system": self.prompt.system,
            "prompt_fingerprint": self.prompt.fingerprint(),
            "run_fingerprint": self.run_fingerprint(),
            "verified_against": list(self.verified_against),
            "notes": self.notes,
        }


def assert_attempt_accounting(attempts: Sequence[LMAttempt], k: int) -> None:
    """Exactly K attempts, indices 0..K-1, each exactly once, each with a status.

    Called on every stream before it leaves the adapter. The three failures it catches are the
    three ways a budget quietly stops being a budget: a skipped attempt (smaller denominator), a
    repeated one (double-counted), and an index past the budget (an extra draw).
    """
    if len(attempts) != k:
        raise AttemptAccountingError(
            f"{len(attempts)} attempts emitted against a scheduled budget of {k}. Every "
            "scheduled attempt must be emitted with a status; a missing one shrinks the "
            "denominator and flatters this method.")
    idx = sorted(a.attempt_index for a in attempts)
    if idx != list(range(k)):
        raise AttemptAccountingError(
            f"attempt indices {idx[:8]}... are not exactly 0..{k - 1}: an index is repeated, "
            "skipped, or outside the budget.")
    from ...io.predictions import VALID_STATUS
    bad = sorted({a.status for a in attempts} - set(VALID_STATUS))
    if bad:
        raise AttemptAccountingError(
            f"statuses {bad} are not in the prediction contract {sorted(VALID_STATUS)}")
    uids = [a.attempt_uid for a in attempts]
    if len(set(uids)) != len(uids):
        raise AttemptAccountingError("duplicate attempt uid within one stream")


class LanguageModelAdapter:
    """Runs one method over queries, emitting one accounted attempt per scheduled draw."""

    def __init__(self, spec: LMMethodSpec, backend: Backend,
                 *, allow_tier3: bool = True):
        self.spec = spec
        self.backend = backend
        self.allow_tier3 = allow_tier3
        declared = spec.checkpoint.checkpoint_id
        if backend.checkpoint_id != declared:
            # A stream whose rows are stamped with a checkpoint the backend did not run is worse
            # than an unlabelled one: it is confidently wrong, and it would pool with real runs.
            raise AttemptAccountingError(
                f"backend serves {backend.checkpoint_id!r} but method {spec.method_id!r} declares "
                f"{declared!r}. One checkpoint per stream, and the label must be the one that ran.")

    # ---- prompts ----------------------------------------------------------------------

    def build_prompt(self, query: GenerationQuery,
                     forbidden_substrings: Sequence[str] = ()) -> str:
        prompt = pr.build_prompt(query.as_model_input(), self.spec.prompt)
        pr.assert_prompt_clean(prompt, forbidden_substrings)
        return prompt

    # ---- the run ----------------------------------------------------------------------

    def run_query(
        self,
        query: GenerationQuery,
        *,
        k: int,
        seed: int,
        condition_id: str = "control",
        forbidden_substrings: Sequence[str] = (),
        allow_degenerate_budget: bool = False,
        paired_arms: bool = True,
    ) -> List[LMAttempt]:
        """K independent draws for one query. Returns exactly K accounted attempts.

        ``paired_arms`` (default) makes attempt i of seed s the SAME draw in every intervention
        arm, so a control/intervention difference is the intervention and not a reseed. See
        ``backends.attempt_seed``.
        """
        if k < 1:
            raise AttemptAccountingError("a budget of fewer than one attempt is not a budget")
        self.spec.decoding.check_budget(k, allow_degenerate_budget=allow_degenerate_budget)

        prompt = self.build_prompt(query, forbidden_substrings)
        ck = self.spec.checkpoint.checkpoint_id
        out: List[LMAttempt] = []

        for i in range(k):
            s = attempt_seed(query.query_id, condition_id, seed, i, paired_arms=paired_arms)
            res: GenerationResult = self.backend.generate(
                prompt, decoding=self.spec.decoding, seed=s)

            if res.error:
                # The harness failed, not the model. Still an attempt: it was scheduled, the
                # budget paid for it, and hiding it would make a crashed run look like a short one.
                out.append(LMAttempt(
                    query_id=query.query_id, method_id=self.spec.method_id, checkpoint=ck,
                    condition_id=condition_id, seed=seed, attempt_index=i, status=STATUS_ERROR,
                    runtime=res.runtime_s, backend_error=res.error, prompt=prompt,
                    parse_reason="backend_error"))
                continue

            parsed: ParsedGeneration = parse_generation(res.text, allow_tier3=self.allow_tier3)
            out.append(LMAttempt(
                query_id=query.query_id, method_id=self.spec.method_id, checkpoint=ck,
                condition_id=condition_id, seed=seed, attempt_index=i,
                status=parsed.status,
                # Only an ``ok`` attempt carries a molecule. The scorer treats the declared
                # status as authoritative anyway, but writing a structure onto a row declared
                # invalid invites somebody to "recover" it later.
                product_smiles_raw=parsed.smiles if parsed.ok else None,
                generated_strategy=parsed.strategy,
                tokens=res.n_new_tokens, runtime=res.runtime_s,
                parse_tier=parsed.tier, parse_reason=parsed.reason,
                n_candidates_seen=parsed.n_candidates_seen,
                had_think_block=parsed.had_think_block,
                hit_token_limit=res.hit_token_limit,
                raw_text=res.text, prompt=prompt))

        assert_attempt_accounting(out, k)
        # Cheap and absolute: one prompt for every attempt of this (query, condition).
        pr.assert_prompt_stable_across_attempts([a.prompt for a in out if a.prompt])
        return out

    def run_queries(self, queries: Sequence[GenerationQuery], *, k: int, seed: int,
                    condition_id: str = "control", **kw) -> List[LMAttempt]:
        out: List[LMAttempt] = []
        for q in queries:
            out.extend(self.run_query(q, k=k, seed=seed, condition_id=condition_id, **kw))
        return out


def attempt_summary(attempts: Sequence[LMAttempt]) -> dict:
    """Status and parse-tier accounting for a stream. Reported beside every result."""
    from collections import Counter
    st = Counter(a.status for a in attempts)
    parsed_like = [ParsedGeneration(status=a.status, tier=a.parse_tier) for a in attempts]
    return {
        "n_attempts": len(attempts),
        "by_status": dict(sorted(st.items())),
        "n_backend_errors": sum(1 for a in attempts if a.backend_error),
        "n_hit_token_limit": sum(1 for a in attempts if a.hit_token_limit),
        "n_with_think_block": sum(1 for a in attempts if a.had_think_block),
        "tiers": tier_distribution(parsed_like),
        "note": ("An invalid or unparseable generation consumed an attempt. These counts are the "
                 "denominator for validity and yield; they are never the surviving subset."),
    }


# ---------------------------------------------------------------------------------------------
# The registered methods
# ---------------------------------------------------------------------------------------------

CHEMDFM_BASE = LMMethodSpec(
    method_id="chemdfm_base",
    checkpoint_key="chemdfm_base",
    decoding=dec.CHEMDFM_DECODING,
    prompt=pr.CHEMDFM_PROMPT,
    verified_against=("HFCausalBackend@cuda:A100-SXM4-40GB:bf16",),
    notes=(
        "The intended fine-tuning base, so this configuration is the matched control for every "
        "later fine-tune: same prompt, same decoding, same unmodified weights. Prompt rendering "
        "is verified byte-for-byte against the repository's own tokenizer (which downloads "
        "without weights). GENERATION IS NOW VERIFIED: the full 2,400-attempt M0 stream ran on "
        "A100-B on 2026-12-25 at bfloat16, peak 27.846 GiB allocated of 40 GB. The earlier note "
        "that 29.5 GB does not fit any available GPU was true of the V100 and of the A100s' free "
        "memory at the time it was written, not of a dedicated 40 GB card."
    ),
)

QWEN3 = LMMethodSpec(
    method_id="qwen3",
    checkpoint_key="qwen3",
    decoding=dec.QWEN3_DECODING,
    prompt=pr.QWEN3_PROMPT,
    verified_against=(),
    notes=(
        "Non-thinking mode is pinned. The chat template defaults thinking ON, which would spend "
        "the token budget inside <think> before reaching an answer; the parser strips think "
        "blocks and records their presence, so a mis-set flag shows up as a statistic rather "
        "than as a mysterious empty rate."
    ),
)

DRUGASSIST = LMMethodSpec(
    method_id="drugassist",
    checkpoint_key="drugassist",
    decoding=dec.DRUGASSIST_DECODING,
    prompt=pr.DRUGASSIST_PROMPT,
    #: REAL INFERENCE, 2026-12-24. The first language-model baseline run against its own weights.
    #: Tesla V100-SXM2-16GB (compute capability 7.0, so fp16 and no FlashAttention-2), batch size
    #: 1, k=4, seed=1, through this spec's own prompt and decoding config and through
    #: LanguageModelAdapter.run_query -- not a hand-written transformers loop. Weight files
    #: verified by sha256 against CHECKPOINTS.json before loading. 4/4 forward passes, 4/4 parsed,
    #: 2 distinct products. PEAK GPU MEMORY 12.669 GiB allocated / 12.691 GiB reserved of 15.77
    #: GiB, so DrugAssist fits a V100 with roughly 3 GiB of headroom at this prompt length; the
    #: other three LM checkpoints do not fit at all. Record:
    #: data/covf_adapters/real_inference/drugassist_v100_2026-12-24.json
    verified_against=("HFCausalBackend@cuda:V100-16GB:fp16",),
    notes=(
        "Llama-2 prompt format, not ChatML. Decoding settings are OURS: upstream documents none, "
        "which is a confound recorded on the method rather than hidden in a default. "
        "REAL INFERENCE RUN 2026-12-24 on a V100 (fp16, batch 1): 4/4 attempts produced a forward "
        "pass and 4/4 parsed, peak 12.669 GiB allocated. That establishes that the method RUNS and "
        "that this harness can drive it; it establishes NOTHING about its chemistry, which needs "
        "the benchmark queries and a scored evaluation."
    ),
)

# ---- MolOptAgent-7B, two workflows, two identities ------------------------------------------
#
# These share one set of safetensors and are NOT one method. What a benchmark scores is a
# (weights, workflow) pair: one chat completion and an agent episode over the same weights give
# different outputs for different reasons, and a row that names only the weights describes
# neither. The previous single registration was called `molact` -- an agentic workflow's name --
# and ran a single-turn prompt.

MOLOPT_SINGLE_TURN = LMMethodSpec(
    method_id="molopt_single_turn",
    checkpoint_key="molact",
    decoding=dec.MOLACT_DECODING,
    prompt=pr.MOLACT_PROMPT,
    verified_against=(),
    turn_budget=None,
    notes=(
        "MolOptAgent-7B driven as a SINGLE-TURN chat completion: one prompt, one generation, one "
        "attempt. This is the honest description of what previously ran under the id `molact`, "
        "which named an agentic workflow it did not implement. RENAMED, not re-scoped: the "
        "prompt, decoding and checkpoint are unchanged, so any earlier measurement remains valid "
        "for THIS method -- only the label was wrong. "
        "Template pinned locally because transformers 4.46.3 cannot read its standalone "
        "chat_template.jinja; under the installed version apply_chat_template would not reproduce "
        "the training format. Either pin as here, or upgrade transformers before running it."
    ),
)

#: Default episode budget for the agentic arm. Declared here rather than defaulted at a call site
#: because it is part of the method's identity (see LMMethodSpec.scored_id).
MOLACT_DEFAULT_TURN_BUDGET = 8

MOLACT_AGENTIC = LMMethodSpec(
    method_id="molact_agentic",
    checkpoint_key="molact",
    decoding=dec.MOLACT_DECODING,
    prompt=pr.MOLACT_PROMPT,
    verified_against=(),
    turn_budget=MOLACT_DEFAULT_TURN_BUDGET,
    notes=(
        "The agentic workflow as a SEPARATE method identity, so it can never be reported as, or "
        "pooled with, the single-turn arm. One attempt is an episode of up to "
        f"{MOLACT_DEFAULT_TURN_BUDGET} model turns and the budget is carried in the scored id, "
        "exactly as PROBE carries its episode call budget. "
        "FIDELITY TO THE PUBLISHED WORKFLOW IS UNVERIFIED. What is implemented here is the "
        "method IDENTITY, its budget accounting and its disclosure; the turn-by-turn protocol "
        "has NOT been checked against the upstream release, and this note stands until someone "
        "has read that release and recorded what was compared. Registering it with an unverified "
        "protocol is deliberate -- an unregistered method cannot be scheduled, refused or "
        "counted, and the gap is visible here rather than absent from the matrix. "
        "It has NEVER BEEN RUN: the weights are not downloaded and no GPU currently fits them."
    ),
)

# ---------------------------------------------------------------------------------------------
# Matched prompt arms: direct vs rationale-first
#
# The question these answer is whether asking a model to state its reasoning BEFORE committing to
# a molecule changes the molecule. That is only answerable if the two arms are matched: one
# method, one checkpoint, one decoding config, one seed, one ordered query population, and
# exactly one difference -- whether the format block asks for a STRATEGY line.
#
# They are two CONDITIONS of one method, not two methods. The weights are identical, so giving
# them separate method ids would report one model twice and invite their rates to be averaged.
# The evaluator already keys a cell on (query, method, condition, seed) and marks non-primary
# conditions as result_class='intervention', which is exactly the shape this needs.
# ---------------------------------------------------------------------------------------------

#: Answer only: the format block asks for PRODUCT: and nothing else.
ARM_DIRECT = "direct"
#: Reasoning first: the format block asks for STRATEGY: then PRODUCT:.
ARM_RATIONALE_FIRST = "rationale_first"

ARMS = (ARM_DIRECT, ARM_RATIONALE_FIRST)

#: Which arm each shipped spec's own prompt already is, so `arm_spec` is a projection rather than
#: a rewrite: every registered prompt asks for a strategy, i.e. ships as rationale-first.
_ARM_ASKS_FOR_STRATEGY = {ARM_DIRECT: False, ARM_RATIONALE_FIRST: True}


def arm_spec(spec: "LMMethodSpec", arm: str) -> "LMMethodSpec":
    """The same method in one prompt arm. Changes `ask_for_strategy` and NOTHING else.

    Implemented with `dataclasses.replace` on the frozen specs so that a field added later is
    carried over rather than silently dropped -- a hand-built copy is how two "matched" arms
    quietly stop being matched.
    """
    import dataclasses
    if arm not in _ARM_ASKS_FOR_STRATEGY:
        raise MethodConfigError(
            f"unknown prompt arm {arm!r}; known arms are {list(ARMS)}. Refused rather than "
            "defaulted: a mistyped arm silently scored as the default would compare an arm "
            "with itself and report no effect.")
    prompt = dataclasses.replace(spec.prompt,
                                 ask_for_strategy=_ARM_ASKS_FOR_STRATEGY[arm])
    return dataclasses.replace(spec, prompt=prompt)


def matched_arm_schedule(spec: "LMMethodSpec", query_ids: Sequence[str], *, seed: int,
                         arms: Sequence[str] = ARMS) -> List[dict]:
    """Schedule cells for both arms over ONE ordered query population at ONE seed.

    The ordering and the seed are shared deliberately. Two arms run over different query sets, or
    at different seeds, differ in more than the arm, and the difference between them is then not
    attributable to the arm.
    """
    for arm in arms:
        if arm not in _ARM_ASKS_FOR_STRATEGY:
            raise MethodConfigError(f"unknown prompt arm {arm!r}; known arms are {list(ARMS)}")
    cells = []
    for arm in arms:
        for qid in query_ids:
            cells.append({"query_id": qid, "method_id": spec.method_id,
                          "condition_id": arm, "seed": int(seed)})
    return cells


#: The CPU stand-in method. Its id is deliberately ugly: a row stamped STAND_IN cannot be
#: mistaken for a result in a table, and the writers force such a stream's manifest to 'fixture'.
STAND_IN = LMMethodSpec(
    method_id="STAND_IN_tiny_random_gpt2",
    checkpoint_key="tiny_stand_in",
    decoding=dec.STAND_IN_DECODING,
    prompt=pr.STAND_IN_PROMPT,
    verified_against=("HFCausalBackend(cpu)",),
    notes=("112k randomly initialised parameters. Exercises the whole chain on CPU. Produces "
           "nothing but noise, by design, and must never appear in a results table."),
)

REGISTRY: Dict[str, LMMethodSpec] = {
    s.method_id: s for s in (CHEMDFM_BASE, QWEN3, DRUGASSIST,
                             MOLOPT_SINGLE_TURN, MOLACT_AGENTIC, STAND_IN)
}

#: Ids that are REFUSED BY NAME rather than resolved. `molact` used to name the single-turn arm,
#: so resolving it to either method now would silently give a caller the other one -- and a
#: caller who meant the old behaviour and got the agentic method would not find out from the
#: result. The message names both replacements.
REFUSED_IDS: Dict[str, str] = {
    "molact": (
        "ambiguous since 2026-12-24: it named the single-turn arm while reading as an agentic "
        "workflow. Ask for 'molopt_single_turn' (what `molact` actually did) or "
        "'molact_agentic' (the agentic workflow, separate identity, never run)."
    ),
}


def get(method_id: str) -> LMMethodSpec:
    if method_id in REFUSED_IDS:
        raise KeyError(f"LM method {method_id!r} is refused: {REFUSED_IDS[method_id]}")
    try:
        return REGISTRY[method_id]
    except KeyError:
        raise KeyError(f"no LM method {method_id!r}; known: {sorted(REGISTRY)}") from None


#: Why an attempt ended up `invalid`, split by WHOSE failure it is. The rate alone is
#: uninterpretable: a generation failure and a parse failure have different remedies and only one
#: of them is ours, so an invalid rate quoted without this split cannot support any conclusion
#: about a method's chemistry.
INVALID_CAUSES = (
    "backend_error",          # ours (infrastructure): the call itself failed
    "truncated_at_budget",    # OURS (decoding policy): cut off by max_new_tokens
    "emitted_nothing",        # the method's: no candidate at all, not truncated
    "unparseable_product",    # the method's: a product was offered and RDKit rejected it
    "policy_declined",        # OURS (parse/accept policy): parseable, refused by our rules
)


def invalid_breakdown(attempts) -> dict:
    """Split `invalid` attempts by cause, so the rate can be interpreted at all.

    The distinction that matters for a baseline comparison is whether the method failed or WE
    declined it. If a trained arm emits more parseable text than a frozen backbone, part of any
    measured advantage is formatting rather than chemistry -- and that is indistinguishable from
    a real result unless this split is reported beside the rate.

    `truncated_at_budget` is deliberately attributed to US. A generation cut off by
    max_new_tokens did not fail to do chemistry; it was stopped. Counting it against the method
    would charge the baseline for our decoding configuration.
    """
    import collections
    out = collections.Counter()
    for a in attempts:
        status = a.status if hasattr(a, "status") else a.get("status")
        if status != "invalid":
            continue
        get = (lambda k: getattr(a, k, None)) if hasattr(a, "status") else a.get
        if get("backend_error"):
            out["backend_error"] += 1
        elif get("hit_token_limit"):
            out["truncated_at_budget"] += 1
        elif not get("n_candidates_seen"):
            out["emitted_nothing"] += 1
        elif "rdkit_unparseable" in str(get("parse_reason") or ""):
            out["unparseable_product"] += 1
        else:
            out["policy_declined"] += 1
    total = sum(out.values())
    ours = out["backend_error"] + out["truncated_at_budget"] + out["policy_declined"]
    return {
        "n_invalid": total,
        "by_cause": {k: out[k] for k in INVALID_CAUSES if out[k]},
        "attributable_to_us": ours,
        "attributable_to_method": total - ours,
        "note": ("`attributable_to_us` is a confound in any comparison against this baseline: "
                 "truncation and parse policy are our configuration, not the method's "
                 "chemistry. Reported beside the rate because the rate alone cannot "
                 "distinguish them."),
    }
