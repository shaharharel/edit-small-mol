"""Chat backends and the tool channel for the PROBE agent.

WHY THIS IS A SEPARATE MODULE FROM THE LANGUAGE-MODEL BACKENDS. ``lm/backends.py`` serves a
one-shot contract -- one prompt in, one completion out -- which is exactly right for the
single-call baselines and exactly wrong for an agent. PROBE holds a CONVERSATION: it may call a
tool, read the result, and answer on a later turn. Forcing that through the one-shot protocol
would mean either hiding the extra calls (so the budget stops being a budget) or pretending each
turn is a separate attempt (so an agent's Hit@K is measured over K times as many model calls as
every competitor's).

THE SUBSTITUTION PRINCIPLE THIS MODULE EXISTS TO ENFORCE. ``StubChatBackend`` and
``OpenAICompatBackend`` implement one interface. Moving from the stub to a served model is a
CONFIGURATION change -- construct a different backend -- and never an edit to the loop. A loop
that has only ever run against a stub, and that would need rewriting to meet a real model, has
not been tested; it has been rehearsed.

WHAT RUNNING THIS PROVES. Nothing about PROBE's chemistry. The stub answers whatever it was
scripted to answer. It tests the LOOP: budget enforcement, attempt accounting, the tool channel,
and the handling of a backend that errors or never answers. PROBE has never been run against
real weights and ``ProbeAdapter.verified_against`` stays empty until it has.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

#: Marks a checkpoint id produced by the stub, so a stubbed row cannot be read as a result. The
#: writers force a manifest to 'fixture' on a stand-in stream; this is the same idea one level up.
STUB_MARK = "STUB"


class BackendError(RuntimeError):
    """The backend failed. Becomes an accounted `error` attempt, never a lost one."""


class StubExhausted(BackendError):
    """The stub ran out of scripted replies.

    Raised rather than repeating the last reply. A stub that silently repeated would make a loop
    calling more often than it should look identical to a correct one -- the exact defect these
    tests exist to catch.
    """


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResponse:
    """One assistant turn: text, tool calls, or both."""

    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tokens: Optional[int] = None
    raw: Optional[dict] = None


class ChatBackend(Protocol):
    """What the episode loop may assume. Both backends below satisfy it."""

    served_model: str
    checkpoint_id: str
    is_stand_in: bool

    def chat(self, messages: Sequence[dict], *, max_tokens: int, temperature: float,
             seed: int, tools: Optional[Sequence[dict]] = None) -> ChatResponse:
        ...


# =================================================================================================
# The tool channel
#
# DELIBERATELY TINY. Every tool an agent is given is a capability its competitors do not have, so
# each one has to be justified against the thing being measured. `validate_smiles` is defensible:
# it is a local RDKit parse, it tells the agent only what it could have worked out itself, and
# every other method in this benchmark is likewise free to emit a valid structure.
#
# WHAT IS DELIBERATELY ABSENT: anything that reads the corpus. A lookup over the literature, a
# similarity search against reference products, a retrieval tool -- any of those would let PROBE
# recover the held-out answer by searching for it, and the benchmark would then measure the index
# rather than the agent. There is a test asserting no such tool exists.
# =================================================================================================

def _validate_smiles(args: Dict[str, Any]) -> str:
    """Parse a SMILES locally and say whether it is a usable structure.

    Reads NOTHING but the string it is given. It never consults the reference data, the corpus or
    any product set; it is an RDKit round-trip and no more.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    smi = str(args.get("smiles") or "")
    if not smi:
        return "No SMILES supplied."
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return f"{smi!r} is NOT a valid SMILES: RDKit could not parse it."
    return (f"{smi!r} is a valid SMILES with {m.GetNumHeavyAtoms()} heavy atoms "
            f"(canonical: {Chem.MolToSmiles(m)}).")


def _heavy_atom_count(args: Dict[str, Any]) -> str:
    """Count heavy atoms in a SMILES. Local only; never consults reference data."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(str(args.get("smiles") or ""))
    return "unparseable" if m is None else str(m.GetNumHeavyAtoms())


TOOLS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "validate_smiles": _validate_smiles,
    "heavy_atom_count": _heavy_atom_count,
}

#: The OpenAI-style declaration handed to a served model.
TOOL_SCHEMAS: List[dict] = [
    {"type": "function", "function": {
        "name": "validate_smiles",
        "description": "Check whether a SMILES string parses as a valid molecule.",
        "parameters": {"type": "object",
                       "properties": {"smiles": {"type": "string"}},
                       "required": ["smiles"]}}},
    {"type": "function", "function": {
        "name": "heavy_atom_count",
        "description": "Count the heavy atoms in a SMILES string.",
        "parameters": {"type": "object",
                       "properties": {"smiles": {"type": "string"}},
                       "required": ["smiles"]}}},
]


def run_tool(call: ToolCall) -> str:
    """Run one tool. An unknown name is REPORTED TO THE MODEL, not raised.

    A model inventing a tool is ordinary agent behaviour; crashing the episode would charge the
    harness's strictness to the method as a lost attempt. Telling the model it asked for
    something that does not exist is both truthful and the thing most likely to let it recover.
    """
    fn = TOOLS.get(call.name)
    if fn is None:
        return (f"unknown tool {call.name!r}. Available tools: {sorted(TOOLS)}. "
                "Answer directly if no tool applies.")
    try:
        return fn(dict(call.arguments or {}))
    except Exception as exc:                                            # noqa: BLE001
        return f"tool {call.name!r} failed: {type(exc).__name__}: {exc}"


# =================================================================================================
# Backends
# =================================================================================================

class StubChatBackend:
    """A scripted stand-in. Replies in order; raises when it runs out."""

    is_stand_in = True

    def __init__(self, responses: Sequence[ChatResponse], *, served_model: str = "stub-model",
                 raise_exc: Optional[BaseException] = None):
        self._responses = list(responses)
        self._i = 0
        self.served_model = served_model
        self.checkpoint_id = f"{STUB_MARK}:scripted/served:{served_model}"
        self._raise = raise_exc
        #: Every call it received, so a test can assert how often the loop called and with what.
        self.calls: List[dict] = []

    def chat(self, messages: Sequence[dict], *, max_tokens: int, temperature: float,
             seed: int, tools: Optional[Sequence[dict]] = None) -> ChatResponse:
        self.calls.append({"messages": [dict(m) for m in messages], "max_tokens": max_tokens,
                           "temperature": temperature, "seed": seed,
                           "tools": list(tools or [])})
        if self._raise is not None:
            raise BackendError(str(self._raise))
        if self._i >= len(self._responses):
            raise StubExhausted(
                f"the stub was scripted with {len(self._responses)} replies and the loop asked "
                f"for {self._i + 1}. Repeating the last reply would hide a loop that calls more "
                "often than its budget allows.")
        r = self._responses[self._i]
        self._i += 1
        return r


class OpenAICompatBackend:
    """A served OpenAI-compatible /v1/chat/completions endpoint (intended: Qwen3-8B).

    NEVER RUN. No endpoint has been served: the intended model is 16.38 GB against the V100's
    15.77 GiB usable, and both A100s are committed to the cofolding campaign. This class is the
    CONFIGURATION that makes the real path a construction argument rather than a rewrite, and
    until it has answered a real request it is untested code.

    Deliberately uses only the standard library, so configuring it adds no dependency.
    """

    is_stand_in = False

    def __init__(self, endpoint: str, served_model: str, *, timeout: float = 120.0,
                 api_key: str = "not-needed-for-a-local-server"):
        self.endpoint = endpoint.rstrip("/")
        self.served_model = served_model
        self.timeout = float(timeout)
        self.api_key = api_key
        self.checkpoint_id = f"PROBE/served:{served_model}@{self.endpoint}"

    def chat(self, messages: Sequence[dict], *, max_tokens: int, temperature: float,
             seed: int, tools: Optional[Sequence[dict]] = None) -> ChatResponse:
        import urllib.error
        import urllib.request

        payload: Dict[str, Any] = {
            "model": self.served_model, "messages": [dict(m) for m in messages],
            "max_tokens": int(max_tokens), "temperature": float(temperature), "seed": int(seed),
        }
        if tools:
            payload["tools"] = list(tools)
        req = urllib.request.Request(
            f"{self.endpoint}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as fh:
                body = json.loads(fh.read().decode())
        except Exception as exc:                                        # noqa: BLE001
            raise BackendError(f"{type(exc).__name__}: {exc}") from exc

        try:
            msg = body["choices"][0]["message"]
        except Exception as exc:                                        # noqa: BLE001
            raise BackendError(f"malformed response: {str(body)[:200]}") from exc

        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except Exception:                                       # noqa: BLE001
                    raw_args = {"_unparsed": raw_args}
            calls.append(ToolCall(name=str(fn.get("name") or ""), arguments=raw_args or {}))
        usage = body.get("usage") or {}
        return ChatResponse(text=str(msg.get("content") or ""), tool_calls=calls,
                            tokens=usage.get("completion_tokens"), raw=body)
