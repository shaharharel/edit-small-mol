"""The one place any adapter's output becomes the normalized prediction JSONL the CLI reads.

Every baseline -- the RDKit rule controls, the language models, the diffusion models when they
arrive -- writes through this module. Not because it saves code, but because the rules below have
to hold identically for all of them or the comparison is not a comparison:

ONE CHECKPOINT PER STREAM. ``PredictionStream`` refuses rows whose ``checkpoint`` disagrees.
Pooling two checkpoints into one method's attempts produces a number that describes neither of
them, and averaging them is worse: the mean of a 14B model and its 7B sibling is not a method. A
mixed stream is a scientific error, so it is rejected at write time rather than detected later in
a plot that looks slightly odd.

EVERY SCHEDULED ATTEMPT IS WRITTEN. The writer knows the budget and refuses a short stream,
naming the missing indices. It will not silently pad them: a caller who genuinely lost attempts
calls ``fill_missing_as_error`` explicitly, which stamps them ``error`` and records that they were
filled, so a crashed run reports as a crashed run and not as a smaller one.

STATUS TRANSLATION IS EXPLICIT. The rule baselines speak a richer status vocabulary than the
prediction contract: ``no_match`` means no transform applied, which is not the same event as a
model emitting unusable text, yet the contract has one word between them. The mapping is a table
below, with the loss of information written down, and an unknown status raises instead of
defaulting. A default here would silently convert an unrecognised failure into whatever the
nearest contract word was.

RAW OUTPUT NEVER TRAVELS WITH A PREDICTION. Prompts, generations and model rationales go to a
separate raw log keyed by ``attempt_uid``. The prediction contract forbids evidence fields on a
scored row for a reason, and a free-text rationale is the easiest way for a quote to reach the
scorer by accident.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..io.predictions import (FORBIDDEN_FIELDS, OPTIONAL_FIELDS, REQUIRED_FIELDS, VALID_STATUS,
                              Prediction, PredictionContractError, parse_row)


class StreamError(RuntimeError):
    pass


class MixedCheckpointError(StreamError):
    pass


# ---------------------------------------------------------------------------------------------
# Status translation
# ---------------------------------------------------------------------------------------------

#: Native status -> contract status, with what each mapping costs.
#:
#: ``no_match`` -> ``empty`` is the one that matters. A rule baseline whose vocabulary had nothing
#: applicable produced NO molecule; a language model that emitted unparseable text produced one
#: and it was unusable. Both consumed an attempt and neither can score, but they are different
#: facts about a method, and the contract's six words cannot hold the difference. It is preserved
#: in the raw log's ``native_status`` and reported in the accounting, never inferred back from the
#: contract status.
NATIVE_TO_CONTRACT = {
    "ok": "ok",
    "invalid": "invalid",
    "refused": "refused",
    "error": "error",
    "timeout": "timeout",
    "empty": "empty",
    # rules.py's vocabulary
    "no_match": "empty",
}

#: Mappings that lose information, stated so a reader of the accounting knows what was merged.
LOSSY_MAPPINGS = {
    "no_match": ("empty", "no transform in the vocabulary applied; no molecule was built. The "
                 "contract cannot distinguish this from a model that generated nothing, so the "
                 "native status is preserved in the raw log and counted separately."),
}


def to_contract_status(native: str) -> str:
    try:
        return NATIVE_TO_CONTRACT[native]
    except KeyError:
        raise StreamError(
            f"status {native!r} has no declared mapping into the prediction contract "
            f"{sorted(VALID_STATUS)}. Add it to NATIVE_TO_CONTRACT deliberately; defaulting it "
            "would convert an unrecognised failure into a familiar-looking one."
        ) from None


# ---------------------------------------------------------------------------------------------
# The stream
# ---------------------------------------------------------------------------------------------

#: Everything a prediction row may carry. Anything else on an attempt object is diagnostic and
#: belongs in the raw log.
_CONTRACT_FIELDS = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)

#: Diagnostics that go to the raw log rather than the prediction row.
_RAW_FIELDS = ("raw_text", "prompt", "parse_tier", "parse_reason", "n_candidates_seen",
               "had_think_block", "hit_token_limit", "backend_error", "transform_before",
               "transform_after", "n_applicable_transforms", "n_sites_for_chosen",
               # ``no_match_kind`` was COMPUTED by rules.py and then dropped here, because it was
               # missing from this tuple. rules.py's own docstring says the field exists so the
               # uncovered/inconsistent split is "recorded on the attempt rather than re-derived
               # downstream" -- and it was being re-derived downstream, from
               # ``n_applicable_transforms > 0``, by every consumer separately, which is exactly
               # the three-places rule it was added to stop. Measured consequence on the stored
               # 48x50 rule streams: all 420 `no_match` attempts had >=1 applicable transform, so
               # every one was INCONSISTENT (ours) and none was UNCOVERED (the vocabulary's) --
               # yet the shipped accounting reported a flat `no_match: 420`, which reads as
               # vocabulary coverage. See RULE_BASELINE_YIELD_FINDINGS.md.
               "no_match_kind",
               "is_parent_copy", "note", "policy_disclosure", "anchor_index",
               "conformer_method")


def _as_mapping(attempt: Any) -> Dict[str, Any]:
    if is_dataclass(attempt):
        return dict(asdict(attempt))
    if isinstance(attempt, dict):
        return dict(attempt)
    raise StreamError(f"cannot read an attempt of type {type(attempt).__name__}")


class PredictionStream:
    """One method, one checkpoint, one condition, one seed. Accumulates and validates."""

    def __init__(self, method_id: str, checkpoint: str, condition_id: str, seed: int,
                 budget: int, *, is_stand_in: bool = False, policy_disclosure: str = ""):
        if budget < 1:
            raise StreamError("a stream needs a budget of at least one attempt")
        self.method_id = method_id
        self.checkpoint = checkpoint
        self.condition_id = condition_id
        self.seed = seed
        self.budget = budget
        self.is_stand_in = is_stand_in
        # A qualifier on what this stream's scored output actually IS -- e.g. that the harness
        # supplied the growth anchor Delete and Diffleop need, so the output belongs to
        # "Delete + enumerated anchors" and not to Delete. It is a property of the METHOD, so it
        # lives here rather than on 50,000 identical rows, and `add` refuses an attempt carrying
        # a disclosure this stream does not declare: a qualifier dropped between the adapter and
        # the table is how "Delete + enumerated anchors" silently becomes "Delete".
        self.policy_disclosure = policy_disclosure
        self._rows: List[dict] = []
        self._raw: List[dict] = []
        self._native: Counter = Counter()
        self._no_match_kind: Counter = Counter()
        self._filled: List[str] = []

    # ---- accumulation ------------------------------------------------------------------

    def add(self, attempt: Any) -> None:
        """Add one attempt. Rejects anything that does not belong in this stream."""
        d = _as_mapping(attempt)
        for name, mine in (("method_id", self.method_id), ("condition_id", self.condition_id)):
            got = d.get(name) or d.get(name.replace("_id", ""))
            if got is not None and got != mine:
                raise StreamError(f"attempt {name}={got!r} does not belong in a stream for "
                                  f"{mine!r}")
        got_ck = d.get("checkpoint")
        if got_ck is not None and got_ck != self.checkpoint:
            raise MixedCheckpointError(
                f"attempt is stamped checkpoint {got_ck!r} but this stream is "
                f"{self.checkpoint!r}. One checkpoint per stream: pooling two is a scientific "
                "error and averaging them describes neither model.")
        got_seed = d.get("seed")
        if got_seed is not None and int(got_seed) != int(self.seed):
            raise StreamError(
                f"attempt seed {got_seed} does not belong in the stream for seed {self.seed}. "
                "Two seeds are two streams; splicing them invents an attempt order.")

        idx = d.get("attempt_index")
        if idx is None:
            raise StreamError("an attempt without an index cannot be reconciled against a budget")
        if not (0 <= int(idx) < self.budget):
            raise StreamError(
                f"attempt_index {idx} is outside the scheduled budget of {self.budget}. An "
                "out-of-range index is an extra draw, not a delivery.")

        # An attempt object carrying an evidence field is refused, not quietly dropped. Dropping
        # it would keep the prediction file clean while leaving the real problem in place:
        # something upstream attached a quote or a measured value to a generated attempt, and the
        # next writer -- or the raw log, which is less guarded -- would carry it. The correct
        # place for evidence is the reference tables, nowhere near an attempt.
        carried = sorted(set(d) & FORBIDDEN_FIELDS)
        if carried:
            raise PredictionContractError(
                f"the attempt object carries evidence fields {carried}. These belong to the "
                "reference data, never to a generated attempt; refusing rather than dropping "
                "them, because a silent drop leaves whatever attached them in place.")

        # A disclosure the stream does not declare is about to be lost. Refuse rather than drop.
        pol = d.get("policy_disclosure")
        if pol and pol != self.policy_disclosure:
            raise StreamError(
                f"attempt carries policy_disclosure {pol[:70]!r} which this stream does not "
                "declare. Pass it to PredictionStream(policy_disclosure=...): it qualifies what "
                "the scored output IS, and a table showing the bare method id without it reports "
                "a different method than the one that ran.")

        native = d.get("status")
        if native is None:
            raise StreamError("every emitted attempt must carry an explicit status")
        self._native[native] += 1
        # The ONE mapping that loses a fact (no_match -> empty) is the one whose two causes are
        # counted here, at the point the fact still exists. An attempt that reached a transform
        # and had its product rejected is not an attempt that found nothing to try, and only the
        # generator knows which it was.
        kind = d.get("no_match_kind") or ""
        if native == "no_match":
            self._no_match_kind[kind or "unlabelled"] += 1

        row = {
            "query_id": d["query_id"],
            "method_id": self.method_id,
            "checkpoint": self.checkpoint,
            "condition_id": self.condition_id,
            "seed": int(self.seed),
            "attempt_index": int(idx),
            "status": to_contract_status(str(native)),
        }
        for f in OPTIONAL_FIELDS:
            if d.get(f) is not None:
                row[f] = d[f]
        # A molecule may only ride on an ``ok`` row. The scorer already treats the status as
        # authoritative, but a structure written onto a row declared invalid is an invitation.
        if row["status"] != "ok":
            row.pop("product_smiles_raw", None)
        bad = sorted(set(row) & FORBIDDEN_FIELDS)
        if bad:
            raise PredictionContractError(
                f"attempt carries evidence fields {bad}, which must stay in the raw log")
        parse_row(row)                      # validate against the contract at write time
        self._rows.append(row)

        raw = {"attempt_uid": (f"{self.method_id}|{self.checkpoint}|{self.condition_id}"
                               f"|{self.seed}|{d['query_id']}|{int(idx)}"),
               "native_status": native}
        for f in _RAW_FIELDS:
            if d.get(f) is not None:
                raw[f] = d[f]
        self._raw.append(raw)

    def extend(self, attempts: Iterable[Any]) -> None:
        for a in attempts:
            self.add(a)

    # ---- accounting --------------------------------------------------------------------

    @property
    def query_ids(self) -> List[str]:
        return sorted({r["query_id"] for r in self._rows})

    def missing(self) -> Dict[str, List[int]]:
        """Scheduled attempt indices that were never emitted, per query."""
        seen: Dict[str, set] = {}
        for r in self._rows:
            seen.setdefault(r["query_id"], set()).add(r["attempt_index"])
        return {q: sorted(set(range(self.budget)) - got)
                for q, got in sorted(seen.items())
                if set(range(self.budget)) - got}

    def fill_missing_as_error(self, reason: str) -> int:
        """Explicitly emit the missing attempts as ``error``. Never automatic.

        A caller reaches for this when attempts were genuinely lost -- a preemption, an OOM that
        killed the process. The filled rows are recorded as filled, so the accounting shows a run
        that crashed rather than a run that was shorter.
        """
        n = 0
        for q, idxs in self.missing().items():
            for i in idxs:
                self.add({"query_id": q, "method_id": self.method_id,
                          "checkpoint": self.checkpoint, "condition_id": self.condition_id,
                          "seed": self.seed, "attempt_index": i, "status": "error",
                          "note": f"filled by fill_missing_as_error: {reason}"})
                self._filled.append(f"{q}#{i}")
                n += 1
        return n

    def assert_complete(self) -> None:
        miss = self.missing()
        if miss:
            total = sum(len(v) for v in miss.values())
            raise StreamError(
                f"{total} scheduled attempts were never emitted (e.g. "
                f"{list(miss.items())[:2]}). Every scheduled attempt must be emitted with an "
                "explicit status; call fill_missing_as_error() if they were genuinely lost.")
        if not self._rows:
            raise StreamError("empty stream")

    def accounting(self) -> dict:
        return {
            "method_id": self.method_id,
            "checkpoint": self.checkpoint,
            "condition_id": self.condition_id,
            "seed": self.seed,
            "budget": self.budget,
            "n_queries": len(self.query_ids),
            "scheduled": self.budget * len(self.query_ids),
            "emitted": len(self._rows),
            "by_native_status": dict(sorted(self._native.items())),
            "by_contract_status": dict(sorted(Counter(r["status"] for r in self._rows).items())),
            "lossy_status_mappings": {k: v for k, v in LOSSY_MAPPINGS.items()
                                      if k in self._native},
            # Reported whenever the stream has ANY no_match, because the summed count alone
            # cannot say whose defect it is. "uncovered" is the vocabulary offering nothing;
            # "inconsistent" is the vocabulary offering something and execution rejecting the
            # result -- ours. "unlabelled" is an attempt whose generator did not say, which is a
            # gap in the generator rather than a third cause, and is never folded into either.
            "no_match_by_kind": (dict(sorted(self._no_match_kind.items()))
                                 if self._no_match_kind else None),
            "policy_disclosure": self.policy_disclosure or None,
            "n_filled_as_error": len(self._filled),
            "filled": self._filled[:20],
            "missing": self.missing(),
            "is_stand_in": self.is_stand_in,
        }

    # ---- output ------------------------------------------------------------------------

    def write(self, predictions_path: str, raw_log_path: Optional[str] = None) -> dict:
        """Write the prediction JSONL and, separately, the raw log."""
        self.assert_complete()
        os.makedirs(os.path.dirname(os.path.abspath(predictions_path)), exist_ok=True)
        with open(predictions_path, "w") as fh:
            for r in sorted(self._rows, key=lambda r: (r["query_id"], r["attempt_index"])):
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        if raw_log_path:
            os.makedirs(os.path.dirname(os.path.abspath(raw_log_path)), exist_ok=True)
            with open(raw_log_path, "w") as fh:
                for r in self._raw:
                    fh.write(json.dumps(r, sort_keys=True, default=str) + "\n")
        acct = self.accounting()
        acct.update(predictions_path=predictions_path, raw_log_path=raw_log_path,
                    n_rows=len(self._rows))
        return acct


def write_streams(streams: Sequence[PredictionStream], predictions_path: str,
                  raw_log_path: Optional[str] = None) -> dict:
    """Write several streams into one prediction file.

    Several streams may share a file -- that is how two methods, or three seeds, are scored
    together -- but each stream keeps its own checkpoint, and a stream whose checkpoint collides
    with a different method's is still rejected by ``PredictionStream.add``. What is checked here
    is the file-level invariant: no two streams may be the same (method, condition, seed), because
    that would duplicate attempt ids.
    """
    keys = Counter((s.method_id, s.condition_id, s.seed) for s in streams)
    dupes = [k for k, n in keys.items() if n > 1]
    if dupes:
        raise StreamError(f"two streams share (method, condition, seed): {dupes}")
    per_method_ck: Dict[str, set] = {}
    for s in streams:
        per_method_ck.setdefault(s.method_id, set()).add(s.checkpoint)
    mixed = {m: sorted(c) for m, c in per_method_ck.items() if len(c) > 1}
    if mixed:
        raise MixedCheckpointError(
            f"these methods appear under more than one checkpoint in a single file: {mixed}. "
            "Score them as separate methods or re-run one of them; they are not one method.")

    rows, raws, accts = [], [], []
    for s in streams:
        s.assert_complete()
        rows.extend(s._rows)
        raws.extend(s._raw)
        accts.append(s.accounting())
    os.makedirs(os.path.dirname(os.path.abspath(predictions_path)), exist_ok=True)
    with open(predictions_path, "w") as fh:
        for r in sorted(rows, key=lambda r: (r["method_id"], r["seed"], r["query_id"],
                                             r["attempt_index"])):
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    if raw_log_path:
        os.makedirs(os.path.dirname(os.path.abspath(raw_log_path)), exist_ok=True)
        with open(raw_log_path, "w") as fh:
            for r in raws:
                fh.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    return {"predictions_path": predictions_path, "raw_log_path": raw_log_path,
            "n_rows": len(rows), "streams": accts,
            "any_stand_in": any(s.is_stand_in for s in streams)}


# ---------------------------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------------------------

def _policy_disclosures(streams: Sequence["PredictionStream"]) -> Dict[str, str]:
    """Per-method policy disclosures, refusing disagreement within a method."""
    out: Dict[str, set] = {}
    for s in streams:
        out.setdefault(s.method_id, set()).add(s.policy_disclosure or "")
    bad = {m: sorted(v) for m, v in out.items() if len(v) > 1}
    if bad:
        raise StreamError(
            f"these methods have streams disagreeing about their policy disclosure: {bad}. "
            "The disclosure says what the scored output IS; two different answers mean two "
            "different methods sharing one id.")
    return {m: next(iter(v)) for m, v in sorted(out.items()) if next(iter(v))}


def build_manifest(
    streams: Sequence[PredictionStream],
    queries: Dict[str, dict],
    *,
    budget: int,
    source: str,
    pair_rows: Optional[Sequence[dict]] = None,
    series_members: Optional[Dict[str, Sequence[str]]] = None,
    paper_products: Optional[Dict[str, Sequence[str]]] = None,
    primary_condition: Optional[str] = None,
    method_specs: Optional[Dict[str, dict]] = None,
) -> dict:
    """Assemble the manifest the evaluation CLI consumes.

    ``source`` is forced to ``fixture`` whenever any stream carries a stand-in checkpoint. A
    report built from a randomly initialised model renders exactly the same tables as one built
    from a real run; the source stamp is the only thing standing between those two, so it is not
    left to a caller's good intentions.
    """
    if source not in ("real", "fixture"):
        raise StreamError("manifest source must be declared 'real' or 'fixture'")
    stand_in = [s.method_id for s in streams if s.is_stand_in]
    forced = False
    if stand_in and source == "real":
        source, forced = "fixture", True

    # ``reconcile`` counts EVERY returned row for a method -- all queries, all seeds, all
    # conditions -- against this one number, so it is the total scheduled attempts and not the
    # per-query budget. Writing the per-query budget here made every multi-query run report
    # thousands of "extra" attempts and `all_accounted_for` False for a run that was complete.
    scheduled: Dict[str, int] = {}
    for s in streams:
        scheduled[s.method_id] = scheduled.get(s.method_id, 0) + s.budget * len(s.query_ids)
    man = {
        "budget": budget,
        "source": source,
        "scheduled": scheduled,
        "queries": dict(queries),
        "pair_rows": list(pair_rows or []),
        "series_members": {k: list(v) for k, v in (series_members or {}).items()},
        "paper_products": {k: list(v) for k, v in (paper_products or {}).items()},
        "primary_condition": primary_condition or sorted({s.condition_id for s in streams})[0],
        "generation_record": {
            "streams": [s.accounting() for s in streams],
            # Rendered beside the method in any table built from this manifest. Collected per
            # method because it qualifies the method, and a method whose two streams disagree
            # about what they are is not one method.
            "policy_disclosures": _policy_disclosures(streams),
            "method_specs": method_specs or {},
            "stand_in_methods": sorted(stand_in),
            "source_forced_to_fixture": forced,
            "source_forced_reason": (
                "a stand-in checkpoint cannot produce a result; its tables are fixtures"
                if forced else None),
        },
    }
    return man


def write_manifest(path: str, manifest: dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, default=str)
    return path
