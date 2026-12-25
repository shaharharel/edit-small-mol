"""The reference-join gate: refuse to emit a score that a broken join could explain.

WHY THIS IS A PRECONDITION AND NOT A WARNING. `build_reference_sets` files a reference under
(parent_key, goal, paper); the scorer looks it up with ``mol_key(parent).key``. A null parent_key
files every reference under a null parent, every lookup misses, and the arm scores a CLEAN ZERO
-- no exception, no warning, no missing data. Measured on the Mol2Mol E1Dev stream: Hit@50
printed 0/46 while 79 attempts across 12 queries had produced a product that IS a reference of
its own query. The true number was 12/46.

A context-blind control scoring 0 on a goal-conditioned panel is exactly the result nobody
questions, so a warning printed beside it would be read past. This refuses, in the same shape as
the budget guard that refuses to score a fixture-budget run as real: rejected, not clamped.

THE CONSEQUENCE THAT JUSTIFIES THE COST. The defect hits every E1Dev arm identically, because
`writer_bridge` writes ``pair_rows=[]`` by design and the references are merged in at score time
from a panel that carries no parent_key. Unnoticed, **the E1a primary contrast would have been
M2 - M1 = 0 - 0 = 0**: a null result on the headline claim, manufactured by a join.

WHERE GUARDS BELONG. The evaluator already refuses to score a query that does not declare the
reference key it is keyed on -- and that guard worked, and this walked straight past it, because
**it checks that the QUERY declares a key, not that the REFERENCE was filed under a reachable
one.** A guard on the declaring side cannot see a failure on the filing side. Both sides need
one, which is why this module checks filing and the evaluator keeps checking declaration.
"""
from __future__ import annotations

import collections
from typing import Dict, Iterable, List, Mapping, Optional, Sequence


class ReferenceJoinError(RuntimeError):
    """Raised instead of emitting a score the reference join cannot support."""


def assert_no_null_parent_key(pair_rows: Sequence[Mapping]) -> None:
    """No reference may be filed under a null parent key.

    An absent value must not participate in a lookup as though it were one. The next person to
    meet this meets it as a zero, not as an exception -- unless it raises here.
    """
    bad = [i for i, r in enumerate(pair_rows) if not r.get("parent_key")]
    if bad:
        raise ReferenceJoinError(
            "%d of %d reference rows carry no parent_key (first at index %d). "
            "build_reference_sets files references under (parent_key, goal, paper) and the "
            "scorer looks them up with mol_key(parent).key, so a null files every reference "
            "under a null parent and the arm scores a clean zero. DERIVE it with "
            "mol_key(parent_smiles).key from the inputs panel; do not copy it from a scoring "
            "panel that does not carry one." % (len(bad), len(pair_rows), bad[0]))


def same_and_cross_query_matches(prediction_rows: Iterable[Mapping],
                                 pair_rows: Sequence[Mapping],
                                 key_field: str = "product_key") -> Dict[str, object]:
    """Count products that match a reference of their OWN query versus of ANOTHER query."""
    refs_by_q: Dict[str, set] = collections.defaultdict(set)
    for r in pair_rows:
        qid = r.get("query_id")
        if qid is not None:
            refs_by_q[str(qid)].add(r["product_key"])
    all_refs = {p for s in refs_by_q.values() for p in s}

    same = cross = 0
    same_queries: set = set()
    for row in prediction_rows:
        k = row.get(key_field)
        if not k:
            continue
        qid = str(row.get("query_id"))
        if k in refs_by_q.get(qid, ()):
            same += 1
            same_queries.add(qid)
        elif k in all_refs:
            cross += 1
    return {"n_same_query_matches": same, "n_cross_query_matches": cross,
            "queries_with_a_same_query_match": sorted(same_queries),
            "n_queries_with_a_same_query_match": len(same_queries),
            "reference_rows": len(pair_rows), "queries_with_references": len(refs_by_q)}


def assert_join_is_sound(prediction_rows: Iterable[Mapping],
                         pair_rows: Sequence[Mapping],
                         scored_hits_at_max_k: int,
                         key_field: str = "product_key",
                         label: str = "") -> Dict[str, object]:
    """THE GATE. Refuse to emit a score when same-query matches exist but Hit@k is zero.

    Checkable WITHOUT knowing the true answer, which is what makes it a gate rather than an
    oracle: a product that equals a reference of its own query is a hit by definition, so a
    positive same-query count and a zero scored hit count cannot both be right.

    It stays SILENT on a genuine zero -- one with no same-query match to explain away -- because
    a gate that fires on every zero is a gate that gets read past on the one that matters.
    """
    # VACUOUS-PASS GUARD. Before this, all three empty cases PASSED, including the one this gate
    # exists to catch: predictions present, NO references loaded, 0 hits. With no references
    # there are no matches, so the "same-query matches coexist with Hit@k == 0" condition can
    # never fire -- A REFERENCE SET THAT FAILED TO LOAD IS INDISTINGUISHABLE FROM ONE WITH NO
    # MATCHES, and the gate reports soundness either way.
    #
    # That is the null `parent_key` defect wearing a different hat. There, every reference filed
    # under a null key and Mol2Mol scored 0/46 instead of 12/46. Had the load returned EMPTY
    # instead of null-keyed, this gate would have waved it through.
    #
    # A gate whose check cannot fail on absent input is not a weaker gate; it is a gate that
    # reports success for the worst case it was built to detect.
    _pr = list(prediction_rows)
    _xr = list(pair_rows)
    if not _xr:
        raise ReferenceJoinError(
            "%s: the reference side of the join is EMPTY (%d prediction rows, 0 reference rows). "
            "A join against no references cannot be sound -- it is absent, not clean. Every "
            "downstream Hit@k would be 0 and would read as a model that recovered nothing. "
            "Print the reference load's row count and match rate before trusting any score."
            % (label or "join", len(_pr)))
    if not _pr:
        raise ReferenceJoinError(
            "%s: there are NO prediction rows (0 predictions, %d reference rows). A stream that "
            "generated nothing scores 0 for reasons that have nothing to do with the model."
            % (label or "join", len(_xr)))
    prediction_rows, pair_rows = _pr, _xr
    rows = list(prediction_rows)
    assert_no_null_parent_key(pair_rows)
    m = same_and_cross_query_matches(rows, pair_rows, key_field=key_field)
    m["scored_hits_at_max_k"] = int(scored_hits_at_max_k)
    m["label"] = label

    if m["n_same_query_matches"] > 0 and int(scored_hits_at_max_k) == 0:
        raise ReferenceJoinError(
            "%s: %d attempts across %d queries produced a product that IS a reference of their "
            "OWN query, yet Hit@k scored 0. That cannot happen for any legitimate reason -- the "
            "reference join is broken, most often a parent_key that was copied from a panel "
            "which does not carry one instead of derived with mol_key(parent_smiles).key. "
            "Affected queries: %s. REFUSING to emit a score; the number would be a join, not a "
            "result." % (label or "reference join", m["n_same_query_matches"],
                         m["n_queries_with_a_same_query_match"],
                         ", ".join(m["queries_with_a_same_query_match"][:6])))
    return m


def gate_a_scored_stream(predictions_path: str, manifest_path: str, report_path: str,
                         label: str = "", hit_field: str = "hit_D") -> Dict[str, object]:
    """Run the gate over shipped artifacts: predictions, manifest references, scored report.

    Reads the SCORED report rather than taking a caller's count, so the number under test is the
    one that would actually be published.
    """
    import json

    from ..molkey import mol_key

    manifest = json.load(open(manifest_path))
    pair_rows = manifest.get("pair_rows") or []
    assert_no_null_parent_key(pair_rows)

    preds: List[dict] = []
    with open(predictions_path) as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            smiles = row.get("product_smiles_raw")
            if row.get("status") != "ok" or not smiles:
                continue
            try:
                preds.append({"query_id": row.get("query_id"),
                              "product_key": mol_key(smiles).key})
            except Exception:                                             # noqa: BLE001
                continue

    report = json.load(open(report_path))
    t0 = [t for t in report.get("tables", []) if t.get("table_id") == "T0"]
    if not t0:
        raise ReferenceJoinError(
            "%s: the report has no T0 table, so there is no per-query hit column to gate. A "
            "stream that cannot show its per-query hits cannot be cleared by this check."
            % (label or "reference join"))
    hits = sum(1 for r in t0[0].get("rows", []) if r.get(hit_field))
    return assert_join_is_sound(preds, pair_rows, hits, label=label)


class BackendNotOperationalError(RuntimeError):
    """Raised instead of accepting a backend that exited cleanly having produced nothing."""


def assert_backend_operational(attempts: Sequence[Mapping], *, label: str = "",
                               text_field: str = "raw_text",
                               status_field: str = "status") -> Dict[str, object]:
    """Require a real generation AND a parsed attempt before a backend counts as operational.

    THE MOTIVATING CASE. `run_00_arm_m0.sh` passed ``--device-map auto``; every attempt failed
    with ``input_ids`` on CPU against a CUDA model, and the run **exited 0 and wrote an evidence
    file reporting 19 seconds**. A process that produces nothing can exit clean, so exit status
    is not evidence that a backend worked.

    THE SECOND TRAP, WHICH IS WHY THIS DOES NOT KEY ON PARSED PRODUCTS ALONE. A gate that read
    usability from ``product_canonical`` scored a real M0-Y run with 110 valid SMILES out of 128
    as zero-usable and read it as a dead backend -- because under ``strict_tags`` an untagged
    generation parses to None. The backend was fine; the parser policy was the story. Conflating
    a prompt-contract mismatch with a hardware fault sends someone to debug CUDA.

    So the two conditions are reported SEPARATELY and only ``generated_nothing`` is fatal:
    generated-but-unparseable is a finding about the contract, not about the backend.
    """
    rows = list(attempts)
    n = len(rows)
    with_text = [r for r in rows if (r.get(text_field) or "").strip()]
    parsed = [r for r in rows if str(r.get(status_field, "")) in ("ok", "untagged_valid_smiles")]
    backend_errors = [r for r in rows if r.get("backend_error")]

    out = {"label": label, "n_attempts": n, "n_with_generated_text": len(with_text),
           "n_parsed_or_valid_untagged": len(parsed), "n_backend_errors": len(backend_errors),
           "generated_nothing": n > 0 and not with_text,
           "generated_but_unparseable": bool(with_text) and not parsed,
           "note": ("generated_but_unparseable is a CONTRACT finding, not a backend fault; only "
                    "generated_nothing indicates a dead backend")}

    if n == 0:
        raise BackendNotOperationalError(
            "%s: zero attempts. A backend that was never called cannot be accepted as working; "
            "a scheduled-but-absent attempt is not a failed attempt." % (label or "backend"))
    if out["generated_nothing"]:
        ex = ""
        for r in rows:
            if r.get("backend_error"):
                ex = " First backend_error: %s" % str(r["backend_error"])[:160]
                break
        raise BackendNotOperationalError(
            "%s: %d attempts and NOT ONE produced generated text. The process may well have "
            "exited 0 and written a timing file -- `--device-map auto` did exactly that, "
            "reporting 19 seconds while every attempt failed with input_ids on CPU against a "
            "CUDA model. REFUSING to accept this backend as operational.%s"
            % (label or "backend", n, ex))
    return out
