"""Predictions JSONL contract and attempt reconciliation (spec §6).

A benchmark result is only trustworthy if the attempts behind it are accounted for. The spec
requires asserting unique attempt IDs and reconciling *scheduled, returned, invalid and missing*
attempts, and this module is where that happens -- before any scoring runs.

The load-bearing rule: **a missing attempt is not a free pass.** If a method was scheduled 50
attempts and returned 30, scoring the 30 as if they were the whole budget silently gives that
method a smaller denominator than its competitors. ``reconcile`` therefore reports missing
attempts explicitly, and ``assert_equal_budgets`` refuses to compare methods whose scheduled
budgets differ.

Model inputs and raw outputs are deliberately kept in separate logs from the scored records, so a
quote or a measured value cannot travel into the scoring path by being attached to a prediction.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

#: Required on every prediction row (spec §6).
REQUIRED_FIELDS = (
    "query_id", "method_id", "checkpoint", "condition_id", "seed",
    "attempt_index", "status",
)
OPTIONAL_FIELDS = (
    "supplied_text_id", "generated_objective", "generated_hypothesis", "generated_strategy",
    "product_smiles_raw", "tokens", "runtime",
)
VALID_STATUS = frozenset({"ok", "invalid", "refused", "error", "timeout", "empty"})

#: Fields that must NEVER appear on a prediction row: they would carry evidence into scoring.
FORBIDDEN_FIELDS = frozenset({
    "change_quote", "objective_quote", "hypothesis_quote", "mechanism_quote",
    "value_before", "value_after", "endpoint", "units", "observed_direction",
    "fold_change", "doi", "title", "paper_text", "reference_product", "product_key",
})


class PredictionContractError(RuntimeError):
    pass


class MixedCheckpointError(PredictionContractError, ValueError):
    """One prediction file carries more than one checkpoint.

    Also a ``ValueError`` so a caller can refuse it with the ordinary contract exception without
    knowing this module: a mixed stream is an invalid *value* for a prediction file, not a
    transient runtime condition.
    """


@dataclass
class Prediction:
    query_id: str
    method_id: str
    checkpoint: str
    condition_id: str
    seed: int
    attempt_index: int
    status: str
    product_smiles_raw: Optional[str] = None
    supplied_text_id: Optional[str] = None
    generated_objective: Optional[str] = None
    generated_hypothesis: Optional[str] = None
    generated_strategy: Optional[str] = None
    tokens: Optional[int] = None
    runtime: Optional[float] = None

    @property
    def attempt_uid(self) -> str:
        """Unique within a run: one attempt of one query by one method/checkpoint/condition/seed."""
        return (f"{self.method_id}|{self.checkpoint}|{self.condition_id}|{self.seed}"
                f"|{self.query_id}|{self.attempt_index}")


def parse_row(row: dict) -> Prediction:
    missing = [f for f in REQUIRED_FIELDS if f not in row]
    if missing:
        raise PredictionContractError(f"prediction row missing required fields: {missing}")
    present_forbidden = sorted(set(row) & FORBIDDEN_FIELDS)
    if present_forbidden:
        raise PredictionContractError(
            f"prediction row carries evidence fields that must stay in the source logs: "
            f"{present_forbidden}"
        )
    if row["status"] not in VALID_STATUS:
        raise PredictionContractError(
            f"unknown status {row['status']!r}; expected one of {sorted(VALID_STATUS)}"
        )
    known = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)
    return Prediction(**{k: v for k, v in row.items() if k in known})


def load_predictions(path: str) -> List[Prediction]:
    out: List[Prediction] = []
    with open(path) as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(parse_row(json.loads(line)))
            except PredictionContractError as e:
                raise PredictionContractError(f"{path}:{n}: {e}") from None
    assert_unique_attempts(out)
    return out


def assert_unique_attempts(preds: Sequence[Prediction]) -> None:
    """Spec §6: assert unique attempt IDs. A duplicate means a replayed or double-counted attempt."""
    c = Counter(p.attempt_uid for p in preds)
    dupes = [uid for uid, n in c.items() if n > 1]
    if dupes:
        raise PredictionContractError(
            f"{len(dupes)} duplicate attempt ids, e.g. {dupes[:3]}. "
            "A duplicate attempt would be counted twice against the budget."
        )


def assert_single_checkpoint(preds: Sequence[Prediction]) -> Optional[str]:
    """One prediction file comes from ONE checkpoint. Returns it (None for an empty file).

    Two checkpoints in one stream is a scientific error, not a bookkeeping one. The attempts of
    checkpoint A and checkpoint B are two different models' answers to the same questions;
    concatenating them produces a method whose reported rate is an unweighted average of two
    systems, attributed to neither. Worse, it is undetectable downstream: the pooled stream has
    the right number of attempts, the right queries and the right seeds, and every aggregate it
    feeds looks exactly like a single model's result.

    ``attempt_uid`` already includes the checkpoint, so the duplicate-attempt check CANNOT catch
    this: the same attempt_index from two checkpoints is two distinct uids. The uniqueness
    assertion passes precisely because the stream is mixed.

    Refused rather than grouped: splitting by checkpoint here would silently rescue a file that
    was assembled wrongly, and the caller would never learn which checkpoint produced the result
    they are about to publish. Score one checkpoint per file.
    """
    cks = sorted({p.checkpoint for p in preds})
    if len(cks) > 1:
        raise MixedCheckpointError(
            f"prediction stream spans {len(cks)} checkpoints: {cks}. One prediction file must "
            "come from one checkpoint; averaging two checkpoints' outputs into one reported "
            "number attributes a result to neither of them. Score each checkpoint separately.")
    return cks[0] if cks else None


def assert_one_checkpoint_per_method(preds: Sequence[Prediction]) -> Dict[str, Optional[str]]:
    """One METHOD comes from one checkpoint. Returns {method_id: checkpoint}.

    This is the same scientific rule as ``assert_single_checkpoint`` applied at the level the rule
    is actually about. Averaging checkpoint A and checkpoint B into ONE method's reported number
    attributes a result to neither model, and ``attempt_uid`` includes the checkpoint, so the
    duplicate-attempt check passes for a mixed stream precisely BECAUSE it is mixed. That has not
    changed and is still refused here.

    What changed (2026-12-24, found by base-v2 during baseline execution) is the scope. The
    per-FILE version refused any multi-method prediction stream, because a genuine multi-method
    run carries one checkpoint per method by definition -- mol2mol's prior, ChemDFM's weights, a
    rule baseline's vocabulary are three different artifacts and could not be one string if the
    comparison is to mean anything. ``baselines/writers.py::write_streams`` already enforced the
    per-method rule when WRITING, so the writer and the reader disagreed about the same invariant
    and the reader was the stricter one; every scored run to date was therefore single-method as a
    hard block rather than as a scheduling choice.

    Refused rather than grouped, exactly as before: a file whose ONE method spans two checkpoints
    was assembled wrongly, and splitting it here would publish a number whose provenance the caller
    never learns. Scoring several methods side by side is a different thing from averaging two
    models into one row, and only the second was ever the error.
    """
    by: Dict[str, set] = {}
    for p in preds:
        by.setdefault(p.method_id, set()).add(p.checkpoint)
    mixed = {m: sorted(c) for m, c in sorted(by.items()) if len(c) > 1}
    if mixed:
        detail = "; ".join(f"{m} spans {len(c)} checkpoints: {c}" for m, c in mixed.items())
        raise MixedCheckpointError(
            f"{len(mixed)} method(s) span more than one checkpoint -- {detail}. One METHOD must "
            "come from one checkpoint; averaging two checkpoints' outputs into one reported "
            "number attributes a result to neither of them. Score each checkpoint as its own "
            "method, or split the file. (Several methods on DIFFERENT checkpoints is a normal "
            "multi-method run and is accepted.)")
    return {m: (sorted(c)[0] if c else None) for m, c in sorted(by.items())}


def reconcile(
    preds: Sequence[Prediction],
    scheduled: Dict[str, int],
    group_by: str = "method_id",
) -> dict:
    """Reconcile scheduled / returned / invalid / missing attempts per method (spec §6).

    ``scheduled`` maps the group key to the number of attempts that were *supposed* to be run.
    Missing attempts are reported, never ignored: a short return shrinks a method's denominator
    and would otherwise flatter it.
    """
    returned: Counter = Counter()
    ok: Counter = Counter()
    invalid: Counter = Counter()
    other: Counter = Counter()
    per_query: Dict[str, Counter] = defaultdict(Counter)
    for p in preds:
        g = getattr(p, group_by)
        returned[g] += 1
        per_query[g][p.query_id] += 1
        if p.status == "ok":
            ok[g] += 1
        elif p.status == "invalid":
            invalid[g] += 1
        else:
            other[g] += 1

    # An attempt whose index lies outside the scheduled budget is NOT a delivery.
    #
    # Counting it let attempt_index=99 against a budget of 2 cancel out a genuinely missing slot:
    # returned==scheduled, all_accounted_for==True, and a method that skipped an attempt looked
    # complete. Out-of-range indices are counted separately and reported, never netted off.
    out_of_range: Counter = Counter()
    in_range: Counter = Counter()
    for p in preds:
        g = getattr(p, group_by)
        sch = scheduled.get(g)
        if sch is not None and not (0 <= p.attempt_index < sch):
            out_of_range[g] += 1
        else:
            in_range[g] += 1

    groups = sorted(set(scheduled) | set(returned))
    rows = []
    for g in groups:
        sch = scheduled.get(g)
        ret = in_range.get(g, 0)
        miss = (sch - ret) if sch is not None else None
        rows.append({
            "group": g,
            "scheduled": sch,
            "returned": ret,
            "ok": ok.get(g, 0),
            "invalid": invalid.get(g, 0),
            "other_status": other.get(g, 0),
            "missing": miss,
            "missing_rate": (miss / sch) if (sch and miss is not None) else None,
            # A botched edit had folded the out_of_range entry INSIDE this .get() default, so
            # n_queries_touched was the length of a one-item fallback dict and the out-of-range
            # count -- computed just above, and the whole point of the in_range split -- never
            # reached the report at all.
            "n_queries_touched": len(per_query.get(g, {})),
            "out_of_range": out_of_range.get(g, 0),
        })
    unaccounted = [r for r in rows if r["missing"] not in (0, None)]
    return {
        "rows": rows,
        "all_accounted_for": not unaccounted,
        "groups_with_missing_attempts": [r["group"] for r in unaccounted],
        "note": (
            "A missing attempt is not a free pass: scoring only what came back gives a method a "
            "smaller denominator than its competitors. Report missing attempts with every result."
        ),
    }


def reconcile_cells(
    preds: Sequence[Prediction],
    cell_budgets: Dict[tuple, int],
) -> dict:
    """Reconcile attempt indices against EACH scheduled cell's budget individually.

    ``reconcile`` above groups by method and compares one total against one total. That total
    cannot see where the attempts went: a method scheduled 2 attempts on each of two queries and
    returning 3 on the first and 1 on the second reports returned == scheduled == 4 and
    ``all_accounted_for: True``, while one query was over-run and the other short. Both halves of
    that are wrong and they cancel exactly.

    So the reconciliation is per (query, method, condition, seed) cell, and the SURPLUS IS NEVER
    NETTED OFF: a cell's missing indices and its out-of-range indices are reported as separate
    quantities on separate rows, and the aggregate is the sum of the per-cell deficits, not the
    difference of two totals.

    ``cell_budgets`` maps the cell tuple to the attempts that cell was scheduled. A returned cell
    absent from it was never scheduled -- reported, never given an inferred budget, because
    inventing one is how an unscheduled cell acquires a denominator.
    """
    by_cell: Dict[tuple, List[Prediction]] = defaultdict(list)
    for p in preds:
        by_cell[(p.query_id, p.method_id, p.condition_id, int(p.seed))].append(p)

    rows: List[dict] = []
    for cell in sorted(set(cell_budgets) | set(by_cell), key=lambda c: tuple(str(x) for x in c)):
        budget = cell_budgets.get(cell)
        got = by_cell.get(cell, [])
        idx = [p.attempt_index for p in got]
        counts = Counter(idx)
        duplicates = sorted(i for i, n in counts.items() if n > 1)
        if budget is None:
            rows.append({
                "cell": list(cell), "scheduled": None, "returned": len(got),
                "in_range": None, "out_of_range": None, "missing": None,
                "missing_indices": None, "duplicate_indices": duplicates,
                "ok": sum(1 for p in got if p.status == "ok"),
                "invalid": sum(1 for p in got if p.status == "invalid"),
                "other_status": sum(1 for p in got if p.status not in ("ok", "invalid")),
                "unscheduled": True,
            })
            continue
        in_range = sorted({i for i in idx if 0 <= i < budget})
        out_of_range = sorted(i for i in idx if not (0 <= i < budget))
        missing = [i for i in range(budget) if i not in set(in_range)]
        rows.append({
            "cell": list(cell), "scheduled": budget, "returned": len(got),
            "in_range": len(in_range), "out_of_range": len(out_of_range),
            "missing": len(missing), "missing_indices": missing,
            "duplicate_indices": duplicates,
            "ok": sum(1 for p in got if p.status == "ok"),
            "invalid": sum(1 for p in got if p.status == "invalid"),
            "other_status": sum(1 for p in got if p.status not in ("ok", "invalid")),
            "unscheduled": False,
        })

    short = [r for r in rows if r["missing"]]
    over = [r for r in rows if r.get("out_of_range")]
    unscheduled = [r for r in rows if r.get("unscheduled")]
    return {
        "rows": rows,
        "n_cells": len(rows),
        "all_accounted_for": not (short or over or unscheduled),
        "cells_with_missing_attempts": [r["cell"] for r in short],
        "cells_with_out_of_range_indices": [r["cell"] for r in over],
        "unscheduled_cells": [r["cell"] for r in unscheduled],
        # Deliberately a SUM of deficits, not scheduled-minus-returned: the latter is the
        # quantity that cancelled a surplus against a shortfall in the first place.
        "total_missing_attempts": sum(r["missing"] or 0 for r in rows),
        "total_out_of_range_attempts": sum(r.get("out_of_range") or 0 for r in rows),
        "note": (
            "Per-cell reconciliation. A surplus in one (query, method, condition, seed) cell is "
            "never netted off against a deficit in another: the totals here are sums of per-cell "
            "deficits and surpluses, reported separately."
        ),
    }


def assert_equal_budgets(scheduled: Dict[str, int]) -> None:
    """Spec §6 'equal candidate budgets': refuse to compare methods given different budgets."""
    vals = set(scheduled.values())
    if len(vals) > 1:
        raise PredictionContractError(
            f"unequal candidate budgets across methods: {scheduled}. "
            "Hit@K and MaxTan@K are budget-sensitive; comparing unequal budgets is invalid."
        )


def attempts_for_query(
    preds: Sequence[Prediction], query_id: str, method_id: str,
    condition_id: Optional[str] = None,
) -> List[str]:
    """Raw generated structures in attempt order, with gaps preserved.

    Gaps matter: a failed attempt consumed budget, so it is emitted as an empty string rather
    than skipped, which keeps attempt_index aligned with position.

    THE DECLARED STATUS IS AUTHORITATIVE. An attempt the method itself marked invalid, refused,
    errored, timed out or empty contributes NOTHING, even when `product_smiles_raw` holds a
    perfectly parsable molecule. Re-parsing the raw field and ignoring the status let a row
    declared `invalid` score a hit -- a method could mark its own output unusable and still be
    credited for it. The status is the method's own statement about its output and overrides
    anything recoverable from the text.

    Mixed seeds are REFUSED rather than concatenated. Two seeds are two streams; splicing them
    produces an attempt order that never existed and silently doubles the apparent budget. Pass
    one seed, or select before calling.
    """
    sel = [p for p in preds
           if p.query_id == query_id and p.method_id == method_id
           and (condition_id is None or p.condition_id == condition_id)]
    if not sel:
        return []
    seeds = {p.seed for p in sel}
    if len(seeds) > 1:
        raise PredictionContractError(
            f"attempts_for_query({query_id!r}, {method_id!r}) spans seeds {sorted(seeds)}. "
            f"Refusing to pool them: select one seed explicitly.")
    sel.sort(key=lambda p: p.attempt_index)
    out: List[str] = []
    expected = 0
    for p in sel:
        while expected < p.attempt_index:
            out.append("")          # an attempt that never came back still spent the budget
            expected += 1
        out.append((p.product_smiles_raw or "") if p.status == "ok" else "")
        expected += 1
    return out


def write_predictions(path: str, preds: Iterable[Prediction]) -> int:
    n = 0
    with open(path, "w") as fh:
        for p in preds:
            fh.write(json.dumps({k: v for k, v in asdict(p).items() if v is not None}) + "\n")
            n += 1
    return n
