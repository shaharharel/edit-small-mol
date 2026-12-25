"""Assign indivisible groups to train / validation / test (spec §2).

Spec §2, in order of precedence:

1. "Reserve Mol1, historical covalent programs and their known series/publications first,
   including all known references."
2. "Reserve intervention cases by scientific eligibility before tuning."
3. "Reserve near 75/10/15 percent train/validation/test by paper with fixed seed 20261222."
4. "Integrity outranks exact percentages."

Point 4 is the one with teeth: the assignment never splits a component to hit a target, and the
report states the achieved sizes and whether the forced reservations distorted representativeness.

The split is frozen before any fitting. Test conditions, objectives and filters must never be
chosen using test predictions -- nothing in this module reads a prediction.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

SEED = 20261222
TARGET = {"train": 0.75, "validation": 0.10, "test": 0.15}


@dataclass
class SplitResult:
    assignment: Dict[str, str]                 # paper_id -> partition
    component_of: Dict[str, int]               # paper_id -> component index
    forced: Dict[str, str] = field(default_factory=dict)   # paper_id -> reservation reason
    report: dict = field(default_factory=dict)

    def papers_in(self, part: str) -> Set[str]:
        return {p for p, v in self.assignment.items() if v == part}


def _component_sort_key(comp: Set[str]) -> tuple:
    """Deterministic, content-addressed order, independent of input iteration order."""
    h = hashlib.sha256("|".join(sorted(comp)).encode()).hexdigest()
    return (-len(comp), h)


def assign_split(
    components: Sequence[Set[str]],
    reserved_test: Optional[Dict[str, str]] = None,
    reserved_val: Optional[Dict[str, str]] = None,
    seed: int = SEED,
    target: Optional[Dict[str, float]] = None,
) -> SplitResult:
    """Greedy largest-first assignment of whole components.

    ``reserved_test`` maps a paper to the reason it must be held out (Mol1, a historical covalent
    program, an intervention case). The component containing such a paper goes to test entire --
    that is the point of a component. A component carrying conflicting reservations (one paper
    reserved for test, another for validation) resolves to test, and the conflict is reported
    rather than silently dropped.

    Components are filled largest-first into whichever partition is furthest below its target, so
    one oversized component cannot push a small partition to zero.
    """
    target = dict(target or TARGET)
    reserved_test = dict(reserved_test or {})
    reserved_val = dict(reserved_val or {})

    comps = sorted((set(c) for c in components), key=_component_sort_key)
    n_papers = sum(len(c) for c in comps)
    rng = random.Random(seed)

    assignment: Dict[str, str] = {}
    component_of: Dict[str, int] = {}
    forced: Dict[str, str] = {}
    conflicts: List[dict] = []
    counts = {k: 0 for k in target}

    # pass 1: components carrying a reservation
    pending: List[Set[str]] = []
    for idx, comp in enumerate(comps):
        for p in comp:
            component_of[p] = idx
        t_hits = {p: reserved_test[p] for p in comp if p in reserved_test}
        v_hits = {p: reserved_val[p] for p in comp if p in reserved_val}
        if t_hits and v_hits:
            conflicts.append({
                "component": idx,
                "size": len(comp),
                "test_reasons": sorted(set(t_hits.values())),
                "validation_reasons": sorted(set(v_hits.values())),
                "resolved_to": "test",
            })
        if t_hits:
            for p in comp:
                assignment[p] = "test"
            counts["test"] += len(comp)
            forced.update(t_hits)
        elif v_hits:
            for p in comp:
                assignment[p] = "validation"
            counts["validation"] += len(comp)
            forced.update(v_hits)
        else:
            pending.append(comp)

    # pass 2: everything else, largest-first into the most-starved partition
    rng.shuffle(pending)                      # tie-break only; order below is by deficit
    pending.sort(key=_component_sort_key)
    for comp in pending:
        deficits = {
            k: target[k] * n_papers - counts[k] for k in target
        }
        part = max(sorted(deficits), key=lambda k: deficits[k])
        for p in comp:
            assignment[p] = part
        counts[part] += len(comp)

    achieved = {k: (counts[k] / n_papers if n_papers else 0.0) for k in counts}
    distorted = {
        k: abs(achieved[k] - target[k]) > 0.05 for k in target
    }
    report = {
        "seed": seed,
        "n_papers": n_papers,
        "n_components": len(comps),
        "counts": dict(counts),
        "achieved_fractions": {k: round(v, 4) for k, v in achieved.items()},
        "target_fractions": target,
        "deviation_over_5pp": distorted,
        "n_forced_reservations": len(forced),
        "forced_reasons": _reason_counts(forced),
        "reservation_conflicts": conflicts,
        "largest_component": len(comps[0]) if comps else 0,
        "note": (
            "Whole components are assigned; no component is split to hit a target. "
            "Integrity outranks exact percentages (spec section 2). Any partition flagged in "
            "deviation_over_5pp is a reported distortion, not a bug to tune away."
        ),
    }
    return SplitResult(assignment, component_of, forced, report)


def _reason_counts(forced: Dict[str, str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in forced.values():
        out[r] = out.get(r, 0) + 1
    return out


def verify_no_leakage(
    split: SplitResult,
    pair_rows,
) -> dict:
    """Post-hoc check that the partitions really are disjoint in molecular terms.

    Re-derives, from the assignment actually produced, whether any parent or product key appears
    in more than one partition. A clean group graph should make this vacuous -- which is exactly
    why it is worth asserting separately: it catches an edge the graph builder failed to add.
    """
    from collections import defaultdict

    parent_parts: Dict[str, Set[str]] = defaultdict(set)
    product_parts: Dict[str, Set[str]] = defaultdict(set)
    all_parts: Dict[str, Set[str]] = defaultdict(set)
    unassigned = 0

    for r in pair_rows:
        part = split.assignment.get(r.get("paper_id"))
        if part is None:
            unassigned += 1
            continue
        if r.get("parent_key"):
            parent_parts[r["parent_key"]].add(part)
            all_parts[r["parent_key"]].add(part)
        if r.get("product_key"):
            product_parts[r["product_key"]].add(part)
            all_parts[r["product_key"]].add(part)

    parent_cross = {k: sorted(v) for k, v in parent_parts.items() if len(v) > 1}
    product_cross = {k: sorted(v) for k, v in product_parts.items() if len(v) > 1}
    any_cross = {k: sorted(v) for k, v in all_parts.items() if len(v) > 1}

    return {
        "rows_with_unassigned_paper": unassigned,
        "parents_in_multiple_partitions": len(parent_cross),
        "products_in_multiple_partitions": len(product_cross),
        "molecules_in_multiple_partitions_any_role": len(any_cross),
        "clean": not any_cross,
        "examples": dict(list(any_cross.items())[:5]),
    }


def write_split(split: SplitResult, path: str) -> None:
    payload = {
        "report": split.report,
        "forced": split.forced,
        "assignment": split.assignment,
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
