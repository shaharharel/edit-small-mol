#!/usr/bin/env python3
"""Separate PLAN-level reasoning quality from ATTEMPT-level execution.

WHY THE FIVE-CLASS TABLE CANNOT DO THIS. `classify` decides on two independent facts:

    proposes  = the reasoning text states an OPERATION   -- depends ONLY on the text
    same      = the product equals the parent            -- depends ONLY on the molecules

and then crosses them into four classes. So a per-ATTEMPT class distribution weights each plan by
HOW MANY PRODUCTS IT GENERATED: M3 emits 5 plans and 10 products per plan, so one plan's reasoning
is counted ten times and an arm that happened to produce more products per plan would show a
differently-shaped reasoning profile for no reasoning-related reason.

THE DECOMPOSITION IS THEREFORE CLEANER THAN THE CLASSES:

    PLAN level     one row per UNIQUE reasoning unit. Does the rationale state an operation?
                   The molecules are not consulted.
    ATTEMPT level  one row per generated product. Did the molecule change?
                   The reasoning is not consulted.

Both are reported with their own denominators, and they are NOT combined into a single rate.

THE UNIT IS TASK-DEPENDENT, and for a DIRECT arm the two coincide. A chain arm has a plan index, so
its unique reasoning units are genuinely fewer than its attempts; a direct arm emits its reasoning
inside each attempt, so there is no plan to deduplicate to and the plan-level denominator is the
count of VERBATIM-DISTINCT rationales. That is reported as `unit_coincides_with_attempt: true`
rather than silently presenting an attempt count as a plan count.
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "reasoning_consistency", os.path.join(HERE, "reasoning_consistency.py"))
_rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rc)
_sspec = importlib.util.spec_from_file_location(
    "structural_strategy_check", os.path.join(HERE, "structural_strategy_check.py"))
_ssc = importlib.util.module_from_spec(_sspec)
_sspec.loader.exec_module(_ssc)


def analyse(rows, label, parent_of, keep=None):
    plans = {}                      # (query_id, plan_index) or (query_id, text) -> text
    chain = False
    n_attempts = 0
    changed = unchanged = unknown_parent = 0
    for r in rows:
        q = r.get("query_id")
        if keep is not None and q not in keep:
            continue
        parent = parent_of.get(q)
        for att in (r.get("attempts") or []):
            n_attempts += 1
            # ---- ATTEMPT level: the molecules only.
            # Shared reader: reading product_canonical alone returns a clean ZERO on an arm whose
            # molecules live in untagged_canonical (M0-Y: 0 of 1600 tagged, 1382 untagged).
            prod, _prod_field = _rc.product_of(att)
            if not parent or not prod:
                unknown_parent += 1
            elif prod == parent:
                unchanged += 1
            else:
                changed += 1
            # ---- PLAN level: the text only.
            planned = _rc.plan_reasoning(r, att)
            if planned:
                chain = True
                plans[(q, att.get("plan_index"))] = planned
            else:
                rt = _rc.reasoning_text(str(att.get("raw_text") or ""))
                if rt.strip():
                    plans[(q, rt.strip())] = rt.strip()

    states_op = generic = neither = 0
    for text in plans.values():
        if _rc.EDIT_VERB.search(text):
            states_op += 1
        elif _rc.GENERIC.search(text):
            generic += 1
        else:
            neither += 1
    n_plans = len(plans)
    scored = changed + unchanged
    return {
        "arm": label,
        "unit_coincides_with_attempt": not chain,
        "unit_note": ("a chain arm deduplicates to its plan index; a DIRECT arm has no plan, so the "
                      "plan-level denominator is the count of VERBATIM-DISTINCT rationales and the "
                      "two levels nearly coincide -- stated rather than presented as a plan count"),
        "plan_level_reasoning_quality": {
            "n_unique_reasoning_units": n_plans,
            "states_an_operation": states_op,
            "generic_marker_only": generic,
            "neither": neither,
            "pct_states_an_operation": (100.0 * states_op / n_plans) if n_plans else None,
            "measures": "the TEXT only; the molecules are not consulted",
            "upper_bound_note": ("`states_an_operation` is a LOWER bound: the edit-verb lexicon "
                                 "omits vary/fill/constrain/use/select/rigidify, which are genuine "
                                 "operations, so emptiness is overstated here as elsewhere"),
        },
        "attempt_level_execution": {
            "n_attempts": n_attempts,
            "n_scored": scored,
            "changed": changed,
            "unchanged_parent_copy": unchanged,
            "parent_or_product_absent": unknown_parent,
            "pct_changed": (100.0 * changed / scored) if scored else None,
            "measures": "the MOLECULES only; the reasoning is not consulted",
        },
        "amplification": {
            "attempts_per_unique_reasoning_unit": (round(n_attempts / n_plans, 2)
                                                   if n_plans else None),
            "why_it_matters": ("a per-ATTEMPT class distribution weights each plan by how many "
                               "products it generated; at this factor one plan's reasoning is "
                               "counted that many times"),
        },
        "not_combined": ("the two levels are NOT multiplied or averaged into one rate: a rationale "
                         "that states an operation and a molecule that changed are independent "
                         "facts, and crossing them is what the five-class table already does"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--scoring-panel", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--restrict-to")
    g.add_argument("--all-queries", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    panel = json.load(open(a.scoring_panel))
    parent_of = _ssc.parents_from_panel(panel)
    if not any(parent_of.values()):
        print("REFUSED: the scoring panel yielded no parent SMILES, so every attempt-level cell "
              "would be 'parent absent'. E1Dev keeps the parent in its INPUTS file.",
              file=sys.stderr)
        return 5
    keep = None
    if a.restrict_to:
        keep = set(json.load(open(a.restrict_to))["query_ids"])

    out = {"arms": {}, "scope": a.restrict_to or "ALL_QUERIES (explicit, not defaulted)",
           "parents_resolved": sum(1 for v in parent_of.values() if v)}
    for spec in a.arm:
        label, path = spec.split("=", 1)
        rows = json.load(open(path))
        rows = rows.get("rows", rows) if isinstance(rows, dict) else rows
        out["arms"][label] = analyse(rows, label, parent_of, keep)

    print("PLAN-LEVEL reasoning quality vs ATTEMPT-LEVEL execution (reported SEPARATELY)")
    print(f"  {'arm':12s} {'units':>7s} {'states op':>16s} {'attempts':>9s} {'changed':>16s} "
          f"{'att/unit':>9s}")
    for k, v in out["arms"].items():
        p, e, am = (v["plan_level_reasoning_quality"], v["attempt_level_execution"],
                    v["amplification"])
        sop = (f"{p['states_an_operation']}/{p['n_unique_reasoning_units']} "
               f"{p['pct_states_an_operation']:.1f}%") if p["pct_states_an_operation"] is not None \
            else "not_exam"
        chg = (f"{e['changed']}/{e['n_scored']} {e['pct_changed']:.1f}%"
               if e["pct_changed"] is not None else "not_exam")
        print(f"  {k:12s} {p['n_unique_reasoning_units']:7d} {sop:>16s} {e['n_attempts']:9d} "
              f"{chg:>16s} {str(am['attempts_per_unique_reasoning_unit']):>9s}")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
