#!/usr/bin/env python3
"""DELIVERABLE D: the plan-conditioning condition manifest, prepared and NOT launched.

Conditions as the user named them -- reference, autonomous, shuffled, EMPTY, paraphrased,
conflicting -- plus cross_parent, with matched queries, controlled seeds and a product-revealing
text check.

`empty` IS INCLUDED BECAUSE THE USER ASKED FOR IT, AND ITS CONFOUND TRAVELS IN THE CELL RATHER THAN
BEING OMITTED. M3-M is trained always to receive a plan, so an empty-plan prompt is OUT OF
DISTRIBUTION: a degradation there cannot separate "the plan matters" from "the prompt is
malformed". That is not a reason to drop the condition, it is a reason to report what it can and
cannot support beside its number.

M1 IS THE IN-DISTRIBUTION NO-PLAN REFERENCE AND IT IS A DIFFERENT ARM, NOT A CONDITION. It is
trained for exactly the no-plan input shape, its 381-query stream is already on disk, and it costs
no GPU. Recording it as a condition of M3-M would be wrong in a way a reader cannot detect from the
numbers, so it carries `is_separate_arm: true` and its own row.

ONLY M3-M TAKES THE PLAN AS AN INPUT. Derived from TASK_SPECS through `task_accepts_plan`, never a
hand-written list: a derived rule has twice caught an arm nobody remembered. A plan swap on M1, M2
or M3-R is vacuous by construction and returns a clean null that reads as "reasoning does nothing".

THE NULL IS A DERANGEMENT, NOT A RESAMPLE. A resample leaves fixed points, so some records hold
their own plan while being counted as the null, which dilutes it toward the real condition.

THE FLOOR IS AN ARM, NOT A NUMBER: reference against reference at a different sampling seed. A
paired within-query difference has no threshold without it, and the unpaired across-category null
measured elsewhere must NOT be imported -- it would be set wrongly high and reject a real effect.
"""
import argparse
import importlib.util
import json
import os
import re
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))), "src"))

from sarsmith_model.plan_intervention import MODES, task_accepts_plan  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

#: condition -> (how it is produced, needs_generation, note)
CONDITIONS = {
    "reference":   ("plan_intervention MODES.real", True,
                    "the gold plan, rendered byte-identical to the unintervened prompt"),
    "autonomous":  ("the ordinary M3 chain", False,
                    "ALREADY ON DISK: the arm generates its own plan, no GPU needed"),
    "shuffled":    ("plan_intervention MODES.shuffled", True,
                    "a DERANGEMENT: no record keeps its own plan"),
    "cross_parent": ("plan_intervention MODES.cross_parent", True,
                     "guarantees a DIFFERENT PARENT, which shuffled does not"),
    "empty":       ("NO MODE EXISTS -- must be built", True,
                    "OUT OF DISTRIBUTION: M3-M is trained always to receive a plan, so a "
                    "degradation here cannot separate 'the plan matters' from 'the prompt is "
                    "malformed'. Report M1 beside it as the in-distribution no-plan reference."),
    "paraphrased": ("interventions.reasoning PARAPHRASE", True,
                    "THE CONTROL. Without it a score change could just mean the text changed. "
                    "Its coverage caps the interpretable experiment."),
    "conflicting": ("interventions.reasoning CONFLICTING_PREMISE", True,
                    "a premise that contradicts the parent's own SAR"),
    "reference_replicate": ("MODES.real at a DIFFERENT sampling seed", True,
                            "THE FLOOR, and NOT optional: a paired difference has no threshold "
                            "without real-vs-real. Never drop this to save time."),
}

TOKEN = re.compile(r"[A-Za-z0-9@+\-\[\]()=#$%/\\.]{8,}")

#: Sentence punctuation that is ALSO legal in SMILES, so it cannot simply be excluded from the
#: token class -- it has to be peeled off and the original still tried.
_TRAILING = ".,;:)"


def _candidates(tok):
    """The token as written, then with trailing sentence punctuation peeled off."""
    out, cur = [tok], tok
    while cur and cur[-1] in _TRAILING:
        cur = cur[:-1]
        if len(cur) >= 8:
            out.append(cur)
    return out


def product_revealing(text, product, references):
    """Does the plan text REVEAL the answer? Checked by PARSING, not by a regex.

    A SMILES-shaped regex alone is useless here: on the frozen 100 it flagged 6 of 1000 plan
    fields and every one was a false positive -- "CYP3A4-mediated", "BRD4-binding",
    "5-dihydro-1H-imidazole". Protein names and IUPAC fragments look like SMILES to a character
    class. Only an RDKit parse plus a canonical comparison separates a disclosed structure from a
    target name.
    """
    targets = set()
    for s in [product] + list(references or []):
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            targets.add(Chem.MolToSmiles(m))
    if not targets:
        return {"checked": False, "reason": "no parseable product or reference to compare against"}
    hits = []
    for tok in TOKEN.findall(text or ""):
        # TRAILING PUNCTUATION IS PART OF THE TOKEN AND BREAKS THE PARSE. '.' and ')' are legal
        # SMILES characters, so they are in the character class, and a SMILES ending a sentence
        # arrives as "...C(O)=O." which RDKit refuses. The first version therefore MISSED any
        # structure disclosed at the end of a sentence -- and it reported 0 of 500 on the real
        # panel, which would have been a false negative rather than a clean result. Try the token
        # as written first, then with trailing sentence punctuation peeled off one character at a
        # time, so a genuinely disconnected SMILES ending in '.' is still tested as written.
        for cand in _candidates(tok):
            m = Chem.MolFromSmiles(cand)
            if m is None or m.GetNumHeavyAtoms() < 6:
                continue
            if Chem.MolToSmiles(m) in targets:
                hits.append(cand)
                break
    return {"checked": True, "n_targets": len(targets), "revealed": bool(hits), "tokens": hits[:3]}


def build(frozen, panel, arm_rows, task="M3-M"):
    if not task_accepts_plan(task):
        raise SystemExit(
            "REFUSED: task %r does not take the plan as an INPUT, so every plan condition is "
            "vacuous by construction and would return a clean null reading as 'reasoning does "
            "nothing'. Derived from TASK_SPECS, not a list." % task)
    qids = list(frozen["query_ids"])
    by_q = {r["query_id"]: r for r in arm_rows}
    reveal = {"checked": 0, "revealed": 0, "unparseable_targets": 0, "examples": []}
    for q in qids:
        r = by_q.get(q)
        if not r:
            continue
        refs = (panel.get(q) or {}).get("direct") or []
        if isinstance(refs, dict):
            refs = list(refs.values())
        refs = [x if isinstance(x, str) else (x or {}).get("smiles") for x in refs]
        for p in (r.get("plans") or []):
            text = " ".join(filter(None, [p.get("hypothesis"), p.get("strategy")]))
            prod = None
            res = product_revealing(text, prod, [x for x in refs if x])
            if not res.get("checked"):
                reveal["unparseable_targets"] += 1
                continue
            reveal["checked"] += 1
            if res["revealed"]:
                reveal["revealed"] += 1
                if len(reveal["examples"]) < 3:
                    reveal["examples"].append({"query_id": q, "tokens": res["tokens"]})
    conds = {}
    for name, (how, needs_gen, note) in CONDITIONS.items():
        conds[name] = {
            "produced_by": how, "needs_generation": needs_gen, "note": note,
            # Every condition is an M3-M condition by construction; M1 is a separate ARM and is
            # recorded under `separate_arm_not_a_condition`. An `if name == ...` branch here would
            # be unreachable, and a branch that cannot fire is not a guard.
            "arm": task,
            "n_queries": len(qids),
        }
    conds["empty"]["confound"] = CONDITIONS["empty"][2]
    return {
        "deliverable": "D",
        "task": task,
        "task_accepts_plan": True,
        "derived_from": "TASK_SPECS via task_accepts_plan -- not a hand-written arm list",
        "panel_id": frozen.get("panel_id"),
        "query_ids_sha256": frozen.get("query_ids_sha256"),
        "n_queries": len(qids),
        "matched_queries": True,
        "seed_policy": (
            "derive_seed EXCLUDES the condition id, so matched arms differ by their prompt and by "
            "nothing else. Verified by reading the function, not recalled: inference.derive_seed "
            "returns an identical seed across conditions while the baselines tree's "
            "attempt_rng_seed deliberately does the opposite."),
        "null_policy": "DERANGEMENT, never a resample -- a resample leaves fixed points",
        "floor": ("reference_replicate: reference vs reference at a different sampling seed. "
                  "NOT optional and NOT a condition to drop for time. The unpaired "
                  "across-category null must not be imported into this paired design."),
        "separate_arm_not_a_condition": {
            "arm": "M1",
            "role": "the IN-DISTRIBUTION no-plan reference, trained for exactly that input shape",
            "needs_generation": False,
            "why_not_a_condition": (
                "recording it as a condition of M3-M would read as a fifth condition of the same "
                "arm, which a reader cannot detect from the numbers"),
            "stream_on_disk": "data/baselines/e2dev_m1/PANEL_M1_E2Dev.json (381 queries)",
        },
        "conditions": conds,
        "product_revealing_check": reveal,
        "product_revealing_method": (
            "RDKit parse of every >=8-char token, canonicalised and compared against the query's "
            "references; a regex alone flagged 6 of 1000 fields on this panel and all 6 were "
            "protein names or IUPAC fragments"),
        "generation_state": "PREPARED, NOT LAUNCHED -- no GPU slot is cleared for this lane",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scoring-panel", required=True)
    ap.add_argument("--arm", required=True, help="the M3 chain stream, for the source plans")
    ap.add_argument("--task", default="M3-M")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen = json.load(open(a.frozen))
    if "query_ids" not in frozen:
        print("REFUSED: %s carries no 'query_ids'; keys present: %s"
              % (a.frozen, sorted(frozen.keys())), file=sys.stderr)
        return 3
    panel = json.load(open(a.scoring_panel))
    rows = json.load(open(a.arm))["rows"]
    out = build(frozen, panel, rows, task=a.task)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print("DELIVERABLE D for %s over %d queries (panel %s)"
          % (out["task"], out["n_queries"], out["panel_id"]))
    for name, c in sorted(out["conditions"].items()):
        print("  %-20s generation=%-5s %s" % (name, c["needs_generation"], c["note"][:70]))
    print("  [separate ARM] M1 -- %s" % out["separate_arm_not_a_condition"]["role"][:60])
    rv = out["product_revealing_check"]
    print("  product-revealing: %d of %d plan texts reveal a reference structure "
          "(unparseable targets: %d)" % (rv["revealed"], rv["checked"], rv["unparseable_targets"]))
    print("  wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
