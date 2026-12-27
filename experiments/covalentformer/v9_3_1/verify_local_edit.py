#!/usr/bin/env python3
"""Structurally VERIFIED POSITIVE examples: is the claimed feature in the part that CHANGED?

WHY THIS EXISTS. The judge pilot's first calibration set was 19 structurally REFUTED cases and
nothing else, so a judge that always answers "no" scores 19 of 19 and passes. That is a
non-vacuity failure in the pass criterion itself -- the same shape as a guard whose failing branch
is unreachable, in a measurement design rather than in code. A calibration set needs cases with a
known POSITIVE answer, and they have to be established structurally rather than by reading the
sentence, or the calibration inherits the judgement it is meant to test.

WHY THE EXISTING `CONSISTENT_NOT_ESTABLISHED` BUCKET CANNOT SUPPLY THEM. That verdict means a
GLOBAL count moved the claimed way, which is necessary and not sufficient: a molecule can gain a
nitrogen somewhere while the edit the sentence described happened elsewhere, or not at all. Using
those as positives would label unverified cases as ground truth.

WHAT THIS ADDS. The maximum common substructure between parent and product localises the edit. The
atoms of the product outside the MCS match are the ADDED part; the parent's unmatched atoms are the
REMOVED part. A claim is VERIFIED only when the claimed feature is present in the added part --
which is a genuinely local statement, not a count.

WHAT IT STILL CANNOT DO, stated because the calibration set must not overclaim: a claim that names
a POSITION ("at the para position", "on the left-hand ring") is verified here only as to its
FEATURE. Position-level correspondence remains out of reach without a chemist, so claims carrying a
positional qualifier are reported separately and are not offered as clean positives.

An MCS that times out is reported as TIMED OUT, never folded in as a failure to verify.
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_ssc = _load("structural_strategy_check", "structural_strategy_check.py")
_rc = _load("reasoning_consistency", "reasoning_consistency.py")

from rdkit import Chem, RDLogger                                        # noqa: E402
from rdkit.Chem import rdFMCS                                          # noqa: E402

RDLogger.DisableLog("rdApp.*")

MCS_TIMEOUT_S = 5

#: Claims whose feature can be LOCALISED in the added fragment. `size_*` is deliberately excluded:
#: the global heavy-atom count already is the local measure there, so localisation adds nothing and
#: pretending otherwise would dress a global check as a local one.
LOCALISABLE = {
    "nitrogen_introduced": lambda syms: "N" in syms,
    "halogen_introduced": lambda syms: bool(syms & {"F", "Cl", "Br", "I"}),
    "ring_count_increase": None,       # handled separately: needs ring membership, not symbols
}

#: A positional qualifier means the FEATURE can be verified and the POSITION cannot.
POSITION_WORDS = ("para", "meta", "ortho", "position", "left-hand", "right-hand", "c3", "c5",
                  "c9", "terminal", "distal", "proximal", "alpha", "beta")


def localise(parent_smi, product_smi):
    """-> (added_symbols, added_is_ring, status). Status is OK / UNPARSEABLE / TIMEOUT."""
    p, q = Chem.MolFromSmiles(parent_smi), Chem.MolFromSmiles(product_smi)
    if p is None or q is None:
        return None, None, "UNPARSEABLE"
    res = rdFMCS.FindMCS([p, q], timeout=MCS_TIMEOUT_S,
                         ringMatchesRingOnly=True, completeRingsOnly=False)
    if res.canceled:
        return None, None, "TIMEOUT"
    patt = Chem.MolFromSmarts(res.smartsString) if res.smartsString else None
    if patt is None:
        return None, None, "UNPARSEABLE"
    match = q.GetSubstructMatch(patt)
    if not match:
        return None, None, "UNPARSEABLE"
    matched = set(match)
    added = [a for a in q.GetAtoms() if a.GetIdx() not in matched]
    return ({a.GetSymbol() for a in added},
            any(a.IsInRing() for a in added),
            "OK")


def verify(text, parent_smi, product_smi):
    """-> dict. VERIFIED_POSITIVE only when the claimed feature sits in the ADDED part."""
    # `claims_in` returns a TUPLE (found, blockers) -- two LISTS. Iterating the tuple yields the
    # lists themselves, which is the second tuple-return trap of the day in this codebase after
    # `classify`; both came from reusing a function without reading its signature.
    found, blockers = _ssc.claims_in(text)
    claims = [c for c in found if c in LOCALISABLE]
    if not claims:
        return {"verdict": "NO_LOCALISABLE_CLAIM", "claims": []}
    if blockers:
        # The text also carries a marker that puts it out of structural reach (bioisosterism, a
        # vague position, a physchem rationale). A clean calibration POSITIVE must not carry one.
        return {"verdict": "BLOCKED_BY_UNDECIDABLE_MARKER", "claims": claims,
                "blockers": blockers}
    syms, added_ring, status = localise(parent_smi, product_smi)
    if status != "OK":
        return {"verdict": f"MCS_{status}", "claims": claims,
                "note": "an MCS that did not complete is an ABSENT measurement, not a failure"}
    per = {}
    for c in claims:
        if c == "ring_count_increase":
            per[c] = bool(added_ring)
        else:
            per[c] = bool(LOCALISABLE[c](syms))
    positional = [w for w in POSITION_WORDS if w in text.lower()]
    _ = blockers
    if all(per.values()):
        return {"verdict": ("VERIFIED_POSITIVE" if not positional
                            else "VERIFIED_FEATURE_POSITION_UNVERIFIED"),
                "claims": claims, "per_claim": per, "added_symbols": sorted(syms),
                "positional_qualifiers": positional}
    return {"verdict": "NOT_LOCALISED", "claims": claims, "per_claim": per,
            "added_symbols": sorted(syms), "positional_qualifiers": positional}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, metavar="LABEL=PATH")
    ap.add_argument("--scoring-panel", required=True)
    ap.add_argument("--restrict-to", default=None)
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    label, path = a.arm.split("=", 1)
    rows = json.load(open(path))
    rows = rows.get("rows", rows) if isinstance(rows, dict) else rows
    parent_of = _ssc.parents_from_panel(json.load(open(a.scoring_panel)))
    if not parent_of:
        print("REFUSED: 0 parents resolved; every structural verdict would be vacuous.",
              file=sys.stderr)
        return 5
    keep = None
    if a.restrict_to:
        keep = set(json.load(open(a.restrict_to))["query_ids"])

    tally = collections.Counter()
    cases = []
    for r in rows:
        q = r.get("query_id")
        if keep is not None and q not in keep:
            continue
        parent = parent_of.get(q)
        if not parent:
            continue
        for att in (r.get("attempts") or []):
            prod = att.get("product_canonical") or att.get("product_raw")
            if not prod:
                continue
            text = _ssc._claim_text(r, att, "strategy")
            if not text:
                continue
            v = verify(text, parent, prod)
            tally[v["verdict"]] += 1
            if v["verdict"].startswith("VERIFIED") and (
                    a.max_cases is None or len(cases) < a.max_cases):
                cases.append({"query_id": q, "attempt_index": att.get("attempt_index"),
                              "parent_smiles": parent, "product_smiles": prod,
                              "strategy_text": text, **v})

    out = {"arm": label, "verdicts": dict(tally.most_common()), "verified_cases": cases,
           "mcs_timeout_seconds": MCS_TIMEOUT_S,
           "localisable_claims": sorted(LOCALISABLE),
           "what_this_does_not_do": (
               "a positional claim is verified as to its FEATURE only; position-level "
               "correspondence needs a chemist and is reported as a separate verdict"),
           "why_global_counts_are_insufficient": (
               "CONSISTENT_NOT_ESTABLISHED means a GLOBAL count moved the claimed way, which a "
               "molecule can satisfy while the described edit happened elsewhere; only the "
               "MCS-localised added fragment makes the claim a local statement")}
    print(f"LOCAL EDIT VERIFICATION -- {label}")
    for k, v in tally.most_common():
        print(f"  {k:42s} {v:6d}")
    print(f"  -> clean positives available for calibration: "
          f"{tally['VERIFIED_POSITIVE']}")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
