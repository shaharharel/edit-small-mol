#!/usr/bin/env python3
"""A blinded human/judge review packet for reasoning assessment.

BLINDING IS MECHANICAL HERE, NOT PROMISED. The packet file is written without any arm label, and
the code->arm key goes to a SEPARATE file the packet never references. A test asserts that no arm
name occurs anywhere in the packet's bytes. If a pipeline can see which arm produced a completion
while scoring it, the blinding is a claim rather than a property.

A ONE-ARM PACKET IS NOT BLIND AND SAYS SO. With a single arm every blind code maps to the same
arm, so the code is decorative. The packet records `blinding_effective: false` with the reason
rather than carrying a blinding claim it cannot support. It is still worth producing: the class
2-vs-3 split is a WITHIN-arm judgement that needs no cross-arm blinding.

THE RUBRIC IS EXPLICIT AND ITS ITEMS ARE SEPARATE. Four judgements, each answerable from the case
alone, none a composite. Composites were removed from this project's cohort evaluation once before
and must not come back: a single "quality" score cannot be audited, and averaging plausibility with
grounding hides which one moved.

CALIBRATION ITEMS ARE PLANTED AND THEIR ANSWERS ARE WITHHELD FROM THE PACKET. Two kinds:
  - a PARENT-COPY case, where the product equals the parent: `edit_performed` must be `no`.
  - a verbatim DUPLICATE of another case, to measure within-reviewer consistency.
Their expected answers live only in the key file. A reviewer who fails these has not calibrated,
and without them a reviewer's agreement rate has no denominator -- the same reason the duplicate
reading round exists upstream, where single-reader disagreement was 100% omission and 0%
fabrication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

#: Declared before any case is drawn.
PACKET_SEED = 20261227

RUBRIC = [
    {"id": "plausibility",
     "question": "Is the edit the rationale PROPOSES a chemically sensible thing to try for the "
                 "stated objective?",
     "options": ["yes", "no", "cannot_tell"],
     "note": "Judge the PROPOSAL, not the product. A sensible proposal badly executed is still "
             "yes here; the execution is a separate item."},
    {"id": "edit_performed",
     "question": "Was the edit the rationale proposed the edit actually made to the molecule?",
     "options": ["yes", "no", "no_edit_proposed", "cannot_tell"],
     "note": "THIS IS THE CLASS 2 vs 3 SPLIT. It is the item that cannot be derived from the "
             "artifact and is the reason this packet exists."},
    {"id": "objective_alignment",
     "question": "Does the rationale address the objective it was given, as opposed to a generic "
                 "medicinal-chemistry goal?",
     "options": ["addresses_it", "generic_only", "contradicts_it", "cannot_tell"]},
    {"id": "specificity",
     "question": "Does the rationale name a specific structural feature of THIS molecule, or "
                 "would it apply unchanged to many unrelated compounds?",
     "options": ["specific_to_this_molecule", "would_apply_broadly", "cannot_tell"]},
]


class PacketError(RuntimeError):
    pass


def blind_code(arm: str, query_id: str, idx: int) -> str:
    return "C" + hashlib.sha256(f"{PACKET_SEED}|{arm}|{query_id}|{idx}".encode()).hexdigest()[:10]


def build(sources, n_per_arm: int, parent_copies=None):
    """`sources` maps arm label -> list of case dicts (query_id, reasoning, parent, product).

    `parent_copies` maps arm -> a case whose product EQUALS its parent, used to plant the
    calibration item with a known answer. The 2-vs-3 pool cannot supply one: it holds only cases
    where the molecule CHANGED, so a parent copy is class 1 by construction and lives in a
    different sample. Drawing the calibration item from the same pool would have silently planted
    nothing, which is why it is a separate argument rather than a search.
    """
    if not sources:
        raise PacketError("no arm supplied: a packet over zero arms is not a packet")
    rng = random.Random(PACKET_SEED)
    cases, key = [], {}

    for arm in sorted(sources):
        drawn = sorted(sources[arm], key=lambda c: c["query_id"])[:n_per_arm]
        if not drawn:
            raise PacketError(f"{arm} contributed no case; an arm with no cases must not be "
                              f"silently dropped from a packet that names it")
        for i, c in enumerate(drawn):
            code = blind_code(arm, c["query_id"], i)
            cases.append({"case_id": code, "reasoning": c.get("reasoning"),
                          "parent_smiles": c.get("parent"), "product_smiles": c.get("product")})
            key[code] = {"arm": arm, "query_id": c["query_id"], "kind": "case"}

    # CALIBRATION: a parent-copy case, expected `edit_performed = no`.
    planted = 0
    for arm in sorted(parent_copies or {}):
        c = parent_copies[arm]
        if not (c.get("parent") and c.get("parent") == c.get("product")):
            raise PacketError(
                f"{arm}'s calibration case is not a parent copy (parent != product); planting it "
                f"would give the key an expected answer the case does not support")
        code = blind_code("CAL", c["query_id"], 900)
        cases.append({"case_id": code, "reasoning": c.get("reasoning"),
                      "parent_smiles": c["parent"], "product_smiles": c["product"]})
        key[code] = {"arm": arm, "query_id": c["query_id"], "kind": "calibration_parent_copy",
                     "expected": {"edit_performed": "no"},
                     "why": "the product IS the parent, so no proposed edit was performed"}
        planted += 1
        break

    # CALIBRATION: a verbatim duplicate, for within-reviewer consistency.
    dup = None
    if cases:
        src = cases[rng.randrange(min(len(cases), max(1, n_per_arm)))]
        code = blind_code("DUP", src["case_id"], 901)
        dup = dict(src); dup["case_id"] = code
        cases.append(dup)
        key[code] = {"kind": "calibration_duplicate", "duplicate_of": src["case_id"],
                     "why": "same case twice under different codes; a reviewer answering them "
                            "differently has not calibrated"}

    rng.shuffle(cases)

    n_arms = len(sources)
    packet = {
        "packet_id": f"REASONING_REVIEW_{len(cases)}cases_v1",
        "seed": PACKET_SEED,
        "n_cases": len(cases),
        "rubric": RUBRIC,
        "blinding_effective": n_arms >= 2,
        "blinding_note": (
            "arm labels are absent from this file and the code->arm key is a separate artifact"
            if n_arms >= 2 else
            "ONE ARM ONLY: every blind code maps to the same arm, so the code is decorative and "
            "this packet carries NO cross-arm blinding claim. Within-arm judgements (the class "
            "2-vs-3 split) remain valid."),
        "calibration_items_planted": planted + (1 if dup else 0),
        "calibration_note": "expected answers are withheld from this file and live only in the key",
        "instructions": (
            "Answer every rubric item for every case from the case alone. Do not infer which "
            "system produced a case. `cannot_tell` is a real answer and is preferred over a guess."),
        "cases": cases,
    }
    return packet, key


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--consistency", action="append", required=True, metavar="ARM=PATH",
                    help="a reasoning-consistency artifact; its 2_vs_3_manual_split_sample is "
                         "the case pool")
    ap.add_argument("--n-per-arm", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key-out", required=True)
    a = ap.parse_args()

    sources, parent_copies = {}, {}
    for spec in a.consistency:
        arm, _, path = spec.partition("=")
        if not os.path.exists(path):
            print(f"REFUSED: no artifact at {path}", file=sys.stderr)
            return 3
        d = json.load(open(path))
        rs = (d.get("review_sample") or {}).get(arm)
        if rs is None:
            print(f"REFUSED: {path} carries no review_sample for {arm!r}; arms present: "
                  f"{sorted((d.get('review_sample') or {}).keys())}", file=sys.stderr)
            return 3
        pool = rs.get("2_vs_3_manual_split_sample") or []
        if not pool:
            print(f"REFUSED: {arm} has an EMPTY 2_vs_3_manual_split_sample. An arm that emits no "
                  f"reasoning has no case to review and must not be given an empty packet slot; "
                  f"keys present: {sorted(rs.keys())}", file=sys.stderr)
            return 4
        sources[arm] = pool
        # The parent-copy calibration case is class 1, a DIFFERENT sample from the 2-vs-3 pool.
        rep = (rs.get("1_unchanged_despite_proposal") or {}).get("representative")
        if rep and rep.get("parent") == rep.get("product"):
            parent_copies[arm] = rep

    try:
        packet, key = build(sources, a.n_per_arm, parent_copies)
    except PacketError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3

    for p in (a.out, a.key_out):
        if os.path.exists(p):
            print(f"REFUSED: {p} exists; a review packet is never overwritten in place",
                  file=sys.stderr)
            return 5

    with open(a.out, "w") as fh:
        json.dump(packet, fh, indent=2, sort_keys=True); fh.write("\n")
    with open(a.key_out, "w") as fh:
        json.dump({"packet_id": packet["packet_id"], "key": key}, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print(f"PACKET {packet['packet_id']}: {packet['n_cases']} cases over {len(sources)} arm(s)")
    print(f"  blinding_effective {packet['blinding_effective']} -- {packet['blinding_note']}")
    print(f"  calibration items planted: {packet['calibration_items_planted']}"
          f"  (parent_copy available for: {sorted(parent_copies) or 'NONE'})")
    print(f"  packet {a.out}\n  key    {a.key_out}  (NOT to be given to the reviewer)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
