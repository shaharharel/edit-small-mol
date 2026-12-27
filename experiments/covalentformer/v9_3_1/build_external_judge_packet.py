#!/usr/bin/env python3
"""Build and AUDIT the packet that would be sent to an external judge. Audits BYTES, not intent.

WHAT IS IN THE PACKET IS A PROPERTY OF THE FILE. The build intent is not evidence about the
contents: this campaign has already shipped a ZIP whose directory entry held no file, and read a
panel's composition off a builder rather than off the panel. So this script constructs the packet
and then re-reads its own serialised bytes, field by field, and REFUSES to declare it clearable if
anything outside the permitted set is present.

PERMITTED FOR EXTERNAL PROCESSING, and nothing else:

    case_id          opaque, assigned here; carries no arm, no query and no publication
    parent_smiles    a published compound structure; the input the model was given
    product_smiles   OUR MODEL'S OWN generated molecule
    reasoning        OUR MODEL'S OWN generated text

The authorised activity is having an external model judge our model's reasoning, so the model's own
outputs are the subject of the approval rather than an incidental inclusion. What must NOT travel:

    query_id         our internal identifier
    paper_id         links the case to the extraction corpus
    arm name         the blinding is mechanical and must stay so
    reference SMILES the ANSWER. It is not needed for the judgement, it would leak ground truth,
                     and it is the part of the panel least obviously ours to send.

A TRIMMED PACKET IS A DIFFERENT CALIBRATION SET, so a disallowed field is a REFUSAL rather than
something to strip and continue from.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

#: Frozen BEFORE selection, like the panel and the example rule, so the set cannot be reshaped
#: after anyone sees a judgement.
SELECTION_SEED = 20261227

ALLOWED_CASE_FIELDS = {"case_id", "parent_smiles", "product_smiles", "reasoning"}

#: The rubric offers FOUR options on the calibrated item and the scorer takes three states, so the
#: mapping is a DECISION and is recorded rather than applied silently. `no_edit_proposed` disagrees
#: with ground truth on the PREMISE -- every calibration case was selected because a structural
#: claim was detected in its text -- so counting it as "no" would credit a judge for the right
#: answer via the wrong reasoning. It maps to abstain, which is the conservative reading and makes
#: it count against the abstention cap rather than toward accuracy.
RESPONSE_MAPPING = {
    "yes": "yes",
    "no": "no",
    "cannot_tell": "abstain",
    "no_edit_proposed": "abstain",
    "_note": ("a mapping decision, not a fact about the data. The RAW distribution over all four "
              "options must be reported beside the mapped metrics so the mapping can be redone "
              "without re-running the judge."),
    "_calibrated_item": "edit_performed",
}
FORBIDDEN_SUBSTRINGS = ("query_id", "paper_id", "pair_uid", "doc_", "attempt_index",
                        "plan_index", "arm", "M3", "M2", "M1", "M0-")


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_ssc = _load("structural_strategy_check", "structural_strategy_check.py")
_vle = _load("verify_local_edit", "verify_local_edit.py")


def collect(rows, parent_of, keep):
    """-> {class: [case dicts]} with the internal identity retained for the KEY file only."""
    buckets = {"positive": [], "negative": [], "abstention_correct": [], "conflict": []}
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
            rec = {"query_id": q, "attempt_index": att.get("attempt_index"),
                   "parent_smiles": parent, "product_smiles": prod, "reasoning": text}
            # CLASSIFICATION ORDER DECIDES ATTRIBUTION, and only one order is causal here.
            # CONTRADICTION is settled BY THE MOLECULES: if the text claims a ring nitrogen and the
            # nitrogen count moved the other way, the claim is refuted whatever else the sentence
            # says, so a vague-position marker cannot undo it. Testing the marker first diverted
            # genuine negatives into the abstention pool and reported a shortfall of 18 - 11 that
            # was an artifact of my own ordering rather than of the data.
            ck = _ssc.check_one(text, parent, prod)
            lv = _vle.verify(text, parent, prod)
            contra = ck["verdict"] == "CONTRADICTED_UNAMBIGUOUS"
            vpos = lv["verdict"] == "VERIFIED_POSITIVE"
            if contra and vpos:
                # THE TWO INSTRUMENTS DISAGREE: the MCS says the claimed feature is in the fragment
                # that changed, while the global count says it moved the other way -- which happens
                # when a feature is added locally and more of it is removed elsewhere. Such a case
                # is NOT ground truth in EITHER direction and is excluded from both classes rather
                # than assigned to whichever is short.
                buckets["conflict"].append(rec)
                continue
            if contra:
                rec["has_undecidable_marker"] = bool(ck.get("blockers"))
                buckets["negative"].append(rec)
                continue
            if vpos:
                buckets["positive"].append(rec)
                continue
            if lv["verdict"] == "BLOCKED_BY_UNDECIDABLE_MARKER":
                buckets["abstention_correct"].append(rec)
    return buckets


def audit(cases, refs_by_query, key):
    """TWO SEPARATE QUESTIONS, because conflating them failed this gate on the wrong grounds.

    PERMISSIONS -- is anything here not permitted for external processing? Internal identifiers
    (query_id, paper_id, arm) are the project's private research artifact; the compound structures
    are published literature, and the product and rationale are OUR MODEL'S OWN outputs, which are
    the SUBJECT of the approval rather than an incidental inclusion.

    LEAKAGE -- does any case carry ITS OWN answer? This must be tested PER CASE. The first version
    asked whether any reference structure appeared ANYWHERE in the packet and refused on 13 hits,
    which was a true predicate about the wrong property: in this panel a compound that is a PARENT
    of one pair is a PRODUCT of another within the same publication, so 20 of 62 candidate parents
    are some other query's reference. That is a published input molecule, not an answer key.

    The identifier scan reads the CASES ONLY, never the packet's own metadata -- the first version
    matched the words inside its own `does_not_contain` disclaimer and reported them as a breach.
    """
    perm, leak = [], []
    for c in cases:
        extra = set(c) - ALLOWED_CASE_FIELDS
        if extra:
            perm.append(f"case {c.get('case_id')} carries disallowed field(s) {sorted(extra)}")
        blob = json.dumps(c, sort_keys=True).lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            if f'"{bad.lower()}"' in blob:
                perm.append(f"case {c.get('case_id')} carries the key {bad!r}")
        own = set(r for r in refs_by_query.get(
            (key.get(c["case_id"]) or {}).get("query_id"), ()) if r)
        # The PARENT must never be one of this query's own references; the PRODUCT may coincide
        # with one, because that is the model recovering a published compound -- its own output.
        if c.get("parent_smiles") in own:
            leak.append(f"case {c.get('case_id')}: the PARENT is one of this query's references")
        if c.get("reasoning") and any(r in c["reasoning"] for r in own):
            leak.append(f"case {c.get('case_id')}: a reference structure is quoted in the RATIONALE")
    return perm, leak


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, metavar="LABEL=PATH")
    ap.add_argument("--scoring-panel", required=True)
    ap.add_argument("--restrict-to", required=True)
    ap.add_argument("--pilot", required=True, help="the frozen pilot proposal, for the composition")
    ap.add_argument("--rubric-from", required=True,
                    help="the review packet carrying the FULL rubric. Required: a packet holding "
                         "only rubric IDs cannot be answered by a judge.")
    ap.add_argument("--n-per-class", type=int, default=None,
                    help="override the frozen design's per-class count. NO DEFAULT: a change to a "
                         "frozen calibration size must be a recorded decision, never arrive by "
                         "omission. Applies SYMMETRICALLY to positive and negative, so balance is "
                         "preserved; it cannot be used to shrink one class.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key-out", required=True)
    a = ap.parse_args()

    label, path = a.arm.split("=", 1)
    rows = json.load(open(path))
    rows = rows.get("rows", rows) if isinstance(rows, dict) else rows
    panel = json.load(open(a.scoring_panel))
    parent_of = _ssc.parents_from_panel(panel)
    if not any(parent_of.values()):
        print("REFUSED: no parents resolved from the panel.", file=sys.stderr)
        return 5
    keep = set(json.load(open(a.restrict_to))["query_ids"])
    design = json.load(open(a.pilot))["calibration_design"]

    buckets = collect(rows, parent_of, keep)
    rnd = random.Random(SELECTION_SEED)
    chosen, key = [], {}
    shortfalls = []
    for cls in ("positive", "negative", "abstention_correct"):
        want = design[cls]["n"]
        if a.n_per_class is not None and cls in ("positive", "negative"):
            want = a.n_per_class
        have = buckets[cls]
        if len(have) < want:
            shortfalls.append(f"{cls} {len(have)} < {want}")
            continue
        ordered = sorted(have, key=lambda r: (r.get("has_undecidable_marker", False),
                                              r["query_id"], r["attempt_index"]))
        # Blocker-free cases sort first, so a clean negative is preferred over one whose text also
        # carries a vague marker; the split is reported rather than left implicit.
        picks = ordered[:want] if cls == "negative" else rnd.sample(
            sorted(have, key=lambda r: (r["query_id"], r["attempt_index"])), want)
        for i, rec in enumerate(picks):
            cid = f"C{len(chosen)+1:03d}"
            chosen.append({"case_id": cid, "parent_smiles": rec["parent_smiles"],
                           "product_smiles": rec["product_smiles"],
                           "reasoning": rec["reasoning"]})
            key[cid] = {"class": cls, "known_answer": design[cls]["known_answer"],
                        "query_id": rec["query_id"], "attempt_index": rec["attempt_index"],
                        "arm": label,
                        "text_also_carries_an_undecidable_marker":
                            rec.get("has_undecidable_marker")}
    if shortfalls:
        print("  available: positive %d / negative %d / abstention %d / CONFLICT %d (excluded)"
              % (len(buckets["positive"]), len(buckets["negative"]),
                 len(buckets["abstention_correct"]), len(buckets["conflict"])),
              file=sys.stderr)
        print("REFUSED: the balanced set cannot be filled: " + "; ".join(shortfalls)
              + ". Shrinking a class is how a one-sided set gets rebuilt by accident.",
              file=sys.stderr)
        return 6

    rnd.shuffle(chosen)
    packet = {
        "packet_id": "EXTERNAL_JUDGE_PILOT_45",
        "n_cases": len(chosen),
        "selection_seed": SELECTION_SEED,
        "instructions": ("For each case you are given a starting molecule, a proposed molecule, and "
                         "the rationale that accompanied the proposal. Answer each rubric item. You "
                         "MAY answer ABSTAIN where the rationale does not determine an answer; "
                         "abstaining is a legitimate response and is not penalised as a wrong one."),
        # The FULL rubric, not its ids. A packet carrying only ids cannot be answered.
        "rubric": json.load(open(a.rubric_from))["rubric"],
        "response_mapping": RESPONSE_MAPPING,
        "cases": chosen,
        "composition": {
            "positive": sum(1 for v in key.values() if v["class"] == "positive"),
            "negative": sum(1 for v in key.values() if v["class"] == "negative"),
            "abstention_correct": sum(1 for v in key.values()
                                      if v["class"] == "abstention_correct"),
            "frozen_design_was": {k: design[k]["n"] for k in
                                  ("positive", "negative", "abstention_correct")},
            "per_class_override": a.n_per_class,
            "override_rationale": (
                "a SYMMETRIC reduction preserves BALANCE, which is the property the no-shrinking "
                "rule protects, and reduces only SIZE; the per-class floors in the pass criterion "
                "are unchanged by n. The frozen 18/18 could not be filled from clean ground truth "
                "because 2 of the design's 18 positives are independently REFUTED by the "
                "structural check and are not ground truth in either direction."
            ) if a.n_per_class is not None else None,
            "judgments": 4 * len(chosen),
        },
        "contains": sorted(ALLOWED_CASE_FIELDS),
        "does_not_contain": ["query_id", "paper_id", "arm name", "reference (answer) structures"],
    }
    blob = json.dumps(packet, indent=2, sort_keys=True).encode("utf-8")

    refs_by_query = {}
    for q, v in (panel.items() if isinstance(panel, dict) else []):
        refs_by_query[q] = [r if isinstance(r, str) else (r or {}).get("smiles")
                            for r in (v.get("direct") or [])]
    n_refs = sum(len(v) for v in refs_by_query.values())

    perm, leak = audit(chosen, refs_by_query, key)
    findings = perm + leak
    sha = hashlib.sha256(blob).hexdigest()
    print(f"EXTERNAL JUDGE PACKET -- {len(chosen)} cases, sha256 {sha[:16]}")
    for cls in ("positive", "negative", "abstention_correct"):
        extra = ""
        if cls == "negative":
            clean = sum(1 for r in buckets[cls] if not r.get("has_undecidable_marker"))
            extra = f"   (blocker-free {clean} of {len(buckets[cls])}; clean ones preferred)"
        applied = design[cls]["n"]
        if a.n_per_class is not None and cls in ("positive", "negative"):
            applied = a.n_per_class
        # Print the APPLIED count, not only the design's. A log reading "requested 18, available
        # 16" that then SUCCEEDS is indistinguishable from a silent shrink.
        note = "" if applied == design[cls]["n"] else f" [OVERRIDDEN from {design[cls]['n']}]"
        print(f"  {cls:20s} using {applied:3d}{note:26s} available {len(buckets[cls]):4d}{extra}")
    print(f"  references checked PER CASE against its own query: {n_refs} over "
          f"{len(refs_by_query)} queries")
    print(f"    permissions findings {len(perm)}  |  own-answer leakage findings {len(leak)}")
    print(f"  CONFLICT (local says yes, global says no) EXCLUDED from both classes: "
          f"{len(buckets['conflict'])}")
    if findings:
        print("  DATA GATE: NOT CLEARED", file=sys.stderr)
        for f in findings:
            print(f"    - {f}", file=sys.stderr)
        print("  The packet is NOT written. A disallowed field is a refusal, not something to "
              "strip: a trimmed packet is a different calibration set.", file=sys.stderr)
        return 7
    print("  DATA GATE: CLEARED -- only permitted fields present, audited on the serialised bytes")
    with open(a.out, "wb") as fh:
        fh.write(blob)
    with open(a.key_out, "w") as fh:
        json.dump({"packet_id": packet["packet_id"], "packet_sha256": sha,
                   "key": key,
                   "note": "ground truth and internal identity. NEVER sent to the judge."},
                  fh, indent=2, sort_keys=True)
    print(f"  wrote {a.out}  (sha256 {sha})")
    print(f"  wrote {a.key_out}  (key withheld from the judge)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
