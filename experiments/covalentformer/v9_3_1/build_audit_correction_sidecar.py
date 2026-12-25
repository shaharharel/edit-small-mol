#!/usr/bin/env python3
"""Proposed corrections sidecar (directive item 6).

Four things are kept in FOUR SEPARATE PLACES and never merged:

    original.*               what the record says, verbatim, untouched
    derived.*                what recomputation gives
    discrepancy.*            the flag and its reason
    correction_provenance.*  who proposed it, by what method, on what date,
                             and `applied: false`

NOTHING IS APPLIED. No submission and no authoritative table is written. This file is a
PROPOSAL queue for human adjudication, and `applied` must stay false until a human
decides otherwise, pair by pair.

A correction is proposed ONLY where the recomputation is unambiguous: both values
parse, neither is censored, the endpoint's polarity is not needed for the numerical
direction, and the recorded direction contradicts the arithmetic. Everything else stays
indeterminate and is NOT proposed.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import date

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default=os.path.join(REPO, "data", "v93_audit"))
    args = ap.parse_args()
    src = os.path.join(args.audit_dir, "silent_error_records.jsonl")
    dst = os.path.join(args.audit_dir, "PROPOSED_CORRECTIONS.jsonl")

    stats = Counter()
    with open(src) as fh, open(dst, "w") as out:
        for line in fh:
            r = json.loads(line)
            f = r["flags"]
            proposals = []
            if f["direction_verdict"] == "contradicts":
                d = r["derived"]
                if (d.get("value_before_numeric") is not None
                        and d.get("value_after_numeric") is not None
                        and not d.get("before_censor") and not d.get("after_censor")
                        and d.get("observed_direction")):
                    proposals.append({
                        "field": "observed_direction",
                        "original_value": r["original"]["observed_direction"],
                        "proposed_value": d["observed_direction"],
                        "basis": "arithmetic on both parsed, uncensored values",
                    })
                    stats[f"{r['cohort']}:observed_direction"] += 1
                else:
                    stats[f"{r['cohort']}:direction_contradicts_but_NOT_proposed"] += 1
            if f["objective_verdict"] == "contradicts" and r["derived"].get("objective_met") is not None:
                proposals.append({
                    "field": "objective_met",
                    "original_value": r["original"]["objective_met"],
                    "proposed_value": r["derived"]["objective_met"],
                    "basis": ("observed direction against the stated desired direction "
                              "for an endpoint of known polarity"),
                })
                stats[f"{r['cohort']}:objective_met"] += 1
            if not proposals:
                continue
            out.write(json.dumps({
                "cohort": r["cohort"], "paper_id": r["paper_id"],
                "pair_key": r["pair_key"], "outcome_index": r["outcome_index"],
                "endpoint": r["endpoint"], "units": r["units"],
                "before_label": r.get("before_label"), "after_label": r.get("after_label"),
                "original": r["original"],
                "derived": r["derived"],
                "discrepancy": {
                    "direction_verdict": f["direction_verdict"],
                    "direction_reason": f["direction_reason"],
                    "objective_verdict": f["objective_verdict"],
                    "objective_reason": f["objective_reason"],
                },
                "proposed_corrections": proposals,
                "correction_provenance": {
                    "proposed_by": "corpus-wide silent-error audit, arm D/O",
                    "method": "read-only recomputation from the recorded values",
                    "date": str(date.today()),
                    "applied": False,
                    "application_policy": (
                        "NEVER applied automatically. A proposal on an author_stated row "
                        "in particular needs the supporting sentence read by hand before "
                        "anyone acts on it."
                    ),
                },
            }, default=str) + "\n")
    print(json.dumps(dict(stats.most_common()), indent=2))
    print(f"-> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
