#!/usr/bin/env python3
"""How many of the 240 drawn cases actually carry each reasoning field, per engine?

The precision estimate for a field can only come from cases where that field is populated, so
this is the real denominator for every per-field, per-engine statement in the report. Measured
BEFORE the readers return, so a sample too thin to carry a decision is known in advance rather
than discovered after the fact.
"""
from __future__ import annotations
import json, math, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "shared300"))
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
import caserecords as R  # noqa: E402


def wilson_width(n, p=0.5, z=1.96):
    if not n:
        return None
    d = 1 + z * z / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(2 * h, 4)


def main():
    cases = json.load(open(os.path.join(OUT, "w4_sample.json")))["cases"]
    gp = {c["paper_id"] for c in cases if c["engine"] in ("gpt", "both")}
    cp = {c["paper_id"] for c in cases if c["engine"] in ("claude", "both")}
    recs = {}
    recs.update(R.gpt_records(gp)); recs.update(R.claude_records(cp))

    cov = defaultdict(lambda: defaultdict(int))
    for c in cases:
        keys = ([("gpt", c["gpt_pair_key"]), ("claude", c["claude_pair_key"])]
                if c["engine"] == "both" else [(c["engine"], c["pair_key"])])
        for eng, k in keys:
            r = recs.get(k)
            if r is None:
                continue
            cov[eng]["records"] += 1
            for f in ("objective", "hypothesis", "strategy"):
                v = (r["episode"] or {}).get(f)
                if isinstance(v, dict) and (v.get("text") or v.get("quote")):
                    cov[eng][f] += 1
            if (r["pair"] or {}).get("mechanism_quote"):
                cov[eng]["mechanism"] += 1
            if r["outcomes"]:
                cov[eng]["has_outcomes"] += 1

    rep = {}
    for eng in ("gpt", "claude"):
        rep[eng] = {"axis_scored_records": cov[eng]["records"]}
        for f in ("objective", "hypothesis", "strategy", "mechanism", "has_outcomes"):
            n = cov[eng][f]
            rep[eng][f] = {"n_populated": n,
                           "share_of_records": round(n / cov[eng]["records"], 4) if cov[eng]["records"] else None,
                           "widest_95ci_width_at_this_n": wilson_width(n)}
    json.dump(rep, open(os.path.join(OUT, "w4_field_coverage.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
