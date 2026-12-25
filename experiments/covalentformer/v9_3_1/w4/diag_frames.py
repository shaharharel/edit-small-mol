#!/usr/bin/env python3
"""W4 diagnostic sampling frames: per-case membership for the four enriched strata.

Reproduces W3's published cell counts EXACTLY before emitting any frame. If a count drifts,
the definitions have drifted and the draw must not proceed -- that check is this script's
negative control. Read-only.
"""
from __future__ import annotations
import json, os, sys
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)
S300 = os.path.join(V931, "shared300")
sys.path.insert(0, V931); sys.path.insert(0, S300)
REPO = os.path.abspath(os.path.join(V931, "..", "..", ".."))
OUT = os.path.join(REPO, "data", "v93_d5k")

import extract                      # noqa: E402
from common import shared300_roster  # noqa: E402
from run_analyses_ab import index_identity, best, values_agree, COMPONENTS  # noqa: E402

# W3's published numbers, READ FROM W3's OWN JSON rather than back-calculated from the
# rounded rates in its markdown (a hand back-calculation of identical_parent_set from "68.2%"
# gave 3892 against the stored 3889 and produced a spurious FAIL on the first run).
# A mismatch stops the run: this is the frame builder's negative control.
_AB = json.load(open(os.path.join(OUT, "shared300_analyses_ab.json")))["analysis_B_identical_pair"]
_B1, _B2, _B3, _B4 = _AB["B1_pair_selection"], _AB["B2_parent_selection"], _AB["B3_quantitative_agreement"], _AB["B4_reasoning_availability"]
W3_EXPECT = {
    "gpt_resolved": _B1["gpt_resolved_identities"], "claude_resolved": _B1["claude_resolved_identities"],
    "both": _B1["both"], "gpt_only": _B1["gpt_only"], "claude_only": _B1["claude_only"],
    "shared_products": _B2["shared_products"], "identical_parent_set": _B2["identical_parent_set"],
    "disjoint_parent_sets": _B2["disjoint_parent_sets"],
    "endpoint_or_unit_label_mismatch": _B3["verdicts"]["endpoint_or_unit_label_mismatch"],
    "mechanism_claude_only": _B4["mechanism"]["claude_only"],
    "mechanism_gpt_only": _B4["mechanism"]["gpt_only"],
    "author_stated_claude_only": _B4["author_stated"]["claude_only"],
    "author_stated_gpt_only": _B4["author_stated"]["gpt_only"],
}


def main():
    roster = shared300_roster()
    papers = set(roster)
    g_rows = extract.gpt_pairs(papers)
    c_rows = extract.claude_pairs(papers)
    gi, ci = index_identity(g_rows), index_identity(c_rows)
    gkeys, ckeys = set(gi), set(ci)
    both = gkeys & ckeys

    got = {"gpt_resolved": len(gkeys), "claude_resolved": len(ckeys), "both": len(both),
           "gpt_only": len(gkeys - ckeys), "claude_only": len(ckeys - gkeys)}

    def by_product(idx):
        m = defaultdict(set)
        for (doc, par, prod) in idx:
            m[(doc, prod)].add(par)
        return m
    gp, cp = by_product(gi), by_product(ci)
    shared_products = sorted(set(gp) & set(cp))
    disjoint = [k for k in shared_products if not (gp[k] & cp[k])]
    got["shared_products"] = len(shared_products)
    got["identical_parent_set"] = sum(1 for k in shared_products if gp[k] == cp[k])
    got["disjoint_parent_sets"] = len(disjoint)

    vb = {k: values_agree(gi[k], ci[k]) for k in both}
    got["endpoint_or_unit_label_mismatch"] = sum(
        1 for v in vb.values() if v == "endpoint_or_unit_label_mismatch")

    cells = {}
    for name, pred in COMPONENTS.items():
        c = {"both": [], "gpt_only": [], "claude_only": []}
        for k in both:
            g, cl = best(gi[k], pred), best(ci[k], pred)
            if g and cl:
                c["both"].append(k)
            elif g:
                c["gpt_only"].append(k)
            elif cl:
                c["claude_only"].append(k)
        cells[name] = c
    got["mechanism_claude_only"] = len(cells["mechanism"]["claude_only"])
    got["mechanism_gpt_only"] = len(cells["mechanism"]["gpt_only"])
    got["author_stated_claude_only"] = len(cells["author_stated"]["claude_only"])
    got["author_stated_gpt_only"] = len(cells["author_stated"]["gpt_only"])

    bad = {k: (W3_EXPECT[k], got[k]) for k in W3_EXPECT if W3_EXPECT[k] != got[k]}
    print("W3 reproduction check:", "PASS" if not bad else f"FAIL {bad}")
    if bad:
        return 1

    def pk(rows):   # stable pair keys for an identity
        return [r["pair_key"] for r in rows]

    frames = {
        "engine_exclusive_gpt": [{"identity": list(k), "paper_id": k[0],
                                  "gpt_pair_keys": pk(gi[k])} for k in sorted(gkeys - ckeys)],
        "engine_exclusive_claude": [{"identity": list(k), "paper_id": k[0],
                                     "claude_pair_keys": pk(ci[k])} for k in sorted(ckeys - gkeys)],
        "parent_disjoint": [{"paper_id": k[0], "product": k[1],
                             "gpt_parents": sorted(gp[k]), "claude_parents": sorted(cp[k]),
                             "gpt_pair_keys": [r["pair_key"] for par in gp[k] for r in gi[(k[0], par, k[1])]],
                             "claude_pair_keys": [r["pair_key"] for par in cp[k] for r in ci[(k[0], par, k[1])]]}
                            for k in disjoint],
        "endpoint_mismatch": [{"identity": list(k), "paper_id": k[0],
                               "gpt_pair_keys": pk(gi[k]), "claude_pair_keys": pk(ci[k])}
                              for k, v in sorted(vb.items()) if v == "endpoint_or_unit_label_mismatch"],
    }
    # The BOTH cells are the only population where a SEMANTIC comparison is defined: a pair
    # both engines gave a hypothesis. W3's ceiling table never compared the texts (its
    # COMPONENTS predicates are bool(field) presence tests), so this frame is new.
    for name in ("hypothesis", "objective", "strategy", "mechanism"):
        frames[f"{name}__both"] = [
            {"identity": list(k), "paper_id": k[0],
             "gpt_pair_keys": pk(gi[k]), "claude_pair_keys": pk(ci[k])}
            for k in sorted(cells[name]["both"])]

    for name in ("mechanism", "author_stated", "hypothesis", "strategy", "objective"):
        for cell in ("gpt_only", "claude_only"):
            frames[f"{name}__{cell}"] = [
                {"identity": list(k), "paper_id": k[0],
                 "gpt_pair_keys": pk(gi[k]), "claude_pair_keys": pk(ci[k])}
                for k in sorted(cells[name][cell])]

    json.dump({"w3_reproduction": {"expected": W3_EXPECT, "got": got, "pass": True},
               "frame_sizes": {k: len(v) for k, v in frames.items()},
               "frames": frames},
              open(os.path.join(OUT, "w4_diag_frames.json"), "w"), indent=1)
    print(json.dumps({k: len(v) for k, v in frames.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
