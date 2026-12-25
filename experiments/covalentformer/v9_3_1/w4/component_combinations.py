#!/usr/bin/env python3
"""W4: the pair -> distinct-combination collapse for ALL THREE reasoning both-cells.

Separate from hyp_combinations.py and answering a DIFFERENT question. hyp_combinations.py works
inside the hypothesis both-cell and asks how many of ITS pairs also carry an objective or a
strategy on both sides (1,412 pairs / 298 combinations, and 173 / 43). Those are co-occurrence
counts within one cell. They are NOT the collapse of the objective and strategy both-cells, which
are their own populations of 4,110 and 302 pairs. Conflating the two understates the objective
cell badly. This script measures each cell on its own terms.

Read-only.
"""
from __future__ import annotations
import json, os, re, sys, unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, V931); sys.path.insert(0, os.path.join(V931, "shared300"))
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
import caserecords as R  # noqa: E402

_WS = re.compile(r"\s+")


def norm(t):
    if not isinstance(t, str) or not t.strip():
        return None
    return _WS.sub(" ", unicodedata.normalize("NFKC", t)).strip().casefold()


def main():
    frames = json.load(open(os.path.join(OUT, "w4_diag_frames.json")))["frames"]
    allp = set()
    for comp in ("objective", "hypothesis", "strategy"):
        allp |= {r["paper_id"] for r in frames[f"{comp}__both"]}
    print(f"loading records for {len(allp)} papers ...", flush=True)
    g = R.gpt_records(allp)
    c = R.claude_records(allp)

    rep = {}
    for comp in ("objective", "hypothesis", "strategy"):
        fr = frames[f"{comp}__both"]
        combos, skipped, papers = Counter(), 0, set()
        for rec in fr:
            gk = sorted(rec["gpt_pair_keys"])[0] if rec["gpt_pair_keys"] else None
            ck = sorted(rec["claude_pair_keys"])[0] if rec["claude_pair_keys"] else None
            rg, rc = g.get(gk), c.get(ck)
            if rg is None or rc is None:
                skipped += 1
                continue
            def txt(r):
                v = (r["episode"] or {}).get(comp) or {}
                return norm(v.get("text")) if isinstance(v, dict) else None
            combos[f"{txt(rg)}||{txt(rc)}"] += 1
            papers.add(rec["paper_id"])
        n = sum(combos.values())
        rep[comp] = {
            "pairs_in_both_cell": len(fr),
            "pairs_resolved": n, "pairs_skipped": skipped,
            "distinct_combinations": len(combos),
            "distinct_papers": len(papers),
            "mean_pairs_per_combination": round(n / len(combos), 2) if combos else None,
            "largest_combination_pairs": max(combos.values()) if combos else None,
            "share_of_pairs_in_singleton_combination": round(
                sum(v for v in combos.values() if v == 1) / n, 4) if n else None,
        }
        print(f"{comp:11} pairs {len(fr):6}  combinations {len(combos):5}  "
              f"papers {len(papers):4}  mean {rep[comp]['mean_pairs_per_combination']:6}  "
              f"largest {rep[comp]['largest_combination_pairs']}")
    json.dump(rep, open(os.path.join(OUT, "w4_component_combinations.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
