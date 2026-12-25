#!/usr/bin/env python3
"""W4 sampling frames: size every stratum before the draw is frozen.

Read-only. Reuses W3's symmetric loaders (shared300/common.py, shared300/extract.py) rather
than writing a third definition of a pair -- per the standing lesson that a shared imperfect
rule moves both arms together while an asymmetric one invalidates the comparison.
"""
from __future__ import annotations
import json, os, sys, glob
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)
sys.path.insert(0, V931)
sys.path.insert(0, os.path.join(V931, "shared300"))
REPO = os.path.abspath(os.path.join(V931, "..", "..", ".."))
OUT = os.path.join(REPO, "data", "v93_d5k")

import common as C  # noqa: E402


def claude_all_papers() -> set:
    return set(C.claude_submission_paths().keys())


def main():
    roster = C.shared300_roster()
    shared = set(roster)
    claude_papers = claude_all_papers()
    claude_fresh = claude_papers - shared

    import pandas as pd
    T = os.path.join(REPO, "data", "v93_production_reference", "tables")
    pairs = pd.read_parquet(os.path.join(T, "pairs.parquet"))
    papers = pd.read_parquet(os.path.join(T, "papers.parquet"))
    prim = pairs[pairs.reading_role.astype(str) == "primary"]

    rep = {
        "shared_papers": len(shared),
        "claude_papers_with_submission": len(claude_papers),
        "claude_fresh_papers": len(claude_fresh),
        "gpt_papers": int(papers.paper_id.nunique()),
        "gpt_pairs_all_readings": int(len(pairs)),
        "gpt_pairs_primary": int(len(prim)),
        "gpt_pairs_primary_non_shared": int((~prim.paper_id.isin(shared)).sum()),
    }
    print(json.dumps(rep, indent=1))

    # Claude primary pairs on fresh papers -- count without full structural resolution.
    n_pairs = n_eps = 0
    per_paper = {}
    for doc in sorted(claude_fresh):
        p = C.claude_primary_path(C.claude_submission_paths()[doc])
        j = C.load_claude_submission(p)
        if j is None:
            continue
        k = 0
        for ep in j.get("episodes") or []:
            n_eps += 1
            k += len(ep.get("pair_changes") or [])
        per_paper[doc] = k
        n_pairs += k
    print(json.dumps({"claude_fresh_primary_episodes": n_eps,
                      "claude_fresh_primary_pairs": n_pairs,
                      "claude_fresh_papers_with_pairs": sum(1 for v in per_paper.values() if v)},
                     indent=1))
    json.dump({"report": rep, "claude_fresh_pairs_per_paper": per_paper},
              open(os.path.join(OUT, "w4_frames_raw.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
