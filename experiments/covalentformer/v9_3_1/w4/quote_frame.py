#!/usr/bin/env python3
"""W4: per-span quote-grounding frame for the shared 300.

W3 stored only aggregates, so the per-span records needed to SAMPLE unlocatable quotes are
rebuilt here -- with the SAME matcher (check_quote_verbatim.classify, reused unchanged, per
the standing instruction not to write a third one) and the SAME haystacks. The aggregate is
re-derived and checked against W3's stored JSON; a drift stops the run.

Read-only.
"""
from __future__ import annotations
import json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE); S300 = os.path.join(V931, "shared300")
sys.path.insert(0, V931); sys.path.insert(0, S300)
REPO = os.path.abspath(os.path.join(V931, "..", "..", ".."))
OUT = os.path.join(REPO, "data", "v93_d5k")

import extract                                   # noqa: E402
from common import shared300_roster               # noqa: E402
from run_quote_grounding import haystacks, FIELDS, PRESENT  # noqa: E402
from check_quote_verbatim import classify         # noqa: E402


def main():
    papers = set(shared300_roster())
    spans = []
    agg = {"gpt": Counter(), "claude": Counter()}
    for engine, rows in (("gpt", extract.gpt_pairs(papers)),
                         ("claude", extract.claude_pairs(papers))):
        for r in rows:
            hay, dmg = haystacks(r["paper_id"])
            if not hay:
                continue
            for f in FIELDS:
                q = r.get(f)
                if not isinstance(q, str) or not q.strip():
                    continue
                v, src = classify(q, hay)
                agg[engine][v] += 1
                spans.append({
                    "engine": engine, "paper_id": r["paper_id"], "pair_key": r["pair_key"],
                    "field": f, "verdict": v, "located_in": src,
                    "present": v in PRESENT, "n_chars": len(q),
                    "packet_any_damage": dmg["any_damage"],
                    "identity": list(r["identity_replay"]) if r["identity_replay"] else None,
                })

    stored = json.load(open(os.path.join(OUT, "shared300_quote_grounding.json")))
    bad = {}
    for e in ("gpt", "claude"):
        if dict(agg[e]) != stored[e]["verdicts"]:
            bad[e] = {"stored": stored[e]["verdicts"], "got": dict(agg[e])}
    print("W3 quote-grounding reproduction:", "PASS" if not bad else f"FAIL {json.dumps(bad)[:600]}")
    if bad:
        return 1

    json.dump({"n_spans": len(spans),
               "verdict_counts": {e: dict(agg[e]) for e in agg},
               "reproduces_w3": True,
               "spans": spans},
              open(os.path.join(OUT, "w4_quote_spans.json"), "w"), indent=0)
    for e in ("gpt", "claude"):
        n = sum(agg[e].values())
        print(e, "spans", n, "ABSENT", agg[e]["ABSENT"],
              "change_quote ABSENT",
              sum(1 for s in spans if s["engine"] == e and s["field"] == "change_quote"
                  and s["verdict"] == "ABSENT"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
