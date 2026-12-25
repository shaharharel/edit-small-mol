#!/usr/bin/env python3
"""W4: how many DISTINCT hypothesis combinations does W3's 1,611-pair 'both' cell contain?

W3's ceiling table is pair-level. One hypothesis can be attached to many pairs, so repeated
associations are not independent observations. This measures the collapse directly -- and the
collapse factor is itself a finding about how that pair-level ceiling was built.

Read-only.
"""
from __future__ import annotations
import json, os, sys, unicodedata, re
from collections import Counter, defaultdict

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
    fr = frames["hypothesis__both"]
    papers = {r["paper_id"] for r in fr}
    print(f"hypothesis both-cell: {len(fr)} pairs across {len(papers)} papers", flush=True)
    g = R.gpt_records(papers)
    c = R.claude_records(papers)

    rows, skipped = [], 0
    for rec in fr:
        gk = sorted(rec["gpt_pair_keys"])[0] if rec["gpt_pair_keys"] else None
        ck = sorted(rec["claude_pair_keys"])[0] if rec["claude_pair_keys"] else None
        rg, rc = g.get(gk), c.get(ck)
        if rg is None or rc is None:
            skipped += 1
            continue

        def hyp(r):
            h = (r["episode"] or {}).get("hypothesis") or {}
            return norm(h.get("text")), norm(h.get("quote"))

        def fld(r, f):
            v = (r["episode"] or {}).get(f) or {}
            return norm(v.get("text")) if isinstance(v, dict) else None
        gh, ghq = hyp(rg)
        ch, chq = hyp(rc)
        rows.append({"paper_id": rec["paper_id"], "identity": rec["identity"],
                     "gpt_pair_key": gk, "claude_pair_key": ck,
                     "combo": f"{gh}||{ch}", "gpt_hyp": gh, "claude_hyp": ch,
                     "gpt_hyp_quote": ghq, "claude_hyp_quote": chq,
                     "has_objective_both": bool(fld(rg, "objective") and fld(rc, "objective")),
                     "has_strategy_both": bool(fld(rg, "strategy") and fld(rc, "strategy"))})

    combos = Counter(r["combo"] for r in rows)
    gh = Counter(r["gpt_hyp"] for r in rows)
    ch = Counter(r["claude_hyp"] for r in rows)
    mult = Counter(combos.values())
    rep = {
        "pairs_in_both_cell": len(fr),
        "pairs_with_both_records_loaded": len(rows),
        "pairs_skipped": skipped,
        "distinct_papers": len(papers),
        "distinct_hypothesis_COMBINATIONS": len(combos),
        "distinct_gpt_hypotheses": len(gh),
        "distinct_claude_hypotheses": len(ch),
        "collapse_factor_pairs_per_combination": round(len(rows) / len(combos), 2) if combos else None,
        "combination_multiplicity_histogram": {str(k): v for k, v in sorted(mult.items())},
        "largest_combination_covers_n_pairs": max(combos.values()) if combos else None,
        "share_of_pairs_in_combinations_seen_once": round(
            sum(1 for r in rows if combos[r["combo"]] == 1) / len(rows), 4) if rows else None,
        "objective_comparable_on_pairs": sum(1 for r in rows if r["has_objective_both"]),
        "strategy_comparable_on_pairs": sum(1 for r in rows if r["has_strategy_both"]),
    }
    byc = defaultdict(list)
    for r in rows:
        byc[r["combo"]].append(r)
    rep["objective_comparable_on_combinations"] = sum(
        1 for k, v in byc.items() if any(x["has_objective_both"] for x in v))
    rep["strategy_comparable_on_combinations"] = sum(
        1 for k, v in byc.items() if any(x["has_strategy_both"] for x in v))
    json.dump({"report": rep, "rows": rows},
              open(os.path.join(OUT, "w4_hypothesis_combinations.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
