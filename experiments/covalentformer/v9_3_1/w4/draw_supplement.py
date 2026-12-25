#!/usr/bin/env python3
"""W4 supplement: S2d to 60 DISTINCT hypothesis combinations, S2b back to 12, S2c back to 24.

Case ids already issued are NOT reused or renumbered: 32 blinded readers are in flight against
the 240-case core, and renumbering would silently rebind their verdicts to different records.
The supplement adds ids from W4-0241 upward.

The 20 S2d cases in the core were read under the FIVE-way vocabulary and are SUPERSEDED by this
60-combination draw under the six-way taxonomy. Their readings are kept as a consistency check,
not as part of the S2d estimate.

Sampling unit for S2d is the distinct (gpt_hypothesis, claude_hypothesis) COMBINATION, not the
pair: the 1,611-pair both-cell holds only 379 combinations (4.25 pairs each, largest covering
45), so a pair-level draw would treat repeated associations as independent observations. Each
drawn combination carries its pair multiplicity, so a pair-weighted estimate stays recoverable.
"""
from __future__ import annotations
import json, os, random, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, V931); sys.path.insert(0, os.path.join(V931, "shared300"))
REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")
SEED = 20261225

import common as C  # noqa: E402

N_S2D, N_S2B_ADD, N_S2C_PER_CELL_TARGET = 60, 2, 4
PRESENT = {"EXACT", "NORMALISED_WHITESPACE", "NORMALISED_LINEBREAK_HYPHENATION",
           "NORMALISED_UNICODE", "NORMALISED_UNICODE_AND_HYPHENATION",
           "ELIDED_QUOTE_ALL_SEGMENTS_PRESENT", "PRESENT_ONCE_PAGE_FURNITURE_REMOVED"}


def main():
    rng = random.Random(SEED)
    core = json.load(open(os.path.join(OUT, "w4_sample.json")))
    cases = core["cases"]
    hc = json.load(open(os.path.join(OUT, "w4_hypothesis_combinations.json")))
    rows = hc["rows"]
    diag = json.load(open(os.path.join(OUT, "w4_diag_frames.json")))["frames"]
    spans = json.load(open(os.path.join(OUT, "w4_quote_spans.json")))["spans"]

    superseded = [c["case_id"] for c in cases if c["sub_stratum"] == "paired_hypothesis_semantic"]
    used_pairs = {c.get("pair_key") for c in cases} | \
                 {c.get("gpt_pair_key") for c in cases} | {c.get("claude_pair_key") for c in cases}

    # ---- S2d: 60 distinct combinations ----
    bycombo = defaultdict(list)
    for r in rows:
        bycombo[r["combo"]].append(r)
    combos = sorted(bycombo)
    picks = rng.sample(combos, min(N_S2D, len(combos)))
    new = []
    nxt = max(int(c["case_id"].split("-")[1]) for c in cases) + 1
    for combo in picks:
        members = sorted(bycombo[combo], key=lambda r: (r["paper_id"], r["gpt_pair_key"]))
        r = members[0]
        new.append({
            "case_id": f"W4-{nxt:04d}", "stratum": "S2_reasoning_disagreement",
            "sub_stratum": "paired_hypothesis_semantic_v2", "engine": "both",
            "pair_key": None, "gpt_pair_key": r["gpt_pair_key"],
            "claude_pair_key": r["claude_pair_key"], "paper_id": r["paper_id"],
            "focus": {"identity": r["identity"], "component": "hypothesis",
                      "combination_pair_multiplicity": len(members),
                      "combination_papers": sorted({m["paper_id"] for m in members}),
                      "objective_comparable": r["has_objective_both"],
                      "strategy_comparable": r["has_strategy_both"]},
            "frame_size": len(combos),
            "sampling_note": ("equal-probability draw from the 379 DISTINCT (gpt_hypothesis, "
                              "claude_hypothesis) combinations in the 1,611-pair both-cell; one "
                              "pair per combination; multiplicity recorded so a pair-weighted "
                              "estimate is recoverable"),
        })
        nxt += 1

    # ---- S2b: 2 more matched located controls ----
    s2a = [c for c in cases if c["sub_stratum"] == "unlocatable_change_quote"]
    by_pp = defaultdict(list)
    for s in spans:
        if s["verdict"] in PRESENT:
            by_pp[(s["engine"], s["paper_id"])].append(s)
    added = 0
    for c in sorted(s2a, key=lambda z: z["case_id"]):
        if added >= N_S2B_ADD:
            break
        cand = [x for x in by_pp[(c["engine"], c["paper_id"])] if x["pair_key"] not in used_pairs]
        if not cand:
            continue
        pick = sorted(cand, key=lambda z: (z["pair_key"], z["field"]))[0]
        new.append({"case_id": f"W4-{nxt:04d}", "stratum": "S2_reasoning_disagreement",
                    "sub_stratum": "located_quote_control", "engine": c["engine"],
                    "pair_key": pick["pair_key"], "paper_id": pick["paper_id"],
                    "focus": {"field": pick["field"], "matcher_verdict": pick["verdict"],
                              "matched_to_absent_case": c["case_id"]},
                    "frame_size": None,
                    "sampling_note": "CONTROL: a span the matcher located, same paper and engine "
                                     "as a paired S2a case (restoring S2b to 12)"})
        used_pairs.add(pick["pair_key"]); nxt += 1; added += 1

    # ---- S2c: back to 4 per (component, cell) ----
    have = defaultdict(int)
    for c in cases:
        if c["sub_stratum"].endswith(("_gpt_only", "_claude_only")) and \
           c["stratum"] == "S2_reasoning_disagreement":
            have[c["sub_stratum"]] += 1
    for comp in ("objective", "hypothesis", "strategy"):
        for cell, eng in (("gpt_only", "gpt"), ("claude_only", "claude")):
            key = f"{comp}_{cell}"
            need = N_S2C_PER_CELL_TARGET - have.get(key, 0)
            if need <= 0:
                continue
            fr = [r for r in diag[f"{comp}__{cell}"]
                  if not (set(r["gpt_pair_keys"] + r["claude_pair_keys"]) & used_pairs)]
            for i in rng.sample(range(len(fr)), min(need, len(fr))):
                rec = fr[i]
                keys = rec["gpt_pair_keys"] if eng == "gpt" else rec["claude_pair_keys"]
                if not keys:
                    continue
                k = sorted(keys)[0]
                new.append({"case_id": f"W4-{nxt:04d}", "stratum": "S2_reasoning_disagreement",
                            "sub_stratum": key, "engine": eng, "pair_key": k,
                            "paper_id": rec["paper_id"],
                            "focus": {"component": comp, "cell": cell},
                            "frame_size": len(diag[f"{comp}__{cell}"]),
                            "sampling_note": f"shared structural pair where only this engine "
                                             f"recorded a {comp} (restoring S2c to 24)"})
                used_pairs.add(k); nxt += 1

    counts = defaultdict(int)
    for c in new:
        counts[f"{c['sub_stratum']}|{c['engine']}"] += 1
    s2d = [c for c in new if c["sub_stratum"] == "paired_hypothesis_semantic_v2"]
    rep = {
        "seed": SEED, "n_new_cases": len(new),
        "core_cases": len(cases), "superseded_core_cases": superseded,
        "final_scored_total": len(cases) - len(superseded) + len(new),
        "by_sub_stratum": dict(sorted(counts.items())),
        "s2d_distinct_combinations_drawn": len({c["focus"]["identity"][0] + "|" +
                                                str(c["focus"]["combination_pair_multiplicity"])
                                                for c in s2d}) and len(s2d),
        "s2d_distinct_papers": len({c["paper_id"] for c in s2d}),
        "s2d_pairs_represented": sum(c["focus"]["combination_pair_multiplicity"] for c in s2d),
        "s2d_objective_comparable": sum(1 for c in s2d if c["focus"]["objective_comparable"]),
        "s2d_strategy_comparable": sum(1 for c in s2d if c["focus"]["strategy_comparable"]),
    }
    json.dump({"report": rep, "cases": new},
              open(os.path.join(OUT, "w4_sample_supplement.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
