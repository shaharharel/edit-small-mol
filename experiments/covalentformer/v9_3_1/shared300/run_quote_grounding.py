#!/usr/bin/env python3
"""Step 3: quotation GROUNDING for both engines on the shared 300.

This is the second of the three axes the mandate requires the mechanism finding to be split
into (volume / grounding / applicability), and it is deliberately NOT measured with a fresh
matcher. ``check_quote_verbatim.classify`` is reused verbatim, because a first-principles
matcher written for this step reproduced the exact failure QUOTE_VERBATIM_NOTE.json records:
it scored 72.2% of GPT change_quotes ABSENT, against a validated residual of 21%, because it
searched only ``paper_text`` and handled neither ellipses nor line-break hyphenation.

Two things this adds beyond the existing audit:
  1. it runs over the GPT cohort as well, which the Claude-only audit never did; and
  2. it runs the packet-damage correlation the note lists as 'next' and never analysed --
     testing whether ABSENT concentrates in packets that announce their own table damage,
     which is the benign render-hypothesis explanation for the residual.

The packet is byte-identical between engines (step 1), so both arms are scored against the
same haystacks: paper_text, tables and tables_original.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extract  # noqa: E402
from check_quote_verbatim import classify  # noqa: E402
from common import GPT_TASKS, OUT, shared300_roster  # noqa: E402

FIELDS = ("objective_quote", "hypothesis_quote", "strategy_quote",
          "change_quote", "mechanism_quote")
PRESENT = {"EXACT", "NORMALISED_WHITESPACE", "NORMALISED_LINEBREAK_HYPHENATION",
           "NORMALISED_UNICODE", "NORMALISED_UNICODE_AND_HYPHENATION",
           "ELIDED_QUOTE_ALL_SEGMENTS_PRESENT", "PRESENT_ONCE_PAGE_FURNITURE_REMOVED"}

_HAY = {}


def haystacks(doc):
    if doc not in _HAY:
        try:
            t = json.load(open(os.path.join(GPT_TASKS, f"{doc}.json")))
        except Exception:
            _HAY[doc] = ({}, {})
            return _HAY[doc]
        hay = {}
        if isinstance(t.get("paper_text"), str):
            hay["paper_text"] = t["paper_text"]
        for tk in ("tables", "tables_original"):
            if t.get(tk) is not None:
                hay[tk] = json.dumps(t[tk], ensure_ascii=False)
        pe = (t.get("page_evidence") or {})
        summ = pe.get("summary") or {}
        # NOTE: check_quote_verbatim.packet_damage reads pe['n_lost'], but the packet puts the
        # counters under pe['summary']. That helper therefore returns None for every paper and
        # is why the render hypothesis was never actually tested. Read the right level here.
        dmg = {"n_lost": summ.get("n_lost") or 0,
               "n_raster": summ.get("n_raster") or 0,
               "n_inconclusive": summ.get("n_inconclusive") or 0,
               "n_figures": summ.get("n_figures") or 0,
               "has_render_directives": bool(pe.get("render_directives"))}
        dmg["any_damage"] = bool(dmg["n_lost"] or dmg["n_raster"] or dmg["n_inconclusive"])
        _HAY[doc] = (hay, dmg)
    return _HAY[doc]


def score(rows, engine):
    verdicts = Counter()
    by_field = defaultdict(Counter)
    dmg_cross = defaultdict(Counter)
    per_paper = defaultdict(Counter)
    examples = []
    for r in rows:
        hay, dmg = haystacks(r["paper_id"])
        if not hay:
            continue
        for f in FIELDS:
            q = r.get(f)
            if not isinstance(q, str) or not q.strip():
                continue
            v, src = classify(q, hay)
            verdicts[v] += 1
            by_field[f][v] += 1
            present = v in PRESENT
            per_paper[r["paper_id"]]["n"] += 1
            per_paper[r["paper_id"]]["present" if present else "not_present"] += 1
            key = "damaged_packet" if dmg["any_damage"] else "clean_packet"
            dmg_cross[key]["n"] += 1
            dmg_cross[key]["present" if present else "not_present"] += 1
            if v == "ABSENT" and len(examples) < 25:
                examples.append({"engine": engine, "paper": r["paper_id"], "field": f,
                                 "packet_damage": dmg, "quote_head": q[:160]})
    tot = sum(verdicts.values())
    out = {
        "n_spans": tot,
        "verdicts": dict(verdicts.most_common()),
        "rates": {k: round(v / tot, 4) for k, v in verdicts.most_common()} if tot else {},
        "present_in_some_faithful_reading": round(
            sum(v for k, v in verdicts.items() if k in PRESENT) / tot, 4) if tot else None,
        "byte_exact_share": round(verdicts["EXACT"] / tot, 4) if tot else None,
        "absent_share": round(verdicts["ABSENT"] / tot, 4) if tot else None,
        "by_field": {f: {"n": sum(c.values()),
                         "exact": c["EXACT"],
                         "present": sum(v for k, v in c.items() if k in PRESENT),
                         "absent": c["ABSENT"],
                         "elided_segment_missing": c["ELIDED_QUOTE_A_SEGMENT_IS_MISSING"],
                         "verdicts": dict(c.most_common())}
                     for f, c in sorted(by_field.items())},
        "packet_damage_control": {
            k: {"n_spans": c["n"],
                "present": c["present"],
                "not_present": c["not_present"],
                "not_present_rate": round(c["not_present"] / c["n"], 4) if c["n"] else None}
            for k, c in dmg_cross.items()},
        "absent_examples": examples,
    }
    return out


def main():
    roster = shared300_roster()
    papers = set(roster)
    g = extract.gpt_pairs(papers)
    c = extract.claude_pairs(papers)
    out = {
        "date": "2026-12-24",
        "workstream": "W3 shared-300 controlled comparison, step 3: quotation grounding",
        "matcher": ("experiments/covalentformer/v9_3_1/check_quote_verbatim.classify, reused "
                    "unchanged. Haystacks: paper_text + tables + tables_original, byte-identical "
                    "between engines per shared300_packet_identity.json."),
        "caveat": ("ABSENT is NOT a fabrication rate. QUOTE_VERBATIM_NOTE.json: the leading "
                   "explanation is table-derived quotes read off PAGE RENDERS, which are in the "
                   "PDF and absent from the packet by design. The packet_damage_control below "
                   "is the first direct test of that hypothesis."),
        "gpt": score(g, "gpt"),
        "claude": score(c, "claude"),
        "command": ("conda run -n quris python experiments/covalentformer/v9_3_1/shared300/"
                    "run_quote_grounding.py"),
    }
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "shared300_quote_grounding.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)
    for e in ("gpt", "claude"):
        a = out[e]
        print(f"--- {e}: {a['n_spans']} spans  present={a['present_in_some_faithful_reading']} "
              f"exact={a['byte_exact_share']} absent={a['absent_share']}")
        for f, d in a["by_field"].items():
            print(f"    {f:18s} n={d['n']:6d} exact={d['exact']:6d} "
                  f"present={d['present']:6d} absent={d['absent']:5d}")
        print("    damage control:", json.dumps(a["packet_damage_control"]))
    print("wrote", p)


if __name__ == "__main__":
    main()
