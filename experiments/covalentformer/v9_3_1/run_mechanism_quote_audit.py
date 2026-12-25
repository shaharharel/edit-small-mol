#!/usr/bin/env python3
"""Arm M: `mechanism_quote` grounding across BOTH cohorts (directive item 5).

WHY THIS ARM EXISTS. The shipped checker never looks at this field:

    $ grep -c mechanism_quote tools/check_my_submission.py
    0

So a mechanism_quote that is not in the paper at all ships at zero checker errors, in
both cohorts. No measurement of it exists. This arm is the first.

METHOD. The quote is classified against the packet's own text layer and tables with the
verbatim classifier already built for `change_quote` (check_quote_verbatim.py), which
handles the four failure modes that cost that arm four wrong answers: whitespace,
line-break hyphenation, unicode codepoints, and ELLIPSES. A substring match can never
match an elided quote, so scoring one ABSENT measures the matcher.

LIMITS, stated up front. `paper_text` is a lossy text layer: rastered tables and
figure art are not in it by construction, and readers were instructed to recover those
from page renders. An ABSENT verdict is therefore an UNATTRIBUTED RESIDUAL, not a
fabrication finding. Packet damage is reported alongside it so the two can be
correlated rather than conflated.

Read-only. Nothing is modified.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import date

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

from check_quote_verbatim import classify, packet_damage  # noqa: E402

CLAUDE_ROOT = os.path.join(REPO, "data", "v93_claude_cohort", "workspaces")
GPT_TASKS = os.path.join(REPO, "data", "v9_3_prod3000", "tasks_final")
PRESENT = {
    "EXACT", "NORMALISED_WHITESPACE", "NORMALISED_LINEBREAK_HYPHENATION",
    "NORMALISED_UNICODE", "NORMALISED_UNICODE_AND_HYPHENATION",
    "ELIDED_QUOTE_ALL_SEGMENTS_PRESENT", "PRESENT_ONCE_PAGE_FURNITURE_REMOVED",
}


def haystacks(task: dict) -> dict:
    hay = {}
    if isinstance(task.get("paper_text"), str):
        hay["paper_text"] = task["paper_text"]
    for tk in ("tables", "tables_original"):
        tv = task.get(tk)
        if tv is not None:
            hay[tk] = json.dumps(tv, ensure_ascii=False)
    return hay


def load_task_gpt(doc):
    p = os.path.join(GPT_TASKS, f"{doc}.json")
    return json.load(open(p)) if os.path.exists(p) else None


_CT = None


def load_task_claude(doc):
    global _CT
    if _CT is None:
        _CT = {}
        for p in glob.glob(f"{CLAUDE_ROOT}/claude_*/tasks/*.json"):
            _CT.setdefault(os.path.basename(p)[:-5], p)
    p = _CT.get(doc)
    return json.load(open(p)) if p else None


FIELD = "mechanism_quote"  # set from --field


def gpt_quotes():
    """(paper_id, pair_uid, before, after, quote) for every non-null mechanism_quote."""
    import pandas as pd
    t = os.path.join(REPO, "data", "v93_production_reference", "tables", "pairs.parquet")
    pairs = pd.read_parquet(t)
    tot = len(pairs)
    out = []
    for r in pairs.itertuples():
        q = getattr(r, FIELD, None)
        if isinstance(q, str) and q.strip():
            out.append((r.paper_id, r.pair_uid, r.before_label, r.after_label, q))
    return out, tot


def claude_quotes():
    out, tot = [], 0
    subs = [p for p in glob.glob(f"{CLAUDE_ROOT}/claude_*/answers/*.json")
            if not p.endswith(".meta.json")]
    for path in sorted(subs):
        ws = path.split(os.sep)[-3]
        doc = os.path.basename(path)[:-5]
        try:
            j = json.load(open(path))
        except Exception:
            continue
        for ep in j.get("episodes") or []:
            for pi, p in enumerate(ep.get("pair_changes") or []):
                tot += 1
                q = p.get(FIELD)
                if isinstance(q, str) and q.strip():
                    out.append((doc, f"{ep.get('episode_id')}|{pi}", p.get("before"),
                                p.get("after"), q, ws))
    return out, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "data", "v93_audit"))
    ap.add_argument("--field", default="mechanism_quote",
                    choices=["mechanism_quote", "comparison_quote"],
                    help="Both are pair-level string quote fields the shipped checker "
                         "never validates. Verified in the shipped bundle: the checker "
                         "DOES validate episode objective/hypothesis/strategy quotes, "
                         "constraint quotes, change_quote and intent_pair_link_quote; "
                         "mechanism_quote and comparison_quote are the only two it does not.")
    args = ap.parse_args()
    global FIELD
    FIELD = args.field
    rng = random.Random(20261224)

    gq, gpt_pairs_total = gpt_quotes()
    cq, cla_pairs_total = claude_quotes()
    print(f"GPT mechanism_quotes {len(gq)}/{gpt_pairs_total} pairs; "
          f"Claude {len(cq)}/{cla_pairs_total} pairs", flush=True)

    results, rows = {}, []
    for cohort, quotes, total_pairs, loader in (
        ("v9.3-GPT-3K", [(a, b, c, d, e, None) for a, b, c, d, e in gq], gpt_pairs_total, load_task_gpt),
        ("v9.3-Claude-2K", cq, cla_pairs_total, load_task_claude),
    ):
        verdicts, no_task = Counter(), 0
        dmg_by_verdict = defaultdict(Counter)
        decoy = Counter()
        task_cache, docs = {}, sorted({q[0] for q in quotes})
        for doc, pk, bl, al, q, ws in quotes:
            if doc not in task_cache:
                try:
                    task_cache[doc] = loader(doc)
                except Exception:
                    task_cache[doc] = None
            task = task_cache[doc]
            if not task:
                no_task += 1
                verdicts["PACKET_UNAVAILABLE"] += 1
                continue
            hay = haystacks(task)
            if not hay:
                verdicts["PACKET_HAS_NO_TEXT_LAYER"] += 1
                continue
            v, src = classify(q, hay)
            verdicts[v] += 1
            d = packet_damage(task)
            dmg_by_verdict["present" if v in PRESENT else v][
                "render_directives" if d.get("has_render_directives") else "no_render_directives"] += 1
            rows.append({
                "cohort": cohort, "paper_id": doc, "pair_key": pk, "workspace": ws,
                "before_label": bl, "after_label": al,
                "original": {FIELD: q},
                "derived": {"verdict": v, "found_in": src},
                "flags": {"present_in_some_faithful_reading": v in PRESENT},
                "packet_damage": d,
                "correction_provenance": {
                    "arm": f"M_{FIELD}_grounding", "applied": False,
                    "note": "checker never validates this field", "date": str(date.today()),
                },
            })
            # NEGATIVE CONTROL: the same quote against a different paper's packet.
            # A classifier that says PRESENT here is matching noise, not evidence.
            if len(docs) > 1:
                dec = doc
                while dec == doc:
                    dec = rng.choice(docs)
                if dec not in task_cache:
                    try:
                        task_cache[dec] = loader(dec)
                    except Exception:
                        task_cache[dec] = None
                dt = task_cache[dec]
                if dt:
                    dh = haystacks(dt)
                    if dh:
                        dv, _ = classify(q, dh)
                        decoy["present" if dv in PRESENT else "absent_or_unmatched"] += 1

        n = sum(verdicts.values())
        present = sum(v for k, v in verdicts.items() if k in PRESENT)
        exact = verdicts.get("EXACT", 0)
        dtot = sum(decoy.values())
        results[cohort] = {
            "pairs_total": total_pairs,
            "pairs_with_a_mechanism_quote": len(quotes),
            "field_usage_rate": len(quotes) / total_pairs if total_pairs else None,
            "classified": n,
            "packet_unavailable": no_task,
            "verdicts": dict(verdicts.most_common()),
            "present_in_some_faithful_reading": present,
            "present_rate": present / n if n else None,
            "byte_exact": exact,
            "byte_exact_rate": exact / n if n else None,
            "absent": verdicts.get("ABSENT", 0),
            "absent_rate": verdicts.get("ABSENT", 0) / n if n else None,
            "elided_segment_missing": verdicts.get("ELIDED_QUOTE_A_SEGMENT_IS_MISSING", 0),
            "affected_pairs_absent": len({
                (r["paper_id"], r["pair_key"]) for r in rows
                if r["cohort"] == cohort and r["derived"]["verdict"] == "ABSENT"
            }),
            "negative_control_decoy_packet": {
                "tested": dtot, "classified_present": decoy.get("present", 0),
                "false_present_rate": decoy.get("present", 0) / dtot if dtot else None,
            },
            "absent_vs_packet_render_dependence": {
                k: dict(v) for k, v in dmg_by_verdict.items()
            },
        }

    absent_rows = [r for r in rows if r["derived"]["verdict"] == "ABSENT"]
    out = {
        "date": str(date.today()), "originals_modified": False,
        "arm": f"M  {FIELD} grounding (directive item 5)",
        "checker_gap": {
            "field": FIELD,
            "occurrences_in_tools_check_my_submission_py": 0,
            "consequence": "a non-verbatim mechanism_quote ships at 0 checker errors in BOTH cohorts",
        },
        "cohorts": results,
        "absent_sample": rng.sample(
            [{k: r[k] for k in ("cohort", "paper_id", "before_label", "after_label",
                                "original", "packet_damage")} for r in absent_rows],
            min(30, len(absent_rows))) if absent_rows else [],
        "limitations": [
            "paper_text is a lossy text layer; rastered tables and figure art are absent "
            "from it by construction. ABSENT is an unattributed residual, NOT a "
            "fabrication rate.",
            "Tables are searched in both shipped forms, serialised as JSON, so a quote "
            "spanning cells may fail a contiguous match for formatting reasons alone.",
            "Field usage rates are not comparable as quality: the field is optional in "
            "the contract and a cohort that leaves it null cannot be ungrounded in it.",
        ],
    }
    with open(os.path.join(args.out, f"{FIELD}_audit.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    with open(os.path.join(args.out, f"{FIELD}_records.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
