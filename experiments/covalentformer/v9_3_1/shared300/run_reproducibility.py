#!/usr/bin/env python3
"""Step 6: GPT-GPT, Claude-Claude and GPT-Claude reproducibility.

THE MANDATE'S OPEN QUESTION, ANSWERED: "the authoritative GPT adapter selects one primary
passing reading per paper by design, so its 149 duplicates are not exposed as competing
assignments through that path -- find whether the raw readings are reachable another way."

They ARE. ``V93Reference.primary_only()`` filters by ``reading_uid``, but the underlying
parquet tables are not filtered: ``pairs.parquet`` carries 87,133 primary and 3,940 DUPLICATE
reading rows, ``readings.parquet`` carries all 3,140 readings (2,991 primary + 149 duplicate),
and ``outcomes``/``episodes`` are reading-keyed in the same way. Reading the tables directly,
without the adapter, exposes both readings as competing assignments. ``duplicates.parquet``
additionally ships a precomputed per-paper agreement row (jaccard, parent_agreement,
product_agreement, outcome_agreement, hypothesis_presence_agreement), which is reused here as
a cross-check on the recomputation rather than as the measurement.

DESIGN PROPERTY THAT MAKES THIS A CONTROLLED COMPARISON: all 75 papers of the oversampled
``gpt_double_read`` stratum are GPT double-read papers (verified: 75/75 appear in both the GPT
duplicates manifest and in readings.parquet with >1 reading). So on those 75 papers,
GPT-GPT and GPT-Claude are measured on THE SAME PUBLICATIONS.

KNOWN LIMIT, stated rather than papered over: Claude's 75 scheduled internal duplicates are
DISJOINT from the shared 300 (overlap 0), and 56 of 75 were delivered. Claude-Claude is
therefore measured on a different, fresh-pool paper population and is NOT matched to the other
two comparisons. It bounds Claude's self-consistency; it does not sit on the same papers.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extract  # noqa: E402
from common import (OUT, claude_submission_paths, load_claude_submission,  # noqa: E402
                    shared300_roster)
from run_analyses_ab import COMPONENTS, best, values_agree  # noqa: E402


def index_by(rows, key):
    idx = defaultdict(list)
    for r in rows:
        if r.get(key):
            idx[r[key]].append(r)
    return idx


def compare(rows_a, rows_b, label_a, label_b, papers, key="identity_replay"):
    """Identical machinery to analysis B, so the three comparisons are commensurable.

    ``key`` selects the pair identity: ``identity_replay`` is the canonical DIRECTED structural
    identity (the default, and what analysis B uses); ``identity_label`` is the corpus's own
    label-based key, reported alongside because it is the only key available where an answer
    key does not cover the papers, and because duplicates.parquet uses it.
    """
    rows_a = [r for r in rows_a if r["paper_id"] in papers]
    rows_b = [r for r in rows_b if r["paper_id"] in papers]
    ia, ib = index_by(rows_a, key), index_by(rows_b, key)
    ka, kb = set(ia), set(ib)
    both = ka & kb
    per_paper = []
    for d in papers:
        sa = {k for k in ka if k[0] == d}
        sb = {k for k in kb if k[0] == d}
        if sa or sb:
            per_paper.append(len(sa & sb) / len(sa | sb))
    comp = {}
    for name, pred in COMPONENTS.items():
        c4 = Counter()
        for k in both:
            x, y = best(ia[k], pred), best(ib[k], pred)
            c4["both" if (x and y) else f"{label_a}_only" if x else
               f"{label_b}_only" if y else "neither"] += 1
        n = sum(c4.values())
        dis = c4[f"{label_a}_only"] + c4[f"{label_b}_only"]
        comp[name] = {
            **{k: c4[k] for k in ("both", f"{label_a}_only", f"{label_b}_only", "neither")},
            "raw_agreement": round((c4["both"] + c4["neither"]) / n, 4) if n else None,
            "jaccard_of_positive_sets": round(c4["both"] / (c4["both"] + dis), 4) if (c4["both"] + dis) else None,
        }
    vb = Counter(values_agree(ia[k], ib[k]) for k in both)
    comparable = sum(v for k, v in vb.items() if k in (
        "all_shared_endpoints_agree", "partial_agreement", "shared_endpoint_values_disagree"))
    return {
        "arms": f"{label_a} vs {label_b}",
        "pair_identity_key": key,
        "n_papers": len(papers),
        "pair_selection": {
            f"{label_a}_identities": len(ka), f"{label_b}_identities": len(kb),
            "both": len(both), f"{label_a}_only": len(ka - kb),
            f"{label_b}_only": len(kb - ka),
            "jaccard_pooled": round(len(both) / len(ka | kb), 4) if (ka | kb) else None,
            "jaccard_mean_per_paper": round(sum(per_paper) / len(per_paper), 4) if per_paper else None,
        },
        "quantitative_agreement": {
            "verdicts": dict(vb.most_common()),
            "comparable_pairs": comparable,
            "agreement_rate_among_comparable": round(
                vb["all_shared_endpoints_agree"] / comparable, 4) if comparable else None,
        },
        "reasoning_availability": comp,
    }


def claude_double_read_rows(dup_map):
    """Two row-lists for the Claude papers delivered twice, split by workspace."""
    a_rows, b_rows, used = [], [], {}
    subs = claude_submission_paths()
    for doc, wss in dup_map.items():
        paths = sorted(subs.get(doc) or [])
        if len(paths) < 2:
            continue
        used[doc] = [p.split(os.sep)[-3] for p in paths[:2]]
    papers = set(used)
    allrows = extract.claude_pairs(papers, which="all")
    for r in allrows:
        if r["paper_id"] not in used:
            continue
        ws = used[r["paper_id"]]
        if r["reading_key"] == ws[0]:
            a_rows.append(r)
        elif r["reading_key"] == ws[1]:
            b_rows.append(r)
    return a_rows, b_rows, papers


def main():
    import pandas as pd
    roster = shared300_roster()
    dbl = {d for d, m in roster.items() if m["stratum"] == "gpt_double_read"}

    # ---- GPT-GPT on the 75, from the RAW tables (adapter bypassed on purpose) ----
    g_all = extract.gpt_pairs(dbl, which="all")
    g_prim = [r for r in g_all if r["reading_key"] in set(
        pd.read_parquet(os.path.join(extract.GPT_TABLES, "readings.parquet"))
        .query("reading_role == 'primary'").reading_uid)]
    prim_uids = {r["reading_key"] for r in g_prim}
    g_dup = [r for r in g_all if r["reading_key"] not in prim_uids]
    gg = compare(g_prim, g_dup, "gptA", "gptB", dbl)
    gg_lab = compare(g_prim, g_dup, "gptA", "gptB", dbl, key="identity_label")

    # ---- GPT-Claude on the SAME 75 ----
    c_prim = extract.claude_pairs(dbl)
    gc75 = compare(g_prim, c_prim, "gpt", "claude", dbl)
    gc75_lab = compare(g_prim, c_prim, "gpt", "claude", dbl, key="identity_label")

    # ---- Claude-Claude on the delivered internal duplicates (DIFFERENT papers) ----
    dup_map = json.load(open(os.path.join(
        os.path.dirname(extract.GPT_TABLES), "..", "v93_claude_cohort",
        "DUPLICATE_READINGS.json")))["pairs"]
    ca, cb, cpapers = claude_double_read_rows(dup_map)
    cc = compare(ca, cb, "claudeA", "claudeB", cpapers)
    cc_lab = compare(ca, cb, "claudeA", "claudeB", cpapers, key="identity_label")

    # ---- cross-check against the shipped duplicates.parquet ----
    dq = pd.read_parquet(os.path.join(extract.GPT_TABLES, "duplicates.parquet"))
    dq75 = dq[dq.paper_id.isin(dbl)]
    shipped = {
        "n_rows_on_the_75": len(dq75),
        "mean_jaccard_shipped": round(float(pd.to_numeric(dq75.jaccard, errors="coerce").mean()), 4),
        "mean_parent_agreement": round(float(pd.to_numeric(dq75.parent_agreement, errors="coerce").mean()), 4),
        "mean_product_agreement": round(float(pd.to_numeric(dq75.product_agreement, errors="coerce").mean()), 4),
        "mean_outcome_agreement": round(float(pd.to_numeric(dq75.outcome_agreement, errors="coerce").mean()), 4),
        "mean_hypothesis_presence_agreement": round(float(pd.to_numeric(
            dq75.hypothesis_presence_agreement, errors="coerce").mean()), 4),
        "note": ("Shipped agreement is computed on the corpus's own LABEL-based pair identity; "
                 "the recomputation above uses canonical structural identity. They answer the "
                 "same question with different keys and are expected to differ slightly."),
    }

    out = {
        "date": "2026-12-24",
        "workstream": "W3 shared-300 controlled comparison, step 6: reproducibility",
        "raw_duplicate_readings_reachable": True,
        "how": ("read data/v93_production_reference/tables/{pairs,outcomes,episodes,readings}"
                ".parquet directly and filter on reading_role; the adapter's primary_only() is "
                "the only thing that hides the 149 duplicate readings (3,940 duplicate pairs)."),
        "design_property": ("all 75 papers of the oversampled gpt_double_read stratum carry BOTH "
                            "GPT readings, so GPT-GPT and GPT-Claude below are on the same 75 "
                            "publications."),
        "claude_claude_limit": ("Claude's internal duplicates are disjoint from the shared 300 "
                               f"(overlap 0); {len(cpapers)} papers delivered twice, from the "
                               "fresh pool. Not matched to the other two comparisons."),
        "GPT_vs_GPT_same_75": gg,
        "GPT_vs_CLAUDE_same_75": gc75,
        "CLAUDE_vs_CLAUDE_different_papers": cc,
        "label_keyed_replicas": {
            "why": ("the same three comparisons on the corpus's own label-based pair key, so "
                    "they stay commensurable with duplicates.parquet and with each other"),
            "GPT_vs_GPT_same_75": gg_lab,
            "GPT_vs_CLAUDE_same_75": gc75_lab,
            "CLAUDE_vs_CLAUDE_different_papers": cc_lab,
        },
        "shipped_duplicates_parquet_crosscheck": shipped,
        "command": ("conda run -n quris python experiments/covalentformer/v9_3_1/shared300/"
                    "run_reproducibility.py"),
    }
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "shared300_reproducibility.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=1)
    for k in ("GPT_vs_GPT_same_75", "GPT_vs_CLAUDE_same_75", "CLAUDE_vs_CLAUDE_different_papers"):
        a = out[k]
        print(f"\n=== {k}  ({a['n_papers']} papers)")
        print("  pair selection:", json.dumps(a["pair_selection"]))
        print("  quantitative:", json.dumps(a["quantitative_agreement"]))
        for comp, v in a["reasoning_availability"].items():
            print(f"    {comp:20s} J={v['jaccard_of_positive_sets']}  raw={v['raw_agreement']}  {v}")
    print("\nshipped crosscheck:", json.dumps(shipped, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
