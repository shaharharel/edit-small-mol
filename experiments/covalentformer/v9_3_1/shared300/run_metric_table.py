#!/usr/bin/env python3
"""Step 2: the 9-category metric table, both engines, on the shared 300.

Every rate carries its denominator. Every count is reported THREE ways:
  * raw on the shared 300 (the controlled experiment's own population),
  * split by stratum (gpt_double_read, enriched by design, vs remaining_production),
  * Horvitz-Thompson weighted population estimate, 1/inclusion_probability.

The two strata are never pooled unweighted into a population estimate.
"""
from __future__ import annotations

import json
import os
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import extract  # noqa: E402
from common import (GPT_TASKS, OUT, claude_submission_paths, nonempty,  # noqa: E402
                    norm_quote, shared300_roster)


def norm_text(s):
    if not nonempty(s):
        return None
    return " ".join(unicodedata.normalize("NFKC", s).split()).casefold()


# ---------------------------------------------------------------------------
# Quote grounding against the packet's own paper_text (identical for both engines,
# verified byte-identical in step 1, so one source serves both arms).
# ---------------------------------------------------------------------------

_TEXT = {}


def paper_text(doc):
    if doc not in _TEXT:
        p = os.path.join(GPT_TASKS, f"{doc}.json")
        try:
            t = json.load(open(p)).get("paper_text") or ""
        except Exception:
            t = ""
        _TEXT[doc] = {"raw": t, "norm": " ".join(unicodedata.normalize("NFKC", t).split())}
    return _TEXT[doc]


def grounding(doc, quote):
    """exact | whitespace_normalised | absent | no_quote -- the GPT 179/192 axis."""
    if not nonempty(quote):
        return "no_quote"
    t = paper_text(doc)
    if not t["raw"]:
        return "paper_text_unavailable"
    if quote.strip() in t["raw"]:
        return "exact"
    nq = norm_quote(quote)
    if nq and nq in t["norm"]:
        return "whitespace_normalised"
    return "absent"


# ---------------------------------------------------------------------------

def per_paper_metrics(rows, papers_delivered, roster):
    """paper_id -> dict of counts. Pairs with NO rows still appear, with zeros."""
    by_paper = defaultdict(list)
    for r in rows:
        by_paper[r["paper_id"]].append(r)
    out = {}
    for doc in sorted(papers_delivered):
        rs = by_paper.get(doc, [])
        eps = {r["episode_key"] for r in rs}
        eps_obj = {r["episode_key"] for r in rs if r["objective_text"]}
        eps_hyp = {r["episode_key"] for r in rs if r["hypothesis_text"]}
        eps_str = {r["episode_key"] for r in rs if r["strategy_text"]}
        uniq_obj = {norm_text(r["objective_text"]) for r in rs if r["objective_text"]}
        uniq_hyp = {norm_text(r["hypothesis_text"]) for r in rs if r["hypothesis_text"]}
        uniq_str = {norm_text(r["strategy_text"]) for r in rs if r["strategy_text"]}
        struct = [r for r in rs if r["resolved_replay"] and not r["null_edit_replay"]]
        quant = [r for r in rs if r["n_quant_outcomes"] > 0]
        mech = [r for r in rs if r["mechanism_quote"]]
        mech_g = Counter(grounding(doc, r["mechanism_quote"]) for r in mech)
        both = [r for r in rs if r["objective_text"] and r["hypothesis_text"]]
        q_both = [r for r in both if r["n_quant_outcomes"] > 0]
        q_both_s = [r for r in q_both if r["strategy_text"]]
        # "Ungrounded claims": MEASURED, not assumed. Neither engine ever records a text
        # without a quote (verified: 0 of 12,360 GPT objectives, 0 of 5,539 hypotheses, 0 of
        # 1,491 strategies; 0 in an 800-submission Claude sample) -- the contract enforces it
        # and both engines comply. So quote PRESENCE is not a discriminating metric and the
        # real question is whether the quote is FINDABLE in the paper the packet shipped.
        gr = Counter()
        for r in rs:
            for field in ("objective_quote", "hypothesis_quote", "strategy_quote",
                          "change_quote", "mechanism_quote"):
                if nonempty(r.get(field)):
                    gr[f"{field}:{grounding(doc, r[field])}"] += 1
        ungrounded = sum(v for k, v in gr.items() if k.endswith(":absent"))
        claims = sum(v for k, v in gr.items())
        text_without_quote = sum(
            (1 if (r["objective_text"] and not r["objective_quote"]) else 0)
            + (1 if (r["hypothesis_text"] and not r["hypothesis_quote"]) else 0)
            + (1 if (r["strategy_text"] and not r["strategy_quote"]) else 0)
            for r in rs)
        out[doc] = {
            "stratum": roster[doc]["stratum"],
            "weight": roster[doc]["weight"],
            # Extraction
            "episodes": len(eps), "pairs": len(rs),
            "pairs_structural": len(struct), "pairs_quantitative": len(quant),
            # Objectives
            "unique_objectives": len(uniq_obj), "episodes_with_objective": len(eps_obj),
            "pairs_with_objective": sum(1 for r in rs if r["objective_text"]),
            # Hypotheses -- unique vs associations kept strictly apart
            "unique_hypotheses": len(uniq_hyp), "episodes_with_hypothesis": len(eps_hyp),
            "pair_hypothesis_associations": sum(1 for r in rs if r["hypothesis_text"]),
            # Strategy
            "unique_strategies": len(uniq_str), "episodes_with_strategy": len(eps_str),
            "pairs_with_strategy": sum(1 for r in rs if r["strategy_text"]),
            # Mechanisms
            "pairs_with_mechanism": len(mech),
            "mechanism_grounding": dict(mech_g),
            "mechanism_grounded_any": mech_g["exact"] + mech_g["whitespace_normalised"],
            "mechanism_exact": mech_g["exact"],
            "mechanism_absent": mech_g["absent"],
            # Pocket reasoning
            "pairs_with_residue": sum(1 for r in rs if r["has_residue"]),
            "pairs_with_interaction": sum(1 for r in rs if r["has_interaction"]),
            "pairs_with_spatial": sum(1 for r in rs if r["has_spatial"]),
            "residue_mentions": sum(r["n_residue_mentions"] for r in rs),
            # Completeness
            "pairs_obj_and_hyp": len(both),
            "pairs_quant_obj_hyp": len(q_both),
            "pairs_quant_obj_hyp_strategy": len(q_both_s),
            # Quality
            "pairs_value_suspect": sum(1 for r in rs if r["value_suspect"]),
            "pairs_unit_suspect": sum(1 for r in rs if r["unit_suspect"]),
            "pairs_unresolved_structure": sum(1 for r in rs if not r["resolved_replay"]),
            "pairs_null_edit": sum(1 for r in rs if r["null_edit_replay"]),
            "pairs_with_comparison_quote": sum(1 for r in rs if r["comparison_quote"]),
            "ungrounded_claims": ungrounded, "claims_total": claims,
            "text_without_quote": text_without_quote,
            "quote_grounding": dict(gr),
            "quotes_exact": sum(v for k, v in gr.items() if k.endswith(":exact")),
            "quotes_whitespace_normalised": sum(
                v for k, v in gr.items() if k.endswith(":whitespace_normalised")),
            "pairs_author_stated": sum(1 for r in rs if r["author_stated"]),
            "zero_yield": len(rs) == 0,
        }
    return out


COUNT_KEYS = [k for k in (
    "episodes", "pairs", "pairs_structural", "pairs_quantitative",
    "unique_objectives", "episodes_with_objective", "pairs_with_objective",
    "unique_hypotheses", "episodes_with_hypothesis", "pair_hypothesis_associations",
    "unique_strategies", "episodes_with_strategy", "pairs_with_strategy",
    "pairs_with_mechanism", "mechanism_grounded_any", "mechanism_exact", "mechanism_absent",
    "pairs_with_residue", "pairs_with_interaction", "pairs_with_spatial", "residue_mentions",
    "pairs_obj_and_hyp", "pairs_quant_obj_hyp", "pairs_quant_obj_hyp_strategy",
    "pairs_value_suspect", "pairs_unit_suspect", "pairs_unresolved_structure",
    "pairs_null_edit", "pairs_with_comparison_quote", "ungrounded_claims", "claims_total",
    "text_without_quote", "quotes_exact", "quotes_whitespace_normalised",
    "pairs_author_stated")]


def aggregate(pp: dict) -> dict:
    agg = {"n_papers": len(pp),
           "n_papers_zero_yield": sum(1 for v in pp.values() if v["zero_yield"])}
    for k in COUNT_KEYS:
        agg[k] = sum(v[k] for v in pp.values())
    for stratum in ("gpt_double_read", "remaining_production"):
        sub = {d: v for d, v in pp.items() if v["stratum"] == stratum}
        agg[f"stratum_{stratum}"] = {
            "n_papers": len(sub),
            **{k: sum(v[k] for v in sub.values()) for k in COUNT_KEYS},
        }
    # Horvitz-Thompson: sum(count_i / pi_i) estimates the 5,000-paper-pool total.
    agg["weighted_population_estimate"] = {
        k: round(sum(v[k] * v["weight"] for v in pp.values()), 1) for k in COUNT_KEYS}
    agg["weighted_population_estimate"]["n_papers"] = round(
        sum(v["weight"] for v in pp.values()), 1)
    return agg


def main():
    roster = shared300_roster()
    papers = set(roster)
    csubs = claude_submission_paths()
    claude_delivered = {d for d in papers if csubs.get(d)}

    g_rows = extract.gpt_pairs(papers)
    c_rows = extract.claude_pairs(papers)
    gpt_delivered = papers  # every shared paper has a GPT primary reading by construction
    import pandas as pd
    rd = pd.read_parquet(os.path.join(os.path.dirname(extract.GPT_TABLES), "tables",
                                      "readings.parquet"))
    gpt_delivered = set(rd[rd.paper_id.isin(papers)].paper_id.unique())

    # The COMMON population: papers delivered by BOTH engines. Analyses A and B run here.
    common = gpt_delivered & claude_delivered

    g_pp = per_paper_metrics(g_rows, common, roster)
    c_pp = per_paper_metrics(c_rows, common, roster)

    out = {
        "date": "2026-12-24",
        "workstream": "W3 shared-300 controlled comparison, step 2: the metric table",
        "definitions_status": ("PROVISIONAL-W1. Workstream 1's unified definitions had not "
                               "landed in data/v93_d5k/ when this ran; every rule here is "
                               "applied IDENTICALLY to both engines and tagged in "
                               "shared300/extract.py."),
        "population": {
            "shared_papers_in_draw": len(papers),
            "gpt_delivered_a_reading": len(gpt_delivered),
            "claude_delivered_a_submission": len(claude_delivered),
            "common_population_used_for_A_and_B": len(common),
            "claude_undelivered": sorted(papers - claude_delivered),
            "gpt_undelivered": sorted(papers - gpt_delivered),
        },
        "note_on_strata": ("gpt_double_read inclusion probability 0.394737; "
                           "remaining_production 0.082721; enrichment 4.77x. Never pooled "
                           "unweighted into a population estimate."),
        "gpt": aggregate(g_pp),
        "claude": aggregate(c_pp),
        "command": ("conda run -n quris python experiments/covalentformer/v9_3_1/shared300/"
                    "run_metric_table.py"),
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "shared300_metric_table.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(OUT, "shared300_per_paper_gpt.json"), "w") as fh:
        json.dump(g_pp, fh, indent=1)
    with open(os.path.join(OUT, "shared300_per_paper_claude.json"), "w") as fh:
        json.dump(c_pp, fh, indent=1)
    print(json.dumps({"population": out["population"]}, indent=1))
    for eng in ("gpt", "claude"):
        a = out[eng]
        print(f"\n--- {eng} --- papers={a['n_papers']} zero_yield={a['n_papers_zero_yield']}")
        for k in COUNT_KEYS:
            print(f"  {k:36s} {a[k]:8d}")
    print("\nwrote", os.path.join(OUT, "shared300_metric_table.json"))


if __name__ == "__main__":
    main()
