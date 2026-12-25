#!/usr/bin/env python3
"""Step 8: flatten the shared-300 comparison into CSVs W6's review package can include directly.

Emits, under data/v93_d5k/:
  shared300_metric_table.csv        the 9-category table, both engines, with denominators
  shared300_analysis_a.csv          publication-level paired differences with clustered CIs
  shared300_analysis_b_cells.csv    the four-cell breakdown per reasoning component
  shared300_reproducibility.csv     the three reproducibility comparisons side by side
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402

# (category, metric key, denominator key or None, human label)
ROWS = [
    ("Extraction", "episodes", None, "episodes"),
    ("Extraction", "pairs", None, "pairs"),
    ("Extraction", "pairs_structural", "pairs", "structurally eligible pairs"),
    ("Extraction", "pairs_quantitative", "pairs", "quantitative pairs"),
    ("Objectives", "unique_objectives", None, "unique objectives"),
    ("Objectives", "episodes_with_objective", "episodes", "episodes with an objective"),
    ("Objectives", "pairs_with_objective", "pairs", "pairs with an objective"),
    ("Hypotheses", "unique_hypotheses", None, "UNIQUE hypotheses"),
    ("Hypotheses", "episodes_with_hypothesis", "episodes", "episodes with a hypothesis"),
    ("Hypotheses", "pair_hypothesis_associations", "pairs",
     "pair-hypothesis ASSOCIATIONS (not unique hypotheses)"),
    ("Strategy", "unique_strategies", None, "unique strategies"),
    ("Strategy", "episodes_with_strategy", "episodes", "strategy coverage (episodes)"),
    ("Strategy", "pairs_with_strategy", "pairs", "pairs with a strategy"),
    ("Mechanisms", "pairs_with_mechanism", "pairs", "mechanism coverage (pairs)"),

    ("Pocket reasoning", "residue_mentions", None, "residue mentions"),
    ("Pocket reasoning", "pairs_with_residue", "pairs", "pairs naming a residue"),
    ("Pocket reasoning", "pairs_with_interaction", "pairs", "pairs naming an interaction"),
    ("Pocket reasoning", "pairs_with_spatial", "pairs", "pairs with spatial reasoning"),
    ("Completeness", "pairs_obj_and_hyp", "pairs", "objective + hypothesis"),
    ("Completeness", "pairs_quant_obj_hyp", "pairs", "quantitative + both"),
    ("Completeness", "pairs_quant_obj_hyp_strategy", "pairs",
     "quantitative + both + strategy"),
    ("Quality", "pairs_value_suspect", "pairs", "suspect measurements (value)"),
    ("Quality", "pairs_unit_suspect", "pairs", "suspect measurements (unit)"),
    ("Quality", "pairs_unresolved_structure", "pairs", "unresolved structures"),
    ("Quality", "pairs_null_edit", "pairs", "null edits"),
    ("Quality", "pairs_with_comparison_quote", "pairs",
     "unsupported comparisons -- NOT MEASURABLE (see note row)"),
    ("Quality", "text_without_quote", "claims_total", "claims recorded with no quote at all"),
    ("Quality", "pairs_author_stated", "pairs", "author_stated attributions (QUARANTINED)"),
]


def main():
    mt = json.load(open(os.path.join(OUT, "shared300_metric_table.json")))
    ab = json.load(open(os.path.join(OUT, "shared300_analyses_ab.json")))
    npap = mt["gpt"]["n_papers"]

    p1 = os.path.join(OUT, "shared300_metric_table.csv")
    with open(p1, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "metric", "gpt", "claude", "denominator_metric",
                    "gpt_rate", "claude_rate", "claude_over_gpt",
                    "gpt_per_publication", "claude_per_publication"])
        for cat, key, den, label in ROWS:
            g, c = mt["gpt"][key], mt["claude"][key]
            gd = mt["gpt"].get(den) if den else None
            cd = mt["claude"].get(den) if den else None
            w.writerow([
                cat, label, g, c, den or "",
                f"{g/gd:.4f}" if gd else "", f"{c/cd:.4f}" if cd else "",
                f"{c/g:.2f}" if g else ("inf" if c else ""),
                f"{g/npap:.3f}", f"{c/npap:.3f}"])
        # Grounding rows come from the VALIDATED matcher (check_quote_verbatim.classify over
        # paper_text + tables + tables_original), never from a fresh substring match. A
        # first-principles matcher written for this workstream scored 72.2% of GPT change_quotes
        # absent against a validated residual of ~21%; shipping that number here would have
        # propagated a known auditor bug into the review package.
        qg = json.load(open(os.path.join(OUT, "shared300_quote_grounding.json")))
        for label, key in (("quoted spans present in some faithful reading",
                            "present_in_some_faithful_reading"),
                           ("quoted spans BYTE-EXACT", "byte_exact_share"),
                           ("quoted spans NOT locatable (unattributed residual, NOT a "
                            "fabrication rate)", "absent_share")):
            w.writerow(["Quality (validated matcher)", label,
                        qg["gpt"]["n_spans"], qg["claude"]["n_spans"], "quoted spans",
                        qg["gpt"][key], qg["claude"][key], "", "", ""])
        for fld in ("mechanism_quote",):
            gf, cf = qg["gpt"]["by_field"][fld], qg["claude"]["by_field"][fld]
            w.writerow(["Mechanisms (validated matcher)", "mechanism quotes located in packet",
                        gf["present"], cf["present"], "pairs_with_mechanism",
                        f"{gf['present']/gf['n']:.4f}", f"{cf['present']/cf['n']:.4f}",
                        "", "", ""])
            w.writerow(["Mechanisms (validated matcher)", "mechanism quotes BYTE-EXACT",
                        gf["exact"], cf["exact"], "pairs_with_mechanism",
                        f"{gf['exact']/gf['n']:.4f}", f"{cf['exact']/cf['n']:.4f}",
                        "", "", ""])
        w.writerow([])
        w.writerow(["NOTE", "comparison_quote is 2 non-null in 91,073 GPT pairs and ~0 in "
                    "Claude; 'unsupported comparisons' cannot be measured from it, and the "
                    "checker validates neither it nor mechanism_quote", "", "", "", "", "",
                    "", "", ""])
        w.writerow(["NOTE", "neither engine EVER records a claim text without a quote, so "
                    "quote presence does not discriminate; grounding does", "", "", "", "",
                    "", "", "", ""])
        w.writerow([])
        w.writerow(["Efficiency", "publications", npap, npap, "", "", "", "", "", ""])
        w.writerow(["Efficiency", "publications with ZERO pairs (valid zero yield)",
                    mt["gpt"]["n_papers_zero_yield"], mt["claude"]["n_papers_zero_yield"],
                    "publications", f"{mt['gpt']['n_papers_zero_yield']/npap:.4f}",
                    f"{mt['claude']['n_papers_zero_yield']/npap:.4f}", "", "", ""])

    p2 = os.path.join(OUT, "shared300_analysis_a.csv")
    with open(p2, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "metric", "gpt_mean_per_paper", "claude_mean_per_paper",
                    "mean_diff_claude_minus_gpt", "ci95_lo", "ci95_hi", "excludes_zero",
                    "papers_claude_higher", "papers_gpt_higher", "papers_tied", "n_papers"])
        A = ab["analysis_A_publication_level_paired"]
        scopes = [("shared300_unweighted", A["unweighted_shared300"]),
                  ("population_weighted_HT", A["weighted_population_estimate"])]
        for s, d in A["by_stratum"].items():
            scopes.append((f"stratum_{s}", d))
        for scope, d in scopes:
            for m, v in d.items():
                w.writerow([scope, m, v["gpt_mean_per_paper"], v["claude_mean_per_paper"],
                            v["mean_difference_claude_minus_gpt"],
                            v["ci95_clustered_by_paper"][0], v["ci95_clustered_by_paper"][1],
                            v["excludes_zero"], v["papers_claude_higher"],
                            v["papers_gpt_higher"], v["papers_tied"], v["n_papers"]])

    p3 = os.path.join(OUT, "shared300_analysis_b_cells.csv")
    with open(p3, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["component", "n_shared_pairs", "both", "gpt_only", "claude_only",
                    "neither", "gpt_rate", "claude_rate", "raw_agreement",
                    "jaccard_of_positive_sets", "share_of_agreement_from_neither_cell"])
        for k, v in ab["analysis_B_identical_pair"]["B4_reasoning_availability"].items():
            w.writerow([k, v["n_shared_pairs"], v["both"], v["gpt_only"], v["claude_only"],
                        v["neither"], v["gpt_rate"], v["claude_rate"], v["raw_agreement"],
                        v["jaccard_of_positive_sets"],
                        v["agreement_carried_by_neither_cell"]])

    paths = [p1, p2, p3]
    rp = os.path.join(OUT, "shared300_reproducibility.json")
    if os.path.exists(rp):
        rep = json.load(open(rp))
        p4 = os.path.join(OUT, "shared300_reproducibility.csv")
        with open(p4, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["comparison", "n_papers", "same_publications_as_gpt_claude",
                        "pair_jaccard_pooled", "pair_jaccard_mean_per_paper",
                        "quant_agreement_among_comparable", "component",
                        "both", "a_only", "b_only", "neither", "component_jaccard"])
            for key, same in (("GPT_vs_GPT_same_75", "yes"),
                              ("GPT_vs_CLAUDE_same_75", "yes (reference)"),
                              ("CLAUDE_vs_CLAUDE_different_papers", "NO - disjoint papers")):
                a = rep[key]
                ps = a["pair_selection"]
                onlys = [k for k in ps if k.endswith("_only")]
                for comp, v in a["reasoning_availability"].items():
                    co = [k for k in v if k.endswith("_only")]
                    w.writerow([key, a["n_papers"], same, ps["jaccard_pooled"],
                                ps["jaccard_mean_per_paper"],
                                a["quantitative_agreement"]["agreement_rate_among_comparable"],
                                comp, v["both"], v[co[0]], v[co[1]], v["neither"],
                                v["jaccard_of_positive_sets"]])
        paths.append(p4)

    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
