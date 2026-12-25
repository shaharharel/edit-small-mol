"""W2 follow-up: complete attribution denominators, and cofold coverage corrected for the
parent-target association.

THE CONSTRAINT THAT RESHAPES EVERY COVERAGE NUMBER
--------------------------------------------------
A cofolded structure gives structural context for the protein it was built against, and for no
other. A valid complex against a publication's primary target says nothing about that
publication's hERG counter-screen, its acetylcholinesterase safety panel or its androgen-receptor
selectivity assay. Those outcomes are correctly attributed to a DIFFERENT protein, so they are not
errors -- and they are also not covered by the parent's structure. Counting them as "cofold
available" inflates structural coverage.

So this module reports three separate things and never adds them:

* rows where a cofold was queued for the parent                      (what "cofold available" has
                                                                      been taken to mean)
* rows where the cofolded protein IS the protein the outcome was measured on  (actual coverage)
* rows where it demonstrably is NOT, split into legitimate counter-screens and genuine
  mis-attributions

ATTRIBUTION CLASS NAMES
-----------------------
The six requested names and the six measured classes are not the same vocabulary. The mapping is
stated per class, with what each measured class actually asserts, rather than assumed.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

D5K = os.path.join(REPO, "data", "v93_d5k")

CLASS_MAP = {
    "verified": {
        "measured_class": "directly_supported",
        "exact": True,
        "asserts": "the publication has exactly one protein target in ChEMBL and the outcome's "
                   "endpoint resolves to it; assigned_target is populated.",
    },
    "ambiguous": {
        "measured_class": "multi_target_outcome_specific",
        "exact": False,
        "asserts": "the PUBLICATION is multi-target, but the OUTCOME is not ambiguous: each row "
                   "carries a resolved per-outcome assigned_target (30,264 of 30,264 populated). "
                   "'Ambiguous' is the closest of the requested names but overstates the "
                   "uncertainty: the ambiguity is at the paper level and has been resolved at the "
                   "outcome level. Where identity could NOT separate competing assays, the record "
                   "is instead reported as 'ambiguous' in the MEASUREMENT file (220,354 sides), "
                   "which is a different file and a different row unit.",
    },
    "unresolved": {
        "measured_class": "plausible_unresolved",
        "exact": True,
        "asserts": "ChEMBL activity exists for these molecules in this publication but does not "
                   "pin one protein to this outcome. assigned_target is empty by design.",
    },
    "unsuitable": {
        "measured_class": "unsuitable_endpoint",
        "exact": True,
        "asserts": "the endpoint is not a single-protein readout at all (cell viability, "
                   "organism, ADMET, tissue). No protein attribution is possible or appropriate.",
    },
    "conflicting": {
        "measured_class": "conflicting",
        "exact": True,
        "asserts": "parent and product each resolve to a single protein and the two are disjoint. "
                   "Read as 'needs a look', NOT as 'the extraction is wrong': spot-checking "
                   "doc_129350 showed ChEMBL target-record GRANULARITY (a kinase curated "
                   "sometimes as the single protein and sometimes as the cyclin complex).",
    },
    "independently_uncheckable": {
        "measured_class": "no_chembl_evidence",
        "exact": False,
        "asserts": "This is NOT 'ChEMBL has nothing'. Document resolution is 164,302/164,302 and "
                   "parent and product resolve to a ChEMBL molecule on 164,302/164,302 rows. The "
                   "class means: the molecules resolve inside the matched publication, but no "
                   "activity survives the endpoint filter for this outcome. 'Independently "
                   "uncheckable' is broader than this class -- it should also take in the "
                   "endpoint_type_unrecognised rows spread across the OTHER five classes, which "
                   "are counted separately below and must not be double-counted.",
    },
}


def run() -> dict:
    ta = pd.read_parquet(os.path.join(D5K, "target_attribution.parquet"))

    def S(c):
        return ta[c].fillna("").astype(str)

    cls = S("attribution_class")
    # These columns are pandas 'string' dtype holding the LITERAL 'True'/'False'. `col == True`
    # returns 0 rows. Compare as strings.
    queued = S("cofold_queued_for_parent").isin(("True", "true"))
    matches = S("cofold_target_matches_attribution") == "True"
    conflicts = S("conflicts_with_cofold_input") == "True"
    uncheckable_target = ~matches & ~conflicts & queued
    genuine = conflicts & (cls == "directly_supported")
    counter = conflicts & (cls == "multi_target_outcome_specific")
    er = ta.endpoint_type_recognised.fillna(False)

    counts = {k: int(v) for k, v in Counter(cls).most_common()}
    n = len(ta)
    classes = {}
    for req, spec in CLASS_MAP.items():
        m = spec["measured_class"]
        classes[req] = {
            "measured_class": m, "n": counts.get(m, 0),
            "pct_of_164302": round(100 * counts.get(m, 0) / n, 2),
            "name_is_exact": spec["exact"], "what_it_asserts": spec["asserts"],
            "assigned_target_populated": int((S("assigned_target") != "")[cls == m].sum()),
            "endpoint_type_unrecognised": int((~er)[cls == m].sum()),
        }

    out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "row_unit": "ONE ROW PER OUTCOME of a quantitative-eligible CF-v93-GPT-3K pair. "
                    "164,302 rows / 61,900 pairs / 2,436 papers.",
        "attribution_denominators": {
            "denominator": n,
            "classes_sum_to_denominator": sum(counts.values()) == n,
            "classes": classes,
            "cross_cutting_not_a_seventh_class": {
                "endpoint_type_unrecognised": int((~er).sum()),
                "note": "spread across all six classes; counted here once so that "
                        "'independently uncheckable' can be stated at its true size without "
                        "double-counting no_chembl_evidence.",
                "uncheckable_union_no_chembl_evidence_OR_unrecognised_endpoint": int(
                    ((cls == "no_chembl_evidence") | (~er)).sum()),
            },
            "resolution_preconditions_all_met": {
                "document_resolved": int(ta.document_resolved.sum()),
                "parent_resolved": int(ta.parent_resolved.sum()),
                "product_resolved": int(ta.product_resolved.sum()),
            },
        },
        "cofold_coverage_corrected": {
            "why_the_correction_is_needed":
                "A structure built against the primary target does not give structural context to "
                "an unrelated selectivity or safety assay in the same publication. Outcomes whose "
                "own protein differs from the cofolded protein are NOT errors and are NOT covered.",
            "rows_with_a_cofold_queued_for_the_parent": {
                "outcome_rows": int(queued.sum()),
                "pairs": int(ta.loc[queued, "pair_uid"].nunique()),
                "papers": int(ta.loc[queued, "paper_id"].nunique()),
                "pct_of_all_outcome_rows": round(100 * int(queued.sum()) / n, 2),
                "caveat": "This is the figure that has been read as 'cofold available'. It is a "
                          "QUEUE fact about the parent, not a coverage fact about the outcome.",
            },
            "structurally_covered_verified": {
                "outcome_rows": int(matches.sum()),
                "pairs": int(ta.loc[matches, "pair_uid"].nunique()),
                "papers": int(ta.loc[matches, "paper_id"].nunique()),
                "pct_of_all_outcome_rows": round(100 * int(matches.sum()) / n, 2),
                "pct_of_queued_rows": round(100 * int(matches.sum()) / int(queued.sum()), 2),
                "definition": "the protein the cofold was run against IS the protein this "
                              "outcome's endpoint resolves to (accession-level agreement).",
            },
            "queued_but_NOT_structurally_covered": {
                "legitimate_counter_screens": {
                    "outcome_rows": int(counter.sum()),
                    "pairs": int(ta.loc[counter, "pair_uid"].nunique()),
                    "papers": int(ta.loc[counter, "paper_id"].nunique()),
                    "top_targets": {k: int(v) for k, v in
                                    Counter(S("target_name")[counter]).most_common(12)},
                    "verdict": "NOT cofold errors and NOT extraction errors. They are selectivity "
                               "and safety counter-screens correctly attributed to a different "
                               "protein. They are also not covered by the parent's structure.",
                },
                "genuine_mis_attributions": {
                    "outcome_rows": int(genuine.sum()),
                    "pairs": int(ta.loc[genuine, "pair_uid"].nunique()),
                    "papers": sorted(ta.loc[genuine, "paper_id"].unique().tolist()),
                    "distinct_parents": sorted(ta.loc[genuine, "parent_chembl"].unique().tolist()),
                    "CORRECTION_to_W2_PROGRESS":
                        "W2_PROGRESS.md D12 records '8 outcome rows / 4 pairs / 2 papers'. The "
                        "pair count is 5, not 4: doc_16524 contributes 2 pairs and doc_21066 "
                        "contributes 3. Rows (8), papers (2) and parents (2) are unchanged.",
                    "detail": [
                        {"paper": "doc_16524", "parent": "CHEMBL16326",
                         "endpoint": "strand transfer IC50",
                         "attributed": "CHEMBL3471 / Q7ZJM1 (HIV-1 integrase)",
                         "cofolded_against": "CHEMBL3457 / O88867 (a rodent accession)"},
                        {"paper": "doc_21066", "parent": "CHEMBL240597",
                         "endpoint": "FXR SRC1 recruitment EC50 / efficacy relative to CDCA",
                         "attributed": "CHEMBL2047 / Q96RI1 (bile acid receptor FXR)",
                         "cofolded_against": "CHEMBL5409 / Q8TDU6 (GPBAR1 / TGR5, a GPCR)"},
                    ],
                    "coverage_impact": {
                        "outcome_rows_removed_from_covered": int(genuine.sum()),
                        "all_queued_rows_on_the_affected_pairs": int(
                            (queued & ta.pair_uid.isin(set(ta.loc[genuine, "pair_uid"]))).sum()),
                        "all_queued_rows_in_the_affected_papers": int(
                            (queued & ta.paper_id.isin(set(ta.loc[genuine, "paper_id"]))).sum()),
                        "share_of_queued_rows_pct": round(
                            100 * int(genuine.sum()) / int(queued.sum()), 4),
                        "verdict": "negligible as a coverage number (0.017% of queued rows), "
                                   "material as a correctness finding: these two parents' "
                                   "structures must not be used as FXR or HIV-integrase "
                                   "complexes. b-transition is quarantining them.",
                    },
                },
                "target_comparison_impossible": {
                    "outcome_rows": int(uncheckable_target.sum()),
                    "pct_of_queued_rows": round(
                        100 * int(uncheckable_target.sum()) / int(queued.sum()), 2),
                    "by_attribution_class": {k: int(v) for k, v in
                                             Counter(cls[uncheckable_target]).most_common()},
                    "why": "these rows carry no assigned_target (plausible_unresolved, "
                           "no_chembl_evidence, unsuitable_endpoint, conflicting), so there is "
                           "nothing to compare the cofold input against. They are neither "
                           "confirmed covered nor confirmed uncovered. This gap was not stated "
                           "in W2_PROGRESS D8, which reported only the 14,794 matches and the "
                           "1,247 conflicts out of 46,997 queued rows.",
                },
            },
            "headline_correction": {
                "as_previously_readable": "46,997 outcome rows have a cofold",
                "verified_structural_coverage": "14,794 outcome rows (9.00% of 164,302); the "
                                                "queue figure overstates verified coverage by "
                                                "3.18x",
                "arithmetic": "46,997 = 14,794 verified + 1,239 counter-screens + 8 "
                              "mis-attributions + 30,956 not comparable",
                "closes": int(matches.sum()) + int(counter.sum()) + int(genuine.sum())
                          + int(uncheckable_target.sum()) == int(queued.sum()),
            },
            "further_discount_not_applied": {
                "queued_is_not_built": "W2 D10/D14: 3,530 of the 3,793 manifest keys are built; "
                                       "263 are not, 209 of them above the old 1,187-residue cap. "
                                       "Build status is per cofold key on the remote machines and "
                                       "is not joined into target_attribution.parquet, so every "
                                       "coverage figure above is QUEUED coverage and is an upper "
                                       "bound on BUILT coverage.",
                "product_side_is_zero_by_construction": "all 3,793 manifest rows have "
                                                        "role=parent; no product ligand is "
                                                        "queued at all.",
            },
        },
    }
    with open(os.path.join(D5K, "attribution_coverage_report.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
