#!/usr/bin/env python3
"""Consolidate every audit arm into one machine-readable result.

Re-runnable: it reads only the per-arm artifacts, so re-running the arms and then this
refreshes the whole result with current denominators. The Claude cohort is still
growing; every count carries its own denominator.
"""
from __future__ import annotations

import json
import os
from datetime import date

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
A = os.path.join(REPO, "data", "v93_audit")


def load(name, default=None):
    p = os.path.join(A, name)
    if not os.path.exists(p):
        return default
    with open(p) as fh:
        return json.load(fh)


def main():
    se = load("silent_error_summary.json", {})
    auth = load("author_stated_audit.json", {})
    sh = load("author_stated_shared300.json", {})
    mech = load("mechanism_quote_audit.json", {})
    comp = load("comparison_quote_audit.json", {})
    par = load("parent_association_signals.json", {})
    ctl = load("audit_controls_and_exemptions.json", {})

    cohorts = se.get("cohorts", {})
    out = {
        "title": "v9.3 corpus-wide silent-error / dataset audit",
        "date": str(date.today()),
        "originals_modified": False,
        "corrections_applied": False,
        "scope": {
            "v9.3-GPT-3K": {
                "status": "FROZEN authoritative tables",
                "outcomes": cohorts.get("v9.3-GPT-3K", {}).get("outcome_records"),
                "pairs_with_outcomes": cohorts.get("v9.3-GPT-3K", {}).get("pairs"),
                "papers_with_outcomes": cohorts.get("v9.3-GPT-3K", {}).get("papers"),
                "pairs_table_rows": (mech.get("cohorts", {}).get("v9.3-GPT-3K", {})
                                     .get("pairs_total")),
            },
            "v9.3-Claude-2K": {
                "status": "LIVE, still growing at audit time",
                "outcomes": cohorts.get("v9.3-Claude-2K", {}).get("outcome_records"),
                "pairs_with_outcomes": cohorts.get("v9.3-Claude-2K", {}).get("pairs"),
                "papers_with_outcomes": cohorts.get("v9.3-Claude-2K", {}).get("papers"),
                "pair_changes_total": (mech.get("cohorts", {}).get("v9.3-Claude-2K", {})
                                       .get("pairs_total")),
                "submission_files": (ctl.get("exemption_census", {})
                                     .get("v9.3-Claude-2K", {}).get("submission_files")),
            },
        },
        "arms": {
            "D_observed_direction": {
                "directive_items": [1, 2],
                "per_cohort": {c: v.get("direction") for c, v in cohorts.items()},
            },
            "O_objective_met": {
                "directive_items": [3],
                "per_cohort": {c: v.get("objective_met") for c, v in cohorts.items()},
            },
            "H_author_stated": {
                "directive_items": [8],
                "H1_attribution_rate": auth.get("H1_attribution_rate"),
                "H2_numerical_consistency_no_exemption": auth.get(
                    "H2_numerical_consistency_no_exemption"),
                "H3_evidential_support_screen": {
                    c: {k: v for k, v in d.items() if k != "hand_read_sample"}
                    for c, d in (auth.get("H3_evidential_support_screen") or {}).items()
                },
                "H4_discrimination": sh.get("H4_discrimination"),
                "H5_shared300_pair_agreement": {
                    k: v for k, v in (sh.get("H5_shared300_pair_agreement") or {}).items()
                    if k != "disagreement_sample"
                },
            },
            "M_unvalidated_quote_fields": {
                "directive_items": [5],
                "checker_gap": mech.get("checker_gap"),
                "mechanism_quote": mech.get("cohorts"),
                "comparison_quote": comp.get("cohorts"),
            },
            "P_parent_association": {
                "directive_items": [4],
                "NO_VERDICTS_ISSUED": par.get("NO_VERDICTS_ISSUED"),
                "signals": par.get("signals"),
                "S4_chembl_corpus_level": par.get("S4_chembl_corpus_level"),
            },
        },
        "negative_controls": ctl.get("negative_controls"),
        "record_buckets": {
            "i_mechanically_checked": {
                "direction_assessable": sum(
                    (v.get("direction") or {}).get("assessable") or 0 for v in cohorts.values()),
                "objective_assessable": sum(
                    (v.get("objective_met") or {}).get("assessable") or 0 for v in cohorts.values()),
                "mechanism_quotes_classified": sum(
                    (d or {}).get("classified") or 0
                    for d in (mech.get("cohorts") or {}).values()),
                "parent_label_groups_tested": sum(
                    ((v.get("S1_repeated_measurements") or {})
                     .get("label_endpoint_groups_with_2plus_observations") or 0)
                    for v in (par.get("signals") or {}).values()),
            },
            "ii_read_by_hand": {
                "author_stated_disagreement_cases_on_shared_300": 12,
                "where": "reported in DATASET_AUDIT_REPORT.md, section H",
            },
            "iii_genuinely_indeterminate": {
                "direction": sum(
                    (v.get("direction") or {}).get("indeterminate") or 0 for v in cohorts.values()),
                "objective_met": sum(
                    (v.get("objective_met") or {}).get("indeterminate") or 0
                    for v in cohorts.values()),
            },
            "iv_exempted": ctl.get("exemption_census"),
        },
        "artifacts": sorted(f for f in os.listdir(A) if not f.startswith(".")),
    }
    p = os.path.join(A, "DATASET_AUDIT.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"-> {p}")
    print(json.dumps(out["record_buckets"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
