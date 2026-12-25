"""W2 follow-up: reconcile every denominator in the attribution and measurement files.

THE QUESTION THIS ANSWERS
-------------------------
The two cohorts hold 91,073 (CF-v93-GPT-3K) + 66,395 (CF-v93-Claude-2K) = 157,468 raw PAIR rows,
while ``target_attribution.parquet`` holds 164,302 rows. The 6,834 difference has been read as
"extra pair rows that need explaining". It is not that, and the comparison cannot be made as
stated, for two reasons that this module measures rather than asserts:

1. ``target_attribution.parquet`` is scoped to ONE corpus. Every row of it descends from a
   CF-v93-GPT-3K pair; the Claude cohort contributes zero rows. So 66,395 does not belong on the
   left-hand side at all.
2. Its ROW UNIT is the OUTCOME, not the pair. A pair with eleven measured endpoints is eleven
   rows. Attribution has to be expressible per outcome, because a selectivity counter-screen in
   the same publication resolves to a different protein from the on-target assay.

Both are checked here against the source tables, key by key, and the exact chain is emitted so the
data dictionary can name the row unit unambiguously.

The module also reconciles the measurement chain 61,900 pairs -> 164,302 outcomes -> 321,722
sides. "Two sides per outcome" is an approximation: a side exists only where a value PARSED, so
the true ratio is 1.958 and the shortfall is enumerated by cause.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

D5K = os.path.join(REPO, "data", "v93_d5k")
PREF = os.path.join(REPO, "data", "v93_production_reference", "tables")
CLAUDE = os.path.join(REPO, "data", "v93_claude2k_ingest")


def _s(x):
    return x.fillna("").astype(str)


def run() -> dict:
    pairs = pd.read_parquet(os.path.join(PREF, "pairs.parquet"))
    outcomes = pd.read_parquet(os.path.join(PREF, "outcomes.parquet"))
    ta = pd.read_parquet(os.path.join(D5K, "target_attribution.parquet"),
                         columns=["outcome_uid", "pair_uid", "paper_id", "episode_uid"])
    mv = pd.read_parquet(os.path.join(D5K, "measurement_validation.parquet"),
                         columns=["outcome_uid", "pair_uid", "paper_id", "side"])

    # The corpus stores flags as the STRINGS '0'/'1'. astype(bool) makes '0' truthy.
    uq = pairs[_s(pairs.use_quantitative) == "1"]
    o_uq = outcomes[outcomes.pair_uid.isin(set(uq.pair_uid))]
    placeholder = _s(o_uq.outcome_is_placeholder).isin(("1", "True", "true"))
    kept = o_uq[~placeholder]

    ta_o, ta_p = set(_s(ta.outcome_uid)), set(_s(ta.pair_uid))
    chain_ok = {
        "ta_rows_equal_distinct_outcome_uids": int(len(ta)) == int(ta.outcome_uid.nunique()),
        "ta_outcomes_equal_kept_outcomes": ta_o == set(_s(kept.outcome_uid)),
        "ta_pairs_equal_quantitative_eligible_pairs": ta_p == set(_s(uq.pair_uid)),
        "ta_outcomes_subset_of_gpt_outcomes": ta_o.issubset(set(_s(outcomes.outcome_uid))),
    }

    # per-pair fan-out: this is what the 164,302 actually is
    fan = ta.groupby("pair_uid").size()
    fan_dist = fan.value_counts().sort_index()

    # one-to-many targets: does any outcome row get duplicated per target?
    tgt = pd.read_parquet(os.path.join(D5K, "target_attribution.parquet"),
                          columns=["outcome_uid", "assigned_target", "n_shared_protein_targets",
                                   "attribution_class"])
    multi = _s(tgt.attribution_class) == "multi_target_outcome_specific"

    # measurement chain
    sides_per_outcome = mv.groupby("outcome_uid").size()
    zero = ta_o - set(_s(mv.outcome_uid))
    zero_rows = outcomes[outcomes.outcome_uid.isin(zero)]

    claude = {}
    cp = os.path.join(CLAUDE, "reference", "pairs.csv")
    if os.path.exists(cp):
        cpa = pd.read_csv(cp, low_memory=False, usecols=["pair_uid", "use_quantitative"])
        cou = pd.read_csv(os.path.join(CLAUDE, "reference", "outcomes.csv"),
                          low_memory=False, usecols=["outcome_uid", "pair_uid"])
        claude = {
            "snapshot": "data/v93_claude2k_ingest/reference/ (owned by d5k-ingest, still being "
                        "written at the time of this read)",
            "pairs": int(len(cpa)),
            "pairs_use_quantitative_1": int((cpa.use_quantitative == 1).sum()),
            "outcomes": int(len(cou)),
            "pair_uids_shared_with_gpt_corpus": int(
                len(set(_s(cpa.pair_uid)) & set(_s(pairs.pair_uid)))),
            "outcome_uids_shared_with_gpt_corpus": int(
                len(set(_s(cou.outcome_uid)) & set(_s(outcomes.outcome_uid)))),
            "rows_contributed_to_target_attribution": int(
                len(set(_s(cou.outcome_uid)) & ta_o)),
            "rows_contributed_to_measurement_validation": int(
                len(set(_s(cou.outcome_uid)) & set(_s(mv.outcome_uid)))),
        }

    out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "the_premise_as_posed": {
            "claim": "91,073 GPT pair rows + 66,395 Claude pair rows = 157,468; "
                     "target_attribution.parquet has 164,302; explain the extra 6,834.",
            "verdict": "The subtraction compares two different things and the 6,834 is not a "
                       "quantity that exists. target_attribution.parquet is GPT-only and its row "
                       "unit is the OUTCOME, not the pair.",
        },
        "row_unit": {
            "target_attribution.parquet":
                "ONE ROW PER OUTCOME (outcome_uid) of a quantitative-eligible pair of the "
                "CF-v93-GPT-3K corpus. NOT per pair, and NOT per pair x target: an outcome that "
                "resolves to several proteins is still one row, carrying attribution_class "
                "'multi_target_outcome_specific' and the per-outcome assigned_target.",
            "measurement_validation.parquet":
                "ONE ROW PER PARSED MEASUREMENT SIDE (before/after) of those outcomes.",
            "one_to_many_targets_do_NOT_create_rows": {
                "distinct_outcome_uid": int(ta.outcome_uid.nunique()),
                "rows": int(len(ta)),
                "duplicate_outcome_uid_rows": int(len(ta) - ta.outcome_uid.nunique()),
                "multi_target_outcome_specific_rows": int(multi.sum()),
            },
        },
        "attribution_chain": {
            "gpt_pairs_total": int(len(pairs)),
            "gpt_pairs_use_quantitative_1": int(len(uq)),
            "gpt_pairs_use_quantitative_0": int(len(pairs) - len(uq)),
            "outcomes_on_those_pairs": int(len(o_uq)),
            "minus_placeholder_no_value_recorded": int(placeholder.sum()),
            "target_attribution_rows": int(len(ta)),
            "arithmetic": f"{len(o_uq)} - {int(placeholder.sum())} = {len(o_uq) - int(placeholder.sum())}",
            "closes": bool(len(o_uq) - int(placeholder.sum()) == len(ta)),
            "placeholder_outcome_kind": {k: int(v) for k, v in
                                         o_uq[placeholder].outcome_kind.value_counts().items()},
            "outcomes_per_pair": {str(k): int(v) for k, v in fan_dist.items() if k <= 12},
            "outcomes_per_pair_max": int(fan.max()),
            "outcomes_per_pair_mean": round(float(fan.mean()), 3),
            "claude_cohort_rows_in_this_file": 0,
            "checks": {k: bool(v) for k, v in chain_ok.items()},
        },
        "measurement_chain": {
            "target_attribution_rows_in": int(len(ta)),
            "theoretical_sides_if_every_outcome_had_two": int(2 * len(ta)),
            "measurement_validation_rows": int(len(mv)),
            "shortfall": int(2 * len(ta) - len(mv)),
            "sides_per_outcome_mean": round(float(len(mv) / len(ta)), 3),
            "outcomes_with_two_sides": int((sides_per_outcome == 2).sum()),
            "outcomes_with_one_side": int((sides_per_outcome == 1).sum()),
            "outcomes_with_zero_sides": int(len(zero)),
            "arithmetic": f"{int((sides_per_outcome == 2).sum())}*2 + "
                          f"{int((sides_per_outcome == 1).sum())} = {len(mv)}",
            "closes": bool(2 * int((sides_per_outcome == 2).sum())
                           + int((sides_per_outcome == 1).sum()) == len(mv)),
            "zero_side_outcome_kind": {k: int(v) for k, v in
                                       zero_rows.outcome_kind.value_counts().items()},
            "zero_side_parse_failed_before": {k: int(v) for k, v in
                                              _s(zero_rows.parse_failed_before)
                                              .value_counts().items()},
            "distinct_pairs_in_measurement_file": int(mv.pair_uid.nunique()),
            "pairs_with_no_parsed_side": int(len(ta_p) - mv.pair_uid.nunique()),
            "side_counts": {k: int(v) for k, v in mv.side.value_counts().items()},
        },
        "source_table_totals_for_reference": {
            "CF-v93-GPT-3K": {"papers": 2991, "pairs": int(len(pairs)),
                              "outcomes": int(len(outcomes))},
            "CF-v93-Claude-2K": claude,
        },
        "what_this_does_not_reconcile": [
            "The 61,900 vs 58,996 quantitative-eligible pair-count difference is W1's "
            "(d5k-ingest's) reconciliation and is not re-derived here.",
            "The Claude cohort's own ChEMBL validation does not exist: see the measurement "
            "quality report for why it cannot be built from the tables as they stand.",
        ],
    }
    with open(os.path.join(D5K, "denominator_reconciliation.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
