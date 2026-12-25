"""W2 follow-up: the measurement-agreement rates, each with its own numerator and denominator.

TWO DIFFERENT NUMBERS WERE BEING QUOTED AS ONE
----------------------------------------------
W2 published 96.38% and 95.63%. They are not the same statistic and neither is a restatement of
the other:

* **96.38% = 45,416 / 47,123** -- the FULL population, BOTH sides (before and after) of every
  quantitative-eligible outcome, restricted to sides where exactly one ChEMBL measurement is
  admissible on identity AND a numerical comparison is defined.
* **95.63% = 3,176 / 3,321** -- the true arm of the negative control: a seeded 25,000-OUTCOME
  sample, **BEFORE SIDE ONLY** (`value_before_numeric` against `parent_smiles`), because the
  control's job is to break one link in the identity chain of a single side and watch agreement
  collapse. Its value is the contrast with the decoys (2.32% / 0.88%), not the rate itself.

So the residual "4.37%" is 145 of 3,321 control-sample sides, while the residual of the published
headline is 1,707 of 47,123. Both are partitioned here, over their own denominators.

COVERAGE IS REPORTED, NOT IMPLIED
---------------------------------
47,123 is 14.65% of the 321,722 measurement sides. A transcription-agreement rate measured on one
side in seven says nothing about the other six: those are sides ChEMBL either does not curate
(unmatched) or curates with several assays that identity cannot separate (ambiguous). Both
denominators are given below.

WHAT AGREEMENT MEANS HERE
-------------------------
ChEMBL is a SECOND EXTRACTION OF OVERLAPPING SOURCE MATERIAL. Both readers read the same printed
table. These are TRANSCRIPTION-agreement rates; they bound transcription error and confirm no
measurement.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from experiments.covalentformer.v9_3_1.w2_chembl_core import load_cache  # noqa: E402
from experiments.covalentformer.v9_3_1.w2_measurement_validation import classify  # noqa: E402

D5K = os.path.join(REPO, "data", "v93_d5k")
SAME = ("exact_agreement", "compatible_after_normalization")

# The user's six discrepancy categories -> this matcher's classes. Stated, not assumed equal.
CATEGORY_MAP = {
    "unit_scaling": ["unit_scale_discrepancy"],
    "rounding": ["rounding_difference"],
    "censoring": ["censoring_difference"],
    "assay_mismatch": ["substantive_disagreement"],      # shares its class with the next
    "transcription_error": ["substantive_disagreement"],  # NOT separable from the previous
    "unresolved": ["near_agreement_unexplained"],
}


def _digits(s):
    if not isinstance(s, str):
        return None
    d = "".join(re.findall(r"\d", s)).lstrip("0").rstrip("0")
    return d or None


def partition(df: pd.DataFrame) -> dict:
    """Partition a residual into the six requested categories over its own denominator."""
    ac = df.agreement_class.fillna("").astype(str)
    sd = df[ac == "substantive_disagreement"]
    dg_o = [_digits(x) for x in sd.our_value_str] if len(sd) else []
    dg_c = [_digits(repr(x)) if pd.notna(x) else None for x in sd.chembl_standard_value] \
        if len(sd) else []
    same_digits = sum(1 for a, b in zip(dg_o, dg_c) if a and a == b)
    tt = sd.chembl_target_type.fillna("<none>").value_counts() if len(sd) else pd.Series(dtype=int)
    nonprot = int(sum(v for k, v in tt.items() if k != "SINGLE PROTEIN"))
    dec = df.loc[ac == "unit_scale_discrepancy", "decade_label"].fillna("").astype(str)
    return {
        "denominator": int(len(df)),
        "unit_scaling": {
            "n": int((ac == "unit_scale_discrepancy").sum()),
            "by_decade": {k: int(v) for k, v in Counter(dec).items()},
        },
        "rounding": {"n": int((ac == "rounding_difference").sum())},
        "censoring": {"n": int((ac == "censoring_difference").sum())},
        "assay_mismatch_OR_transcription_error": {
            "n": int(len(sd)),
            "separable": False,
            "why_not": "An assay is admitted on IDENTITY and a record reaches this class only "
                       "when EXACTLY ONE ChEMBL assay is admissible. There is therefore no rival "
                       "assay to prefer, and a wrong-assay match and a mis-transcribed digit "
                       "present identically: two readers of one publication reporting different "
                       "numbers for what each believes is the same measurement. Separating them "
                       "needs the cited table, which the packet text does not localise.",
            "evidence_that_bears_on_the_split": {
                "digits_identical_between_readers": int(same_digits),
                "digits_identical_note": "Contrast the 1000x class, where the digits are "
                                         "identical in 515 of 537 and the disagreement is "
                                         "therefore about the UNIT LABEL. Here the digits "
                                         "themselves differ, so a shared unit misreading does "
                                         "not explain this class.",
                "chembl_target_type": {k: int(v) for k, v in tt.items()},
                "non_single_protein_target_type": nonprot,
                "non_single_protein_note": "A cell-line / organism / no-target ChEMBL record "
                                           "matched to our endpoint is WEAK evidence of an assay "
                                           "mismatch; it is not proof, and the complement is not "
                                           "proof of transcription error.",
                "also_disagree_on_censoring": int(
                    (sd.relation_class.fillna("") != "same_relation").sum()) if len(sd) else 0,
                "chembl_flags_data_validity": int(sd.chembl_data_validity.notna().sum())
                if len(sd) else 0,
                "our_value_suspect_flag_set": (
                    int((sd.our_value_suspect.fillna("").astype(str) == "1").sum())
                    if len(sd) and "our_value_suspect" in sd.columns else None),
            },
        },
        "unresolved": {
            "n": int((ac == "near_agreement_unexplained").sum()),
            "definition": "within 3x, same unit string, same relation, not explained by the "
                          "significant figures either number was printed to. Inside the "
                          "literature's own 2-3x assay reproducibility band (Landrum & Riniker "
                          "JCIM 2024), so it is reported as unresolved rather than as an error.",
        },
    }


def control_true_arm(n: int = 25000, seed: int = 0) -> dict:
    """Re-run the negative control's TRUE arm, keeping the full class breakdown this time.

    Reproduces w2_negative_control.run()'s selection exactly (same n, same seed, same
    before-side-only construction), so the 95.63% is recovered and then partitioned.
    """
    from src.covalentformer_eval.adapters.v93_reference import V93Reference
    cache = load_cache()
    acts, doc_map = cache["activities"], cache["doi_to_doc"]
    paper_doi, keymap, smi2key = (cache["paper_to_doi"], cache["chembl_key_to_id"],
                                  cache["our_smiles_to_key"])
    by_doc_mol = {}
    for doc, rows in acts.items():
        for r in rows:
            by_doc_mol.setdefault((doc, r["mol"]), []).append(r)

    ref = V93Reference()
    pairs = ref.eligible_pairs("quantitative")
    oc = ref._table("outcomes")
    oc = oc[oc.pair_uid.isin(set(pairs.pair_uid))]
    oc = oc[~oc.outcome_is_placeholder.astype(str).isin(("1", "True", "true"))]
    oc = oc.join(pairs.set_index("pair_uid")[["parent_smiles"]], on="pair_uid")
    oc = oc[oc.value_before_numeric.notna()]
    if len(oc) > n:
        oc = oc.sample(n, random_state=seed)

    rows = []
    for row in oc.itertuples(index=False):
        doc = doc_map.get(paper_doi.get(row.paper_id))
        if not doc:
            continue
        k = smi2key.get(row.parent_smiles)
        cid = keymap.get(k) if k else None
        if not cid:
            continue
        ours = {"endpoint": getattr(row, "endpoint", None),
                "units": getattr(row, "units", None),
                "value_numeric": float(row.value_before_numeric),
                "value_str": row.value_before if isinstance(row.value_before, str) else None,
                "relation": getattr(row, "censor_before", None)}
        r = classify(ours, by_doc_mol.get((doc, cid), []))
        r["our_value_str"] = ours["value_str"]
        r["our_value_suspect"] = getattr(row, "value_suspect", None)
        rows.append(r)
    df = pd.DataFrame(rows)
    ac = df.agreement_class.fillna("").astype(str)
    comparable = int((df.match_state == "comparable").sum())
    defined = comparable - int((ac == "not_quantitatively_comparable").sum())
    same = int(ac.isin(SAME).sum())
    resid = df[(df.match_state == "comparable") & (~ac.isin(SAME))
               & (ac != "not_quantitatively_comparable")]
    return {
        "construction": "seeded sample of n=25,000 outcomes (random_state=0), BEFORE SIDE ONLY "
                        "(value_before_numeric vs parent_smiles). This is the control's true arm.",
        "n_records": int(len(df)),
        "match_state": {k: int(v) for k, v in Counter(df.match_state.dropna()).items()},
        "numerator_same_number": same,
        "denominator_numerically_defined": defined,
        "agreement_rate_pct": round(100 * same / defined, 2) if defined else None,
        "residual_n": int(len(resid)),
        "residual_pct": round(100 * len(resid) / defined, 2) if defined else None,
        "residual_partition": partition(resid),
        "decoy_arms_for_contrast": "see negative_control.json: decoy_molecule 2.32%, "
                                   "decoy_endpoint 0.88%, decoy_document denominator 1",
    }


def run() -> dict:
    mv = pd.read_parquet(os.path.join(D5K, "measurement_validation.parquet"))
    ac = mv.agreement_class.fillna("").astype(str)
    ms = mv.match_state.fillna("").astype(str)
    comparable = int((ms == "comparable").sum())
    nqc = int((ac == "not_quantitatively_comparable").sum())
    defined = comparable - nqc
    same = int(ac.isin(SAME).sum())
    resid = mv[(ms == "comparable") & (~ac.isin(SAME)) & (ac != "not_quantitatively_comparable")]

    engines = {"CF-v93-GPT-3K": {
        "source": "data/v93_d5k/measurement_validation.parquet",
        "n_sides": int(len(mv)),
        "n_outcomes": int(mv.outcome_uid.nunique()),
        "n_pairs": int(mv.pair_uid.nunique()),
        "n_papers": int(mv.paper_id.nunique()),
        "numerator_same_number": same,
        "denominator_single_admissible_and_comparison_defined": defined,
        "agreement_rate_pct": round(100 * same / defined, 2),
        "coverage": {
            "denominator_as_share_of_all_sides_pct": round(100 * defined / len(mv), 2),
            "all_sides": int(len(mv)),
            "sides_ambiguous": int((ac == "ambiguous").sum()),
            "sides_unmatched": int((ac == "unmatched").sum()),
            "sides_comparable_but_no_numerical_comparison": nqc,
            "outcomes_with_at_least_one_defined_side": int(
                mv.loc[(ms == "comparable") & (ac != "not_quantitatively_comparable"),
                       "outcome_uid"].nunique()),
            "all_outcomes": 164302,
        },
        "residual_n": int(len(resid)),
        "residual_pct_of_denominator": round(100 * len(resid) / defined, 2),
        "residual_partition": partition(resid),
    }}

    cl = os.path.join(D5K, "measurement_validation_claude.parquet")
    if os.path.exists(cl):
        c = pd.read_parquet(cl)
        cac = c.agreement_class.fillna("").astype(str)
        cms = c.match_state.fillna("").astype(str)
        ccomp = int((cms == "comparable").sum())
        cnqc = int((cac == "not_quantitatively_comparable").sum())
        cdef = ccomp - cnqc
        csame = int(cac.isin(SAME).sum())
        cres = c[(cms == "comparable") & (~cac.isin(SAME))
                 & (cac != "not_quantitatively_comparable")]
        engines["CF-v93-Claude-2K"] = {
            "source": "data/v93_d5k/measurement_validation_claude.parquet "
                      "(snapshot: data/v93_d5k/claude_snapshot/SNAPSHOT.json)",
            "n_sides": int(len(c)),
            "n_outcomes": int(c.outcome_uid.nunique()),
            "n_pairs": int(c.pair_uid.nunique()),
            "n_papers": int(c.paper_id.nunique()),
            "numerator_same_number": csame,
            "denominator_single_admissible_and_comparison_defined": cdef,
            "agreement_rate_pct": round(100 * csame / cdef, 2) if cdef else None,
            "coverage": {
                "denominator_as_share_of_all_sides_pct": round(100 * cdef / len(c), 2),
                "all_sides": int(len(c)),
                "sides_ambiguous": int((cac == "ambiguous").sum()),
                "sides_unmatched": int((cac == "unmatched").sum()),
                "sides_comparable_but_no_numerical_comparison": cnqc,
            },
            "residual_n": int(len(cres)),
            "residual_pct_of_denominator": round(100 * len(cres) / cdef, 2) if cdef else None,
            "residual_partition": partition(cres),
            "comparability_caveat":
                "Same ChEMBL release, same document and molecule resolution, same admissibility "
                "rule and the same classify(). The Claude tables carry no parsed numeric columns, "
                "so values were parsed at match time with outcome_semantics.parse_value. That "
                "path was CHECKED rather than assumed: on a seeded 20,000-row sample of the GPT "
                "outcomes, parse_value(value_before).point reproduces the shipped "
                "value_before_numeric in 20,000/20,000 and .censor reproduces censor_before in "
                "20,000/20,000. The remaining caveat is that the Claude ingest was still being "
                "written, so this arm is scoped to the recorded snapshot.",
        }
    else:
        engines["CF-v93-Claude-2K"] = {
            "status": "not built",
            "reason": "run w2_claude_measurement.py (snapshot, cache, match)",
        }

    out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "framing": "ChEMBL is a second extraction of overlapping source material, not independent "
                   "experimental replication. Every rate here is a TRANSCRIPTION-agreement rate "
                   "between two readers of the same printed table. It bounds transcription error "
                   "and confirms no measurement.",
        "the_two_headline_numbers_are_different_statistics": {
            "96.38_pct": "full population, both sides, denominator 47,123 -- see "
                         "engines.CF-v93-GPT-3K",
            "95.63_pct": "negative-control true arm, seeded 25,000-outcome sample, BEFORE SIDE "
                         "ONLY, denominator 3,321 -- see control_true_arm",
            "do_not_combine": "They share neither denominator nor construction. The 4.37% "
                              "residual belongs to the control arm; the full population's "
                              "residual is 3.62%.",
        },
        "category_map_requested_to_measured": CATEGORY_MAP,
        "engines": engines,
        "control_true_arm": control_true_arm(),
    }
    with open(os.path.join(D5K, "measurement_quality_report.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
