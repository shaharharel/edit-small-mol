"""W2 follow-up: THREE INDEPENDENT quantitative eligibility flags.

WHY THREE AND NOT ONE
---------------------
A single ``quantitative_eligible`` boolean is wrong for this corpus, and the reason is exact.
If a publication prints ``mM`` where it means ``uM`` throughout a table, every ABSOLUTE potency
taken from that table is wrong by 1000x -- but the RATIO between two values in the same column is
unaffected, and so is the DIRECTION of the change. A record can therefore be unusable for absolute
potency and perfectly usable for relative and directional work. One boolean cannot express that,
and collapsing the three either throws away usable records or ships broken ones.

So this module establishes three flags INDEPENDENTLY. None is derived from another:

* ``absolute_*``     -- can this side's number be used as an absolute quantity on a known scale?
                        (SIDE-level; an outcome-level 'both sides' roll-up is also provided.)
* ``relative_*``     -- is the before/after FOLD CHANGE usable?           (OUTCOME-level)
* ``directional_*``  -- is the SIGN of the before/after change usable?    (OUTCOME-level)

THE TEST THAT DECIDES THE RELATIVE FLAG (not an assertion -- a measurement)
--------------------------------------------------------------------------
"A fold change survives a scaling error" is only true when BOTH sides carry the SAME error. A pair
where one side is mis-scaled and the other is not is broken in the ratio too, and can invert the
direction. So for every outcome with a confirmed decade conflict this module asks whether the
conflict is present on both sides with the same signed fold, and, where it is one-sided, whether
correcting the affected side FLIPS the observed direction. The answer is reported per record and
in the summary; it is never assumed.

PROPAGATION
-----------
A confirmed conflict is evidence about its printed column, not only about the one value ChEMBL
happened to curate. Where every ChEMBL-checkable side of a (paper, table, unit) group is
confirmed-conflicting, the conflict is propagated to that group's unchecked sides as
``propagated_decade_conflict`` -- a DISTINCT state from ``confirmed_decade_conflict``, never merged
with it. Mixed groups are never propagated into.
``repair.unit_suspect`` is NOT used as the conflict source: it flags by magnitude, names no
location, and catches only 121 of the 537 1000x records (22.5%).

ORIGINAL AND DERIVED VALUES ARE KEPT SEPARATE in every row: our printed string, our parsed number,
our unit-normalised number, ChEMBL's as-published value and ChEMBL's standardised value all occupy
their own columns. Nothing here writes back to an extraction record and no value is corrected.

TRI-STATE BY DESIGN
-------------------
Each flag has a ``*_status`` string and a conservative ``*_eligible`` boolean. The boolean is True
only for states that are positively usable; ``at_risk_*`` states are False in the boolean and named
in the status, so that a downstream filter cannot silently absorb an unverified risk.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from experiments.covalentformer.v9_3_1.w2_measurement_validation import to_nm  # noqa: E402

D5K = os.path.join(REPO, "data", "v93_d5k")
PREF = os.path.join(REPO, "data", "v93_production_reference", "tables")
VERSION = "w2-eligibility-1"

# agreement classes in which a numerical comparison against ChEMBL actually happened
CHECKABLE = frozenset({
    "exact_agreement", "compatible_after_normalization", "rounding_difference",
    "censoring_difference", "unit_scale_discrepancy", "substantive_disagreement",
    "near_agreement_unexplained",
})
# classes in which ChEMBL positively corroborates our number
CORROBORATING = frozenset({
    "exact_agreement", "compatible_after_normalization", "rounding_difference",
    "near_agreement_unexplained",
})
CENSOR_TOKENS = ("<", ">", "<=", ">=", "~", ">>", "<<")


def _s(series: pd.Series) -> pd.Series:
    """Boolean-ish and string columns in this corpus arrive as pandas 'string' dtype with <NA>.
    Comparing those with == silently yields NA, which boolean indexing then drops. Always go
    through here."""
    return series.fillna("").astype(str)


# ---------------------------------------------------------------------------
# side level
# ---------------------------------------------------------------------------
def build_sides(mv: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame({
        "outcome_uid": _s(mv.outcome_uid), "pair_uid": _s(mv.pair_uid),
        "episode_uid": _s(mv.episode_uid), "paper_id": _s(mv.paper_id),
        "side": _s(mv.side),
        # ORIGINAL (as printed / as extracted)
        "our_value_str": mv.our_value_str, "our_value_numeric": mv.our_value_numeric,
        "our_units": mv.our_units, "our_relation": mv.our_relation,
        "our_table_id": mv.our_table_id, "our_source": mv.our_source,
        "our_endpoint": mv.our_endpoint,
        "our_unit_suspect": _s(mv.our_unit_suspect), "our_value_suspect": _s(mv.our_value_suspect),
        # ORIGINAL (second reader, as published) and DERIVED (second reader, standardised)
        "chembl_raw_value": mv.chembl_raw_value, "chembl_raw_units": mv.chembl_raw_units,
        "chembl_standard_value": mv.chembl_standard_value,
        "chembl_standard_units": mv.chembl_standard_units,
        "chembl_activity_id": mv.chembl_activity_id, "chembl_assay": mv.chembl_assay,
        "agreement_class": _s(mv.agreement_class), "match_state": _s(mv.match_state),
        "decade_label": _s(mv.decade_label),
    })
    # DERIVED, kept in its own columns and never written over the original
    conv = [to_nm(v, u if isinstance(u, str) else None)
            for v, u in zip(mv.our_value_numeric, mv.our_units)]
    df["derived_our_value_nm"] = [c[0] for c in conv]
    df["derived_unit_error"] = [c[1] for c in conv]
    df["derived_chembl_value_nm"] = mv.chembl_value_nm.values
    df["derived_chembl_raw_value_nm"] = mv.chembl_raw_value_nm.values

    df["checkable"] = df.agreement_class.isin(CHECKABLE)
    df["confirmed_conflict"] = df.decade_label != ""
    # signed fold, ours relative to the second reader: 1000 means our number is 1000x theirs
    with np.errstate(divide="ignore", invalid="ignore"):
        sf = df.derived_our_value_nm / df.derived_chembl_value_nm
    df["conflict_signed_fold"] = np.where(df.confirmed_conflict, sf, np.nan)

    # --- propagation within (paper, table, unit) --------------------------------
    grp_key = (df.paper_id + "|" + _s(df.our_table_id).replace("", "<no_table>")
               + "|" + _s(df.our_units).replace("", "<no_unit>"))
    df["conflict_group"] = grp_key
    g = df.groupby("conflict_group").agg(n_checkable=("checkable", "sum"),
                                         n_confirmed=("confirmed_conflict", "sum"))
    pure = set(g[(g.n_confirmed > 0) & (g.n_confirmed == g.n_checkable)].index)
    df["group_all_checkable_confirmed"] = df.conflict_group.isin(pure)
    df["propagated_conflict"] = df.group_all_checkable_confirmed & ~df.confirmed_conflict

    def state(r):
        if r.confirmed_conflict:
            return "confirmed_decade_conflict"
        if r.propagated_conflict:
            return "propagated_decade_conflict"
        if r.agreement_class == "substantive_disagreement":
            return "disputed_nondecade"
        if r.agreement_class in CORROBORATING:
            return "verified_consistent"
        if r.agreement_class == "censoring_difference":
            return "verified_consistent"
        if r.agreement_class == "ambiguous":
            return "unverifiable_ambiguous"
        if r.agreement_class == "unmatched":
            return "unverifiable_unmatched"
        return "not_numerically_comparable"

    df["unit_conflict_state"] = [state(r) for r in df.itertuples(index=False)]

    # --- absolute flag ----------------------------------------------------------
    has_unit = _s(df.our_units) != ""
    has_value = df.our_value_numeric.notna()
    rel = _s(df.our_relation)
    df["absolute_kind"] = np.where(rel.isin(CENSOR_TOKENS), "bound", "point")

    def abs_status(r):
        if not r.has_value:
            return "ineligible_no_parsed_value"
        if not r.has_unit:
            return "ineligible_no_unit_recorded"
        if r.unit_conflict_state == "confirmed_decade_conflict":
            return "ineligible_confirmed_unit_conflict"
        if r.unit_conflict_state == "propagated_decade_conflict":
            return "ineligible_propagated_unit_conflict"
        if r.unit_conflict_state == "disputed_nondecade":
            return "at_risk_disputed_value"
        if r.unit_conflict_state == "verified_consistent":
            return "eligible_verified"
        return "eligible_unverified"

    tmp = df.assign(has_value=has_value.values, has_unit=has_unit.values)
    df["absolute_status"] = [abs_status(r) for r in tmp.itertuples(index=False)]
    df["absolute_eligible"] = df.absolute_status.str.startswith("eligible_")
    df["absolute_evidence"] = np.select(
        [df.unit_conflict_state == "confirmed_decade_conflict",
         df.unit_conflict_state == "propagated_decade_conflict",
         df.unit_conflict_state.isin(["verified_consistent", "disputed_nondecade"])],
        ["chembl_conflict", "chembl_propagated_conflict", "chembl_checked"],
        default="no_chembl_evidence")
    return df


# ---------------------------------------------------------------------------
# outcome level
# ---------------------------------------------------------------------------
def build_outcomes(sides: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    piv = sides.pivot_table(index="outcome_uid", columns="side",
                            values="our_value_numeric", aggfunc="first")
    for c in ("before", "after"):
        if c not in piv.columns:
            piv[c] = np.nan
    st = sides.pivot_table(index="outcome_uid", columns="side",
                           values="unit_conflict_state", aggfunc="first")
    fold = sides.pivot_table(index="outcome_uid", columns="side",
                             values="conflict_signed_fold", aggfunc="first")
    chem = sides.pivot_table(index="outcome_uid", columns="side",
                             values="derived_chembl_value_nm", aggfunc="first")
    ownnm = sides.pivot_table(index="outcome_uid", columns="side",
                              values="derived_our_value_nm", aggfunc="first")
    confd = sides.assign(_c=sides.confirmed_conflict.astype(int)).pivot_table(
        index="outcome_uid", columns="side", values="_c", aggfunc="first")
    rel = sides.pivot_table(index="outcome_uid", columns="side",
                            values="our_relation", aggfunc="first")
    absel = sides.pivot_table(index="outcome_uid", columns="side",
                              values="absolute_eligible", aggfunc="first")
    for frame in (st, fold, chem, rel, absel, ownnm, confd):
        for c in ("before", "after"):
            if c not in frame.columns:
                frame[c] = np.nan

    o = outcomes[["outcome_uid", "pair_uid", "episode_uid", "paper_id", "endpoint", "units",
                  "table_id", "source", "outcome_kind", "value_before", "value_after",
                  "fold_change", "observed_direction", "unit_suspect"]].copy()
    o["outcome_uid"] = _s(o.outcome_uid)
    o = o.set_index("outcome_uid")
    o["n_sides_parsed"] = sides.groupby("outcome_uid").size().reindex(o.index).fillna(0).astype(int)
    o["before_numeric"] = piv["before"].reindex(o.index)
    o["after_numeric"] = piv["after"].reindex(o.index)
    o["state_before"] = st["before"].reindex(o.index).fillna("absent")
    o["state_after"] = st["after"].reindex(o.index).fillna("absent")
    o["fold_before"] = fold["before"].reindex(o.index)
    o["fold_after"] = fold["after"].reindex(o.index)
    o["chembl_before_nm"] = chem["before"].reindex(o.index)
    o["chembl_after_nm"] = chem["after"].reindex(o.index)
    o["own_before_nm"] = ownnm["before"].reindex(o.index)
    o["own_after_nm"] = ownnm["after"].reindex(o.index)
    o["confirmed_before"] = confd["before"].reindex(o.index).fillna(0).astype(int).astype(bool)
    o["confirmed_after"] = confd["after"].reindex(o.index).fillna(0).astype(int).astype(bool)
    o["rel_before"] = _s(rel["before"].reindex(o.index))
    o["rel_after"] = _s(rel["after"].reindex(o.index))
    # Keep these as REAL nullable booleans. Writing them as the strings 'True'/'False' is the
    # exact trap that has produced false findings on this project: `col == True` then returns 0.
    o["abs_before_eligible"] = absel["before"].reindex(o.index).astype("boolean")
    o["abs_after_eligible"] = absel["after"].reindex(o.index).astype("boolean")

    CONF = ("confirmed_decade_conflict", "propagated_decade_conflict")
    VERIF = ("verified_consistent",)
    UNVER = ("unverifiable_ambiguous", "unverifiable_unmatched", "not_numerically_comparable",
             "absent")

    def symmetry(r):
        if r.n_sides_parsed < 2:
            return "single_side_outcome" if r.n_sides_parsed == 1 else "no_parsed_value"
        b, a = r.state_before, r.state_after
        cb, ca = b in CONF, a in CONF
        if not cb and not ca:
            return "none_detected"
        if cb and ca:
            fb, fa = r.fold_before, r.fold_after
            if pd.notna(fb) and pd.notna(fa):
                return ("both_sides_same_fold" if abs(fb - fa) / max(abs(fb), abs(fa)) <= 0.05
                        else "both_sides_different_fold")
            # one side confirmed against ChEMBL, the other inferred from the column rule. The
            # shared-ness is INFERRED, not measured on both sides, and is named as such.
            if "propagated" in (b, a) or b == "propagated_decade_conflict" \
                    or a == "propagated_decade_conflict":
                return "both_sides_conflict_one_propagated"
            return "both_sides_conflict_fold_unknown"
        other = a if cb else b
        if other in VERIF:
            return "one_side_only_other_verified"
        if other == "disputed_nondecade":
            return "one_side_only_other_disputed"
        if other in UNVER:
            return "one_side_only_other_unverifiable"
        return "one_side_only_other_" + str(other)

    o["scaling_error_symmetry"] = [symmetry(r) for r in o.itertuples(index=False)]

    # DERIVED fold change, kept separate from the corpus's own `fold_change` column
    with np.errstate(divide="ignore", invalid="ignore"):
        o["derived_fold_change"] = o.after_numeric / o.before_numeric
    o["derived_direction"] = np.sign(o.after_numeric - o.before_numeric)

    # does correcting the one mis-scaled side flip the direction?
    # THE TEST. For every outcome with EXACTLY ONE ChEMBL-confirmed decade conflict and both sides
    # convertible, replace that one side with the second reader's number and ask whether the
    # observed direction of the change inverts. Both sides are compared in nM, which is a monotone
    # rescaling of the printed unit the two sides share, so the conversion cannot itself flip a
    # sign. Undecidable (<NA>) wherever a side does not convert or no correction exists.
    flip = []
    for r in o.itertuples(index=False):
        if int(r.confirmed_before) + int(r.confirmed_after) != 1:
            flip.append(pd.NA)
            continue
        b, a = r.own_before_nm, r.own_after_nm
        cb = bool(r.confirmed_before)
        corr = r.chembl_before_nm if cb else r.chembl_after_nm
        if pd.isna(b) or pd.isna(a) or pd.isna(corr):
            flip.append(pd.NA)
            continue
        b2, a2 = (corr, a) if cb else (b, corr)
        flip.append(bool(np.sign(a - b) != np.sign(a2 - b2)))
    o["direction_flips_if_corrected"] = pd.array(flip, dtype="boolean")

    censored = o.rel_before.isin(CENSOR_TOKENS) | o.rel_after.isin(CENSOR_TOKENS)
    o["relative_is_bound"] = censored
    o["directional_is_bound"] = censored
    nonpos = (o.before_numeric <= 0) | (o.after_numeric <= 0)

    def rel_status(r, np_):
        if r.n_sides_parsed < 2:
            return "ineligible_not_defined_single_side"
        if pd.isna(r.before_numeric) or pd.isna(r.after_numeric):
            return "ineligible_not_defined_missing_value"
        if np_:
            return "ineligible_nonpositive_value"
        s = r.scaling_error_symmetry
        if s in ("one_side_only_other_verified", "one_side_only_other_disputed",
                 "both_sides_different_fold"):
            return "ineligible_confirmed_asymmetric_scaling"
        if s in ("one_side_only_other_unverifiable", "both_sides_conflict_fold_unknown"):
            return "at_risk_unverified_asymmetric_scaling"
        if s == "both_sides_same_fold":
            return "eligible_shared_scaling_error_verified"
        if s == "both_sides_conflict_one_propagated":
            return "at_risk_inferred_shared_scaling"
        if r.state_before == "disputed_nondecade" or r.state_after == "disputed_nondecade":
            return "at_risk_disputed_value"
        if r.state_before in VERIF and r.state_after in VERIF:
            return "eligible_verified"
        return "eligible_unverified"

    npv = nonpos.fillna(False).values
    o["relative_status"] = [rel_status(r, b) for r, b in zip(o.itertuples(index=False), npv)]
    o["relative_eligible"] = o.relative_status.str.startswith("eligible_")

    def dir_status(r):
        if r.n_sides_parsed < 2:
            return "ineligible_not_defined_single_side"
        if pd.isna(r.before_numeric) or pd.isna(r.after_numeric):
            return "ineligible_not_defined_missing_value"
        s = r.scaling_error_symmetry
        if s in ("one_side_only_other_verified", "one_side_only_other_disputed",
                 "both_sides_different_fold"):
            return "ineligible_confirmed_asymmetric_scaling"
        if s in ("one_side_only_other_unverifiable", "both_sides_conflict_fold_unknown"):
            return "at_risk_unverified_asymmetric_scaling"
        if r.before_numeric == r.after_numeric:
            return "ineligible_no_change_direction_undefined"
        if s == "both_sides_same_fold":
            return "eligible_shared_scaling_error_verified"
        if s == "both_sides_conflict_one_propagated":
            return "at_risk_inferred_shared_scaling"
        if r.state_before == "disputed_nondecade" or r.state_after == "disputed_nondecade":
            return "at_risk_disputed_value"
        if r.state_before in VERIF and r.state_after in VERIF:
            return "eligible_verified"
        return "eligible_unverified"

    o["directional_status"] = [dir_status(r) for r in o.itertuples(index=False)]
    o["directional_eligible"] = o.directional_status.str.startswith("eligible_")

    def abs_status_outcome(r):
        if r.n_sides_parsed < 2:
            return "ineligible_not_both_sides_present"
        if bool(r.abs_before_eligible) and bool(r.abs_after_eligible):
            return "eligible_both_sides"
        return "ineligible_one_or_both_sides"

    o["absolute_both_sides_status"] = [abs_status_outcome(r) for r in o.itertuples(index=False)]
    o["absolute_both_sides_eligible"] = o.absolute_both_sides_status == "eligible_both_sides"
    return o.reset_index()


def _flip_block(df: pd.DataFrame) -> dict:
    d = df[df.direction_flips_if_corrected.notna()]
    return {"n_decidable": int(len(d)),
            "direction_flips": int(d.direction_flips_if_corrected.fillna(False).sum()),
            "direction_unchanged": int((~d.direction_flips_if_corrected.fillna(True)).sum()),
            "n_undecidable": int(df.direction_flips_if_corrected.isna().sum())}


def run() -> dict:
    mv = pd.read_parquet(os.path.join(D5K, "measurement_validation.parquet"))
    ta = pd.read_parquet(os.path.join(D5K, "target_attribution.parquet"),
                         columns=["outcome_uid", "pair_uid", "paper_id"])
    outcomes = pd.read_parquet(os.path.join(PREF, "outcomes.parquet"))
    outcomes = outcomes[outcomes.outcome_uid.isin(set(_s(ta.outcome_uid)))]

    sides = build_sides(mv)
    o = build_outcomes(sides, outcomes)
    now = datetime.now(timezone.utc).isoformat()
    for df in (sides, o):
        df["eligibility_version"] = VERSION
        df["chembl_release"] = "ChEMBL_36"
        df["run_timestamp"] = now
        df["population"] = "CF-v93-GPT-3K quantitative-eligible pairs"
        for c in df.columns:
            if df[c].dtype == object:
                # bool-valued object columns become real booleans, never the strings
                # 'True'/'False' -- see the note above build_outcomes' abs_*_eligible.
                vals = set(df[c].dropna().unique())
                if vals and vals <= {True, False}:
                    df[c] = df[c].astype("boolean")
                else:
                    df[c] = df[c].astype("string")
    sides.to_parquet(os.path.join(D5K, "quantitative_eligibility_sides.parquet"), index=False)
    o.to_parquet(os.path.join(D5K, "quantitative_eligibility_outcomes.parquet"), index=False)

    k = sides[sides.decade_label == "1000x"]
    o1000 = o[o.outcome_uid.isin(set(k.outcome_uid))]
    summary = {
        "version": VERSION,
        "row_units": {
            "quantitative_eligibility_sides.parquet":
                "one row per PARSED MEASUREMENT SIDE (before/after) of a quantitative-eligible "
                "outcome of the CF-v93-GPT-3K corpus",
            "quantitative_eligibility_outcomes.parquet":
                "one row per OUTCOME of a quantitative-eligible pair of CF-v93-GPT-3K",
        },
        "n_sides": int(len(sides)), "n_outcomes": int(len(o)),
        "absolute_side_level": {
            "status": {k_: int(v) for k_, v in Counter(sides.absolute_status).most_common()},
            "eligible": int(sides.absolute_eligible.sum()),
            "kind": {k_: int(v) for k_, v in Counter(sides.absolute_kind).most_common()},
            "evidence": {k_: int(v) for k_, v in Counter(sides.absolute_evidence).most_common()},
        },
        "unit_conflict_state": {k_: int(v) for k_, v
                                in Counter(sides.unit_conflict_state).most_common()},
        "relative_outcome_level": {
            "status": {k_: int(v) for k_, v in Counter(o.relative_status).most_common()},
            "eligible": int(o.relative_eligible.sum()),
            "is_bound": int(o.relative_is_bound.sum()),
        },
        "directional_outcome_level": {
            "status": {k_: int(v) for k_, v in Counter(o.directional_status).most_common()},
            "eligible": int(o.directional_eligible.sum()),
        },
        "absolute_outcome_level_both_sides": {
            "status": {k_: int(v) for k_, v
                       in Counter(o.absolute_both_sides_status).most_common()},
            "eligible": int(o.absolute_both_sides_eligible.sum()),
        },
        "scaling_error_symmetry": {k_: int(v) for k_, v
                                   in Counter(o.scaling_error_symmetry).most_common()},
        "shared_scaling_error_test_1000x": {
            "n_sides": int(len(k)), "n_outcomes": int(o1000.outcome_uid.nunique()),
            "n_papers": int(k.paper_id.nunique()),
            "symmetry": {k_: int(v) for k_, v
                         in Counter(o1000.scaling_error_symmetry).most_common()},
            "proven_asymmetric_subset": _flip_block(
                o1000[o1000.scaling_error_symmetry == "one_side_only_other_verified"]),
            "all_one_confirmed_side_by_symmetry": {
                str(kk): _flip_block(gg) for kk, gg in
                o1000[o1000.direction_flips_if_corrected.notna()]
                .groupby("scaling_error_symmetry")
            },
            "how_to_read_the_flip_test":
                "Correcting the one ChEMBL-confirmed side to the second reader's number and asking "
                "whether the sign of the change inverts is only INTERPRETABLE where the other side "
                "is independently corroborated (one_side_only_other_verified): there the scaling "
                "error is demonstrably NOT shared, so the corrected direction is the better "
                "estimate and a flip means the recorded direction is wrong. Where shared-ness is "
                "still possible, a flip is exactly what a SHARED error would also produce, so the "
                "test discriminates nothing and is reported per class without interpretation.",
        },
        "shared_scaling_error_test_all_decades": {
            "n_sides": int(sides.confirmed_conflict.sum()),
            "decades": {k_: int(v) for k_, v
                        in Counter(sides.loc[sides.confirmed_conflict, "decade_label"]).items()},
            "symmetry": {k_: int(v) for k_, v in Counter(
                o.loc[o.confirmed_before | o.confirmed_after, "scaling_error_symmetry"]
            ).most_common()},
            "proven_asymmetric_subset": _flip_block(
                o[o.scaling_error_symmetry == "one_side_only_other_verified"]),
            "both_sides_independently_confirmed_same_signed_fold": int(
                (o.scaling_error_symmetry == "both_sides_same_fold").sum()),
            "both_sides_independently_confirmed_different_fold": int(
                (o.scaling_error_symmetry == "both_sides_different_fold").sum()),
        },
        "propagation": {
            "rule": "(paper_id, table_id, units) groups in which EVERY ChEMBL-checkable side is "
                    "confirmed-conflicting; mixed groups are never propagated into",
            "sides_confirmed": int(sides.confirmed_conflict.sum()),
            "sides_propagated": int(sides.propagated_conflict.sum()),
            "unit_suspect_would_have_flagged": int(
                (_s(sides.our_unit_suspect).isin(("1", "True", "true"))
                 & sides.confirmed_conflict).sum()),
        },
        "framing": "ChEMBL is a second extraction of overlapping source material, not independent "
                   "experimental replication. A 'confirmed conflict' is a confirmed DISAGREEMENT "
                   "between two readers of the same printed table; it does not by itself say which "
                   "reader is right. No value is corrected here.",
    }
    with open(os.path.join(D5K, "quantitative_eligibility_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
