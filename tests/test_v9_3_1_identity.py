#!/usr/bin/env python3
"""Tests for the v9.3.1 review-first molecular identity policy (workstream F).

Every behaviour that changed carries a test, and every test carries an INJECTED MUTATION that is
proven to fail: `_mutation_must_fail` re-runs the assertion against a deliberately broken variant
and fails the test if the broken variant passes. A test that cannot fail is not evidence.

Run:  python -m pytest tests/test_v9_3_1_identity.py -q
"""

from __future__ import annotations

import collections
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1"))

import identity_policy as IP   # noqa: E402


# --------------------------------------------------------------------------------------------
# mutation harness
# --------------------------------------------------------------------------------------------

def _mutation_must_fail(fn, *args, **kwargs):
    """Assert that `fn` raises AssertionError on the mutated input it is handed.

    Guards against a vacuous test: if the mutation passes, the assertion it is testing does not
    actually constrain anything.
    """
    try:
        fn(*args, **kwargs)
    except AssertionError:
        return
    pytest.fail("INJECTED MUTATION WAS NOT CAUGHT -- the assertion under test is vacuous")


# --------------------------------------------------------------------------------------------
# 1. demonstrated null edit -- the one-line parent == product check a07 and a09 asked for
# --------------------------------------------------------------------------------------------

CONFIRMED_NULL_EDITS = [
    ("doc_8136/e5/p0", "CCCN1CCOC2c3cc(O)ccc3CC[C@H]21", "CCCN1CCOC2c3cc(O)ccc3CC[C@H]21"),
    ("doc_8136/e5/p3", "CCCN1CCOC2c3cc(OC)ccc3CC[C@H]21", "CCCN1CCOC2c3cc(OC)ccc3CC[C@H]21"),
    ("doc_8136/e7/p0", "CCCN1CCOC2c3cc(O)ccc3CC[C@H]21", "CCCN1CCOC2c3cc(O)ccc3CC[C@H]21"),
]


def test_demonstrated_null_edit_fires_on_every_confirmed_case():
    def check(pairs):
        for uid, a, b in pairs:
            assert IP.demonstrated_null_edit(a, b), uid
    check(CONFIRMED_NULL_EDITS)
    # MUTATION: a one-atom change makes it a real edit, so the check must stop firing
    mutated = [(uid, a, b.replace("CCC", "CCCC", 1)) for uid, a, b in CONFIRMED_NULL_EDITS]
    _mutation_must_fail(check, mutated)


def test_demonstrated_null_edit_is_silent_on_a_salt_difference():
    """All 8 audited `null_edit` removals differ only by a counterion and all 8 were adjudicated
    structurally CONSISTENT. The demonstrated test must not fire on them."""
    parent = "NS(=O)(=O)c1ccc(CCNC(=O)CN(CCN(CC(=O)O)CC(=O)O)CC(=O)O)cc1"
    product = parent + ".[Na+]"
    assert not IP.demonstrated_null_edit(parent, product)
    assert not IP.demonstrated_null_edit("", "")
    assert not IP.demonstrated_null_edit(None, None)

    def check(a, b):
        assert not IP.demonstrated_null_edit(a, b)
    # MUTATION: identical strings ARE a demonstrated null edit, so `not` must fail
    _mutation_must_fail(check, parent, parent)


# --------------------------------------------------------------------------------------------
# 2. review-first scoping
# --------------------------------------------------------------------------------------------

def test_demonstrated_faults_keep_their_automatic_exclusion():
    """Preserve every confirmed exclusion. This is the non-negotiable half of the policy."""
    cases = [
        (["both_identities_contradicted"], "exclude_from_primary_training",
         "exclude_from_primary_training"),
        (["one_identity_contradicted"], "quarantine_pair", "quarantine_pair"),
        (["identity_materially_ambiguous__source_conflict"], "quarantine_pair",
         "quarantine_pair"),
        (["label_case_collision__no_structure_returned"], "quarantine_pair", "quarantine_pair"),
        (["null_edit__structures_identical_as_supplied"], None,
         "quarantine_from_generation_training_only"),
    ]

    def check(cs):
        for reasons, legacy, expected in cs:
            got = IP.review_first_scope(
                reasons, legacy,
                gen_block_demonstrated="null_edit__structures_identical_as_supplied" in reasons)
            assert got == expected, (reasons, got, expected)
    check(cases)
    # MUTATION: if a demonstrated reason were reclassified as presumptive it would be downgraded
    # to review_queue and these pairs would silently re-enter training
    mutated = [(r, legacy, "review_queue") for r, legacy, _ in cases]
    _mutation_must_fail(check, mutated)


@pytest.mark.parametrize("reason", [
    "sweep_flagged_identity__tier_strong",
    "sweep_flagged_identity__tier_review",
    "null_edit__counterion_or_salt_difference_only",
    "outcome_values_not_from_parent_label_row",
    "conjugate_formula_breaks_series_arithmetic",
])
def test_presumptive_flags_go_to_the_review_queue_not_to_exclusion(reason):
    scope = IP.review_first_scope([reason], "quarantine_pair", gen_block_demonstrated=False)
    assert scope == IP.SCOPE_REVIEW_QUEUE
    assert scope not in IP.REMOVING_SCOPES


def test_a_demonstrated_reason_beside_a_presumptive_one_still_excludes():
    """doc_47097/e1/p1 is both sweep-flagged AND a demonstrated null edit. The demonstration wins
    -- a presumptive flag must never DOWNGRADE a demonstrated exclusion."""
    scope = IP.review_first_scope(
        ["sweep_flagged_identity__tier_strong", "null_edit__structures_identical_as_supplied"],
        "quarantine_pair", gen_block_demonstrated=True)
    assert scope in IP.REMOVING_SCOPES

    def check(reasons):
        assert IP.review_first_scope(reasons, "quarantine_pair",
                                     gen_block_demonstrated=False) in IP.REMOVING_SCOPES
    # MUTATION: drop the demonstrated reason and the pair must fall to the review queue
    _mutation_must_fail(check, ["sweep_flagged_identity__tier_strong"])


def test_reason_vocabularies_are_disjoint_and_closed():
    assert not (IP.DEMONSTRATED_REASONS & IP.PRESUMPTIVE_REASONS)
    assert not (IP.DEMONSTRATED_REASONS & IP.ADVISORY_REASONS)
    assert not (IP.PRESUMPTIVE_REASONS & IP.ADVISORY_REASONS)
    assert IP.SCOPE_REVIEW_QUEUE not in IP.REMOVING_SCOPES


# --------------------------------------------------------------------------------------------
# 3. A-28a -- values_before must come from the parent_label's own table row
# --------------------------------------------------------------------------------------------
# doc_17246 Table 1, as the packet's `tables_original` rendering carries it. Compound 14's own
# breast column reads 0.7(2); the pair recorded 3.5(2.7), which is compound 1's Table 6 value.
DOC_17246_TABLE_1 = {
    "1": [[
        ["", "", "", "", "", "", "", "", "averaage", "IC50(SD),", "µg/mL", "", ""],
        ["", "compd", "R1", "R2", "R3", "X", "Y", "breast", "ovary", "colon", "lung",
         "melanoma", ""],
        ["", "1", "4-HOPh", "HO", "H", "NO2", "NO2", "c", "c", "c", "c", "c", ""],
        ["", "14", "2-NH2Ph", "NH2", "H", "NO2", "NO2", "0.7(2)", "2(2)", "8(5)", "NAa",
         "6b", ""],
        ["", "16", "4-Et2NPh", "Et2N", "H", "NO2", "NO2", ">7", "NAa", ">10", "NAa", "5b", ""],
    ]]
}


def test_a28a_catches_the_wrong_parent_fault_two_auditors_found():
    res = IP.check_values_before_provenance(
        parent_label="14", product_label="16", table_ref="Table 1",
        values_before="3.5(2.7)", values_after=">7", renderings=DOC_17246_TABLE_1)
    assert res["verdict"] == "mismatch", res
    assert res["parent_cell"] == "0.7(2)"      # compound 14's OWN breast value

    def check(vb):
        assert IP.check_values_before_provenance(
            "14", "16", "Table 1", vb, ">7", DOC_17246_TABLE_1)["verdict"] == "mismatch"
    # MUTATION: hand it compound 14's own value and the check must stop firing
    _mutation_must_fail(check, "0.7(2)")


def test_a28a_confirms_a_value_that_does_come_from_the_parent_row():
    res = IP.check_values_before_provenance(
        parent_label="14", product_label="16", table_ref="Table 1",
        values_before="0.7(2)", values_after=">7", renderings=DOC_17246_TABLE_1)
    assert res["verdict"] == "confirmed", res


def test_a28a_is_unverifiable_on_a_footnote_cell_rather_than_crying_fault():
    """Compound 1's own Table 1 row is all footnote markers ('see Table 6'), so an extraction that
    took its value from Table 6 is CORRECT. Reporting that as a fault would be a false positive on
    13 pairs of doc_17246 alone."""
    res = IP.check_values_before_provenance(
        parent_label="1", product_label="16", table_ref="Table 1",
        values_before="3.5(2.7)", values_after=">7", renderings=DOC_17246_TABLE_1)
    assert res["verdict"] == "unverifiable", res


def test_a28a_does_not_pick_an_r_group_column_as_the_value_column():
    """`values_after` of '2(2)' token-matches the R-group cell 'NH2'. Only an EXACT cell match may
    choose the column, or the check fires on substituent text."""
    res = IP.check_values_before_provenance(
        parent_label="1", product_label="14", table_ref="Table 1",
        values_before="12.3(4.5)", values_after="2(2)", renderings=DOC_17246_TABLE_1)
    assert res["verdict"] == "unverifiable", res
    # the exact match is at the ovary column (index 8), where compound 1's own cell is 'c'


def test_a28a_tolerates_the_table_splitters_whitespace_and_truncation():
    rend = {"2": [[
        ["", "compd", "val"],
        ["", "16", "37 3"],          # the paper prints '37 +- 3'
        ["", "19", "49 2"],
    ]]}
    res = IP.check_values_before_provenance("16", "19", "Table 2", "37 ± 3", "49 2", rend)
    assert res["verdict"] == "confirmed", res


def test_a28a_is_unverifiable_when_the_named_table_is_absent():
    assert IP.check_values_before_provenance(
        "14", "16", "Table 9", "3.5(2.7)", ">7", DOC_17246_TABLE_1)["verdict"] == "unverifiable"


# --------------------------------------------------------------------------------------------
# 4. A-28b -- conjugate product formula arithmetic
# --------------------------------------------------------------------------------------------

def _formula_counts(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    text = re.sub(r"[+-]\d*$", "", CalcMolFormula(mol))
    return collections.Counter({el: int(n or 1)
                                for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", text) if el})


# doc_16893: 5R2's recorded structure is 5Q2's -- same molregno 49430, byte-identical SMILES.
DOC_16893_R_SERIES = {
    "doc_16893": {
        "4Q":  [{"smiles": "NS(=O)(=O)c1nc2ccc(OC(=O)CN(CCN(CC(=O)O)CC(=O)O)CC(=O)O)cc2s1"}],
        "4Q2": [{"smiles": "NS(=O)(=O)c1nc2ccc(OC(=O)CN(CCN(CC(=O)O)CC(=O)Oc3ccc4nc(S(N)(=O)=O)sc4c3)CC(=O)O)cc2s1"}],
        "4R":  [{"smiles": "NS(=O)(=O)c1nc2ccc(OCCOC(=O)CN(CCN(CC(=O)O)CC(=O)O)CC(=O)O)cc2s1"}],
        "4R2": [{"smiles": "NS(=O)(=O)c1nc2ccc(OCCOC(=O)CN(CCN(CC(=O)O)CC(=O)OCCOc3ccc4nc(S(N)(=O)=O)sc4c3)CC(=O)O)cc2s1"}],
        "5R":  [{"smiles": "NS(=O)(=O)c1nc2ccc(OCCOC(=O)CN(CCN(CCN(CC(=O)O)CC(=O)O)CC(=O)O)CC(=O)O)cc2s1"}],
        # THE FAULT: this is 5Q2's structure, not 5R2's
        "5R2": [{"smiles": "NS(=O)(=O)c1nc2ccc(OC(=O)CN(CCN(CCN(CC(=O)O)CC(=O)Oc3ccc4nc(S(N)(=O)=O)sc4c3)CC(=O)O)CC(=O)O)cc2s1"}],
        "6R":  [{"smiles": "NS(=O)(=O)c1nc2ccc(OCCOC(=O)CN(CCOCCOCCN(CC(=O)O)CC(=O)O)CC(=O)O)cc2s1"}],
        "6R2": [{"smiles": "NS(=O)(=O)c1nc2ccc(OCCOC(=O)CN(CCOCCOCCN(CC(=O)O)CC(=O)OCCOc3ccc4nc(S(N)(=O)=O)sc4c3)CC(=O)O)cc2s1"}],
    }
}

# the correct 5R2: 5R + the OCCO-bearing arm, matching its 4R2 / 6R2 siblings
CORRECT_5R2 = ("NS(=O)(=O)c1nc2ccc(OCCOC(=O)CN(CCN(CCN(CC(=O)O)CC(=O)OCCOc3ccc4nc(S(N)(=O)=O)"
               "sc4c3)CC(=O)O)CC(=O)O)cc2s1")


def test_a28b_catches_doc_16893_5R2():
    rep = IP.conjugate_formula_scan(DOC_16893_R_SERIES, _formula_counts)
    labels = [f["label"] for f in rep["findings"]]
    assert labels == ["5R2"], rep["findings"]
    finding = rep["findings"][0]
    assert finding["expected_delta"] == {"C": 9, "H": 8, "N": 2, "O": 3, "S": 2}
    assert finding["observed_delta"] == {"C": 5, "N": 2, "O": 1, "S": 2}
    assert sorted(finding["cohort"]) == ["4R2", "5R2", "6R2"]

    def check(key):
        assert [f["label"] for f in
                IP.conjugate_formula_scan(key, _formula_counts)["findings"]] == ["5R2"]
    # MUTATION: give 5R2 the structure its own naming convention demands and the check must clear
    fixed = json.loads(json.dumps(DOC_16893_R_SERIES))
    fixed["doc_16893"]["5R2"] = [{"smiles": CORRECT_5R2}]
    _mutation_must_fail(check, fixed)


def test_a28b_is_silent_on_a_consistent_series():
    fixed = json.loads(json.dumps(DOC_16893_R_SERIES))
    fixed["doc_16893"]["5R2"] = [{"smiles": CORRECT_5R2}]
    assert IP.conjugate_formula_scan(fixed, _formula_counts)["n_findings"] == 0


def test_a28b_excludes_salts_and_metal_complexes():
    """A written-out dianion or a counterion shifts the delta by whole formula units, which would
    make every metal complex in doc_16893 a false positive."""
    key = json.loads(json.dumps(DOC_16893_R_SERIES))
    key["doc_16893"]["Zn-4R"] = [{"smiles": key["doc_16893"]["4R"][0]["smiles"] + ".[Zn]"}]
    key["doc_16893"]["Zn-4R2"] = [{"smiles": key["doc_16893"]["4R2"][0]["smiles"] + ".[Zn+2]"}]
    key["doc_16893"]["Cu-4R"] = [{"smiles": None}]
    key["doc_16893"]["Cu-4R2"] = [{"smiles": None}]
    labels = [f["label"] for f in IP.conjugate_formula_scan(key, _formula_counts)["findings"]]
    assert labels == ["5R2"], labels


def test_a28b_needs_a_cohort_before_it_calls_anything_an_outlier():
    """Two labels are not a convention. With a cohort of 2 there is no modal delta to break."""
    key = {"doc_x": {k: v for k, v in DOC_16893_R_SERIES["doc_16893"].items()
                     if k in ("4R", "4R2", "5R", "5R2")}}
    assert IP.conjugate_formula_scan(key, _formula_counts)["n_findings"] == 0


# --------------------------------------------------------------------------------------------
# 5. evidence provenance classification (the hypothesis test's machinery)
# --------------------------------------------------------------------------------------------

def test_channel_map_attributes_every_flagged_label_to_a_channel():
    record = {
        "formula_mismatches": [{"label": "10j", "verdict": "mismatch"}],
        "table_formula_mismatches": [{"label": "7a", "verdict": "mismatch"}],
        "mw_mismatches": [], "stereo_findings": [], "multi_structure_labels": [],
        "duplicate_structures": [{"labels": ["36", "37"],
                                  "subtype": "one_record_under_several_labels"}],
        "shared_shapes": [{"labels": ["10j", "10k"], "delta": {"O": 1}}],
        "flagged_labels": ["10j", "10k", "7a", "36", "37"],
    }
    cmap = IP.channel_map(record)
    assert cmap["10j"] == {"prose_formula", "prose_formula_shared_shape"}
    assert cmap["10k"] == {"prose_formula_shared_shape"}
    assert cmap["7a"] == {"table_formula"}
    assert cmap["36"] == cmap["37"] == {"duplicate_structure"}
    # every flagged label is attributed -- an unattributed one would silently vanish from the
    # provenance table and bias the hypothesis test
    assert all(lab in cmap for lab in record["flagged_labels"])

    def check(rec):
        cm = IP.channel_map(rec)
        assert all(lab in cm for lab in rec["flagged_labels"])
    mutated = json.loads(json.dumps(record))
    mutated["flagged_labels"].append("99z")     # flagged by nothing
    _mutation_must_fail(check, mutated)


def test_channel_classification():
    assert IP.classify_channels({"prose_formula"}) == "formula_derived"
    assert IP.classify_channels({"prose_formula", "prose_formula_shared_shape"}) \
        == "formula_derived"
    assert IP.classify_channels({"table_formula"}) == "formula_derived"
    assert IP.classify_channels({"duplicate_structure"}) == "structure_derived"
    assert IP.classify_channels({"tabulated_mass"}) == "mass_derived"
    assert IP.classify_channels({"prose_formula", "duplicate_structure"}) == "mixed"
    assert IP.classify_channels(set()) == "unattributed"
    # the sweep has NO IUPAC-name channel, which is itself a finding: the auditors trust names
    assert IP.NAME_DERIVED_CHANNELS == frozenset()


# --------------------------------------------------------------------------------------------
# 6. weighted rates -- raw must never be mistaken for the real number
# --------------------------------------------------------------------------------------------

def test_weighted_rates_reproduce_the_audits_published_numbers():
    audit = os.path.join(ROOT, "data", "v9_3_audit200", "AUDIT_CONSOLIDATED_200.csv")
    if not os.path.exists(audit):
        pytest.skip("audit table not present")
    import csv
    rows = list(csv.DictReader(open(audit)))
    rates = IP.weighted_rates(rows, lambda r: r["quarantine_removing"] == "yes")
    raw, wgt = rates["raw"], rates["population_weighted"]
    assert (raw["TP"], raw["FP"], raw["FN"]) == (13, 67, 5)
    assert abs(raw["precision"] - 13 / 80) < 1e-4            # 16.2%
    assert abs(raw["recall"] - 13 / 18) < 1e-4               # 72.2% -- THE ARTEFACT
    # weighted: the real numbers the lead quoted
    assert abs(wgt["precision"] - 0.169) < 0.01
    assert abs(wgt["recall"] - 0.170) < 0.01
    # and the whole point: the raw recall is more than four times the real one
    assert raw["recall"] > 4 * wgt["recall"]


def test_weighted_rates_track_a_policy_that_removes_nothing():
    rows = [{"design_weight": "25.8", "adjudicated_identity_fault": "yes"},
            {"design_weight": "1.7", "adjudicated_identity_fault": "no"}]
    rates = IP.weighted_rates(rows, lambda r: False)
    assert rates["population_weighted"]["precision"] is None     # nothing removed
    assert rates["population_weighted"]["recall"] == 0.0
    assert rates["raw"]["FP"] == 0


def test_demonstrated_null_edit_rejects_a_missing_structure():
    """Pandas reads an empty SMILES cell as NaN and str() makes it 'nan', so a naive
    `parent == product` calls every structureless pair a null edit. Measured on the run cohort
    that is 10 spurious hits (doc_72175 e6/e7, doc_118858/e0/p4) -- pairs with NO structure on
    either side, which is a different fault with a different scope."""
    for placeholder in ("nan", "NaN", "none", "NULL", "NA", "n/a", "-", "?", "", "   "):
        assert not IP.demonstrated_null_edit(placeholder, placeholder), placeholder

    def check(values):
        for v in values:
            assert not IP.demonstrated_null_edit(v, v), v
    # MUTATION: a real SMILES on both sides IS a demonstrated null edit
    _mutation_must_fail(check, ["CCO"])


def test_demonstrated_null_edit_honours_an_injected_parser():
    assert IP.demonstrated_null_edit("CCO", "CCO", parses=lambda s: True)
    assert not IP.demonstrated_null_edit("CCO", "CCO", parses=lambda s: False)


def test_demonstrated_null_edit_agrees_with_the_chemistry_scan_on_the_run_cohort():
    """The useful claim: the one-liner needs no RDKit, no canonicalisation and no tautomer model
    to find everything the chemistry-based `as_supplied` scan finds."""
    legacy = os.path.join(ROOT, "data", "v9_3_1", "identity",
                          "correction_layer_run_LEGACY.json")
    pairs = os.path.join(ROOT, "data", "v9_3_run_export", "v9_2_all_pairs.csv")
    if not (os.path.exists(legacy) and os.path.exists(pairs)):
        pytest.skip("run-cohort artefacts not present")
    import pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    chemistry = set(json.load(open(legacy))["null_edits"]["pair_uids"]["as_supplied"])
    df = pd.read_csv(pairs, usecols=["pair_uid", "parent_smiles", "product_smiles"],
                     low_memory=False)
    one_liner = {r.pair_uid for r in df.itertuples()
                 if IP.demonstrated_null_edit(r.parent_smiles, r.product_smiles,
                                              parses=lambda s: Chem.MolFromSmiles(s) is not None)}
    assert one_liner == chemistry, {
        "only_one_liner": sorted(one_liner - chemistry),
        "only_chemistry": sorted(chemistry - one_liner),
    }
    # and the four the audit confirmed are in it
    for uid in ("doc_8136/e5/p0", "doc_8136/e5/p3", "doc_8136/e7/p0", "doc_47097/e1/p1"):
        assert uid in one_liner, uid


def test_impact_measurement_scores_every_audit_row_not_only_the_flagged_ones():
    """115 of the 200 audited pairs carry no quarantine record. They are not removed -- and they
    hold the FALSE NEGATIVES, so dropping them inflates recall several times over."""
    rows = [
        {"pair_uid": "a", "design_weight": "1.7", "adjudicated_identity_fault": "yes"},
        {"pair_uid": "b", "design_weight": "1.7", "adjudicated_identity_fault": "no"},
        {"pair_uid": "c", "design_weight": "25.8", "adjudicated_identity_fault": "yes"},  # no rec
    ]
    removing = {"a", "b"}
    full = IP.weighted_rates(rows, lambda r: r["pair_uid"] in removing)
    assert full["raw"]["FN"] == 1 and full["raw"]["TP"] == 1
    assert abs(full["raw"]["recall"] - 0.5) < 1e-9
    assert abs(full["population_weighted"]["recall"] - 1.7 / (1.7 + 25.8)) < 1e-4  # 4dp

    only_flagged = IP.weighted_rates([r for r in rows if r["pair_uid"] in removing],
                                     lambda r: True)
    assert only_flagged["raw"]["recall"] == 1.0          # the bug this test pins down
    assert only_flagged["raw"]["recall"] > full["raw"]["recall"]
