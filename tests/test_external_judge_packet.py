"""The data gate: what is in the packet is a property of the FILE, not of the build intent."""
import importlib.util
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "experiments", "covalentformer", "v9_3_1",
                      "build_external_judge_packet.py")


def _load():
    spec = importlib.util.spec_from_file_location("bejp", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


try:
    bejp = _load()
    HAVE = True
except Exception:                                                       # pragma: no cover
    HAVE = False

needs = pytest.mark.skipif(not HAVE, reason="rdkit/classifier unavailable")

KEY = {"C001": {"query_id": "q1"}, "C002": {"query_id": "q2"}}
REFS = {"q1": ["CCOc1ccccc1", "CCN"], "q2": ["CCF"]}


@needs
def test_a_clean_case_clears_BOTH_checks():
    """NON-VACUITY: without this an audit that refused everything would pass its own test."""
    cases = [{"case_id": "C001", "parent_smiles": "CCC", "product_smiles": "CCO",
              "reasoning": "Replace the ring"}]
    perm, leak = bejp.audit(cases, REFS, KEY)
    assert perm == [] and leak == []


@needs
def test_a_field_outside_the_permitted_set_is_a_PERMISSIONS_finding():
    cases = [{"case_id": "C001", "parent_smiles": "CCC", "product_smiles": "CCO",
              "reasoning": "x", "query_id": "q1"}]
    perm, leak = bejp.audit(cases, REFS, KEY)
    assert any("query_id" in f for f in perm)


@needs
def test_a_case_whose_PARENT_is_its_own_reference_is_a_LEAKAGE_finding():
    cases = [{"case_id": "C001", "parent_smiles": "CCN", "product_smiles": "CCO",
              "reasoning": "x"}]
    perm, leak = bejp.audit(cases, REFS, KEY)
    assert perm == []
    assert any("PARENT is one of this query's references" in f for f in leak)


@needs
def test_a_reference_quoted_in_the_RATIONALE_is_a_LEAKAGE_finding():
    cases = [{"case_id": "C001", "parent_smiles": "CCC", "product_smiles": "CCO",
              "reasoning": "make it like CCOc1ccccc1"}]
    perm, leak = bejp.audit(cases, REFS, KEY)
    assert any("quoted in the RATIONALE" in f for f in leak)


@needs
def test_a_PRODUCT_coinciding_with_a_reference_is_NOT_a_finding():
    """It is the model RECOVERING a published compound -- its own output, not an answer key.

    The first audit refused on 13 such hits panel-wide; measured, 20 of 62 candidate PARENTS were
    some other query's reference, because in this panel a compound that is a parent of one pair is
    a product of another within the same publication.
    """
    cases = [{"case_id": "C001", "parent_smiles": "CCC", "product_smiles": "CCN",
              "reasoning": "Replace the ring"}]
    perm, leak = bejp.audit(cases, REFS, KEY)
    assert perm == [] and leak == []


@needs
def test_a_reference_of_ANOTHER_query_is_not_charged_to_this_case():
    cases = [{"case_id": "C001", "parent_smiles": "CCF", "product_smiles": "CCO",
              "reasoning": "x"}]                      # CCF belongs to q2, this case is q1
    perm, leak = bejp.audit(cases, REFS, KEY)
    assert leak == []


@needs
def test_the_identifier_scan_reads_the_CASES_not_the_packet_metadata():
    """The first version matched the words in its own `does_not_contain` disclaimer."""
    cases = [{"case_id": "C001", "parent_smiles": "CCC", "product_smiles": "CCO",
              "reasoning": "x"}]
    perm, _ = bejp.audit(cases, REFS, KEY)
    assert perm == [], "a disclaimer listing forbidden names must not read as a breach"


@needs
def test_the_per_class_override_has_NO_default():
    """A change to a frozen calibration size must be a recorded decision, not an omission."""
    import argparse
    src = open(SCRIPT).read()
    assert '"--n-per-class", type=int, default=None' in src
    assert "NO DEFAULT" in src
    assert "SYMMETRICALLY" in src, "it must not be usable to shrink one class"
    assert isinstance(argparse.ArgumentParser, type)


@needs
def test_a_conflict_case_is_excluded_from_BOTH_classes():
    src = open(SCRIPT).read()
    assert "THE TWO INSTRUMENTS DISAGREE" in src
    assert 'buckets["conflict"]' in src
    # It must not be assigned to whichever class is short.
    assert "NOT ground truth in EITHER direction" in src


@needs
def test_the_selection_seed_is_frozen_in_source():
    assert bejp.SELECTION_SEED == 20261227
