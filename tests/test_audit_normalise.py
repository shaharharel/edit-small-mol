"""Regression tests pinned to the TEN REAL auditor dialects.

Each case below is a verbatim shape taken from data/v9_3_audit200/auditors/*/out/.
Three of them were silently dropped by the earlier parser and changed headline
numbers; they are the first three tests. An unknown shape must RAISE.
"""
import json, glob, os, sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..',
                                'experiments', 'covalentformer', 'v9_3'))
from audit_normalise import verdict, numeric, UnknownVerdictShape


# ---- the three defects that cost real observations ------------------------
def test_attribution_nested_boolean_a00_a01_a05():
    """72 readings were dropped because the verdict lives under 'correct'."""
    assert verdict({"recorded":"firsthand","correct":True}) == 'correct'
    assert verdict({"recorded":"reported","correct":False,
                    "should_be":"firsthand"}) == 'incorrect'

def test_identity_status_key_a08():
    """48 readings were dropped because a08 used 'status', not 'verdict'."""
    assert verdict({"status":"verified","stereo_class":"not_applicable"}) == 'verified'
    assert verdict({"status":"unverifiable","stereo_class":"not_applicable"}) is None

def test_numeric_joined_multi_outcome_a08():
    """39 readings; 'false || true' is a REAL direction fault that was dropped."""
    assert verdict("true || true") == 'correct'
    assert verdict("false || true") == 'incorrect', 'a defect in any outcome is a defect'
    assert verdict("true || true || true || true") == 'correct'
    assert verdict("unverifiable || true") == 'correct'
    assert verdict("not_applicable (pIC50) || not_applicable") is None


# ---- the remaining observed dialects --------------------------------------
@pytest.mark.parametrize('raw,want', [
    ("supported", 'supported'),
    ("implements_or_tests", 'implements_or_tests'),
    ("product_revealing", 'product_revealing'),
    ("extra_change", 'extra_change'),
    (True, 'correct'),
    (False, 'incorrect'),
    ("unverifiable", None),
    ("not_recorded", None),
    ("not_applicable", None),
    ({"verdict":"overstated"}, 'overstated'),
    ({"value":"contradicted"}, 'contradicted'),
    (["series_context_only"], 'series_context_only'),
    (None, None),
])
def test_known_dialects(raw, want):
    assert verdict(raw) == want


def test_sidecar_only_dict_is_not_a_verdict():
    assert verdict({"stereo_class":"match","note":"fine"}) is None


# ---- the contract that matters: unknown shapes must FAIL LOUDLY -----------
def test_unknown_dict_shape_raises():
    with pytest.raises(UnknownVerdictShape):
        verdict({"ruling":"probably_fine"})

def test_free_prose_in_a_verdict_slot_raises():
    with pytest.raises(UnknownVerdictShape):
        verdict("Table 1 (PDF p.3367): 13 hP2X7 6.9 (0.3) vs 14 at 22.4")

def test_unsupported_type_raises():
    with pytest.raises(UnknownVerdictShape):
        verdict(object())

def test_never_returns_none_for_an_unrecognised_shape():
    """The whole point: silence scores as absence, so refuse to be silent."""
    for bad in ({"ruling":"x"}, "a long free-text explanation of the chemistry here"):
        try:
            verdict(bad)
        except UnknownVerdictShape:
            continue
        pytest.fail('silently returned a value for %r instead of raising' % (bad,))


# ---- every real file must parse end to end, strictly ----------------------
AXES = ('applicability','faithfulness','attribution','identity_parent',
        'identity_product','structural_consistency','leakage')

def _files():
    here = os.path.join(os.path.dirname(__file__), '..')
    return sorted(glob.glob(os.path.join(
        here, 'data/v9_3_audit200/auditors/*/out/verdicts.json')))

def test_all_ten_auditor_files_parse_strictly():
    files = _files()
    if not files:
        pytest.skip('audit outputs not present in this checkout')
    assert len(files) == 10, 'expected 10 auditor files, found %d' % len(files)
    total = 0
    for f in files:
        d = json.load(open(f))
        if isinstance(d, dict):
            for k in ('verdicts','records','results'):
                if isinstance(d.get(k), list):
                    d = d[k]; break
        assert isinstance(d, list), '%s: unreadable top-level shape' % f
        for r in d:
            if not (isinstance(r, dict) and r.get('pair_uid')):
                continue
            total += 1
            for ax in AXES:
                verdict(r.get(ax), field=ax)      # strict: must not raise
            numeric(r)                            # strict: must not raise
    assert total == 240, 'expected 240 readings, parsed %d' % total
