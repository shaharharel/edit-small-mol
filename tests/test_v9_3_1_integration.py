#!/usr/bin/env python3
"""END-TO-END INTEGRATION suite for the v9.3.1 patch: the JOINS between the eight components.

WHY THIS FILE IS SEPARATE FROM THE OTHERS. Every other v9.3.1 test measures one component against
its own specification. This one measures the BOUNDARIES, because that is where this project has
actually failed: the exporter re-deriving a field the contract declared total (914/3,021 rows
wrong), `answer_key()` returning `{}` and reporting 0/3021 structures as a result, a correction
layer that swept 0 of 100 papers and exited 0 on a `doc_doc_36854` spelling, a severity table in
two places, and five outcome fields that existed in the contract AND the checker and were dropped
in silence by `csv.DictWriter(extrasaction='ignore')`.

The rules asserted at every boundary:
    a stage that cannot reach its input RAISES; a sweep that reaches 0 records RAISES;
    a zero denominator RAISES; ABSENT NEVER BECOMES A PASS.

TWO KINDS OF TEST LIVE HERE, and the difference matters.

  1. BOUNDARY tests run the real chain on the real development artifacts and assert cardinality
     and join completeness.
  2. MUTATION tests break exactly one boundary and require its assertion to FIRE. An assertion
     nobody has watched fail is decoration, not evidence, so every boundary assertion has one.

The KNOWN DEFECTS this suite found are encoded as `xfail(strict=True)` against the DESIRED
behaviour, never deleted and never softened. They are green today because the defect is real; the
day one is fixed the xfail becomes an XPASS and this file goes red, which is the point -- a fixed
defect must force its own test to be updated rather than passing unnoticed.

Run:  pytest tests/test_v9_3_1_integration.py -v
"""
from __future__ import annotations

import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')


def _load(name, where=V931):
    spec = importlib.util.spec_from_file_location('t931_%s' % name,
                                                  os.path.join(where, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


ism = _load('integration_smoke')


# =============================================================================================
# BOUNDARIES, on the real artifacts
# =============================================================================================

def test_b1_packet_generation_and_rendering():
    """packet_repair -> packets -> page_render: a bijection on doc_id, with the consumed fields
    intact and page_render able to inventory a body."""
    m = ism.b1_packets()
    assert m['raw_packets'] == m['repaired_packets'] == 100
    assert m['tables_inventoried'] > 0 and m['tables_with_a_body'] > 0


def test_b2_contract_and_checker_vocabularies_agree():
    """CONTRACT.md Appendix A against check_my_submission.ENUMS, field by field, both directions,
    plus every field this patch added named by the checker's enforcement surface."""
    m = ism.b2_contract_checker()
    assert m['enum_fields'] == len(ism.contract_enums())
    assert m['new_fields_named_by_both'] == len(ism.NEW_OUTCOME_FIELDS) + len(ism.NEW_PAIR_FIELDS)


def test_b2_enforcement_surface_is_two_files_not_one():
    """The checker DELEGATES the numerical-axis rules to `outcome_semantics`, deliberately, so the
    rules have one statement. A boundary test that looked only at `check_my_submission.py` would
    report three perfectly enforced fields as unenforced -- which is what this one did first."""
    m = ism.b2_contract_checker()
    w = m['new_fields_enforced_in']
    assert w['outcome_semantics'] >= 1, 'the delegation is gone; the rules now live in one file'
    assert w['check_my_submission'] + w['outcome_semantics'] == 13


def test_b3_submission_parsing_and_cohort_collection():
    """120 readings -> 100 primary papers, with the duplicate readings counted as readings and
    never as papers, and every collected record byte-identical to the run reading."""
    m = ism.b3_submissions()
    assert m['run_readings'] == 120, 'readings and sidecar files must not be conflated'
    assert m['run_papers_read'] == 100
    assert m['run_duplicate_readings'] == m['run_readings'] - m['run_papers_read'] == 20
    assert m['cohort_papers'] == 100
    assert m['cohort_counts']['pairs'] > 0 and m['cohort_counts']['outcomes'] > 0


def test_b3_readings_are_keyed_by_workspace_not_by_basename():
    """A paper read twice appears in two workspaces under the SAME basename. Keying on the
    basename alone returns 102 for 120 files -- the collision `collect_run_cohort.py` warns about.
    This pins the key, because the first version of this suite fell into it."""
    subs = ism.run_submissions()
    assert len(subs) == 120
    assert len({k[1] for k in subs}) < len(subs), \
        'no basename collision left in the corpus; this assertion is now vacuous'


def test_b4_structure_resolution_and_the_answer_key():
    """answer_key() / smiles_for() over the real cohort, with a non-zero denominator."""
    m = ism.b4_answer_key()
    assert m['key_papers'] == 100
    assert m['pairs'] > 0 and m['pairs_both_endpoints_resolved'] > 0
    assert m['resolution_rate'] > 0.5, 'a floor resolution rate is a broken key, not a finding'


def test_b4_case_colliding_compound_labels_stay_distinct():
    """doc_16893 prints `7l` and `7L` as DIFFERENT compounds (one bears Cl, the other Br). A
    case-folding join returns one structure for both and silently merges two molecules."""
    exp = _load('export_review_package')
    keyidx = exp.answer_key(ism.ANSWER_KEY)
    a = exp.smiles_for(keyidx, 'doc_16893', '7l')
    b = exp.smiles_for(keyidx, 'doc_16893', '7L')
    assert a and b, 'both case-variant labels must resolve'
    assert a != b, 'a lowercasing join merged two distinct compounds'
    m = ism.b4_answer_key()
    assert m['case_collision_groups'] >= 1 and \
        m['collisions_kept_distinct'] == m['case_collision_groups']


def test_b5_identity_correction_and_review_first():
    """A demonstrated fault still excludes; a presumptive flag goes to review; the recorded sweep
    reached every cohort paper and spelled its doc ids the way the cohort does."""
    m = ism.b5_identity()
    assert m['papers_swept'] == m['cohort_papers'] == 100
    assert m['sweep_join']['n_missing'] == 0
    assert sum(m['tier_counts'].values()) == m['papers_swept']


def test_b6_export_cardinality_and_value_agreement():
    """The parts of the export boundary that HOLD: one CSV row per pair, every declared column in
    the header, and every exported cell agreeing with its source record."""
    m = ism.b6_export(strict_new_fields=False)
    assert m['pairs'] == 3021
    assert m['columns'] > 90 and m['cells_compared'] > 0


def test_b6_new_outcome_fields_reach_a_csv_column():
    """The five outcome fields this patch added. These SURVIVE: `OUTCOME_FIELD_MAP` has a column
    for each. This is the regression guard on the defect that destroyed `unit_suspect`."""
    exp = _load('export_review_package')
    absent = [f for f in ism.NEW_OUTCOME_FIELDS if f not in exp.OUTCOME_FIELD_MAP]
    assert not absent, 'outcome fields with no column: %s' % absent
    m = ism.b6_export(strict_new_fields=False)
    assert m['fixture']['new_outcome_fields_without_a_column'] == []


def test_b6_new_pair_fields_reach_a_csv_column():
    """FIXED 2026-12-20. Was xfail(strict=True) for C-1: nine pair-level fields that CONTRACT.md
    requires and check_my_submission.py enforces had no entry in PAIR_FIELD_SOURCES and no column
    in PAIR_COLS, so the exporter RAISED on the first conformant submission. It was invisible on
    the 120-submission corpus because 0 of its 3,461 pairs populate any of them -- it would have
    fired the moment the confirmation run produced its first conformant record.

    The marker is removed rather than left to XPASS, because a strict xfail that passes reports as
    a FAILURE, and a green suite is the only state in which a real break is visible. The assertion
    itself is unchanged, so this still tests what it always tested; only its expected outcome moved.

    One resolved collision is worth recording: the pair-level `units` exports as `pair_units`,
    because the outcome-level `units` ships under the bare name and is fixed by the byte-for-byte
    external baseline. `column` needed no prefix -- the outcome field exports as `outcome_column`.
    That was measured against the keys outcomes_flat() actually writes, not assumed.
    """
    ism.b6_export(strict_new_fields=True)


def test_b6_exporter_refuses_rather_than_dropping_in_silence():
    """Absent must not become a pass: a populated field with no column stops the run.

    RE-POINTED 2026-12-20. This asserted that the exporter raises on THIS fixture -- but the
    fixture's nine fields now have columns, so there was nothing unmapped left to refuse and the
    test failed for the one reason that should never retire a guard: the guard's example got
    fixed. The property is unchanged and still worth pinning, so it now uses a field that is
    genuinely unmapped and always will be.
    """
    m = ism.b6_export(strict_new_fields=False, inject_unmapped_field='not_a_contract_field_at_all')
    err = m['fixture']['export_raised']
    assert err and 'IntegrityError' in err, 'the exporter accepted an unmapped contract field'
    assert 'would be dropped silently' in err


def test_b7_audit_scoring_propagation():
    """The flags read from the submissions and the flags rebuilt from the export agree pair for
    pair, and the 200-pair audit joins the pairs it audits."""
    m = ism.b7_scoring()
    assert m['pairs_from_submissions'] == m['pairs_from_export'] == 3021
    assert m['audited_pairs'] == 200
    assert m['audit_verdicts_reduced'] == 2000


def test_b8_absence_never_becomes_a_pass():
    """joint_eligibility(), axis by axis, against the function and not against a summary."""
    m = ism.b8_eligibility()
    assert m['negative_controls'] >= 6
    assert set(m['absence_axes']) >= {'identity', 'consistency', 'leakage', 'coherence'}
    assert m['cohort_tally']['outcome_eligible'] > 0


def test_b8_identity_recorded_only_as_stereo_class_is_not_a_verdict():
    """`stereo_class` lives in the identity record and takes values like `match`. Treating it as
    an endpoint verdict is how 21 good pairs once failed; treating a record that carries ONLY a
    stereo_class as verified is the opposite defect, and this pins it."""
    sc = _load('score_all')
    r = sc.joint_eligibility(
        {'levels': {'objective': {'verdict': 'supported'}}, 'coherent': True},
        {'before': {'stereo_class': 'match'}, 'after': {'stereo_class': 'match'}},
        {'verdict': 'consistent'},
        {'per_level': {'objective': {'classification': 'too_vague'}}}, None)
    assert r['identity_unmeasured'] and not r['joint_strict'] and not r['joint_practical']


# =============================================================================================
# MUTATIONS -- every assertion above, watched failing
# =============================================================================================

@pytest.mark.parametrize('name,bid,what', ism.MUTATIONS,
                         ids=[m[0] for m in ism.MUTATIONS])
def test_mutation_fires(name, bid, what):
    """Break exactly one boundary; its assertion must raise. A silent mutation means the boundary
    is unguarded, whatever the passing test above appears to show."""
    with pytest.raises(AssertionError) as ei:
        ism.BY_ID[bid](mutate=name)
    assert 'INTEGRATION' in str(ei.value) or 'INTEGRITY' in str(ei.value)


def test_every_boundary_has_a_mutation():
    """A boundary with no mutation has no proven assertion."""
    covered = {bid for _, bid, _ in ism.MUTATIONS}
    missing = [b for b, _, _ in ism.BOUNDARIES if b not in covered]
    assert not missing, 'boundaries with no mutation proof: %s' % missing


# =============================================================================================
# THE OTHER CONFIRMED DEFECTS, each pinned against the behaviour that is wanted
# =============================================================================================

def test_zero_record_outcome_sweep_raises():
    """FIXED 2026-12-20. Was xfail(strict=True) for M-1.

    `score_all.load_cohort_rows` guarded the outcome join with `if O:`, so a cohort glob matching
    NOTHING skipped the join check entirely: 100 rows scored, outcome_join=None, and
    `joint_strict` still reported as 49/100 -- a headline figure produced from an input the stage
    never reached, while `outcome_source` named the glob as though it had.

    The guard now raises and names the glob, the directory searched and whether it exists. Genuine
    absence became an explicit REQUEST (`--outcomes-not-measured`) that marks itself in the output,
    rather than something inferred from emptiness; asking for it alongside a real source also
    raises. Marker removed rather than left to XPASS, so the suite's green state stays meaningful.
    """
    sc = _load('score_all')
    with pytest.raises(AssertionError):
        sc.load_cohort_rows(os.path.join(ROOT, 'data/v9_final_validation'),
                            cohort_glob=os.path.join(ROOT, 'data/NOTHING_HERE/*__a.json'))


@pytest.mark.xfail(strict=True, reason=(
    'MAJOR, MEASURED: score_all.load_outcome_flags strips only `__a.json`/`__b.json`, so pointed '
    'at the UN-BRIDGED run layout it keys every pair `doc_122084.json/e0/p0`. Measured: 3,187 '
    'records reached, 0 of them joinable to the exported `doc_122084/e0/p0`. It returns them as '
    'though fine; only a downstream join notices. The function should assert its own key shape.'))
def test_outcome_flag_keys_are_well_formed_pair_uids():
    sc = _load('score_all')
    flags = sc.load_outcome_flags(os.path.join(ROOT, 'data/v9_3_run/workspaces/*/out/*.json'))
    assert flags
    bad = [k for k in flags if '.json' in k]
    assert not bad, '%d pair_uids carry a filename extension, e.g. %s' % (len(bad), bad[:3])


@pytest.mark.xfail(strict=True, reason=(
    'MAJOR, MEASURED: the exporter CAN assert its cohort size but only on request '
    '(--expect-papers, default None), while the cohort ships SAMPLE.json declaring n=100 beside '
    'the records and load_records never reads it. Measured: a 50-paper cohort loads with no '
    'error and exports a plausible 1,476-row CSV. collect_run_cohort.py likewise only WARNS and '
    'exits 0 when it collects the wrong number, so both stages that could catch a lost paper '
    'default to silence.'))
def test_half_a_cohort_is_refused_without_being_asked():
    import glob as _g
    import shutil
    import tempfile
    exp = _load('export_review_package')
    t = tempfile.mkdtemp(prefix='t931_half_')
    try:
        dst = os.path.join(t, 'workspaces', 'run', 'out')
        os.makedirs(dst)
        src = sorted(_g.glob(os.path.join(ROOT, 'data/v9_3_run_cohort/workspaces/*/out/*__a.json')))
        assert len(src) == 100
        for f in src[:50]:
            shutil.copy2(f, dst)
        shutil.copy2(os.path.join(ROOT, 'data/v9_3_run_cohort/SAMPLE.json'), t)
        with pytest.raises(AssertionError):
            exp.load_records(t)          # SAMPLE.json says 100; 50 are present
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_frozen_v9_3_is_not_touched_by_this_workstream():
    """v9_3/ is FROZEN and must stay byte-identical. This suite imports from it (audit_normalise)
    and must never write to it."""
    import subprocess
    out = subprocess.run(['git', 'status', '--porcelain', 'experiments/covalentformer/v9_3'],
                         cwd=ROOT, capture_output=True, text=True).stdout
    changed = [l for l in out.splitlines() if l.strip() and not l.endswith('.pyc')]
    assert not changed, 'the frozen v9_3 directory has been modified:\n%s' % '\n'.join(changed)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
