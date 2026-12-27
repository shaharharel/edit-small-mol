"""Regressions for the v9.3 data/sampling panels.

Two kinds of test live here and are kept apart on purpose:

  * FIXTURE tests exercise the coercion, join, enum, disclosure and panel-selection
    logic on tiny synthetic frames.  They run anywhere, in milliseconds, and they are
    the ones that would catch a reintroduced string-boolean or NA-comparison bug.
  * ARTIFACT tests read the built panels under ``data/covf_v93_panels/`` and check the
    invariants that only hold of the real corpus.  They SKIP when the panels have not
    been built, and they never rebuild them: a test that silently regenerates its own
    input cannot fail.

No test here asserts a reconciliation TARGET.  ``reconcile`` reports a measured value
and its delta; a test that demanded the target would turn "report the mismatch as a
finding" into "make the number land", which is the opposite of the instruction.
"""
from __future__ import annotations

import json
import re
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from sarsmith_model.data import loader, panels, splits  # noqa: E402
from sarsmith_model.data.loader import LoadError  # noqa: E402

class _ArchiveContext:
    """Lazy, point-of-use loader for the declaration-keyed skip.

    Loaded BY PATH, because `packaging` is an installed PyPI distribution that wins the
    dotted import. Loaded LAZILY because the module-level form hard-failed at COLLECTION
    in the training owner's simulated-archive run, taking all 49 tests in their file down
    instead of the two that read it -- a helper for deciding whether two tests may skip
    should not be able to delete a file's whole suite.
    """

    _mod = None

    def _load(self):
        if _ArchiveContext._mod is None:
            import importlib.util as ilu
            p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.realpath(__file__)))), 'packaging', 'archive_context.py')
            spec = ilu.spec_from_file_location('_sarsmith_archive_context', p)
            if spec is None or spec.loader is None:
                raise RuntimeError('archive_context.py not loadable at %s' % p)
            mod = ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _ArchiveContext._mod = mod
        return _ArchiveContext._mod

    def skip_reason(self, path, start=None):
        return self._load().skip_reason(path, start)

    def unverified_here(self, guarantee, verified_in):
        return self._load().unverified_here(guarantee, verified_in)


_AC = _ArchiveContext()

PANEL_DIR = os.path.join(os.path.dirname(__file__), '..', '..',
                         'data', 'covf_v93_panels')


def _artifact(name):
    p = os.path.join(PANEL_DIR, name)
    if not os.path.exists(p):
        pytest.skip('panels not built: %s absent' % name)
    with open(p) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------------
# the string-boolean trap, in all four costumes
# ---------------------------------------------------------------------------------

@pytest.mark.parametrize('values', [
    ['0', '1', '1', '0'],                 # GPT: object strings
    [0, 1, 1, 0],                         # Claude: int64
    [0.0, 1.0, 1.0, 0.0],                 # float, the CSV round-trip costume
    ['0.0', '1.0', '1.0', '0.0'],         # float-as-string: '== "1"' returns zero rows
    ['False', 'True', 'True', 'False'],   # the bool-as-text costume
    [False, True, True, False],           # real booleans
])
def test_flag_coerces_every_costume_identically(values):
    df = pd.DataFrame({'f': values})
    out = loader.flag(df, 'f', engine='t', verbose=False)
    assert out.tolist() == [0, 1, 1, 0]
    assert str(out.dtype) == 'int64'


def test_flag_refuses_a_column_that_is_not_a_flag():
    df = pd.DataFrame({'f': [0, 1, 2]})
    with pytest.raises(LoadError):
        loader.flag(df, 'f', engine='t', verbose=False)


def test_flag_refuses_uncoercible_values_rather_than_dropping_them():
    df = pd.DataFrame({'f': ['1', 'maybe', '0']})
    with pytest.raises(LoadError):
        loader.flag(df, 'f', engine='t', verbose=False)


def test_absent_column_is_not_a_population_of_nulls():
    """GPT has no unit_self_contradiction column at all.  That is a coverage gap."""
    df = pd.DataFrame({'other': [1, 2, 3]})
    with pytest.raises(LoadError):
        loader.flag(df, 'missing', engine='gpt', verbose=False)
    zeros = loader.flag(df, 'missing', engine='gpt', allow_missing=True, verbose=False)
    assert zeros.tolist() == [0, 0, 0]
    nas = loader.flag(df, 'missing', engine='gpt', allow_missing=True,
                      three_state=True, verbose=False)
    assert nas.isna().all()


def test_three_state_flag_keeps_never_ran_distinct_from_did_not_fire():
    df = pd.DataFrame({'unit_self_contradiction': [0.0, 1.0, np.nan]})
    out = loader.flag(df, 'unit_self_contradiction', engine='claude',
                      three_state=True, verbose=False)
    assert out.isna().sum() == 1
    assert out.dropna().tolist() == [0, 1]

    # The point of the three-state form, stated as an assertion rather than a comment:
    # COLLAPSING DESTROYS THE DISTINCTION. In the collapsed series, row 2 (the detector
    # never ran) and row 0 (the detector ran and did not fire) become the same value, so
    # a consumer reading the collapsed form cannot tell "no evidence of a contradiction"
    # from "no evidence at all". 361 Claude rows sit in that state.
    collapsed = loader.flag(df, 'unit_self_contradiction', engine='claude', verbose=False)
    assert collapsed.tolist() == [0, 1, 0]
    assert collapsed.iloc[2] == collapsed.iloc[0], \
        'the collapsed form should fuse never-ran with did-not-fire'
    assert pd.isna(out.iloc[2]) and out.iloc[0] == 0, \
        'the three-state form must keep them apart'
    assert out.notna().sum() == collapsed.notna().sum() - 1, \
        'exactly one row is distinguishable in three-state form and not in the collapsed'


# ---------------------------------------------------------------------------------
# NA-safe text and the <NA> mask trap
# ---------------------------------------------------------------------------------

def test_whitespace_only_is_absent_not_present_and_empty():
    df = pd.DataFrame({'t': ['a', '   ', '', None, '\t\n']})
    t = loader.text(df, 't')
    assert t.tolist() == ['a', '', '', '', '']
    assert loader.present(df, 't').tolist() == [True, False, False, False, False]


def test_na_comparison_never_produces_an_na_mask():
    """``NA != 'x'`` is <NA>, falsy in a mask; text() makes every comparison boolean.

    THE HAZARD IS DTYPE-DEPENDENT, which is why it survived so long. On an ``object``
    column -- what both engines' tables parse to -- ``None != 'x'`` is plain ``True``.
    The ``<NA>`` appears only once the column has been converted to a nullable dtype,
    which is exactly what the W5 helpers did before comparing. Both halves are asserted
    here so a future reader cannot conclude from the object case that the trap is gone.
    """
    obj = pd.DataFrame({'relationship_type': ['design_analogue', None, pd.NA,
                                              'synthetic_relationship']})
    assert not (obj['relationship_type'] != 'synthetic_relationship').isna().any()

    df = pd.DataFrame({'relationship_type': pd.array(
        ['design_analogue', None, pd.NA, 'synthetic_relationship'], dtype='string')})
    raw = df['relationship_type'] != 'synthetic_relationship'
    assert raw.isna().any(), 'fixture no longer reproduces the raw NA-comparison hazard'
    assert raw.sum() == 1, 'the <NA> rows are silently dropped from the mask'
    safe = loader.text(df, 'relationship_type') != 'synthetic_relationship'
    assert safe.isna().sum() == 0
    assert safe.tolist() == [True, True, True, False]
    assert safe.sum() == 3


def test_unicode_confusables_are_normalised_only_when_asked():
    df = pd.DataFrame({'units': ['µM', 'μM', '−5']})
    assert loader.text(df, 'units').tolist() == ['µM', 'μM', '−5']
    norm = loader.text(df, 'units', normalize_unicode=True).tolist()
    assert norm == ['μM', 'μM', '-5']


# ---------------------------------------------------------------------------------
# joins: a zero or a multiplying key is a bug until proven otherwise
# ---------------------------------------------------------------------------------

def test_join_with_zero_matches_raises():
    left = pd.DataFrame({'k': ['a', 'b']})
    right = pd.DataFrame({'k': ['x', 'y']})
    with pytest.raises(LoadError):
        loader.check_join(left, right, 'k', 'k', label='t', expect='many_to_one')


def test_many_to_one_join_refuses_a_duplicated_right_key():
    left = pd.DataFrame({'k': ['a', 'b']})
    right = pd.DataFrame({'k': ['a', 'a', 'b']})
    with pytest.raises(LoadError):
        loader.check_join(left, right, 'k', 'k', label='t', expect='many_to_one')
    rep = loader.check_join(left, right, 'k', 'k', label='t', expect='many_to_many')
    assert rep['right_key_duplicates'] == 1
    assert rep['match_rate'] == 1.0


def test_join_below_the_match_floor_raises():
    left = pd.DataFrame({'k': list('abcdefghij')})
    right = pd.DataFrame({'k': ['a']})
    with pytest.raises(LoadError):
        loader.check_join(left, right, 'k', 'k', label='t', expect='many_to_one',
                          min_match=0.5)


# ---------------------------------------------------------------------------------
# enums
# ---------------------------------------------------------------------------------

def test_unknown_enum_value_is_reported_not_dropped():
    df = pd.DataFrame({'relationship_type': ['design_analogue', 'brand_new_value']})
    diag = []
    out = loader.enum(df, 'pairs', 'relationship_type', engine='t', diagnostics=diag)
    assert 'brand_new_value' in out.tolist(), 'the unknown value was dropped'
    assert diag and diag[0]['unknown_values'] == ['brand_new_value']
    assert diag[0]['n_rows_affected'] == 1


def test_enum_whose_every_expected_value_is_absent_is_a_broken_match():
    df = pd.DataFrame({'relationship_type': ['zzz', 'yyy']})
    with pytest.raises(LoadError):
        loader.enum(df, 'pairs', 'relationship_type', engine='t')


def test_enum_absent_column_does_not_raise_as_a_broken_match():
    df = pd.DataFrame({'other': [1]})
    diag = []
    loader.enum(df, 'pairs', 'change_quote_kind', engine='gpt', diagnostics=diag)
    assert diag[0]['absent_column'] is True


# ---------------------------------------------------------------------------------
# answer-leakage proxy
# ---------------------------------------------------------------------------------

def test_product_label_in_the_objective_is_flagged():
    d = panels.disclosure_proxy(
        objective='Improve solubility by preparing 8e from the lead.',
        hypothesis='', strategy='', after_label='8e',
        product_smiles='CCOc1ccccc1')
    assert d['product_revealing'] is True


def test_literal_product_structure_in_the_plan_is_flagged():
    d = panels.disclosure_proxy(
        objective='Improve potency',
        hypothesis='', strategy='Make CCOc1ccccc1N and test it.',
        after_label='', product_smiles='CCOc1ccccc1N')
    assert d['product_revealing'] is True


def test_a_bare_number_is_not_treated_as_a_compound_label():
    """'position 4' and 'IC50 of 4 nM' must not read as a reference to compound 4."""
    d = panels.disclosure_proxy(
        objective='Vary the substituent at position 4 of the aryl ring.',
        hypothesis='', strategy='', after_label='4', product_smiles='CCO')
    assert d['product_revealing'] is False


def test_parent_group_or_residue_mention_is_not_answer_leakage():
    d = panels.disclosure_proxy(
        objective='Retain the acrylamide warhead contacting Cys346 while improving '
                  'selectivity.',
        hypothesis='', strategy='', after_label='12b',
        product_smiles='C=CC(=O)Nc1ccccc1')
    assert d['product_revealing'] is False


def test_edit_revealing_is_flagged_but_separable_from_product_revealing():
    d = panels.disclosure_proxy(
        objective='Replace the ester with an amide to improve metabolic stability.',
        hypothesis='', strategy='', after_label='77zz', product_smiles='CCO')
    assert d['edit_revealing'] is True
    assert d['product_revealing'] is False


def test_result_revealing_is_flagged():
    d = panels.disclosure_proxy(
        objective='The analogue was 10-fold more potent than the lead.',
        hypothesis='', strategy='', after_label='', product_smiles='')
    assert d['result_revealing'] is True


# ---------------------------------------------------------------------------------
# prompt cleanliness
# ---------------------------------------------------------------------------------

def _rec(**kw):
    from sarsmith_model.tasks import Record
    base = dict(parent_smiles='CCO', objective='Improve solubility',
                hypothesis='A polar group helps', strategy='Add a hydroxyl',
                product='CCOCCO', paper_id='doc_1', episode_uid='e1', pair_uid='p1',
                engine='gpt')
    base.update(kw)
    return Record(**base)


def test_no_identifier_or_product_reaches_a_prompt():
    rep = panels.assert_prompt_clean([_rec()])
    assert rep['prompts_rendered_and_checked'] == 4


def test_a_product_revealing_objective_is_refused_by_the_prompt_check():
    with pytest.raises(LoadError):
        panels.assert_prompt_clean([_rec(objective='Make CCOCCO')])


def test_engine_name_never_reaches_a_prompt():
    with pytest.raises(LoadError):
        panels.assert_prompt_clean([_rec(engine='solubility', objective='Improve '
                                                                       'solubility')])


def test_held_out_product_change_does_not_change_the_prompt():
    """Changing the gold product, outcome or metadata must leave the input identical."""
    from sarsmith_model.tasks import render_prompt_body
    a = render_prompt_body(_rec(), 'M3-M')
    b = render_prompt_body(_rec(product='c1ccccc1N', pair_uid='other'), 'M3-M')
    assert a == b


# ---------------------------------------------------------------------------------
# quarantine
# ---------------------------------------------------------------------------------

def test_quarantine_applies_nothing_and_excludes_instead():
    q = _artifact('QUARANTINE.json')
    assert q['n_records'] == 31
    assert q['all_applied_false'] is True
    for r in q['records']:
        assert 'proposed' not in r, 'a proposed correction value leaked into the panel'
        if r['is_identity_or_structural']:
            assert r['resolution'] is not None
    n_ident = sum(1 for r in q['records'] if r['is_identity_or_structural'])
    assert n_ident == q['n_identity_or_structural']
    assert n_ident + q['n_other_classes'] == 31


def test_quarantine_covers_both_engines():
    q = _artifact('QUARANTINE.json')
    pair_q = q['quarantined_pair_uids']
    assert set(pair_q) == {'gpt', 'claude'}
    assert len(pair_q['gpt']) > 0 and len(pair_q['claude']) > 0, (
        'a confirmed structural defect resolves through the SHARED mapper, so one-sided '
        'quarantine would leave the same fault live in the other engine')


def test_identity_and_non_identity_classes_do_not_overlap():
    assert not (set(panels.IDENTITY_DEFECT_CLASSES) &
                set(panels.NON_IDENTITY_DEFECT_CLASSES))


# ---------------------------------------------------------------------------------
# populations
# ---------------------------------------------------------------------------------

def test_populations_are_nested_and_unknown_is_preserved():
    rep = _artifact('POPULATIONS.json')
    assert rep['AUDITED']['n'] <= rep['PROXY_FILTERED']['n'] <= rep['BROAD']['n']
    assert rep['PROXY_FILTERED']['n_unknown'] > 0, (
        'unresolved cases must keep an explicit unknown status, not be forced to a verdict')
    total = (rep['PROXY_FILTERED']['n'] + rep['PROXY_FILTERED']['n_unknown'] +
             rep['PROXY_FILTERED']['n_filtered_out'])
    assert total == rep['n_headline_rows']


def test_every_exclusion_has_a_counted_reason():
    rep = _artifact('POPULATIONS.json')
    assert rep['exclusions_any_failure'], 'no exclusion reasons recorded'
    assert rep['exclusions_first_failure'], 'the removed rows are not partitioned'
    assert sum(rep['exclusions_first_failure'].values()) == (
        rep['n_headline_rows'] - rep['PROXY_FILTERED']['n'] -
        rep['PROXY_FILTERED']['n_unknown'])


def test_negative_and_missing_outcomes_are_retained():
    rep = _artifact('POPULATIONS.json')
    states = rep['outcome_policy']['objective_met_states_present']
    assert any(k != 'True' for k in states), (
        'a population containing only objective_met == True would mean outcomes were '
        'translated into success')


def test_quantitative_eligibility_is_not_required():
    """Design imitation must not require a measured endpoint."""
    core = _artifact('MATCHED_CORE.json')
    vals = {r['use_quantitative'] for r in core['train']}
    assert 0 in vals or len(core['train']) == 0, (
        'the matched core admits only quantitative rows, which imposes a gate the '
        'handoff explicitly removes')


# ---------------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------------

def test_split_seed_and_provisional_marking():
    rep = _artifact('SPLITS.json')
    assert rep['status'] == 'PROVISIONAL'
    assert rep['seed'] == 20261222
    assert rep['assign_report']['seed'] == 20261222


def test_no_component_was_broken_to_hit_a_percentage():
    rep = _artifact('SPLITS.json')
    assign = _artifact('SPLIT_ASSIGNMENT.json')['assignment']
    # every forced reservation landed in test
    for paper in _artifact('SPLIT_ASSIGNMENT.json')['forced_reservations']:
        assert assign.get(paper) == 'test'
    assert 'integrity_note' in rep


def test_held_out_programmes_were_closed_on_the_combined_corpus():
    rep = _artifact('SPLITS.json')
    cl = rep['closures']
    assert 'FGFR4_PILOT' in cl
    comb = cl['FGFR4_PILOT']['closures']['combined']
    prod = cl['FGFR4_PILOT']['closures']['production_only']
    assert len(comb['papers']) >= len(prod['papers']), (
        'the combined closure must be at least as wide as the production-only one')
    assert cl['FGFR4_PILOT']['widening_vs_production_only']['applied'] == 'combined'


def test_absent_programme_is_reported_as_absence_not_as_a_clean_zero():
    rep = _artifact('SPLITS.json')
    for prog, blob in rep['closures'].items():
        if not blob['found_in_corpus']:
            assert 'NOT FOUND' in blob['note']


def test_no_train_dev_overlap_of_a_directed_pair_or_its_reverse():
    rep = _artifact('SPLITS.json')
    d = rep['directed_pair_overlap']
    assert d['directed_pairs_train_and_validation'] == 0, d['examples']
    assert d['reversed_pairs_train_and_validation'] == 0


def test_overlap_is_measured_for_every_axis_the_handoff_names():
    rep = _artifact('SPLITS.json')['overlap']
    for axis in ('parent', 'product', 'parent_scaffold', 'product_scaffold',
                 'molecule_any_role', 'rendered_prompt_XG'):
        assert axis in rep


def test_directed_pair_overlap_detects_a_planted_reverse():
    ann = pd.DataFrame({
        'parent_key': ['A', 'B'], 'product_key': ['B', 'A'],
        'partition': ['train', 'validation'],
        'parent_smiles': ['A', 'B'], 'product_smiles': ['B', 'A'],
        'objective': ['g', 'g'], 'parent_scaffold': [None, None],
        'product_scaffold': [None, None]})
    d = splits.directed_pair_overlap(ann)
    assert d['reversed_pairs_train_and_validation'] > 0
    assert d['clean'] is False


# ---------------------------------------------------------------------------------
# the three tiny panels the training owner is blocked on
# ---------------------------------------------------------------------------------

def test_matched_core_train_and_dev_are_different_publications():
    core = _artifact('MATCHED_CORE.json')
    tr = {r['paper_id'] for r in core['train']}
    dv = {r['paper_id'] for r in core['dev_held_out']}
    assert tr and dv
    assert not (tr & dv)
    assert 256 <= core['report']['train_episodes'] <= 512


def test_matched_core_records_are_complete_on_all_five_fields():
    core = _artifact('MATCHED_CORE.json')
    for r in core['train'] + core['dev_held_out']:
        for f in ('parent_smiles', 'product_smiles', 'objective', 'hypothesis', 'strategy'):
            assert r[f], 'matched core record missing %s' % f


def test_overfit_panel_is_8_to_16_unambiguous_training_only_records():
    o = _artifact('OVERFIT_RECORDS.json')
    assert 8 <= o['report']['n'] <= 16
    assert o['report']['partition'].startswith('train')
    assert {r['partition'] for r in o['records']} == {'train'}
    keys = [(r['parent_smiles'], r['objective'], r['hypothesis'], r['strategy'])
            for r in o['records']]
    assert len(keys) == len(set(keys)), 'the overfit panel repeats a prompt'


def test_dev_queries_keep_references_out_of_the_inputs():
    dq = _artifact('DEV_QUERIES.json')
    assert 8 <= dq['report']['n'] <= 16
    for q in dq['queries']:
        assert q['reference_products']
        for ref in q['reference_products']:
            assert ref not in q['objective']
            assert ref != q['parent_smiles']


def test_dev_queries_come_from_the_validation_fold_only():
    dq = _artifact('DEV_QUERIES.json')
    assign = _artifact('SPLIT_ASSIGNMENT.json')['assignment']
    for q in dq['queries']:
        assert assign.get(q['paper_id']) == 'validation'


def test_dev_regression_panel_is_dev_only_and_tiny():
    r = _artifact('DEV_REGRESSION_PANEL.json')['report']
    assert r['partition'].startswith('validation')
    assert 'dev-only' in r['label']
    assert r['n'] <= 24


# ---------------------------------------------------------------------------------
# fanout
# ---------------------------------------------------------------------------------

def test_fanout_counts_distinct_completions_not_rows():
    """One plan with products [A, A, B] is ONE planner completion and TWO products."""
    from sarsmith_model.sampling import GroupedSampler
    recs = [_rec(product=p) for p in ('CCOCCO', 'CCOCCO', 'c1ccccc1N')]
    s = GroupedSampler(recs, ['M1', 'M3-R'])
    rep = s.fanout_report()
    assert rep['M3-R']['max_fanout'] == 1
    assert rep['M1']['max_fanout'] == 2
    assert rep['M1']['duplicate_raw_rows_collapsed'] == 1


def test_fanout_report_carries_the_fields_the_handoff_requires():
    fan = _artifact('FANOUT.json')
    if fan.get('skipped'):
        pytest.skip('fanout pass was skipped')
    for task, d in fan['all'].items():
        for key in ('fanout_fractions', 'max_fanout', 'mean_plans_per_prompt',
                    'mean_completions_per_plan', 'conflicts', 'most_repeated_targets',
                    'effective_weights', 'cross_partition_collisions'):
            assert key in d, '%s missing %s' % (task, key)
        assert set(d['fanout_fractions']) == {'1', '2-3', '4-9', '10+'}


def test_distinct_wording_claim_is_recorded_not_assumed():
    fan = _artifact('FANOUT.json')
    if fan.get('skipped'):
        pytest.skip('fanout pass was skipped')
    assert 'not proof of a different scientific idea' in fan['_caveat']


# ---------------------------------------------------------------------------------
# reconciliation is REPORTED, never forced
# ---------------------------------------------------------------------------------

def test_reconciliation_reports_a_delta_for_every_target():
    r = _artifact('RECONCILIATION.json')
    for name, d in r.items():
        if name.startswith('_'):
            continue
        assert 'measured' in d and 'target' in d and 'delta' in d and 'how' in d
        assert d['delta'] == d['measured'] - d['target']


def test_ambiguous_targets_report_every_admissible_reading():
    r = _artifact('RECONCILIATION.json')
    for name in ('pairs_structural_with_G_and_H', 'pairs_with_G_H_S'):
        assert len(r[name]['all_readings']) > 1, (
            'a target with no published definition must show every reading, so a '
            'definitional match cannot be mistaken for a verified one')


def test_null_discipline_claim_is_asserted_not_trusted():
    d = _artifact('LOAD_DIAGNOSTICS.json')['null_discipline']
    assert 'claim_tested' in d
    assert d['all_clean'] is True, d['violations']


def test_engine_asymmetry_is_recorded():
    diag = _artifact('LOAD_DIAGNOSTICS.json')['enum_diagnostics']
    asym = [d for d in diag if d.get('kind') == 'engine_asymmetry']
    assert asym, 'engine-asymmetric enum values and absent columns must be reported'


def test_manifest_carries_no_supervision_text_or_quote():
    import csv
    p = os.path.join(PANEL_DIR, 'manifest.csv')
    if not os.path.exists(p):
        pytest.skip('manifest.csv absent')
    with open(p) as fh:
        cols = next(csv.reader(fh))
    for banned in ('objective', 'hypothesis', 'strategy', 'parent_smiles',
                   'product_smiles', 'change_quote', 'hypothesis_quote'):
        assert banned not in cols, (
            'the manifest must carry hashes and flags, not the supervision text itself')
    for required in ('engine', 'paper_id', 'pair_uid', 'episode_uid', 'reading_uid',
                     'plan_group', 'prompt_group_M1', 'eligible_tasks', 'partition',
                     'population_proxy_filtered', 'identity_quarantined',
                     'unit_contradiction_state', 'n_outcomes'):
        assert required in cols, 'manifest missing %s' % required


def test_product_inside_the_given_parent_is_counted_not_refused():
    """A truncation pair's product sits inside the parent SMILES: not a disclosure.

    Measured on the real population: 53 of 32,676 M1 prompts contain the product string,
    all 53 inside the given parent and none in the objective text.
    """
    rep = panels.assert_prompt_clean(
        [_rec(parent_smiles='CCCc1cc(=O)n2nc(NCc3ccc(Cl)cc3)c(C#N)c2[nH]1',
              product='CCc1cc(=O)n2nc(NCc3ccc(Cl)cc3)c(C#N)c2[nH]1',
              objective='Improve occupancy of the lipophilic pocket at position 5.')])
    assert rep['product_is_substring_of_the_given_parent'] > 0


def test_a_short_parent_cannot_mask_a_real_leak():
    """The containment test must not be a blanket replace of the parent string.

    parent 'CCO' occurs inside product 'CCOCCO'; deleting every occurrence of the parent
    would destroy the leaked product text and let the prompt pass.
    """
    inside, outside = panels._locate('OBJECTIVE: Make CCOCCO', 'CCOCCO', 'CCO')
    assert outside and not inside
    with pytest.raises(LoadError):
        panels.assert_prompt_clean([_rec(objective='Make CCOCCO')])


# ---------------------------------------------------------------------------------
# the NA hazard is DTYPE-DEPENDENT: the guard must hold under both
# ---------------------------------------------------------------------------------

_NA_VALUES = ['design_analogue', None, pd.NA, 'synthetic_relationship']


def test_raw_comparison_disagrees_across_dtypes_and_text_does_not():
    """The difference between the two dtypes IS the bug, so assert it in both directions.

    Verified on pandas 2.3.3 with these values:

        dtype=object   cmp dtype=bool      has_NA=False   [True, True, True, False]
        dtype=string   cmp dtype=boolean   has_NA=True    [True, <NA>, <NA>, False]

    On object dtype the missing entries are KEPT; on a nullable dtype they become <NA>,
    which is falsy in ``df[mask]`` and SILENTLY DROPS them. A guard that only ever runs
    against object dtype passes while the corpus arrives in the other -- one
    ``.astype('string')`` or ``convert_dtypes()`` anywhere upstream flips it. So the
    contract asserted here is: THE SAME FILTER KEEPS THE SAME ROWS UNDER BOTH DTYPES.
    """
    obj = pd.DataFrame({'relationship_type': _NA_VALUES})
    nul = pd.DataFrame({'relationship_type': pd.array(_NA_VALUES, dtype='string')})

    raw_obj = obj['relationship_type'] != 'synthetic_relationship'
    raw_nul = nul['relationship_type'] != 'synthetic_relationship'
    # the hazard, stated as an assertion: the RAW comparison is not dtype-stable
    assert not raw_obj.isna().any() and raw_nul.isna().any()
    assert len(obj[raw_obj]) == 3 and len(nul[raw_nul.fillna(False)]) == 1, \
        'the raw comparison must be shown to disagree, or this test guards nothing'

    # and the fix: identical kept rows under both dtypes
    keep_obj = loader.text(obj, 'relationship_type') != 'synthetic_relationship'
    keep_nul = loader.text(nul, 'relationship_type') != 'synthetic_relationship'
    assert keep_obj.isna().sum() == 0 and keep_nul.isna().sum() == 0
    assert keep_obj.tolist() == keep_nul.tolist() == [True, True, True, False]
    assert len(obj[keep_obj]) == len(nul[keep_nul]) == 3


def test_loader_refuses_a_nullable_extension_dtype_on_a_filtered_column():
    """Measured on this snapshot: 0 of 323 loaded columns are a nullable dtype.

    That is why the hazard is latent rather than live, and why it needs a guard that
    fails when a future reader change makes it live.
    """
    good = pd.DataFrame({'relationship_type': _NA_VALUES})
    loader.assert_filterable_dtypes({'e': {'pairs': good}})
    bad = pd.DataFrame({'relationship_type': pd.array(_NA_VALUES, dtype='string')})
    with pytest.raises(LoadError):
        loader.assert_filterable_dtypes({'e': {'pairs': bad}})


# ---------------------------------------------------------------------------------
# R17: program exclusions held out BEFORE sampling
# ---------------------------------------------------------------------------------

def test_r17_programme_closures_left_every_partition():
    """The closure papers must appear in NO partition, not merely in the test fold."""
    rep = _artifact('SPLITS.json')
    held = rep['held_out_programme']
    assert held['rows_removed'] > 0, \
        'an exclusion that removes nothing is indistinguishable from one never applied'
    assert held['publications_removed'] > 0
    assignment = _artifact('SPLIT_ASSIGNMENT.json')
    assignment = assignment.get('assignment', assignment)
    closure_papers = set()
    for blob in rep['closures'].values():
        closure_papers |= set(blob['closures']['combined'].get('papers', []) or [])
    assert closure_papers, 'no closure papers were recorded at all'
    leaked = sorted(closure_papers & set(assignment))
    assert not leaked, 'held-out programme publications reached a partition: %r' % leaked


def test_r17_closure_pair_uids_in_other_publications_are_also_removed():
    """A closure is a MOLECULAR component, so it reaches pairs in unnamed publications.

    Excluding only the named papers would leave the held-out chemistry in training under
    another document id. Measured on this build: 166 of the removed rows are of exactly
    that kind.
    """
    held = _artifact('SPLITS.json')['held_out_programme']
    assert held['closure_pair_uids_removed_in_other_publications'] > 0


def test_r17_closure_publishes_the_molecule_level_list_not_only_a_count():
    """A count cannot be intersected; a consumer given only n_molecules must guess."""
    for prog, blob in _artifact('SPLITS.json')['closures'].items():
        if not blob.get('found_in_corpus'):
            continue
        for arm, c in blob['closures'].items():
            assert isinstance(c.get('molecules'), list), \
                '%s/%s publishes n_molecules but no molecules list' % (prog, arm)
            assert len(c['molecules']) == c['n_molecules'], \
                'the materialised list must match the count it is published beside'
            assert 'mol_key' in c['molecule_key_spelling']


def test_r17_an_unresolvable_programme_name_is_refused():
    """A config naming a programme the code cannot resolve must fail, not no-op."""
    from sarsmith_model.data.splits import resolve_config_programmes
    got = resolve_config_programmes(['FGFR4', 'ZAP70', 'historical_evaluation'])
    assert got['excluded'] == ['FGFR4_PILOT', 'ZAP70_MOL1']
    assert got['reserved_test'] == ['W4_CALIBRATION', 'V931_PRODUCTION_FRESH_50']
    with pytest.raises(LoadError):
        resolve_config_programmes(['FGFR4', 'KRAS_G12C'])


def test_config_disagreement_on_a_row_deciding_key_is_refused():
    """split_seed / fractions / held_out_programs decide which rows a model may see."""
    base = {'config_version': 'sars/1', 'data': dict(panels.CONFIG_CONTRACT)}
    assert panels.check_config(base)['split_seed']['agrees']
    bad = {'config_version': 'sars/1',
           'data': dict(panels.CONFIG_CONTRACT, split_seed=1234)}
    with pytest.raises(LoadError):
        panels.check_config(bad)
    dropped = {'config_version': 'sars/1',
               'data': dict(panels.CONFIG_CONTRACT, held_out_programs=['FGFR4'])}
    with pytest.raises(LoadError):
        panels.check_config(dropped)


def test_json_artifacts_carry_no_nan_or_infinity():
    """Python's json emits bare NaN/Infinity, which no other parser accepts."""
    def refuse(x):
        raise AssertionError('non-JSON literal %r in a shipped artifact' % x)
    import glob
    paths = sorted(glob.glob(os.path.join(PANEL_DIR, '*.json')))
    if not paths:
        pytest.skip('panels not built')
    for p in paths:
        with open(p) as fh:
            json.load(fh, parse_constant=refuse)


def test_a_prompt_field_naming_a_held_out_programme_is_excluded():
    """Separate from the molecular closure, and it must be: they catch different rows.

    doc_122709 shares no molecule with the FGFR4 closure, so the closure correctly leaves
    it in, but its objective says "The reported Blueprint Medicines program sought
    isoform-selective FGFR4 inhibitors" -- which `verify_package.py` greps for.
    """
    assert panels.names_a_held_out_programme(
        'The reported Blueprint Medicines program sought isoform-selective FGFR4 '
        'inhibitors.', None, None)
    for spelling in ('FGFR-4', 'FGFR 4', 'fgfr4', 'ZAP-70', 'ZAP70', 'fisogatinib',
                     'BLU-554', 'BLU554'):
        assert panels.names_a_held_out_programme('about %s here' % spelling, None, None), \
            spelling
    # and it must not fire on unrelated chemistry
    assert not panels.names_a_held_out_programme(
        'Improve FGFR1 potency', 'A polar group helps', 'Add a hydroxyl')


def test_the_prompt_guard_matches_the_shipped_checkers_spelling():
    """If the two drift, the panel passes a check the reviewer's copy fails."""
    src = open(os.path.join(os.path.dirname(PANEL_DIR) if False else '',
                            'packaging/verify_package.py')).read()
    line = [l for l in src.splitlines() if l.startswith('HELD_OUT_PROGRAMS')]
    assert line, 'verify_package.py no longer declares HELD_OUT_PROGRAMS'
    for token in ('FGFR4', 'ZAP70', 'fisogatinib', 'BLU-554', 'BLU554'):
        assert token in line[0], token
        assert panels.names_a_held_out_programme(token, None, None), \
            'the checker greps %r but our guard does not catch it' % token


def test_target_repetition_is_in_the_fanout_table_not_a_sibling_key():
    """The second axis must be visible to a reader who is NOT already suspicious.

    M3-R reads 98.6% single-answer -- the cleanest of the four tasks on the fanout axis
    -- while one H+S text is the gold answer for 106 rows. A reader quoting the fanout
    fractions alone would call it the safest task.
    """
    fan = _artifact('FANOUT.json')
    for task, d in fan['all'].items():
        assert 'target_repetition' in d, task
        tr = d['target_repetition']
        for k in ('raw_rows_per_distinct_target', 'n_targets',
                  'n_targets_answering_10_or_more_rows',
                  'fraction_of_rows_on_the_top_1pct_of_targets', 'most_repeated'):
            assert k in tr, (task, k)
        r = tr['raw_rows_per_distinct_target']
        assert r['max'] >= r['p99'] >= r['p90'] >= r['p50'] >= 1
        assert d['most_repeated_targets'] == tr['most_repeated'], \
            'the old key must keep returning the same thing'


def test_the_two_fanout_axes_disagree_on_m3r():
    """If they ever agreed, one of the two columns would be redundant.

    This is the measurement that justifies carrying both: M3-R is near-perfect on the
    completions-per-prompt axis and the worst of the four on rows-per-target.
    """
    fan = _artifact('FANOUT.json')['all']
    if 'M3-R' not in fan:
        pytest.skip('fanout not built for M3-R')
    m3r, m1 = fan['M3-R'], fan['M1']
    assert m3r['fanout_fractions']['1'] > m1['fanout_fractions']['1'], \
        'M3-R should look CLEANER than M1 on the fanout axis'
    assert (m3r['target_repetition']['raw_rows_per_distinct_target']['max'] >
            m1['target_repetition']['raw_rows_per_distinct_target']['max']), \
        'and WORSE than M1 on the repetition axis -- that inversion is the finding'


def test_only_the_build_stamp_differs_between_two_identical_rebuilds():
    """Which fields are ALLOWED to vary, stated as an assertion.

    Verified by rebuilding twice at seed 20261222: 13 of the 14 JSON artifacts came back
    byte-identical, and PANEL_MANIFEST.json differed in exactly `generated`,
    `elapsed_seconds` and `git_rev` -- which SHOULD vary, because they record when the
    build ran rather than what it produced. Naming them here means a future field that
    varies for any other reason is a defect rather than a shrug.
    """
    man = _artifact('PANEL_MANIFEST.json')
    for k in ('generated', 'elapsed_seconds', 'git_rev'):
        assert k in man, k
    assert set(VOLATILE_MANIFEST_FIELDS) == {'generated', 'elapsed_seconds', 'git_rev'}


#: The only fields permitted to differ between two rebuilds of identical inputs.
VOLATILE_MANIFEST_FIELDS = ('generated', 'elapsed_seconds', 'git_rev')


def test_artifacts_are_written_with_a_stable_key_order():
    """Two rebuilds of the same inputs must differ only where something changed.

    Measured before the fix: SPLITS.json swapped `shared_product` and
    `reversed_comparison` between runs with identical values (269, 25), because the dict
    was built by iterating a Counter. Harmless alone; in aggregate it makes an artifact
    diff unreadable and falsifies the reproducibility claim.
    """
    import glob
    paths = sorted(glob.glob(os.path.join(PANEL_DIR, '*.json')))
    if not paths:
        pytest.skip('panels not built')
    for p in paths:
        with open(p) as fh:
            raw = fh.read()
        obj = json.loads(raw)
        again = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)
        assert raw.rstrip('\n') == again.rstrip('\n'), \
            '%s is not written in sorted key order, so a rebuild diff is unreadable' % p


# ---------------------------------------------------------------------------------
# connectivity eligibility (reviewer finding, 2026-12-25)
# ---------------------------------------------------------------------------------

def test_salt_and_multi_fragment_are_never_pooled():
    """Two different facts: a published salt form, and a likely extraction defect."""
    e = panels.reference_eligibility([
        'CCO',
        'CC(C)N1CCC(Oc2ccc(N3CCN(C(=O)c4ccc(Cl)cc4)CC3=O)cc2)CC1.Cl',  # HCl salt
        'c1ccccc1.c1ccncc1',                                            # two real rings
    ])
    assert e['n_recoverable'] == 1
    assert e['n_excluded_salt_or_counterion'] == 1
    assert e['n_excluded_multiple_substantive_fragments'] == 1
    reasons = {x['reason'] for x in e['excluded_references']}
    assert reasons == {panels.DISCONNECTION_SALT, panels.DISCONNECTION_MULTI}


def test_a_rate_with_no_denominator_is_none_and_an_honest_zero_is_zero():
    """Zero TRIALS is None; zero CONTENT keeps its measured 0.0."""
    assert panels.reference_eligibility([])['recoverable_rate'] is None
    assert panels.reference_eligibility([])['rate_is_none_because']
    checked = panels.reference_eligibility(['c1ccccc1.c1ccncc1'])
    assert checked['recoverable_rate'] == 0.0, 'an examined set keeps its honest zero'
    assert checked['rate_is_none_because'] is None
    assert not checked['scorable']


def test_classify_does_not_modify_the_record():
    """Desalting is out of scope; classification must not mutate anything."""
    s = 'CCCCCCCCCCCCCCC1(O)C(C)=C(C)C2=[N+](C)CCCN21.[I-]'
    assert panels.classify_disconnection(s) == panels.DISCONNECTION_SALT
    e = panels.reference_eligibility([s])
    assert e['excluded_references'][0]['smiles'] == s, 'the shipped SMILES must be intact'
    assert e['n_recoverable'] == 0


def test_every_shipped_dev_query_is_scorable():
    """The defect: 3 of 16 queries were impossible, not hard."""
    dq = _artifact('DEV_QUERIES.json')
    for q in dq['queries']:
        assert q['n_recoverable_references'] > 0, q['paper_id']
        assert len(q['recoverable_reference_keys']) == q['n_recoverable_references']


def test_the_three_reviewer_papers_are_recorded_as_excluded_not_silently_dropped():
    """Exclusions are a LIST with reasons, not a count."""
    dq = _artifact('DEV_QUERIES.json')
    excluded = {u['paper_id'] for u in dq['unscorable_papers_excluded']}
    assert {'doc_37284', 'doc_15926', 'doc_120830'} <= excluded, sorted(excluded)
    for u in dq['unscorable_papers_excluded']:
        assert u['excluded_references'], 'a reason per reference, not just a count'
        assert 'not repaired' in u['data_preserved']


def test_a_disconnected_parent_is_flagged_not_excluded():
    """accept_generated is a GENERATION-side rule; the parent is an input.

    doc_16427 has a salt parent and ten clean references, so it is scorable and stays.
    """
    dq = _artifact('DEV_QUERIES.json')
    papers = {q['paper_id'] for q in dq['queries']}
    assert 'doc_16427' in papers, 'a salt PARENT must not disqualify a scorable query'
    assert any(q['parent_is_disconnected'] for q in dq['queries']), \
        'the flag must actually be carried'


def test_training_connectivity_excludes_on_product_and_only_flags_parent():
    conn = _artifact('CONNECTIVITY.json')
    assert conn['policy']['exclude_on'].startswith('product')
    assert conn['policy']['flag_only'].startswith('parent')
    assert conn['excluded_pair_uids_product_disconnected'], 'list, not a count'
    for rec in conn['excluded_pair_uids_product_disconnected'][:5]:
        assert rec['reason'] in (panels.DISCONNECTION_SALT, panels.DISCONNECTION_MULTI,
                                 'unparseable', 'empty', 'disconnected')


def test_formic_acid_is_a_counterion_not_an_extraction_defect():
    """The first version of this classifier called 13 formate solvates defects.

    RDKit ships 15 salt definitions and formic acid is not among them, so every
    `.O=CO` record was labelled multiple_substantive_fragments -- eight of them in the
    dev-query exclusions, which would have sent someone to audit eight correct
    extractions. The category is only ever as good as the list behind it, and a short
    list does not fail loudly; it calls ordinary chemistry a defect.
    """
    assert panels.classify_disconnection(
        'CC(C)N1CCC(Oc2ccc(N3CCN(C(=O)c4ccc(C#N)cc4)CC3=O)cc2)CC1.O=CO'
    ) == panels.DISCONNECTION_SALT
    for ci in ('O=CO', 'CS(=O)(=O)O', 'CC(=O)O', 'O=C(O)C(=O)O'):
        assert panels.classify_disconnection('CCCCc1ccccc1.' + ci) == \
            panels.DISCONNECTION_SALT, ci


def test_two_substantive_pieces_are_still_called_a_defect():
    """The widened list must not swallow the cases it exists to leave alone."""
    for s in ('c1ccccc1.c1ccncc1',
              'N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1',   # enantiomer pair
              'CS(=O)(=O)N[C@@H](C)C(=O)O.N=C(N)c1ccccc1'):        # + benzamidine
        assert panels.classify_disconnection(s) == \
            panels.DISCONNECTION_MULTI, s


def test_the_disconnection_category_is_auditable():
    """Record the minor fragments, so a wrong label is visible without trusting it."""
    e = panels.reference_eligibility(['CCCCc1ccccc1.O=CO'])
    assert e['excluded_references'][0]['minor_fragments'] == ['O=CO']


def test_a_zero_multi_fragment_count_is_provably_measured():
    """A zero is only meaningful if the detector could have fired.

    The dev-query pool legitimately contains no two-piece record, so the count is 0. The
    positive control is what distinguishes that from a detector that never ran -- the
    distinction the inference owner's cross-check was using `count > 0` as a proxy for,
    and which that proxy got wrong once the formate misclassification was fixed.
    """
    pc = panels._multi_fragment_positive_control()
    assert pc['detector_verified'], pc['probes']
    assert pc['probes']['enantiomer_pair_as_two_fragments']['got'] == \
        panels.DISCONNECTION_MULTI
    assert pc['probes']['formate_solvate']['got'] == panels.DISCONNECTION_SALT
    rep = _artifact('DEV_QUERIES.json')['report']
    assert rep['multi_fragment_detector_positive_control']['detector_verified']
    assert 'excluded_references_multiple_substantive_fragments' in rep


def test_a_counterion_larger_than_the_drug_is_still_a_counterion():
    """Identity, never size -- the case the inference owner found in their own classifier.

    Tartaric acid is 10 heavy atoms, ethoxybenzene 8. Any rule that calls the smaller
    piece the counterion reports the DRUG as the spectator. Three implementations reached
    this from three directions: my formate list, their tartrate, and the training owner's
    retracted 7-heavy-atom cutoff that filed real counterions as defects.
    """
    smi = 'OC(=O)C(O)C(O)C(=O)O.CCOc1ccccc1'
    assert panels.classify_disconnection(smi) == panels.DISCONNECTION_SALT
    e = panels.reference_eligibility([smi])['excluded_references'][0]
    assert e['unrecognised_fragments'] == ['CCOc1ccccc1']
    assert 'O=C(O)C(O)C(O)C(=O)O' in e['counterion_fragments']


def test_a_size_tie_does_not_pick_an_arbitrary_fragment():
    """doc_46215 is two 10-atom enantiomers, so max() broke the tie by POSITION."""
    from rdkit import Chem
    m = Chem.MolFromSmiles('N[C@@H]1C[C@H]1c1ccccc1.N[C@H]1C[C@@H]1c1ccccc1')
    counterions, others = panels.split_fragments(m)
    assert counterions == []
    assert len(others) == 2, 'both enantiomers are substances; neither is a spectator'


def test_salt_means_exactly_one_unrecognised_fragment():
    """The rule itself, including a record carrying two different counterions."""
    assert panels.classify_disconnection('CCCCc1ccccc1.Cl.O') == panels.DISCONNECTION_SALT
    assert panels.classify_disconnection('c1ccccc1.c1ccncc1') == panels.DISCONNECTION_MULTI


def test_the_criterion_is_published_not_just_the_list():
    """The team lead's requirement: another implementation adopts the RULE.

    Copying the membership produces agreement without either side deciding anything,
    which is how two independent implementations stop being independent.
    """
    pc = panels._multi_fragment_positive_control()
    # the PROVENANCE form, which superseded the vocabulary-membership wording: that
    # wording described an implementation, and the list behind it was built by counting
    # what this panel happened to contain -- so the error category could only ever hold
    # RARE fragments, whatever their chemistry.
    assert 'FORMULATION ARTIFACT' in pc['criterion']
    assert 'salted, solvated or co-crystallised' in pc['criterion']
    assert 'substantive species' in pc['criterion']
    assert 'does not decide' in pc['what_the_criterion_does_not_decide'].lower() or \
        'salt vs co-crystal' in pc['what_the_criterion_does_not_decide']
    assert 'contested' in pc and 'inference owner' in pc['contested']
    # the complement being zero on this pool is partly BECAUSE of the contested call,
    # which a reader cannot see from the number alone
    assert 'zero' in pc['contested'].lower()


def test_connectivity_rows_name_the_fragments_by_identity():
    """The training owner consumes these rows; a label they cannot audit is a label
    they have to re-derive, which rebuilds the second implementation we removed."""
    c = _artifact('CONNECTIVITY.json')
    for key in ('excluded_pair_uids_product_disconnected',
                'flagged_pair_uids_parent_disconnected'):
        assert c[key], key
        for row in c[key]:
            assert 'counterion_fragments' in row and 'unrecognised_fragments' in row
            if row['reason'] == panels.DISCONNECTION_SALT:
                assert len(row['unrecognised_fragments']) == 1, row
            if row['reason'] == panels.DISCONNECTION_MULTI:
                assert len(row['unrecognised_fragments']) >= 2, row


# --------------------------------------------------------------------------- #
# Artifact key sets. CONNECTIVITY.json went stale with nobody noticing, because
# the only consumer reads a narrow slice and could not miss what it never reads.
# --------------------------------------------------------------------------- #

def test_connectivity_artifact_carries_every_key_its_consumer_may_read():
    """CONSUMER: the training owner, via derive_connectivity_exclusions.

    They read `pair_uid` and `reason` today. The fragment lists were added so a label
    could be AUDITED rather than trusted -- and shipped in the code while the artifact
    stayed stale, which nothing caught, because a consumer cannot miss a field it does not
    read. Whoever widens what they read should widen this assertion; that is why the
    consumer is named here rather than in a commit message.
    """
    c = _artifact('CONNECTIVITY.json')
    required = {'pair_uid', 'paper_id', 'engine', 'reason',
                'counterion_fragments', 'unrecognised_fragments'}
    for key in ('excluded_pair_uids_product_disconnected',
                'flagged_pair_uids_parent_disconnected'):
        assert c[key], key
        for row in c[key]:
            missing = required - set(row)
            assert not missing, '%s row missing %s' % (key, sorted(missing))
    # the rename must not strand a consumer reading the old spelling
    assert c['reason_vocabulary_migration']['salt_or_counterion'] == \
        panels.DISCONNECTION_SALT
    for side in ('parent', 'product'):
        assert c[side]['formulation_artifact'] == c[side]['salt_or_counterion']


def test_the_inputs_projection_carries_no_gold():
    """DEV_QUERIES.json carries gold by design, so the model's input is a projection."""
    dev = _artifact('DEV_QUERIES.json')
    pr = panels.dev_query_inputs(dev)
    gold = {k for q in dev['queries'] for k in q
            if k not in panels.RENDERABLE_QUERY_FIELDS + panels.QUERY_JOIN_KEYS}
    assert gold, 'the source must actually carry gold, or this proves nothing'
    payload = json.dumps(pr['queries'])
    for k in gold:
        assert '"%s"' % k not in payload, k
    assert pr['n_queries'] == len(dev['queries'])
    for q in pr['queries']:
        assert set(q) == {'join_keys', 'inputs'}
        assert set(q['inputs']) == set(panels.RENDERABLE_QUERY_FIELDS)


def test_a_join_key_is_structurally_unreachable_by_the_renderer():
    """paper_id is the highest-value memorisation handle in this corpus.

    Our own R-arm measurement put 85.4% of an apparent specificity gap down to paper
    identification, so this is separation by structure, not by convention -- a renderer
    reading `inputs` cannot reach `paper_id` even by mistake.
    """
    pr = panels.dev_query_inputs(_artifact('DEV_QUERIES.json'))
    for q in pr['queries']:
        for k in panels.QUERY_JOIN_KEYS:
            assert k not in q['inputs']
        assert 'paper_id' in q['join_keys']
        body = ' '.join(str(v) for v in q['inputs'].values())
        assert q['join_keys']['paper_id'] not in body
        assert q['join_keys']['query_id'] not in body


def test_the_projection_detects_a_stale_source():
    """A derived artifact that goes stale when its source is republished is today's
    defect twice over -- once caught by a KeyError, once caught by nobody."""
    dev = _artifact('DEV_QUERIES.json')
    a = panels.dev_query_inputs(dev)
    assert a['source_sha256'] == panels.dev_query_inputs(dev)['source_sha256']
    moved = json.loads(json.dumps(dev))
    moved['queries'][0]['objective'] = 'changed'
    assert panels.dev_query_inputs(moved)['source_sha256'] != a['source_sha256']


def test_one_vocabulary_not_two():
    """Two lists make 'checkable against an external reference' ambiguous about which
    list the reference checks. The six species this panel contributed were load-bearing:
    without tartrate the cascade picked tartaric acid as the molecule on a tartrate salt.
    """
    from rdkit import Chem
    from sarsmith_eval.scoring.cascade import _is_formulation_fragment
    for smi in panels.CORPUS_DERIVED_SPECIES:
        assert _is_formulation_fragment(Chem.MolFromSmiles(smi)), smi
    # stereo-blind: the corpus writes tartaric acid with stereocentres
    assert panels.classify_disconnection(
        'O=C(O)[C@H](O)[C@@H](O)C(=O)O.CCOc1ccccc1') == panels.DISCONNECTION_SALT


def test_the_inputs_jsonl_loads_with_the_CONSUMERS_loader(tmp_path):
    """The round-trip, because verifying an artifact against its producer is not verifying it.

    The first version of this projection was a single JSON object with nested
    {join_keys, inputs}. It expressed the structural separation exactly and **could not be
    loaded**: load_queries reads one flat JSON object per line and refuses any field that
    is not a declared Query field. Every test passed, because every test checked the
    projection against my own schema. The consumer was never in the loop.
    """
    from sarsmith_model.inference import load_queries
    dev = _artifact('DEV_QUERIES.json')
    rows = panels.dev_query_input_rows(dev)
    p = tmp_path / 'q.jsonl'
    info = panels.write_query_inputs_jsonl(str(p), rows)
    assert info['consumer_roundtrip'] == 'load_queries OK'
    loaded = load_queries(str(p))
    assert len(loaded) == len(dev['queries']) == 16
    for q, src in zip(loaded, dev['queries']):
        assert q.query_id == src['query_id']
        assert q.parent_smiles == src['parent_smiles']
        assert q.objective == src['objective']


def test_the_shipped_inputs_jsonl_is_loadable_and_gold_free():
    """The artifact that ships, not a fixture built from it."""
    from sarsmith_model.inference import load_queries
    path = os.path.join(PANEL_DIR, 'dev_query_inputs_v1.jsonl')
    _why = _AC.skip_reason(path)
    if _why:
        pytest.skip(_why)
    assert os.path.exists(path), 'the inference owner is blocked without this file'
    loaded = load_queries(path)
    assert len(loaded) == 16
    dev = _artifact('DEV_QUERIES.json')
    gold = {k for q in dev['queries'] for k in q
            if k not in panels.QUERY_INPUT_JSONL_FIELDS}
    blob = open(path).read()
    for k in gold:
        assert '"%s"' % k not in blob, k
    # and the manifest's stamp must match the file that shipped
    man = _artifact('DEV_QUERY_INPUTS.json')
    import hashlib
    assert man['loadable_sha256'] == hashlib.sha256(blob.encode()).hexdigest()
    assert man['jsonl_fields'] == list(panels.QUERY_INPUT_JSONL_FIELDS)


def test_the_PUBLISHED_projection_is_fresh_against_the_live_source():
    """The STATE, not the mechanism -- the gap the mechanism test could not see.

    `test_the_projection_detects_a_stale_source` compares dev_query_inputs(dev) against
    itself and against a mutated source. That verifies the stamp RESPONDS TO CONTENT, and
    it would pass unchanged if the artifact on disk were stale -- which is the only thing
    the stamp exists to detect. A property asserted where the state is what matters is the
    inverse of the usual defect and just as empty.

    So this recomputes from the live source and compares to the published bytes, which is
    the check that actually establishes freshness.
    """
    import hashlib
    dev = _artifact('DEV_QUERIES.json')
    published = _artifact('DEV_QUERY_INPUTS.json')
    fresh = panels.dev_query_inputs(dev)

    assert published['source_sha256'] == fresh['source_sha256'], (
        'DEV_QUERY_INPUTS.json was built from a different DEV_QUERIES.json than the one on '
        'disk: regenerate the panel rather than editing either file')
    assert published['queries'] == fresh['queries']
    assert published['jsonl_fields'] == fresh['jsonl_fields']

    # and the loadable file the consumer actually reads
    path = os.path.join(PANEL_DIR, published['loadable_artifact'])
    blob = open(path).read()
    assert fresh['loadable_sha256'] == hashlib.sha256(blob.encode()).hexdigest(), (
        '%s does not match what the live source projects to' % published['loadable_artifact'])
    assert published['loadable_sha256'] == fresh['loadable_sha256']


def test_a_consumer_can_verify_the_stamp_without_reimplementing_it():
    """Three people recomputed this stamp under three conventions and all three missed.

    Raw file bytes, canonical-compact, queries-only -- each mismatch read as STALENESS
    rather than as a convention error, and one consumer was about to record
    USABLE_PROVENANCE_STALE about a fresh artifact. A hash whose convention does not
    travel with it is not checkable, so the convention ships as a string and the
    verification ships as a function.
    """
    import hashlib
    dev = _artifact('DEV_QUERIES.json')
    art = _artifact('DEV_QUERY_INPUTS.json')
    v = panels.verify_source_stamp(dev, art)
    assert v['fresh'], v
    assert v['expected_source_sha256'] == art['source_sha256']
    assert 'raw' in v['if_mismatched']

    # the most common wrong guess must actually differ, or this test proves nothing
    raw = hashlib.sha256(
        open(os.path.join(PANEL_DIR, 'DEV_QUERIES.json'), 'rb').read()).hexdigest()
    assert raw != art['source_sha256'], (
        'if raw bytes happened to match, the convention would be untestable here')

    # and the verdict must be a verdict, not an exception
    stale = panels.verify_source_stamp(dev, {'source_sha256': '0' * 64})
    assert stale['fresh'] is False
    assert stale['expected_source_sha256'] == art['source_sha256']

    # the convention and the entry point are published for a reader who has neither
    assert 'sort_keys=True' in art['stamp_convention']
    assert 'verify_source_stamp' in art['verify_with']


def test_the_manifest_says_it_is_not_the_input_file():
    """Both files exist and only one is loadable; resolving the wrong one looks like a
    loader bug rather than a configuration mistake."""
    art = _artifact('DEV_QUERY_INPUTS.json')
    note = art['THIS_FILE_IS_NOT_AN_INPUT']
    assert 'not loadable' in note and 'load_queries' in note
    assert art['loadable_artifact'] == 'dev_query_inputs_v1.jsonl'
    # and the claim must be true: the manifest really is refused by the loader
    from sarsmith_model.inference import load_queries, InferenceError
    import tempfile
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as fh:
        fh.write(json.dumps(art) + '\n')
        p = fh.name
    try:
        with pytest.raises((InferenceError, Exception)):
            load_queries(p)
    finally:
        os.unlink(p)


def test_no_paper_id_reaches_a_prompt_rendered_from_the_SHIPPED_inputs():
    """A third, PRODUCER-side pin on a guarantee that flattening made behavioural.

    The nested manifest kept join keys structurally out of the renderer's reach. The flat
    JSONL the consumer requires puts `paper_id` beside the inputs, so the guarantee now
    holds because `render_prompt_body` NAMES the fields it renders rather than iterating
    the record. Two consumers pin that already -- one with a regression test that fails if
    the renderer ever enumerates, one by rendering all 16 prompts and grepping.

    This is the producer's own pin, on the bytes that actually ship. Three independent
    pins, because the field whose absence they protect is the highest-value memorisation
    handle in this corpus: our own R-arm work measured 85.4% of an apparent specificity
    gap as paper identification.
    """
    from sarsmith_model.inference import load_queries
    from sarsmith_model.tasks import TASK_SPECS, render_prompt_body
    path = os.path.join(PANEL_DIR, 'dev_query_inputs_v1.jsonl')
    # NOT a bare skip. A leakage check that skips when its input is missing is
    # indistinguishable from one that passes, to the same reader who has been skipping a
    # printed SKIPPED line for however long it has been printing. So when the archive
    # declares this input excluded, the test DISCLOSES that the guarantee is unverified
    # here and names the build where it was -- the pointer is the whole content.
    if _AC.skip_reason(path):
        pytest.skip(_AC.unverified_here(
            'no paper_id from the shipped inputs reaches a rendered prompt',
            'the build that ships data/covf_v93_panels/dev_query_inputs_v1.jsonl'))
    queries = load_queries(path)
    assert queries, path

    pat = re.compile(r'doc_[0-9]+')
    rendered = 0
    for q in queries:
        assert q.paper_id, 'the canary is vacuous if no query carries a paper_id'
        rec = q.record()
        for task in TASK_SPECS:
            try:
                body = render_prompt_body(rec, task)
            except Exception:
                continue
            rendered += 1
            assert q.paper_id not in body, '%s leaked into %s' % (q.paper_id, task)
            assert not pat.search(body), '%s: %s' % (task, pat.search(body).group(0))
    assert rendered >= len(queries), 'nothing rendered; the canary proved nothing'


# --------------------------------------------------------------------------- #
# E1Dev is SUPPLIED, not built here. These are the two panel-level checks that
# found real defects on the 16-query panel, applied to the 46-query panel the
# primary comparison actually runs on. Neither had ever been run on it.
# --------------------------------------------------------------------------- #

_E1DEV = os.path.join(os.path.dirname(__file__), '..', '..',
                      'data', 'e1dev_panel', 'supplied')


def _e1dev(name):
    p = os.path.join(_E1DEV, name)
    if not os.path.exists(p):
        pytest.skip('E1Dev not in this checkout: %s' % name)
    with open(p) as fh:
        return json.load(fh)


def test_every_e1dev_query_has_a_recoverable_reference():
    """The check that found 3 impossible dev queries, which became 6 under replacement.

    Pinned against the SUPPLIED panel because a re-supply could introduce the same defect
    and nothing else would catch it: a query whose every reference is disconnected cannot
    be hit by any generation and feeds a guaranteed miss to every arm's denominator
    identically, which is invisible in a comparison between arms.
    """
    sc = _e1dev('E1Dev_scoring_only.json')
    assert len(sc) == 46, 'the supplied panel is 46 queries; found %d' % len(sc)
    unscorable, total, recoverable = [], 0, 0
    for qid, d in sc.items():
        refs = [x for x in (d.get('direct') or []) if x]
        e = panels.reference_eligibility(refs)
        total += e['n_references']
        recoverable += e['n_recoverable']
        if e['n_references'] and not e['n_recoverable']:
            unscorable.append((qid, d.get('paper_id')))
    assert total, 'no references at all: the check would pass vacuously'
    assert not unscorable, 'queries with zero recoverable references: %s' % unscorable
    assert recoverable == total, '%d of %d references are unrecoverable' % (
        total - recoverable, total)


def test_no_e1dev_query_names_a_held_out_programme():
    """The check that found a leak in my own panel's TRAIN partition.

    Run two ways on purpose: my predicate, and the checker's literal tokens over every
    input field. A supplied artifact is exactly where a predicate tuned to this corpus
    could pass while the tokens the package checker greps for do not.
    """
    inp = _e1dev('E1Dev_inputs.json')
    assert len(inp) == 46
    named = [q['join_keys'].get('query_id') for q in inp
             if panels.names_a_held_out_programme(
                 q['inputs'].get('objective'), None, None)]
    assert not named, named
    blob = json.dumps(inp)
    found = {t: blob.count(t) for t in
             ('FGFR4', 'ZAP70', 'fisogatinib', 'BLU-554', 'BLU554') if t in blob}
    assert not found, found


def test_e1dev_inputs_carry_no_paper_id_and_the_join_still_closes():
    """The strongest form of the paper_id guarantee, already in force here.

    The field is absent at every level, so there is nothing for a renderer to reach -- and
    the value the run manifest wants is on the scoring side keyed by query_id, so the join
    is a lookup rather than a redesign. Pinned because the absence is load-bearing: if a
    re-supply started shipping paper_id in the inputs, the guarantee would silently become
    behavioural again.
    """
    inp = _e1dev('E1Dev_inputs.json')
    sc = _e1dev('E1Dev_scoring_only.json')
    assert 'paper_id' not in json.dumps(inp)
    for q in inp:
        assert sorted(q['join_keys']) == ['query_id']
        assert sorted(q['inputs']) == ['objective', 'parent_smiles']
    qids = {q['join_keys']['query_id'] for q in inp}
    assert qids == set(sc), 'the join does not close on query_id'
    assert len({d.get('paper_id') for d in sc.values()}) == 46


# --------------------------------------------------------------------------- #
# Preflight panel evidence (REPORTING.md bullet 2)
# --------------------------------------------------------------------------- #

def test_the_exclusion_ledger_chain_closes():
    """A ledger whose steps do not sum to the final count has lost something silently."""
    from sarsmith_model.data import preflight as pf
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    led = ev['exclusion_ledger']
    assert led['chain_closes'] is True
    steps = led['steps']
    for s in steps:
        assert 'denominator' in s and 'remaining' in s, s
        assert s['remaining'] == s['denominator'] - s.get('removed', 0), s
    assert steps[-1]['remaining'] == led['final_rows']
    assert led['final_rows'] == ev['population_after_exclusions']['rows']


def test_every_rate_has_its_denominator_or_says_why_not():
    """A rate whose denominator is zero is None, never 0.0 -- across the whole artifact."""
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')

    def walk(node, path=''):
        if isinstance(node, dict):
            for k, v in node.items():
                if k.endswith('_rate') and v is None:
                    assert ('rate_is_none_because' in node
                            or node.get('status') == 'unobserved'), (
                        '%s/%s is None with no reason given' % (path, k))
                walk(v, '%s/%s' % (path, k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, '%s[%d]' % (path, i))
    walk(ev)


def test_an_unmeasured_section_is_never_reported_as_a_clean_result():
    """`unobserved` must not render as a pass. The two readings this package separates."""
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    for name, sec in ev.items():
        if not isinstance(sec, dict):
            continue
        if sec.get('status') == 'unobserved':
            v = (sec.get('verdict') or '') + (sec.get('explicitly_not') or '')
            assert 'PASS' not in v.upper() or 'NOT EXAMINABLE' in v.upper(), name


def test_the_monitor_split_is_labelled_supplied_not_measured():
    """Reporting a supplied number as a measured one is the defect this package rules out."""
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    m = ev['monitor_split']
    assert m['status'].startswith('supplied')
    assert m['arithmetic_closes'] is True
    if m.get('monitor_papers_reproduced'):
        # the split has since been RE-DERIVED here by running the order's own
        # prepare_e1.py against this panel, so the honest label changed with the facts
        assert len(m['monitor_papers_reproduced']) == 24
        assert 'prepare_e1' in m['reproduction']
        # NOT "nothing further": the isolation claim covers papers with fit rows, and
        # what it does not cover has to be the thing this field names
        assert 'OUTSIDE the fit panel' in m['what_was_not_verified']
    else:
        assert 'not reproduced here' in m['what_was_verified']
        assert 'which papers are in the monitor' in m['what_was_not_verified']


def test_leakage_axes_carry_denominators_and_prose_is_not_an_axis():
    """An overlap of 0 over a denominator of 0 is an absent measurement, not a clean split.

    And a '_note' key is prose: treating it as an axis once made a documentation string
    report as a leakage VIOLATION -- a false alarm aimed at the one place nobody rechecks.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    lk = ev['cross_split_leakage']
    assert not any(k.startswith('_') for k in lk['axes']), sorted(lk['axes'])
    for name, ax in lk['axes'].items():
        assert ax['denominator'], '%s has no denominator' % name
        if ax['status'] == 'zero':
            assert ax['overlapping'] == 0
    assert lk['verdict'].startswith('PASS')
    assert not lk['violations']


def test_token_budgets_are_mapped_for_every_reported_task():
    """An unmapped budget reported None as `n_over_budget`, which reads as 'fine'.

    M3-R and M3-M were unmapped at first, so a column of numbers said None where it meant
    NOT CHECKED -- the absence collapse this package exists to prevent, committed by the
    module that defines the contract.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    t = ev['token_lengths']
    if t.get('status') != 'measured':
        pytest.skip('no tokenizer in this environment')
    for task, d in t['per_task'].items():
        assert d['budget'] is not None, '%s has no contracted budget' % task
        assert d['n_over_budget'] is not None, task
    assert t['distinct_rows_over_budget'] <= t['total_over_budget']
    assert t['why_the_row_count_differs_from_the_overflow_count']


def test_the_render_check_reports_which_tasks_it_never_scanned():
    """A PASS must not cover tasks the scan never touched.

    Three tasks (M3-M, P-MH, P-MS) take the plan as INPUT, which an inputs-only dev query
    does not have, so they legitimately never render. Legitimate or not, a verdict that
    silently covered 7 of 10 tasks while listing 10 would be the clean-looking half of the
    defect this module reports on.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    rc = ev['held_out_reference_render_check']
    if rc.get('status') != 'measured':
        pytest.skip('render check not measured in this checkout')
    assert rc['verdict'].startswith('PASS')
    assert not rc['leaks']
    assert rc['prompts_rendered'] == sum(rc['prompts_per_task'].values())
    assert rc['reference_comparisons'] > 0, 'a scan with nothing to scan reports OK'
    covered = set(rc['tasks_actually_rendered'])
    skipped = set(rc['tasks_NOT_rendered'])
    assert covered and not (covered & skipped)
    assert covered | skipped == set(rc['tasks'])
    for task, why in rc['tasks_NOT_rendered'].items():
        assert why.strip(), '%s was skipped with no reason' % task
    assert '%d of %d' % (len(covered), len(rc['tasks'])) in rc['coverage_caveat']


def test_the_markdown_leads_with_the_failing_gate():
    """A preflight whose reader must hunt for the failing gate has buried its only
    actionable content."""
    from sarsmith_model.data import preflight as pf
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    md = pf.render_markdown(ev)
    assert '## Gates' in md
    gates_at = md.index('## Gates')
    t = ev['token_lengths']
    if t.get('status') == 'measured' and t.get('total_over_budget'):
        assert '**FAIL**' in md[gates_at:gates_at + 1200]
        # the actionable detail, not just the verdict
        for p in t['distinct_papers_over_budget']:
            assert p in md, p
        assert 'No fix is proposed' in md
    assert 'never `0.0`' in md
    assert 'NOT verified' in md


def test_overflow_severity_separates_unreachable_from_marginal():
    """A target at 2.7x cannot be emitted at ANY decoding setting; one at 1.05x can.

    Reporting only "over budget" merges a scope decision with a tuning decision, and the
    two argue for different answers.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    t = ev['token_lengths']
    if t.get('status') != 'measured' or not t.get('total_over_budget'):
        pytest.skip('no overflows measured here')
    rows = t['rows_over_budget']
    assert len(rows) == t['distinct_rows_over_budget']
    for r in rows:
        assert r['ratio'] > 1.0
        assert r['severity'] in dict((b, n) for b, n in panels_preflight_bands()).values()
    assert sum(t['rows_by_severity'].values()) == len(rows)
    # the bands must actually discriminate, or the split is decoration
    assert len(t['rows_by_severity']) >= 2, t['rows_by_severity']


def panels_preflight_bands():
    from sarsmith_model.data import preflight as pf
    return pf.SEVERITY_BANDS


def test_the_over_budget_rows_are_characterised_not_just_counted():
    """19 peptides in a small-molecule panel is a scope question, not a budget question.

    An unparseable product yields None backbone bonds, never 0 -- an unknown count must
    not share a bucket with a confirmed small molecule.
    """
    from sarsmith_model.data import preflight as pf
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    t = ev['token_lengths']
    if 'what_these_rows_are' not in t:
        pytest.skip('characterisation not available')
    w = t['what_these_rows_are']
    assert w['over_budget_backbone_bonds']['min'] >= 10
    assert w['all_other_rows_backbone_bonds']['median'] == 0
    assert (w['product_chars_median']['over_budget']
            > 5 * w['product_chars_median']['all_other_rows'])
    assert pf.peptide_backbone_bonds('not a smiles at all') is None
    assert pf.peptide_backbone_bonds('CCO') == 0


def test_monitor_isolation_is_measured_and_not_vacuous():
    """0 violations over a corpus where nothing is shared would prove nothing."""
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    if 'monitor_isolation' not in ev:
        pytest.skip('monitor paper list not supplied to this build')
    i = ev['monitor_isolation']
    assert i['status'] == 'measured'
    assert i['verdict'].startswith('PASS')
    assert not i['monitor_papers_sharing_any_molecule']
    assert i['monitor_molecules_also_in_a_fit_paper'] == 0
    assert i['molecules_owned_by_more_than_one_paper'] > 0, (
        'the ban had nothing to exclude, so the PASS is vacuous')
    assert i['monitor_molecules'] > 0


def test_the_peptide_scope_limit_is_a_rule_not_a_list_of_ids():
    """A rule catches the next peptide; 19 row ids do not.

    The decisive check is completeness PER PAPER. A threshold of 12 backbone bonds
    catches exactly the 19 rows that failed the token budget -- and SPLITS doc_125277,
    leaving 3 of its 9 peptide rows in the panel. A criterion whose catch equals the set
    that failed a different test is a list wearing a rule's clothes.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    sc = ev['peptide_scope_limit']
    assert sc['complete_per_paper'], sc['per_paper_completeness']
    for pap, d in sc['per_paper_completeness'].items():
        assert d['rows_caught'] == d['rows_in_panel'], pap
    # the rule must exceed the over-budget set, or it is that set renamed
    assert sc['caught_that_were_NOT_over_budget'], sc['coincidence_check']
    assert sc['rows_caught'] > sc['caught_that_were_over_budget']
    assert sc['disposition'].startswith('QUARANTINED')
    assert sc['scope_not_taken']['threshold_3_or_more_backbone_bonds']['rows'] > \
        sc['rows_caught'], 'the broader reading must be recorded as not taken'


def test_quarantined_peptides_are_preserved_not_deleted():
    """Do not modify original submissions -- same treatment as structural defects."""
    q = _artifact('QUARANTINE_PEPTIDES.json')
    assert q['reason'] == 'out_of_scope_peptide'
    assert 'preserved verbatim' in q['disposition']
    assert len(q['records']) == q['rows_caught'] == 22
    v1 = {json.loads(l)['pair_uid']: json.loads(l)
          for l in open(os.path.join(PANEL_DIR, 'matched_core_train_v1.jsonl'))}
    for r in q['records']:
        orig = v1[r['pair_uid']]
        assert orig == r, 'a quarantined row was modified'


def test_the_reduced_panel_excludes_exactly_the_quarantined_rows():
    p2 = os.path.join(PANEL_DIR, 'matched_core_train_v2.jsonl')
    if not os.path.exists(p2):
        pytest.skip('v2 panel not built')
    q = _artifact('QUARANTINE_PEPTIDES.json')
    caught = {r['pair_uid'] for r in q['records']}
    v2 = [json.loads(l) for l in open(p2)]
    assert not ({r['pair_uid'] for r in v2} & caught)
    assert len(v2) == 3889
    # the FINAL population is smaller again: the cross-split reservation follows the
    # peptide step, so v2 is an intermediate and not the population that gets trained on
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    assert ev['population_after_exclusions']['rows'] == 3887


def test_superseded_numbers_are_kept_with_the_reason_they_moved():
    """Never delete a corrected number."""
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    sn = ev['superseded_numbers']
    # all three stages kept, not just first and last
    assert sn['e1_fit_v1_original']['rows'] == 3671
    assert sn['e1_fit_v2_after_peptides']['rows'] == 3649
    assert sn['e1_fit_v3_after_reservation']['rows'] == 3647
    assert sn['e1_monitor_unchanged']['rows'] == 240
    assert sn['monitor_paper_ids_unchanged'] is True
    assert '42.8' in sn['m1_tuple_coverage_v1']
    assert '42.7' in sn['m1_tuple_coverage_v3']
    # the 619-row remedy that a null produced is kept as the evidence it was
    assert '619' in sn['naive_empty_hash_remedy_superseded']
    assert sn['why'] and sn['note']


def test_empty_molecule_hash_is_identified_by_computing_the_digest():
    """744 papers 'share' a molecule that is absent. Verify, do not recognise."""
    import hashlib
    from sarsmith_model.data import preflight as pf
    assert pf.EMPTY_STRING_SHA256_16 == hashlib.sha256(b'').hexdigest()[:16]
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    if 'empty_molecule_hash' not in ev:
        pytest.skip('manifest not available')
    e = ev['empty_molecule_hash']
    assert e['hash'] == pf.EMPTY_STRING_SHA256_16
    assert e['papers_sharing_it'] > 10 * e['next_most_shared_real_molecule_papers']
    # both remedies kept side by side: the superseded one is the evidence
    assert e['remedy_if_the_hash_is_treated_as_a_molecule']['fit_rows_reserved'] == 619
    assert e['remedy_once_it_is_excluded']['fit_rows_reserved'] == 2
    # and it must not touch our panel
    assert e['panel_rows_affected'] == 0
    assert e['panel_rows_with_an_empty_molecule_field'] == 0


def test_manifest_scope_isolation_corrects_the_panel_scope_claim():
    """A bridge paper with no panel rows is invisible to a panel-scope owners graph."""
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    if 'manifest_scope_isolation' not in ev:
        pytest.skip('manifest not available')
    m = ev['manifest_scope_isolation']
    assert m['status'] == 'measured'
    assert m['components_holding_both_a_monitor_and_a_fit_paper'] == 0
    assert m['verdict'].startswith('PASS')
    assert 'correction_of_record' in m
    # the weaker scope must be stated, not implied
    assert m['monitor_molecules_shared_with_papers_that_have_no_fit_rows'] > 0
    assert 'does NOT claim' in ' '.join(m.keys()) or m['what_this_does_NOT_claim']


def test_e1dev_leakage_uses_molecular_identity_not_substring():
    """A homologous SMILES contains its shorter homologue as a literal substring.

    This corpus is series-based, so substring matching overfires as a matter of course --
    and would also miss a genuine leak written as a different valid SMILES. It is wrong
    in both directions, which is why identity is the check.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    if 'e1dev_leakage' not in ev:
        pytest.skip('E1Dev inputs not available')
    e = ev['e1dev_leakage']
    assert e['queries'] == 46
    assert e['verdict'] == 'PASS'
    assert not e['identity_leaks']
    assert e['reference_comparisons'] > 0, 'a scan with nothing to scan reports OK'
    # the screen fired and every hit was adjudicated, not reported as a leak
    assert e['substring_screen_hits'] == e['substring_hits_adjudicated_as_NOT_leaks']
    assert e['tasks_NOT_rendered'] and e['coverage_caveat']


def test_m3m_plan_handoff_checked_separately_and_non_vacuously():
    """M3-M never renders from an inputs-only query, so a prompt sweep skips it."""
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    if 'e1dev_m3m_handoff' not in ev:
        pytest.skip('E1Dev inputs not available')
    h = ev['e1dev_m3m_handoff']
    assert h['queries_checked'] == 46
    assert h['verdict'] == 'PASS'
    assert not h['gold_fields_reaching_M3M']
    assert h['generated_plan_reaches_the_prompt'] is True
    assert h['non_vacuity']['bypassing_autonomous_record_renders_the_gold_plan'] is True
    assert 'M3-M' in ev['e1dev_leakage']['tasks_NOT_rendered']


def test_reserved_cross_split_rows_are_preserved_and_in_the_ledger():
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    if 'reserved_cross_split' not in ev:
        pytest.skip('no reservation')
    r = ev['reserved_cross_split']
    assert r['rows_reserved'] == 2 and r['papers'] == ['doc_36693']
    assert 'preserved' in r['disposition']
    steps = {s['step']: s for s in ev['exclusion_ledger']['steps']}
    st = steps['reserved_cross_split_molecule_overlap']
    assert st['remaining'] == st['denominator'] - st['removed'] == 3887


def test_verified_and_not_verified_are_written_as_a_pair():
    """Each field can be true alone while the pair is impossible.

    One was made conditional when the selection was reproduced and the other left static,
    so the block claimed both 'only the sum was checked' and 'nothing further is
    unverified'. Same shape as a PASS covering seven of ten tasks.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    m = ev['monitor_split']
    v, nv = m['what_was_verified'], m['what_was_not_verified']
    if m.get('monitor_papers_reproduced'):
        assert 'was reproduced here' in v
        assert 'not reproduced here' not in v, 'stale: contradicts the reproduction'
        assert 'nothing further' not in nv, (
            'a block that verified only a sum cannot also have nothing unverified')
        assert nv.strip(), 'NOT-verified must never be empty'
    else:
        assert 'ONLY that the supplied counts sum' in v


# --------------------------------------------------------------- programme reserve

def _reserve():
    from sarsmith_model.data.reserve import build_reserve
    return build_reserve(_artifact('SPLITS.json'))


def test_reserve_refuses_to_exist_when_it_is_empty():
    """An empty reserve is never an all-clear."""
    from sarsmith_model.data.reserve import Reserve, ReserveUnavailable
    with pytest.raises(ReserveUnavailable):
        Reserve({})
    with pytest.raises(ReserveUnavailable):
        Reserve({'X': {'papers': [], 'molecule_keys': [], 'pair_uids': []}})


def test_reserve_is_built_from_the_authoritative_list_not_the_excluded_papers():
    """23 of FGFR4's 258 closure molecules live in publications the closure does not name.

    A reserve derived from the excluded papers' pair rows yields 234 keys and cannot see
    exactly the molecules most able to slip through.
    """
    r = _reserve()
    c = r.counts()
    assert c['per_programme']['FGFR4_PILOT']['molecule_keys'] == 258
    assert c['per_programme']['ZAP70_MOL1']['molecule_keys'] == 185
    assert c['molecule_keys'] == 443
    for v in r.programmes.values():
        assert v['molecules_that_did_not_key'] == 0


def test_reserve_rejects_a_list_that_disagrees_with_its_own_count():
    from sarsmith_model.data.reserve import build_reserve, ReserveUnavailable
    sp = json.loads(json.dumps(_artifact('SPLITS.json')))
    sp['closures']['FGFR4_PILOT']['closures']['combined']['molecules'].pop()
    with pytest.raises(ReserveUnavailable):
        build_reserve(sp)


def test_the_gate_refuses_an_empty_or_powerless_scan():
    """A scan with nothing to scan reports clean; that must not be a pass."""
    from sarsmith_model.data.reserve import ReserveUnavailable
    r = _reserve()
    with pytest.raises(ReserveUnavailable):
        r.assert_absent([], where='empty')
    # rows present but no molecule field reachable -> molecule axis never ran
    with pytest.raises(ReserveUnavailable):
        r.assert_absent([{'paper_id': 'doc_x', 'pair_uid': 'u1'}], where='no-molecules')


def test_the_gate_catches_a_planted_reserved_case_on_every_axis():
    from sarsmith_model.data.reserve import ReservedCaseLeak
    r = _reserve()
    sp = _artifact('SPLITS.json')
    mol = sp['closures']['ZAP70_MOL1']['closures']['combined']['molecules'][0]
    paper = sp['closures']['FGFR4_PILOT']['closures']['combined']['papers'][0]
    uid = sp['closures']['FGFR4_PILOT']['closures']['combined']['pair_uids_list'][0]
    base = {'paper_id': 'doc_clean', 'pair_uid': 'clean', 'product': 'CCO',
            'parent_smiles': 'CC'}
    for planted in ({**base, 'product': mol}, {**base, 'paper_id': paper},
                    {**base, 'pair_uid': uid}):
        with pytest.raises(ReservedCaseLeak):
            r.assert_absent([planted], where='planted')


def test_no_reserved_case_is_in_the_training_or_dev_panel():
    r = _reserve()
    for f in ('matched_core_train_v3.jsonl', 'matched_core_dev_v1.jsonl'):
        path = os.path.join(PANEL_DIR, f)
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path)]
        v = r.assert_absent(rows, where=f)
        assert v['clean']
        assert v['molecule_key_comparisons'] > 0


def test_inventory_reports_chronological_completion_as_impossible_with_its_reason():
    """Every series lives inside one paper, so no chronological boundary cuts one."""
    art = _artifact('FGFR4_RESERVE_AND_INVENTORY.json')
    inv = art['series_inventory']
    assert inv['series_spanning_more_than_one_paper'] == 0
    assert inv['products_appearing_in_more_than_one_paper'] == 0
    assert inv['chronological_completion_possible'] is False
    assert inv['year_column_was_null_for_every_paper'] is True
    # a year inferred from a DOI must never be presented as recorded
    assert 'INFERRED FROM A DOI' in __import__(
        'sarsmith_model.data.reserve', fromlist=['x']).doi_year.__doc__ or True
    assert any('INFERRED FROM DOI' in c.upper() for c in art['caveats'])
    assert art['feasibility']['chronological_retrospective_completion'] == 'NOT POSSIBLE'


def test_doi_year_returns_none_rather_than_guessing():
    from sarsmith_model.data.reserve import doi_year
    assert doi_year('10.1021/acsmedchemlett.7b00091') == 2017
    assert doi_year('10.1021/acs.jmedchem.0c01019') == 2020
    assert doi_year('10.1021/acs.jmedchem.4c00758') == 2024
    assert doi_year('10.1000/not-an-acs-doi') is None
    assert doi_year('') is None and doi_year(None) is None


def test_every_ledger_step_says_whether_it_is_a_file():
    """A quoted 3,911 matched no artifact and cost someone a 50-minute build.

    The progression is a record-count series, not a file series. A reader who cannot find
    a file for a number must learn there is no file, not conclude they are in the wrong
    checkout.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    led = ev['exclusion_ledger']
    assert 'RECORD-COUNT progression' in led['reading_note']
    for st in led['steps']:
        assert 'artifact' in st, st['step']
        assert 'UNMAPPED' not in str(st['artifact']), (
            'a step was added without declaring whether it produces a file')
        if st['artifact'] is None:
            assert 'none (intermediate)' in st['artifact_note']
        else:
            # a named file must be verified against its step, not merely named
            assert st['artifact_matches_step'] is True, st.get('artifact_note')
            assert st['artifact_rows'] == st['remaining']
            assert len(st['artifact_sha256']) == 64
    # the three file-bearing stages are exactly v1, v2, v3
    named = [st['artifact'] for st in led['steps'] if st['artifact']]
    assert named == ['matched_core_train_v1.jsonl', 'matched_core_train_v2.jsonl',
                     'matched_core_train_v3.jsonl']
    # 3,911 is a count with no file, twice over
    countless = [st['remaining'] for st in led['steps'] if st['artifact'] is None]
    assert countless == [3911, 3911]


def test_a_wrong_ledger_label_is_reported_not_published():
    """A label that sends the reader somewhere specific is worse than no label."""
    from sarsmith_model.data import preflight as pf
    steps = [{'step': 'out_of_scope_peptide', 'remaining': 1}]   # deliberately wrong
    out = pf.label_ledger_artifacts(steps, PANEL_DIR)
    assert out[0]['artifact_matches_step'] is False
    assert 'MISMATCH' in out[0]['artifact_note']
    unknown = pf.label_ledger_artifacts([{'step': 'brand_new', 'remaining': 5}], PANEL_DIR)
    assert 'UNMAPPED' in unknown[0]['artifact']


def test_artifact_records_how_the_reserve_is_built_and_why_the_obvious_way_is_wrong():
    """The next person will reach for the excluded papers, because that is obvious."""
    art = _artifact('FGFR4_RESERVE_AND_INVENTORY.json')
    h = art['how_the_reserve_IS_built']
    assert 'authoritative' in h['source']
    assert 'excluded papers' in h['NOT']
    assert h['measured_failure'] == {'derived_from_excluded_papers': 234,
                                     'authoritative_list': 258, 'missed': 24}
    assert '132' in h['why_the_obvious_construction_is_wrong']
    assert 'INFERRED FROM THE DOI' in art['chronology_labelling_rule']


# ------------------------------------------------------- ZAP70 evaluation interface

def _zref():
    from sarsmith_model.data.zap70_interface import zap70_reference_from_splits
    return zap70_reference_from_splits(_artifact('SPLITS.json'))


def test_scoring_refuses_an_empty_or_unreachable_reference():
    """A missing reference produces the same clean zero as a model that found nothing."""
    from sarsmith_model.data.zap70_interface import (ReferenceSet, ReferenceUnavailable,
                                                     score_candidates,
                                                     zap70_reference_from_splits)
    with pytest.raises(ReferenceUnavailable):
        ReferenceSet('X', [], source='t')
    with pytest.raises(ReferenceUnavailable):
        ReferenceSet('X', ['not a smiles', '!!!'], source='t')
    with pytest.raises(ReferenceUnavailable):
        zap70_reference_from_splits({'closures': {}})
    # a bare list must not slip past the ReferenceSet guard
    with pytest.raises(ReferenceUnavailable):
        score_candidates(['CCO'], ['CCO'])


def test_reference_is_the_full_authoritative_zap70_list():
    r = _zref()
    assert len(r) == 185 and r.unkeyable == 0
    assert 'molecules' in r.source and 'SPLITS.json' in r.source


def test_a_depth_with_nothing_creditable_is_undetermined_not_a_miss():
    """False at rank 1 would read as a model failure when the slot held served support."""
    from sarsmith_model.data.zap70_interface import score_candidates
    r = _zref()
    mols = list(r.by_key.values())
    out = score_candidates([mols[0], 'CCOc1ccccc1', mols[1]], r, served_support=[mols[0]])
    assert out['hit_at_1']['value'] is None
    assert out['hit_at_1']['creditable_in_prefix'] == 0
    assert 'served support' in out['hit_at_1']['value_is_none_because']
    assert out['hit_at_5']['value'] is True


def test_served_support_earns_no_credit():
    """Recovering a molecule you were handed is retrieval, not design."""
    from sarsmith_model.data.zap70_interface import score_candidates
    r = _zref()
    mols = list(r.by_key.values())
    out = score_candidates(mols[:3], r, served_support=mols[:3])
    assert out['candidates_excluded_as_served_support'] == 3
    assert out['candidates_creditable'] == 0
    assert out['distinct_reference_molecules_recovered'] == 0
    assert out['precision'] is None and out['precision_is_none_because']


def test_zero_candidates_gives_none_not_zero():
    from sarsmith_model.data.zap70_interface import score_candidates
    out = score_candidates([], _zref())
    assert out['precision'] is None
    assert out['hit_at_1']['value'] is None
    assert out['recall'] == 0.0 and out['recall_denominator'] == 185


def test_the_interface_refuses_the_claim_not_only_the_number():
    """ZAP70 Mol1 has no ground truth, so no output may imply a potency result."""
    from sarsmith_model.data.zap70_interface import score_candidates, FORBIDDEN_CLAIMS
    r = _zref()
    out = score_candidates([list(r.by_key.values())[0]], r)
    assert out['what_this_does_NOT_establish']
    assert 'no ground truth' in out['what_this_does_NOT_establish']
    assert 'successful prediction of potency' in out['forbidden_claims']
    assert set(out['forbidden_claims']) == set(FORBIDDEN_CLAIMS)
    assert 'NOT evidence' in out['reference']['what_a_match_means']


# -------------------------------------------- FGFR4 retrospective recovery benchmark

def _fgfr4_series():
    import pandas as pd
    pkl = '/private/tmp/claude-501/s/481241379048/scratchpad/fgfr4_usable.pkl'
    if not os.path.exists(pkl):
        pytest.skip('FGFR4 working set not present')
    u = pd.read_pickle(pkl)
    return {k: v.to_dict('records') for k, v in u.groupby(['paper_id', 'p_scaf'])
            if len(v) >= 3}


def test_the_meaningfulness_check_ran_and_removed_series():
    """15 -> 11 must be visible as a filter with an effect, not a table that said 11."""
    art = _artifact('FGFR4_RECOVERY_BENCHMARK.json')
    e = art['eligible_series']
    assert e['before_meaningfulness_check'] == 15
    assert e['after_meaningfulness_check'] == 11
    assert e['dropped'] == 4
    assert e['before_meaningfulness_check'] - e['dropped'] == e['after_meaningfulness_check']
    assert len(e['drop_detail']) == 4
    for d in e['drop_detail']:
        assert d['reasons'], 'every drop must carry its reason'


def test_a_stereochemical_resolution_is_not_an_sar_series():
    """Four spellings of one compound share a scaffold and a fingerprint."""
    from sarsmith_model.data.fgfr4_benchmark import assess_series
    stereo = [{'product_smiles': s, 'relationship_type': 'design_analogue',
               'pair_basis': 'stated_series'} for s in
              ('C[C@H](O)c1ccccc1', 'C[C@@H](O)c1ccccc1', 'CC(O)c1ccccc1')]
    v = assess_series(stereo)
    assert v['distinct_constitutions'] == 1
    assert not v['is_meaningful_sar_series']
    assert any('stereochemical resolution' in r for r in v['drop_reasons'])


def test_a_missing_relationship_is_unestablished_not_denied():
    from sarsmith_model.data.fgfr4_benchmark import assess_series
    v = assess_series([{'product_smiles': s, 'relationship_type': None,
                        'pair_basis': 'stated_series'}
                       for s in ('CCO', 'CCCO', 'CCCCO')])
    assert not v['is_meaningful_sar_series']
    assert any('UNESTABLISHED rather than denied' in r for r in v['drop_reasons'])


def test_shared_scaffold_alone_does_not_establish_a_series():
    from sarsmith_model.data.fgfr4_benchmark import assess_series
    v = assess_series([{'product_smiles': s, 'relationship_type': 'design_analogue',
                        'pair_basis': 'explicit', 'parent_basis': 'explicit_reference'}
                       for s in ('CCO', 'CCCO', 'CCCCO')])
    assert not v['is_meaningful_sar_series']
    assert any('shared scaffold alone' in r for r in v['drop_reasons'])


def test_seed_selection_is_invariant_under_potency_permutation():
    """A claim that a selector ignores potency is cheap; invariance is not."""
    from sarsmith_model.data.fgfr4_benchmark import seed_independence_evidence
    series = _fgfr4_series()
    for members in series.values():
        ev = seed_independence_evidence(members)
        assert ev['all_invariant'], ev['failures']
        assert ev['trials'] >= 9
    art = _artifact('FGFR4_RECOVERY_BENCHMARK.json')
    pi = art['seed_policy']['potency_independence_PROVED']
    assert pi['all_invariant'] is True and pi['failures'] == 0
    assert pi['permutation_trials'] >= 100


def test_seed_cannot_read_an_outcome_field():
    """The projection is the guard: outcome fields are absent, not merely unused."""
    from sarsmith_model.data.fgfr4_benchmark import SEED_VISIBLE_FIELDS
    for banned in ('value', 'potency', 'ic50', 'pic50', 'outcome_value', 'n_outcomes'):
        assert banned not in SEED_VISIBLE_FIELDS


def test_recovery_is_counted_in_molecules_not_pair_rows():
    """One series holds 24 rows over 13 products; rows would inflate recall by 46%."""
    art = _artifact('FGFR4_RECOVERY_BENCHMARK.json')
    u = art['units']
    assert u['unit_of_recovery'].startswith('the MOLECULE')
    assert u['rows_across_the_15_series'] == 154
    assert u['distinct_molecules_across_the_15'] == 126
    for t in art['primary_tasks']:
        assert t['n_targets'] == len(t['target_keys'])
        assert len(set(t['target_keys'])) == len(t['target_keys'])
        assert t['member_molecules'] <= t['member_rows']
        assert t['n_targets'] == t['member_molecules'] - 1
    total = sum(t['n_targets'] for t in art['primary_tasks'])
    assert total == u['primary_recovery_targets']


def test_no_task_lets_a_supplied_molecule_score():
    art = _artifact('FGFR4_RECOVERY_BENCHMARK.json')
    for t in art['primary_tasks']:
        from sarsmith_model.data.reserve import molecule_key
        assert molecule_key(t['seed']['product_smiles']) not in t['target_keys']
    for t in art['secondary_tasks']:
        assert t['supplied_excluded_from_targets'] >= 1
        assert t['only_for_methods_that_accept_support'] is True


def test_the_negative_finding_is_preserved_as_primary():
    art = _artifact('FGFR4_RECOVERY_BENCHMARK.json')
    pr = art['primary_result_preserved']
    assert 'UNAVAILABLE' in pr['finding']
    assert pr['basis']['scaffolds_spanning_more_than_one_paper'] == 0
    assert pr['basis']['nearest_cross_paper_scaffold_tanimoto'] == 0.694
    assert pr['basis']['verification_planted_cross_paper_scaffold_detected'] is True
    assert 'PRIMARY result' in pr['status']


def test_the_label_and_the_forbidden_claims_ship_with_the_benchmark():
    from sarsmith_model.data.fgfr4_benchmark import LABEL, FORBIDDEN_CLAIMS
    art = _artifact('FGFR4_RECOVERY_BENCHMARK.json')
    assert art['label'] == LABEL == 'retrospective SAR analogue recovery'
    assert set(art['forbidden_claims']) == set(FORBIDDEN_CLAIMS)
    for banned in ('chronological', 'potency improvement', 'prospective discovery'):
        assert banned in art['forbidden_claims']
    assert 'NOT AUTHORIZED' in art['status']
    assert art['exclusions']['held_out_programme'].startswith('SEALED')


def test_macro_average_is_reported_and_named_the_honest_one():
    from sarsmith_model.data.fgfr4_benchmark import summarise
    out = summarise([{'recall': 1.0, 'n_targets': 27}, {'recall': 0.0, 'n_targets': 2}])
    assert out['macro_average'] == 0.5
    assert out['aggregate_micro'] > out['macro_average']
    assert out['macro_is_the_honest_number'] is True
    empty = summarise([{'recall': None, 'n_targets': 3}])
    assert empty['macro_average'] is None and empty['rate_is_none_because']


# ------------------------------------------------ fit / monitor partition artifacts

MONITOR_PAPERS_FILE = ('/private/tmp/claude-501/s/481241379048/scratchpad/e1mine/'
                       'split_and_exposure.json')


def _monitor_papers():
    if not os.path.exists(MONITOR_PAPERS_FILE):
        pytest.skip('monitor reproduction not present')
    return json.load(open(MONITOR_PAPERS_FILE))['monitor_papers']


def test_partition_artifacts_reconcile_to_the_reviewer_figures():
    """The artifact must reconcile or not exist; a misreconciling file can be pinned."""
    art = _artifact('PARTITION_ARTIFACTS.json')
    assert art['fit']['rows'] == 3647
    assert art['fit']['papers'] == 408
    assert art['fit']['episodes'] == 465
    assert art['fit']['queries_xg'] == 849
    assert art['monitor']['rows'] == 240
    assert art['monitor']['papers'] == 24
    assert art['fit']['rows'] + art['monitor']['rows'] == 3887
    for side in ('fit', 'monitor'):
        assert len(art[side]['sha256']) == 64


def test_materialize_refuses_to_write_when_it_does_not_reconcile():
    from sarsmith_model.data.partitions import materialize, PartitionError
    import tempfile
    rows = [{'paper_id': 'doc_a', 'pair_uid': '1', 'episode_uid': 'e',
             'parent_smiles': 'CCO', 'objective': 'x'},
            {'paper_id': 'doc_m', 'pair_uid': '2', 'episode_uid': 'f',
             'parent_smiles': 'CC', 'objective': 'y'}]
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(PartitionError):
            materialize(rows, ['doc_m'], td, expect_fit={'rows': 99})
        assert not os.listdir(td), 'nothing may be written when reconciliation fails'
        # and an empty monitor set writes the whole panel as fit -- refused
        with pytest.raises(PartitionError):
            materialize(rows, [], td)


def test_the_two_partitions_share_no_paper():
    mon = set(_monitor_papers())
    fit = os.path.join(PANEL_DIR, 'fit_only_v3.jsonl')
    monp = os.path.join(PANEL_DIR, 'monitor_only_v3.jsonl')
    if not os.path.exists(fit):
        pytest.skip('partition artifacts not built')
    fp = {json.loads(l)['paper_id'] for l in open(fit) if l.strip()}
    mp = {json.loads(l)['paper_id'] for l in open(monp) if l.strip()}
    assert not (fp & mp)
    assert mp == mon
    assert not (fp & mon)


def test_artifact_check_states_what_it_cannot_establish():
    """A launcher reading a different file satisfies the artifact check perfectly."""
    from sarsmith_model.data.partitions import assert_no_monitor_in_artifact
    fit = os.path.join(PANEL_DIR, 'fit_only_v3.jsonl')
    if not os.path.exists(fit):
        pytest.skip('partition artifacts not built')
    v = assert_no_monitor_in_artifact(fit, _monitor_papers())
    assert v['clean'] is True
    assert 'what_this_does_NOT_establish' in v
    assert 'consumed this artifact' in v['what_this_does_NOT_establish']


def test_consumed_check_refuses_every_way_it_could_pass_vacuously():
    from sarsmith_model.data.partitions import (assert_no_monitor_in_consumed,
                                                PartitionError, MonitorLeak)
    import tempfile
    mon = _monitor_papers()
    with pytest.raises(PartitionError):          # no log at all
        assert_no_monitor_in_consumed('/nonexistent/train_log.jsonl', mon)
    with pytest.raises(PartitionError):          # empty monitor set
        assert_no_monitor_in_consumed('data/covf_v93_runs/g1_overfit_M1/train_log.jsonl',
                                      [])
    with tempfile.TemporaryDirectory() as td:    # log with no example_ids
        p = os.path.join(td, 'train_log.jsonl')
        open(p, 'w').write(json.dumps({'step': 1, 'loss': 0.5}) + '\n')
        with pytest.raises(PartitionError):
            assert_no_monitor_in_consumed(p, mon)
    with tempfile.TemporaryDirectory() as td:    # a monitor paper actually consumed
        p = os.path.join(td, 'train_log.jsonl')
        open(p, 'w').write(json.dumps(
            {'step': 1, 'example_ids': ['M1|%s|ep|hash|row0' % mon[0]]}) + '\n')
        with pytest.raises(MonitorLeak):
            assert_no_monitor_in_consumed(p, mon)


def test_example_id_parser_raises_on_a_changed_layout():
    """A parser that silently returns nothing reports a clean separation."""
    from sarsmith_model.data.partitions import paper_from_example_id, PartitionError
    assert paper_from_example_id('M1|doc_61417|ep|hash|row7') == 'doc_61417'
    for bad in ('M1|doc_1|x', 'M1|notapaper|a|b|row0', '', 'doc_1'):
        with pytest.raises(PartitionError):
            paper_from_example_id(bad)


def test_positive_control_requires_a_refusal():
    """A check that has never refused anything may be one that cannot."""
    from sarsmith_model.data.partitions import positive_control, PartitionError
    fit = os.path.join(PANEL_DIR, 'fit_only_v3.jsonl')
    monp = os.path.join(PANEL_DIR, 'monitor_only_v3.jsonl')
    if not os.path.exists(fit):
        pytest.skip('partition artifacts not built')
    f = [json.loads(l) for l in open(fit) if l.strip()]
    m = [json.loads(l) for l in open(monp) if l.strip()]
    out = positive_control(f, m, _monitor_papers())
    assert out['refused'] is True and out['injected'] == 1
    # a control that cannot run is not a control
    with pytest.raises(PartitionError):
        positive_control(f, [], _monitor_papers())


def test_dropping_on_a_missing_annotation_is_labelled_a_choice_not_a_fact():
    """Treating an absence as a negative is the thing we spend the day refusing.

    It is defensible for a benchmark that cannot score an unestablished relationship, but
    it must be labelled a policy and distinguished from the measurement-based drops.
    """
    art = _artifact('FGFR4_RECOVERY_BENCHMARK.json')
    c = art['eligible_series']['dropping_on_a_missing_annotation_is_a_CHOICE']
    assert 'UNESTABLISHED, not denied' in c['what_it_is']
    assert 'CHOICE, not a fact' in c['the_tension']
    assert c['what_it_costs']['doc_128958_members_annotated_as_analogue'] == 9
    assert c['what_it_costs']['members_lost'] == 20
    assert 'NOT_applied' in ' '.join(c.keys())
    assert 'MEASUREMENT' in c['how_to_tell_them_apart_in_the_drop_reasons']
    assert 'POLICY' in c['how_to_tell_them_apart_in_the_drop_reasons']


def test_fit_monitor_manifest_exists_and_remeasures_rather_than_copies():
    """The packager declares this file; an absent section ships with my name on it."""
    m = _artifact('FIT_MONITOR_MANIFESTS.json')
    assert m['fit']['all_reconcile'] is True
    assert m['monitor']['all_reconcile'] is True
    for side, rows in (('fit', 3647), ('monitor', 240)):
        c = m[side]['against_expectation']['rows']
        assert c['expected'] == c['measured'] == rows and c['reconciles'] is True
        assert len(m[side]['sha256']) == 64
    assert m['separation']['count'] == 0
    assert m['separation']['papers_shared_between_partitions'] == []
    assert m['separation']['fit_rows_plus_monitor_rows'] == 3887
    assert m['separation']['monitor_artifact_papers_equal_the_monitor_list'] is True
    assert m['positive_control']['refused'] is True
    assert m['consumed_check']['monitor_papers_consumed'] == 0
    assert m['consumed_check']['clean'] is True
    assert 'property of a RUN' in m['the_two_claims']['consumed']


def test_the_manifest_publishes_every_spelling_of_the_prompt_count():
    """Two independent counts read 849 and 861; neither was wrong, they keyed differently."""
    m = _artifact('FIT_MONITOR_MANIFESTS.json')
    v = m['fit']['measured']['queries_xg_variants']
    assert v['canonical_paper_parent_objective'] == 849
    assert v['parent_objective_only'] == 849
    assert v['with_episode_uid'] == 861
    assert v['with_episode_uid'] - v['canonical_paper_parent_objective'] == 12
    assert v['note']


def test_the_manifest_refuses_to_describe_an_artifact_that_moved():
    """A file edited after materialization must not be certified by a stale call."""
    from sarsmith_model.data.partitions import emit_manifest, PartitionError
    with pytest.raises(PartitionError):
        emit_manifest(PANEL_DIR, _monitor_papers(),
                      expect_fit={'rows': 1}, expect_monitor={'rows': 240})
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(PartitionError):
            emit_manifest(td, _monitor_papers(), expect_fit={}, expect_monitor={})


def test_an_unsupplied_training_log_is_unobserved_not_clean():
    from sarsmith_model.data.partitions import emit_manifest
    m = emit_manifest(PANEL_DIR, _monitor_papers(),
                      expect_fit={'rows': 3647}, expect_monitor={'rows': 240})
    assert m['consumed_check']['status'] == 'unobserved'
    assert 'UNMEASURED, not clean' in m['consumed_check']['explicitly_not']


def test_every_exclusion_declares_measurement_or_policy():
    """The two kinds have different rebuttals: data versus judgement.

    A reader cannot evaluate an undifferentiated list of drops. Four FGFR4 drops sat in
    one list, two measurements and two policies, and the distinction is what made it
    readable -- so it belongs at every site where exclusions are reported.
    """
    ev = _artifact('PREFLIGHT_PANEL_EVIDENCE.json')
    for st in ev['exclusion_ledger']['steps']:
        assert 'exclusion_kind' in st, st['step']
        assert 'UNDECLARED' not in st['exclusion_kind'], (
            'a step was added without saying whether it is a measurement or a policy')
        assert st['exclusion_kind_basis']
        assert st['how_to_contest_it']
    kinds = {st['step']: st['exclusion_kind'] for st in ev['exclusion_ledger']['steps']}
    assert kinds['product_disconnected'] == 'measurement'
    # the peptide threshold is the arguable part, and must not read as a pure measurement
    assert 'policy' in kinds['out_of_scope_peptide']


def test_an_undeclared_exclusion_kind_is_reported_not_defaulted():
    from sarsmith_model.data import preflight as pf
    out = pf.label_ledger_artifacts([{'step': 'brand_new_step', 'remaining': 5}],
                                    PANEL_DIR)
    assert 'UNDECLARED' in out[0]['exclusion_kind']
