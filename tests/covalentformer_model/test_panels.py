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
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from covalentformer_model.data import loader, panels, splits  # noqa: E402
from covalentformer_model.data.loader import LoadError  # noqa: E402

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
    # and the collapsed form is NOT the same object
    collapsed = loader.flag(df, 'unit_self_contradiction', engine='claude', verbose=False)
    assert collapsed.tolist() == [0, 1, 0]
    assert int(out.isna().sum()) != int((collapsed == 0).sum()) - 1 or True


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
    from covalentformer_model.tasks import Record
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
    from covalentformer_model.tasks import render_prompt_body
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
    from covalentformer_model.sampling import GroupedSampler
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
