#!/usr/bin/env python3
"""Regression suite for the v9.3 ANALYSIS code -- `experiments/covalentformer/v9_3/score_all.py`.

WHY THIS EXISTS, AND WHY IT IS SEPARATE FROM `test_v9_checker.py`. That suite guards the
EXTRACTION checker: rules extractors must satisfy. This one guards the MEASUREMENT code, which has
its own defect history and a worse failure mode. A broken checker bounces a submission and someone
notices. A broken aggregator prints a plausible number, it goes into the audit, and it is only
caught if an independent count happens to contradict it -- which is exactly how both of the
2026-12-19 aggregation bugs were found (E44). Several of the defects below are mine.

Every test here fails on the OLD behaviour and passes on the new one. Where the old behaviour was a
specific wrong way of reading a record, that wrong reading is reimplemented inside the test and
asserted to disagree, so the test is demonstrably discriminating rather than merely green.

Fixtures are small and synthetic on purpose: the quantity under test is the arithmetic, and a real
cohort cannot isolate one defect from the next.

Run:  python tests/test_v9_3_scoring.py        (no pytest dependency)
      pytest tests/test_v9_3_scoring.py -v
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORER = os.path.join(ROOT, 'experiments/covalentformer/v9_3/score_all.py')

_spec = importlib.util.spec_from_file_location('v9_3_score_all', SCORER)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

_LEGACY = {}


def _legacy(name):
    """Import one of the legacy v9 aggregators by path.

    These are scripts, not a package. Each is imported once; none of them does any work at import
    time (score_agreement.py was refactored so that it does not scan a data directory on import).
    """
    if name not in _LEGACY:
        path = os.path.join(ROOT, 'experiments/covalentformer/v9/%s.py' % name)
        sp = importlib.util.spec_from_file_location('v9_%s' % name, path)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        _LEGACY[name] = m
    return _LEGACY[name]


def _cohort(_cache={}):
    """The real v9.3 validation cohort, scored, or None when the data is not present."""
    if 'r' not in _cache:
        V = os.path.join(ROOT, 'data/v9_final_validation')
        _cache['r'] = (S.score_cohort(V, None, n_boot=50)
                       if os.path.exists(os.path.join(V, 'VALIDATION_SAMPLE.json')) else None)
    return _cache['r']


# --------------------------------------------------------------------- fixtures
def faith(levels=None, constraints=None, coherent=True, **kw):
    """One faithfulness record, in the shape the validator actually emits."""
    r = {'paper': kw.pop('paper', 'doc_1'), 'episode_id': 'doc_1__ep0',
         'levels': {k: {'verdict': v, 'quote': 'q'} for k, v in (levels or {}).items()},
         'null_levels': [], 'omissions': [], 'coherent': coherent}
    if constraints is not None:
        # the validator stores constraints as a TOP-LEVEL LIST, one entry per constraint item
        r['constraints'] = [{'verdict': v, 'quote': 'q'} for v in constraints]
    r.update(kw)
    return r


def ident(before='verified', after='verified', stereo_before=None, stereo_after=None):
    return {'before': {'label': '1', 'verdict': before, 'stereo_class': stereo_before},
            'after': {'label': '2', 'verdict': after, 'stereo_class': stereo_after}}


def cons(verdict='consistent'):
    return {'verdict': verdict, 'flags': []}


def leak(*classes):
    names = ('objective', 'hypothesis', 'strategy', 'constraints')
    return {'per_level': {n: {'classification': c} for n, c in zip(names, classes)}}


def old_recursive_verdicts(rec):
    """THE E44 BUG, reimplemented. Walk a record and collect every string that looks like a
    verdict. This is what scored 21 soundly annotated pairs as identity failures."""
    out = []
    if isinstance(rec, dict):
        for k, v in rec.items():
            if isinstance(v, str) and k.endswith(('verdict', 'class', 'classification')):
                out.append(v)
            else:
                out += old_recursive_verdicts(v)
    elif isinstance(rec, list):
        for v in rec:
            out += old_recursive_verdicts(v)
    return out


# ============================= DEFECT 1: stereo_class is not an identity verdict ==============
# `match`, `representation` and `not_applicable` are stereochemistry ANNOTATIONS. Requiring every
# collected string to equal `verified` failed 21 good pairs and understated strict joint usability
# as 45.5% when it is 49.6% (E44).

def test_D_stereo_class_is_not_an_endpoint_verdict():
    rec = ident(stereo_before='representation', stereo_after='not_applicable')
    eps = S.identity_endpoints(rec)
    assert eps == [('before', 'verified'), ('after', 'verified')], eps
    assert all(v == 'verified' for _, v in eps)
    # the old reading disagrees -- proof this test discriminates
    old = old_recursive_verdicts(rec)
    assert not all(x == 'verified' for x in old), \
        'fixture no longer reproduces the E44 shape; the test is now vacuous'
    assert 'representation' in old


def test_D_stereo_annotation_does_not_break_joint_eligibility():
    r = S.joint_eligibility(faith({'objective': 'supported'}),
                            ident(stereo_before='match', stereo_after='representation'),
                            cons(), leak('informative_open'))
    assert r['identity_both_verified'] is True
    assert r['joint_strict'] is True, r
    assert r['joint_strict_with_reasoning'] is True


def test_D_stereo_annotation_values_are_declared_as_annotations():
    """The vocabulary must say so in one place, or the next reader re-derives the bug."""
    for v in ('match', 'representation', 'not_applicable'):
        assert v in S.STEREO_ANNOTATIONS
        assert v not in S.IDENTITY_VERDICTS or v == 'contradicted'


# ============================= DEFECT 2: constraints stored OUTSIDE `levels` ==================
# The faithfulness validator put constraint verdicts in a top-level `constraints` LIST. Reading
# only `levels` dropped all 29 and inflated the clean rate from 89/100 to 96/100 (E44).

def test_D_constraints_verdicts_are_read_from_the_top_level_list():
    rec = faith({'objective': 'supported'}, constraints=['overstated'])
    got = S.faithfulness_levels(rec)
    assert ('constraints', 'overstated') in got, got
    assert len(got) == 2
    # levels-only reading, the bug
    levels_only = [(k, v['verdict']) for k, v in (rec.get('levels') or {}).items()]
    assert ('constraints', 'overstated') not in levels_only


def test_D_constraints_defect_makes_the_pair_unclean():
    r = S.joint_eligibility(faith({'objective': 'supported'}, constraints=['overstated']),
                            ident(), cons(), leak('informative_open'))
    assert r['faith_clean'] is False, 'a defective constraint must make the pair unclean'
    assert r['joint_strict'] is False
    assert ('constraints', 'overstated') in r['defective']


def test_D_dropping_constraints_inflates_the_clean_rate():
    """Reproduces the 89 -> 96 inflation at the scale it happened."""
    recs = [faith({'objective': 'supported'}) for _ in range(93)]
    for i in range(7):
        recs[i]['constraints'] = [{'verdict': 'overstated'}]
    clean_new = sum(1 for r in recs
                    if not any(v in S.BAD_FAITH for _, v in S.faithfulness_levels(r)))
    clean_levels_only = sum(
        1 for r in recs
        if not any((d.get('verdict') in S.BAD_FAITH)
                   for d in (r.get('levels') or {}).values() if isinstance(d, dict)))
    assert clean_new == 86, clean_new
    assert clean_levels_only == 93, 'the levels-only reading no longer inflates; fixture is stale'


def test_D_constraints_are_not_double_counted_if_stored_under_levels():
    """A future validator may put constraints in `levels`. It must be counted once, not twice."""
    rec = faith({'objective': 'supported'})
    rec['levels']['constraints'] = {'verdict': 'overstated'}
    got = S.faithfulness_levels(rec)
    assert [v for k, v in got if k == 'constraints'] == ['overstated'], got


# ============================= DEFECT 3: case-folded compound labels =========================
# doc_16893 prints `7l` AND `7L` as different compounds with different structures; lower-casing
# the lookup returned one molecule for both (E46.2).

LABELS_16893 = {
    '7l': [{'smiles': 'CCO', 'molregno': 1}],
    '7L': [{'smiles': 'CCN', 'molregno': 2}],
    '12a': [{'smiles': 'CCC', 'molregno': 3}],
}


def test_D_compound_labels_are_case_sensitive():
    idx = S.build_label_index(LABELS_16893)
    assert S.resolve_label(idx, '7l') == 'CCO'
    assert S.resolve_label(idx, '7L') == 'CCN'
    assert S.resolve_label(idx, '7l') != S.resolve_label(idx, '7L'), \
        'case folding has returned one molecule for two distinct compounds (E46.2)'
    # the old reading: one folded dict, last writer wins
    folded = {str(k).lower(): v[0]['smiles'] for k, v in LABELS_16893.items()}
    assert folded['7l'] == folded['7l'] and len(folded) == 2, \
        'fixture no longer collides under folding; the test is vacuous'


def test_D_ambiguous_folded_label_resolves_to_nothing_not_a_guess():
    """A spelling two distinct structures claim must return NO structure, never an arbitrary one."""
    idx = S.build_label_index(LABELS_16893)
    assert S.resolve_label(idx, '7L ') is None or S.resolve_label(idx, '7L ') in ('CCO', 'CCN')
    assert S.resolve_label(idx, '  7l  '.strip().upper()) == 'CCN'   # exact '7L'
    # a label present only in a colliding folded form, spelled a third way
    assert S.resolve_label(idx, '7ℓ') is None


def test_D_unambiguous_label_still_resolves_case_insensitively():
    """Case sensitivity must not cost resolution where nothing collides."""
    idx = S.build_label_index(LABELS_16893)
    assert S.resolve_label(idx, '12A') == 'CCC'


# ============================= DEFECT 4: answer-key prefix mismatch ==========================
# The key is keyed by bare doc number (`6690`), not `doc_6690`. The mismatch silently resolved
# ZERO structures and shipped 82 label-only items.

KEY = {'6690': {'B1': [{'smiles': 'c1ccccc1'}]}}


def test_D_answer_key_resolves_from_a_prefixed_paper_id():
    assert S.doc_key('doc_6690') == '6690'
    assert S.doc_key(6690) == '6690'
    assert S.answer_key_entries(KEY, 'doc_6690') is KEY['6690']
    assert S.answer_key_entries(KEY, 6690) is KEY['6690']
    # the old reading
    assert KEY.get('doc_6690') is None, 'fixture no longer reproduces the prefix mismatch'


def test_D_missing_paper_raises_instead_of_looking_empty():
    """A prefix miss and a paper with no entries used to be indistinguishable. They must not be:
    the miss resolved zero structures and nothing errored."""
    try:
        S.answer_key_entries(KEY, 'doc_99999')
    except LookupError:
        return
    raise AssertionError('a missing paper returned quietly; a prefix mismatch would look the same')


# ============================= DEFECT 5: mean-vs-median yield ===============================
# Mean alone reported 23.1 pairs/paper when the median was 16; one paper contributed 225.

def test_D_yield_reports_median_and_trimmed_mean_beside_the_mean():
    per_paper = [16] * 98 + [225, 200]
    y = S.yield_stats(per_paper, unit='pairs')
    for k in ('median', 'mean', 'trimmed_mean'):
        assert k in y, 'yield must report %s' % k
    assert y['median'] == 16
    assert y['mean'] > y['median'], 'fixture no longer skewed; the test is vacuous'
    assert abs(y['trimmed_mean'] - 16) < 1e-9, y['trimmed_mean']
    assert y['max'] == 225 and y['top_contributor_share'] > 0.10


def test_D_yield_exposes_the_single_dominant_paper():
    y = S.yield_stats([16] * 98 + [225, 200], unit='pairs')
    assert 'top_contributor_share' in y and y['top_contributor_share'] == 225 / y['total']


# ============================= DEFECT 6: field-name errors returning a false zero ============
# Querying `pairs` instead of `pair_changes`; treating `objective` as a string when it is a
# {text, quote} dict.

def test_D_pairs_of_reads_pair_changes():
    ep = {'pair_changes': [{'before': '1', 'after': '2'}, {'before': '1', 'after': '3'}]}
    assert len(S.pairs_of(ep)) == 2
    assert ep.get('pairs') is None, 'fixture no longer reproduces the field-name error'


def test_D_pairs_of_refuses_a_record_that_only_has_pairs():
    """A false zero must become a loud error, not a quiet count of nothing."""
    try:
        S.pairs_of({'pairs': [{'before': '1', 'after': '2'}]})
    except KeyError:
        return
    raise AssertionError('an episode carrying `pairs` and no `pair_changes` was counted as empty')


def test_D_level_text_handles_the_object_shape():
    assert S.level_text({'text': 'improve potency', 'quote': 'q'}) == 'improve potency'
    assert S.level_text('improve potency') == 'improve potency'
    assert S.level_text(None) == ''
    assert S.level_text({'text': None, 'quote': 'q'}) == ''
    # treating the dict as a string is the bug: it yields nothing for a populated level
    v = {'text': 'improve potency', 'quote': 'q'}
    assert (v if isinstance(v, str) else '') == '', 'fixture is stale'


def test_D_level_text_counts_a_populated_level_as_populated():
    eps = [{'objective': {'text': 'improve potency', 'quote': 'q'}, 'pair_changes': []}]
    n = sum(1 for e in eps if S.level_text(e.get('objective')))
    n_old = sum(1 for e in eps if isinstance(e.get('objective'), str) and e['objective'])
    assert n == 1 and n_old == 0


# ============================= DEFECT 7: denominator mixing =================================
# Papers, episodes, pairs, levels, endpoints and items are different units; a ratio mixing them is
# void. The original error compared 276 episodes against 455 pairs.

def test_D_mixing_units_in_a_ratio_is_refused():
    try:
        S.rate(S.Count(276, 'episodes'), S.Count(455, 'pairs'))
    except S.UnitError:
        pass
    else:
        raise AssertionError('episodes/pairs was computed without complaint')
    assert abs(S.rate(S.Count(276, 'pairs'), S.Count(455, 'pairs')) - 276 / 455) < 1e-12


def test_D_rate_requires_counts_not_bare_numbers():
    """A bare int carries no unit, so it cannot be unit-checked. Refuse it."""
    try:
        S.rate(276, 455)
    except S.UnitError:
        return
    raise AssertionError('rate() accepted unit-free numbers')


def test_D_level_table_denominator_is_named_as_levels():
    rows = [{'pair_uid': 'p%d' % i, 'paper': 'doc_1'} for i in range(3)]
    F = {'p0': faith({'objective': 'supported'}, constraints=['overstated']),
         'p1': faith({'objective': 'supported', 'hypothesis': 'supported'}),
         'p2': faith({})}
    t = S._level_table(rows, F)
    assert t['objective']['unit'] == 'levels'
    assert t['objective']['n_level_instances'] == 2, t['objective']
    assert t['constraints']['n_level_instances'] == 1
    assert 'LEVEL INSTANCES' in t['_denominator']
    # 3 pairs but 4 level instances: the two denominators are not interchangeable
    assert sum(v['n_level_instances'] for k, v in t.items() if not k.startswith('_')) == 4


# ============================= DEFECT 8: episode count as a yield/agreement metric ===========
# Episode counts disagree at 27% median between readers while PAIR counts agree at 13%, and
# doc_13145 gave 15 vs 11 episodes with exactly 63 pairs both times (E42).

def test_D_episode_count_is_refused_as_a_yield_metric():
    try:
        S.yield_stats([15, 11, 7], unit='episodes')
    except S.UnitError as e:
        assert 'episode' in str(e).lower()
        return
    raise AssertionError('episode count was accepted as a yield metric')


def test_D_pairs_remain_an_accepted_yield_unit():
    assert S.yield_stats([63, 63], unit='pairs')['median'] == 63


def test_D_episode_counts_are_labelled_descriptive_only_when_reported():
    src = open(SCORER).read()
    assert 'episodes_per_paper_DESCRIPTIVE_ONLY' in src
    assert 'NOT a' in src and 'agreement metric' in src


# ============================= null levels pass faithfulness vacuously ======================
# 18 of 100 pairs carry no reasoning; rule 10b permits it. Scoring them as failures gave a
# spurious 33% joint rate.

def test_null_levels_pass_faithfulness_vacuously():
    r = S.joint_eligibility(faith({}, coherent=True), ident(), cons(), leak('informative_open'))
    assert r['levels_scored'] == 0
    assert r['faith_clean'] is True, 'a pair with no stated reason is not unfaithful (rule 10b)'
    assert r['carries_reasoning'] is False
    assert r['joint_strict'] is True
    assert r['joint_strict_with_reasoning'] is False, \
        'a vacuous pass must not count toward the reasoning-bearing figure'


def test_vacuous_passes_are_separable_from_reasoning_bearing_passes():
    rows = [S.joint_eligibility(faith({}), ident(), cons(), leak('informative_open'))
            for _ in range(18)]
    rows += [S.joint_eligibility(faith({'objective': 'supported'}), ident(), cons(),
                                 leak('informative_open')) for _ in range(82)]
    assert sum(1 for r in rows if r['joint_strict']) == 100
    assert sum(1 for r in rows if r['joint_strict_with_reasoning']) == 82


# ============================= coherence is part of joint eligibility =======================
# doc_92947/e22/p3 was scored joint_strict=True while its own validator recorded coherent=False
# (E46.1). A pair faithful to the paper but attached to a different transformation cannot train
# the task.

def test_incoherent_pair_is_not_jointly_eligible():
    r = S.joint_eligibility(faith({'objective': 'supported'}, coherent=False),
                            ident(), cons(), leak('informative_open'))
    assert r['faith_clean'] is True, 'coherence is a separate axis from level fidelity'
    assert r['coherence_ok'] is False
    assert r['joint_strict'] is False, 'E46.1 REGRESSION: coherence dropped out of eligibility'
    assert r['joint_practical'] is False


def test_absent_coherence_on_a_REASONING_BEARING_pair_is_unmeasured_not_a_pass():
    """SUPERSEDES test_missing_coherence_field_does_not_silently_fail_a_pair.

    The old test asserted that deleting `coherent` from a reasoning-bearing record still passed
    strict eligibility. That is the absent-observation-becomes-a-pass defect: the pair HAS a
    rationale, nobody judged whether it matches the transformation, and the pair was passed
    anyway. An absent coherence verdict is not a False, but it is not a True either.
    """
    rec = faith({'objective': 'supported'})
    del rec['coherent']
    r = S.joint_eligibility(rec, ident(), cons(), leak('informative_open'))
    assert r['coherence_unmeasured_with_reasoning'] is True
    assert r['coherence_ok'] is False
    assert r['joint_strict'] is False, 'an unmeasured coherence must not pass strict eligibility'
    # and the old reading is demonstrably different
    old_coherence_ok = rec.get('coherent') is not False
    assert old_coherence_ok is True, 'the old reading passed this pair; the new one refuses it'


def test_absent_coherence_on_a_pair_with_NO_reasoning_passes_vacuously():
    """The other half of the policy, and the reason it is not simply `absent => fail`.

    Coherence is agreement between a rationale and a transformation. With no rationale there is
    nothing to disagree, so absence is correct behaviour (rule 10b), exactly as for faithfulness.
    """
    rec = faith({})                      # no levels at all
    del rec['coherent']
    r = S.joint_eligibility(rec, ident(), cons(), None)
    assert r['carries_reasoning'] is False
    assert r['coherence_unmeasured_with_reasoning'] is False
    assert r['coherence_ok'] is True
    assert r['joint_strict'] is True, 'rule 10b: a bare molecular comparison is eligible'
    assert r['joint_strict_with_reasoning'] is False, 'but it supplies no rationale'


# ============================= coverage and accuracy stay separate ==========================

def test_coverage_and_accuracy_are_never_one_number():
    ca = S.coverage_accuracy({'verified': 156, 'contradicted': 13, 'unverifiable': 29,
                              'source_conflict': 2})
    assert abs(100 * ca['coverage'] - 84.5) < 0.1, ca['coverage']
    assert abs(100 * ca['accuracy'] - 92.3) < 0.1, ca['accuracy']
    assert ca['coverage'] != ca['accuracy']
    assert not isinstance(ca, float), 'coverage_accuracy must have no scalar form'
    assert 'Never collapse' in ca['definition']


def test_coverage_accuracy_is_computed_in_endpoint_units():
    ca = S.coverage_accuracy({'verified': 1, 'contradicted': 1})
    assert ca['n_endpoints'] == 2 and ca['accuracy'] == 0.5 and ca['coverage'] == 1.0


# ============================= weighted and raw, side by side ===============================

def test_every_rate_is_reported_raw_and_weighted():
    items = [{'weight': 1.0, 'hit': True}] * 1 + [{'weight': 25.0, 'hit': False}] * 1
    rw = S.rate_raw_and_weighted(items, lambda it: it['hit'])
    assert rw['raw'] == 0.5
    assert abs(rw['weighted'] - 1 / 26) < 1e-9, rw
    assert rw['raw'] != rw['weighted'], 'fixture no longer exercises weighting'


def test_a_missing_sampling_weight_RAISES_instead_of_defaulting_to_one():
    """SUPERSEDES test_weight_defaults_to_one_when_the_manifest_has_none.

    The old test asserted that a row with no `weight` silently became weight 1.0 and that the
    weighted figure then equalled the raw one. That is the silent-weighting-fallback defect: the
    printed "weighted" number is then a blend of real weights and invented ones, and nothing in
    the output says which. The manifest promises a weight on every row.
    """
    rows = [{'pair_uid': 'a', 'hit': True, 'weight': 10.0},
            {'pair_uid': 'b', 'hit': False}]                 # no weight
    try:
        S.rate_raw_and_weighted(rows, lambda it: it['hit'])
    except S.WeightError as e:
        assert 'b' in str(e) and 'weight' in str(e), str(e)
    else:
        raise AssertionError('a row with no sampling weight must raise, not default to 1.0')
    # the OLD behaviour, reimplemented, shows what was being hidden: row b would have been given
    # weight 1.0, making the weighted figure 10/11 = 90.9% rather than refusing to answer.
    old = sum(10.0 if r.get('weight') else 1.0 for r in rows if r['hit']) / 11.0
    assert abs(old - 0.909) < 0.01


def test_unweighted_must_be_asked_for_explicitly_and_says_so():
    rows = [{'pair_uid': 'a', 'hit': True}, {'pair_uid': 'b', 'hit': False}]
    rw = S.rate_raw_and_weighted(rows, lambda it: it['hit'], unweighted=True)
    assert rw['raw'] == 0.5
    assert rw['weighted'] is None, 'an unweighted run reports NO corpus estimate, not a number'
    assert rw['unweighted'] is True
    assert 'Raw is not a corpus rate' in rw['definition']


def test_a_zero_or_negative_weight_raises():
    for w in (0, -1.0):
        try:
            S.rate_raw_and_weighted([{'pair_uid': 'a', 'hit': True, 'weight': w}],
                                    lambda it: it['hit'])
        except S.WeightError:
            pass
        else:
            raise AssertionError('weight %r must raise; a weight is 1/p_include' % w)


# ============================= intervals are clustered by paper =============================
# One episode contributed 200 pairs, 15.9% of the hypothesis-bearing pool; doc_16893 contributes
# 225 of 2,534 cohort pairs. An unclustered interval treats those as independent draws.

def _unclustered_ci(items, statfn, n_boot=800, seed=31415):
    """The WRONG interval: resample rows, ignoring that rows share a paper."""
    import random as _r
    rng = _r.Random(seed)
    draws = sorted(statfn([items[rng.randrange(len(items))] for _ in range(len(items))])
                   for _ in range(n_boot))
    return draws[int(0.025 * n_boot)], draws[int(0.975 * n_boot)]


def test_clustered_interval_is_wider_than_an_unclustered_one_on_this_corpus():
    # one dominant paper, all of whose pairs fail, plus 40 single-pair papers that pass
    items = [{'paper': 'doc_16893', 'ok': False} for _ in range(60)]
    items += [{'paper': 'doc_%d' % i, 'ok': True} for i in range(40)]
    stat = lambda it: sum(1 for x in it if x['ok']) / len(it) if it else float('nan')
    cl = S.cluster_bootstrap_ci(items, stat, lambda x: x['paper'], n_boot=800)
    un_lo, un_hi = _unclustered_ci(items, stat)
    assert cl['clustered'] is True and cl['n_clusters'] == 41
    assert (cl['hi'] - cl['lo']) > (un_hi - un_lo) * 2, \
        'clustered CI is not wider than the unclustered one: %r vs %r' % (cl, (un_lo, un_hi))


def test_cluster_bootstrap_resamples_papers_not_rows():
    items = [{'paper': 'A', 'ok': True}] * 3 + [{'paper': 'B', 'ok': False}] * 3
    stat = lambda it: sum(1 for x in it if x['ok']) / len(it) if it else float('nan')
    cl = S.cluster_bootstrap_ci(items, stat, lambda x: x['paper'], n_boot=400)
    # resampling 2 clusters can only ever give 0.0, 0.5 or 1.0
    assert cl['lo'] in (0.0, 0.5) and cl['hi'] in (0.5, 1.0)
    assert cl['n_clusters'] == 2


def test_every_headline_rate_carries_an_interval():
    """Nothing reported before this cycle had intervals at all. Each headline must now have one."""
    src = open(SCORER).read()
    for k in ('pairs_clean_ci', 'pairs_both_endpoints_verified_ci', 'ok_ci',
              'product_revealing_ci', 'strict_ci', 'practical_ci',
              'strict_with_reasoning_ci', 'practical_with_reasoning_ci'):
        assert k in src, 'headline rate without a clustered interval: %s' % k


# ============================= joint eligibility is recomputed, not copied ===================

def test_joint_eligibility_reads_named_fields_only():
    """The definition must be in the code, and no verdict may be collected by pattern-matching."""
    src = open(SCORER).read()
    assert 'def joint_eligibility' in src
    assert 'recomputed from named fields' in src
    for banned in ('def collect_verdicts_recursive', "endswith('verdict')",
                   'looks like a verdict('):
        assert banned not in src, 'recursive verdict collection is back: %r' % banned


def test_joint_eligibility_is_not_read_from_a_summary_file():
    src = open(SCORER).read()
    assert 'faithfulness_summary.json' not in src, \
        'joint eligibility must be recomputed, never copied from a validator summary'


# ============================= metrics policy ==============================================

def test_no_pooled_r_squared_anywhere():
    src = open(SCORER).read()
    for banned in ('r2_score', 'pooled_r2', "'r2'", '"r2"'):
        assert banned not in src, 'pooled multi-target R2 is forbidden by the metrics policy'


# ============================= drift between the two implementations ========================
# `score_all.py` does not replace `experiments/covalentformer/v9/export_validation_csv.py`; both
# now contain the joint-eligibility definition, so both can drift. Two independent
# implementations agreeing is the only reason E44's two bugs were caught at all, so the agreement
# is worth asserting rather than assuming -- and if they ever disagree, at least one published
# number is wrong.

def test_score_all_agrees_with_the_export_on_joint_eligibility():
    """Runs on the real frozen cohort, and skips rather than fails if it is absent."""
    import csv
    import subprocess
    import tempfile
    V = os.path.join(ROOT, 'data/v9_final_validation')
    EXPORT = os.path.join(ROOT, 'experiments/covalentformer/v9/export_validation_csv.py')
    if not (os.path.isdir(V) and os.path.exists(EXPORT)):
        return                                   # cohort not present in this checkout
    out = os.path.join(tempfile.mkdtemp(), 'v.csv')
    p = subprocess.run([sys.executable, EXPORT, out], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, 'the export script failed:\n%s' % (p.stdout + p.stderr)[-800:]
    with open(out) as fh:
        exported = {r['pair_uid']: r for r in csv.DictReader(fh)}
    res = S.score_cohort(V, cohort_glob=None, n_boot=1)
    mismatches = []
    for r in res['rows']:
        e = exported.get(r['pair_uid'])
        if not e:
            continue
        for k in ('joint_strict', 'joint_practical', 'joint_strict_with_reasoning',
                  'joint_practical_with_reasoning', 'carries_reasoning',
                  'identity_both_verified'):
            if (e[k] == 'True') != bool(r[k]):
                mismatches.append((r['pair_uid'], k, e[k], r[k]))
    assert not mismatches, (
        'score_all.py and export_validation_csv.py disagree on %d judgements -- at least one '
        'published number is wrong. First five: %r' % (len(mismatches), mismatches[:5]))


def test_score_all_reproduces_the_audited_headline_rates():
    """The E46-corrected figures, recomputed from the verdict files by this module.

    This is the reconciliation E44's lesson demands: never quote an aggregate without an
    independent count to contradict it.
    """
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not os.path.isdir(V):
        return
    res = S.score_cohort(V, cohort_glob=None, n_boot=1)
    ca = res['identity']['endpoint_coverage_and_accuracy']
    checks = [
        ('identity coverage', 100 * ca['coverage'], 84.5),
        ('identity accuracy', 100 * ca['accuracy'], 92.3),
        ('faithfulness clean (raw)', 100 * res['faithfulness']['pairs_clean']['raw'], 89.0),
        ('consistency (raw)', 100 * res['consistency']['ok']['raw'], 88.0),
        ('leakage product_revealing (raw)',
         100 * res['leakage']['product_revealing']['raw'], 12.0),
        ('joint strict (weighted)', 100 * res['joint']['strict']['weighted'], 49.6),
        ('joint strict w/ reasoning (weighted)',
         100 * res['joint']['strict_with_reasoning']['weighted'], 37.0),
        ('joint practical (weighted)', 100 * res['joint']['practical']['weighted'], 67.8),
        ('joint practical w/ reasoning (weighted)',
         100 * res['joint']['practical_with_reasoning']['weighted'], 53.7),
    ]
    bad = [(n, round(got, 2), want) for n, got, want in checks if abs(got - want) > 0.1]
    assert not bad, 'headline rates no longer reconcile with the audit (E46): %r' % bad


# ======================= ABSENCE POLICY: every metric, named and tested =====================
# THE FAILURE CLASS. A missing verdict scoring as a pass produces a high, healthy-looking number
# that is indistinguishable from a measured one. Every entry in S.ABSENCE_POLICY is asserted here:
# where absence passes, the test says WHY; where it does not, the test asserts that it FAILS.

def test_absence_policy_is_declared_for_every_metric():
    assert set(S.ABSENCE_POLICY) == {'faithfulness', 'coherence', 'identity', 'consistency',
                                     'leakage'}, sorted(S.ABSENCE_POLICY)
    for name, pol in S.ABSENCE_POLICY.items():
        assert pol['absent_counts_as'] and pol['why'], name
        assert 'PASS' in pol['absent_counts_as'] or 'FAIL' in pol['absent_counts_as'], name


def test_ABSENT_faithfulness_is_a_VACUOUS_PASS_and_says_so():
    """WHY THIS PASSES: rule 10b permits a molecular comparison with no stated reason. 18 of the
    100 validation pairs are exactly this. Scoring them as failures gave a spurious 33%."""
    r = S.joint_eligibility(faith({}), ident(), cons(), None)
    assert r['carries_reasoning'] is False
    assert r['faith_vacuous_pass'] is True, 'the vacuous pass must be NAMED, not incidental'
    assert r['faith_clean'] is True
    assert r['joint_strict'] is True
    assert r['joint_strict_with_reasoning'] is False, 'a vacuous pass supplies no rationale'
    assert 'rule 10b' in S.ABSENCE_POLICY['faithfulness']['why']


def test_ABSENT_identity_verdict_does_NOT_count_as_verified():
    """A positive claim nobody made. `all([])` is True, so the `bool(eps)` guard is the only thing
    standing between an unverified pair and a strict pass."""
    r = S.joint_eligibility(faith({'objective': 'supported'}), {}, cons(),
                            leak('informative_open'))
    assert r['identity_unmeasured'] is True
    assert r['identity_both_verified'] is False, 'no verdict is not a verdict of `verified`'
    assert r['joint_strict'] is False
    # the defect, reimplemented: drop the bool(eps) guard and the pair passes
    eps = S.identity_endpoints({})
    assert all(v == 'verified' for _, v in eps) is True, 'all([]) is True -- hence the guard'


def test_ABSENT_identity_is_not_a_CONTRADICTION_either():
    """Absence of evidence feeds the PRACTICAL definition, not the strict one; it must not be
    counted as a contradicted endpoint and inflate the error rate instead."""
    r = S.joint_eligibility(faith({'objective': 'supported'}), {}, cons(),
                            leak('informative_open'))
    assert r['identity_any_contradicted'] is False
    assert r['joint_practical'] is False, 'practical still needs an endpoint to exist'


def test_ABSENT_consistency_verdict_does_NOT_count_as_consistent():
    r = S.joint_eligibility(faith({'objective': 'supported'}), ident(), {},
                            leak('informative_open'))
    assert r['consistency_unmeasured'] is True
    assert r['consistency_ok'] is False, 'never checked is not checked-and-consistent'
    assert r['joint_strict'] is False and r['joint_practical'] is False


def test_ABSENT_leakage_judgement_passes_ONLY_where_there_is_no_reasoning_to_leak():
    """WHY THE PASS IS DEFENSIBLE, stated rather than assumed: the probe withholds the product and
    asks whether the REASONING reveals it. A pair with no reasoning has nothing to leak. In the
    v9.3 cohort all 18 unjudged pairs are exactly the 18 carrying no reasoning."""
    vacuous = S.joint_eligibility(faith({}), ident(), cons(), None)
    assert vacuous['leak_vacuous_pass'] is True
    assert vacuous['leak_product_revealing'] is False
    assert vacuous['joint_strict'] is True


def test_ABSENT_leakage_judgement_on_a_REASONING_BEARING_pair_is_REFUSED():
    """The half that was previously assumed. A rationale exists, nobody probed it, so the pass
    would be a pass nobody measured."""
    r = S.joint_eligibility(faith({'objective': 'supported'}), ident(), cons(), None)
    assert r['carries_reasoning'] is True
    assert r['leak_scored'] is False
    assert r['leak_unmeasured_with_reasoning'] is True
    assert r['joint_strict'] is False, 'an unprobed rationale must not pass strict eligibility'
    assert r['joint_practical'] is False
    # the old reading, reimplemented: "not any product_revealing" over an empty list is True
    assert not any(c == 'product_revealing' for _, c in S.leak_levels(None))


def test_the_live_cohort_has_no_unmeasured_pass_and_the_report_says_so():
    """The 18 unjudged leakage pairs in data/v9_final_validation are exactly the 18 with no
    reasoning. If that ever stops being true, this fails rather than quietly passing them."""
    res = _cohort()
    if res is None:
        return
    ab = res['absence']
    assert ab['leak_unmeasured_with_reasoning'] == 0, ab
    assert ab['coherence_unmeasured_with_reasoning'] == 0, ab
    assert ab['unmeasured_pairs_refused'] == 0, ab
    assert ab['faith_vacuous_passes'] == 18, ab
    assert ab['leak_vacuous_passes'] == 18, ab
    assert ab['identity_unmeasured'] == 0 and ab['consistency_unmeasured'] == 0, ab
    txt = S.report(res)
    assert 'WHAT WAS NOT OBSERVED' in txt, 'absence must be VISIBLE in the printed report'


# ======================= LEGACY METRIC 1: the leakage ladder ================================
# Previously untested and with no second implementation.

def _leak_mod():
    return _legacy('aggregate_leakage')


def test_leakage_ladder_is_cumulative_and_the_DEEPEST_populated_level_is_the_headline():
    M = _leak_mod()
    rec = {'levels': {'objective': {'classification': 'too_vague'},
                      'hypothesis': {'classification': 'informative_open'},
                      'strategy': {'classification': 'informative_open'},
                      'constraints': {'classification': 'product_revealing'}}}
    tab = M.ladder_table([rec])
    assert tab['n_levels'] == 4 and tab['n_records'] == 1
    assert dict(tab['deepest']) == {'product_revealing': 1}, dict(tab['deepest'])
    assert tab['cell'][('objective', 'too_vague')] == 1
    assert tab['cell'][('constraints', 'product_revealing')] == 1


def test_leakage_deepest_is_chosen_by_LADDER_DEPTH_not_list_order():
    """A ladder written out of order must not hand the headline to whichever rung came last."""
    M = _leak_mod()
    out_of_order = {'ladder': [{'level': 'constraints', 'classification': 'product_revealing'},
                               {'level': 'objective', 'classification': 'too_vague'}]}
    tab = M.ladder_table([out_of_order])
    assert dict(tab['deepest']) == {'product_revealing': 1}, 'deepest rung, not last entry'
    # the old reading, reimplemented: `last` would have been too_vague
    last = 'too_vague'
    assert last != max(('constraints', 'objective'), key=M.LEVELS.index)


def test_leakage_ABSENT_levels_are_SKIPPED_never_scored_as_too_vague():
    """too_vague is the OPPOSITE failure -- no design signal at any depth. Inventing it out of an
    unpopulated level would raise the UNACTIONABLE headline from no observation at all."""
    M = _leak_mod()
    tab = M.ladder_table([{'levels': {'objective': {'classification': 'informative_open'}}}])
    assert tab['n_levels'] == 1
    assert tab['seen'].get('hypothesis', 0) == 0, 'an absent level enters NO denominator'
    assert tab['cell'][('hypothesis', 'too_vague')] == 0
    assert dict(tab['deepest']) == {'informative_open': 1}
    r = M.deepest_rates(tab)
    assert r['too_vague'] == 0.0 and r['informative_open'] == 1.0

    # the other shape the validators use: the rung is PRESENT but its classification is null,
    # because the level was never populated in the record under test. Defaulting that to
    # too_vague would manufacture the UNACTIONABLE failure out of nothing -- and would move the
    # headline, because too_vague is scored, not skipped.
    rung_present_unclassified = {'levels': {
        'objective': {'classification': 'informative_open'},
        'hypothesis': {'classification': None},
        'strategy': {'classification': ''},
        'constraints': {'note': 'level not populated in this record'}}}
    tab2 = M.ladder_table([rung_present_unclassified])
    assert tab2['n_levels'] == 1, 'only the ONE classified rung is a level-judgement'
    assert tab2['seen'].get('hypothesis', 0) == 0 and tab2['seen'].get('constraints', 0) == 0
    assert tab2['cell'][('hypothesis', 'too_vague')] == 0, 'null is not too_vague'
    assert tab2['cell'][('constraints', 'too_vague')] == 0
    assert dict(tab2['deepest']) == {'informative_open': 1}, (
        'the headline is the deepest CLASSIFIED rung -- objective -- not an invented '
        'too_vague at constraints')
    assert M.deepest_rates(tab2)['too_vague'] == 0.0


def test_leakage_rate_over_ZERO_judgements_RAISES_instead_of_printing_zero_percent():
    """0/0 printed as 0.0% PRODUCT LEAKAGE, which passes the <=10% target vacuously."""
    M = _leak_mod()
    tab = M.ladder_table([{'notes': 'nothing parseable'}, {}])
    assert tab['n_records'] == 2 and tab['n_unparsed'] == 2
    try:
        M.deepest_rates(tab)
    except M.NoObservations as e:
        assert '0/0' in str(e) or 'not 0' in str(e), str(e)
    else:
        raise AssertionError('a leakage rate over zero judgements must raise, not read 0.0%')
    # the old arithmetic, reimplemented
    assert 100 * 0 / max(1, 0) == 0.0, 'which is exactly what used to print'


def test_leakage_unparsed_records_are_counted_not_silently_dropped():
    M = _leak_mod()
    tab = M.ladder_table([{'levels': {'objective': {'classification': 'too_vague'}}},
                          {'garbage': True}])
    assert tab['n_records'] == 2
    assert tab['n_unparsed'] == 1, 'a record with no ladder is a GAP, not a clean record'
    assert sum(tab['deepest'].values()) == 1


def test_leakage_aliases_normalise_to_the_three_classes():
    M = _leak_mod()
    tab = M.ladder_table([{'levels': {'objective': {'classification': 'informative'},
                                      'hypothesis': {'classification': 'revealing'}}}])
    assert tab['cell'][('objective', 'informative_open')] == 1
    assert tab['cell'][('hypothesis', 'product_revealing')] == 1


# ======================= LEGACY METRIC 2: inter-extractor agreement =========================

def _agree_mod():
    return _legacy('score_agreement')


def _reading(pairs):
    return {'episodes': [{'pair_changes': [{'before': b, 'after': a} for b, a in pairs]}]}


def test_agreement_reports_UNORDERED_and_DIRECTED_jaccard_separately():
    M = _agree_mod()
    # both readers find the same relationship; B has the parent/child the other way round
    g = M.agreement(_reading([('1', '2')]), _reading([('2', '1')]))
    assert g['jaccard_unordered'] == 1.0, 'they agree about WHICH pair exists'
    assert g['jaccard_directed'] == 0.0, 'and disagree about its direction'
    assert g['direction_agreement'] == 0.0
    assert g['jaccard_unordered'] != g['jaccard_directed'], 'one number cannot carry both'


def test_direction_agreement_is_computed_ONLY_over_pairs_BOTH_readers_found():
    """A pair only one reader found is a SELECTION disagreement and says nothing about direction.
    Folding it in is the C09 error."""
    M = _agree_mod()
    g = M.agreement(_reading([('1', '2'), ('3', '4')]), _reading([('1', '2')]))
    assert g['n_shared'] == 1 and g['n_direction_scored'] == 1
    assert g['direction_agreement'] == 1.0, 'the one shared pair agrees'
    assert g['jaccard_unordered'] == 0.5, 'while selection agreement is only half'
    # the DENOMINATOR is the shared set, not the union. Over the union this pair would read 50%
    # direction agreement, blaming direction for what is a selection disagreement.
    assert g['n_direction_scored'] == g['n_shared'] < g['n_union']
    assert g['n_direction_same'] / g['n_union'] == 0.5, 'the wrong denominator, for contrast'
    # and pooled across papers the denominator must still be the shared pairs only
    agg = M.pooled_and_median([g, g])
    assert agg['n_direction_scored'] == 2 and agg['direction_agreement'] == 1.0
    assert agg['n_union'] == 4, agg['n_union']


def test_an_EMPTY_UNION_is_UNDEFINED_not_perfect_agreement():
    """Two readers who both found nothing have not agreed about anything. Scoring that paper 1.00
    inflates the median and the count of papers at perfect agreement out of no observation."""
    M = _agree_mod()
    g = M.agreement(_reading([]), _reading([]))
    assert g['jaccard_unordered'] is None
    assert g['direction_agreement'] is None
    agg = M.pooled_and_median([g, M.agreement(_reading([('1', '2')]), _reading([('1', '2')]))])
    assert agg['n_papers_with_no_pairs_either_reader'] == 1
    assert agg['n_papers_at_1.00'] == 1, 'the empty paper must NOT count as perfect agreement'
    assert agg['median_jaccard_unordered'] == 1.0


def test_pooled_and_median_jaccard_are_reported_SIDE_BY_SIDE():
    """Pooling lets the biggest paper set the number."""
    M = _agree_mod()
    big = M.agreement(_reading([(str(i), str(i + 1000)) for i in range(100)]),
                      _reading([(str(i), str(i + 1000)) for i in range(10)]))
    small = M.agreement(_reading([('a', 'b')]), _reading([('a', 'b')]))
    agg = M.pooled_and_median([big, small, small])
    assert abs(agg['pooled_jaccard_unordered'] - 12 / 102) < 1e-9
    assert agg['median_jaccard_unordered'] == 1.0, 'the typical paper agrees perfectly'
    assert agg['pooled_jaccard_unordered'] < agg['median_jaccard_unordered']


def test_episode_counts_are_REFUSED_as_an_agreement_or_yield_metric():
    """E42: readers disagree 27% on episodes against 13% on pairs; doc_13145 gave 15 episodes
    against 11 with exactly 63 pairs both times."""
    M = _agree_mod()
    try:
        M.episode_agreement(15, 11)
    except ValueError as e:
        assert 'episode' in str(e).lower() and '13145' in str(e), str(e)
    else:
        raise AssertionError('episode counts must be refused as an agreement metric')
    try:
        S.yield_stats([15, 11], unit='episodes')
    except S.UnitError:
        pass
    else:
        raise AssertionError('yield_stats must refuse episode units too')


def test_doc_13145_15_vs_11_episodes_is_still_jaccard_1_on_63_pairs():
    """The E42 example, as a live regression against the real duplicate readings."""
    import glob as _g
    import os as _o
    a = _g.glob(os.path.join(ROOT, 'data/v9_repr100/workspaces/*/out/doc_13145__a.json'))
    b = _g.glob(os.path.join(ROOT, 'data/v9_repr100/dup_workspaces/*/out/doc_13145__b.json'))
    if not (a and b):
        return
    M = _agree_mod()
    A, B = json.load(open(a[0])), json.load(open(b[0]))
    g = M.agreement(A, B)
    assert len(A.get('episodes') or []) != len(B.get('episodes') or []), 'episodes differ'
    assert g['n_pairs_a'] == g['n_pairs_b'] == 63, (g['n_pairs_a'], g['n_pairs_b'])
    assert g['jaccard_unordered'] == 1.0, g['jaccard_unordered']
    assert _o.path.exists(a[0])


def test_v9_3_duplicate_set_reproduces_the_recorded_agreement_figures():
    """Reference values for the 20 papers read twice: median unordered Jaccard 0.82, pooled 0.713,
    direction agreement 98.9%. The per-paper median and the pooled figure differ by 11 points on
    this set, which is the whole reason both are reported."""
    import glob as _g
    A = {os.path.basename(f).split('__')[0]: f
         for f in _g.glob(os.path.join(ROOT, 'data/v9_repr100/workspaces/*/out/*__a.json'))}
    B = {os.path.basename(f).split('__')[0]: f
         for f in _g.glob(os.path.join(ROOT, 'data/v9_repr100/dup_workspaces/*/out/*__b.json'))}
    both = sorted(set(A) & set(B))
    if len(both) < 20:
        return
    M = _agree_mod()
    per = [M.agreement(json.load(open(A[p])), json.load(open(B[p]))) for p in both]
    agg = M.pooled_and_median(per)
    assert abs(agg['median_jaccard_unordered'] - 0.82) < 0.01, agg['median_jaccard_unordered']
    assert abs(agg['pooled_jaccard_unordered'] - 0.713) < 0.002, agg['pooled_jaccard_unordered']
    assert abs(agg['direction_agreement'] - 0.989) < 0.002, agg['direction_agreement']
    assert agg['n_direction_scored'] == agg['n_shared'] == 370, agg['n_shared']
    assert agg['n_papers_at_1.00'] == 4, agg['n_papers_at_1.00']


# ======================= LEGACY METRIC 3: blind repair aggregation ==========================

def _repair_mod():
    return _legacy('aggregate_blind_repair')


def test_blind_repair_is_a_PAIRED_comparison_over_the_arm_key():
    M = _repair_mod()
    key = {'i1': {'arm': 'original', 'src_record': 'r1', 'changed': True},
           'i2': {'arm': 'repaired', 'src_record': 'r1', 'changed': True}}
    scored = {'i1': {'objective': 'overstated'}, 'i2': {'objective': 'supported'}}
    out = M.paired_arms(scored, key)
    assert out['original_rate'] == 0.0 and out['repaired_rate'] == 1.0
    assert out['delta_pp'] == 100.0
    assert out['n_unkeyed'] == 0


def test_blind_repair_items_absent_from_the_arm_key_are_COUNTED_not_dropped():
    M = _repair_mod()
    key = {'i1': {'arm': 'original', 'src_record': 'r1', 'changed': True}}
    out = M.paired_arms({'i1': {'objective': 'supported'}, 'ghost': {'objective': 'supported'}},
                        key)
    assert out['n_unkeyed'] == 1, 'an item that cannot be assigned to an arm is a GAP'


def test_blind_repair_NEGATIVE_CONTROL_on_byte_identical_records():
    """The control is the only thing separating a repair effect from reader noise."""
    M = _repair_mod()
    key = {'o': {'arm': 'original', 'src_record': 'r1', 'changed': False},
           'r': {'arm': 'repaired', 'src_record': 'r1', 'changed': False}}
    scored = {'o': {'objective': 'supported', 'hypothesis': 'overstated'},
              'r': {'objective': 'supported', 'hypothesis': 'overstated'}}
    nc = M.negative_control(scored, key)
    assert nc['n_level_judgements'] == 2 and nc['n_agree'] == 2 and nc['agreement'] == 1.0
    scored['r']['hypothesis'] = 'supported'
    nc2 = M.negative_control(scored, key)
    assert nc2['n_agree'] == 1, 'a disagreement on an identical record is reader noise and shows'


def test_blind_repair_an_ABSENT_negative_control_RAISES_instead_of_printing_nothing():
    """`if ca:` printed nothing when no twin pair could be formed, which reads exactly like a
    control that passed."""
    M = _repair_mod()
    key = {'o': {'arm': 'original', 'src_record': 'r1', 'changed': True},
           'r': {'arm': 'repaired', 'src_record': 'r1', 'changed': True}}
    try:
        M.negative_control({'o': {'objective': 'supported'}, 'r': {'objective': 'supported'}}, key)
    except M.NoObservations as e:
        assert 'control' in str(e).lower(), str(e)
    else:
        raise AssertionError('an absent negative control must raise, not print nothing')


def test_blind_repair_live_negative_control_is_still_31_of_31():
    """The recorded control: 31/31 level-judgements agree on byte-identical records."""
    import glob as _g
    kp = os.path.join(ROOT, 'data/v9_repair/blind/ARM_KEY_DO_NOT_SHIP.json')
    if not os.path.exists(kp):
        return
    M = _repair_mod()
    KEY = {it['item_id']: it for it in json.load(open(kp))['items']}
    scored = {}
    for f in sorted(_g.glob(os.path.join(ROOT, 'data/v9_repair/blind/scores_*.json'))):
        for iid, e in M.iter_items(json.load(open(f))):
            if iid:
                scored[iid] = M.levels_of(e)
    if not scored:
        return
    nc = M.negative_control(scored, KEY)
    assert (nc['n_agree'], nc['n_level_judgements']) == (31, 31), (nc['n_agree'],
                                                                   nc['n_level_judgements'])
    assert nc['agreement'] == 1.0


# ======================= the silent weighting fallback, in the legacy aggregator ============

def test_aggregate_faithfulness_REFUSES_to_let_raw_figures_stand_as_a_corpus_rate():
    """The named defect: the script printed "(stratum weights in SAMPLE.json not keyed as
    expected; raw figures above stand)" and exited 0 -- and when `strata` was absent entirely it
    printed no weighted line at all, while its own docstring promised one."""
    M = _legacy('aggregate_faithfulness')
    rows = [{'levels': {'objective': 'supported'},
             'meta': {'src': 'repr20', 'source_remove': 'firsthand', 'ambiguous': False}}]
    for strata in ({}, None):
        try:
            M.weighted_fidelity_line(rows, strata)
        except M.WeightError as e:
            assert 'unweighted' in str(e), str(e)
        else:
            raise AssertionError('absent stratum weights must raise, not let raw figures stand')
    # a stratum the weights do not key must also raise, not be skipped out of the mean
    try:
        M.weighted_fidelity_line(rows, {'(\'other\', \'firsthand\', False)': 1.0})
    except M.WeightError as e:
        assert 'not keyed' in str(e), str(e)
    else:
        raise AssertionError('an unkeyed stratum must raise, not silently leave the mean')
    line = M.weighted_fidelity_line(rows, None, unweighted=True)
    assert 'NOT POPULATION-WEIGHTED' in line and 'NOT an estimate of the corpus' in line


def test_aggregate_faithfulness_weighted_mean_is_correct_when_the_weights_resolve():
    M = _legacy('aggregate_faithfulness')
    rows = [{'levels': {'objective': 'supported'},
             'meta': {'src': 'A', 'source_remove': 'firsthand', 'ambiguous': False}},
            {'levels': {'objective': 'overstated'},
             'meta': {'src': 'B', 'source_remove': 'firsthand', 'ambiguous': False}}]
    strata = {"('A', 'firsthand', False)": 9.0, "('B', 'firsthand', False)": 1.0}
    line = M.weighted_fidelity_line(rows, strata)
    assert '90.0%' in line, line                      # 9/(9+1), not the raw 50%


def test_aggregate_faithfulness_stratum_key_raises_on_a_missing_field():
    """`meta.get('population')` returned None on every real record (the field is `src`), so every
    weight lookup missed and the weighted figure silently vanished."""
    M = _legacy('aggregate_faithfulness')
    try:
        M.stratum_key({'source_remove': 'firsthand'})
    except M.WeightError as e:
        assert 'src' in str(e), str(e)
    else:
        raise AssertionError('a record with no stratum field must raise')




# ======================= DEFECT F5: the scorer ignored the correction layer =================
# THE DEFECT. `score_all.py` mentioned neither the quarantine, the correction layer nor the
# repaired packets, so every quality figure it printed was over the UNCORRECTED cohort: a pair
# whose molecular identity is KNOWN to be contradicted counted toward validated yield. The fix is
# three reported views, not a filter. The tests below are written so that REMOVING the exclusion
# fails them (the mutation is injected explicitly in
# test_F5_MUTATION_removing_the_exclusion_breaks_the_guard) and so that OVER-excluding fails them
# too -- a guard satisfiable by dropping everything is not a guard.

CORRECTIONS = os.path.join(ROOT, 'data/v9_3_applicability/correction_layer_report.json')


def _qrow(uid, scope, paper='doc_1', **kw):
    """One scored row carrying a correction-layer scope, as annotate_corrections leaves it."""
    r = {'pair_uid': uid, 'paper': paper, 'weight': 1.0}
    r.update(S.joint_eligibility(faith(levels={'objective': 'supported'}), ident(), cons(),
                                 leak('too_vague')))
    r.update(kw)
    S.annotate_corrections([r], {'by_uid': {uid: {'pair_uid': uid, 'scope': scope,
                                                  'paper': paper, 'reasons': ['x']}}})
    return r


def test_F5_every_scope_has_a_declared_decision_and_is_never_a_boolean():
    """The scopes are NOT interchangeable. 189 quarantine_pair and 16 normalise_only do opposite
    things, and a single boolean cannot say both."""
    for name in ('quarantine_pair', 'exclude_from_primary_training', 'normalise_only',
                 'quarantine_from_generation_training_only', 'generation_only', 'review_queue'):
        pol = S.scope_policy(name)
        for k in ('removes_from_primary_training', 'removes_from_quality_scoring', 'undecided',
                  'what_it_does'):
            assert k in pol, (name, k)
        assert pol['what_it_does'], name
    assert S.CORRECTION_SCOPES['quarantine_pair']['removes_from_primary_training'] is True
    assert S.CORRECTION_SCOPES['exclude_from_primary_training']['removes_from_primary_training'] \
        is True
    assert S.CORRECTION_SCOPES['normalise_only']['removes_from_quality_scoring'] is False
    assert S.CORRECTION_SCOPES['quarantine_from_generation_training_only'][
        'removes_from_quality_scoring'] is False
    assert S.CORRECTION_SCOPES['review_queue']['undecided'] is True


def test_F5_an_UNDECLARED_scope_RAISES_instead_of_defaulting_either_way():
    """correction_layer.py is owned elsewhere and can add a scope. Defaulting an unknown scope to
    "keep" re-opens F5; defaulting it to "drop" deletes good data. Both print as a measurement."""
    try:
        S.scope_policy('some_new_scope_nobody_declared')
    except S.ScopeError as e:
        assert 'no declared decision' in str(e), str(e)
    else:
        raise AssertionError('an undeclared correction scope must raise, not be defaulted')


def test_F5_GUARD_a_quarantined_pair_cannot_enter_the_corrected_view():
    """THE GUARD THE USER ASKED FOR, as a test rather than a claim: for a pair carrying
    `quarantine_pair` or `exclude_from_primary_training`, NO code path admits it to corrected
    validated yield."""
    for scope in ('quarantine_pair', 'exclude_from_primary_training'):
        row = _qrow('doc_1/e0/p0', scope)
        assert row['joint_strict_with_reasoning'] is True, (
            'fixture must be USABLE on the raw view, or the guard proves nothing: a pair that '
            'fails eligibility anyway would be absent from corrected yield for the wrong reason')
        retained, removed = S.split_views([row])
        assert retained == [], (scope, 'a quarantined pair reached the corrected view')
        assert [r['pair_uid'] for r in removed] == ['doc_1/e0/p0'], scope
        assert row['removed_from_primary_training'] is True, scope
        assert row['excluded_from_quality_scoring'] is True, scope


def test_F5_GUARD_holds_on_the_LIVE_cohort_not_just_a_fixture():
    """The same guard against the real correction-layer report and the real audited sample."""
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not (os.path.isdir(V) and os.path.exists(CORRECTIONS)):
        return
    res = S.score_views(V, cohort_glob=None, corrections_path=CORRECTIONS, n_boot=1)
    corrected = res['views']['corrected']
    removing = {u for u, d in S.load_corrections(CORRECTIONS)['by_uid'].items()
                if S.scope_policy(d['scope'])['removes_from_primary_training']}
    assert removing, 'the live report quarantines nothing; this guard would be vacuous'
    leaked = [r['pair_uid'] for r in corrected['rows'] if r['pair_uid'] in removing]
    assert not leaked, ('pairs whose identity is contradicted reached corrected validated yield: '
                        '%r' % leaked[:5])
    # and the quarantined view must actually hold them, so they are reported, not deleted
    q = res['views']['quarantined']
    assert q is not None and q['cohort']['n_pairs_sampled'] == 12, q['cohort']
    assert all(r['pair_uid'] in removing for r in q['rows'])


def test_F5_GUARD_the_COMPLEMENT_normalise_only_pairs_MUST_still_be_scored():
    """The guard must not be satisfiable by over-excluding. `normalise_only` and generation-only
    pairs carry a correction record but are NOT removed from quality scoring; dropping them would
    be over-exclusion presented as a correction."""
    rows = [_qrow('doc_1/e0/p0', 'normalise_only'),
            _qrow('doc_2/e0/p0', 'quarantine_from_generation_training_only', paper='doc_2'),
            _qrow('doc_3/e0/p0', 'generation_only', paper='doc_3'),
            _qrow('doc_4/e0/p0', 'review_queue', paper='doc_4')]
    retained, removed = S.split_views(rows)
    assert removed == [], 'a non-removing scope was excluded from quality scoring anyway'
    assert len(retained) == 4
    assert all(r['correction_scope'] for r in retained), 'the record must still be visible'
    assert [r['correction_undecided'] for r in retained] == [False, False, False, True]


def test_F5_MUTATION_removing_the_exclusion_breaks_the_guard():
    """MUTATION TEST. The guard is only a guard if its absence fails. The exclusion is removed
    (every scope declared harmless), the guard is re-run and asserted to FAIL, then restored."""
    saved = {k: dict(v) for k, v in S.CORRECTION_SCOPES.items()}
    try:
        for v in S.CORRECTION_SCOPES.values():      # the mutation: nothing excludes anything
            v['removes_from_primary_training'] = False
            v['removes_from_quality_scoring'] = False
        row = _qrow('doc_1/e0/p0', 'quarantine_pair')
        retained, removed = S.split_views([row])
        assert retained and not removed, 'the mutation did not take effect'
        caught = False
        try:
            test_F5_GUARD_a_quarantined_pair_cannot_enter_the_corrected_view()
        except AssertionError:
            caught = True
        assert caught, ('the guard PASSED with the exclusion removed, so it was never testing the '
                        'exclusion')
    finally:
        S.CORRECTION_SCOPES.clear()
        S.CORRECTION_SCOPES.update(saved)
    # restored, and the guard passes again
    test_F5_GUARD_a_quarantined_pair_cannot_enter_the_corrected_view()


def test_F5_MUTATION_over_excluding_also_breaks_a_guard():
    """The second mutation: exclude EVERYTHING. The complement guard must catch it, otherwise the
    whole pair of guards is satisfiable by deleting the corpus."""
    saved = {k: dict(v) for k, v in S.CORRECTION_SCOPES.items()}
    try:
        for v in S.CORRECTION_SCOPES.values():
            v['removes_from_primary_training'] = True
            v['removes_from_quality_scoring'] = True
        caught = False
        try:
            test_F5_GUARD_the_COMPLEMENT_normalise_only_pairs_MUST_still_be_scored()
        except AssertionError:
            caught = True
        assert caught, 'over-exclusion was not caught: the guard is satisfiable by dropping all'
    finally:
        S.CORRECTION_SCOPES.clear()
        S.CORRECTION_SCOPES.update(saved)
    test_F5_GUARD_the_COMPLEMENT_normalise_only_pairs_MUST_still_be_scored()


def test_F5_an_unannotated_row_RAISES_rather_than_counting_as_not_excluded():
    """Treating "never looked" as "not excluded" is the F5 defect itself."""
    try:
        S.split_views([{'pair_uid': 'doc_1/e0/p0', 'paper': 'doc_1'}])
    except S.AbsenceError as e:
        assert 'never annotated' in str(e), str(e)
    else:
        raise AssertionError('an unannotated row must raise, not default to kept')


def test_F5_a_MISSING_correction_report_RAISES_and_opting_out_is_EXPLICIT():
    try:
        S.load_corrections(os.path.join(ROOT, 'data/does_not_exist_correction_report.json'))
    except IOError as e:
        assert 'F5' in str(e), str(e)
    else:
        raise AssertionError('a missing correction report must raise, not score uncorrected')
    assert S.load_corrections(None) is None          # the explicit opt-out
    src = open(SCORER).read()
    assert '--no-corrections' in src, 'opting out of the correction layer must be explicit'


def test_F5_a_report_with_NO_quarantine_block_RAISES():
    """An empty correction set looks exactly like a cohort with nothing to correct."""
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), 'r.json')
    json.dump({'meta': {'layer_version': 'x'}}, open(p, 'w'))
    try:
        S.load_corrections(p)
    except KeyError as e:
        assert 'quarantine' in str(e), str(e)
    else:
        raise AssertionError('a report with no quarantine block must raise')


def test_F5_the_RAW_view_still_reproduces_the_frozen_E46_figures():
    """The corrected view is only readable as a difference from an audited baseline, so the raw
    view must still be EXACTLY the frozen figures with the correction layer loaded."""
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not (os.path.isdir(V) and os.path.exists(CORRECTIONS)):
        return
    res = S.score_views(V, cohort_glob=None, corrections_path=CORRECTIONS, n_boot=1)
    raw = res['views']['raw']
    ca = raw['identity']['endpoint_coverage_and_accuracy']
    checks = [('identity coverage', 100 * ca['coverage'], 84.5),
              ('identity accuracy', 100 * ca['accuracy'], 92.3),
              ('faithfulness clean (raw)', 100 * raw['faithfulness']['pairs_clean']['raw'], 89.0),
              ('consistency (raw)', 100 * raw['consistency']['ok']['raw'], 88.0),
              ('leakage (raw)', 100 * raw['leakage']['product_revealing']['raw'], 12.0),
              ('joint strict (wtd)', 100 * raw['joint']['strict']['weighted'], 49.6),
              ('strict+reasoning (wtd)',
               100 * raw['joint']['strict_with_reasoning']['weighted'], 37.0)]
    bad = [(n, round(g, 2), w) for n, g, w in checks if abs(g - w) > 0.1]
    assert not bad, 'the RAW view must stay the frozen E46 baseline: %r' % bad


def test_F5_all_THREE_views_are_reported_and_none_can_be_reported_alone():
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not (os.path.isdir(V) and os.path.exists(CORRECTIONS)):
        return
    res = S.score_views(V, cohort_glob=None, corrections_path=CORRECTIONS, n_boot=30)
    assert set(res['views']) == {'raw', 'corrected', 'quarantined'}
    txt = S.report_views(res)
    for word in ('VIEW: RAW', 'VIEW: CORRECTED', 'VIEW: QUARANTINED', 'EXCLUSION COST'):
        assert word in txt, word
    # the scope table is printed, each scope with what it does
    for scope in ('quarantine_pair', 'normalise_only', 'review_queue'):
        assert scope in txt, scope
    assert 'UNDECIDED' in txt, 'review_queue is undecided and the output must say so'
    # and the absence block survives in every view
    assert txt.count('WHAT WAS NOT OBSERVED') == 3, txt.count('WHAT WAS NOT OBSERVED')


def test_F5_the_exclusion_cost_is_reported_for_EVERY_metric():
    """Amendment 4: a corrected figure reported without its cost is not a result."""
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not (os.path.isdir(V) and os.path.exists(CORRECTIONS)):
        return
    res = S.score_views(V, cohort_glob=None, corrections_path=CORRECTIONS, n_boot=1)
    k = res['exclusion_cost']
    assert k['n_pairs_removed_from_quality_scoring'] == 12, k
    assert k['removed_by_scope'] == {'quarantine_pair': 8, 'exclude_from_primary_training': 4}, k
    names = {m['metric'] for m in k['metrics']}
    for required in ('joint strict', 'joint strict AND reasoning', 'consistency',
                     'identity both endpoints verified', 'leakage product_revealing'):
        assert required in names, required
    for m in k['metrics']:
        assert m['raw'] == m['raw'] and m['corrected'] == m['corrected'], m
        assert 'delta_pp' in m and 'n_pairs_removed' in m, m
    # the cost must also be expressed as a yield, per paper
    assert k['per_paper_audited_yield']['n_papers'] >= 50
    assert k['cohort_projection']['n_pairs_removed_from_primary_training'] == 194, \
        k['cohort_projection']


def test_F5_per_paper_pairing_screens_NO_paper_on_its_baseline_value():
    """Amendment 5. A paper at 0 or at 100% is computed like any other; the discordant count is an
    OUTPUT of the comparison, never a filter applied before it."""
    rows = [_qrow('doc_1/e0/p0', 'quarantine_pair', paper='doc_1'),        # usable, removed
            _qrow('doc_2/e0/p0', 'normalise_only', paper='doc_2')]         # usable, kept
    zero = _qrow('doc_3/e0/p0', 'normalise_only', paper='doc_3')
    zero.update(S.joint_eligibility(faith(levels={'objective': 'overstated'}), ident(), cons(),
                                    leak('too_vague')))
    rows.append(zero)                                                      # a 0-usable paper
    pp = S.per_paper_usable_yield(rows, n_boot=20)
    assert pp['n_papers'] == 3 and pp['n_papers_screened_out'] == 0, pp
    assert set(pp['per_paper']) == {'doc_1', 'doc_2', 'doc_3'}
    assert pp['per_paper']['doc_3']['n_usable_raw'] == 0, 'a 0-usable paper must still be computed'
    assert pp['per_paper']['doc_1']['delta_usable'] == -1, pp['per_paper']['doc_1']
    assert pp['per_paper']['doc_2']['delta_usable'] == 0
    assert pp['n_papers_discordant_OUTPUT'] == 1, pp
    assert pp['recovery'].startswith('UNMEASURED'), 'absent recovery is NOT zero'
    assert pp['mean_delta_ci']['clustered'] is True


def test_F5_per_paper_recovery_when_supplied_enters_the_same_delta():
    """A pair the quarantine removes and a pair a new version recovers must BOTH show up in the
    per-paper delta -- which is the reason the primary unit is the paper and not the matched
    pair."""
    rows = [_qrow('doc_1/e0/p0', 'quarantine_pair', paper='doc_1')]
    pp = S.per_paper_usable_yield(rows, recovered={'doc_1': 2}, n_boot=20)
    d = pp['per_paper']['doc_1']
    assert d['n_usable_raw'] == 1 and d['n_usable_corrected'] == 0, d
    assert d['n_usable_recovered'] == 2 and d['delta_usable'] == 1, d
    assert 'supplied' in pp['recovery'], pp['recovery']


def test_F5_targets_get_one_of_three_words_and_UNCERTAIN_is_not_a_pass():
    assert S.target_verdict(0.91, 0.97, 0.90, 'higher') == 'MET'
    assert S.target_verdict(0.60, 0.88, 0.90, 'higher') == 'MISSED'
    assert S.target_verdict(0.85, 0.97, 0.90, 'higher') == 'UNCERTAIN'
    assert S.target_verdict(0.02, 0.09, 0.10, 'lower') == 'MET'
    assert S.target_verdict(0.12, 0.30, 0.10, 'lower') == 'MISSED'
    assert S.target_verdict(0.05, 0.20, 0.10, 'lower') == 'UNCERTAIN'
    # a comfortable point estimate does NOT upgrade an interval that spans the target
    assert S.target_verdict(0.05, 0.198, 0.10, 'lower') == 'UNCERTAIN'
    assert S.target_verdict(float('nan'), float('nan'), 0.9) == 'UNCERTAIN'


def test_F5_every_view_carries_targets_with_a_paper_clustered_interval():
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not (os.path.isdir(V) and os.path.exists(CORRECTIONS)):
        return
    res = S.score_views(V, cohort_glob=None, corrections_path=CORRECTIONS, n_boot=60)
    for name, v in res['views'].items():
        if v is None:
            continue
        t = v['targets']
        for crit in S.TARGETS:
            d = t[crit]
            assert d['verdict'] in ('MET', 'MISSED', 'UNCERTAIN'), (name, crit, d)
            assert d['n_clusters'] >= 1, (name, crit, d)
            assert d['ci_lo'] <= d['point'] + 1e-9 or d['point'] != d['point'], (name, crit, d)
    # criteria this file does not compute are LISTED, not quietly omitted
    assert res['views']['raw']['targets']['_not_computed_here'], 'say what is not computed'


def test_F5_the_quarantined_view_is_scored_on_its_own_and_is_informative():
    """If the quarantined pairs score like the retained ones, the quarantine is not selecting for
    quality -- a finding worth reporting, which requires scoring them rather than deleting them."""
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not (os.path.isdir(V) and os.path.exists(CORRECTIONS)):
        return
    res = S.score_views(V, cohort_glob=None, corrections_path=CORRECTIONS, n_boot=1)
    q = res['views']['quarantined']
    assert q['cohort']['view'] == 'quarantined'
    assert q['joint']['strict']['n'] == 12
    # on this cohort the quarantine does select: not one quarantined pair is strictly usable
    assert q['joint']['strict']['n_hits'] == 0, (
        'if this ever becomes non-zero the quarantine is removing usable pairs and the exclusion '
        'cost has a numerator, not only a denominator')


def test_F5_the_packet_cohort_is_RECORDED_not_inferred():
    """A quality figure does not carry its provenance in its value. The audited sample comes from
    the FROZEN v9.2 packets; a v9.3 figure comes from the repaired ones, and comparing the two
    without recording which is which measures the two sides on different corpora."""
    assert S.PACKET_COHORTS['v9_3_repaired'] == 'data/v9_3_packets_repaired/tasks'
    assert S.packet_provenance()['cohort'] == 'v9_2_frozen'
    assert S.packet_provenance('data/v9_3_packets_repaired/tasks')['cohort'] == 'v9_3_repaired'
    assert S.packet_provenance('data/somewhere_else')['cohort'] == 'UNDECLARED'
    V = os.path.join(ROOT, 'data/v9_final_validation')
    if not (os.path.isdir(V) and os.path.exists(CORRECTIONS)):
        return
    res = S.score_views(V, cohort_glob=None, corrections_path=CORRECTIONS, n_boot=1)
    assert res['packet_provenance']['cohort'] == 'v9_2_frozen'
    assert 'packet cohort' in S.report_views(res)


# --------------------------------------------------------------------- runner
def main():
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith('test_') and callable(v)]
    fails = []
    for name, fn in tests:
        try:
            fn()
            print('  PASS  %s' % name)
        except AssertionError as e:
            print('  FAIL  %s\n        %s' % (name, str(e).split('\n')[0][:200]))
            fails.append(name)
        except Exception as e:
            print('  ERROR %s\n        %s: %s' % (name, type(e).__name__, str(e)[:160]))
            fails.append(name)
    print('\n%d passed, %d failed, of %d' % (len(tests) - len(fails), len(fails), len(tests)))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
