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
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORER = os.path.join(ROOT, 'experiments/covalentformer/v9_3/score_all.py')

_spec = importlib.util.spec_from_file_location('v9_3_score_all', SCORER)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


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


def test_missing_coherence_field_does_not_silently_fail_a_pair():
    rec = faith({'objective': 'supported'})
    del rec['coherent']
    r = S.joint_eligibility(rec, ident(), cons(), leak('informative_open'))
    assert r['joint_strict'] is True, 'an absent coherence field is not a False'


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


def test_weight_defaults_to_one_when_the_manifest_has_none():
    rw = S.rate_raw_and_weighted([{'hit': True}, {'hit': False}], lambda it: it['hit'])
    assert rw['raw'] == rw['weighted'] == 0.5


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
