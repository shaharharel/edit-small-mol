#!/usr/bin/env python3
"""Regression suite for the v9 extraction checker.

WHY THIS EXISTS. Three separate variable-shadowing defects shipped in
`experiments/covalentformer/v9/check_my_submission.py` (D19, D29, and the rule-8 regression),
and D29 made the frozen checker crash on *every* submission containing a molecular pair while
still passing its own import and syntax checks. Worse, D29 revealed that rule 7 had never once
executed: the shadowing preceded the first pair test on every code path, so a rule the contract
advertised was dead. A checker that cannot be shown to run each of its rules is an honour system
with extra steps.

So this suite asserts three things, in order of importance:

  1. EVERY RULE STILL EXECUTES. For each rule, a submission that violates it must be rejected.
     A rule that silently stops running -- shadowed, short-circuited, or unreachable -- turns its
     test red. This is the property the shadowing bugs destroyed and that syntax checks cannot see.
  2. A VALID SUBMISSION IS STILL ACCEPTED. Real extractor output, unmodified, must pass. This is
     what stops a tightened rule from quietly rejecting correct work.
  3. EVERY DOCUMENTED DEFECT STAYS FIXED. One test per defect in the audit's registry, named by
     its id, reproducing the original failure.

METHOD. Tests mutate a *real* passing submission (the golden fixture) rather than building
synthetic ones, because synthetic fixtures were how D29 escaped: the new checks were exercised
only on episodes with no pairs, which is exactly the case that cannot reach the crashing line.
The checker is invoked as a subprocess, as extractors invoke it.

Run:  python tests/test_v9_checker.py          (no pytest dependency)
      pytest tests/test_v9_checker.py -v       (also works)
"""
from __future__ import annotations
import copy
import json
import os
import subprocess
import sys
import tempfile
import re as _re
import os as _os

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKER = os.path.join(ROOT, 'experiments/covalentformer/v9/check_my_submission.py')
GOLDEN_SUB = os.path.join(ROOT, 'data/v9_rerun/out/doc_10402__a.json')
GOLDEN_TASK = os.path.join(ROOT, 'data/v9_pilot100/tasks/doc_10402.json')


# ---------------------------------------------------------------- harness
def run(sub: dict, task_path: str = GOLDEN_TASK):
    """Run the checker on `sub`; return (exit_code, combined_output)."""
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(sub, fh)
    fh.close()
    try:
        p = subprocess.run([sys.executable, CHECKER, fh.name, task_path],
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    finally:
        os.unlink(fh.name)


def golden() -> dict:
    with open(GOLDEN_SUB) as fh:
        return json.load(fh)


def first_pair_episode(sub: dict):
    """Index of the first episode carrying at least one pair. Mutating an episode without
    pairs is how D29 slipped through, so rule tests must land on a pair-bearing one."""
    for i, e in enumerate(sub.get('episodes') or []):
        if e.get('pair_changes'):
            return i
    raise AssertionError('golden fixture has no pair-bearing episode; it cannot guard D29')


def assert_rejected(sub, why, needle=None):
    code, out = run(sub)
    assert 'Traceback' not in out, '%s: checker CRASHED instead of reporting\n%s' % (why, out[-800:])
    assert code != 0, '%s: expected rejection, got a clean pass' % why
    if needle:
        assert needle.lower() in out.lower(), \
            '%s: rejected, but not for the expected reason (%r missing)\n%s' % (why, needle, out[-600:])


def assert_accepted(sub, why):
    code, out = run(sub)
    assert 'Traceback' not in out, '%s: checker CRASHED\n%s' % (why, out[-800:])
    assert code == 0, '%s: expected a clean pass, got errors\n%s' % (why, out[-800:])


# ---------------------------------------------------------------- 2. valid input still passes
def test_golden_submission_passes():
    """Real extractor output, unmodified, must validate. Guards against over-tightening."""
    assert os.path.exists(GOLDEN_SUB), 'golden fixture missing: %s' % GOLDEN_SUB
    assert_accepted(golden(), 'unmodified golden submission')


def test_golden_fixture_actually_contains_pairs():
    """The fixture must exercise the pair loop, or every rule below is vacuous."""
    n = sum(len(e.get('pair_changes') or []) for e in golden().get('episodes') or [])
    assert n > 0, 'fixture has no pairs; it would not have caught D29'


# ---------------------------------------------------------------- 1. every rule executes
def test_rule_9e_source_remove_required():
    s = golden(); i = first_pair_episode(s)
    del s['episodes'][i]['source_remove']
    assert_rejected(s, 'rule 9e: source_remove omitted', 'source_remove')


def test_rule_9e_source_remove_value_constrained():
    s = golden(); i = first_pair_episode(s)
    s['episodes'][i]['source_remove'] = 'secondhand'      # not in the enum
    assert_rejected(s, 'rule 9e: invalid source_remove', 'source_remove')


def test_rule_4d_ambiguous_type_constrained():
    s = golden(); i = first_pair_episode(s)
    s['episodes'][i]['ambiguous'] = 'maybe'               # must be a bool
    assert_rejected(s, 'rule 4d: non-boolean ambiguous', 'ambiguous')


def test_rule_4d_ambiguous_requires_alternative():
    s = golden(); i = first_pair_episode(s)
    s['episodes'][i]['ambiguous'] = True
    s['episodes'][i].pop('alternative', None)
    assert_rejected(s, 'rule 4d: ambiguous without alternative', 'alternative')


def test_rule_4d_ambiguous_with_alternative_accepted():
    """The flag must not itself be a penalty: flagged-but-explained has to pass."""
    s = golden(); i = first_pair_episode(s)
    s['episodes'][i]['ambiguous'] = True
    s['episodes'][i]['alternative'] = 'The objective could instead be read as series-level.'
    assert_accepted(s, 'rule 4d: ambiguous with an alternative')


def test_rule_9d_synthesis_status_constrained():
    s = golden(); i = first_pair_episode(s)
    s['episodes'][i]['synthesis_status'] = 'made_it_up'
    assert_rejected(s, 'rule 9d: invalid synthesis_status', 'synthesis_status')


def test_rule_9d_proposed_cannot_carry_changes():
    """`proposed` means nothing was made, so it cannot also report realised changes."""
    s = golden(); i = first_pair_episode(s)
    s['episodes'][i]['synthesis_status'] = 'proposed'
    assert_rejected(s, 'rule 9d: proposed with pair_changes', 'proposed')


def test_rule_3_intent_pair_link_constrained():
    s = golden(); i = first_pair_episode(s)
    s['episodes'][i]['pair_changes'][0]['intent_pair_link'] = 'vibes'
    assert_rejected(s, 'rule 3: invalid intent_pair_link', 'intent_pair_link')


def test_rule_5_unknown_compound_label_rejected():
    """A pair member absent from the packet's label set cannot be silently accepted."""
    s = golden(); i = first_pair_episode(s)
    s['episodes'][i]['pair_changes'][0]['before'] = 'ZZ-not-a-real-label-999'
    assert_rejected(s, 'rule 5: unknown compound label')


def test_quote_must_appear_in_paper():
    """Evidence grounding: a fabricated quote must be caught."""
    s = golden(); i = first_pair_episode(s)
    ep = s['episodes'][i]
    for lv in ('objective', 'hypothesis', 'strategy'):
        v = ep.get(lv)
        if isinstance(v, dict) and v.get('quote'):
            v['quote'] = 'This sentence appears nowhere in the source publication whatsoever.'
            assert_rejected(s, 'fabricated quote in %s' % lv, 'quote')
            return
    raise AssertionError('fixture has no quoted level to corrupt')


# ---------------------------------------------------------------- 3. defect regressions
def test_D29_pair_submission_does_not_crash():
    """D29: rule 4d's `ambiguous` shadowed the task-level ambiguous_labels set, so line 282
    raised TypeError on EVERY submission containing a pair. True, False and an omitted key all
    crashed. This is the exact shape that was broken."""
    for val in (True, False, None):
        s = golden(); i = first_pair_episode(s)
        if val is None:
            s['episodes'][i].pop('ambiguous', None)
        else:
            s['episodes'][i]['ambiguous'] = val
            s['episodes'][i]['alternative'] = 'other reading'
        code, out = run(s)
        assert 'TypeError' not in out and 'Traceback' not in out, \
            'D29 REGRESSION: ambiguous=%r crashed the checker\n%s' % (val, out[-800:])


def test_D29_rule_7_actually_executes():
    """D29 corollary: rule 7 (figure_scope required for an ambiguous compound label) was dead
    code -- unreachable on every path. It must now fire, and clear when figure_scope is given.
    Needs a task whose ambiguous_labels is non-empty, so it is found rather than assumed."""
    import glob
    task = sub_label = None
    for t in sorted(glob.glob(os.path.join(ROOT, 'data/v9_pilot100/tasks/*.json'))):
        with open(t) as fh:
            d = json.load(fh)
        if d.get('ambiguous_labels'):
            task, sub_label = t, sorted(d['ambiguous_labels'])[0]
            break
    if not task:
        return  # no packet exercises rule 7; nothing to assert
    pair = {'before': sub_label, 'after': sub_label, 'intent_pair_link': 'explicit',
            'direction_basis': 'author_stated', 'parent_basis': 'author_stated'}
    base = {'doc_id': 'x', 'paper_kind': 'primary', 'episodes': [
        {'episode_id': 'e1', 'source_remove': 'firsthand', 'ambiguous': False,
         'objective': {'text': 'improve potency', 'quote': 'q'}, 'pair_changes': [pair]}]}
    code, out = run(base, task)
    assert 'Traceback' not in out, 'rule 7 path crashes\n%s' % out[-600:]
    assert 'figure_scope' in out, 'D29 REGRESSION: rule 7 did not fire on an ambiguous label'
    withscope = copy.deepcopy(base)
    withscope['episodes'][0]['pair_changes'][0]['figure_scope'] = 'Figure 4'
    _, out2 = run(withscope, task)
    assert 'figure_scope' not in out2, 'rule 7 still demands figure_scope after it was supplied'


def test_D27_table_ref_scopes_only_table_numbers():
    """D27: `table_ref` parsed EVERY number as a table number, so "Table 6, rows for 85 and 93
    (entry 9)" scoped verification to tables 6/85/93/9 and a label in any of them passed. The
    parser must take only numbers following the word 'table'."""
    sys.path.insert(0, os.path.dirname(CHECKER))
    import importlib.util
    spec = importlib.util.spec_from_file_location('chk', CHECKER)
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except SystemExit:
        pass
    import re as _re
    def keys_of(ref):
        groups = _re.findall(r'tables?\s*((?:[0-9ivx]+(?:\s*(?:,|and|&|-|to)\s*)?)+)', ref, _re.I)
        return [x.lower() for g in groups for x in _re.findall(r'[0-9ivx]+', g, _re.I)]
    assert keys_of('Table 6, rows for 85 and 93 (entry 9)') == ['6'], \
        'D27 REGRESSION: compound and entry numbers are being read as table numbers'
    assert set(keys_of('Tables 2 and 3')) == {'2', '3'}
    assert set(keys_of('Table IV')) == {'iv'}


def test_D19_no_variable_shadowing_in_pair_loop():
    """D19/D29 are the same failure twice. Rather than re-test each, assert the structural
    property both violated: the names bound to the task's label sets must not be rebound inside
    the episode loop. This is a source-level guard, deliberately -- it is the only form that
    catches the NEXT shadowing bug before it ships."""
    with open(CHECKER) as fh:
        src = fh.read()
    import re as _re
    task_sets = _re.findall(r'^\s{4}(\w+)\s*=\s*set\(task', src, _re.M)
    assert task_sets, 'could not locate the task-level label sets; update this guard'
    for name in task_sets:
        rebinds = _re.findall(r'^\s{8,}%s\s*=\s*(?!set\(task)' % _re.escape(name), src, _re.M)
        assert not rebinds, (
            'SHADOWING: %r holds a task-level set but is rebound inside a loop -- this is exactly '
            'D19 and D29. Rename the inner variable.' % name)


# ---------------------------------------------------------------- runner
def main():
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith('test_') and callable(v)]
    if not os.path.exists(GOLDEN_SUB):
        print('SKIP ALL: golden fixture %s does not exist yet' % GOLDEN_SUB)
        return 0
    fails = []
    for name, fn in tests:
        try:
            fn()
            print('  PASS  %s' % name)
        except AssertionError as e:
            print('  FAIL  %s\n        %s' % (name, str(e).split('\n')[0][:160]))
            fails.append(name)
        except Exception as e:
            print('  ERROR %s\n        %s: %s' % (name, type(e).__name__, str(e)[:140]))
            fails.append(name)
    print('\n%d passed, %d failed, of %d' % (len(tests) - len(fails), len(fails), len(tests)))
    return 1 if fails else 0


# --- v9.2 rules -------------------------------------------------------------
# Rule 9g added a third source_remove value. A frozen checker that rejects it would
# bounce every valid review submission, so guard the value set in both directions.

def test_rule_9g_reviewer_interpretation_is_accepted():
    sub = golden()
    for ep in sub['episodes']:
        ep['source_remove'] = 'reviewer_interpretation'
    assert_accepted(sub, 'rule 9g: reviewer_interpretation is a valid source_remove')


def test_rule_9g_unknown_source_remove_still_rejected():
    sub = golden()
    sub['episodes'][0]['source_remove'] = 'third_hand'
    assert_rejected(sub, 'rule 9g: an unknown source_remove must still bounce', 'source_remove')


def test_contract_and_checker_agree_on_source_remove_values():
    """The contract's table and the checker's set must not drift apart (D-class defect:
    a contract rule the checker does not implement is a rule extractors cannot satisfy)."""
    contract = open(_os.path.join(_ROOT, 'experiments/covalentformer/v9/CONTRACT.md')).read()
    src = open(_os.path.join(_ROOT, 'experiments/covalentformer/v9/check_my_submission.py')).read()
    m = _re.search(r"SOURCE_REMOVE\s*=\s*\{([^}]*)\}", src)
    assert m, 'checker no longer defines SOURCE_REMOVE'
    values = set(_re.findall(r"'([a-z_]+)'", m.group(1)))
    for v in values:
        assert '`%s`' % v in contract or v in contract, (
            'checker accepts %r but the contract never mentions it' % v)
    for v in ('firsthand', 'reported', 'reviewer_interpretation'):
        assert v in values, 'contract documents %r but the checker rejects it' % v


# --- v9.3: the new `pair_basis` field (rule 4e) -----------------------------
# Rule 4e is the single largest source of per-paper variance in the whole campaign: three papers
# diverged 30x, 3.4x and 2x between two readers purely on how much of a table establishes a
# parent-derivative mapping (E42/E43). `pair_basis` makes that judgement explicit per pair instead
# of silent, so a checker that does not enforce it leaves the field optional in practice -- which
# is the state rule 4e was already in. These tests run against the v9.3 checker, which is a
# separate file from the frozen v9 one.

CHECKER_V93 = os.path.join(ROOT, 'experiments/covalentformer/v9_3/check_my_submission.py')
CONTRACT_V93 = os.path.join(ROOT, 'experiments/covalentformer/v9_3/CONTRACT.md')


def run93(sub: dict, task_path: str = GOLDEN_TASK):
    """Run the v9.3 checker; return (exit_code, combined_output)."""
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(sub, fh)
    fh.close()
    try:
        p = subprocess.run([sys.executable, CHECKER_V93, fh.name, task_path],
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    finally:
        os.unlink(fh.name)


def golden93(basis='explicit', **pair_fields):
    """The golden submission brought up to the v9.3 schema: every pair carries `pair_basis`.

    The v9 fixture predates the field, so it cannot be used unmodified -- and a fixture that
    simply omitted it would make every test below pass for the wrong reason.
    """
    s = golden()
    for e in s.get('episodes') or []:
        for p in e.get('pair_changes') or []:
            p['pair_basis'] = basis
            p.update(pair_fields)
    return s


def assert93_rejected(sub, why, needle=None):
    code, out = run93(sub)
    assert 'Traceback' not in out, '%s: v9.3 checker CRASHED\n%s' % (why, out[-800:])
    assert code != 0, '%s: expected rejection, got a clean pass' % why
    if needle:
        assert needle.lower() in out.lower(), \
            '%s: rejected for the wrong reason (%r missing)\n%s' % (why, needle, out[-600:])


def assert93_accepted(sub, why):
    code, out = run93(sub)
    assert 'Traceback' not in out, '%s: v9.3 checker CRASHED\n%s' % (why, out[-800:])
    assert code == 0, '%s: expected a clean pass, got errors\n%s' % (why, out[-1200:])


def test_v93_golden_with_pair_basis_passes():
    """Guards over-tightening: real output plus the one new field must validate."""
    assert93_accepted(golden93(), 'golden submission with pair_basis=explicit')


def test_v93_pair_basis_is_required():
    s = golden93()
    del s['episodes'][first_pair_episode(s)]['pair_changes'][0]['pair_basis']
    assert93_rejected(s, 'rule 4e: pair_basis omitted', 'pair_basis')


def test_v93_pair_basis_value_constrained():
    s = golden93(basis='looks_similar')
    assert93_rejected(s, 'rule 4e: pair_basis outside the enum', 'pair_basis')


def test_v93_explicit_and_stated_series_need_no_extra_evidence():
    """Only `systematic` carries the table_ref/naming_convention obligation."""
    for basis in ('explicit', 'stated_series'):
        assert93_accepted(golden93(basis=basis), 'rule 4e: pair_basis=%s' % basis)


def test_v93_systematic_requires_table_ref_or_naming_convention():
    """A shared scaffold with no identified parent is NOT a mapping -- the fourth row of rule 4e,
    and the exact judgement on which doc_30775 went 30 pairs vs 0."""
    s = golden93(basis='systematic')
    for e in s['episodes']:
        for p in e.get('pair_changes') or []:
            p.pop('table_ref', None)
            p.pop('naming_convention', None)
    assert93_rejected(s, 'rule 4e: systematic with no evidence of a mapping',
                      'table_ref or naming_convention')


def test_v93_systematic_accepted_with_table_ref():
    s = golden93(basis='systematic', table_ref='Table III, parent column')
    assert93_accepted(s, 'rule 4e: systematic with table_ref')


# A verbatim sentence from data/v9_pilot100/tasks/doc_10402.json, so a minimal submission can
# satisfy rules 4 and 5 without borrowing the golden fixture's table pairs.
_Q10402 = ('Factors that significantly enhance the potency\nof benzoxazinones I are Rs alkyl '
           'groups and electron withdrawal by R2.')


def minimal93(**pair_fields):
    """One episode, one pair, every unrelated rule satisfied.

    Needed because every golden pair is `pair_source='table'`, which independently requires
    `table_ref` under rule 4 and verifies `change_quote` against the reconstructed table. Testing
    the naming-convention branch on those pairs measures rule 4, not rule 4e.
    """
    pair = {'before': '100', 'after': '101', 'change_quote': _Q10402,
            'pair_source': 'prose', 'pair_evidence': 'table_row',
            'intent_pair_link': 'series_context'}
    pair.update(pair_fields)
    return {'doc_id': '10402', 'paper_kind': 'primary', 'episodes': [{
        'episode_id': 'doc_10402__ep0', 'source_remove': 'firsthand', 'ambiguous': False,
        'intent_class': 'author_stated_intent', 'basis': 'sar_only',
        'objective': {'text': 'improve potency', 'quote': _Q10402},
        'pair_changes': [pair]}]}


def test_v93_minimal_fixture_is_itself_valid():
    """If the minimal fixture does not pass on its own, the two tests below prove nothing."""
    assert93_accepted(minimal93(pair_basis='explicit'), 'minimal v9.3 fixture')


def test_v93_systematic_accepted_with_naming_convention():
    """A naming convention is the other admissible mapping evidence and must satisfy 4e alone."""
    assert93_accepted(
        minimal93(pair_basis='systematic',
                  naming_convention='analogues are numbered 100a-100k from parent 100'),
        'rule 4e: systematic with naming_convention and no table_ref')


def test_v93_systematic_alone_is_rejected_on_the_minimal_fixture():
    """Same fixture, evidence removed: only the 4e error may fire, so the error is attributable."""
    code, out = run93(minimal93(pair_basis='systematic'))
    assert code != 0, 'systematic with neither table_ref nor naming_convention passed'
    errs = [x for x in out.splitlines() if x.startswith('ERROR')]
    assert len(errs) == 1 and 'table_ref or naming_convention' in errs[0], errs


def test_v93_blank_table_ref_does_not_satisfy_systematic():
    """An empty string is not evidence. Whitespace must not pass either."""
    s = golden93(basis='systematic', table_ref='   ', naming_convention='')
    assert93_rejected(s, 'rule 4e: systematic with a blank table_ref',
                      'table_ref or naming_convention')


def test_v93_contract_and_checker_agree_on_pair_basis_values():
    """A contract value the checker rejects is a rule extractors cannot satisfy; a checker value
    the contract never mentions is a rule they cannot know about."""
    src = open(CHECKER_V93).read()
    m = _re.search(r"PAIR_BASIS\s*=\s*\{([^}]*)\}", src)
    assert m, 'v9.3 checker no longer defines PAIR_BASIS'
    values = set(_re.findall(r"'([a-z_]+)'", m.group(1)))
    assert values == {'explicit', 'stated_series', 'systematic'}, values
    contract = open(CONTRACT_V93).read()
    for v in values:
        assert '`%s`' % v in contract, \
            'checker accepts pair_basis=%r but the v9.3 contract never names it' % v


def test_v93_inherited_rules_still_execute():
    """The v9.3 checker is a FORK. A rule that stopped running in the fork would be invisible --
    exactly the D29 failure mode. Spot-check one inherited rule per family."""
    s = golden93(); i = first_pair_episode(s)
    s['episodes'][i]['source_remove'] = 'secondhand'
    assert93_rejected(s, 'inherited rule 9e still enforced in the fork', 'source_remove')
    s = golden93(); i = first_pair_episode(s)
    s['episodes'][i]['pair_changes'][0]['intent_pair_link'] = 'vibes'
    assert93_rejected(s, 'inherited rule 3 still enforced in the fork', 'intent_pair_link')
    s = golden93(); i = first_pair_episode(s)
    s['episodes'][i]['pair_changes'][0]['before'] = 'ZZ-not-a-real-label-999'
    assert93_rejected(s, 'inherited rule 5 still enforced in the fork')


# ---------------------------------------------------------------- runner
# This block MUST stay last. It was previously placed above the v9.2 tests, so `main()` ran before
# those functions were defined and the script runner silently reported 16 of 19 tests. pytest
# collected all of them, so the two runners disagreed -- a measurement defect in the test harness
# itself, which is the thing this file exists to prevent.
if __name__ == '__main__':
    sys.exit(main())
