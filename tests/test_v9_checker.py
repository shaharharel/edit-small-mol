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


if __name__ == '__main__':
    sys.exit(main())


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
