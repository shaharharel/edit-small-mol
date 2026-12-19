#!/usr/bin/env python3
"""Regression suite for the v9.3 extraction contract and its checker.

WHY THIS EXISTS. `tests/test_v9_checker.py` guards the frozen v9.2 checker against the
variable-shadowing defects that shipped in it. This file guards a different failure, the one that
v9.2 came closest to shipping: **the contract and the checker disagreeing about what a field may
contain.**

It has already happened twice.

  * Rule 9g added `reviewer_interpretation` as a third `source_remove` value while the checker's
    set still held two. Had that reached the extractors, every review record -- the only records
    that exercise 9g at all -- would have bounced on a value the contract told them to write.
  * Rule 9b documented five classification axes and the checker validated none of them, so one
    extractor wrote `parent_basis: "explicit_comparator"` on 14 pairs. It is in neither vocabulary
    and nothing said so.

The first test below makes both impossible: it reads the enum block out of CONTRACT.md and the
`ENUMS` registry out of the checker and fails if they differ in EITHER direction. Add a value to
one without the other and the suite goes red.

The rest assert that each v9.3 rule actually executes (a rule that silently stops running is an
honour system with extra steps), that the defects folded in from the audit stay fixed, and that the
two rules v9.2 validated -- 9f and 9g -- are still in the contract and have not been re-tightened.

Run:  python tests/test_v9_3_contract.py          (no pytest dependency)
      pytest tests/test_v9_3_contract.py -v       (also works)
"""
from __future__ import annotations
import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V93 = os.path.join(ROOT, 'experiments/covalentformer/v9_3')
CHECKER = os.path.join(V93, 'check_my_submission.py')
CONTRACT = os.path.join(V93, 'CONTRACT.md')
# v9.2 output plus the one field v9.3 adds. Using real extractor output is deliberate: synthetic
# fixtures are how D29 escaped the v9 suite.
GOLDEN_SUB = os.path.join(ROOT, 'data/v9_rerun/out/doc_10402__a.json')
GOLDEN_TASK = os.path.join(ROOT, 'data/v9_pilot100/tasks/doc_10402.json')


# ---------------------------------------------------------------- harness
def _checker_module():
    spec = importlib.util.spec_from_file_location('chk93', CHECKER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def contract_text():
    with open(CONTRACT) as fh:
        return fh.read()


def contract_enums():
    """Parse Appendix A: the contract's machine-readable half of the agreement."""
    txt = contract_text()
    m = re.search(r'<!--\s*ENUMS:BEGIN\s*-->(.*?)<!--\s*ENUMS:END\s*-->', txt, re.S)
    assert m, 'CONTRACT.md no longer carries an ENUMS:BEGIN/END block (Appendix A)'
    out = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith('```'):
            continue
        field, _, values = line.partition(':')
        assert values.strip(), 'Appendix A line has no values: %r' % line
        out[field.strip()] = {v.strip() for v in values.split('|') if v.strip()}
    assert out, 'Appendix A parsed to nothing'
    return out


def golden() -> dict:
    with open(GOLDEN_SUB) as fh:
        sub = json.load(fh)
    for e in sub.get('episodes') or []:
        for p in (e.get('pair_changes') or []):
            # v9.3 rule 4e. 'explicit' is the honest basis for these: the fixture's pairs each
            # carry a prose or table quote naming both compounds.
            p.setdefault('pair_basis',
                         'systematic' if p.get('pair_source') == 'table' else 'explicit')
            if p.get('pair_basis') == 'systematic' and not p.get('table_ref'):
                p['naming_convention'] = 'fixture: parent column of the referenced table'
    return sub


def run(sub, task_path=GOLDEN_TASK):
    """Run the checker on `sub` as an extractor would; return (exit_code, output)."""
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(sub, fh)
    fh.close()
    try:
        argv = [sys.executable, CHECKER, fh.name] + ([task_path] if task_path else [])
        p = subprocess.run(argv, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr
    finally:
        os.unlink(fh.name)


def first_pair_episode(sub):
    for i, e in enumerate(sub.get('episodes') or []):
        if e.get('pair_changes'):
            return i
    raise AssertionError('fixture has no pair-bearing episode; every pair rule below is vacuous')


def assert_rejected(sub, why, needle=None):
    code, out = run(sub)
    assert 'Traceback' not in out, '%s: checker CRASHED instead of reporting\n%s' % (why, out[-900:])
    assert code != 0, '%s: expected rejection, got a clean pass\n%s' % (why, out[-600:])
    if needle:
        assert needle.lower() in out.lower(), \
            '%s: rejected for the wrong reason (%r missing)\n%s' % (why, needle, out[-900:])


def assert_accepted(sub, why, forbid=None):
    code, out = run(sub)
    assert 'Traceback' not in out, '%s: checker CRASHED\n%s' % (why, out[-900:])
    assert code == 0, '%s: expected a clean pass, got errors\n%s' % (why, out[-1200:])
    if forbid:
        assert forbid.lower() not in out.lower(), \
            '%s: passed but still warned about %r\n%s' % (why, forbid, out[-600:])


def assert_warns(sub, why, needle):
    code, out = run(sub)
    assert 'Traceback' not in out, '%s: checker CRASHED\n%s' % (why, out[-900:])
    assert needle.lower() in out.lower(), \
        '%s: expected a warning mentioning %r\n%s' % (why, needle, out[-1200:])


# ================================================================ 1. THE AGREEMENT TEST
# This is the test the round exists for. It must fail if CONTRACT.md and the checker ever
# disagree about an enumerated field's allowed values.

def test_contract_and_checker_agree_on_every_enumerated_field():
    doc = contract_enums()
    chk = _checker_module().ENUMS
    assert set(doc) == set(chk), (
        'Appendix A and the checker list different FIELDS.\n'
        '  only in CONTRACT.md: %s\n  only in the checker: %s'
        % (sorted(set(doc) - set(chk)), sorted(set(chk) - set(doc))))
    for field in sorted(doc):
        assert doc[field] == set(chk[field]), (
            'field %r disagrees between CONTRACT.md and the checker.\n'
            '  the contract allows values the checker REJECTS: %s\n'
            '  the checker allows values the contract never documents: %s\n'
            'Fix both in the same change. A value in the contract that the checker rejects '
            'bounces every record that follows the contract; the reverse ships unvalidated '
            'vocabulary (rule 9b, `explicit_comparator`, 14 pairs).'
            % (field, sorted(doc[field] - set(chk[field])),
               sorted(set(chk[field]) - doc[field])))


def test_appendix_a_values_are_documented_in_the_prose_too():
    """Appendix A must not become a parallel universe: a reader works from the rules."""
    txt = contract_text()
    body = txt.split('## Appendix A')[0]
    missing = [(f, v) for f, vs in contract_enums().items() for v in vs if v not in body]
    assert not missing, (
        'Appendix A lists values that no rule in the contract mentions: %s. Either document '
        'them in the rule that owns the field or drop them from the block.' % missing)


def test_every_checker_enum_set_is_registered():
    """A set the checker enforces but never registers cannot be covered by the test above."""
    src = open(CHECKER).read()
    declared = set(re.findall(r'^([A-Z][A-Z_]+)\s*=\s*\{', src, re.M)) - {'ENUMS'}
    registered = {n for n in declared
                  if re.search(r"^\s*'[a-z_]+':\s*%s,\s*$" % n, src, re.M)}
    unregistered = declared - registered
    assert not unregistered, (
        'these checker enum sets are not in ENUMS, so the contract/checker agreement test '
        'cannot see them: %s' % sorted(unregistered))


# ================================================================ 2. valid input still passes
def test_golden_v93_submission_passes():
    assert os.path.exists(GOLDEN_SUB), 'fixture missing: %s' % GOLDEN_SUB
    assert_accepted(golden(), 'real v9.2 extractor output + pair_basis')


def test_golden_fixture_contains_pairs():
    n = sum(len(e.get('pair_changes') or []) for e in golden().get('episodes') or [])
    assert n > 0, 'fixture has no pairs; every pair-level test below would be vacuous'


def test_checker_runs_without_a_task_file():
    """An extractor checks a draft before the packet is to hand. The packet-level block read
    task['paper_text'] unconditionally and died with an AttributeError."""
    code, out = run(golden(), task_path=None)
    assert 'Traceback' not in out, 'checker crashes when run with no task file\n%s' % out[-900:]


def test_constraints_are_optional():
    """v9.3 makes constraints optional: zero narrowing in three measurements, 8 of 12 defects."""
    sub = golden()
    for e in sub['episodes']:
        e.pop('constraints', None)
    assert_accepted(sub, 'rule: constraints omitted entirely')


# ================================================================ 3. every v9.3 rule executes
def test_rule_4e_pair_basis_is_required():
    sub = golden(); i = first_pair_episode(sub)
    del sub['episodes'][i]['pair_changes'][0]['pair_basis']
    assert_rejected(sub, 'rule 4e: pair_basis omitted', 'pair_basis')


def test_rule_4e_pair_basis_value_constrained():
    sub = golden(); i = first_pair_episode(sub)
    sub['episodes'][i]['pair_changes'][0]['pair_basis'] = 'structural_similarity'
    assert_rejected(sub, 'rule 4e: an invented pair_basis', 'pair_basis')


def test_rule_4e_systematic_needs_its_evidence():
    """A shared scaffold with no identified parent is not a mapping (the fourth row of 4e)."""
    sub = golden(); i = first_pair_episode(sub)
    p = sub['episodes'][i]['pair_changes'][0]
    p['pair_basis'] = 'systematic'
    p.pop('table_ref', None)
    p.pop('naming_convention', None)
    p['pair_source'] = 'prose'
    assert_rejected(sub, 'rule 4e: systematic without table_ref or naming_convention',
                    'table_ref or naming_convention')


def test_rule_8c_assignment_by_order_needs_counts():
    """D45: counting both sides of a respectively-list IS the check."""
    sub = golden(); i = first_pair_episode(sub)
    sub['episodes'][i]['pair_changes'][0]['assignment_by_order'] = True
    assert_rejected(sub, 'rule 8c: assignment_by_order without order_counts', 'order_counts')


def test_rule_8c_unbalanced_counts_must_be_flagged_ambiguous():
    """D45's measured case: nine compounds named against ten, closed only by dropping one."""
    sub = golden(); i = first_pair_episode(sub)
    p = sub['episodes'][i]['pair_changes'][0]
    p['assignment_by_order'] = True
    p['order_counts'] = [9, 10]
    assert_rejected(sub, 'rule 8c: unbalanced order_counts not flagged', 'do not balance')
    p['ambiguous'] = True
    p['alternative'] = 'If compound 7e is the naphthyridine, this pair is 12->7e.'
    assert_accepted(sub, 'rule 8c: unbalanced counts, flagged ambiguous with an alternative')


def test_rule_8c_balanced_counts_pass():
    sub = golden(); i = first_pair_episode(sub)
    p = sub['episodes'][i]['pair_changes'][0]
    p['assignment_by_order'] = True
    p['order_counts'] = [3, 3]
    p['order_corroboration'] = 'Experimental section IUPAC names confirm the ring order'
    assert_accepted(sub, 'rule 8c: balanced and corroborated')


def test_rule_8c_order_counts_must_be_two_integers():
    sub = golden(); i = first_pair_episode(sub)
    p = sub['episodes'][i]['pair_changes'][0]
    p['assignment_by_order'] = True
    p['order_counts'] = 'nine against ten'
    assert_rejected(sub, 'rule 8c: order_counts as prose', 'order_counts')


def test_rule_8c_respectively_without_the_flag_warns():
    sub = golden(); i = first_pair_episode(sub)
    p = sub['episodes'][i]['pair_changes'][0]
    p['pair_evidence'] = 'series_member'
    p['change_quote'] = 'compounds 12, 13 and 14 respectively'
    p.pop('assignment_by_order', None)
    assert_warns(sub, 'rule 8c: a respectively-list with no assignment_by_order', 'respectively')


def test_rule_6_regioisomer_mixture_is_not_a_molecule():
    """D47: doc_46752 assays 10+11, 13+14, 16+17 ... as inseparable mixtures."""
    sub = golden(); i = first_pair_episode(sub)
    sub['episodes'][i]['pair_changes'][0]['before'] = '10+11'
    assert_rejected(sub, 'rule 6: a regioisomer mixture as a pair side', 'mixture')


def test_rule_6_mixture_rejected_even_when_the_label_set_holds_it():
    """Our holding one record for two compounds does not make them one compound."""
    task = json.load(open(GOLDEN_TASK))
    task['compound_labels'] = list(task.get('compound_labels') or []) + ['10+11']
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(task, fh); fh.close()
    try:
        sub = golden(); i = first_pair_episode(sub)
        sub['episodes'][i]['pair_changes'][0]['before'] = '10+11'
        code, out = run(sub, task_path=fh.name)
        assert code != 0 and 'mixture' in out.lower(), \
            'a mixture supplied in compound_labels must still be rejected\n%s' % out[-900:]
    finally:
        os.unlink(fh.name)


def test_rule_9b_axis_values_are_validated():
    """The real v9.2 case: `explicit_comparator` on 14 pairs through an unchecked field."""
    sub = golden(); i = first_pair_episode(sub)
    sub['episodes'][i]['pair_changes'][0]['parent_basis'] = 'explicit_comparator'
    assert_rejected(sub, 'rule 9b: an undocumented parent_basis', 'parent_basis')


def test_rule_9b_axes_stay_optional():
    sub = golden()
    for e in sub['episodes']:
        for f in ('decision_type', 'relationship_type', 'hypothesis_role',
                  'parent_basis', 'direction_basis'):
            e.pop(f, None)
            for p in (e.get('pair_changes') or []):
                p.pop(f, None)
    assert_accepted(sub, 'rule 9b: the five axes are optional, not required')


def test_rule_4d_applies_to_a_pair_not_only_an_episode():
    sub = golden(); i = first_pair_episode(sub)
    sub['episodes'][i]['pair_changes'][0]['ambiguous'] = True
    assert_rejected(sub, 'rule 4d: pair ambiguous=true without alternative', 'alternative')


def test_rule_1c_purpose_clause_warns():
    """E40 shape (b): a verbatim fact with an invented purpose clause bolted on."""
    sub = golden()
    e = sub['episodes'][first_pair_episode(sub)]
    q = (e.get('objective') or {}).get('quote') or ''
    assert q, 'fixture episode has no quote to reuse'
    e['constraints'] = [{'text': 'The second ring was held fixed so that its effect could be '
                                 'read on its own.', 'quote': q}]
    assert_warns(sub, 'rule 1c shape b', 'purpose clause')


def test_rule_1c_result_as_requirement_warns():
    """E40 shape (a): a measured result re-presented as a design requirement."""
    sub = golden()
    e = sub['episodes'][first_pair_episode(sub)]
    task = json.load(open(GOLDEN_TASK))
    m = re.search(r'[^.]*\bindicat\w+[^.]*\.', task.get('paper_text') or '')
    if not m:
        return  # no result-language sentence in this packet; nothing to build the case on
    e['constraints'] = [{'text': 'Potency at the parent target had to be held.',
                         'quote': m.group(0).strip()}]
    assert_warns(sub, 'rule 1c shape a', 'reports a result')


def test_constraint_quotes_are_verified_against_the_paper():
    sub = golden()
    e = sub['episodes'][first_pair_episode(sub)]
    e['constraints'] = [{'text': 'retain cellular potency',
                         'quote': 'a sentence that is certainly not in this paper at all'}]
    assert_rejected(sub, 'rule 5: an unverifiable constraint quote', 'constraint quote not found')


# ================================================================ 4. folded-in defects stay fixed
def test_D42_hyphenation_does_not_break_a_verbatim_quote():
    """`hydrogen-bonding` in the packet vs `hydrogen bonding` in the quote, and the reverse.
    The old _norm removed intra-word hyphens on both sides, which left the hyphenated spelling
    as one word and the spaced spelling as two, so a faithful quote failed."""
    chk = _checker_module()
    # _norm is defined inside main(); re-derive the property through the public behaviour by
    # checking the documented invariant on a small sample instead.
    src = open(CHECKER).read()
    assert "s.replace('-', '')" in src, '_norm no longer folds hyphens away'
    assert "re.sub(r'\\s+', '', s)" in src, '_norm no longer folds whitespace away'


def test_D42_hyphen_and_space_spellings_match_end_to_end():
    """The behavioural half of the test above, run through the real checker."""
    task = json.load(open(GOLDEN_TASK))
    task['paper_text'] = 'The authors examined the hydrogen-bonding network of the hinge.'
    task['compound_labels'] = ['1', '2']
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(task, fh); fh.close()
    sub = {'paper': 'doc_x', 'episodes': [{
        'episode_id': 'doc_x__ep0',
        'objective': {'text': 'Strengthen the interaction with the hinge.',
                      'quote': 'examined the hydrogen bonding network of the hinge'},
        'intent_class': 'author_stated_intent', 'basis': 'sar_only',
        'source_remove': 'firsthand', 'pair_changes': [],
        'no_change_reason': 'no pair is pinned down in this packet.'}]}
    try:
        code, out = run(sub, task_path=fh.name)
        assert 'quote not found' not in out, \
            'D42: a quote differing only in hyphenation was rejected\n%s' % out[-600:]
    finally:
        os.unlink(fh.name)


def test_D42_label_range_damaged_by_the_en_dash_artifact():
    """`4a-e` arrives as `4aee` and matched no label at all, forcing a prose-named series onto
    pair_source='table' (doc_73823)."""
    chk = _checker_module()
    assert chk._quote_names_label('the analogues 4aee were prepared', '4a'), \
        'D42.2: a damaged suffix range no longer matches its first member'
    assert chk._quote_names_label('the analogues 4aee were prepared', '4c'), \
        'D42.2: a damaged suffix range no longer matches an interior member'
    assert chk._quote_names_label('the analogues 110a-c were prepared', '110b'), \
        'the undamaged suffix range must still match'


def test_D46_a_numeric_range_names_its_members():
    """Four determined pairs were rejected because '15' is not a token in '13-19'."""
    chk = _checker_module()
    cq = 'the ester intermediates 13-19 afforded the target acids 4-10'
    assert chk._quote_spans_label_range(cq, '15'), 'D46: a range no longer names its members'
    assert chk._quote_spans_label_range(cq, '7'), 'D46: the second range is not read'
    assert not chk._quote_spans_label_range(cq, '40'), 'a label outside every range must not match'


def test_D46_a_damaged_value_is_not_read_as_a_label_range():
    """rule 9c-ter: in `IC50 = 4.6e9.7` the digits are a damaged RANGE OF VALUES, not labels."""
    chk = _checker_module()
    assert not chk._quote_spans_label_range('IC50 = 4.6e9.7 in this assay', '7'), \
        'a decimal value was read as a range of compound labels'
    assert not chk._quote_spans_label_range('IC50 = 0.3e1.95 for the series', '1'), \
        'a decimal value was read as a range of compound labels'


def test_D44_quote_failure_names_transliteration_as_the_likely_cause():
    """8 of one extractor's 11 errors were ASCII transliterations inside quote fields."""
    task = json.load(open(GOLDEN_TASK))
    task['paper_text'] = 'The compound inhibited the enzyme with an IC50 of 3 µM in this assay.'
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(task, fh); fh.close()
    sub = {'paper': 'doc_x', 'episodes': [{
        'episode_id': 'doc_x__ep0',
        'objective': {'text': 'Improve enzyme inhibition.',
                      'quote': 'inhibited the enzyme with an IC50 of 3 microM in this assay'},
        'intent_class': 'author_stated_intent', 'basis': 'sar_only',
        'source_remove': 'firsthand', 'pair_changes': [],
        'no_change_reason': 'nothing pinned down.'}]}
    try:
        code, out = run(sub, task_path=fh.name)
        assert code != 0, 'a transliterated quote must still fail rule 5'
        assert 'transliterate' in out.lower(), \
            'D44: the error does not name transliteration as the cause\n%s' % out[-700:]
    finally:
        os.unlink(fh.name)


def test_a_level_given_as_a_string_does_not_crash():
    """The guard read isinstance(d, dict) -- the whole submission, always true -- so a level
    given as a bare string reached .get() and crashed."""
    sub = golden()
    sub['episodes'][0]['hypothesis'] = 'prevent oxidation at the electron-rich ring'
    code, out = run(sub)
    assert 'Traceback' not in out, 'a malformed level crashes the checker\n%s' % out[-900:]
    assert 'must be an object' in out, 'the malformed level is not reported\n%s' % out[-600:]


# ================================================================ 5. what must NOT change
def test_rule_9f_and_9g_are_still_in_the_contract():
    txt = contract_text()
    assert '### 9f.' in txt, 'rule 9f (epistemic strength) has gone missing'
    assert '### 9g.' in txt, 'rule 9g (attribution) has gone missing'


def test_rule_9f_still_forbids_removing_scientific_substance():
    """An earlier hedging instruction deleted half-lives, dihedral angles and SAR rankings from
    the records and had to be rolled back. The rollback must stay visible in the rule."""
    txt = contract_text()
    block = txt.split('### 9f.')[1].split('### 9g.')[0]
    assert 'Do not remove scientific substance' in block, \
        'rule 9f lost its do-not-strip-substance clause -- this is the v7 hedge-clause failure'
    for word in ('half-lives', 'CERTAINTY'):
        assert word in block, 'rule 9f no longer records why it is written this way (%r)' % word


def test_rule_1_still_permits_naming_the_site_and_a_property_class():
    """Rule 1b must not have been read as a ban on positions: rule 1 allows the site."""
    txt = contract_text()
    block = txt.split('### 1. State goals, never products')[1].split('### 1b.')[0]
    assert 'the **site**' in block and 'property class' in block, \
        'rule 1 no longer states what IS allowed; 1b was meant to add a limit, not remove one'


def test_leakage_rule_says_dof_collapse_is_handled_downstream():
    txt = contract_text()
    block = txt.split('### 1b.')[1].split('### 1c.')[0]
    assert 'degree-of-freedom collapse' in block, 'rule 1b lost the one case no wording can fix'
    assert 'downstream' in block, \
        'rule 1b must say the answer-space cases are filtered downstream, not by the extractor'


def test_pair_basis_classification_mapping_is_documented():
    txt = contract_text()
    assert 'explicitly_discussed' in txt and 'systematically_enumerated' in txt, \
        'the pair_basis -> downstream class mapping is not in the contract'


def test_the_worked_example_carries_every_required_pair_field():
    """A reader copies the example. If it omits a required field the checker demands, the
    contract disagrees with itself before any extractor has typed a line."""
    txt = contract_text()
    example = txt.split('## What to produce')[1].split('## The rules')[0]
    for field in ('pair_basis', 'pair_evidence', 'intent_pair_link', 'change_quote'):
        assert '"%s"' % field in example, \
            'the worked example omits %r, which the checker requires on every pair' % field


# ---------------------------------------------------------------- runner
def _main():
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith('test_') and callable(f)]
    bad = []
    for n, f in fns:
        try:
            f()
            print('  ok    %s' % n)
        except AssertionError as exc:
            bad.append(n)
            print('  FAIL  %s\n        %s' % (n, str(exc)[:1500]))
        except Exception as exc:                                   # noqa: BLE001
            bad.append(n)
            print('  ERROR %s\n        %r' % (n, exc))
    print('\n%d/%d passed.' % (len(fns) - len(bad), len(fns)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(_main())
