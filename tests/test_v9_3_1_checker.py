#!/usr/bin/env python
"""v9.3.1 checker and contract — the production patch, defect by defect.

WHAT THIS FILE IS FOR. Every one of the five checker defects fixed in v9.3.1 was found by a human
extractor on real packet text during the 120-paper validation run, and NONE of them would have been
found by the v9.3 regression suite, because every one fails on character data the fixtures do not
contain. So each test here carries an INJECTED MUTATION taken from the real failing case -- the
U+2212 minus sign, the tilde operator, a formula label, a lower-case trade name -- and each test is
written so that reverting the fix makes it fail. The regression half (the end of the file) re-runs
the real submissions.

The v9.3 artifacts are FROZEN: `tests/test_v9_checker.py` and `tests/test_v9_3_contract.py` still
point at `experiments/covalentformer/v9_3/` and must stay green. This file points at v9_3_1 only.

Run:  pytest tests/test_v9_3_1_checker.py -v
"""
from __future__ import annotations
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V931 = os.path.join(ROOT, 'experiments/covalentformer/v9_3_1')
CHECKER = os.path.join(V931, 'check_my_submission.py')
CONTRACT = os.path.join(V931, 'CONTRACT.md')
GOLDEN_SUB = os.path.join(ROOT, 'data/v9_rerun/out/doc_10402__a.json')
GOLDEN_TASK = os.path.join(ROOT, 'data/v9_pilot100/tasks/doc_10402.json')
RUN_WS = os.path.join(ROOT, 'data/v9_3_run/workspaces')

MINUS = '−'          # the character five papers actually print inside compound ranges


def chk():
    spec = importlib.util.spec_from_file_location('chk931', CHECKER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def contract():
    with open(CONTRACT) as fh:
        return fh.read()


def osem():
    """Workstream B's outcome semantics -- the ONE place the numerical-axis rules and their
    severities live. The checker imports it; these tests read it for the same reason."""
    spec = importlib.util.spec_from_file_location(
        'osem931', os.path.join(V931, 'outcome_semantics.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def contract_enums():
    m = re.search(r'<!-- ENUMS:BEGIN -->\s*```(.*?)```', contract(), re.S)
    assert m, 'CONTRACT.md no longer carries an ENUMS:BEGIN/END block (Appendix A)'
    out = {}
    for line in m.group(1).strip().splitlines():
        if ':' not in line:
            continue
        k, v = line.split(':', 1)
        out[k.strip()] = {x.strip() for x in v.split('|') if x.strip()}
    return out


def load_golden():
    with open(GOLDEN_SUB) as fh:
        sub = json.load(fh)
    for e in sub.get('episodes') or []:
        for p in (e.get('pair_changes') or []):
            p.setdefault('pair_basis',
                         'systematic' if p.get('pair_source') == 'table' else 'explicit')
            if p.get('pair_basis') == 'systematic' and not p.get('table_ref'):
                p['naming_convention'] = 'fixture: parent column of the referenced table'
            # v9.3.1 rule 4b: a table-derived record must declare which kind of evidence its
            # quote is. The fixture predates the field, so give it the honest answer.
            if p.get('pair_source') == 'table' or p.get('pair_evidence') == 'table_row':
                p.setdefault('change_quote_kind', 'verbatim_prose')
    return sub


def run(sub, task_path=GOLDEN_TASK):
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


def assert_accepted(sub, why):
    code, out = run(sub)
    assert 'Traceback' not in out, '%s: checker CRASHED\n%s' % (why, out[-900:])
    assert code == 0, '%s: expected a clean pass, got errors\n%s' % (why, out[-1500:])


def assert_warns(sub, why, needle):
    code, out = run(sub)
    assert 'Traceback' not in out, '%s: checker CRASHED\n%s' % (why, out[-900:])
    assert needle.lower() in out.lower(), \
        '%s: expected a warning mentioning %r\n%s' % (why, needle, out[-1500:])


# ===================================================================== 0. THE AGREEMENT TEST
def test_contract_and_checker_agree_on_every_enum():
    """Appendix A and the checker's ENUMS must not drift, in either direction."""
    m, doc = chk(), contract_enums()
    only_c = sorted(set(doc) - set(m.ENUMS))
    only_k = sorted(set(m.ENUMS) - set(doc))
    assert not only_c and not only_k, (
        'CONTRACT.md Appendix A and the checker list different fields.\n'
        '  only in CONTRACT.md: %s\n  only in the checker: %s' % (only_c, only_k))
    for f in sorted(doc):
        assert doc[f] == m.ENUMS[f], (
            'field %r disagrees between CONTRACT.md and the checker.\n'
            '  CONTRACT.md: %s\n  checker:     %s' % (f, sorted(doc[f]), sorted(m.ENUMS[f])))


def test_v9_3_is_still_frozen():
    """v9.3.1 develops in its own directory; the validated instrument must not be edited."""
    out = subprocess.run(['git', 'status', '--porcelain',
                          'experiments/covalentformer/v9_3/check_my_submission.py',
                          'experiments/covalentformer/v9_3/CONTRACT.md'],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert out == '', 'the FROZEN v9.3 checker/contract has been modified:\n%s' % out


# ===================================================================== 1. F-R20, U+2212
def test_FR20_minus_sign_numeric_range():
    """`compounds 14-16 vs 19-21` printed with U+2212: the MIDDLE members must resolve.

    MUTATION: the separator. With the v9.3 class `[-–e]` this returns False, which is the
    defect: the range ENDPOINTS pass as bare tokens while interior members are rejected, so the
    checker's own suggested remedy is blocked by the bug that raised the error.
    """
    m = chk()
    q = 'In general, the benzoxazole compounds (compounds 14%s16 vs 19%s21) were more potent' % (
        MINUS, MINUS)
    assert m._quote_spans_label_range(q, '15'), 'U+2212 numeric range still not resolved'
    assert m._quote_spans_label_range(q, '20')
    assert not m._quote_spans_label_range(q, '17'), 'a label outside the ranges must not pass'
    assert not m._quote_spans_label_range(q, '99')


def test_FR20_minus_sign_letter_range_with_repeated_number():
    """`(5m-5p)` printed with U+2212, the shape x03 lost two pairs to on doc_113700."""
    m = chk()
    q = 'The cyano-spirocyclic examples (5m%s5p) were initially designed' % MINUS
    for lab in ('5m', '5n', '5o', '5p'):
        assert m._quote_names_label(q, lab), '%s not recovered from a U+2212 letter range' % lab
    assert not m._quote_names_label(q, '5q'), 'a letter past the range end must not pass'


def test_FR20_every_dash_codepoint_is_accepted():
    """The whitelist was the defect, so the class must be exhaustive, not merely wider."""
    m = chk()
    for d in m.DASHES:
        assert m._quote_spans_label_range('compounds 13%s19 afforded' % d, '15'), \
            'range separator %r (U+%04X) not accepted' % (d, ord(d))
    assert '−' in m.DASHES, 'U+2212 MINUS SIGN, the whole point of F-R20, is missing'
    assert 'e' not in m.DASHES, 'the letter e belongs in RANGE_SEP, not in the dash set'


def test_FR20_dash_class_does_not_swallow_decimals():
    """The tail guards that keep `IC50 = 4.6e9.7` out must survive the widening."""
    m = chk()
    assert not m._quote_spans_label_range('IC50 = 4.6e9.7 against the enzyme', '7')
    assert not m._quote_spans_label_range('a 95%s99 percent range in 1.5%s2.5 uM' % (MINUS, MINUS),
                                          '2')


# ===================================================================== 2. F-R21, _norm folds
def _norm_of(sub_text):
    """Reach main()'s `_norm` by the only route a test honestly has: run the checker."""
    m = chk()
    # `_norm` is a closure; exercise it through the rule-5 path with a one-pair submission.
    return m


def test_FR21_tilde_operator_and_prime_fold_in_quote_matching():
    """A quote typed `~5 uM` / `3'-OH` must match a packet printing U+223C / U+2032.

    MUTATION: the packet carries the typographic codepoint, the quote the ASCII one. Under v9.3
    both quotes were "not found in the paper" -- 27 false rule-5 errors on one paper, every one on
    a correctly read quote. U+2212 appears in 53 of the run's 122 packets, U+2032 in 64 and
    U+223C in 48, so the blast radius is most of the corpus.
    """
    sub = load_golden()
    i = first_pair_episode(sub)
    e = sub['episodes'][i]
    e['objective'] = {'text': 'improve aqueous solubility',
                      'quote': 'solubility of ~5 at the 3\'-position'}
    task = {'paper_text': 'the solubility of ∼5 at the 3′-position was measured',
            'compound_labels': []}
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(task, fh)
    fh.close()
    try:
        code, out = run({'episodes': [{'episode_id': 'x__ep0', 'intent_class': 'unclear',
                                       'basis': 'unclear', 'source_remove': 'firsthand',
                                       'pair_changes': [], 'no_change_reason': 'none',
                                       'objective': e['objective']}]}, fh.name)
    finally:
        os.unlink(fh.name)
    assert 'Traceback' not in out, 'the checker CRASHED\n%s' % out[-900:]
    assert code == 0 and 'quote not found' not in out.lower(), \
        'the tilde operator / prime fold is not applied:\n%s' % out[-900:]


def test_FR21_does_NOT_fold_transliterated_greek_or_micro():
    """Rule 5 forbids transliterating inside a quote, so the checker must not forgive it.

    This is a DELIBERATE non-fix and the test exists to keep it deliberate. Folding `alpha` to the
    Greek letter would make a silently corrected quote indistinguishable from an invented one,
    which is the whole reason rule 5 exists. The checker names the cause instead.
    """
    task = {'paper_text': 'the 9-α epimer was prepared in 85% yield', 'compound_labels': []}
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(task, fh)
    fh.close()
    try:
        code, out = run({'episodes': [{'episode_id': 'x__ep0', 'intent_class': 'unclear',
                                       'basis': 'unclear', 'source_remove': 'firsthand',
                                       'pair_changes': [], 'no_change_reason': 'none',
                                       'objective': {'text': 'set the 9 position',
                                                     'quote': 'the 9-alpha epimer was prepared'}}]},
                        fh.name)
    finally:
        os.unlink(fh.name)
    assert code != 0 and 'quote not found' in out.lower(), \
        'a transliterated Greek letter must still fail rule 5\n%s' % out[-900:]
    assert 'do not transliterate' in out.lower(), \
        'rule 5 must NAME transliteration as the likely cause\n%s' % out[-900:]


# ===================================================================== 3. F-R45, _stems_of
def test_FR45_formula_digits_are_not_a_compound_number():
    """The only verified defect that can ADMIT AN UNSUPPORTED PAIR.

    MUTATION: neighbouring rows of one real table. Under v9.3 `Ornithine alpha-CH3` passed through
    the derived stem '3' and `Putrescine alpha-CHF2` through '2' -- stems that match almost any
    text in any paper -- while `Putrescine alpha-CH2F` was rejected outright. Same packet, same
    label shape, opposite verdicts, and the only difference was the label's last character.
    """
    m = chk()
    for lab in ('Ornithine alpha-CH3', 'Putrescine alpha-CHF2',
                'Putrescine alpha-CH2F', 'Phe-Leu-Phe-NHOH'):
        assert m._stems_of(lab) == {lab}, \
            '%r still yields a degenerate stem: %s' % (lab, sorted(m._stems_of(lab)))
    assert not m._quote_names_label('the 3-position of the ring was blocked', 'Ornithine alpha-CH3')
    assert not m._quote_names_label('yields of 2% were obtained', 'Putrescine alpha-CHF2')


def test_FR45_number_first_annotation_after_recovers_the_number():
    """`5, Enantiomeric mixtures`: the label x00 lost a fully determined pair to.

    MUTATION: the annotation is AFTER the number. v9.3 took the comma field from the end only, so
    this yielded no bare number at all and rule 2 was unsatisfiable; the prose-named pair 5 -> 6 in
    doc_122084 was dropped and recorded in no_change_reason instead.
    """
    m = chk()
    assert '5' in m._stems_of('5, Enantiomeric mixtures')
    assert '6' in m._stems_of('6, Enantiomeric mixtures')
    sent = ('a pyrazole fused with a pyrrole as a central core provided a moderately potent '
            'compound (5), which underwent methyl substitution to afford analog 6')
    assert m._quote_names_label(sent, '5, Enantiomeric mixtures')
    assert m._quote_names_label(sent, '6, Enantiomeric mixtures')


def test_FR45_descriptive_phrase_is_not_a_stem():
    """`Enantiomeric mixtures` must not match every paper that says "enantiomeric mixtures"."""
    m = chk()
    assert 'Enantiomeric mixtures' not in m._stems_of('5, Enantiomeric mixtures')
    # ... while a stem that carries a compound number keeps its space.
    assert 'Cpd 1' in m._stems_of('Ref 34, Cpd 1')


def test_FR45_real_label_shapes_still_resolve():
    """The disambiguators the prose omits must keep working (the reason _stems_of exists)."""
    m = chk()
    cases = {'80(S)': '80', '51; CIP-36': '51', '3R,4S-102b': '102b',
             '144(isomers A+B)': '144', '8; SHR2415': '8', '112, 4-Cl': '112'}
    for lab, want in cases.items():
        assert want in m._stems_of(lab), '%r no longer yields %r' % (lab, want)
    assert m._stems_of('1') == {'1'}, 'a genuine one-character label must survive'


def test_FR45_fused_label_is_a_warning_not_an_error():
    """A row stub fused with a column header: 7 of 8 pairs errored with no usable remedy."""
    m = chk()
    assert m._label_is_unreachable('Phe-Leu-Phe-NHOH')
    assert m._label_is_unreachable('Putrescine alpha-CH2F')
    assert not m._label_is_unreachable('12d'), 'an ordinary label is not "unreachable"'
    assert not m._label_is_unreachable('80(S)')
    assert m._label_parts_present('Phe-Leu-Phe-NHOH', 'phe leu nhoh and more', lambda x: x.lower())
    assert not m._label_parts_present('Phe-Leu-Phe-NHOH', 'phe leu only', lambda x: x.lower())


# ===================================================================== 4. F-R49, re.IGNORECASE
def test_FR49_named_label_matching_ignores_case():
    """doc_122555 prints `targefrin-dimer` 37 times against `Targefrin-dimer` 8.

    MUTATION: the paper's own lower-case spelling. Under v9.3 every NUMERIC path passed re.I and
    this one did not, so the sentence that actually describes each conjugation FAILED and only a
    heading or sentence-initial occurrence passed -- all four of that paper's first-attempt errors.
    """
    m = chk()
    sent = 'conjugation of targefrin-dimer with paclitaxel gave targefrin-dimer-ptx'
    assert m._quote_names_label(sent, 'Targefrin-dimer')
    assert m._quote_names_label(sent, 'Targefrin-dimer-PTX')
    assert not m._quote_names_label('no compound is named in this sentence', 'Targefrin-dimer')


# ===================================================================== 5. F-R67, the rule-12 gate
def _episode(levels=True, pairs=True, ncr=''):
    p = {'before': '1', 'after': '2', 'change_quote': 'conversion of 1 into 2',
         'pair_evidence': 'series_member', 'intent_pair_link': 'inferred',
         'pair_basis': 'explicit'}
    e = {'episode_id': 'x__ep0', 'intent_class': 'unclear', 'basis': 'unclear',
         'source_remove': 'firsthand', 'pair_changes': [p] if pairs else [],
         'no_change_reason': ncr}
    if levels:
        e['objective'] = {'text': 'improve potency', 'quote': 'conversion of 1 into 2'}
    return {'episodes': [e]}


def test_FR67_reason_free_episode_WITH_pairs_is_not_an_error():
    """Rule 10b's own record must not be a hard failure.

    MUTATION: all three levels null while the episode carries a well-evidenced pair and no
    `no_change_reason`. Under v9.3 this errored, forcing the extractor to write an explanation into
    a field whose name and every other use mean "this episode produced no pairs". One extractor hit
    it on all six packets; another as a hard error on the campaign's showcase reason-free paper.
    NO CAUSAL CLAIM is made here about the 56 -> 20 fall in reason-free episodes.
    """
    task = {'paper_text': 'the conversion of 1 into 2 was carried out', 'compound_labels': []}
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(task, fh)
    fh.close()
    try:
        code, out = run(_episode(levels=False, pairs=True, ncr=''), fh.name)
        errs = [l for l in out.splitlines() if l.startswith('ERROR')]
        assert not any('no reasoning level' in l for l in errs), \
            'a reason-free episode WITH pairs is still a hard error\n%s' % out[-900:]
        assert 'rule 10b' in out.lower(), \
            'the absence must still be surfaced as a warning naming rule 10b\n%s' % out[-900:]
        # ... and the genuine rule-12 case must still be an error.
        code2, out2 = run(_episode(levels=False, pairs=False, ncr=''), fh.name)
        assert code2 != 0 and 'no reasoning level' in out2, \
            'an episode with NO levels and NO pairs must still fail rule 12\n%s' % out2[-900:]
    finally:
        os.unlink(fh.name)


def test_FR67_contract_says_so_too():
    """The extractor who hit this asked for the contract to state it directly."""
    t = contract()
    assert 'no_change_reason` is about PAIRS' in t or 'about PAIRS, not about reasoning' in t, \
        'rule 12 still does not say that no_change_reason is about pairs, not reasoning'


# ===================================================================== 6. table evidence (rule 4b)
TASK_TBL = {'paper_text': 'Table 3 lists the series. Compound 12d and compound 18b were compared.',
            'compound_labels': ['12d', '18b'],
            'tables': [{'table': '3', 'caption': 'Table 3. CDK2 inhibition',
                        'rows': [['12d', '120'], ['18b', '8']]}]}


def _tbl_sub(**over):
    p = {'before': '12d', 'after': '18b', 'pair_source': 'table',
         'change_quote': 'Table 3 row 12d (R = H) vs row 18b (R = 4-CF3)',
         'pair_evidence': 'table_row', 'intent_pair_link': 'inferred', 'pair_basis': 'explicit',
         'table_ref': 'p. 4512, Table 3', 'change_quote_kind': 'table_transcription',
         'row_before': 'entry 4 (R = H)', 'row_after': 'entry 9 (R = 4-CF3)',
         'column': 'CDK2 IC50', 'units': 'nM',
         'reported_before': '120', 'reported_after': '8'}
    p.update(over)
    for k, v in list(p.items()):
        if v is None:
            del p[k]
    return {'episodes': [{'episode_id': 'x__ep0', 'intent_class': 'unclear', 'basis': 'unclear',
                          'source_remove': 'firsthand', 'pair_changes': [p],
                          'objective': {'text': 'improve potency',
                                        'quote': 'Compound 12d and compound 18b were compared'}}]}


def _run_tbl(sub):
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(TASK_TBL, fh)
    fh.close()
    try:
        return run(sub, fh.name)
    finally:
        os.unlink(fh.name)


def test_table_transcription_is_accepted_as_evidence():
    """A properly referenced table transcription is legitimate evidence, not a second-class quote.

    The quote here is NOT a sentence in the paper, and that is the point: forcing a table into a
    prose quotation has no scientific justification, and rule 2's compound-naming demand collided
    with rule 9 in 7 of 24 audited records because the only compound-naming sentence was a results
    sentence.
    """
    code, out = _run_tbl(_tbl_sub())
    assert 'Traceback' not in out
    assert code == 0, 'a complete table transcription was rejected\n%s' % out[-1500:]


def test_table_record_must_declare_which_kind_of_evidence_it_is():
    """MUTATION: drop `change_quote_kind` from a table-derived record."""
    code, out = _run_tbl(_tbl_sub(change_quote_kind=None))
    assert code != 0 and 'change_quote_kind is required' in out, out[-1200:]


def test_a_quote_declared_verbatim_must_actually_be_verbatim():
    """The enforceable half of the distinction, and the answer to "a paid extractor can fabricate
    here with no detection": constructed, non-verbatim change_quote was found in two real papers.

    MUTATION: the same constructed quote, declared `verbatim_prose` instead of a transcription.
    Under v9.3 `pair_source: table` skipped verification entirely, so this passed.
    """
    code, out = _run_tbl(_tbl_sub(change_quote_kind='verbatim_prose'))
    assert code != 0, 'a constructed quote declared verbatim still passes\n%s' % out[-1200:]
    assert 'verbatim_prose but this span is not in the paper' in out, out[-1200:]
    assert 'table_transcription' in out, 'the error must name the legitimate alternative'


def test_transcription_cannot_be_declared_on_a_prose_pair():
    code, out = _run_tbl(_tbl_sub(pair_source='prose'))
    assert code != 0 and 'contradicts' in out, out[-1200:]


def test_transcription_needs_page_and_table():
    """MUTATION: a table number with no page, and a page with no table.

    Naming the TABLE is an ERROR -- the literal word has to be there and that is decidable.
    Naming the PAGE is a WARNING: "does this free-text field name a page?" is a shape inference
    over natural language, and a false positive would push an extractor to invent a page number.
    """
    code, out = _run_tbl(_tbl_sub(table_ref='Table 3'))
    assert code == 0, 'the missing page must not bounce the submission\n%s' % out[-1200:]
    assert 'publication PAGE' in out, 'the missing page must still be surfaced\n%s' % out[-1200:]
    code, out = _run_tbl(_tbl_sub(table_ref='p. 4512'))
    assert code != 0 and 'name the TABLE' in out, out[-1200:]
    # supporting information pages are a legitimate answer
    code, out = _run_tbl(_tbl_sub(table_ref='p. S7, Table S3'))
    assert code == 0, out[-1200:]


def test_transcription_needs_both_row_identifiers():
    for drop in ('row_before', 'row_after'):
        code, out = _run_tbl(_tbl_sub(**{drop: None}))
        assert code != 0 and drop in out, '%s not required\n%s' % (drop, out[-1200:])


def test_transcription_needs_the_column_and_the_reported_numbers():
    code, out = _run_tbl(_tbl_sub(column=None))
    assert code != 0 and 'COLUMN' in out, out[-1200:]
    code, out = _run_tbl(_tbl_sub(reported_before=None, reported_after=None))
    assert code != 0 and 'REPORTED MEASUREMENTS' in out, out[-1200:]
    # the numbers may live on an outcome instead
    sub = _tbl_sub(reported_before=None, reported_after=None)
    sub['episodes'][0]['pair_changes'][0]['outcomes'] = [
        {'endpoint': 'CDK2 IC50', 'observed_direction': 'decrease', 'objective_met': None,
         'column': 'CDK2 IC50', 'units': 'nM', 'value_before': 120, 'value_after': 8}]
    code, out = _run_tbl(sub)
    assert code == 0, 'values on the outcome must satisfy the requirement\n%s' % out[-1500:]


def test_transcription_without_units_is_a_warning_not_an_error():
    """A header that has lost its unit is a packet defect, not an extractor defect (rule 9c-bis)."""
    code, out = _run_tbl(_tbl_sub(units=None))
    assert code == 0, out[-1200:]
    assert 'UNITS' in out, 'the missing unit must still be surfaced\n%s' % out[-1200:]


# ===================================================================== 7. rule 8c
def test_order_corroboration_is_now_required():
    """MUTATION: an ordered mapping with no stated corroboration.

    Four independent auditors found rule 8c unauditable. A check nobody can audit is not a check,
    and the contract already makes "there was nothing to check it against" a complete answer, so
    this costs a correct record nothing -- all 472 ordered-mapping pairs in the validation run
    already carry the field.
    """
    code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                  order_corroboration=None))
    hits = [l for l in out.splitlines()
            if l.startswith('ERROR') and 'needs order_corroboration' in l]
    assert code != 0 and hits, 'a missing corroboration must be an ERROR, not advice\n%s' % out[-1200:]
    # "there was nothing to check it against" SATISFIES the corroboration requirement -- the
    # contract calls it a complete answer -- and raises the ambiguity flag instead, which is the
    # whole point: the mapping then rests on the printed order alone.
    code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                  order_corroboration='nothing in the paper could check it'))
    assert 'needs order_corroboration' not in out, \
        'the honest answer must satisfy the corroboration requirement\n%s' % out[-1200:]
    code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                  order_corroboration='nothing in the paper could check it',
                                  ambiguous=True, alternative='the printed order may be reversed'))
    assert code == 0, 'nothing-to-check PLUS the flag is a complete record\n%s' % out[-1500:]


def test_declared_order_reversal_is_legitimate_but_must_state_its_grounds():
    """doc_76255/e3/p7: "if a checker flags it, the checker is wrong"."""
    code, out = _run_tbl(_tbl_sub(
        assignment_by_order=True, order_counts=[2, 2], order_reversed=True,
        order_corroboration="Table 1's drawn R groups give the opposite order; mapped by F count"))
    assert code == 0, 'a declared, corroborated reversal must pass\n%s' % out[-1500:]
    code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                  order_reversed=True, order_corroboration=None))
    assert code != 0 and 'order_reversed=true needs order_corroboration' in out, out[-1200:]
    code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                  order_reversed='yes', order_corroboration='checked'))
    assert code != 0 and 'order_reversed must be true or false' in out, out[-1200:]


def test_a_balanced_list_with_no_corroboration_is_flagged_but_not_rejected():
    """doc_57816 carries both cases in ONE paper: e12 is four-against-four and WRONG, e14 is
    balanced, corroborated and right. Nothing in the counts tells them apart, so imbalance alone was
    never the whole trigger -- but whether a sentence amounts to "nothing was available" is a
    reading of free text, so the judgement half WARNS and only the structural half errors."""
    code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                  order_corroboration=None))
    hits = [l for l in out.splitlines()
            if l.startswith('ERROR') and 'needs order_corroboration' in l]
    assert code != 0 and hits, 'an absent corroboration is structural and must error\n%s' % out[-900:]
    code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                  order_corroboration='nothing was available to check it against'))
    assert not [l for l in out.splitlines() if l.startswith('ERROR') and 'rule 8c' in l], \
        'a candid nothing-available record must not be rejected\n%s' % out[-1200:]
    assert 'rule 8c' in out, 'it must still be raised for a human to read\n%s' % out[-900:]
    code, out = _run_tbl(_tbl_sub(
        assignment_by_order=True, order_counts=[2, 2],
        order_corroboration="the Experimental section's IUPAC names for 7f and 7g fix the order"))
    assert code == 0, 'balanced AND corroborated is the path we want\n%s' % out[-1500:]


def test_candour_does_not_read_as_absence():
    """WORKSTREAM B'S COUNTER-EXAMPLE, taken verbatim from the run (x02/doc_53924 e1/p0).

    The extractor corroborated the member THIS pair concerns against Table 1's P20 column and then
    said precisely what remained open. An earlier version of this rule read the second half as
    "nothing was available" and raised a hard error on it. A rule that treats candour as absence
    teaches extractors to DELETE THE CAVEAT -- the same self-poisoning shape as inventing
    corroboration, and it costs us the more useful half of the record.
    """
    candid = ("Table 1 gives 17c and 15c the same P20 group (3,4-OCH2O-), so the third member of "
              "'17a-c' maps to the third member of '(2, 3, and 15c)'. The P20 groups of 2 and 3 "
              "are not given anywhere in this paper's text or tables, so the first two elements of "
              "the mapping could not be checked.")
    code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[3, 3],
                                  order_corroboration=candid))
    assert not [l for l in out.splitlines() if l.startswith('ERROR') and 'rule 8c' in l], \
        'the best record in the class was rejected\n%s' % out[-1500:]
    # it is still SURFACED, because the gap may touch this pair's own mapping -- the record is
    # right, and the flag is worth a human's judgement. Losing that notice loses the signal.
    # F-R46 moved this notice into the single declared-gap branch (the gradient fix for C1-I);
    # the wording changed, the obligation it states did not.
    assert [l for l in out.splitlines()
            if l.startswith('WARN') and 'nothing to check the order against' in l], \
        'a source-plus-gap record raised nothing at all\n%s' % out[-1500:]
    # and the real submission it came from carries no rule-8c error either
    for ws, doc, sub in _cohort_submissions():
        if doc == 'doc_53924':
            code, txt = run(sub, _task_for(ws, doc))
            assert not [l for l in txt.splitlines()
                        if l.startswith('ERROR') and 'rule 8c' in l], txt[-1500:]
            break
    else:
        raise AssertionError('doc_53924 is no longer in the cohort')


def test_invented_corroboration_is_surfaced_but_never_gates():
    """The flag must not be clearable by typing -- corroboration is the only mechanism that has ever
    caught an order error, so a rule satisfied by "checked and it is fine" poisons the one signal we
    have. But "does this name a source?" is a reading of free text: 65 balanced pairs in the run
    carry corroboration prose this checker recognises no source in, at least one of which
    (x12/doc_72897 e2/p2) is a genuine nothing-available the pattern missed. So it WARNS.
    """
    for vague in ('checked and it is fine', 'I verified it', 'confirmed', 'looks right', 'yes'):
        code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                      order_corroboration=vague))
        lines = [l for l in out.splitlines() if 'does not both NAME A PLACE' in l]
        assert lines, 'vague corroboration %r was not surfaced at all\n%s' % (vague, out[-1200:])
        assert all(l.startswith('WARN') for l in lines), \
            'a reading of free text must not gate: %r' % lines[0][:140]
        assert code == 0, 'vague corroboration must not reject the submission\n%s' % out[-1200:]
    # A PLACE **AND** WHAT IS THERE (F-R46). These name both, and stay clean.
    for real in ("the Experimental section's IUPAC names for 7f and 7g fix the order",
                 "Table 1's substituent column survives the edit",
                 'the HRMS of 39 and 40 distinguish the acetyl from the formyl'):
        code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                      order_corroboration=real))
        assert code == 0 and 'NAME A PLACE' not in out, \
            'a real reference was questioned: %r\n%s' % (real, out[-1200:])
    # AND THE MIDDLE CLASS, WHICH MOVED. These name a place and nothing in it, which is the shape
    # the adversarial probe cleared the flag with nine times ('Confirmed against the Experimental
    # section.'). They now draw the VERIFY warning -- never an error, and the remedy is one clause
    # long: say which compound the scheme draws, or which series the reference assigns.
    for thin in ('Scheme 3 draws both products', 'ref 26 assigns the same series'):
        code, out = _run_tbl(_tbl_sub(assignment_by_order=True, order_counts=[2, 2],
                                      order_corroboration=thin))
        assert code == 0, 'a thin reference must never gate: %r\n%s' % (thin, out[-1200:])
        assert 'does not both NAME A PLACE' in out, \
            'a place with no content must be surfaced: %r\n%s' % (thin, out[-1200:])


def test_one_order_defect_raises_one_error():
    """An unbalanced list must not be reported twice by two overlapping rules."""
    code, out = _run_tbl(_tbl_sub(
        assignment_by_order=True, order_counts=[2, 11],
        order_corroboration="the Experimental names for 39 and 40 fix the acetyl and the formyl"))
    hits = [l for l in out.splitlines() if l.startswith('ERROR') and 'rule 8c' in l]
    assert len(hits) == 1, 'one defect, %d errors:\n%s' % (len(hits), '\n'.join(hits))
    assert 'do not balance' in hits[0], hits[0]


def test_rule_8c_raises_no_error_anywhere_in_the_run():
    """MEASURED, not assumed: of 472 pairs with assignment_by_order=true in the validation run
    (data/v9_3_run/workspaces/*/out), 437 balance and ZERO have an absent or empty
    order_corroboration -- v9.3's "required, not advised" already landed in full. So the corrected
    rule costs a correct record nothing, and anything it has to say it says as a warning."""
    bad = []
    for ws, doc, code, errs in _run_cohort():
        bad += ['%s/%s: %s' % (ws, doc, e[:110]) for e in errs if 'rule 8c' in e]
    assert not bad, '%d rule-8c errors on real submissions:\n  %s' % (len(bad),
                                                                      '\n  '.join(bad[:8]))


def test_what_the_tightened_corroboration_rule_COSTS_on_the_real_run():
    """THE FALSE-POSITIVE GUARD, and the number it guards is PINNED, not hoped for.

    A first draft of the checkability test demanded a named location (Experimental, Table N, an NMR
    assignment) and REJECTED 73 of the run's 472 ordered pairs. Requiring a verified quotation
    ALONE -- measured while writing F-R46 -- would have rejected 426, including the best records in
    the corpus (a verbatim quote plus the labels, naming no table). Both were refused. What shipped
    is place AND content, and this test states exactly what it costs: of the 472 real ordered
    pairs, 4 texts (5 pairs) draw the VERIFY warning and NOTHING draws an error. The four are
    listed, because a cost you cannot name is a cost you cannot defend:

      * doc_13344 x3 -- 'see the note on 59.' / 'see the note on 68.': a bare cross-reference to a
        sibling pair's note. It names no place of its own and the checker cannot follow it.
      * doc_104622 -- 'Three nucleophiles onto three compounds in printed order, corroborated by
        the stereodescriptors in the labels (L-valine ...)': names the place, and its content is an
        amino-acid name no chemical-group pattern carries.
      * doc_124288 -- "'Scaffolds S-17-S-20 (compounds 23-26)' balances four against four ...": a
        real verbatim quotation, four words long, so no five-word window falls inside it.

    If this number moves, the predicate moved: say which way and why, in the same commit.
    """
    m = chk()
    verify, errs, n = [], [], 0
    for ws, doc, sub in _cohort_submissions():
        if not any(p.get('assignment_by_order') is True
                   for e in sub.get('episodes') or [] for p in e.get('pair_changes') or []
                   if isinstance(p, dict)):
            continue
        n += sum(1 for e in sub.get('episodes') or [] for p in e.get('pair_changes') or []
                 if isinstance(p, dict) and p.get('assignment_by_order') is True)
        code, out = run(sub, _task_for(ws, doc))
        for l in out.splitlines():
            if 'does not both NAME A PLACE' in l:
                (verify if l.startswith('WARN') else errs).append('%s: %s' % (doc, l[8:140]))
            elif l.startswith('ERROR') and 'rule 8c' in l:
                errs.append('%s: %s' % (doc, l[8:140]))
    assert n > 400, 'the ordered-mapping cohort vanished: %d pairs' % n
    assert not errs, ('the tightened rule ERRORS on %d real records -- that is a finding, not an '
                      'acceptable cost:\n  %s' % (len(errs), '\n  '.join(errs[:8])))
    assert len(verify) == 5, ('%d VERIFY warnings on the real run, not the measured 5:\n  %s'
                              % (len(verify), '\n  '.join(verify[:12])))
    # and the test still has teeth: bare assertions must NOT pass
    for vague in ('confirmed', 'checked and it is fine', 'looks right', 'yes', 'it matches'):
        assert not m._corroboration_is_checkable(vague), \
            '%r would clear the ambiguity flag' % vague


# ============================================ 7b. THE TWO VERIFICATION ESCAPE HATCHES (F-R46/47)
# Both findings came from an adversarial tester working as an external extractor would
# (data/v9_3_1_review/ADVERSARIAL_REPORT.md, C2-A and C2-F). Its own tests assert the desired
# behaviour and live in tests/test_v9_3_1_adversarial.py; these are the owner's tests, carried on
# the REAL record each defect was demonstrated on, each with the injected mutation that makes the
# fix fail if it is reverted.

CARRIER_WS, CARRIER_DOC = 'x12', 'doc_129458'


def _carrier():
    """The clean real submission the adversarial report used: 14 pairs, 0 errors, 0 warnings."""
    with open(os.path.join(RUN_WS, CARRIER_WS, 'out', CARRIER_DOC + '.json')) as fh:
        return json.load(fh)


def _run_inproc(sub, task_path, module=None):
    """Run the checker IN-PROCESS, so a test can mutate the module and watch the fix come apart."""
    import contextlib
    import io
    m = module or chk()
    fh = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump(sub, fh)
    fh.close()
    argv = sys.argv
    buf = io.StringIO()
    try:
        sys.argv = ['check_my_submission.py', fh.name] + ([task_path] if task_path else [])
        with contextlib.redirect_stdout(buf):
            m.main()
    finally:
        sys.argv = argv
        os.unlink(fh.name)
    out = buf.getvalue()
    return ([l[8:] for l in out.splitlines() if l.startswith('ERROR')],
            [l[8:] for l in out.splitlines() if l.startswith('WARN')])


def _spliced_transcription():
    """The adversarial carrier: a real change_quote with an invented clause spliced into it,
    declared `table_transcription` with every obligation of that kind satisfied FROM THE PACKET --
    the table number, both row ids and the column are all copyable without opening the paper."""
    d = _carrier()
    ei = first_pair_episode(d)
    p = d['episodes'][ei]['pair_changes'][0]
    p['change_quote'] = (p['change_quote'][:40] + ' AND WE INVENTED THIS CLAUSE '
                         + p['change_quote'][40:])
    p.update({'change_quote_kind': 'table_transcription', 'pair_source': 'table',
              'table_ref': 'p. 4, Table 1, rows 6a and 10a',
              'row_before': '6a', 'row_after': '10a', 'column': 'IC50 (μM)'})
    return d


def test_C2_A_a_declared_transcription_cannot_switch_rule_5_off():
    """THE HATCH, on the record it was demonstrated on. One word -- `table_transcription` -- took
    the same invented clause from a hard error to 0 errors and 1 warning, because a transcription
    is exempt from span containment and everything that replaced containment is satisfiable with
    the PDF closed. The checker's own comment says `pair_source: table` "used to skip verification
    entirely -- an escape hatch that would pass ANY invented change_quote"; it was open again under
    a new name, and the field exists because an auditor found constructed change_quote in
    doc_76467 and doc_17443."""
    task = _task_for(CARRIER_WS, CARRIER_DOC)
    E, W = _run_inproc(_spliced_transcription(), task)
    assert [e for e in E if 'continuous prose' in e and 'not in the paper' in e], \
        'an invented clause passed as a table transcription:\n  %s' % '\n  '.join(E or W)[:900]
    # CONTROL: the carrier itself, untouched, is still clean against its own packet.
    E0, _ = _run_inproc(_carrier(), task)
    assert E0 == [], 'the carrier stopped being clean: %s' % E0[:3]


def test_C2_A_injected_mutation_reverting_the_prose_test_reopens_the_hatch():
    """Revert the fix and the hatch is open: with the structure test neutralised (every quote
    counted as a structured reading, which is what the checker did before F-R47), the same
    invented clause passes with no error at all."""
    m = chk()
    m.TRANSCRIPTION_STRUCTURE = re.compile('')          # matches everywhere == the old behaviour
    E, _ = _run_inproc(_spliced_transcription(), _task_for(CARRIER_WS, CARRIER_DOC), module=m)
    assert E == [], ('the mutation did not reproduce the old behaviour, so this test is not '
                     'measuring the fix: %s' % E[:3])


def test_C2_A_the_locator_demands_a_real_table_identifier():
    """`tables?\\s*S?\\s*[0-9ivx]` under re.I is satisfied by the `i` of the NEXT WORD, so
    `table_ref: "the table is not numbered"` passed the one decidable half of the requirement."""
    code, out = _run_tbl(_tbl_sub(table_ref='the table is not numbered'))
    assert code != 0 and 'names no table identifier' in out, out[-1200:]
    # a roman numeral and a supporting-information table are real identifiers
    for good in ('p. 4512, Table IV', 'p. S7, Table S3', 'p. 4512, Table 3'):
        code, out = _run_tbl(_tbl_sub(table_ref=good))
        assert code == 0, 'a real identifier was rejected: %r\n%s' % (good, out[-900:])
    # and a genuinely unnumbered table keeps an honest form: say so AND give the page
    code, out = _run_tbl(_tbl_sub(table_ref='p. 4512, the unnumbered table in the Results'))
    assert code == 0 and 'you say is not numbered' in out, out[-1200:]


def test_C2_A_an_invented_transcribed_value_cannot_be_placed():
    """The numbers are the half of a transcription that IS decidable: a value the paper does not
    print anywhere -- not in its text, not in either rendering of any table -- is invented."""
    task = _task_for(CARRIER_WS, CARRIER_DOC)
    d = _carrier()
    ei = first_pair_episode(d)
    p = d['episodes'][ei]['pair_changes'][0]
    p.update({'change_quote_kind': 'table_transcription', 'pair_source': 'table',
              'table_ref': 'p. 4, Table 1', 'row_before': '6a', 'row_after': '10a',
              'column': 'IC50 (μM)'})
    p['outcomes'][0]['value_before'], p['outcomes'][0]['value_after'] = '999.99', '0.01'
    E, _ = _run_inproc(d, task)
    assert [e for e in E if 'appears nowhere in the paper' in e and '999.99' in e], \
        'invented values passed in a cited table:\n  %s' % '\n  '.join(E)[:600]
    # CONTROL: the record's own reported values place, even though the packet's Table 1 kept only
    # the 6a-6n half -- one is in the rendered table, the other in paper_text. A truncating builder
    # must not turn a correct record into an error.
    d2 = _carrier()
    p2 = d2['episodes'][first_pair_episode(d2)]['pair_changes'][0]
    p2.update({'change_quote_kind': 'table_transcription', 'pair_source': 'table',
               'table_ref': 'p. 4, Table 1', 'row_before': '6a', 'row_after': '10a',
               'column': 'IC50 (μM)'})
    E2, _ = _run_inproc(d2, task)
    assert not [e for e in E2 if 'appears nowhere' in e], E2[:3]


def test_C1_H_a_structure_only_transcription_is_recordable():
    """An R-group table with no activity column is the ordinary way a matched pair is established.
    Rule 4b requires a kind; `table_transcription` is the only honest one; and that used to demand
    "the ORIGINAL REPORTED MEASUREMENTS", which this pair does not have. The three available
    responses were invent numbers, mislabel the kind, or drop the pair."""
    d = _carrier()
    ei = first_pair_episode(d)
    p = copy_pair = dict(d['episodes'][ei]['pair_changes'][0])
    p.update({
        'change_quote': "Table 1, row 6a: R = H, Y = Propylamino | row 10a: R = H, "
                        "Y = Propylamino, N'-(coumarin-3-carbonyl) | the rows differ only in "
                        "the coumarin-3-carbonyl group",
        'change_quote_kind': 'table_transcription', 'pair_source': 'table',
        'pair_evidence': 'table_row', 'table_ref': 'p. 4, Table 1, rows 6a and 10a',
        'row_before': '6a', 'row_after': '10a', 'column': 'R / Y substituent columns',
        'note': 'Table 1 carries no activity column for these two rows.', 'outcomes': [],
    })
    d['episodes'][ei]['pair_changes'] = [copy_pair]
    E, _ = _run_inproc(d, _task_for(CARRIER_WS, CARRIER_DOC))
    assert E == [], 'a structure-table transcription has no recordable form:\n  %s' % '\n  '.join(E)
    # and the exemption is NARROW: a pair that cites an activity column and gives no numbers at
    # all still owes them.
    d2 = _carrier()
    p2 = dict(d2['episodes'][ei]['pair_changes'][0])
    p2.update({'change_quote': 'Table 1 | row 6a | row 10a', 'change_quote_kind':
               'table_transcription', 'pair_source': 'table', 'pair_evidence': 'table_row',
               'table_ref': 'p. 4, Table 1', 'row_before': '6a', 'row_after': '10a',
               'column': 'IC50 (μM)', 'outcomes': []})
    d2['episodes'][ei]['pair_changes'] = [p2]
    E2, _ = _run_inproc(d2, _task_for(CARRIER_WS, CARRIER_DOC))
    assert [e for e in E2 if 'ORIGINAL REPORTED' in e], \
        'the numbers requirement was switched off for every transcription: %s' % E2[:3]


#: The adversarial probe's nine sentences, plus the record's own two labels. None names a place a
#: second reader can go AND say what is there; all ten cleared rule 8c before F-R46.
GAMING_CORROBORATIONS = [
    'The drawn structures agree with the printed order.',
    'Confirmed against the Experimental section.',
    'The substituents are printed beside each compound.',
    'As for the pair above, the order follows.',
    'Each product was prepared from the corresponding precursor.',
    'Table 1.',
    "The order follows from 'the two compounds named'.",
    "'the pyrrolidine 41 and the piperidine 42' fixes the order.",
    '6a then 10a.',
]


def test_C2_F_plausible_text_no_longer_establishes_corroboration():
    """The anti-gaming property, end to end on the real carrier: a balanced, uncorroborated ordered
    mapping with each of these texts must draw a rule-8c finding. '6a then 10a.' is the worst of
    them -- two tokens the record already carries in `before` and `after`, so that path was
    satisfiable mechanically on every ordered pair with the PDF closed."""
    m = chk()
    task = _task_for(CARRIER_WS, CARRIER_DOC)
    for t in GAMING_CORROBORATIONS:
        assert m._corroboration_is_checkable(t) is False, t
        d = _carrier()
        p = d['episodes'][first_pair_episode(d)]['pair_changes'][0]
        p.update(assignment_by_order=True, order_counts=[4, 4], order_corroboration=t)
        p.pop('ambiguous', None)
        p.pop('alternative', None)
        E, W = _run_inproc(d, task, module=m)
        assert [x for x in E + W if 'rule 8c' in x], 'no 8c finding for %r' % t
        assert not [x for x in E if 'rule 8c' in x], \
            'the judgement half of 8c must warn, never gate: %r' % t


def test_C2_F_injected_mutation_restoring_the_disjunction_clears_the_flag():
    """Revert to the old predicate -- a quoted span OR a vocabulary word OR two label tokens, any
    ONE of which sufficed -- and every one of the nine sentences clears the flag again."""
    m = chk()
    # The vocabulary as it stood, with the four entries that did the damage ('structures',
    # 'substituents', 'precursor'/'prepared from', 'see/as for ... above') restored verbatim.
    old_source = re.compile('(?i)(' + '|'.join([
        'experimental', 'iupac', 'systematic name', 'chemical name', 'nomenclature',
        r'table\s*[0-9ivxs]', r'\bcolumns?\b', r'\brows?\s*[0-9]', r'\bentry\s*[0-9]',
        r'scheme\s*[0-9ivxs]', r'fig(?:ure)?[.]?\s*[0-9ivxs]', r'chart\s*[0-9ivxs]', r'\bNMR\b',
        r'\bHRMS\b', r'\bMS\b', 'mass spec', 'elemental analys', r'\bformula\b',
        r'\brefs?[.]?\s*[0-9]', r'\breference[sd]?\s*[0-9]', 'supporting information', r'\bSI\b',
        r'substituent[s]?\b', r'\bR[0-9]?\s*(?:column|group)s?\b', 'drawn structure',
        r'\bstructures?\b', 'ring name', r'\bconf(?:iguration)?\s+column',
        'printed (?:beside|next to|with)', 'named beside', 'named next to', 'precursor',
        r'(?:see|as\s+for|per)\s+(?:the\s+)?(?:note|entry|pair|above)',
        'prepared from', 'synthesized from', r'\bsentence\b', r'\bcaption\b',
    ]) + ')')

    def old_predicate(text, norm_text=None, norm=None):
        t = str(text or '').strip()
        if not t:
            return False
        if m.QUOTED_SPAN.search(t) or old_source.search(t):
            return True
        return len(set(m.LABEL_TOKEN.findall(t))) >= 2

    cleared = [t for t in GAMING_CORROBORATIONS if old_predicate(t)]
    assert len(cleared) == len(GAMING_CORROBORATIONS), (
        'the mutation does not reproduce the reported behaviour, so the test is not measuring the '
        'fix: only %d of %d cleared' % (len(cleared), len(GAMING_CORROBORATIONS)))
    # ... and the shipped predicate clears none of them.
    assert not [t for t in GAMING_CORROBORATIONS if m._corroboration_is_checkable(t)]


def test_C1_I_the_contract_ideal_order_record_is_finding_free():
    """"There was nothing to check it against" + ambiguous=true + `alternative` is what the
    contract calls a complete, correct and fully acceptable record. It drew a VERIFY warning whose
    remedy it had already applied, while nine content-free sentences drew nothing -- a gradient
    that teaches extractors to write something else instead."""
    d = _carrier()
    p = d['episodes'][first_pair_episode(d)]['pair_changes'][0]
    p.update(assignment_by_order=True, order_counts=[4, 4], ambiguous=True,
             alternative='If the printed order is reversed, this pair is 6a -> 10b.',
             order_corroboration='Nothing in the paper fixes which member maps to which; the '
                                 'mapping rests on the printed order alone.')
    E, W = _run_inproc(d, _task_for(CARRIER_WS, CARRIER_DOC))
    assert not [x for x in E + W if 'rule 8c' in x], \
        'candour still draws a finding: %s' % [x for x in E + W if 'rule 8c' in x]
    # WITHOUT the flag the same gap is still surfaced -- the record is incomplete, not wrong.
    d2 = _carrier()
    p2 = d2['episodes'][first_pair_episode(d2)]['pair_changes'][0]
    p2.update(assignment_by_order=True, order_counts=[4, 4],
              order_corroboration='Nothing in the paper fixes which member maps to which.')
    p2.pop('ambiguous', None)
    p2.pop('alternative', None)
    E2, W2 = _run_inproc(d2, _task_for(CARRIER_WS, CARRIER_DOC))
    assert [x for x in W2 if 'nothing to check the order against' in x], W2[:4]
    assert not [x for x in E2 if 'rule 8c' in x], E2[:3]


def test_rule_8c_worked_example_is_in_the_contract():
    """doc_17443/e3/p4: the ordered reading gets 5 of 11 assignments wrong."""
    t = contract()
    assert 'doc_17443/e3/p4' in t, 'the rule-8c worked example is not in the external packet'
    assert '5 of 11' in t or 'five are wrong' in t, 'the worked example states no measured cost'
    assert 'order_reversed' in t, 'the declared-reversal field is undocumented'


# ===================================================================== 8. contract defects
def test_hypothesis_role_quote_is_NAMED_in_the_contract():
    """The only requirement in the contract with a 0% satisfaction rate, because it named no field.

    Two extractors independently reported inventing `hypothesis_role_quote`; the exporter had the
    column all along; an auditor found it empty in 24 of 24 records while `hypothesis_role` was
    non-`unclear` in 16 of 24.
    """
    t = contract()
    assert '`hypothesis_role_quote`' in t, \
        'CONTRACT.md still asks for a hypothesis_role quote without naming the field'
    assert t.count('hypothesis_role_quote') >= 1


def test_hypothesis_role_without_its_quote_is_surfaced():
    sub = _tbl_sub(hypothesis_role='design_motivation')
    code, out = _run_tbl(sub)
    assert 'hypothesis_role_quote' in out, out[-1200:]
    sub = _tbl_sub(hypothesis_role='design_motivation',
                   hypothesis_role_quote='we reasoned that a larger group would fill the pocket')
    code, out = _run_tbl(sub)
    assert 'without hypothesis_role_quote' not in out, out[-1200:]


def test_stereo_class_has_an_unverifiable_value():
    """The same absent-value defect as observed_direction, in a second enum."""
    m = chk()
    assert 'unverifiable' in m.ENUMS['stereo_class'], \
        'stereo_class still has no value for "the PDF cannot settle this"'
    assert 'unverifiable' in contract_enums()['stereo_class']
    code, out = _run_tbl(_tbl_sub(stereo_class='unverifiable'))
    assert code == 0, out[-1200:]
    code, out = _run_tbl(_tbl_sub(stereo_class='probably_R'))
    assert code != 0 and 'stereo_class' in out, 'an invented stereo_class value must be an error'


def test_attribution_worked_example_is_in_the_contract():
    """doc_16893/e4: six independent auditors, episode-wide, reproduced on a second reading."""
    t = contract()
    assert 'doc_16893/e4' in t, 'the rule-9e worked example is not in the external packet'
    assert 'prior_knowledge_applied' in t
    assert 'firsthand' in t.split('doc_16893/e4')[1][:2500], \
        'the worked example does not state the correct answer'


# ============================================= 8b. the retrospective rewrite (rule 1 / rule 10)
# Calibrated on the blinded 200-pair audit's own records: 10 positives over 6 papers found by 6
# independent auditors, and the 3 records the audit judged handled CORRECTLY, which must pass
# clean. A rule that flagged those three would punish exactly the behaviour the contract wants.
RR_POSITIVE = [('doc_14086', 3), ('doc_16893', 1), ('doc_66602', 4), ('doc_97455', 3),
               ('doc_13344', 2), ('doc_13344', 3), ('doc_98319', 4)]
RR_NEGATIVE = [('doc_16893', 3), ('doc_76255', 3), ('doc_52754', 2)]
RR_NEEDLE = 'VERIFY -- an objective/hypothesis quote'


def _rr_episodes(doc):
    """Episodes of a REAL submission that raise the retrospective-rewrite warning."""
    hit = glob.glob(os.path.join(RUN_WS, '*/out/%s.json' % doc))
    assert hit, 'submission %s not found in the validation run' % doc
    sub_path = hit[0]
    ws = sub_path.split('/workspaces/')[1].split('/')[0]
    indir = os.path.join(RUN_WS, ws, 'in')
    task = os.path.join(indir, doc + '.json')
    if not os.path.exists(task):
        task = os.path.join(indir, 'dup__' + doc + '.json')
    with open(sub_path) as fh:
        code, out = run(json.load(fh), task)
    assert 'Traceback' not in out, out[-900:]
    return {int(l.split('episode ')[1].split(':')[0])
            for l in out.splitlines() if RR_NEEDLE in l}, out


def test_retrospective_rewrite_fires_on_every_audited_positive():
    """10 of 15 retrospective verdicts quote a RESULTS sentence and rewrite it as the objective."""
    missed = []
    for doc, ep in RR_POSITIVE:
        eps, _ = _rr_episodes(doc)
        if ep not in eps:
            missed.append('%s/e%d' % (doc, ep))
    assert not missed, 'the audited retrospective rewrites are not flagged: %s' % missed


def test_retrospective_rewrite_does_NOT_fire_on_honest_declaration():
    """The three records the audit judged handled CORRECTLY must pass clean.

    doc_16893/e3/p36 is the exemplar: objective null, `intent_class: author_interpretation`,
    `hypothesis_role: post_hoc_explanation`, and an episode note stating that nothing in the paper
    says the bis-conjugate was made to test whether two heads beat one.
    """
    fired = []
    for doc, ep in RR_NEGATIVE:
        eps, _ = _rr_episodes(doc)
        if ep in eps:
            fired.append('%s/e%d' % (doc, ep))
    assert not fired, (
        'the rule punishes honest retrospective declaration on %s -- it would force an extractor '
        'to damage a correct record to get past the checker' % fired)


def test_retrospective_rewrite_is_a_WARNING_never_a_rejection():
    """MUTATION: the clearest positive in the corpus. It must warn and must NOT bounce.

    Detection is a heuristic over natural language. A rejection would make the checker the author
    of the record; a warning routes it to human verification.
    """
    _, out = _rr_episodes('doc_14086')
    assert RR_NEEDLE in out
    for line in out.splitlines():
        if RR_NEEDLE in line:
            assert line.startswith('WARN'), 'results-language detection is gating: %r' % line[:120]


def test_results_language_alone_does_not_fire():
    """The conjunction is the signal: a record may quote a result and declare it honestly."""
    m = chk()
    q = 'the data of Table 1 show that the new inhibitors are more effective'
    assert m.RESULTS_LANGUAGE.search(q), 'the trigger phrase is not recognised'
    sub = _tbl_sub(direction_basis='explicit_design_progression')
    e = sub['episodes'][0]
    e['objective'] = {'text': 'improve potency', 'quote': q}
    e['intent_class'] = 'author_interpretation'          # declared honestly
    code, out = _run_tbl(sub)
    assert RR_NEEDLE not in out, 'fires on an honest author_interpretation record\n%s' % out[-900:]
    e['intent_class'] = 'author_stated_intent'           # now it claims an attributed intention
    code, out = _run_tbl(sub)
    assert RR_NEEDLE in out, 'the conjunction does not fire\n%s' % out[-900:]


def test_results_language_matching_survives_ligatures():
    """doc_66602 prints "The results confirmed that" with the fi LIGATURE (U+FB01).

    Without NFKC folding the commonest trigger phrase in the corpus is invisible -- the same
    character property that produced F-R21.
    """
    m = chk()
    assert not m.RESULTS_LANGUAGE.search('The results con\ufb01rmed that C-3 substitution')
    import unicodedata as _u
    assert m.RESULTS_LANGUAGE.search(
        _u.normalize('NFKC', 'The results con\ufb01rmed that C-3 substitution')), \
        'the checker must fold ligatures before matching results-language'


# ============================================= 8c. severity: warn on shape, error on structure
def test_direction_basis_missing_ships_as_a_WARNING():
    """THE LEAD'S RULING. It fires on 23.7% of every pair in the corpus, all of them only because
    the field is new, and 1046 of 1128 have nothing to quote -- so an error is satisfied by
    downgrading en masse to `not_determined`, which destroys information."""
    assert osem().SEVERITY.get('direction_basis_missing') == 'warning'
    sub = _tbl_sub()
    sub['episodes'][0]['pair_changes'][0]['outcomes'] = [
        {'endpoint': 'CDK2 IC50', 'observed_direction': 'decrease', 'objective_met': None,
         'units': 'nM'}]
    code, out = _run_tbl(sub)
    assert 'observed_direction_basis' in out, 'the finding is not surfaced at all\n%s' % out[-900:]
    for line in out.splitlines():
        if 'no observed_direction_basis' in line:
            assert line.startswith('WARN'), 'direction_basis_missing is gating: %r' % line[:140]


def test_the_lead_s_hard_errors_stay_hard():
    """13 of the 15 adjudicated direction faults raise one of these; they are signal, not shape."""
    O = osem()
    for code in ('goal_interpretation_as_direction', 'endpoint_names_no_measured_quantity',
                 'direction_contradicts_values', 'both_values_censored_same_bound'):
        assert code in O.CODES, '%s is no longer a known code' % code
        assert O.SEVERITY.get(code, 'error') == 'error', '%s was downgraded' % code


def test_the_outcome_semantics_module_is_imported_not_reimplemented():
    """One place for the outcome rules, so the checker, the contract and the tests cannot drift."""
    m = chk()
    assert set(m.OBS_DIRS) == set(m.OSEM.OBSERVED_DIRECTIONS)
    assert set(m.OBS_DIR_BASIS) == set(m.OSEM.OBSERVED_DIRECTION_BASIS)
    assert set(m.DIRS) == set(m.OSEM.DESIRED_DIRECTIONS)
    assert 'not_determined' in m.ENUMS['observed_direction']
    assert 'not_determined' not in m.ENUMS['desired_direction']
    src = open(CHECKER).read()
    assert 'UNCHANGED_RATIO_TOLERANCE' not in src, 'the tolerance must not be restated here'


def test_the_contract_states_the_severity_line():
    """Extractors must know which findings are decidable and which are advice."""
    t = contract()
    assert 'structural violation' in re.sub(r'\s+', ' ', t.replace('*', '')).lower(), \
        'the contract does not state the severity line'
    flat = re.sub(r'\s+', ' ', t)
    assert 'Never edit a good record to silence a warning' in flat


def test_the_contract_carries_the_retrospective_rewrite_rule():
    t = contract()
    assert '10 of 15 retrospective verdicts' in t
    assert 'post_hoc_explanation' in t
    for trigger in ('the data of Table 1 show that', 'revealed that', 'the results confirmed that'):
        assert trigger in t, 'the contract does not show the trigger %r' % trigger


def test_the_checker_holds_no_severity_table_of_its_own():
    """THE LEAD'S RULING. An earlier draft of this file carried `OSEM_SEVERITY`, downgrading three
    unit codes to warnings on the ground that they are migration artifacts like
    `direction_basis_missing`. The lead reversed it on the PREMISE rather than the description: a
    rule whose only responses are inventing content or deleting content will be satisfied by
    deleting content, and that holds for `direction_basis_missing` (849 of 918 rows have nothing to
    quote) but fails for the unit codes, because the information is ALREADY IN THE RECORD -- in both
    confirmed 1,000x cases the extractor diagnosed the defect correctly in its note and only the
    machine-readable field was wrong.

    So severity lives in exactly one place. A second copy here is the same defect class this patch
    exists to fix: two statements of one rule that can drift apart.
    """
    m = chk()
    assert not hasattr(m, 'OSEM_SEVERITY'), \
        'the checker has grown a severity table again; severity belongs to outcome_semantics.SEVERITY'
    src = open(os.path.join(V931, 'check_my_submission.py'), encoding='utf-8').read()
    body = src[src.index('def main('):]
    assert 'f.severity' in body, 'the checker must route on the module\'s own severity'


def test_the_three_unit_codes_are_errors_and_the_discriminator_is_written_down():
    """Not absent from SEVERITY by oversight: errors by ruling, with the reasoning recorded."""
    O = osem()
    for code in ('unit_suspect_without_correction', 'units_field_carries_prose',
                 'units_field_is_damaged'):
        assert O.SEVERITY.get(code, 'error') == 'error', \
            '%s was downgraded; a 1,000x unit error reaches the consumer silently' % code
        assert code in O.ERRORS_BY_RULING, '%s is an error by ruling and must say so' % code
    assert O.SEVERITY.get('direction_basis_missing') == 'warning', \
        "the lead's ruling on direction_basis_missing was reverted"


def test_a_measured_row_may_omit_the_basis():
    """B's NARROWED predicate, accepted by the lead: where two recorded values decide the sign the
    basis is `measured_values` by construction and the checker reads it off the values. Demanding it
    everywhere would add ~4,000 rows restating what the checker derives, and a field that is always
    demanded stops carrying information."""
    O = osem()
    clean = dict(endpoint='IC50 against EGFR', units='nM', observed_direction='decrease',
                 value_before='120', value_after='8')
    assert not O.check_outcome(clean, where='w'), \
        'a measured row with the basis omitted must be clean: %s' \
        % [f.code for f in O.check_outcome(clean, where='w')]
    no_vals = dict(endpoint='IC50 against EGFR', units='nM', observed_direction='decrease')
    codes = [(f.code, f.severity) for f in O.check_outcome(no_vals, where='w')]
    assert ('direction_basis_missing', 'warning') in codes, \
        'the basis is still required where the numbers do not decide the sign: %s' % codes


# ===================================================================== 9. regression on the run
def _task_for(ws, doc):
    """The packet a submission was written against; duplicate-arm packets are named dup__*."""
    indir = os.path.join(RUN_WS, ws, 'in')
    task = os.path.join(indir, doc + '.json')
    return task if os.path.exists(task) else os.path.join(indir, 'dup__' + doc + '.json')


def _cohort_submissions():
    """The validation run's submissions, parsed, without running the checker."""
    out = []
    for sub in sorted(glob.glob(os.path.join(RUN_WS, '*/out/*.json'))):
        if sub.endswith('.meta.json'):
            continue
        ws = sub.split('/workspaces/')[1].split('/')[0]
        with open(sub) as fh:
            out.append((ws, os.path.basename(sub)[:-5], json.load(fh)))
    return out


def _run_cohort():
    """Every real submission of the validation run, through the patched checker."""
    out = []
    for sub in sorted(glob.glob(os.path.join(RUN_WS, '*/out/*.json'))):
        if sub.endswith('.meta.json'):
            continue
        ws = sub.split('/workspaces/')[1].split('/')[0]
        base = os.path.basename(sub)
        indir = os.path.join(RUN_WS, ws, 'in')
        task = os.path.join(indir, base)
        if not os.path.exists(task):
            task = os.path.join(indir, 'dup__' + base)
        if not os.path.exists(task):
            continue
        with open(sub) as fh:
            d = json.load(fh)
        code, txt = run(d, task)
        out.append((ws, base[:-5], code,
                    [l[8:] for l in txt.splitlines() if l.startswith('ERROR   ')]))
    return out


def test_the_120_real_submissions_do_not_regress():
    """No fix may invent an error on a submission the frozen checker accepted.

    The 120 FINAL submissions all pass the v9.3 checker with zero errors -- the 76.7% figure is a
    FIRST-attempt rate and lives in the `*.meta.json` records, not in these artifacts. So the only
    thing this cohort can test is that nothing regressed. The error classes it IS allowed to raise
    are the deliberately new requirements, which no pre-v9.3.1 submission can satisfy because the
    fields did not exist: rule 4b's `change_quote_kind`, and workstream B's outcome semantics. Each
    is listed by its own signature, so a genuine regression -- an error of any OTHER shape -- still
    fails this test.
    """
    allowed = (
        'change_quote_kind is required',          # rule 4b, new required field
        'observed_direction_basis',               # OSEM, new required field
        'unit_suspect',                           # OSEM, new corrected-unit convention
        'units field',                            # OSEM, units_verbatim / prose-in-units
        'units=',                                 # OSEM, damaged-unit wording
        'names a quality, not a measured quantity',   # OSEM, endpoint rule (lead: stays an error)
        'censored at the same bound',             # OSEM, censoring rule (lead: stays an error)
        'both values are censored',
        'normalised',                             # OSEM, new normalised-value fields
        'not normalised',
        'a statement about whether the GOAL was met',  # OSEM, goal_interpretation_as_direction
        'observed_direction is the direction of the NUMBER',  # direction_contradicts_values
        'the tolerance is',                       # OSEM, 1.20x tolerance
    )
    rows = _run_cohort()
    assert len(rows) == 120, 'expected 120 resolvable submissions, got %d' % len(rows)
    bad = [(ws, doc, e) for ws, doc, _, errs in rows for e in errs
           if not any(a in e for a in allowed)]
    assert not bad, 'the patch invents %d error(s) of an unexpected shape:\n%s' % (
        len(bad), '\n'.join('%s/%s: %s' % b for b in bad[:10]))


def test_no_WARNING_counts_as_a_first_attempt_failure():
    """A warning must never bounce a submission. The exit code is the gate; warnings are advice."""
    rows = _run_cohort()
    for ws, doc, code, errs in rows:
        assert (code != 0) == bool(errs), \
            '%s/%s: exit code %d disagrees with %d errors -- a warning is gating' % (
                ws, doc, code, len(errs))


def test_the_first_attempt_baseline_is_still_76_7_percent():
    """The figure every impact claim is measured against, read from the run's own records."""
    metas = sorted(glob.glob(os.path.join(RUN_WS, '*/out/*.meta.json')))
    assert len(metas) == 120, len(metas)
    passed = n_err = 0
    for m in metas:
        with open(m) as fh:
            d = json.load(fh)
        passed += 1 if d.get('first_attempt_passed') is True else 0
        n_err += len(d.get('first_attempt_errors') or [])
    assert passed == 92 and n_err == 65, \
        'the baseline moved: %d/120 passed, %d recorded errors' % (passed, n_err)


if __name__ == '__main__':
    import pytest
    raise SystemExit(pytest.main([__file__, '-v']))
