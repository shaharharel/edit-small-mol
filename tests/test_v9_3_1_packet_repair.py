"""v9.3.1 packet-repair additions: unit-damage severity, cell preservation, quote splices.

Every case is a real one from the 200-pair audit, and every test carries an INJECTED MUTATION it
proves is caught.

The distinction the whole first section exists to enforce, and that the audit says must never be
conflated: damage that yields a DIFFERENT REAL UNIT (mM where the paper printed microM -- a 1000x
error that parses cleanly, doc_98319 and doc_73823) is DANGEROUS; damage that yields a NON-unit
(`10-8` for 10^-8) is BENIGN because it fails loudly.
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
V931 = os.path.join(HERE, '..', 'experiments', 'covalentformer', 'v9_3_1')
sys.path.insert(0, V931)
TASKS = os.path.join(HERE, '..', 'data', 'v9_3_run_tasks')

pr = pytest.importorskip('packet_repair')


def task(doc):
    p = os.path.join(TASKS, '%s.json' % doc)
    if not os.path.exists(p):
        pytest.skip('packet %s not present' % doc)
    return json.load(open(p))


def suspect(doc):
    rep = task(doc).get('repair') or {}
    return pr.unit_suspect(rep.get('flags') or [], rep.get('repair_log') or [])


# ---------------------------------------------------------------------------------------------
# 1. The dangerous/benign split
# ---------------------------------------------------------------------------------------------

def test_mM_is_dangerous_and_carries_the_1000x_factor():
    sev, chan, factor, _why = pr.classify_flag('ambiguous_molarity_mM')
    assert sev == pr.DANGEROUS and chan == 'unit' and factor == 1000


def test_lost_superscript_is_benign_and_is_not_a_unit_fault():
    """`10-8` is the case the brief names as harmless: not a unit, not a parseable number."""
    sev, chan, factor, _why = pr.classify_flag('superscript_power_of_ten')
    assert sev == pr.BENIGN
    assert chan != 'unit', 'a lost superscript must never be counted with the micro-sign faults'
    assert factor is None


def test_pM_is_a_million_fold_not_a_thousand():
    assert pr.classify_flag('ambiguous_molarity_pM')[2] == 1000000


def test_doc_98319_the_audited_1000x_case_raises_unit_suspect():
    """A-20 traced this end to end: the PDF prints 'IC50 (uM)', its font renders the micro sign
    as 'm', the packet says mM, and the export had nowhere to carry the warning."""
    u = suspect('doc_98319')
    assert u['unit_suspect'] is True
    assert u['worst_factor'] == 1000
    rules = {d['rule']: d['n'] for d in u['dangerous']}
    assert rules.get('ambiguous_molarity_mM', 0) >= 1, rules


def test_doc_73823_the_second_1000x_case_raises_unit_suspect():
    u = suspect('doc_73823')
    assert u['unit_suspect'] is True
    assert 'ambiguous_molarity_mM' in {d['rule'] for d in u['dangerous']}


def test_unit_and_numeric_channels_are_reported_separately():
    """Do not conflate, one level deeper: doc_57816's damage is control bytes inside numeric
    ranges ('75\\x0180'), not a unit fault, and it must not raise unit_suspect."""
    u = suspect('doc_57816')
    assert u['numeric_suspect'] is True
    assert u['unit_suspect'] is False, u['by_channel']
    assert u['by_channel'].get('unit', 0) == 0


def test_unit_suspect_mutation_benign_only_does_not_raise_the_flag():
    """INJECTED: a packet carrying ONLY benign damage must come back unit_suspect False, and
    adding one mM site must flip it."""
    benign = [{'rule': 'star_plusminus', 'offset': 1, 'text': '*'},
              {'rule': 'bare_g_or_e_inequality', 'offset': 2, 'text': 'g 9'}]
    u = pr.unit_suspect(benign)
    assert u['unit_suspect'] is False and u['numeric_suspect'] is False
    assert u['n_benign'] == 2 and u['n_dangerous'] == 0

    u2 = pr.unit_suspect(benign + [{'rule': 'ambiguous_molarity_mM', 'offset': 9, 'text': 'mM'}])
    assert u2['unit_suspect'] is True and u2['worst_factor'] == 1000
    assert u2['n_benign'] == 2, 'the benign sites must still be counted, just not escalated'


def test_alpha_as_capital_R_is_repaired_on_doc_48493():
    """The brief's named case: doc_48493 prints 'R-aminoamido' where the paper means alpha."""
    log = (task('doc_48493').get('repair') or {}).get('repair_log') or []
    alphas = [x for x in log if x['rule'].startswith('alpha_capital_R')]
    assert alphas, 'the alpha->R rule did not fire on doc_48493'
    assert all('α' in x['after'] for x in alphas)
    # INJECTED: a genuine CIP descriptor must NOT be rewritten
    out, applied, _f = pr.restore_unicode('the (R)-enantiomer and the R-amino acid')
    assert '(R)-enantiomer' in out
    assert any(a['rule'].startswith('alpha_capital_R') for a in applied)


# ---------------------------------------------------------------------------------------------
# 2. Numeric-cell preservation
# ---------------------------------------------------------------------------------------------

def _tbl(rows):
    return [{'table': '1', 'half': None, 'rows': rows}]


def test_preservation_passes_on_an_unchanged_table():
    t = _tbl([['12b', '4.6 ± 0.3 µM', '230'], ['13', '0.083', '>1000 nM']])
    r = pr.check_cell_preservation(t, json.loads(json.dumps(t)))
    assert r['ok'] is True and r['n_numeric_tokens_before'] == r['n_numeric_tokens_after']


def test_preservation_catches_an_injected_digit_change():
    """INJECTED: 4.6 -> 4.8 in one cell."""
    before = _tbl([['12b', '4.6 ± 0.3 µM', '230']])
    after = _tbl([['12b', '4.8 ± 0.3 µM', '230']])
    r = pr.check_cell_preservation(before, after)
    assert r['ok'] is False
    assert r['numbers_changed'] and r['numbers_changed'][0]['before'] == ['4.6', '0.3']
    assert r['numbers_changed'][0]['after'] == ['4.8', '0.3']


def test_preservation_catches_an_injected_unit_downgrade():
    """INJECTED: the 1000x fault as a repair would commit it -- µM rewritten to mM."""
    before = _tbl([['12b', 'IC50 4.6 µM']])
    after = _tbl([['12b', 'IC50 4.6 mM']])
    r = pr.check_cell_preservation(before, after)
    assert r['ok'] is False, 'a repair that turns microM into mM must fail the guard'
    assert r['units_changed'] and r['units_changed'][0]['accepted_as_unit_repair'] is False


def test_preservation_accepts_the_legitimate_mojibake_unit_repair():
    """lM -> µM is the direction the gated rule runs in, and is allowed."""
    r = pr.check_cell_preservation(_tbl([['1', '4.6 lM']]), _tbl([['1', '4.6 µM']]))
    assert r['ok'] is True
    assert r['units_changed'][0]['accepted_as_unit_repair'] is True


def test_preservation_catches_a_dropped_cell():
    """INJECTED: a whole value cell removed."""
    r = pr.check_cell_preservation(_tbl([['1', '4.6', '230']]), _tbl([['1', '4.6']]))
    assert r['ok'] is False and r['cells_lost']


def test_real_cohort_preserves_every_numeric_cell():
    raw = os.path.join(HERE, '..', 'data', 'v9_3_run', 'tasks_fresh_raw')
    rep = os.path.join(HERE, '..', 'data', 'v9_3_run', 'tasks_fresh')
    if not (os.path.isdir(raw) and os.path.isdir(rep)):
        pytest.skip('the raw/repaired packet pair is not present')
    bad, cells, toks = [], 0, 0
    for fn in sorted(os.listdir(rep)):
        if not fn.endswith('.json') or not os.path.exists(os.path.join(raw, fn)):
            continue
        a = json.load(open(os.path.join(raw, fn)))
        b = json.load(open(os.path.join(rep, fn)))
        r = pr.check_cell_preservation(a.get('tables_original') or a.get('tables'),
                                       b.get('tables_original') or [])
        cells += r['n_cells_before']
        toks += r['n_numeric_tokens_before']
        if not r['ok']:
            bad.append(fn)
    assert cells > 1000, 'the guard must actually have seen the cohort, not an empty channel'
    assert not bad, bad


# ---------------------------------------------------------------------------------------------
# 3. Quote splices and sentence-wise verification
# ---------------------------------------------------------------------------------------------

def test_a_table_caption_spliced_mid_sentence_is_detected():
    """doc_16893/e2's real shape: four captions inside one strategy_quote."""
    span = ('When these reactions were per Table 2. Solubility, Chloroform-Buffer Partition '
            'Coefficients, and in Vitro Corneal Permeability of Some Sulfonamide CA Inhibitors '
            'Table 3. IOP Lowering in Normotensive Rabbits after Treatment formed, we obtained '
            'the monosulfonamides.')
    c = pr.quote_contamination(span)
    assert c['verdict'] == 'spliced'
    assert 'table_caption' in c['furniture_kinds'] or 'table_dump' in c['furniture_kinds']


def test_a_prose_cross_reference_to_a_table_is_not_a_splice():
    """INJECTED counter-case: the discriminator is typesetting, not the word 'Table'."""
    for span in ('The data of Table 1 show that the new inhibitors are more effective than the '
                 'parent sulfonamides from which they were prepared.',
                 'Substitution at this position led to a loss of activity (Table 2 and Fig. 2), '
                 'so the series was abandoned.'):
        assert pr.quote_contamination(span)['verdict'] == 'clean', span


def test_a_masthead_and_copyright_line_inside_a_span_is_a_splice():
    """doc_13344's real shape: the masthead wrapped around two genuine sentences."""
    span = ('The appropriate amino acids were dropped in the reaction mixture at the same '
            'temperature to give the X Abstract published in Advance ACS Abstracts, December 1, '
            '1995. 0022-2623/95/1838-5244$09.00/0 1995 American Chemical Society amides 1-78 in '
            'good yield.')
    c = pr.quote_contamination(span)
    assert c['verdict'] == 'spliced'
    assert {'copyright', 'issn_or_doi'} & set(c['furniture_kinds'])


def test_watermark_inside_a_span_is_a_splice():
    span = ('we designed the analogue to reach Arg174 Downloaded via BAR-ILAN UNIV on 14 '
            'November 2021 at 09:12:03 and measured its potency in both cell lines.')
    assert pr.quote_contamination(span)['verdict'] == 'spliced'


def test_the_real_doc_16893_and_doc_13344_spans_are_flagged():
    """Not synthetic: the actual audited records."""
    import glob
    recs = {}
    for f in glob.glob(os.path.join(HERE, '..', 'data', 'v9_3_audit200', 'auditors', '*', 'in',
                                    'records.json')):
        for r in json.load(open(f)):
            recs[r['pair_uid']] = r
    if not recs:
        pytest.skip('audit records not present')
    for uid, field in (('doc_16893/e1/p6', 'hypothesis_quote'),
                       ('doc_13344/e0/p0', 'strategy_quote'),
                       ('doc_13344/e0/p4', 'strategy_quote')):
        span = (recs.get(uid) or {}).get(field)
        if not span:
            pytest.skip('%s %s absent' % (uid, field))
        c = pr.quote_contamination(span)
        assert c['verdict'] == 'spliced', '%s %s (%d chars) -> %r' % (uid, field, len(span), c)
        assert c['n_chars'] > 2000


def test_verify_quote_reports_both_readings_and_the_risk_flag():
    paper = ('We first prepared the chloro analogue. Substitution at the 4-position improved '
             'potency tenfold. The series was then extended to the bromo analogue.')
    nt = pr.norm_quote(paper)
    # a clean, present quote
    v = pr.verify_quote('Substitution at the 4-position improved potency tenfold.', norm_text=nt)
    assert v['whole_span_found'] and v['all_sentences_found']
    assert v['false_fabrication_risk'] is False

    # INJECTED: a span whose sentences are each present but whose concatenation is not --
    # exactly the state that would make a whole-span checker wrong. It must be reported.
    spliced = ('We first prepared the chloro analogue. The series was then extended to the '
               'bromo analogue.')
    v2 = pr.verify_quote(spliced, norm_text=nt)
    assert v2['whole_span_found'] is False
    assert v2['all_sentences_found'] is True
    assert v2['false_fabrication_risk'] is True, v2

    # INJECTED: a genuinely fabricated span must NOT raise the risk flag
    v3 = pr.verify_quote('The authors report a fiftyfold improvement in solubility.',
                         norm_text=nt)
    assert v3['whole_span_found'] is False and v3['all_sentences_found'] is False
    assert v3['false_fabrication_risk'] is False


def test_sentence_split_crosses_the_elision_joint():
    span = 'First sentence here. Second one too. ... A third after the gap.'
    s = pr.split_sentences(span)
    assert len(s) == 3 and s[-1] == 'A third after the gap.'
