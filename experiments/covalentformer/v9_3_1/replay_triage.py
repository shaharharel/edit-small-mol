#!/usr/bin/env python
"""PRECONDITION P1 -- the replay triage. Implements CONFIRMATION_PROTOCOL.md section 2 / P1 and
EVALUATION_CRITERIA.md section 11.5, which DOCUMENT this check and which nothing implemented.

    Run the frozen v9.3.1 checker over every v9.3 submission for the 25 affected papers and for
    the five named controls. Triage every HARD ERROR raised on a record whose 200-pair
    adjudication is clean. Each one is a candidate false positive.

It costs nothing: no extraction, no GPU, no papers, and it touches no packet. All three known
false positives were found exactly this way.

WHAT THIS FILE MAY AND MAY NOT DO. It runs `check_my_submission.py` as a subprocess and imports
`outcome_semantics` read-only, to recover the finding CODE the checker discards when it prints a
message. It modifies nothing under v9_3/, nothing in the checker, the contract or external/, and
it does not fix a single defect it finds -- a fix now would invalidate the freeze.

IT TOUCHES NOTHING IN THE FRESH HOLDOUT. The 25 fresh confirmation papers have no submission in
the v9.3 run at all (tests/test_v9_3_1_holdout_uncontaminated.py asserts that disjointness), so
replaying v9.3 submissions cannot reach them. The target list is built from the AFFECTED cohort
file plus the named controls and is asserted disjoint from the pinned holdout before anything runs.

THE THREE CLASSES, and the discriminator between the first two, from the dispatch brief:

  1 EXPECTED -- new required field. No value for it exists in ANY pre-v9.3.1 record, so the error
    is the corpus being older than the requirement. NOT a regression and not counted as one.
  2 GENUINE FALSE POSITIVE. A rule firing on a record that is scientifically correct and COMPLETE
    under the new contract. This is the finding that matters.
  3 TRUE POSITIVE. The record really is defective; the audit verdict and the checker disagree and
    the checker is right.

  DISCRIMINATOR, applied explicitly to every row: would the error clear if the extractor supplied
  the NEW FIELD, using only information already present in the record? Yes -> class 1. If the only
  way to clear it is to invent content or delete content -> class 2.

WHY THE CLASSIFICATION IS A TABLE IN THIS FILE AND NOT A HEURISTIC. Class 2 is a judgement about
whether a record is scientifically correct, and a regex cannot make it. Every code is adjudicated
here by name, with the evidence written beside it, and `ADJUDICATION` is asserted EXHAUSTIVE over
the triage universe: a hard error on a clean record whose code is not in the table aborts the run
with a non-zero exit and writes nothing. An absent measurement must not read as a pass -- that is
the defect class this whole release closed -- so this file cannot produce a REPLAY_TRIAGE.json
that satisfies A13.8's path check while triaging nothing.
"""
from __future__ import annotations
import collections
import csv
import datetime
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import outcome_semantics as OSEM                                       # noqa: E402  read-only

CHECKER = os.path.join(HERE, 'check_my_submission.py')
RUN_GLOB = os.path.join(ROOT, 'data/v9_3_run/workspaces/*/out/*.json')
AFFECTED = os.path.join(ROOT, 'data/v9_3_1_confirm/COHORT_AFFECTED_25.json')
AUDIT_CSV = os.path.join(ROOT, 'data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv')
AUDIT_AGG = os.path.join(ROOT, 'data/v9_3_audit200/AUDIT_AGGREGATE.json')
OUT = os.path.join(ROOT, 'data/v9_3_1_confirm/REPLAY_TRIAGE.json')

#: The fresh holdout, pinned exactly as tests/test_v9_3_1_holdout_uncontaminated.py pins it, so a
#: target list that somehow reached one of these papers aborts instead of reading it.
FRESH_HOLDOUT_25 = frozenset("""
doc_108234 doc_108264 doc_113382 doc_11653 doc_119723 doc_120111 doc_12021
doc_121364 doc_121536 doc_12727 doc_127523 doc_12999 doc_14645 doc_14802
doc_16794 doc_17514 doc_36626 doc_42049 doc_45483 doc_51825 doc_52784
doc_53940 doc_74365 doc_76454 doc_77115
""".split())

#: EVALUATION_CRITERIA.md section 11.1, verbatim in substance. `record` is the coordinate whose
#: existence is asserted (a vacuous control -- an absent record raising no error -- is not a pass),
#: `regression` is what section 11.1 says counts as a regression ON THAT CONTROL, and `detector` is
#: the machine-checkable form of it over this replay.
CONTROLS = [
    dict(control='doc_76255/e3/p7', paper='doc_76255', episode='3', pair='7', in_cohort=True,
         what='a deliberate reversal of the printed "52 vs 53" order, following the named change '
              'and declared in episode_note; a04: "if a checker flags it, the checker is wrong"',
         regression='any checker ERROR on the order or direction axes',
         detector='any hard error on this record whose code is an order/direction code'),
    dict(control='doc_57816/e14', paper='doc_57816', episode='14', pair=None, in_cohort=True,
         what='balanced counts and corroborated twice by the paper itself -- the control draft 1 '
              'of rule 8c rejected. 2 ordered pairs',
         regression='any rule-8c ERROR (a rule-8c WARNING is permitted and is not a regression)',
         detector='any hard error citing rule 8c on either pair of episode 14'),
    dict(control='doc_13917', paper='doc_13917', episode=None, pair=None, in_cohort=True,
         what='25 of the cohort 26 plain-word comparative quotes -- the hedge false-positive '
              'carrier. Pre-registered single-paper, not generalisable',
         regression='any `direction_without_evidence` hard error on a quote that states a '
                    'comparison in plain words',
         detector='any hard error with code direction_without_evidence anywhere in the paper'),
    dict(control='doc_53924/e1/p0', paper='doc_53924', episode='1', pair='0', in_cohort=False,
         what='the candid corroboration counter-example; replay-only',
         regression='the frozen v9.3.1 checker must stay clean on it',
         detector='any hard error on this record'),
    dict(control='doc_129713', paper='doc_129713', episode=None, pair=None, in_cohort=False,
         what='printed order refuted by the structures; the extractor was proved right against '
              'the paper (A-5). Replay-only; C11 non-obvious-correct-handling is a disclosed gap',
         regression='not testable by this run; the disclosed gap is recorded, not papered over',
         detector='reported, with no pre-registered regression condition'),
]

# =========================================================================================
# THE ADJUDICATION. One entry per finding code the replay can raise on a clean record.
# =========================================================================================
#: `new_field` names the field or enum value whose ABSENCE from the v9.3 corpus makes a class-1
#: error class 1, and every such claim below was measured, not asserted:
#:
#:   * `change_quote_kind`   -- 0 occurrences in experiments/covalentformer/v9_3/CONTRACT.md and
#:                              v9_3/check_my_submission.py; 0 of the 120 v9.3 submissions contain
#:                              the string. 8 + 16 occurrences in the v9.3.1 pair.
#:   * `units_verbatim`      -- same: 0 / 0 in v9.3, 0 submissions; 10 occurrences in v9.3.1's
#:                              CONTRACT.md. outcome_semantics.V93_COHORT_EXEMPTION says so itself:
#:                              "units_verbatim did not exist when those records were written, so
#:                              no v9.3 record can satisfy the rule".
#:   * `not_determined`      -- v9_3/CONTRACT.md line 334 gives observed_direction as
#:                              increase|decrease|unchanged and the v9.3 checker enforced exactly
#:                              that set; v9_3_1/CONTRACT.md line 460 adds `not_determined`. Across
#:                              ALL 5,822 outcomes of the 120-submission v9.3 run the observed
#:                              values are decrease 2,927 / increase 2,412 / unchanged 483 and
#:                              `not_determined` 0. A v9.3 record cannot carry it.
#:
#: Codes adjudicated NOT class 1 carry `new_field=None` and say why the discriminator fails.
ADJUDICATION = {
    'change_quote_kind_required': dict(
        rule='4b', default_class=1, new_field='change_quote_kind',
        reason='change_quote_kind is a v9.3.1 field that exists in no v9.3 contract, checker or '
               'submission; the value is recoverable from the record own change_quote and '
               'pair_source, so supplying it invents nothing and deletes nothing. One of the two '
               'classes section 11.5 excludes from the triage by field name.',
        declared_exclusion=True),
    'units_field_carries_prose': dict(
        rule='9c-bis', default_class=1, new_field='units_verbatim',
        reason='the prose unit is already in the record; the rule asks for it in units_verbatim, '
               'a field no v9.3 record has. Unit-convention class, declared excluded by section '
               '11.5 and measured at 1,064 errors there.',
        declared_exclusion=True),
    'unit_suspect_without_correction': dict(
        rule='9c-bis', default_class=1, new_field='units_verbatim',
        reason='unit_suspect is set and the printed unit is in the record note; the rule asks for '
               'it in units_verbatim, which no v9.3 record has. Unit-convention class, declared '
               'excluded by section 11.5.',
        declared_exclusion=True),
    'units_field_is_damaged': dict(
        rule='9c-bis', default_class=1, new_field='units_verbatim',
        reason='same unit-convention class: the damaged glyph is visible in the record and the '
               'remedy is the new units_verbatim field. Declared excluded by section 11.5.',
        declared_exclusion=True),
    'both_values_censored_same_bound': dict(
        rule='9c-quinquies', default_class=1, new_field='observed_direction=not_determined',
        reason='the remedy the checker names -- observed_direction=not_determined -- is a v9.3.1 '
               'enum value that NO v9.3 record can carry (0 of 5,822 outcomes; the v9.3 contract '
               'and checker admitted only increase/decrease/unchanged). Both endpoints are '
               'already recorded as the same censored bound, so the new value is supplied from '
               'information already in the record: nothing is invented and nothing is deleted. '
               'NOT one of the two classes section 11.5 declares excluded, so it is triaged here '
               'and classified by the discriminator rather than by field name.',
        declared_exclusion=False),
    'endpoint_names_no_measured_quantity': dict(
        rule='9c', default_class=None, new_field=None,
        reason='NOT class 1: `endpoint` has existed since v9.3 and every record carries a value '
               'for it, so the error cannot be the corpus being older than the requirement. '
               'outcome_semantics.ERRORS_BY_RULING states the same ruling in the frozen source '
               '("endpoint has always existed ... the discriminator is does this fail ONLY '
               'because the field is new"). Class 2 vs 3 is therefore decided per record, on '
               'whether the record is scientifically correct AND complete under the new contract.',
        declared_exclusion=False),
}

#: Per-record adjudications, for codes whose class cannot be decided from the code alone. Keyed by
#: (pair_uid, code). Each states the class and the one-line reason the discriminator gave.
PER_RECORD = {
    ('doc_129713/e5/p0', 'endpoint_names_no_measured_quantity'): dict(
        klass=3,
        reason='TRUE POSITIVE. endpoint="5-HT2A receptor affinity" with '
               'observed_direction="increase" and no values; the record own note says the '
               'direction is that of the DISSOCIATION CONSTANT -- "affinity worse, so the '
               'measured dissociation constant rises". Read as fields, the record states that '
               'affinity INCREASED, the opposite of the paper ("replacement of sulfur with oxygen '
               'decreases activity at the 5-HT2A receptor"), which is the realised form of the '
               'ambiguity the rule names. The record is not complete under the new contract '
               '(rule 9c requires the endpoint to name the metric) and the remedy is to rename an '
               'EXISTING field using what the note already says, so it is neither class 1 nor a '
               'false positive. The audit verdict (numeric_direction=ok, a00, single reader, '
               'numeric_values and numeric_units both `unknown` because the paper table was lost '
               'from the packet) and the checker disagree, and on the machine-readable record the '
               'checker is right.'),
    ('doc_129713/e5/p1', 'endpoint_names_no_measured_quantity'): dict(
        klass=3,
        reason='TRUE POSITIVE, identical shape and identical note to e5/p0 (same change_quote, '
               'same endpoint string, same inverted sign): "increase" on an endpoint named '
               '"affinity" where the note says the dissociation constant rises. Same '
               'adjudication and same reasoning.'),
}


# =========================================================================================
# scope
# =========================================================================================
def targets():
    """The affected 25 plus the papers the named controls live on."""
    aff = [p['paper_id'] for p in json.load(open(AFFECTED))['papers']]
    assert len(aff) == 25, 'the affected cohort is not 25 papers: %d' % len(aff)
    ctrl = sorted({c['paper'] for c in CONTROLS})
    t = sorted(set(aff) | set(ctrl))
    bad = sorted(set(t) & FRESH_HOLDOUT_25)
    assert not bad, 'TARGET LIST REACHES THE FRESH HOLDOUT: %s -- refusing to run' % bad
    return aff, ctrl, t


def submissions(target_ids):
    """Every v9.3 submission for the target papers, with the packet its extractor was given.

    A duplicate reading writes `out/<doc>.json` while its packet is staged as `in/dup__<doc>.json`;
    running the checker without the packet silently drops the packet-level rules (doc_128818
    raised 56 errors with no packet and 0 with its own), so the fallback is not cosmetic.
    """
    rows = []
    for f in sorted(glob.glob(RUN_GLOB)):
        if f.endswith('.meta.json'):
            continue
        base = os.path.basename(f)[:-5]
        pid = base[len('dup__'):] if base.startswith('dup__') else base
        if pid not in target_ids:
            continue
        ws = os.path.dirname(os.path.dirname(f))
        pkt = os.path.join(ws, 'in', base + '.json')
        if not os.path.exists(pkt):
            pkt = os.path.join(ws, 'in', 'dup__' + base + '.json')
        assert os.path.exists(pkt), 'no packet for %s' % f
        rows.append(dict(paper=pid, workspace=os.path.basename(ws), submission=f, packet=pkt))
    return rows


# =========================================================================================
# the replay
# =========================================================================================
LOC = re.compile(r'^episode (\d+)(?: pair (\d+))?(?: outcome (\d+))?(?: constraint (\d+))?: ')


def run_checker(sub, pkt):
    r = subprocess.run([sys.executable, CHECKER, sub, pkt], capture_output=True, text=True)
    assert not r.stderr.strip(), 'checker wrote to stderr on %s:\n%s' % (sub, r.stderr[:2000])
    errs = [l[8:] for l in r.stdout.splitlines() if l.startswith('ERROR   ')]
    warns = [l[8:] for l in r.stdout.splitlines() if l.startswith('WARN    ')]
    return errs, warns


def code_of(message, episodes, ei, pj, ok):
    """Recover the finding code the checker discards.

    `check_my_submission.py` appends only `f.message`, so the code is re-derived by calling
    `OSEM.check_outcome` on the same outcome with the same `where` and matching the message
    exactly. Checker-native errors carry no code and fall back to the rule they cite.
    """
    if ok is not None:
        o = episodes[ei]['pair_changes'][int(pj)]['outcomes'][int(ok)]
        where = 'episode %d pair %s outcome %s' % (ei, pj, ok)
        for f in OSEM.check_outcome(o, where=where):
            if f.message == message:
                return f.code
    if 'change_quote_kind is required' in message:
        return 'change_quote_kind_required'
    return None


def episode_number(ep):
    """The e-number of the pair_uid, from `episode_id` -- NEVER from the list index.

    doc_8136 stores its episodes as ep0, ep7, ep1, ep2, ... so index 1 is ep7. Joining audit
    verdicts by list index would have mis-assigned every one of that paper's rows.
    """
    m = re.search(r'ep(\d+)$', ep.get('episode_id') or '')
    return m.group(1) if m else None


def audit():
    agg = json.load(open(AUDIT_AGG))
    union = set(agg['_meta']['union_defective_pairs'])
    rows = {r['pair_uid']: r for r in csv.DictReader(open(AUDIT_CSV))}
    assert len(rows) == 200, 'the 200-pair audit is not 200 rows: %d' % len(rows)
    per_axis = {k: set(v.get('defective_pairs') or ()) for k, v in agg.items() if k != '_meta'}
    assert union <= set(rows), 'union_defective_pairs names pairs absent from the audit table'
    return rows, union, per_axis


AXES = ('applicability', 'faithfulness', 'attribution', 'identity_parent', 'identity_product',
        'structural_consistency', 'leakage', 'numeric_values', 'numeric_units',
        'numeric_direction', 'identity_pair_verified')


def main():
    aff, ctrl_papers, target_ids = targets()
    subs = submissions(target_ids)
    arows, union, per_axis = audit()
    audited = set(arows)

    rows, warn_counts = [], {}
    for s in subs:
        errs, warns = run_checker(s['submission'], s['packet'])
        warn_counts['%s|%s' % (s['paper'], s['workspace'])] = len(warns)
        eps = json.load(open(s['submission']))['episodes']
        for msg in errs:
            m = LOC.match(msg)
            assert m, 'unparsed error location on %s: %r' % (s['submission'], msg)
            ei, pj, ok = int(m.group(1)), m.group(2), m.group(3)
            body = msg[m.end():]
            enum = episode_number(eps[ei])
            uid = ('%s/e%s/p%s' % (s['paper'], enum, pj) if pj is not None
                   else '%s/e%s' % (s['paper'], enum))
            code = code_of(msg, eps, ei, pj, ok)
            adj = ADJUDICATION.get(code)
            status = ('clean' if (uid in audited and uid not in union)
                      else 'defective' if uid in union else 'not_audited')
            rows.append(dict(
                paper=s['paper'], workspace=s['workspace'], pair_uid=uid,
                episode_id=eps[ei].get('episode_id'), pair_index=pj, outcome_index=ok,
                code=code, rule=(adj or {}).get('rule'),
                audit_status=status,
                audit_verdict=({k: arows[uid][k] for k in AXES} if uid in audited else None),
                audit_readers=(arows[uid]['readers'] if uid in audited else None),
                declared_exclusion=bool((adj or {}).get('declared_exclusion')),
                message=body))

    # ---- classify. The triage universe is the hard errors on records the audit adjudicated CLEAN.
    universe = [r for r in rows if r['audit_status'] == 'clean']
    unknown = sorted({(r['code'], r['pair_uid']) for r in universe if r['code'] not in ADJUDICATION})
    if unknown:
        print('ABORT: %d hard error(s) on clean records carry a code with no adjudication:'
              % len(unknown))
        for c, u in unknown:
            print('   %s  %s' % (c, u))
        print('Add the code to ADJUDICATION with its evidence. Writing a REPLAY_TRIAGE.json that '
              'satisfies the path check while triaging nothing is the exact defect A13.8 exists '
              'to stop.')
        return 2
    for r in universe:
        adj = ADJUDICATION[r['code']]
        pr = PER_RECORD.get((r['pair_uid'], r['code']))
        if pr is not None:
            r['triage_class'], r['triage_reason'] = pr['klass'], pr['reason']
        elif adj['default_class'] is not None:
            r['triage_class'] = adj['default_class']
            r['triage_reason'] = adj['reason']
        else:
            print('ABORT: %s on %s needs a per-record adjudication and has none (the code is '
                  'adjudicated "not class 1" and class 2 vs 3 is a judgement about the record).'
                  % (r['code'], r['pair_uid']))
            return 2
        r['new_field'] = adj['new_field']
        r['discriminator'] = (
            'clears by supplying %s, from information already in the record' % adj['new_field']
            if r['triage_class'] == 1 else
            'does not clear by supplying any new field; %s' %
            ('the record is correct and complete, so the rule is wrong'
             if r['triage_class'] == 2 else 'the record is genuinely defective'))

    by_class = collections.Counter(r['triage_class'] for r in universe)
    class2 = [r for r in universe if r['triage_class'] == 2]
    class2_by_rule = collections.Counter(r['code'] for r in class2)
    class3 = [r for r in universe if r['triage_class'] == 3]

    # ---- the five named controls, record by record, with existence asserted.
    controls = []
    for c in CONTROLS:
        paper_rows = [r for r in rows if r['paper'] == c['paper']]
        if c['episode'] is None:
            scope = paper_rows
            exists, detail = bool([s for s in subs if s['paper'] == c['paper']]), 'paper'
        else:
            scope = [r for r in paper_rows if r['episode_id']
                     and r['episode_id'].endswith('ep%s' % c['episode'])
                     and (c['pair'] is None or r['pair_index'] == c['pair'])]
            exists, detail = False, 'record absent'
            for s in [s for s in subs if s['paper'] == c['paper']]:
                eps = json.load(open(s['submission']))['episodes']
                for e in eps:
                    if episode_number(e) == c['episode']:
                        pcs = e.get('pair_changes') or []
                        if c['pair'] is None:
                            exists, detail = True, '%d pair(s) present' % len(pcs)
                        elif int(c['pair']) < len(pcs):
                            exists = True
                            detail = '%s -> %s' % (pcs[int(c['pair'])].get('before'),
                                                   pcs[int(c['pair'])].get('after'))
        # the detector, per section 11.1
        if c['control'] == 'doc_76255/e3/p7':
            hits = [r for r in scope if (r['code'] or '').startswith(('direction', 'order'))
                    or 'rule 8c' in r['message'] or 'order' in (r['code'] or '')]
        elif c['control'] == 'doc_57816/e14':
            hits = [r for r in scope if 'rule 8c' in r['message'] or '8c)' in r['message']]
        elif c['control'] == 'doc_13917':
            hits = [r for r in scope if r['code'] == 'direction_without_evidence']
        elif c['control'] == 'doc_53924/e1/p0':
            hits = list(scope)
        else:
            hits = []
        controls.append(dict(
            control=c['control'], what=c['what'], in_cohort=c['in_cohort'],
            record_exists=exists, record=detail,
            regression_condition=c['regression'], detector=c['detector'],
            hard_errors_on_scope=len(scope),
            codes_on_scope=sorted(collections.Counter(r['code'] for r in scope).items()),
            regression_hits=[dict(pair_uid=r['pair_uid'], code=r['code'], message=r['message'])
                             for r in hits],
            verdict=('REGRESSION' if hits else
                     'not testable by replay' if c['control'] == 'doc_129713' else 'UNCHANGED')))
        assert exists, ('control %s has no record in the v9.3 submissions -- an absent control '
                        'raising no error is not a pass' % c['control'])

    residue = [r for r in rows if not r['declared_exclusion']]
    out = dict(
        what='PRECONDITION P1 -- replay triage of the frozen v9.3.1 checker over the v9.3 '
             'submissions of the affected 25 and the named controls',
        protocol=['data/v9_3_1_confirm/CONFIRMATION_PROTOCOL.md section 2 (P1)',
                  'data/v9_3_1_confirm/EVALUATION_CRITERIA.md section 11.5',
                  'prepare_confirmation.py assertion A13.8'],
        generated=datetime.date.today().isoformat(),
        generated_by='experiments/covalentformer/v9_3_1/replay_triage.py',
        checker=os.path.relpath(CHECKER, ROOT),
        holdout='UNTOUCHED. The 25 fresh papers have no submission in the v9.3 run; the target '
                'list was asserted disjoint from the pinned holdout before any file was opened.',
        scope=dict(
            affected_papers=len(aff), control_papers=ctrl_papers,
            papers_replayed=len({s['paper'] for s in subs}),
            submissions_replayed=len(subs),
            duplicate_readings=sorted(p for p, n in collections.Counter(
                s['paper'] for s in subs).items() if n > 1),
            packets_resolved=len(subs),
            submissions=[dict(paper=s['paper'], workspace=s['workspace'],
                              submission=os.path.relpath(s['submission'], ROOT),
                              packet=os.path.relpath(s['packet'], ROOT)) for s in subs]),
        definitions=dict(
            clean='the pair_uid is one of the 200 adjudicated records and is NOT in '
                  'AUDIT_AGGREGATE.json _meta.union_defective_pairs -- the audit own definition, '
                  'not a new one. 143 of the 200 sit on the affected 25; 77 of those are clean.',
            triage_universe='every HARD ERROR on a clean record, per section 11.5. Errors on '
                            'adjudicated-DEFECTIVE records and on records the audit never read '
                            'are recorded below but cannot be triaged against an adjudication '
                            'that does not exist, and are NOT counted as findings.',
            classes={'1': 'EXPECTED -- new required field; not a regression',
                     '2': 'GENUINE FALSE POSITIVE -- rule fires on a correct, complete record',
                     '3': 'TRUE POSITIVE -- the record is defective and the checker is right'},
            discriminator='would the error clear if the extractor supplied the new field, using '
                          'only information already present in the record? yes -> 1; if the only '
                          'way to clear it is to invent or delete content -> 2',
            declared_exclusions=['change_quote_kind', 'unit-convention (units_verbatim)']),
        counts=dict(
            hard_errors_total=len(rows),
            hard_errors_declared_new_field_classes=sum(1 for r in rows if r['declared_exclusion']),
            hard_errors_after_declared_exclusions=len(residue),
            by_audit_status=dict(collections.Counter(r['audit_status'] for r in rows)),
            residue_by_audit_status=dict(collections.Counter(r['audit_status'] for r in residue)),
            residue_by_code=dict(collections.Counter(r['code'] for r in residue)),
            triage_universe=len(universe),
            triage_universe_records=len({r['pair_uid'] for r in universe}),
            by_class={str(k): v for k, v in sorted(by_class.items())},
            class_2_by_rule=dict(class2_by_rule),
            class_3_by_rule=dict(collections.Counter(r['code'] for r in class3))),
        class_2_findings=class2,
        class_3_findings=class3,
        controls=controls,
        rows=[r for r in rows if r['audit_status'] == 'clean'],
        context_rows_not_triaged=dict(
            why='these errors do not sit on a record the 200-pair audit adjudicated, so section '
                '11.5 does not put them in the triage universe. They are reported, with their '
                'codes, so the residue is not hidden -- NOT classified, because classifying them '
                'would mean inventing an adjudication.',
            defective_record_errors=[r for r in residue if r['audit_status'] == 'defective'],
            not_audited_by_code=dict(collections.Counter(
                r['code'] for r in residue if r['audit_status'] == 'not_audited')),
            not_audited_records=sorted({r['pair_uid'] for r in residue
                                        if r['audit_status'] == 'not_audited'})),
        gate=dict(
            go_condition_5='EVALUATION_CRITERIA.md section 14, GO item 5: "the section-11.5 '
                           'replay triage returns zero hard errors on records adjudicated clean, '
                           'excluding the two declared new-field classes"',
            hard_errors_on_clean_records_excluding_declared_classes=len(
                [r for r in universe if not r['declared_exclusion']]),
            go_condition_5_literal_verdict=(
                'MET' if not [r for r in universe if not r['declared_exclusion']]
                else 'NOT MET as literally worded'),
            genuine_false_positives=len(class2),
            note='The two readings differ and the difference is the lead decision, not this '
                 'script: GO item 5 counts hard errors, and this replay found 3 that are not in '
                 'the two declared classes; 0 of them are class 2, which is the thing the check '
                 'exists to detect. The CONDITIONAL clause "the replay triage returns hard errors '
                 'that are all traced to a single rule" does not hold either: the 3 trace to 2 '
                 'rules (9c and 9c-quinquies). Nothing here was fixed.'),
        observations=[
            'A13.8 checks only that REPLAY_TRIAGE.json EXISTS. It does not read the file, so the '
            'assertion cannot distinguish this triage from an empty file at the same path. '
            'Recorded, NOT fixed: changing an assertion during the freeze is out of scope, and '
            'the guards inside this script (an unadjudicated code aborts with exit 2 and writes '
            'nothing) are what currently stop the vacuous pass.',
            'outcome_semantics.V93_COHORT_EXEMPTION is documentation only and no tool reads it, '
            'so the two declared new-field classes bounce in practice: 1,384 of this replay 1,487 '
            'hard errors (93.1%) are them. That matches the exemption own note and is not a new '
            'finding; it is why the declared exclusion is applied by field name here.'],
        limitations=[
            'The triage universe is 38 errors on 22 clean records out of the 80 clean '
            'adjudicated records in scope (77 of the 143 audited pairs on the affected 25, plus '
            'all 3 audited pairs on the two replay-only control papers). 92 residue errors sit on '
            'records the audit never read '
            'and 8 on records it adjudicated defective; neither set can be triaged against an '
            'adjudication, and neither is counted as a finding or as a clean result.',
            'endpoint_names_no_measured_quantity fires 68 times across the replay, 63 of them on '
            'records with no adjudication. Both of the two that ARE adjudicated clean came back '
            'class 3. That is a measurement on 2 records, not a rate on 68: the class-2 rate of '
            'this rule on correct records is NOT measured by this replay.',
            'A paper read twice (doc_124288, doc_128818, doc_72701, doc_60171, doc_110994) has '
            'two submissions but the audit pair_uid names no workspace, so an adjudication could '
            'in principle belong to either reading. No clean record carrying a hard error is on '
            'one of those five papers, so the ambiguity does not touch any row here.',
            'Per EVALUATION_CRITERIA.md section 11.4 a record can be a fault instance on one axis '
            'and a control on another. The audit `clean` flag used here is record-level (the '
            'union over axes), which is the stricter reading: a record defective on any axis is '
            'kept out of the triage universe rather than triaged per axis.',
            'The replay cannot be compared with the 76.7% first-attempt baseline (section 6), and '
            'it cannot test the render / packet-layer fix at all (section 6.3): no replay of a '
            'v9.3 submission shows what an extractor would do with a rendered table in front of '
            'them.'],
    )
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=1)

    print('== replay triage ==')
    print('   %d submissions / %d papers (affected 25 + %s)'
          % (len(subs), len({s['paper'] for s in subs}), ', '.join(ctrl_papers)))
    print('   %d hard errors; %d in the two declared new-field classes; %d residue'
          % (len(rows), len(rows) - len(residue), len(residue)))
    print('   triage universe: %d hard errors on %d clean adjudicated records'
          % (len(universe), len({r['pair_uid'] for r in universe})))
    for k in sorted(by_class):
        print('     class %d: %d' % (k, by_class[k]))
    print('   class 2 (genuine false positives): %d %s'
          % (len(class2), dict(class2_by_rule) or ''))
    for c in controls:
        print('   control %-18s %s (%d hard error(s) in scope)'
              % (c['control'], c['verdict'], c['hard_errors_on_scope']))
    print('   GO item 5, literal: %s (%d hard errors on clean records outside the two declared '
          'classes)' % (out['gate']['go_condition_5_literal_verdict'],
                        out['gate']['hard_errors_on_clean_records_excluding_declared_classes']))
    print('   wrote %s' % os.path.relpath(OUT, ROOT))
    return 0


if __name__ == '__main__':
    sys.exit(main())
