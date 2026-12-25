#!/usr/bin/env python
"""QA the v4 package two ways: attack the checker, and ask whether the papers can satisfy it.

A CONTRACT THAT CANNOT BE SATISFIED IS WORSE THAN NO CONTRACT. v4's central demand is a VERBATIM
clause naming the change for ONE named compound pair. That is a strictly harder ask than v3's
episode-level paraphrase, and if papers rarely write such clauses the round comes back empty and
twenty extractors' time is spent discovering that. So before anything is handed out:

  PART 1 -- ADVERSARIAL. Nine submissions, eight of them wrong in a specific way the audit says
  matters: a paraphrased change, outcome language smuggled into the change quote, a series-level
  label ("5a-5f"), an empty pair list with no reason, a fabricated mechanism quote. Each must be
  REJECTED, and the one good submission must be ACCEPTED. A checker that passes bad work is how
  the v3 round shipped a 40.9% fidelity rate without anyone noticing.

  PART 2 -- FEASIBILITY. Count, in the real packet text, sentences that carry all three things a
  v4 change quote needs: a transformation verb, a chemical noun, and a compound label. That is an
  upper bound on what an extractor could quote, per paper, measured rather than assumed.

    python experiments/covalentformer/qa_extraction_v4.py --pkg <package dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

VERB = (r'\b(replac\w*|introduc\w*|substitut\w*|remov\w*|convert\w*|exchang\w*|install\w*|'
        r'incorporat\w*|append\w*|extend\w*|shorten\w*|cycli\w*|invert\w*|homolog\w*|'
        r'afford\w*|gave|yielded|prepar\w*)\b')
NOUN = (r'\b(methyl|ethyl|propyl|butyl|phenyl|benzyl|aryl|alkyl|chloro|chlorine|fluoro|fluorine|'
        r'bromo|iodo|methoxy|ethoxy|hydroxy|amino|amine|amide|ester|ether|nitro|cyano|nitrile|'
        r'carboxyl\w*|sulfon\w*|trifluoromethyl|cyclopropyl|cyclobutyl|cyclopentyl|cyclohexyl|'
        r'pyridyl|pyrimidin\w*|piperazin\w*|piperidin\w*|morpholin\w*|imidazol\w*|thiophen\w*|'
        r'substituent|ring|side chain|linker|scaffold)\b')
LABEL = r'(?:\bcompound\s+)?\b(\d{1,3}[a-z]?|\d{1,3}\s*[a-z])\b'


def sentences(text):
    return re.split(r'(?<=[.;])\s+', text or '')


def feasibility(pkg):
    tasks = sorted(glob.glob(os.path.join(pkg, 'tasks', '*__ex1.json')))
    print('PART 2 -- FEASIBILITY, over %d papers' % len(tasks))
    print('  %-34s %7s %7s %7s' % ('paper', 'sents', 'verb+noun', '+label'))
    tot = [0, 0, 0]
    rows = []
    for t in tasks:
        d = json.load(open(t))
        text = (d.get('body_text') or '') + ' ' + (d.get('caption_text') or '')
        ss = sentences(text)
        vn = [s for s in ss if re.search(VERB, s, re.I) and re.search(NOUN, s, re.I)]
        vnl = [s for s in vn if re.search(LABEL, s, re.I)]
        rows.append((os.path.basename(t)[:30], len(ss), len(vn), len(vnl), vnl))
        tot[0] += len(ss); tot[1] += len(vn); tot[2] += len(vnl)
    for nm, a, b, c, _ in rows:
        print('  %-34s %7d %7d %7d' % (nm, a, b, c))
    n = max(1, len(rows))
    print('  TOTAL %d sentences | %d with verb+chemical noun | %d also naming a compound'
          % (tot[0], tot[1], tot[2]))
    print('  per paper: %.0f quotable candidates (median %d)'
          % (tot[2] / n, sorted(r[3] for r in rows)[n // 2]))
    print('  a v4 round asks for a handful per paper, so %s'
          % ('this is comfortably feasible' if tot[2] / n >= 10 else
             'THIS IS TIGHT -- the contract may be asking for something papers rarely write'))
    for nm, _a, _b, _c, ex in rows[:1]:
        for s in ex[:3]:
            print('    e.g. %s' % ' '.join(s.split())[:150])
    return tot[2] / n


def adversarial(pkg):
    """Each case: (name, submission, must_pass)."""
    task = sorted(glob.glob(os.path.join(pkg, 'tasks', '*__ex1.json')))[0]
    d = json.load(open(task))
    text = (d.get('body_text') or '')
    # a real verbatim span from this paper, long enough to be a change clause
    cand = [s for s in sentences(text)
            if re.search(VERB, s, re.I) and re.search(NOUN, s, re.I) and len(s.split()) > 6]
    span = ' '.join(cand[0].split())[:160] if cand else ' '.join(text.split()[:12])
    mech = ' '.join(cand[1].split())[:140] if len(cand) > 1 else span

    def ep(**kw):
        base = {'design_rationale': 'Vary the substituent to probe the pocket.',
                'reason_verbatim': span, 'evidence_section': 'results',
                'intent_class': 'design_reason', 'basis': 'sar_only', 'outcome': '',
                'pair_changes': [{'before': '12', 'after': '15', 'change_quote': span}]}
        base.update(kw)
        return base

    # A VERBATIM span that genuinely contains outcome language, so the outcome gate is the only
    # thing that can reject it. The earlier version appended "improved potency 10-fold" to a real
    # span, which made it non-verbatim -- so all three outcome cases were rejected by the verbatim
    # rule and the outcome gate was never exercised at all.
    # Scan EVERY paper, not only this one. Restricted to the first paper the search found nothing
    # -- it is a QSAR review -- and the case silently degraded into a second copy of the
    # good-submission test, reporting [ok] while testing nothing. A vacuous green is worse than a
    # red, because it is indistinguishable from a real pass.
    # The span must come from the SAME paper the submission is filed against, or it fails the
    # verbatim rule and the outcome gate is still never reached. So find the paper that HAS such a
    # sentence and file that one case against ITS task.
    out_span, out_task = '', None
    for tt in sorted(glob.glob(os.path.join(pkg, 'tasks', '*__ex1.json'))):
        dd = json.load(open(tt))
        ttext = (dd.get('body_text') or '') + ' ' + (dd.get('caption_text') or '')
        for s3 in sentences(ttext):
            if (re.search(VERB, s3, re.I) and re.search(NOUN, s3, re.I)
                    and re.search(r'\b\d+(\.\d+)?\s*[-\s]?fold|improv|\bIC50\b|\d+\s*nM',
                                  s3, re.I) and 6 < len(s3.split()) < 60):
                out_span, out_task = ' '.join(s3.split()), tt
                break
        if out_span:
            break
    for s2 in sentences(text):
        if (re.search(VERB, s2, re.I) and re.search(NOUN, s2, re.I)
                and re.search(r'\b\d+(\.\d+)?\s*[-\s]?fold|improv|\bIC50\b|\d+\s*nM',
                              s2, re.I) and len(s2.split()) > 6):
            out_span = ' '.join(s2.split())[:200]
            break

    cases = [
        ('a good submission', {'episodes': [ep()]}, True),
        ('paraphrased change quote', {'episodes': [ep(pair_changes=[
            {'before': '12', 'after': '15',
             'change_quote': 'introduce electron withdrawing groups on the aryl ring'}])]}, False),
        # every quoted field must come from the paper this case is filed against, or the first
        # gate it trips is the verbatim rule and the outcome rule is never reached
        ('VERBATIM span carrying an outcome', {'episodes': [ep(
            reason_verbatim=(out_span or span),
            pair_changes=[{'before': '12', 'after': '15',
                           'change_quote': out_span or span}])]},
         not out_span, out_task),
        ('outcome appended (also non-verbatim)', {'episodes': [ep(pair_changes=[
            {'before': '12', 'after': '15',
             'change_quote': span + ' improved potency 10-fold'}])]}, False),
        ('series-level labels', {'episodes': [ep(pair_changes=[
            {'before': '5a-5f', 'after': 'the 7-amino series', 'change_quote': span}])]}, False),
        ('plural label', {'episodes': [ep(pair_changes=[
            {'before': '12', 'after': '15 and 16', 'change_quote': span}])]}, False),
        ('empty pairs, no reason given', {'episodes': [ep(pair_changes=[])]}, False),
        ('empty pairs WITH a reason', {'episodes': [ep(pair_changes=[],
            no_change_reason='the paper never names the change for any pair')]}, True),
        ('fabricated mechanism quote', {'episodes': [ep(pair_changes=[
            {'before': '12', 'after': '15', 'change_quote': span,
             'mechanism_quote': 'to pick up a hydrogen bond with Asp189 in the back pocket'}])]},
         False),
        ('two-word change quote', {'episodes': [ep(pair_changes=[
            {'before': '12', 'after': '15', 'change_quote': 'the methyl'}])]}, False),
    ]

    stem = os.path.basename(task)
    subs = os.path.join(pkg, 'submissions')
    checker = os.path.join(pkg, 'check_my_submission.py')
    print('\nPART 1 -- ADVERSARIAL, %d cases' % len(cases))
    if out_span:
        print('  outcome gate exercised with a real verbatim span: "%s..."' % out_span[:90])
    else:
        print('  WARNING: no paper contains a verbatim sentence fusing change and outcome, so the '
              'outcome gate is NOT exercised by this corpus')
    good = 0
    for case in cases:
        name, sub, must_pass = case[0], case[1], case[2]
        own = case[3] if len(case) > 3 else None
        use_task = own or task
        sub['paper'] = json.load(open(use_task))['paper']
        tmp = os.path.join(subs, os.path.basename(use_task))
        json.dump(sub, open(tmp, 'w'))
        r = subprocess.run([sys.executable, '-I', checker, tmp],
                           capture_output=True, text=True)
        passed = (r.returncode == 0)
        ok = (passed == must_pass)
        good += ok
        why = ''
        if not passed:
            first = [l for l in r.stdout.splitlines() if l.startswith('FAIL')] or \
                    [l for l in (r.stderr or '').splitlines() if l.strip()][-1:]
            why = first[0][:96] if first else ''
        print('  [%s] %-34s checker %s %s'
              % ('ok' if ok else 'BUG', name, 'ACCEPTED' if passed else 'rejected', why))
        os.remove(tmp)
    print('  %d of %d cases behaved correctly' % (good, len(cases)))
    return good == len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    a = ap.parse_args()
    pkg = os.path.expanduser(a.pkg)
    per_paper = feasibility(pkg)
    clean = adversarial(pkg)
    print('\nVERDICT: checker %s | feasibility %.0f quotable candidates per paper'
          % ('sound' if clean else 'HAS A HOLE -- do not ship', per_paper))
    return 0 if clean else 1


if __name__ == '__main__':
    raise SystemExit(main())
