#!/usr/bin/env python3
"""Aggregate the Tranche-2 QA panel, by stratum, and answer the one question it was built for.

    python score_t2_qa_panel.py --scores <dir of batch_NN_revX.json> \
        --key ~/Downloads/covalentformer_labelling_task/t2_qa_panel_KEY_DO_NOT_SEND.json

THE QUESTION. Between rounds, one rule changed: tranche 1 required a residue citation, tranche 2
said "empty list if you named none" and "do not cite a contact just to have cited one". The
mechanical effect is already measured and cuts both ways:

                                            T1        T2
  edit touches the pocket, cited anyway    99.4%     77.6%
  edit touches NOTHING, cited anyway       24.8%     11.9%

The second line is the fix working. The first is the cost, on the larger population: the edit sits
on a contact row and the labeller now declines to name it 22.4% of the time, against 0.6% before.
Honesty or laziness is a chemistry question, so it went to a panel.

THE DECISIVE CONTRAST IS STRATUM B AGAINST STRATUM C, on `pocket_reason_available`:

  B = labeller stayed silent where the edit DOES touch the pocket   (the 22.4%)
  C = labeller stayed silent where it does not                     (the abstention we wanted)

If B scores no higher than C, the silences are honest and tranche 4 keeps the wording. If B scores
much higher, a pocket reason was available and unstated, and the wording over-corrected.

A and D are controls: A (cited x in contact) is the ordinary case, D (cited x NOT in contact) is
the forced citation that survived the rule change, and both exist so a reviewer cannot infer the
stratum from how the questions land.

MAJORITY OF THREE, and coverage is checked before anything is printed as a result. Part-way through
a panel the reviewer files cover disjoint item sets, and a "majority" over two reviewers demands
unanimity and reads low -- that mistake was live in the DESRO panel for one reporting cycle before
a guard caught it, so the guard is here from the start.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

FIELDS = ['reason_sound', 'pocket_reason_available', 'citation_correct', 'would_make']
# "Available" means the evidence supports a contact-level reason at all; yes_vague counts as
# available-but-unspecific and is reported separately rather than folded either way.
AVAILABLE = {'yes_specific'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--key', required=True)
    a = ap.parse_args()

    key = {r['item_id']: r for r in json.load(open(os.path.expanduser(a.key)))}
    print('key: %d items | strata %s'
          % (len(key), dict(collections.Counter(r['stratum'] for r in key.values()))))

    got = collections.defaultdict(dict)        # reviewer -> item -> answers
    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.scores), 'batch_*_rev*.json')))
    for f in files:
        rev = re.search(r'_rev([A-Z])', os.path.basename(f)).group(1)
        try:
            d = json.load(open(f))
        except ValueError as e:
            print('  SKIP %s does not parse: %s' % (os.path.basename(f), e))
            continue
        for iid, rec in d.items():
            if isinstance(rec, dict):
                got[rev][iid] = rec
    print('reviewer files: %d (%s)' % (len(files), ', '.join(sorted(got))))

    # item -> field -> list of answers
    obs = collections.defaultdict(lambda: collections.defaultdict(list))
    unknown = 0
    for rev, items in got.items():
        for iid, rec in items.items():
            if iid not in key:
                unknown += 1
                continue
            for fl in FIELDS:
                v = rec.get(fl)
                if isinstance(v, str) and v:
                    obs[iid][fl].append(v)
    if unknown:
        print('  WARNING: %d scored item(s) are not in the key and were dropped' % unknown)

    cov = collections.Counter(len(obs[i].get('pocket_reason_available', [])) for i in obs)
    n3 = cov.get(3, 0)
    complete = n3 == len(obs) and len(obs) == len(key)
    print('items scored: %d of %d | reviewers per item: %s'
          % (len(obs), len(key), dict(sorted(cov.items()))))
    if not complete:
        print('  *** PROVISIONAL: %d of %d items have all three reviewers (and %d of %d items'
              % (n3, len(obs), len(obs), len(key)))
        print('      are scored at all). A majority over two reviewers demands unanimity and reads')
        print('      low. Do not act on these numbers for the tranche-4 contract yet.')

    def majority(vals):
        if not vals:
            return None
        c = collections.Counter(vals).most_common()
        return c[0][0] if c[0][1] * 2 > len(vals) else 'split'

    # ---- per-stratum breakdown ----
    print('\nPER STRATUM (majority of reviewers per item)')
    hdr = ('stratum', 'n', 'pocket_reason yes_specific', 'yes_vague', 'no', 'reason_sound yes',
           'citation ok', 'would_make yes')
    print('  %-9s %4s %26s %10s %5s %17s %11s %14s' % hdr)
    per = {}
    for s in 'ABCD':
        ids = [i for i in obs if key[i]['stratum'] == s]
        if not ids:
            continue
        pra = [majority(obs[i]['pocket_reason_available']) for i in ids]
        rs = [majority(obs[i]['reason_sound']) for i in ids]
        cc = [majority(obs[i]['citation_correct']) for i in ids]
        wm = [majority(obs[i]['would_make']) for i in ids]
        n = len(ids)
        # citation_correct only has a denominator where a citation EXISTS. Strata B and C are the
        # silent ones by construction, so every answer there is n_a and the rate is undefined --
        # printing 0.0% for them reads as "every citation was wrong" when there were none to check.
        judged = sum(1 for x in cc if x in ('yes', 'no'))
        row = dict(n=n,
                   spec=100.0 * sum(1 for x in pra if x == 'yes_specific') / n,
                   vague=100.0 * sum(1 for x in pra if x == 'yes_vague') / n,
                   no=100.0 * sum(1 for x in pra if x == 'no') / n,
                   sound=100.0 * sum(1 for x in rs if x == 'yes') / n,
                   cite=(100.0 * sum(1 for x in cc if x == 'yes') / judged) if judged else None,
                   n_cited=judged,
                   make=100.0 * sum(1 for x in wm if x == 'yes') / n)
        per[s] = row
        cite_s = ('%.1f%% (n=%d)' % (row['cite'], judged)) if judged else 'n/a (no citations)'
        print('  %-9s %4d %25.1f%% %9.1f%% %4.1f%% %16.1f%% %18s %8.1f%%'
              % (s, n, row['spec'], row['vague'], row['no'], row['sound'], cite_s, row['make']))

    print('\n  A = cited x edit in contact     (ordinary case)')
    print('  B = SILENT x edit IN contact     (the 22.4%; the deciding cell)')
    print('  C = SILENT x edit not in contact (the abstention the change was for)')
    print('  D = cited x edit NOT in contact  (forced citation that survived)')

    # ---- the verdict ----
    if 'B' in per and 'C' in per:
        b, c = per['B']['spec'], per['C']['spec']
        print('\nTHE RESULT: pocket_reason_available = yes_specific')
        print('  B (silent, edit IN contact)      %.1f%%' % b)
        print('  C (silent, edit not in contact)  %.1f%%' % c)
        print('  difference                       %+.1f points' % (b - c))
        if not complete:
            print('\n  PROVISIONAL -- see the coverage warning above.')
        else:
            if b - c <= 10:
                print('\n  READ: the silences are HONEST. Where labellers declined to cite, reviewers')
                print('  mostly agree the table offered no specific contact reason either -- B is no')
                print('  better than C. Tranche 4 can keep the tranche-2 wording.')
            else:
                print('\n  READ: the wording OVER-CORRECTED. A specific pocket reason was available and')
                print('  left unstated in stratum B at %.1f%% against %.1f%% in C, so the "do not cite'
                      % (b, c))
                print('  a contact just to have cited one" sentence is suppressing real citations.')
                print('  Tranche 4 needs rewording before it ships.')

    # D is the other half: a forced citation on an edit that touches nothing should score badly.
    if 'D' in per:
        dc = per['D']['cite']
        print('\n  CONTROL D (cited where the edit touches nothing): citation_correct %s, '
              'pocket_reason no %.1f%%'
              % (('%.1f%%' % dc) if dc is not None else 'n/a', per['D']['no']))
        print('  A high no-rate here with correct citations means the residue is real but not')
        print('  relevant -- the T1 failure mode, surviving into T2.')

    print()
    print(json.dumps(per, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
