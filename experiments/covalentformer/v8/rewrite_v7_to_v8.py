#!/usr/bin/env python
"""Bootstrap v8 answers from v7 by dropping the sentences that carry unusable material.

THE OBSERVATION THIS RESTS ON. v7 rationales are frequently built as
    <intent sentence, already clean>  +  <outcome sentence, contaminated>
e.g. "Hydrophobic and polar replacements of the tert-butyl moiety were explored to establish the
limits of the constrained binding pocket... | The authors observed a preference for compact
branched groups, notably cyclopropyl 8f..." -- the first clause is exactly what v8 wants and the
second is why the row fails.

So the first pass over v7 is mechanical: split into sentences, drop any sentence tripping a
forbidden class, keep the rest if what remains still states an intent. What survives is a
candidate `rationale_prospective`; what does not goes to a human.

This is a BOOTSTRAP, not the answer. A kept sentence is only verified as "contains no forbidden
token", never as "is the right reason" -- that still needs the labeller. The point is to measure
how much of v8 is reachable without re-reading 2,926 papers, and to leave the labeller only the
rows that genuinely need rewriting.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_submission import FORBIDDEN, check_rationale  # noqa: E402

# An intent sentence has to say what the change is FOR. Same strict screen used to compare the
# rounds (41.1% of v6, 49.6% of v7), not the loose one that matched any infinitive.
INTENT = re.compile(r'\b(in order to|with the aim|aimed at|designed to|intended to|sought to|'
                    r'hypothesi[sz]|reasoned that|expected|anticipat|so as to|so that|thereby|'
                    r'because|since |to (?:improve|increase|reduce|block|avoid|enhance|exploit|'
                    r'fill|gain|pick up|lower|raise|prevent|retain|confer|probe|establish|mimic|'
                    r'restrict|rigidif|optimi|address|overcome|minimi|maximi|explore|test|'
                    r'determine|assess|evaluate|modulate|target|engage|occupy|disrupt|balance|'
                    r'maintain|preserve|extend|shorten|rigidify|constrain))', re.I)
SPLIT = re.compile(r'(?<=[.!?])\s+')


def rewrite(text):
    """Return (candidate, kept, dropped). candidate is '' when nothing usable survives."""
    sents = [s.strip() for s in SPLIT.split((text or '').strip()) if s.strip()]
    keep = [s for s in sents if not check_rationale(s)]
    drop = [s for s in sents if check_rationale(s)]
    cand = ' '.join(keep).strip()
    # a surviving fragment must still BE a reason, not just clean of forbidden tokens
    if not cand or not INTENT.search(cand) or len(cand.split()) < 6:
        return '', keep, drop
    return cand, keep, drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v7', required=True, help='dir of v7 answer jsonl files')
    ap.add_argument('--out', default=None, help='write bootstrapped v8 answers here')
    ap.add_argument('--show', type=int, default=0)
    a = ap.parse_args()

    n = collections.Counter()
    shown = 0
    per_doc = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(a.v7, 'paper_*.jsonl'))):
        doc = os.path.basename(p)[len('paper_'):-len('.jsonl')]
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line)
            t = (r.get('rationale') or '').strip()
            n['pairs'] += 1
            if not t:
                n['v7 empty'] += 1
                per_doc[doc].append({'pair_id': r.get('pair_id'), 'rationale_prospective': '',
                                     'no_reason_in_paper': True,
                                     'evidence': {'quote': r.get('quote') or '',
                                                  'authors_specifics': ''},
                                     'applies_to': r.get('applies_to'), 'covers': r.get('covers') or [],
                                     'bootstrap': 'v7_empty'})
                continue
            n['v7 answered'] += 1
            if not check_rationale(t):
                n['already clean'] += 1
                cand, kept, drop = t, [t], []
                tag = 'already_clean'
            else:
                cand, kept, drop = rewrite(t)
                tag = 'sentence_filtered' if cand else 'needs_human'
                n['recovered by filtering' if cand else 'needs a human rewrite'] += 1
            if a.show and tag == 'sentence_filtered' and shown < a.show:
                shown += 1
                print('\n  --- %s ---' % r.get('pair_id'))
                print('  v7   : %s' % t[:240])
                print('  v8    : %s' % cand[:240])
                print('  dropped: %s' % ' | '.join(d[:90] for d in drop[:2]))
            per_doc[doc].append({'pair_id': r.get('pair_id'),
                                 'rationale_prospective': cand,
                                 'evidence': {'quote': r.get('quote') or '',
                                              'authors_specifics': ' '.join(drop)},
                                 'applies_to': r.get('applies_to'),
                                 'covers': r.get('covers') or [],
                                 'no_reason_in_paper': False,
                                 'not_a_design_pair': False, 'direction_wrong': False,
                                 'bootstrap': tag})

    tot = max(1, n['v7 answered'])
    print('\n%d pairs | v7 answered %d, empty %d' % (n['pairs'], n['v7 answered'], n['v7 empty']))
    print('  already v8-clean           : %4d (%5.1f%%)' % (n['already clean'], 100*n['already clean']/tot))
    print('  recovered by dropping sents: %4d (%5.1f%%)' % (n['recovered by filtering'], 100*n['recovered by filtering']/tot))
    print('  TRAINABLE AFTER BOOTSTRAP  : %4d (%5.1f%%)'
          % (n['already clean']+n['recovered by filtering'],
             100*(n['already clean']+n['recovered by filtering'])/tot))
    print('  needs a human rewrite      : %4d (%5.1f%%)' % (n['needs a human rewrite'], 100*n['needs a human rewrite']/tot))

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for doc, rows in per_doc.items():
            with open(os.path.join(a.out, 'paper_%s.jsonl' % doc), 'w') as fh:
                for r in rows:
                    fh.write(json.dumps(r) + '\n')
        print('  wrote %d answer files to %s' % (len(per_doc), a.out))


if __name__ == '__main__':
    main()
