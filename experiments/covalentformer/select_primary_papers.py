#!/usr/bin/env python
"""Pick primary medicinal-chemistry optimisation papers out of a mixed pool, and say what was cut.

WHY THE POOL IS THE FIRST PROBLEM. The previous extraction round was tested on 20 papers of which
11 were reviews or QSAR method papers, and both extractors independently reported the same ceiling:
a review restates SAR at series level by construction, so the honest yield is about one citable
pair per 20-30 compounds, and most of the work goes down the refusal path. That measured the pool,
not the extraction. The training corpus, by contrast, is 99.8% primary papers.

So a paper earns a place here only if its title reads like a campaign that MADE compounds and
compared them. The scoring is deliberately blunt and auditable -- title text only, no PDF parsing --
because the point is to remove a known class of mismatch cheaply, not to rank papers finely.

WHAT GETS CUT, and why each class is useless for per-pair extraction:
  reviews              "recent advances", "recent developments", "a review", "perspective",
                       "from bench to clinic": they summarise other people's series.
  QSAR / modelling     "QSAR", "CoMFA", "3D-QSAR", "molecular docking study", "in silico",
                       "virtual screening", "molecular dynamics": no compounds are made, and
                       substituents appear only as R-group columns in a regression table.
  non-SAR synthesis    "green synthesis", "crystal structure of", "spectroscopic": no optimisation
                       narrative at all.

    python experiments/covalentformer/select_primary_papers.py --pdfs ~/Documents/first_1k \
        --n 20 --out selected_20.txt
"""
from __future__ import annotations

import argparse
import collections
import glob
import os
import random
import re

CUT = [
    ('review', r'\breview\b|recent advance|recent development|recent progress|\bperspective\b|'
               r'latest development|bench to clinic|\boverview\b|state of the art|'
               r'current status|an update\b|\bupdates?\b.*\binhibitors?\b'),
    ('qsar/modelling', r'\bQSAR\b|\bQSPR\b|CoMFA|CoMSIA|\bHQSAR\b|quantitative structure|'
                       r'in silico|virtual screening|molecular dynamics|docking stud|'
                       r'pharmacophore model|machine learning|neural network|'
                       r'molecular similarity|free energy perturbation'),
    ('not an optimisation paper', r'green synthesis|crystal structure of|spectroscop|'
                                  r'\bNMR stud|thermodynamic|photophysic|\bDFT\b'),
]
PREFER = (r'discovery of|design,? synthesis|synthesis and|structure[- ]activity|\bSAR\b|'
          r'optimi[sz]ation|lead optimi|identification of|novel .*(inhibitor|antagonist|agonist|'
          r'modulator)|series of|analogues of|\bhit to lead\b|fragment[- ]based')


def title_of(path):
    b = os.path.basename(path)[:-4]
    return b.split('__', 1)[1].replace('_', ' ') if '__' in b else b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdfs', required=True)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', default='')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--report-only', dest='report_only', action='store_true')
    a = ap.parse_args()

    pdfs = sorted(glob.glob(os.path.join(os.path.expanduser(a.pdfs), '*.pdf')))
    tally = collections.Counter()
    keep, cut_examples = [], collections.defaultdict(list)
    for p in pdfs:
        t = title_of(p)
        why = None
        for name, rx in CUT:
            if re.search(rx, t, re.I):
                why = name
                break
        if why:
            tally['cut: ' + why] += 1
            if len(cut_examples[why]) < 2:
                cut_examples[why].append(t[:76])
            continue
        score = len(re.findall(PREFER, t, re.I))
        keep.append((score, p, t))
        tally['kept'] += 1
        tally['  kept AND reads like a campaign' if score else '  kept but title is uninformative'] += 1

    print('pool: %d PDFs' % len(pdfs))
    for k, v in tally.most_common():
        print('  %-38s %4d (%4.1f%%)' % (k, v, 100.0 * v / len(pdfs)))
    for why, ex in cut_examples.items():
        print('  e.g. cut as %s:' % why)
        for e in ex:
            print('      %s' % e)

    # prefer titles that read like a campaign, then shuffle within that band for a fair sample
    rng = random.Random(a.seed)
    strong = [x for x in keep if x[0] > 0]
    rng.shuffle(strong)
    pick = strong[:a.n]
    print('\nselected %d of %d campaign-like papers' % (len(pick), len(strong)))
    for _s, _p, t in pick[:6]:
        print('  %s' % t[:92])
    if a.out and not a.report_only:
        with open(os.path.expanduser(a.out), 'w') as fh:
            for _s, p, _t in pick:
                fh.write(p + '\n')
        print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
