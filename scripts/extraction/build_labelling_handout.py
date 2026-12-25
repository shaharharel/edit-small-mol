#!/usr/bin/env python3
"""Build the self-contained folder of work handed to external medicinal chemists.

Each paper becomes one text file, each worker returns one JSON file per paper, and two or three
workers cover the same paper independently so that coverage can be measured rather than assumed.

WHAT MUST NOT BE IN THE FOLDER. `expected_pairs.json` is the independent answer key: it is derived
from the PDB, not from the papers, and it says how many analogue pairs each paper really contains.
If a worker can see that count they will stop when they reach it, and the one external check we
have -- did they find what the PDB says is there -- stops meaning anything. So the handout carries
no pair counts, no accession lists, and no ligand structures. This script asserts that before it
finishes, because the cost of getting it wrong is silent and permanent.

WHY ONE FILE PER PAPER rather than the five-paper batches used internally: two workers on the same
paper must not see each other's scope, assignment has to be per paper, and a worker who abandons a
file should cost one paper rather than five.
"""
import argparse
import collections
import csv
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
sys.path.insert(0, HERE)
from prepare_extraction_batches import load_paper_text          # noqa: E402

FORBIDDEN = ('expected_pairs', 'n_expected_pairs', 'ANSWER', 'answer_key')
# Papers whose answers are visible somewhere a worker can see, so their output would not be
# independent. A rebuild silently put all four back once, which is why this lives in the script
# rather than in a one-off deletion:
#   32302123, 32275432  used as the worked example at some point
#   41536431            CONTRACT.md quotes its empty-result answer and reason
#   40748031, 36153472  CONTRACT.md describes them distinctively as "extract nothing" archetypes
ANSWER_VISIBLE = {'32302123', '32275432', '41536431', '40748031', '36153472'}
# Papers whose supplied text is too short to do the job -- abstract-only records and failed PDF
# conversions. A worker cannot tell these from a paper that genuinely holds no pairs, so three
# people would each file a false "no pairs" and we would bank it as a true empty.
MIN_PAPER_BYTES = 15000


def already_extracted(xtr):
    """pmids that already have pairs from the internal run -- used to pick calibration papers."""
    done = set()
    if not os.path.isdir(xtr):
        return done
    for f in os.listdir(xtr):
        if f.startswith('batch_') and f.endswith('.json') and 'PENDING' not in f:
            try:
                for r in json.load(open(os.path.join(xtr, f))):
                    done.add(str(r.get('pmid')))
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser('~/Downloads/covalentformer_labelling_task'))
    ap.add_argument('--budget', type=int, default=45000)
    ap.add_argument('--calibration', type=int, default=10,
                    help='papers we have already done internally, included so that worker output '
                         'can be compared against ours without telling them which they are')
    ap.add_argument('--labelers-per-paper', type=int, default=3)
    a = ap.parse_args()

    expected = json.load(open(os.path.join(PAPERS, 'expected_pairs.json')))
    done = already_extracted(os.path.join(PAPERS, 'extracted_full'))

    # richest-first within each group, so the first assignments are the most valuable
    todo = sorted((p for p in expected if p not in done and p not in ANSWER_VISIBLE),
                  key=lambda p: -len(expected[p]['pairs']))
    calib = sorted((p for p in expected if p in done and p not in ANSWER_VISIBLE),
                   key=lambda p: -len(expected[p]['pairs']))[:a.calibration]
    selected = todo + calib

    pdir = os.path.join(a.out, 'papers')
    if os.path.exists(pdir):
        shutil.rmtree(pdir)
    os.makedirs(pdir)
    os.makedirs(os.path.join(a.out, 'submissions'), exist_ok=True)

    rows, written, skipped = [], 0, []
    for pm in selected:
        v = expected[pm]
        txt, src = load_paper_text(PAPERS, pm, a.budget)
        if not txt:
            skipped.append(pm)
            continue
        header = (
            '=' * 78 + '\n'
            'PAPER %s\n'
            'JOURNAL: %s %s\n'
            'DOI: %s\n'
            'TITLE: %s\n'
            'TEXT SOURCE: %s\n'
            % (pm, v.get('journal'), v.get('year'), v.get('doi'), v.get('title'),
               'publisher XML' if src == 'jats' else 'converted from the PDF') +
            '=' * 78 + '\n\n')
        body = header + txt
        if len(body.encode()) < MIN_PAPER_BYTES:
            skipped.append('%s (only %d bytes of text)' % (pm, len(body.encode())))
            continue
        open(os.path.join(pdir, '%s.txt' % pm), 'w').write(body)
        written += 1
        rows.append({'pmid': pm, 'journal': (v.get('journal') or '')[:40], 'year': v.get('year'),
                     'doi': v.get('doi') or '', 'title': (v.get('title') or '')[:110],
                     'text_source': 'xml' if src == 'jats' else 'pdf',
                     'labelers_wanted': a.labelers_per_paper})

    with open(os.path.join(a.out, 'ASSIGNMENTS.tsv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, delimiter='\t',
                           fieldnames=['pmid', 'journal', 'year', 'doi', 'title',
                                       'text_source', 'labelers_wanted'])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---- the assertion that matters -------------------------------------------------
    leaks = []
    for root, _, files in os.walk(a.out):
        for f in files:
            p = os.path.join(root, f)
            if any(k in f for k in FORBIDDEN):
                leaks.append(p)
                continue
            if f.endswith(('.tsv', '.json', '.md')):
                try:
                    body = open(p, errors='ignore').read()
                except Exception:
                    continue
                for k in FORBIDDEN:
                    if k in body:
                        leaks.append('%s (contains %r)' % (p, k))
    print('papers written      : %d' % written)
    if skipped:
        print('papers with no text : %d (%s)' % (len(skipped), ', '.join(skipped[:5])))
    print('calibration included: %d (not marked as such anywhere in the folder)' % len(calib))
    print('labelers per paper  : %d  -> %d submissions expected'
          % (a.labelers_per_paper, written * a.labelers_per_paper))
    print('total size          : %.1f MB'
          % (sum(os.path.getsize(os.path.join(pdir, f)) for f in os.listdir(pdir)) / 1e6))
    if leaks:
        print('\nANSWER-KEY LEAK -- do not send this folder:')
        for l in leaks:
            print('   %s' % l)
        return 1
    print('\nno answer-key material in the folder (checked names and contents for %s)'
          % ', '.join(FORBIDDEN))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
