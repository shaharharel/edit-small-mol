#!/usr/bin/env python3
"""How to spend a fixed number of submissions: many papers thinly, or few papers deeply.

Version A shipped 514 papers at three labellers each and 1,529 submissions have come back, so the
question does not need assuming. Three independent reads of the same paper is a capture-recapture
experiment: pairs found by one labeller and missed by the others measure what a single read loses.

WHAT IS MEASURED HERE

  COVERAGE AT k READS. For each paper, the true pair count is estimated with Chao1 from the
  found-by-exactly-one and found-by-exactly-two counts, then coverage is read off empirically by
  subsetting the actual labeller sets -- every 1-subset, every 2-subset, the 3-subset. No
  independence assumption: real labellers correlate, because easy pairs are easy for everyone, and
  that correlation is exactly what makes the second read worth less than naive math predicts.

  YIELD PER PAPER FOR THE REAL TARGET. The PDB ligand count predicts crystallographic pairs. These
  submissions are author-stated rationale, which is what the job actually produces, so yield is
  taken from the submissions themselves and bucketed by the text narrative band -- giving, at last,
  a per-paper estimate calibrated on the right quantity.

Then a fixed submission budget is allocated every way and the captured-pair totals compared.
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')
sys.path.insert(0, HERE)
from estimate_pairs_from_text import features                              # noqa: E402


def norm(x):
    return re.sub(r'[^a-z0-9]', '', str(x or '').lower())


def pair_key(r):
    a, b = norm(r.get('compound_a')), norm(r.get('compound_b'))
    if not a or not b:
        return None
    return (a, b)


def load_submissions(subdir):
    """-> {pmid: {labeller: set(pair_key)}}, ignoring explicit no-pair submissions."""
    out = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(subdir, '*.json')):
        base = os.path.basename(f)[:-5]
        if '__' not in base:
            continue
        pmid, lab = base.split('__', 1)
        try:
            rows = json.load(open(f))
        except Exception:
            continue
        if isinstance(rows, dict):
            rows = rows.get('pairs') or rows.get('rows') or []
        keys = set()
        for r in rows:
            if not isinstance(r, dict):
                continue
            k = pair_key(r)
            if k:
                keys.add(k)
        out[pmid][lab] = keys
    return out


def chao1(counts):
    """Chao1 lower-bound estimate of true richness from a multiset of per-item detection counts."""
    s = len(counts)
    f1 = sum(1 for c in counts if c == 1)
    f2 = sum(1 for c in counts if c == 2)
    if f2 > 0:
        return s + (f1 * f1) / (2.0 * f2)
    return s + (f1 * (f1 - 1)) / 2.0


def band(fe):
    n = int(math.expm1(fe['log_cpd']))
    t = int(math.expm1(fe['log_sar_tables']))
    if t > 0 or n >= 10:
        return 'rich'
    if n >= 3:
        return 'some'
    return 'none'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sar_rationale_v1'))
    ap.add_argument('--v2', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sar_rationale_v2'))
    ap.add_argument('--budget', type=int, default=1500)
    a = ap.parse_args()

    subs = load_submissions(os.path.join(a.v1, 'submissions'))
    full = {p: d for p, d in subs.items() if len(d) >= 3}
    print('papers with submissions: %d   with all three labellers: %d' % (len(subs), len(full)))

    # ---- coverage at k reads -------------------------------------------------------------
    cov = {1: [], 2: [], 3: []}
    est_tot, union_tot, per_lab = 0.0, 0, []
    for pmid, d in full.items():
        labs = sorted(d)[:3]
        sets = [d[l] for l in labs]
        union = set().union(*sets)
        if not union:
            continue
        counts = [sum(1 for s in sets if k in s) for k in union]
        n_hat = max(chao1(counts), float(len(union)))
        est_tot += n_hat
        union_tot += len(union)
        per_lab.extend(len(s) for s in sets)
        cov[1].append(statistics.mean(len(s) / n_hat for s in sets))
        cov[2].append(statistics.mean(
            len(sets[i] | sets[j]) / n_hat
            for i in range(3) for j in range(i + 1, 3)))
        cov[3].append(len(union) / n_hat)

    print('\nCOVERAGE OF THE ESTIMATED TRUE PAIRS (Chao1), measured on %d papers' % len(cov[1]))
    for k in (1, 2, 3):
        print('  %d labeller%s  %5.1f%%' % (k, ' ' if k == 1 else 's', 100 * statistics.mean(cov[k])))
    print('  marginal gain of the 2nd read  %+.1f pts' %
          (100 * (statistics.mean(cov[2]) - statistics.mean(cov[1]))))
    print('  marginal gain of the 3rd read  %+.1f pts' %
          (100 * (statistics.mean(cov[3]) - statistics.mean(cov[2]))))
    print('  observed union %d pairs; Chao1 says the truth is about %.0f' % (union_tot, est_tot))

    # ---- real per-paper yield, by narrative band -----------------------------------------
    pdir1 = os.path.join(a.v1, 'papers')
    yields = collections.defaultdict(list)
    for pmid, d in subs.items():
        fp = os.path.join(pdir1, '%s.txt' % pmid)
        if not os.path.exists(fp):
            continue
        b = band(features(open(fp, errors='ignore').read()))
        yields[b].append(len(set().union(*d.values())) if d else 0)
    print('\nACTUAL AUTHOR-STATED PAIRS PER PAPER (union of the labellers), by text band')
    mean_yield = {}
    for b in ('rich', 'some', 'none'):
        v = yields.get(b, [])
        if v:
            mean_yield[b] = statistics.mean(v)
            print('  %-5s n=%3d  mean %5.2f  median %3.0f  zero-pair %2.0f%%'
                  % (b, len(v), statistics.mean(v), statistics.median(v),
                     100 * sum(1 for x in v if x == 0) / len(v)))

    # ---- version B composition, in the shipped rank order ---------------------------------
    rows = list(csv.DictReader(open(os.path.join(a.v2, 'ASSIGNMENTS.tsv')), delimiter='\t'))
    rows = [r for r in rows if r.get('priority') == 'A']
    ranked = [mean_yield.get(r.get('narrative'), 0.0) for r in rows]
    print('\nversion B tier A: %d papers; expected author-stated pairs %.0f'
          % (len(rows), sum(ranked)))

    # ---- the allocation question ----------------------------------------------------------
    print('\nSPENDING %d SUBMISSIONS' % a.budget)
    print('  %-34s %7s %8s %10s' % ('allocation', 'papers', 'cov', 'pairs'))
    best = None
    for k in (1, 2, 3):
        npap = min(a.budget // k, len(rows))
        gross = sum(ranked[:npap])
        c = statistics.mean(cov[k])
        got = gross * c
        print('  %-34s %7d %7.1f%% %10.0f'
              % ('%d labeller%s x %d papers' % (k, '' if k == 1 else 's', npap),
                 npap, 100 * c, got))
        if best is None or got > best[1]:
            best = (k, got)
    print('\n  best by captured pairs: %d labeller(s) per paper' % best[0])
    print('  NOTE: k=1 yields no overlap, so recall becomes unmeasurable and nothing')
    print('        detects a labeller who quietly reports no pairs.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
