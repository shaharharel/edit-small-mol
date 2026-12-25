#!/usr/bin/env python3
"""Estimate how many pairs a paper will yield by reading the paper, not its PDB record.

WHY THIS BEATS THE LIGAND COUNT. Ranking by distinct deposited ligands reaches Spearman ~0.59
against true pair count, and it has two structural problems: it is a property of the PDB record
rather than the paper, so it says nothing about whether the authors WROTE the SAR down, and it is
unavailable for the 464 package papers that fall outside the ligand filter.

The text is already on disk for every paper, so the features that actually matter can be measured
directly: how many distinct compound labels the paper discusses, whether it carries an SAR table,
how often it quotes potencies, how often it uses the vocabulary of analogue design. A paper with
sixty numbered compounds and four SAR tables is a medicinal-chemistry campaign; a paper with two
ligands and no compound numbering is a structural study.

CALIBRATION. Version A's package holds 514 papers whose text went through exactly this pipeline
AND whose true pair count is known from `expected_pairs.json`. That is a supervised set, so the
weights are fitted rather than guessed, and reported under 5-fold cross-validation so the quoted
correlation is out-of-sample.

THE SAME LIMIT AS THE LIGAND MODEL. The target is the PDB-detectable pair count, so this predicts
machine-findable pairs and under-counts what a human extracts from a paper whose analogues were
never crystallised. It is a ranking tool.
"""
import argparse
import collections
import csv
import json
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PAPERS = os.path.join(ROOT, 'data', 'source_papers')

CPD = re.compile(r'\bcompounds?\s+(\d{1,3}[a-z]{0,2})\b', re.I)
CPD2 = re.compile(r'\b(?:analogue?s?|inhibitors?|derivatives?)\s+(\d{1,3}[a-z]{0,2})\b', re.I)
POTENCY = re.compile(r'\b(?:IC\s?50|EC\s?50|K\s?[id]|pIC\s?50|Kd)\b', re.I)
SAR_TABLE = re.compile(r'^\s*Table\s+\d+[.:]?\s*[^\n]{0,120}'
                       r'(structure[-\s]activity|SAR|analogue?s|substitu|variation)',
                       re.I | re.M)
ANALOG = re.compile(r'\banalogue?s?\b', re.I)
SARWORD = re.compile(r'\b(?:structure[-\s]activity|SAR)\b', re.I)
SERIES = re.compile(r'\bseries\b', re.I)
EDITVERB = re.compile(r'\b(?:replac\w+|substitut\w+|introduc\w+|append\w+|truncat\w+|'
                      r'homolog\w+|swap\w+|install\w+)\b', re.I)
RATIONALE = re.compile(r'\b(?:in order to|to improve|to increase|to reduce|rational\w*|'
                       r'we reasoned|hypothesi\w+|designed to|guided by)\b', re.I)
PDBCODE = re.compile(r'\b(?:pdb\D{0,12})?\b([1-9][a-z0-9]{3})\b(?=[^a-z0-9]|$)', re.I)
TABLEROW = re.compile(r'^\s*\d{1,3}[a-z]{0,2}\s{2,}', re.M)

FEATS = ['log_cpd', 'log_maxcpd', 'has_sar_table', 'log_sar_tables', 'log_potency',
         'log_analog', 'log_sarword', 'log_series', 'log_editverb', 'log_rationale',
         'log_tablerow', 'log_words', 'log_pdb']


def features(text):
    labels = set(m.group(1).lower() for m in CPD.finditer(text))
    labels |= set(m.group(1).lower() for m in CPD2.finditer(text))
    nums = [int(re.match(r'\d+', l).group()) for l in labels if re.match(r'\d+', l)]
    sart = len(SAR_TABLE.findall(text))
    w = len(text.split())
    lg = lambda n: math.log1p(n)                                          # noqa: E731
    return {
        'log_cpd': lg(len(labels)),
        'log_maxcpd': lg(max(nums) if nums else 0),
        'has_sar_table': 1.0 if sart else 0.0,
        'log_sar_tables': lg(sart),
        'log_potency': lg(len(POTENCY.findall(text))),
        'log_analog': lg(len(ANALOG.findall(text))),
        'log_sarword': lg(len(SARWORD.findall(text))),
        'log_series': lg(len(SERIES.findall(text))),
        'log_editverb': lg(len(EDITVERB.findall(text))),
        'log_rationale': lg(len(RATIONALE.findall(text))),
        'log_tablerow': lg(len(TABLEROW.findall(text))),
        'log_words': lg(w),
        'log_pdb': lg(len(set(m.group(1).upper() for m in PDBCODE.finditer(text)))),
    }


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def ridge(X, y, lam=1.0):
    """Closed-form ridge with an intercept, pure python (p is 13, so this is trivial)."""
    n, p = len(X), len(X[0])
    Xb = [[1.0] + list(r) for r in X]
    p += 1
    A = [[sum(Xb[i][a] * Xb[i][b] for i in range(n)) + (lam if a == b and a > 0 else 0.0)
          for b in range(p)] for a in range(p)]
    bv = [sum(Xb[i][a] * y[i] for i in range(n)) for a in range(p)]
    # gaussian elimination
    for c in range(p):
        piv = max(range(c, p), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        bv[c], bv[piv] = bv[piv], bv[c]
        d = A[c][c] or 1e-12
        for r in range(c + 1, p):
            f = A[r][c] / d
            for k in range(c, p):
                A[r][k] -= f * A[c][k]
            bv[r] -= f * bv[c]
    w = [0.0] * p
    for c in range(p - 1, -1, -1):
        s = bv[c] - sum(A[c][k] * w[k] for k in range(c + 1, p))
        w[c] = s / (A[c][c] or 1e-12)
    return w


def predict(w, row):
    return w[0] + sum(wi * xi for wi, xi in zip(w[1:], row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sar_rationale_v1/papers'))
    ap.add_argument('--v2', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sar_rationale_v2'))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--lam', type=float, default=1.0)
    a = ap.parse_args()

    exp = json.load(open(os.path.join(PAPERS, 'expected_pairs.json')))

    # ---- calibration set -----------------------------------------------------------------
    cal = []
    for f in sorted(os.listdir(a.v1)):
        if not f.endswith('.txt'):
            continue
        pm = f[:-4]
        if pm not in exp:
            continue
        t = open(os.path.join(a.v1, f), errors='ignore').read()
        cal.append((pm, features(t), float(len(exp[pm].get('pairs') or []))))
    print('calibration papers: %d' % len(cal))

    X = [[c[1][k] for k in FEATS] for c in cal]
    y = [math.log1p(c[2]) for c in cal]
    truth = [c[2] for c in cal]

    # ---- cross-validated ranking quality -------------------------------------------------
    pred = [0.0] * len(cal)
    for f in range(a.folds):
        tr = [i for i in range(len(cal)) if i % a.folds != f]
        te = [i for i in range(len(cal)) if i % a.folds == f]
        w = ridge([X[i] for i in tr], [y[i] for i in tr], a.lam)
        for i in te:
            pred[i] = predict(w, X[i])
    print('\nranking quality against true pair count (out-of-sample, %d-fold)' % a.folds)
    print('  TEXT model                %.3f' % spearman(pred, truth))
    for k in ('log_cpd', 'log_maxcpd', 'log_tablerow', 'log_sar_tables', 'log_potency',
              'log_pdb', 'log_words'):
        print('  single feature %-12s %.3f' % (k, spearman([c[1][k] for c in cal], truth)))

    # the PDB ligand count, measured on these same papers for a fair comparison
    cand = {str(r['pmid']): r for r in json.load(open(os.path.join(
        PAPERS, 'v2_candidate_papers.json')))}
    sub = [(c, cand[c[0]]) for c in cal if c[0] in cand]
    if sub:
        print('  PDB ligand count          %.3f   (on the %d of these papers it covers)'
              % (spearman([r.get('n_ligands') or 0 for _, r in sub],
                          [c[2] for c, _ in sub]), len(sub)))

    w = ridge(X, y, a.lam)
    print('\nfitted weights (log1p target)')
    for k, wi in sorted(zip(FEATS, w[1:]), key=lambda kv: -abs(kv[1])):
        print('  %-16s %+.3f' % (k, wi))

    # ---- score every version B paper on disk ---------------------------------------------
    pdir = os.path.join(a.v2, 'papers')
    rows = []
    for i, f in enumerate(sorted(os.listdir(pdir))):
        if not f.endswith('.txt'):
            continue
        pm = f[:-4]
        fe = features(open(os.path.join(pdir, f), errors='ignore').read())
        est = math.expm1(predict(w, [fe[k] for k in FEATS]))
        rows.append({'pmid': pm, 'est_pairs': round(max(0.0, est), 2),
                     'n_compound_labels': int(math.expm1(fe['log_cpd'])),
                     'sar_tables': int(math.expm1(fe['log_sar_tables'])),
                     'potency_mentions': int(math.expm1(fe['log_potency']))})
        if (i + 1) % 1000 == 0:
            print('  scored %d' % (i + 1), flush=True)
    rows.sort(key=lambda r: -r['est_pairs'])
    tot = sum(r['est_pairs'] for r in rows)
    print('\nversion B: %d papers scored, %.0f estimated pairs (mean %.2f)'
          % (len(rows), tot, tot / len(rows)))
    run = 0.0
    marks, hit = [50, 80, 90], {}
    for i, r in enumerate(rows, 1):
        run += r['est_pairs']
        for m in marks:
            if m not in hit and run >= tot * m / 100.0:
                hit[m] = i
    for m in marks:
        print('  %2d%% of estimated pairs: top %5d papers (%2.0f%%)'
              % (m, hit[m], 100.0 * hit[m] / len(rows)))
    for n in (100, 250, 500, 1000, 2000):
        run = sum(r['est_pairs'] for r in rows[:n])
        print('    top %5d -> %6.0f pairs (%2.0f%%)' % (n, run, 100.0 * run / tot))

    out = os.path.join(PAPERS, 'v2_text_estimates.json')
    json.dump(rows, open(out, 'w'), indent=1)
    print('\nwrote %s' % out)
    print('\ntop 10 by text estimate')
    for r in rows[:10]:
        print('  %s  est %6.1f  labels %4d  sar_tables %2d'
              % (r['pmid'], r['est_pairs'], r['n_compound_labels'], r['sar_tables']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
