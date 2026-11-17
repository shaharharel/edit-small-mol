#!/usr/bin/env python
"""Score LLM-ladder generations: SITE prediction and ANALOGUE quality, per fold, never pooled.

TWO TASKS, TWO FLOORS, AND THE FLOORS ARE THE WHOLE POINT.

SITE PREDICTION. Rung 3's response is "Residue: <NUC>\\nAnalogue: <SMILES>" and the reaction
vector is withheld from the prompt, so the residue is a genuine prediction. Its null is NOT
1/8 and NOT 0.5 -- it is the fold's own MAJORITY CLASS, because a constant predictor gets that
for free. Measured from the built data:
    mpro  1895 rows, CYS 1894  -> majority 99.95%.  Site prediction on Mpro is UNINFORMATIVE by
                                  construction and must never be quoted as evidence of learning.
    test   373 rows, CYS  186  -> majority 49.9%.   This is the only informative fold.
    valid  406 rows, SER  208  -> majority 51.2%.   Note SER leads valid while CYS leads train --
                                  protein-disjointness working, but valid and train are DIFFERENT
                                  populations, so cross-fold site numbers are not like-for-like.
Quoting a pooled site accuracy would be dominated by Mpro (1895 of 2674 rows = 71%) and would
read as ~90% skill that is entirely the Mpro constant. Pooling is refused here in code.

ANALOGUE QUALITY reuses the CovRXN conventions so the two architectures are comparable: validity,
copy-the-hit rate, novelty vs train, and OP obedience on the SIGN of heavy-atom change over
direction-bearing OP classes only (GROW/LINK_EXTEND bigger, TRIM/LINK_SHORTEN smaller;
REPLACE/NONE carry no direction and are EXCLUDED AND COUNTED, never scored as failures).
OP obedience has its own floor -- regression to the mean -- which on the CovRXN arms measured
63.2%. Against 0.5 it would look like strong steering; it is not.
"""
from __future__ import annotations
import os, sys, json, re, math, argparse, collections
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

BIGGER = {'GROW', 'LINK_EXTEND'}
SMALLER = {'TRIM', 'LINK_SHORTEN'}
RES_RE = re.compile(r'Residue:\s*([A-Z]{3})', re.I)
ANA_RE = re.compile(r'Analogue:\s*(\S+)')


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def heavy(s):
    m = Chem.MolFromSmiles(s) if s else None
    return m.GetNumHeavyAtoms() if m is not None else None


def parse(text):
    r = RES_RE.search(text or '')
    a = ANA_RE.search(text or '')
    return (r.group(1).upper() if r else None), (a.group(1) if a else None)


def score_fold(rows, train_mols):
    site_ok = site_n = 0
    truth = collections.Counter()
    valid = copy = novel = 0
    gen_n = 0
    ob_ok = ob_n = 0
    exc = collections.Counter()
    site_parse_fail = 0
    noop_directional = 0
    novel_noncopy = noncopy = 0
    for r in rows:
        pred_res, pred_ana = parse(r.get('generated', ''))
        true_res = r['nucleophile']
        # IS THIS ARM EVEN ASKED FOR A RESIDUE? The three rung-3 variants differ ONLY in their
        # output format, and R3_SMILES deliberately emits no "Residue:" line at all. Charging its
        # missing residue as WRONG made site_vs_floor read 0 - 0.51 = -51 points, i.e. the control
        # arm looked catastrophically bad at a task it was never given. That is #235's bug class
        # (a metric computed over zero applicable rows and reported as a number). Applicability is
        # decided from the REFERENCE output, never from the model's, so a model cannot duck the
        # metric by omitting the line.
        site_applicable = bool(RES_RE.search(r.get('output', '') or ''))
        if site_applicable:
            truth[true_res] += 1
            site_n += 1
            if pred_res is None:
                site_parse_fail += 1       # counted separately, per #103/#107: a SCORER failure
            site_ok += int(pred_res == true_res)   # and still charged as wrong (conservative)
        gen_n += 1
        c = canon(pred_ana)
        if c is None:
            exc['unparseable'] += 1
            continue
        valid += 1
        is_copy = (c == canon(r['hit']))
        if is_copy:
            copy += 1
        else:
            noncopy += 1
        if c not in train_mols:
            novel += 1
            if not is_copy:
                novel_noncopy += 1
        op = r.get('op')
        want = 1 if op in BIGGER else (-1 if op in SMALLER else 0)
        if not want:
            exc['no_direction'] += 1
            continue
        h, g = heavy(r['hit']), heavy(c)
        if h is None or g is None or g == h:
            exc['no_size_change'] += 1
            # A DIRECTION WAS REQUESTED AND THE MODEL DID NOT MOVE. That is a failure to obey,
            # not an inapplicable row, and it must be countable -- otherwise a model that copies
            # the hit verbatim is EXCLUDED FROM ITS OWN DENOMINATOR and can never score badly.
            # #231 measured 67.8% verbatim copies on the transfer cohort, so this is the live
            # failure mode, not a hypothetical one.
            if h is not None and g is not None:
                noop_directional += 1
            continue
        ob_n += 1
        ob_ok += int((1 if g > h else -1) == want)
    maj = max(truth.values()) / max(sum(truth.values()), 1) if truth else 0.0
    strict_n = ob_n + noop_directional
    return {
        'n': len(rows),
        # None, not 0.0, when the arm was never asked for a residue -- a number here is a lie that
        # ranks R3_SMILES last on a task it does not have. Downstream tables must print 'n/a'.
        'site_acc': (site_ok / site_n) if site_n else None, 'site_n': site_n,
        'site_applicable': site_n > 0,
        'site_parse_fail': site_parse_fail,
        'site_acc_parsed': (site_ok / max(site_n - site_parse_fail, 1)) if site_n else None,
        'site_majority_floor': maj if site_n else None,
        'site_vs_floor': (site_ok / site_n - maj) if site_n else None,
        'site_informative': (maj < 0.90) if site_n else False,
        'validity': valid / max(gen_n, 1),
        'copy_rate': copy / max(valid, 1),
        'novelty': novel / max(valid, 1),
        # `novelty` counts a row novel whenever the output is absent from TRAIN -- including when
        # the output is a verbatim copy of THIS row's own hit, which is not novel in any useful
        # sense. Report the copy-excluded version beside it so the two cannot be read apart.
        'novelty_noncopy': novel_noncopy / max(noncopy, 1), 'noncopy_n': noncopy,
        'op_obedience': ob_ok / max(ob_n, 1), 'op_n': ob_n,
        'op_obedience_strict': ob_ok / max(strict_n, 1), 'op_strict_n': strict_n,
        'op_noop_directional': noop_directional,
        'excluded': dict(exc),
        'truth_dist': dict(truth.most_common()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', required=True, help='jsonl with the rung3 row + a "generated" field')
    ap.add_argument('--train', default='data/ladder/rung3_train.jsonl')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    train_mols = set()
    for l in open(a.train):
        d = json.loads(l)
        for k in ('hit', 'analogue'):
            c = canon(d.get(k))
            if c:
                train_mols.add(c)

    rows = [json.loads(l) for l in open(a.gen)]
    by_fold = collections.defaultdict(list)
    for r in rows:
        by_fold[r.get('fold', 'unknown')].append(r)

    out = {}
    print('%-8s %6s %9s %7s %9s %9s %7s %9s %9s'
          % ('fold', 'n', 'site_acc', 'floor', 'vs floor', 'validity', 'copy', 'OP obey', 'OP strict'))
    for fold, rs in sorted(by_fold.items()):
        s = score_fold(rs, train_mols)
        out[fold] = s
        if not s['site_applicable']:
            # This arm emits no residue by design (R3_SMILES). 'n/a', never a number.
            flag = '  <- arm emits NO residue by design; site is n/a, NOT a failure'
            sa = fl = vf = 'n/a'
        else:
            flag = '' if s['site_informative'] else '  <- floor >=90%, site NOT informative'
            sa = '%.1f%%' % (100 * s['site_acc'])
            fl = '%.1f%%' % (100 * s['site_majority_floor'])
            vf = '%+.1f pt' % (100 * s['site_vs_floor'])
        print('%-8s %6d %9s %7s %9s %8.1f%% %6.1f%% %7.1f%% %7.1f%%%s'
              % (fold, s['n'], sa, fl, vf, 100 * s['validity'], 100 * s['copy_rate'],
                 100 * s['op_obedience'], 100 * s['op_obedience_strict'], flag))
        print('         OP n %d (lenient) vs %d (strict: +%d directional no-ops charged as '
              'failures) | site parse-fail %d | novelty %.1f%% -> %.1f%% copy-excluded'
              % (s['op_n'], s['op_strict_n'], s['op_noop_directional'], s['site_parse_fail'],
                 100 * s['novelty'], 100 * s['novelty_noncopy']))
    print('\nPOOLING REFUSED: Mpro is 71%% of rows and 99.95%% one class; a pooled site number')
    print('would read as skill that is entirely the Mpro constant.')
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=2)
        print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
