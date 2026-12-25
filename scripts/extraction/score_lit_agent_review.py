#!/usr/bin/env python
"""Score the agent-chemist review of the 100-paper extraction, and answer the two decisions.

DECISION 1 -- can we run the remaining 1,000 papers as-is?
    Answered by per-question precision on the whole sample, read as a funnel: a record is
    only usable if the quote is real AND the purpose is the authors' AND the transformation
    is a usable from->to. Reporting the three separately is the point, because they fail at
    very different rates and the fix for each is different.

DECISION 2 -- one extractor or two?
    Answered by the stratum contrast: records both extractors found (`agreed`) against those
    only one found (`only_e1`, `only_e2`). If a single-extractor record is about as likely to
    be kept as an agreed one, the second pass is buying real yield; if it is much less likely,
    the second pass is buying noise. The stratum is held in the panel KEY file, outside the
    handed-out package, so no reviewer could see it.

AGREEMENT. Three reviewers scored every item independently. Reported as exact three-way
unanimity and as pairwise agreement per question, so a precision figure can be read next to
how reproducible it is. Majority is used for the headline numbers; items where all three
disagree are counted separately rather than silently broken by a tie-rule.

Usage:
  python scripts/extraction/score_lit_agent_review.py \
      --returned <scratch>/lit_agent_review/returned \
      --key ~/Downloads/covalentformer_labelling_task/lit_chemist_panel__KEY.json
"""
import argparse
import collections
import itertools
import json
import os
from pathlib import Path

QS = ('quote_real', 'purpose_genuine', 'transformation_correct', 'keep')
GOOD = {'quote_real': {'yes'},
        'purpose_genuine': {'authors', 'na'},
        'transformation_correct': {'correct'},
        'keep': {'keep'}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--returned', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--json-out')
    a = ap.parse_args()

    key = json.loads(Path(os.path.expanduser(a.key)).read_text())
    strata = key['strata']
    ans = collections.defaultdict(dict)          # item -> reviewer -> answers
    for f in sorted(Path(os.path.expanduser(a.returned)).glob('*.json')):
        d = json.loads(f.read_text())
        rv = d.get('reviewer') or f.stem.split('__')[0]
        for item, v in (d.get('answers') or {}).items():
            ans[item][rv] = v
    reviewers = sorted({r for v in ans.values() for r in v})
    print(f'{len(ans)} items scored by {len(reviewers)} reviewers {reviewers}')
    full = [i for i, v in ans.items() if len(v) == len(reviewers)]
    print(f'{len(full)} items have all {len(reviewers)} reviews\n')

    # ---------- agreement ----------
    print('=== AGREEMENT (items with all reviewers) ===')
    print(f"{'question':24} {'unanimous':>10} {'pairwise':>10} {'3-way split':>12}")
    print('-' * 60)
    agree = {}
    for q in QS:
        una = pw = pwn = split = 0
        for i in full:
            vals = [ans[i][r].get(q) for r in reviewers]
            if len(set(vals)) == 1:
                una += 1
            if len(set(vals)) == len(vals):
                split += 1
            for x, y in itertools.combinations(vals, 2):
                pwn += 1
                pw += (x == y)
        agree[q] = dict(unanimous=una / len(full), pairwise=pw / pwn,
                        three_way_split=split / len(full))
        print(f'{q:24} {una/len(full):9.1%} {pw/pwn:10.1%} {split/len(full):11.1%}')

    # ---------- majority verdict ----------
    def maj(i, q):
        c = collections.Counter(ans[i][r].get(q) for r in ans[i])
        top, n = c.most_common(1)[0]
        return top if n > 1 or len(ans[i]) == 1 else None

    print('\n=== PER-QUESTION VERDICT (majority of 3) ===')
    dist = {}
    for q in QS:
        c = collections.Counter(maj(i, q) for i in full)
        dist[q] = {str(k): v for k, v in c.items()}
        tot = sum(c.values())
        good = sum(v for k, v in c.items() if k in GOOD[q])
        print(f'{q:24} {good}/{tot} = {good/tot:5.1%} acceptable   '
              + ' '.join(f'{k}={v}' for k, v in c.most_common()))

    # the funnel: every stage must pass
    ok_q = {i for i in full if maj(i, 'quote_real') == 'yes'}
    ok_p = {i for i in ok_q if maj(i, 'purpose_genuine') in ('authors', 'na')}
    ok_t = {i for i in ok_p if maj(i, 'transformation_correct') == 'correct'}
    ok_k = {i for i in full if maj(i, 'keep') == 'keep'}
    print(f'\n=== FUNNEL ===')
    print(f'  quote real and on-topic          {len(ok_q):4} / {len(full)} = {len(ok_q)/len(full):5.1%}')
    print(f'  + purpose is the authors\' or none {len(ok_p):4} / {len(full)} = {len(ok_p)/len(full):5.1%}')
    print(f'  + transformation usable           {len(ok_t):4} / {len(full)} = {len(ok_t)/len(full):5.1%}')
    print(f'  reviewers would KEEP              {len(ok_k):4} / {len(full)} = {len(ok_k)/len(full):5.1%}')

    # fabrication specifically -- the failure the whole pipeline is built to avoid
    fab = [i for i in full if maj(i, 'purpose_genuine') in ('invented', 'overreach')]
    print(f'\n  purpose INVENTED or OVERREACHED   {len(fab):4} / {len(full)} = {len(fab)/len(full):5.1%}')

    # ---------- decision 2: the stratum contrast ----------
    print('\n=== ONE EXTRACTOR OR TWO? (stratum contrast) ===')
    print(f"{'stratum':12} {'n':>4} {'keep':>8} {'quote ok':>9} {'purpose ok':>11} "
          f"{'transf ok':>10} {'fabricated':>11}")
    print('-' * 70)
    byst = {}
    for st in ('agreed', 'only_e1', 'only_e2'):
        items = [i for i in full if strata.get(i) == st]
        if not items:
            continue
        n = len(items)
        k = sum(1 for i in items if maj(i, 'keep') == 'keep')
        qo = sum(1 for i in items if maj(i, 'quote_real') == 'yes')
        po = sum(1 for i in items if maj(i, 'purpose_genuine') in ('authors', 'na'))
        to = sum(1 for i in items if maj(i, 'transformation_correct') == 'correct')
        fb = sum(1 for i in items if maj(i, 'purpose_genuine') in ('invented', 'overreach'))
        byst[st] = dict(n=n, keep=k / n, quote_ok=qo / n, purpose_ok=po / n,
                        transformation_ok=to / n, fabricated=fb / n)
        print(f'{st:12} {n:4} {k/n:7.1%} {qo/n:8.1%} {po/n:10.1%} {to/n:9.1%} {fb/n:10.1%}')

    if {'agreed', 'only_e1', 'only_e2'} <= set(byst):
        ag = byst['agreed']['keep']
        un = ((byst['only_e1']['keep'] * byst['only_e1']['n']
               + byst['only_e2']['keep'] * byst['only_e2']['n'])
              / (byst['only_e1']['n'] + byst['only_e2']['n']))
        print(f'\n  keep rate: agreed {ag:.1%} vs single-extractor {un:.1%} '
              f'(ratio {un/ag:.2f}x)' if ag else '')
        # Fisher exact on keep, agreed vs pooled-unique
        try:
            from scipy.stats import fisher_exact
            ka = round(byst['agreed']['keep'] * byst['agreed']['n'])
            na = byst['agreed']['n']
            nu = byst['only_e1']['n'] + byst['only_e2']['n']
            ku = round(un * nu)
            odds, p = fisher_exact([[ka, na - ka], [ku, nu - ku]])
            print(f'  Fisher exact on keep, agreed vs unique: p = {p:.4f} '
                  f'(odds {odds:.2f})')
        except Exception as e:
            print(f'  (no scipy: {e})')

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(
            {'n_items': len(full), 'reviewers': reviewers, 'agreement': agree,
             'distributions': dist, 'by_stratum': byst,
             'funnel': {'quote_ok': len(ok_q), 'purpose_ok': len(ok_p),
                        'transformation_ok': len(ok_t), 'keep': len(ok_k),
                        'fabricated': len(fab), 'n': len(full)}}, indent=1))
        print(f'\nwrote {a.json_out}')


if __name__ == '__main__':
    main()
