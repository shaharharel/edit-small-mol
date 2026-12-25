#!/usr/bin/env python
"""Do two independent extractors of the same paper find the same intents?

This settles whether a 100-500 paper run needs one extractor per paper or two. Every
paper so far was processed by exactly one extractor which then graded its own work, so
we have no reproducibility figure at all.

Counts alone are not the answer: 29 vs 42 intents could be the same 29 plus 13 extra, or
two disjoint readings of the same paper. What matters is overlap, measured two ways:

  QUOTE overlap        -- did they anchor on the same sentences? Compared on squashed text
                          with a containment test, because one extractor may quote a
                          sentence and the other the paragraph around it.
  TRANSFORMATION overlap -- did they find the same chemical edits? This is the one that
                          decides data yield, since the transformation is what retrieves
                          pairs from ChEMBL. Two different quotes supporting one edit are
                          corroboration, not two intents.

Usage:
  python scripts/extraction/lit_intent_agreement.py \
      --a data/lit_extract/intents --b data/lit_extract/intents_dup
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from lit_intent_aggregate import squash  # noqa: E402


def contains_either(x, y, min_len=40):
    """True if either squashed string contains the other (quote vs surrounding paragraph)."""
    if not x or not y:
        return False
    s, l = sorted((x, y), key=len)
    return len(s) >= min_len and s in l


STOP = {'the', 'a', 'an', 'of', 'at', 'in', 'on', 'to', 'and', 'or', 'with', 'group',
        'ring', 'moiety', 'substituent', 'position', 'analog', 'analogue', 'as', 'that',
        'not', 'stated', 'this', 'quote', 'any', 'e', 'g', 'i'}


def toks(s):
    return {w for w in re.split(r'[^a-z0-9]+', (s or '').lower()) if len(w) > 1 and w not in STOP}


def jacc(x, y):
    if not x and not y:
        return 1.0
    return len(x & y) / len(x | y) if (x | y) else 0.0


def trans_key(it):
    """Transformation identity as TOKEN SETS, not strings.

    A containment test on the free text scored these two as different transformations:
      A 'phenyl group at C-7 of the pyrazolo[3,4-d]pyrimidin-4-one'
      B 'phenyl group at C-7 of the pyrazolopyrimidine'
    They are the same edit. The free-text transformation is therefore NOT a canonical key
    -- which is also why pair retrieval has to run off the SMARTS, not off this field."""
    tr = it.get('transformation') or {}
    f, t = toks(tr.get('from')), toks(tr.get('to'))
    return (f, t) if (f or t) else None


def trans_match(x, y, thr=0.5):
    """Same edit if the 'to' groups agree, and the 'from' groups agree when both are given.
    'from' is often left null by one extractor and filled by the other."""
    if jacc(x[1], y[1]) < thr and (x[1] or y[1]):
        return False
    if x[0] and y[0] and jacc(x[0], y[0]) < thr:
        return False
    return True


def overlap(a_items, b_items, keyfn, matchfn):
    """Greedy one-to-one matching; returns (n_matched, unmatched_a, unmatched_b)."""
    bk = [keyfn(x) for x in b_items]
    used, matched = set(), []
    for i, x in enumerate(a_items):
        kx = keyfn(x)
        if not kx:
            continue
        for j, ky in enumerate(bk):
            if j in used or not ky:
                continue
            if matchfn(kx, ky):
                used.add(j)
                matched.append((i, j))
                break
    return matched, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    a = ap.parse_args()
    A, B = Path(a.a), Path(a.b)

    print(f"{'paper':24} {'nA':>4} {'nB':>4} {'quote∩':>7} {'jacc':>6} "
          f"{'trA':>4} {'trB':>4} {'tr∩':>5} {'trJacc':>7}")
    print('-' * 78)
    tot = dict(na=0, nb=0, q=0, tra=0, trb=0, tr=0)
    detail = {}
    for fb in sorted(B.glob('*.json')):
        fa = A / fb.name
        if not fa.exists():
            print(f'{fb.name[:24]:24}  (no counterpart in {A})')
            continue
        ia = json.loads(fa.read_text()).get('intents', [])
        ib = json.loads(fb.read_text()).get('intents', [])

        mq, _ = overlap(ia, ib, lambda it: squash(it.get('quote', '')), contains_either)
        ta = [x for x in ia if trans_key(x)]
        tb = [x for x in ib if trans_key(x)]
        mt, _ = overlap(ta, tb, trans_key, trans_match)

        def sm(items):
            out = set()
            for it in items:
                tr = it.get('transformation') or {}
                if tr.get('smarts_from') or tr.get('smarts_to'):
                    out.add((tr.get('smarts_from'), tr.get('smarts_to')))
            return out
        sa, sb = sm(ia), sm(ib)
        print(f'   SMARTS: A {len(sa)}, B {len(sb)}, identical {len(sa & sb)}')

        jq = len(mq) / (len(ia) + len(ib) - len(mq)) if (ia or ib) else 0
        jt = len(mt) / (len(ta) + len(tb) - len(mt)) if (ta or tb) else 0
        print(f'{fb.name[:24]:24} {len(ia):4d} {len(ib):4d} {len(mq):7d} {jq:6.2f} '
              f'{len(ta):4d} {len(tb):4d} {len(mt):5d} {jt:7.2f}')
        tot['na'] += len(ia); tot['nb'] += len(ib); tot['q'] += len(mq)
        tot['tra'] += len(ta); tot['trb'] += len(tb); tot['tr'] += len(mt)
        detail[fb.name] = dict(
            only_a=[x.get('quote', '')[:90] for i, x in enumerate(ia)
                    if i not in {m[0] for m in mq}][:6],
            only_b=[x.get('quote', '')[:90] for j, x in enumerate(ib)
                    if j not in {m[1] for m in mq}][:6])

    print('-' * 78)
    print(f"TOTAL  A {tot['na']} intents, B {tot['nb']} intents, both-found {tot['q']}")
    if tot['na'] and tot['nb']:
        print(f"  recall of A by B      {tot['q']/tot['na']:.0%}")
        print(f"  recall of B by A      {tot['q']/tot['nb']:.0%}")
        print(f"  union (two extractors) {tot['na'] + tot['nb'] - tot['q']}")
    if tot['tra'] and tot['trb']:
        print(f"  transformations: A {tot['tra']}, B {tot['trb']}, shared {tot['tr']} "
              f"-> union {tot['tra'] + tot['trb'] - tot['tr']}")
    print()
    for k, v in detail.items():
        print(f'== {k}: found only by A')
        for q in v['only_a']:
            print('   A:', q.replace('\n', ' '))
        print(f'== {k}: found only by B')
        for q in v['only_b']:
            print('   B:', q.replace('\n', ' '))


if __name__ == '__main__':
    main()
