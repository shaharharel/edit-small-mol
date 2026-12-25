#!/usr/bin/env python3
"""Build the held-out benchmark: which PAPERS are the test set, and what each one's answer pool is.

THE CONSTRAINT THAT DICTATES THE DESIGN. A held-out set cannot be widened after the fact. The v8
arms trained today (`v8all`, `v8all_R`, `v8all_M`, `v8uniq`) saw 1,884 of the corpus's 1,917
papers, so the only papers clean for them are the 33 already pinned. v6cap3, trained on the v6
corpus, never saw 1,364 of the v8 papers. Intersecting those gives exactly 33 papers usable for
every model we already have -- which is why today's arguments about whether a 0.035 effect was
noise could not be settled.

So the set is built as a SUPERSET of the pinned 33:

    tier "both"  -- the 33 papers outside BOTH v6's and today's v8 training. Every model ever
                    trained here can be scored on these, today's arms included. Small, but the
                    only apples-to-apples slice that exists.
    tier "new"   -- papers outside v6 training only. v6cap3 and every FUTURE v8 arm can be scored
                    on them, provided those arms are trained with this file as their val_docs.
                    Arms already trained saw them and must NOT be reported on this tier.

Reporting both tiers side by side is the honest form: the wide tier for power, the narrow tier to
show the wide one is not flattering a model through contamination.

WHAT A PAPER NEEDS TO BE USABLE. The headline metrics are per-paper retrieval -- what fraction of
the analogues this paper actually made does the model propose, and does it hit the row's OWN
analogue (exact) or another of the paper's (series). A paper contributing one analogue cannot
distinguish exact from series and makes the retrieval denominator 1, so `--min-analogues` (default
3) is a requirement, not a preference. The analogue POOL is written per paper here rather than
recomputed at scoring time, because the pool must exclude the row's own input: counting the input
as a series hit scored echo-the-hit at 46.3%, double any real model.

COVALENT PROGRAMMES are tagged, not separated, by matching the analogue against the electrophile
SMARTS the programme actually uses. A paper is covalent if any of its analogues carries a warhead.
They are reported as their own slice because the covalent arm is the programme this feeds.

Usage:
  python build_eval_set.py --corpus data/v8_arms/sft_out_v8all/sft_pocket.jsonl \
      --v6-corpus data/v6_corpus_all/sft_pocket_9k.jsonl \
      --out-docs data/v8/eval_docs_strong.txt --out-bench data/v8/eval_bench.json --n-new 170
"""
import argparse
import collections
import json
import os
import random

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

# The electrophiles this programme actually works on. Deliberately narrow: a loose SMARTS such as
# a bare C=C tags half of medicinal chemistry as covalent and the slice stops meaning anything.
WARHEADS = {
    'acrylamide': 'C=CC(=O)N',
    'propiolamide': 'C#CC(=O)N',
    'chloroacetamide': 'ClCC(=O)N',
    'fluorosulfate': 'OS(=O)(=O)F',
    'vinylsulfone': 'C=CS(=O)(=O)',
    'cyanoacrylamide': 'N#CC=CC(=O)N',
    'nitrile_warhead': '[CX2]#[NX1]',
    'epoxide': 'C1OC1',
    'aldehyde_warhead': '[CX3H1](=O)',
}
WARHEAD_MOLS = {k: Chem.MolFromSmarts(v) for k, v in WARHEADS.items()}


def canon(s):
    t = (s or '').strip()
    if not t:
        return None
    m = Chem.MolFromSmiles(t)
    if m is None or m.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(m)


def warheads_of(smiles):
    m = Chem.MolFromSmiles(smiles or '')
    if m is None:
        return []
    # nitrile and aldehyde alone are too common to call a programme covalent; they count only
    # alongside a stronger match, so they are reported but not used by `is_covalent`.
    return [k for k, q in WARHEAD_MOLS.items() if q is not None and m.HasSubstructMatch(q)]


STRONG = {'acrylamide', 'propiolamide', 'chloroacetamide', 'fluorosulfate', 'vinylsulfone',
          'cyanoacrylamide', 'epoxide'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--v6-corpus', required=True,
                    help='the v6 corpus, to learn which papers v6cap3 was TRAINED on')
    ap.add_argument('--pinned', default='data/v8/val_docs_v6_compatible.txt')
    ap.add_argument('--out-docs', required=True)
    ap.add_argument('--out-bench', required=True)
    ap.add_argument('--n-new', type=int, default=170,
                    help='papers to add beyond the pinned tier')
    ap.add_argument('--min-analogues', type=int, default=3,
                    help='distinct analogues a paper must contribute to be usable')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.corpus) if l.strip()]
    v6 = [json.loads(l) for l in open(a.v6_corpus) if l.strip()]
    v6_train = {r['doc_id'] for r in v6 if r.get('split') == 'train'}
    v8_train = {r['doc_id'] for r in rows if r.get('split') == 'train'}
    pinned = {x.strip() for x in open(a.pinned) if x.strip()} if os.path.exists(a.pinned) else set()

    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r['doc_id']].append(r)

    # Per paper: the analogue pool, the targets, the warheads, and whether each tier may use it.
    info = {}
    for doc, rs in by_doc.items():
        pool = sorted({c for c in (canon(r['analogue_smiles']) for r in rs) if c})
        inputs = sorted({c for c in (canon(r['input_smiles']) for r in rs) if c})
        wh = sorted({w for r in rs for w in warheads_of(r['analogue_smiles'])})
        info[doc] = {
            'doc_id': doc,
            'rows': len(rs),
            'analogue_pool': pool,
            'n_analogues': len(pool),
            'inputs': inputs,
            'targets': sorted({r.get('target_chembl_id') for r in rs if r.get('target_chembl_id')}),
            'target_name': rs[0].get('target'),
            'warheads': wh,
            'is_covalent': bool(set(wh) & STRONG),
            'seen_by_v6': doc in v6_train,
            'seen_by_v8_today': doc in v8_train,
        }

    usable = {d: v for d, v in info.items()
              if v['n_analogues'] >= a.min_analogues and not v['seen_by_v6']}
    tier_both = sorted(d for d, v in usable.items() if not v['seen_by_v8_today'])
    # Keep every pinned paper in the set even if it is short: the old arms have nothing else, and
    # dropping one would silently change the slice the earlier eval_loss numbers were computed on.
    tier_both_all = sorted(d for d in pinned if d in info and not info[d]['seen_by_v8_today'])
    pool_new = sorted(d for d, v in usable.items() if v['seen_by_v8_today'])

    # Stratify the new tier by target so one well-studied protein cannot dominate the benchmark,
    # and force in the covalent papers, which are the programme this is for and are rare.
    rng = random.Random(a.seed)
    cov = [d for d in pool_new if info[d]['is_covalent']]
    rest = [d for d in pool_new if not info[d]['is_covalent']]
    rng.shuffle(cov)
    rng.shuffle(rest)
    take_cov = cov[:max(1, a.n_new // 4)]
    chosen, per_target = list(take_cov), collections.Counter()
    for d in take_cov:
        for t in info[d]['targets']:
            per_target[t] += 1
    cap = max(2, a.n_new // 25)
    for d in rest:
        if len(chosen) >= a.n_new:
            break
        ts = info[d]['targets'] or ['?']
        if any(per_target[t] >= cap for t in ts):
            continue
        chosen.append(d)
        for t in ts:
            per_target[t] += 1
    for d in rest:                      # top up if the cap was too tight
        if len(chosen) >= a.n_new:
            break
        if d not in chosen:
            chosen.append(d)

    docs = sorted(set(tier_both_all) | set(chosen))
    bench = {
        'built_from': a.corpus,
        'seed': a.seed,
        'min_analogues': a.min_analogues,
        'tiers': {
            'both': sorted(tier_both_all),
            'new': sorted(chosen),
        },
        'papers': {d: info[d] for d in docs},
    }
    os.makedirs(os.path.dirname(a.out_docs) or '.', exist_ok=True)
    with open(a.out_docs, 'w') as fh:
        for d in docs:
            fh.write(d + '\n')
    json.dump(bench, open(a.out_bench, 'w'), indent=1)

    nb, nn = len(tier_both_all), len(chosen)
    rb = sum(info[d]['rows'] for d in tier_both_all)
    rn = sum(info[d]['rows'] for d in chosen)
    print('v6 TRAIN papers %d | v8 TRAIN papers today %d | corpus papers %d'
          % (len(v6_train), len(v8_train), len(by_doc)))
    print('usable (>=%d analogues, unseen by v6): %d papers' % (a.min_analogues, len(usable)))
    print()
    print('tier BOTH : %3d papers, %4d rows  -- every model incl. v6cap3 and today\'s v8 arms'
          % (nb, rb))
    print('tier NEW  : %3d papers, %4d rows  -- v6cap3 + FUTURE v8 arms trained with these held out'
          % (nn, rn))
    print('TOTAL     : %3d papers, %4d rows (%.1fx the pinned set)'
          % (nb + nn, rb + rn, (rb + rn) / max(1, rb)))
    ncov = sum(1 for d in docs if info[d]['is_covalent'])
    print('covalent papers in the set: %d (%.0f%%)' % (ncov, 100.0 * ncov / max(1, len(docs))))
    pools = sorted(info[d]['n_analogues'] for d in docs)
    print('analogues per paper: median %d, p90 %d, max %d'
          % (pools[len(pools) // 2], pools[int(0.9 * (len(pools) - 1))], pools[-1]))
    tg = collections.Counter(t for d in docs for t in info[d]['targets'])
    print('distinct targets %d | most common %s' % (len(tg), tg.most_common(3)))
    print('\nwrote %s and %s' % (a.out_docs, a.out_bench))
    print('NOTE: future arms must be trained with --val-docs %s or the NEW tier is contaminated.'
          % a.out_docs)


if __name__ == '__main__':
    main()
