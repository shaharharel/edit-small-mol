#!/usr/bin/env python3
"""Score generations against the held-out benchmark: exact, series, per-paper retrieval, nulls.

THE THREE NUMBERS, and the trap in each.

  EXACT     the generated molecule canonicalises to the reference analogue for THAT row.
  SERIES    it canonicalises to some OTHER analogue the paper made, MINUS this row's own input.
            Excluding the input is not a detail: counting it scored echo-the-hit at 46.3%, double
            any model, because the hit is itself a member of the paper's series.
  RETRIEVAL what fraction of the paper's whole analogue pool the model proposes, pooling every
            sample of every row of that paper. This is the number that answers "how much of this
            paper could it have written", and it is reported as a per-paper mean, NOT pooled over
            rows -- a paper with 24 analogues would otherwise outvote twenty papers with 3.

  Retrieval has a denominator that grows with sampling: k samples over r rows gives the model up
  to k*r guesses at a pool of n. So retrieval is ONLY comparable between arms generated with the
  same --num-samples, and the budget is printed beside it.

NULLS, printed with every run because none of the three means anything alone:
  echo-the-input    emit the hit unchanged. Exact and series must both be 0.0%; retrieval is
                    whatever fraction of the pool happens to equal an input, normally 0.
  random-analogue   draw uniformly from the whole benchmark's analogue bag. Scores a few percent
                    on series by combinatorics: a paper's pool is ~10 of several thousand, so a
                    blind draw lands in the right pool sometimes. A model at 20% series is
                    therefore a few times a null, not infinitely above zero.
  paper-bag         draw uniformly from THIS PAPER'S pool. The ceiling a model would reach if it
                    knew the paper but nothing about the row. Separates "knows the series" from
                    "knows which analogue this row wanted" -- the gap between exact and series.

TIERS ARE REPORTED SEPARATELY AND MUST NOT BE POOLED. `both` is the 33 papers outside every
model's training; `new` is the 170 that only models trained after the split can be scored on. An
arm trained before the split has `new` as training data, and pooling the tiers would launder that
contamination into the headline.

Usage:
  python score_bench.py --gens run/joint.gens.jsonl --bench eval_bench.json --label v8bR_ck1200
  python score_bench.py --gens a.jsonl b.jsonl --bench eval_bench.json --label A B --json out.json
"""
import argparse
import collections
import json
import random

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def canon(s):
    """RDKit parses the EMPTY STRING into an empty molecule rather than None, so a missing SMILES
    came back as a valid canonical '' and R-only arms once scored 100% valid while emitting no
    molecule at all. Reject anything that canonicalises to nothing."""
    t = (s or '').strip()
    if not t:
        return None
    m = Chem.MolFromSmiles(t)
    if m is None or m.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(m)


def pct(n, d):
    return 0.0 if not d else 100.0 * n / d


def score(gens, papers, label, k_hint=None):
    """gens: list of generation records. papers: bench['papers']. -> dict of metrics per slice."""
    pools = {d: {c for c in (canon(x) for x in v['analogue_pool']) if c}
             for d, v in papers.items()}

    by_row = collections.defaultdict(list)
    for g in gens:
        by_row[(g['doc_id'], g['pair'])].append(g)

    out = {}
    slices = (('all', lambda m: True),
              ('tier:both', lambda m: m['tier'] == 'both'),
              ('tier:new', lambda m: m['tier'] == 'new'),
              ('covalent', lambda m: m['is_covalent']),
              ('non-covalent', lambda m: not m['is_covalent']))

    for name, keep in slices:
        rows = [(rk, gs) for rk, gs in by_row.items() if keep(gs[0])]
        if not rows:
            continue
        n_rows = len(rows)
        exact = series = valid = total = 0
        retrieved = collections.defaultdict(set)      # doc -> canonical hits inside its pool
        guesses = collections.Counter()               # doc -> generations spent
        for (doc, pair), gs in rows:
            ref = canon(gs[0]['ref_analogue'])
            inp = canon(gs[0]['input_smiles'])
            pool = pools.get(doc, set())
            # the series pool for THIS row: the paper's analogues, minus the row's own input
            spool = pool - {inp}
            hit_e = hit_s = False
            for g in gs:
                total += 1
                guesses[doc] += 1
                c = canon(g.get('gen_smiles'))
                if c is None:
                    continue
                valid += 1
                if c in pool:
                    retrieved[doc].add(c)
                if ref and c == ref:
                    hit_e = True
                elif c in spool and c != ref:
                    hit_s = True
            exact += hit_e
            # a row counts as series only if it did not already count as exact
            series += hit_s and not hit_e
        docs = {d for (d, _), _ in rows}
        per_paper = [len(retrieved[d]) / len(pools[d]) for d in docs if pools.get(d)]
        out[name] = {
            'rows': n_rows, 'papers': len(docs), 'generations': total,
            'valid_pct': round(pct(valid, total), 2),
            'exact_pct': round(pct(exact, n_rows), 2),
            'series_pct': round(pct(series, n_rows), 2),
            'exact_or_series_pct': round(pct(exact + series, n_rows), 2),
            'retrieval_pct': round(100.0 * sum(per_paper) / len(per_paper), 2) if per_paper else 0.0,
            'guesses_per_paper': round(sum(guesses.values()) / max(1, len(docs)), 1),
        }
    return out


def nulls(gens, papers, seed=0):
    """echo-the-input, random-analogue and paper-bag, on the same rows as the run."""
    rng = random.Random(seed)
    bag = sorted({c for v in papers.values()
                  for c in (canon(x) for x in v['analogue_pool']) if c})
    by_row = collections.defaultdict(list)
    for g in gens:
        by_row[(g['doc_id'], g['pair'])].append(g)
    out = {}
    for name in ('echo-the-input', 'random-analogue', 'paper-bag'):
        fake = []
        for (doc, pair), gs in by_row.items():
            pool = sorted({c for c in (canon(x) for x in papers[doc]['analogue_pool']) if c})
            for g in gs:
                if name == 'echo-the-input':
                    s = g['input_smiles']
                elif name == 'random-analogue':
                    s = rng.choice(bag) if bag else ''
                else:
                    s = rng.choice(pool) if pool else ''
                fake.append(dict(g, gen_smiles=s))
        out[name] = score(fake, papers, name)['all']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', nargs='+', required=True)
    ap.add_argument('--bench', required=True)
    ap.add_argument('--label', nargs='+', default=[])
    ap.add_argument('--json', default='')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    bench = json.load(open(a.bench))
    papers = bench['papers']
    labels = a.label if len(a.label) == len(a.gens) else [g for g in a.gens]

    results, first = {}, None
    for lbl, path in zip(labels, a.gens):
        gens = [json.loads(l) for l in open(path) if l.strip()]
        need = {'doc_id', 'pair', 'ref_analogue', 'input_smiles', 'tier', 'is_covalent'}
        miss = need - set(gens[0]) if gens else need
        if miss:
            raise SystemExit('%s: generation rows lack %s -- regenerate from '
                             'make_bench_prompts.py output' % (path, sorted(miss)))
        results[lbl] = score(gens, papers, lbl)
        if first is None:
            first = gens

    hdr = ('%-26s %6s %6s %7s %7s %8s %9s %7s'
           % ('arm / slice', 'rows', 'papers', 'valid%', 'exact%', 'series%', 'retrieval%', 'g/pap'))
    print(hdr)
    print('-' * len(hdr))
    for lbl in labels:
        for sl, m in results[lbl].items():
            print('%-26s %6d %6d %7.1f %7.2f %8.2f %9.2f %7.1f'
                  % ((lbl + ' / ' + sl)[:26], m['rows'], m['papers'], m['valid_pct'],
                     m['exact_pct'], m['series_pct'], m['retrieval_pct'], m['guesses_per_paper']))
        print()

    if first:
        print('NULLS (same rows, same generation budget):')
        nl = nulls(first, papers, a.seed)
        for k, m in nl.items():
            print('   %-18s exact %5.2f%%  series %5.2f%%  retrieval %5.2f%%'
                  % (k, m['exact_pct'], m['series_pct'], m['retrieval_pct']))
        print('   echo-the-input MUST read 0.00/0.00; anything else means the series pool still')
        print('   contains the row\'s own input and every series number is inflated.')
        results['_nulls'] = nl

    if a.json:
        json.dump(results, open(a.json, 'w'), indent=1)
        print('\nwrote %s' % a.json)


if __name__ == '__main__':
    main()
