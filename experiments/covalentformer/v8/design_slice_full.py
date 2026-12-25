#!/usr/bin/env python3
"""Score the DESIGN-ONLY slice on all three metrics, not just exact match.

THE SLICE IS THE CLAIM. Translating a stated edit ("replace the methyl with a cyclopropyl") into the
edited molecule is a transcription task and not interesting. The interesting claim is design intent
-> a good molecule. Those rows are the ones whose rationale names NEITHER the group the edit added
nor the one it removed: on the 2,000-row benchmark there are only ~149 of them, 7.5% of the set, so
the headline 64.71% is carried by the 81% of rows that DO state the change and says little about
the claim we actually care about.

WHY SERIES AND RETRIEVAL MATTER HERE SPECIFICALLY. Exact match on a design rationale is a hard ask:
a sound design intent admits several reasonable molecules and the paper made one. Series credit
(any OTHER analogue from the same paper, excluding this row's own input) asks the fairer question --
did the model land in the right region of chemical space? A design-intent model that scores low on
exact but high on series is useful; one that is at the null on both is not.

NULLS ARE COMPUTED ON THE SAME SLICE, not inherited from the full benchmark: the design rows are a
small, non-random subset and the per-paper pools behind them differ, so a null measured elsewhere
does not transfer.
"""
import argparse, collections, json, random, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from build_design_arm import classify  # noqa: E402

_C = {}


def canon(s):
    if s in _C:
        return _C[s]
    m = Chem.MolFromSmiles(s) if s else None
    v = Chem.MolToSmiles(m) if m else None
    _C[s] = v
    return v


def load(path, pool):
    by = collections.defaultdict(list)
    for l in open(path):
        try:
            g = json.loads(l)
        except Exception:
            continue
        by[(g['pair'], g.get('ref_sentence'))].append(g)
    return by


def rows_of(by, want):
    """The slice, as (ref, input, doc, generated-set) tuples."""
    out = []
    for (pair, sent), gens in by.items():
        g0 = gens[0]
        cls, _, _ = classify({'input_smiles': g0.get('input_smiles'),
                              'analogue_smiles': g0.get('ref_analogue'), 'sentence': sent})
        if cls != want:
            continue
        out.append((canon(g0.get('ref_analogue')), canon(g0.get('input_smiles')),
                    g0.get('doc_id'), len(gens),
                    {canon(x.get('gen_smiles')) for x in gens} - {None}))
    return out


def tally(rs, pool):
    """Scored EXACTLY as score_bench.py does, so the numbers can sit in one table with it.

    Two conventions are copied deliberately: series counts only when the row is NOT already exact
    (score_bench.py line 112), and `coverage` is the per-paper fraction of the analogue POOL that was
    recovered -- not the fraction of papers with at least one exact row. Those two were conflated in
    an earlier version of this script, which put a pool-coverage number (69.63%) and a
    papers-with-a-hit number (70.77%) in the same column.
    """
    tot = hit = ser = 0
    retrieved = collections.defaultdict(set)
    papers = collections.defaultdict(bool)
    for ref, inp, doc, _, got in rs:
        e = ref in got
        s = bool((got & pool.get(doc, set())) - {ref, inp})
        tot += 1; hit += e; ser += (s and not e)
        if e:
            retrieved[doc].add(ref)
        papers[doc] = papers[doc] or e
    docs = {r[2] for r in rs}
    cov = [len(retrieved[d]) / len(pool[d]) for d in docs if pool.get(d)]
    return (tot, 100.0 * hit / max(1, tot), 100.0 * ser / max(1, tot),
            100.0 * sum(cov) / len(cov) if cov else 0.0,
            100.0 * sum(papers.values()) / max(1, len(papers)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', required=True)
    ap.add_argument('--gens', nargs='+', required=True, help='label=path pairs')
    ap.add_argument('--slice', default='not_named',
                    choices=['not_named', 'named', 'no_edit_seen'])
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    bench = json.load(open(a.bench))
    pool = {d: {canon(x) for x in p.get('analogue_pool', [])} for d, p in bench['papers'].items()}

    print('slice: %s   (the rationale names neither the added nor the removed group)' % a.slice
          if a.slice == 'not_named' else 'slice: %s' % a.slice)
    print('%-26s %5s %8s %8s %10s %11s'
          % ('condition', 'rows', 'exact%', 'series%', 'coverage%', 'papers_hit%'))
    first = None
    for spec in a.gens:
        lab, path = spec.split('=', 1)
        by = load(path, pool)
        if first is None:
            first = by
        t, e, s, c, ph = tally(rows_of(by, a.slice), pool)
        print('%-26s %5d %7.2f%% %7.2f%% %9.2f%% %10.2f%%' % (lab, t, e, s, c, ph))

    # Nulls on THIS slice, same rows and same guess budget.
    rng = random.Random(a.seed)
    allan = sorted({x for p in pool.values() for x in p if x})
    base = rows_of(first, a.slice)
    # Pool sizes decide what paper-bag pays. A slice drawn from papers with SMALL analogue pools has
    # a high within-paper lottery, and a model scoring under it has shown nothing -- so the
    # distribution is printed, not assumed to match the full benchmark.
    sizes = sorted(len(pool[d]) for _, _, d, _, _ in base if pool.get(d))
    if sizes:
        import statistics
        print('\n   slice pool sizes: median %d  mean %.1f  min %d  max %d  (n=%d papers-rows)'
              % (statistics.median(sizes), statistics.mean(sizes), sizes[0], sizes[-1], len(sizes)))
    for name in ('echo-the-input', 'random-analogue', 'paper-bag'):
        fake = []
        for ref, inp, doc, n, _ in base:
            pp = sorted(pool.get(doc, set()))
            if name == 'echo-the-input':
                got = {inp}
            elif name == 'random-analogue':
                got = set(rng.sample(allan, min(n, len(allan)))) if allan else set()
            else:                                   # paper-bag: draws from THIS paper's own pool
                got = set(rng.choice(pp) for _ in range(n)) if pp else set()
            fake.append((ref, inp, doc, n, got))
        t, e, s, c, ph = tally(fake, pool)
        print('%-26s %5d %7.2f%% %7.2f%% %9.2f%% %10.2f%%' % ('  null: ' + name, t, e, s, c, ph))


if __name__ == '__main__':
    main()
