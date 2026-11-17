#!/usr/bin/env python
"""LEAVE-PROTEIN-OUT SPLITS, with Mpro as its own named fold.

WHY MPRO IS SEPARATE AND NEVER POOLED: P0DTD1 is 38.5% of the raw pairs and EXTRACTION ENRICHED IT
to ~42% of CDL rows -- the pipeline was not composition-neutral. Any random split puts Mpro on both
sides and every pooled number becomes a single-protein artifact. Folds here are disjoint by
PROTEIN, and Mpro is reported on its own line, always.

LEAKAGE GUARD: protein-disjointness is necessary, not sufficient. The same HIT molecule can appear
against different proteins, and a hit that appears in train lets the model retrieve rather than
design. Both leaks are measured and printed; the canonical-SMILES overlap is the one that has
repeatedly been assumed zero in this project and repeatedly was not.
"""
from __future__ import annotations
import os, sys, json, random, argparse, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger                                    # noqa: E402
RDLogger.DisableLog('rdApp.*')

MPRO = 'P0DTD1'


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cdl', default='data/cdl.jsonl')
    ap.add_argument('--out', default='data/splits')
    ap.add_argument('--valid-frac', type=float, default=0.15)
    ap.add_argument('--test-frac', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=20260920)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.cdl)]
    byp = collections.defaultdict(list)
    for r in rows:
        byp[r.get('protein') or 'UNKNOWN'].append(r)

    mpro = byp.pop(MPRO, [])
    others = sorted(byp.items(), key=lambda kv: -len(kv[1]))

    # Assign whole proteins to folds, largest-first into the emptiest bucket, so the folds are
    # size-balanced without ever splitting a protein. A purely random protein assignment puts the
    # 286-row protein in one fold and leaves another fold at a third the size.
    rng = random.Random(a.seed)
    order = list(others)
    rng.shuffle(order)
    order.sort(key=lambda kv: -len(kv[1]))
    n_other = sum(len(v) for _, v in order)
    targets = {'test': a.test_frac * n_other, 'valid': a.valid_frac * n_other,
               'train': (1 - a.test_frac - a.valid_frac) * n_other}
    got = {'test': [], 'valid': [], 'train': []}
    size = {k: 0 for k in got}
    for prot, rs in order:
        k = max(got, key=lambda k: targets[k] - size[k])   # emptiest relative to its target
        got[k].append(prot); size[k] += len(rs)

    folds = {k: [r for p in got[k] for r in byp[p]] for k in got}
    folds['mpro'] = mpro

    os.makedirs(a.out, exist_ok=True)
    print('%-8s %6s %6s  %s' % ('fold', 'rows', 'prots', 'note'))
    for k in ('train', 'valid', 'test', 'mpro'):
        v = folds[k]
        np_ = 1 if k == 'mpro' else len(got[k])
        print('%-8s %6d %6d  %s' % (k, len(v), np_,
                                    'ALWAYS REPORTED SEPARATELY' if k == 'mpro' else ''))
        with open(os.path.join(a.out, '%s.jsonl' % k), 'w') as fo:
            for r in v:
                fo.write(json.dumps(r) + '\n')

    # ---------------------------------------------------------------- leakage guards
    def hits(k):
        return {c for c in (canon(r['hit']) for r in folds[k]) if c}

    def targets_(k):
        return {c for c in (canon(r['analogue']) for r in folds[k]) if c}

    tr_h, tr_t = hits('train'), targets_('train')
    print('\nLEAKAGE (canonical SMILES, not raw strings):')
    rep = {}
    for k in ('valid', 'test', 'mpro'):
        h, t = hits(k), targets_(k)
        hl = len(h & tr_h) / max(len(h), 1)
        tl = len(t & tr_t) / max(len(t), 1)
        ta = len(t & tr_h) / max(len(t), 1)
        rep[k] = {'hit_overlap': round(hl, 4), 'analogue_overlap': round(tl, 4),
                  'analogue_seen_as_train_hit': round(ta, 4), 'n': len(folds[k])}
        print('  %-6s hit-in-train %5.1f%%   analogue-in-train %5.1f%%   '
              'analogue-was-a-train-HIT %5.1f%%' % (k, 100*hl, 100*tl, 100*ta))
    prot_disjoint = not (set(got['train']) & set(got['valid']) & set(got['test']))
    print('\nprotein-disjoint across train/valid/test: %s' % prot_disjoint)
    print('NOTE: protein-disjoint does NOT imply molecule-disjoint -- read the numbers above.')

    with open(os.path.join(a.out, 'SPLIT_MANIFEST.json'), 'w') as fo:
        json.dump({'seed': a.seed, 'mpro_rows': len(mpro),
                   'mpro_share_of_all': round(len(mpro) / max(len(rows), 1), 4),
                   'fold_sizes': {k: len(v) for k, v in folds.items()},
                   'fold_proteins': {k: got[k] for k in got},
                   'leakage': rep, 'protein_disjoint': prot_disjoint}, fo, indent=2)
    print('\nwrote %s/{train,valid,test,mpro}.jsonl + SPLIT_MANIFEST.json' % a.out)


if __name__ == '__main__':
    main()
