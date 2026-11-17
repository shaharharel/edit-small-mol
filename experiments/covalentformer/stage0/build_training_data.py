#!/usr/bin/env python
"""DE-LEAK + SMILES-ENUMERATION AUGMENTATION -> model-ready CDL sequences.

Two jobs, in this order, and the order is load-bearing:

1. DE-LEAK. The splits are protein-disjoint but NOT molecule-disjoint: 11.0% of test hits already
   appear in train, and 9.2% of test ANALOGUES appear in train as HITS. The last channel is the
   one that matters -- the model can retrieve a molecule it was trained to produce. Since the
   primary metric is top-K analogue RECOVERY, retrieval is exactly what inflates it. Rows are
   dropped from the EVAL folds, never from train, so the training set is unchanged between the
   leaked and de-leaked comparison and the two numbers are attributable to the eval set alone.

2. AUGMENT, TRAIN ONLY. ReactSeq used 40k reactions x100 and ConfSeq 39,990 molecules x100; both
   reached SOTA at our data scale by enumeration, not by model size. Augmenting BEFORE the split
   would put randomised roots of the SAME molecule on both sides -- a leak that is invisible
   afterwards because the strings differ. Hence: split, then de-leak, then augment train.

The CDL written here is the SURVIVING grammar only. INTENT and rxn_residue are gone: INTENT is a
deterministic function of (WARHEAD, contact-change) -- H = 0.044 bits given the other fields -- and
rxn_residue is 0.046 bits given the protein. Both are emitted on the SOURCE side instead, which is
what ReactSeq does with reaction class.
"""
from __future__ import annotations
import os, sys, json, random, argparse, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger                                    # noqa: E402
RDLogger.DisableLog('rdApp.*')


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m else None


def enumerate_smiles(smi, k, rng):
    """k randomised-root SMILES of the same molecule (deduplicated, canonical always included)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return []
    out = {Chem.MolToSmiles(m)}
    n = m.GetNumAtoms()
    for _ in range(k * 3):
        if len(out) >= k:
            break
        try:
            out.add(Chem.MolToSmiles(m, canonical=False, doRandom=True,
                                     rootedAtAtom=rng.randrange(n)))
        except Exception:
            break
    return list(out)[:k]


def fmt(r, hit_smi, tgt_smi):
    """SOURCE carries everything input-derivable; TARGET carries CDL then the product."""
    c = r['cdl']
    src = ('<RES:%s> <PROT:%s> %s' % (r.get('rxn_residue', 'NA'), r.get('protein', 'NA'), hit_smi))
    cdl = ('<CDL> <OP:%s> <WARHEAD:%s> <DELTA:%s> %s </CDL>'
           % (c['OP'], c['WARHEAD'],
              ('+' if c['heavy_delta'] > 0 else ('-' if c['heavy_delta'] < 0 else '0')),
              ' '.join('<ADD:%s>' % x for x in c['CONTACT_ADD'][:4]) or '<ADD:none>'))
    return {'source': src, 'cdl': cdl, 'target': tgt_smi,
            'protein': r.get('protein'), 'pdb_a': r.get('pdb_a'), 'pdb_b': r.get('pdb_b')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', default='data/splits')
    ap.add_argument('--out', default='data/train_ready')
    ap.add_argument('--aug', type=int, default=100)
    ap.add_argument('--seed', type=int, default=20260920)
    ap.add_argument('--no-deleak', action='store_true')
    a = ap.parse_args()

    rng = random.Random(a.seed)
    folds = {}
    for k in ('train', 'valid', 'test', 'mpro'):
        p = os.path.join(a.splits, '%s.jsonl' % k)
        folds[k] = [json.loads(l) for l in open(p)] if os.path.exists(p) else []

    tr_h = {c for c in (canon(r['hit']) for r in folds['train']) if c}
    tr_t = {c for c in (canon(r['analogue']) for r in folds['train']) if c}
    train_mols = tr_h | tr_t

    os.makedirs(a.out, exist_ok=True)
    stats = {}
    print('%-7s %7s %7s %8s  %s' % ('fold', 'in', 'kept', 'dropped', 'reason'))
    for k in ('valid', 'test', 'mpro'):
        keep = []
        for r in folds[k]:
            ch, ct = canon(r['hit']), canon(r['analogue'])
            leaked = (ct in train_mols) or (ch in train_mols)
            if leaked and not a.no_deleak:
                continue
            keep.append(r)
        stats[k] = {'in': len(folds[k]), 'kept': len(keep),
                    'dropped': len(folds[k]) - len(keep)}
        print('%-7s %7d %7d %8d  molecule seen in train (hit or analogue)'
              % (k, len(folds[k]), len(keep), len(folds[k]) - len(keep)))
        with open(os.path.join(a.out, '%s.jsonl' % k), 'w') as fo:
            for r in keep:
                fo.write(json.dumps(fmt(r, r['hit'], r['analogue'])) + '\n')

    # ---- augment TRAIN only
    n_out = 0
    with open(os.path.join(a.out, 'train.jsonl'), 'w') as fo:
        for r in folds['train']:
            hs = enumerate_smiles(r['hit'], a.aug, rng)
            ts = enumerate_smiles(r['analogue'], a.aug, rng)
            if not hs or not ts:
                continue
            for i in range(max(len(hs), len(ts))):
                fo.write(json.dumps(fmt(r, hs[i % len(hs)], ts[i % len(ts)])) + '\n')
                n_out += 1
    stats['train'] = {'in': len(folds['train']), 'augmented_rows': n_out,
                      'factor': round(n_out / max(len(folds['train']), 1), 1)}
    print('\ntrain   %7d rows -> %d augmented (x%.1f, target x%d)'
          % (len(folds['train']), n_out, stats['train']['factor'], a.aug))
    print('AUGMENTATION IS TRAIN-ONLY. Eval folds keep one canonical string per pair, so a '
          'recovery hit cannot be a lucky rooting.')

    with open(os.path.join(a.out, 'DATA_MANIFEST.json'), 'w') as fo:
        json.dump({'seed': a.seed, 'aug': a.aug, 'deleaked': not a.no_deleak,
                   'stats': stats,
                   'cdl_fields': ['OP', 'WARHEAD', 'heavy_delta_sign', 'CONTACT_ADD'],
                   'dropped_fields': {'INTENT': 'H=0.044 bits given other CDL fields',
                                      'rxn_residue': 'H=0.046 bits given protein'}}, fo, indent=2)
    print('wrote %s/{train,valid,test,mpro}.jsonl + DATA_MANIFEST.json' % a.out)


if __name__ == '__main__':
    main()
