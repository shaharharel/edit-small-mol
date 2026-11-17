#!/usr/bin/env python
"""Rung 2 of the LLM ladder: covalent LIGAND analogue pairs, NL-framed.

WHAT RUNG 2 TEACHES, AND HOW IT DIFFERS FROM RUNG 1. Rung 1 is covalent REACTION chemistry --
what an electrophile becomes when a nucleophile attacks it. Rung 2 is covalent LIGAND SPACE --
what medicinal chemists actually make around a covalent scaffold. Source is
data/covalent_union_v2 (102,466 pairs, 19,935 unique molecules, covindb 76,140 +
chembl_covalent 26,326), which carries a target id and a warhead class per pair.

RUNG 2 HAD REAL TARGET LEAKAGE AND RUNG 1 DID NOT -- the difference is worth stating. Rung 1's
overlap with the eval splits was INPUT-side only (0 held-out analogues were ever a rung-1
output). Rung 2 is built from the same CovInDB lineage as the 2,360 complexes, so 108 of its
pairs (0.11%) ARE eval pairs: the literal hit -> analogue the model is later scored on. A
further 2,440 rows (2.38%) touch an eval molecule on one side. Both are removed here; the pair
check is run in BOTH directions because an analogue -> hit row teaches the same mapping backwards.

NO POCKET. Rung 2 is deliberately pocket-free: rung 3 is where pocket conditioning enters, and
the plan requires the site to be PREDICTED there, not handed over.
"""
from __future__ import annotations
import os, sys, json, argparse, collections
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data/covalent_union_v2/pairs.jsonl')
    ap.add_argument('--eval-dir', default='data/covrxn_clean2')
    ap.add_argument('--out', default='data/ladder/rung2_clean.jsonl')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    evalm, evalpairs = set(), set()
    for split in ('valid', 'test', 'mpro'):
        for l in open(os.path.join(a.eval_dir, '%s.jsonl' % split)):
            r = json.loads(l)
            h, g = canon(r['hit']), canon(r['analogue'])
            if h:
                evalm.add(h)
            if g:
                evalm.add(g)
            if h and g:
                evalpairs.add((h, g)); evalpairs.add((g, h))
    print('eval molecules %d | eval pairs (both directions) %d' % (len(evalm), len(evalpairs)))

    kept = 0
    drop = collections.Counter()
    seen = set()
    wc = collections.Counter()
    with open(a.out, 'w') as fo:
        for l in open(a.src):
            d = json.loads(l)
            x, y = canon(d.get('input_smiles')), canon(d.get('output_smiles'))
            if not x or not y:
                drop['unparseable'] += 1; continue
            if x == y:
                drop['identity_pair'] += 1; continue
            if (x, y) in evalpairs:
                drop['IS_AN_EVAL_PAIR'] += 1; continue
            if x in evalm or y in evalm:
                drop['touches_eval_molecule'] += 1; continue
            if (x, y) in seen:
                drop['duplicate'] += 1; continue
            seen.add((x, y))
            # NORMALISE. The source panel ships 'Nitrile' and 'nitrile' as SEPARATE strings
            # (2,690 + 4,624), likewise Epoxide/epoxide and Vinylsulfone/vinylsulfone -- 8,719
            # rows across 3 collisions, 8.7% of the corpus. Unnormalised, one warhead class
            # becomes two conditioning tokens and the model must learn they mean the same thing.
            w = (d.get('wclass_a') or 'covalent').strip().lower().replace(' ', '_') or 'covalent'
            fo.write(json.dumps({
                'instruction': ('Here is a covalent ligand with a %s warhead. Propose a close '
                                'analogue that keeps the warhead and the binding scaffold.' % w),
                'input': x, 'output': y,
                'target': d.get('target'), 'warhead': w,
                'tc': d.get('tc'), 'mw_delta': d.get('mw_delta'),
                'source': d.get('source')}) + '\n')
            kept += 1
            wc[w] += 1
    print('\nWROTE %d rung-2 examples -> %s' % (kept, a.out))
    print('dropped: %s' % dict(drop.most_common()))
    print('warheads: %s' % dict(wc.most_common(6)))
    print('distinct molecules: %d' % len({m for p in seen for m in p}))


if __name__ == '__main__':
    main()
