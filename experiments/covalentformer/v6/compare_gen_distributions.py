#!/usr/bin/env python3
"""What actually differs between two models' generations on the SAME prompts.

The panel says one arm is better. This asks what it is DOING differently, paired prompt by
prompt, because "better" with no mechanism is not a finding -- and because the panel's own
columns drift between sittings while these numbers do not.

Pairing is by `pair` id, so every statistic is computed on prompts BOTH models answered.

Usage:
  python compare_gen_distributions.py --a <gen a.jsonl> --b <gen b.jsonl> \
      --corpus <corpus dir> --label-a pocket21k --label-b pp9k
"""
import argparse
import collections
import json
import os
import re
import statistics as st
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog('rdApp.*')
RES = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|'
                 r'TYR|VAL)\d+\b')
DIST = re.compile(r'\b\d\.\d{1,2}\s*(?:A|Å)\b')
HEDGE = re.compile(r'\b(may|might|could|should|likely|expected to|hypothes|test whether|probe)\b', re.I)
COVAL = re.compile(r'\b(covalent|warhead|acrylamide|michael|irreversib)\w*\b', re.I)


def load(p):
    return {r['pair']: r for r in (json.loads(l) for l in open(p) if l.strip())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--label-a', default='A')
    ap.add_argument('--label-b', default='B')
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    shared = sorted(set(A) & set(B))
    corpus = {}
    for f in Path(os.path.expanduser(args.corpus)).glob('corpus_*.jsonl'):
        for line in open(f):
            r = json.loads(line)
            if r.get('pair') in set(shared):
                corpus.setdefault(r['pair'], r)
    print('%d prompts answered by both (%s: %d, %s: %d)'
          % (len(shared), args.label_a, len(A), args.label_b, len(B)))

    def fp(s):
        m = Chem.MolFromSmiles(s) if s else None
        return m, (AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None)

    rows = {args.label_a: collections.defaultdict(list), args.label_b: collections.defaultdict(list)}
    for pid in shared:
        src = corpus.get(pid, {})
        inp = src.get('input_smiles')
        mi, fi = fp(inp)
        table = set(RES.findall((src.get('prompt') or '').split('POCKET CONTACTS')[-1]))
        for lab, G in ((args.label_a, A), (args.label_b, B)):
            g = G[pid]
            sent = g.get('gen_sentence') or ''
            smi = g.get('gen_smiles_canonical') or g.get('gen_smiles')
            mg, fg = fp(smi)
            d = rows[lab]
            d['words'].append(len(sent.split()))
            named = set(RES.findall(sent))
            d['residues'].append(len(named))
            d['ungrounded'].append(len([x for x in named if table and x not in table]))
            d['distances'].append(len(DIST.findall(sent)))
            d['hedged'].append(1 if HEDGE.search(sent) else 0)
            d['covalent'].append(1 if COVAL.search(sent) else 0)
            d['valid'].append(1 if mg else 0)
            if mg:
                d['frags'].append(len(Chem.GetMolFrags(mg)))
                d['mw'].append(Descriptors.MolWt(mg))
                if mi:
                    d['dHA'].append(mg.GetNumHeavyAtoms() - mi.GetNumHeavyAtoms())
                    d['tc'].append(DataStructs.TanimotoSimilarity(fi, fg))

    def show(k, fmt='%.2f', mean=True):
        a, b = rows[args.label_a][k], rows[args.label_b][k]
        if not a or not b:
            return
        fa = (st.mean(a) if mean else st.median(a))
        fb = (st.mean(b) if mean else st.median(b))
        print(('  %-26s ' + fmt + '   ' + fmt + '    %+.2f') % (k, fa, fb, fb - fa))

    print('\n%-28s %-10s %-10s %s' % ('', args.label_a, args.label_b, 'B-A'))
    print('SENTENCE')
    for k in ('words', 'residues', 'ungrounded', 'distances'):
        show(k)
    for k in ('hedged', 'covalent'):
        a, b = rows[args.label_a][k], rows[args.label_b][k]
        print('  %-26s %.0f%%        %.0f%%        %+.0f pts'
              % (k, 100 * st.mean(a), 100 * st.mean(b), 100 * (st.mean(b) - st.mean(a))))
    print('MOLECULE')
    for k in ('valid', 'frags'):
        show(k)
    for k in ('tc', 'dHA', 'mw'):
        show(k)
    # how often do the two models propose the SAME molecule for the same prompt?
    same = sum(1 for pid in shared
               if (A[pid].get('gen_smiles_canonical') or '1') == (B[pid].get('gen_smiles_canonical') or '2'))
    print('\n  identical molecule proposed  %d/%d = %.0f%%' % (same, len(shared), 100 * same / len(shared)))
    # and how similar are the two proposals to each other?
    tcs = []
    for pid in shared:
        _, fa = fp(A[pid].get('gen_smiles_canonical'))
        _, fb = fp(B[pid].get('gen_smiles_canonical'))
        if fa is not None and fb is not None:
            tcs.append(DataStructs.TanimotoSimilarity(fa, fb))
    if tcs:
        print('  median Tc between the two proposals  %.3f' % st.median(tcs))


if __name__ == '__main__':
    main()
