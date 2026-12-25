#!/usr/bin/env python3
"""Molecule-level leakage: do the benchmark's answers already appear in the training data?

WHY THE TIER MACHINERY IS NOT ENOUGH. The benchmark is split by PAPER (tier:both / tier:new), which
catches a model having read the same paper. It does not catch the same MOLECULE appearing in a
different paper -- published compounds are reused across the literature, and an analogue that sits
in the training set as some other paper's answer is a memorisation target no paper-level split can
see. If a large share of the benchmark's reference analogues are already training answers, the exact
match rate is partly recall, and that has to be stated.

WHAT IS REPORTED. Overlap of the benchmark's reference analogues with (i) training analogue_smiles
-- the strongest form, the exact string the model was taught to emit -- and (ii) training
input_smiles, weaker but still exposure. Then the SAME rates restricted to the design-intent slice,
because that is the slice the claim rests on, and the headline rate over 2,000 rows says nothing
about 149 of them. Canonical SMILES throughout; a comparison on raw strings would miss most matches
and silently understate the problem.
"""
import argparse, collections, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

_C = {}


def canon(s):
    if s in _C:
        return _C[s]
    m = Chem.MolFromSmiles(s) if s else None
    _C[s] = Chem.MolToSmiles(m) if m else None
    return _C[s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', nargs='+', required=True, help='corpus jsonl files')
    ap.add_argument('--bench', required=True)
    ap.add_argument('--gens', default=None,
                    help='an M_oracle gens file, to restrict to the design-intent slice')
    a = ap.parse_args()

    tr_ans, tr_inp, tr_docs = set(), set(), collections.Counter()
    for p in a.train:
        for l in open(p):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get('split') and r['split'] != 'train':
                continue            # only what the model actually trained on
            tr_ans.add(canon(r.get('analogue_smiles')))
            tr_inp.add(canon(r.get('input_smiles')))
            tr_docs[r.get('doc_id')] += 1
    tr_ans.discard(None); tr_inp.discard(None)
    print('training rows from %d papers | distinct answers %d | distinct inputs %d'
          % (len(tr_docs), len(tr_ans), len(tr_inp)))

    bench = json.load(open(a.bench))
    refs = []
    for d, p in bench['papers'].items():
        for s in p.get('analogue_pool', []):
            c = canon(s)
            if c:
                refs.append((d, c))
    uniq = {c for _, c in refs}
    print('benchmark: %d papers | %d distinct pool molecules' % (len(bench['papers']), len(uniq)))

    def rate(label, mols):
        mols = [m for m in mols if m]
        if not mols:
            print('   %-28s (no molecules)' % label)
            return
        a_hit = sum(1 for m in mols if m in tr_ans)
        i_hit = sum(1 for m in mols if m in tr_inp)
        either = sum(1 for m in mols if m in tr_ans or m in tr_inp)
        print('   %-28s n=%5d | in train ANSWERS %5.2f%% | in train INPUTS %5.2f%% | either %5.2f%%'
              % (label, len(mols), 100 * a_hit / len(mols), 100 * i_hit / len(mols),
                 100 * either / len(mols)))

    print('\nOVERLAP')
    rate('all pool molecules', sorted(uniq))

    if a.gens:
        from build_design_arm import classify
        seen, slices = set(), collections.defaultdict(list)
        for l in open(a.gens):
            try:
                g = json.loads(l)
            except Exception:
                continue
            k = (g['pair'], g.get('ref_sentence'))
            if k in seen:
                continue
            seen.add(k)
            cls, _, _ = classify({'input_smiles': g.get('input_smiles'),
                                  'analogue_smiles': g.get('ref_analogue'),
                                  'sentence': g.get('ref_sentence')})
            slices[cls].append(canon(g.get('ref_analogue')))
        for cls in ('not_named', 'named', 'no_edit_seen'):
            if slices[cls]:
                rate('row refs, slice=%s' % cls, slices[cls])


if __name__ == '__main__':
    main()
