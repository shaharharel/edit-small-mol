#!/usr/bin/env python
"""Does the emitted molecule obey the rationale the model just wrote? (item 5, first cut)

THE REASON THIS IS THE RIGHT TEST. The SFT completion is already rationale-FIRST --
`<sentence>\nSMILES: <mol>` -- so the model writes its design rationale and then, conditioned on
its own tokens, emits the molecule. If reordering were the fix, it would already be fixed. What is
not yet known is whether the molecule is coupled to that sentence at all, and that is measurable
without any new generation.

TWO MEASURES, and the second is the one that matters:

  direction_ok   The sentence commits to a DIRECTION ("deleting the naphthalene", "appending a
                 methyl"). The molecule either shrank or grew relative to the input. Agreement is
                 scored only on sentences that state a direction unambiguously -- a sentence
                 saying both ("replacing X with Y") is skipped, not guessed.

  permuted       The same agreement after shuffling sentences among the 8 samples OF THE SAME
                 INPUT. This is the control that makes the first number mean anything: the 8
                 sentences for one input are all about the same pocket and the same scaffold, so a
                 model that ignores its own rationale entirely still scores well above 50% by the
                 base rate of edit directions. Coupling is (own - permuted), not own.

A small own-minus-permuted gap says the rationale and the molecule are drawn nearly independently
from the same conditioning, which is exactly the regime where a consistency REWARD (train_grpo.py
+ reward_verifiers.py) has something to bite on and where reordering has nothing to add.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from scipy import stats

RDLogger.DisableLog('rdApp.*')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V6 = os.path.join(ROOT, 'experiments/covalentformer/v6')
OUT = os.path.join(ROOT, 'results/paper_evaluation/rationale_molecule_coupling.json')

SHRINK = re.compile(r'\b(delet|remov|truncat|shrink|trim|strip|excis|drop|clip|cut back|'
                    r'shorten|contract)\w*', re.I)
GROW = re.compile(r'\b(add|append|extend|elaborat|grow|instal|introduc|homologat|cap|'
                  r'decorat|graft|lengthen)\w*', re.I)

SOURCES = [
    ('PocketPair-9k', os.path.join(V6, 'intent_gens_ctrl.jsonl'), None),
    ('PocketPair-10k', os.path.join(V6, 'intent_gens_intent.jsonl'), None),
    ('PocketPair-14k', os.path.join(V6, 'pocket_swap_cohort_gens.jsonl'), 'true'),
    ('14k/strip_pocket', os.path.join(V6, 'pocket_swap_cohort_gens.jsonl'), 'strip_pocket'),
]


def direction(sent):
    """-1 shrink, +1 grow, 0 unusable (neither, or both)."""
    s, g = bool(SHRINK.search(sent or '')), bool(GROW.search(sent or ''))
    return 0 if s == g else (-1 if s else 1)


def heavy(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return m.GetNumHeavyAtoms() if m else None


def main():
    res = {}
    for name, path, arm in SOURCES:
        rows = [json.loads(l) for l in open(path)]
        if arm:
            rows = [r for r in rows if r.get('swap_arm') == arm]
        own_per_input, perm_per_input = [], []
        n_pairs = n_stated = n_total = 0
        for r in rows:
            h0 = heavy(r.get('input_smiles'))
            if h0 is None:
                continue
            items = []
            for g in r['generations']:
                if g.get('decode') == 'greedy':
                    continue
                n_total += 1
                d = direction(g.get('gen_sentence'))
                h = heavy(g.get('gen_smiles'))
                if d:
                    n_stated += 1
                if d and h is not None and h != h0:
                    items.append((d, 1 if h > h0 else -1))
            if len(items) < 2:
                continue
            n_pairs += len(items)
            own = np.mean([1.0 if d == s else 0.0 for d, s in items])
            # permute the stated directions against the realised ones, all cyclic shifts
            ds = [d for d, _ in items]
            ss = [s for _, s in items]
            shifts = [np.mean([1.0 if ds[(i + k) % len(ds)] == ss[i] else 0.0
                               for i in range(len(ss))])
                      for k in range(1, len(ds))]
            own_per_input.append(own)
            perm_per_input.append(float(np.mean(shifts)))
        own_a, perm_a = np.array(own_per_input), np.array(perm_per_input)
        p = (stats.wilcoxon(own_a, perm_a).pvalue
             if len(own_a) > 5 and not np.allclose(own_a, perm_a) else float('nan'))
        res[name] = {'n_inputs': int(len(own_a)), 'n_usable_gens': n_pairs,
                     'frac_stating_direction': n_stated / max(n_total, 1),
                     'own': float(own_a.mean()), 'permuted': float(perm_a.mean()),
                     'coupling': float(own_a.mean() - perm_a.mean()), 'p': float(p)}
        print('%-18s inputs %2d  gens %4d  states-direction %.2f   own %.3f  permuted %.3f'
              '  coupling %+.3f  p=%s'
              % (name, res[name]['n_inputs'], n_pairs, res[name]['frac_stating_direction'],
                 res[name]['own'], res[name]['permuted'], res[name]['coupling'],
                 'nan' if np.isnan(p) else '%.4g' % p))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print('\nwrote %s' % OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
