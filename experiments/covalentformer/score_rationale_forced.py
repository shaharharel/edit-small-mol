#!/usr/bin/env python
"""Is the molecule channel STEERABLE by a rationale? Scores the three forced-prefix arms.

The comparison that matters is each arm against FREE RUNNING on the same 64 inputs with the same
adapter (PocketPair-9k: 7.8% exact / 18.8% near recovery), which `score_intent_ablation.py`
already computed. The arms:

  oracle     prefix = the rationale the chemists' own analogue earns. This is a two-stage
             pipeline with a PERFECT stage one. If recovery does not rise here, no stage-one
             model can make the pipeline work, because the molecule is not reachable through text.
  mismatch   prefix = another input's rationale. Steerability means the molecules follow the
             borrowed sentence AWAY from this input's answer, so recovery should FALL below free
             running. If mismatch is unchanged, the prefix is being ignored.
  self       prefix = the model's own greedy rationale. Should land on free running; if it does
             not, the forced prefix itself perturbs decoding and the other two arms are confounded.

Reported per arm: recovery (exact and Tc>=0.8), mean max-Tc to the reference analogue, and -- the
one that separates steering from copying -- Tc to the INPUT, because a prefix describing a small
edit should produce a molecule close to the input whether or not it is the right molecule.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as rfg
from scipy import stats

RDLogger.DisableLog('rdApp.*')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GENS = os.path.join(ROOT, 'experiments/covalentformer/v6/rationale_forced_gens.jsonl')
FREE = os.path.join(ROOT, 'experiments/covalentformer/v6/intent_gens_ctrl.jsonl')
OUT = os.path.join(ROOT, 'results/paper_evaluation/rationale_forced.json')
MFP = rfg.GetMorganGenerator(radius=2, fpSize=2048)
NEAR = 0.8


def fp(s):
    m = Chem.MolFromSmiles(s) if s else None
    return (m, MFP.GetFingerprint(m)) if m else (None, None)


def row_scores(r):
    ref_m, ref_fp = fp(r.get('reference_analogue') or r.get('analogue_smiles'))
    ref_can = Chem.MolToSmiles(ref_m) if ref_m else None
    inp_m, inp_fp = fp(r.get('input_smiles'))
    best = 0.0
    ex = nr = 0
    tci, val = [], []
    for g in r['generations']:
        if g.get('decode') == 'greedy':
            continue
        # The forced prefix ENDS with `SMILES:`, so the continuation is the bare molecule and
        # sample_programmes' split_completion -- which looks for a `SMILES:` line inside the
        # completion -- leaves gen_smiles empty and puts the molecule in gen_sentence. Reading
        # only gen_smiles here scored every forced arm as 0.000 valid, which looked like a
        # catastrophic result and was a parsing artefact.
        m, f = fp(g.get('gen_smiles') or (g.get('gen_sentence') or '').strip().split()[0]
                  if (g.get('gen_smiles') or (g.get('gen_sentence') or '').strip()) else None)
        val.append(1.0 if m else 0.0)
        if not m:
            continue
        if inp_fp is not None:
            tci.append(DataStructs.TanimotoSimilarity(inp_fp, f))
        if ref_fp is not None:
            t = DataStructs.TanimotoSimilarity(ref_fp, f)
            best = max(best, t)
            ex += int(Chem.MolToSmiles(m) == ref_can)
            nr += int(t >= NEAR)
    return {'rec_exact': 1.0 if ex else 0.0, 'rec_near': 1.0 if nr else 0.0,
            'maxTc_to_ref': best, 'tc_to_input': float(np.mean(tci)) if tci else np.nan,
            'valid': float(np.mean(val)) if val else 0.0}


def main():
    arms = defaultdict(dict)
    for l in open(GENS):
        r = json.loads(l)
        arms[r['forced_arm']][r['target']] = row_scores(r)
    for l in open(FREE):
        r = json.loads(l)
        if r.get('split') == 'val':
            arms['free_running'][r['target']] = row_scores(r)

    order = ['free_running', 'self', 'oracle', 'mismatch']
    common = sorted(set.intersection(*[set(arms[a]) for a in order if arms[a]]))
    keys = ['rec_exact', 'rec_near', 'maxTc_to_ref', 'tc_to_input', 'valid']
    print('n = %d inputs common to all arms\n' % len(common))
    print('%-14s' % 'arm' + ''.join('%13s' % k for k in keys))
    means = {}
    for a in order:
        if not arms[a]:
            continue
        means[a] = {k: float(np.nanmean([arms[a][t][k] for t in common])) for k in keys}
        print('%-14s' % a + ''.join('%13.3f' % means[a][k] for k in keys))

    print('\npaired Wilcoxon vs free_running (n=%d)' % len(common))
    tests = {}
    for a in ['self', 'oracle', 'mismatch']:
        if not arms[a]:
            continue
        print('  %s' % a)
        for k in keys[:4]:
            x = np.array([arms[a][t][k] for t in common], float)
            y = np.array([arms['free_running'][t][k] for t in common], float)
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            if np.allclose(x, y):
                print('    %-14s delta %+.4f  (identical)' % (k, 0.0))
                continue
            p = stats.wilcoxon(x, y).pvalue
            tests['%s|%s' % (a, k)] = {'delta': float(x.mean() - y.mean()), 'p': float(p)}
            print('    %-14s delta %+.4f   p=%.4g' % (k, x.mean() - y.mean(), p))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({'n': len(common), 'means': means, 'paired_vs_free': tests}, open(OUT, 'w'), indent=1)
    print('\nwrote %s' % OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
