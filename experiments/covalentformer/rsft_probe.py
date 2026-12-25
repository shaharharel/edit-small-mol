#!/usr/bin/env python
"""Measure whether a molecule verifier accepts often enough for rejection-sampling SFT.

THE IDEA BEING PRICED. Our literature targets are the author's intent ("improve selectivity over
PI3Kbeta", 24.7 words) and then a molecule, with nothing in between; the machine-label corpus has
a 79-word rationale that names the change, which is why its SMILES loss is 0.045 against the
literature's 0.184 on edits of identical difficulty. Rejection-sampling SFT fills that gap with a
bridge the model writes itself and that we KEEP ONLY IF IT LEADS TO THE AUTHOR'S ACTUAL MOLECULE.
We have an exact verifier for 9,794 pairs -- the analogue the chemist really made -- which is the
part most reasoning work has to approximate with a reward model.

WHAT THIS SCRIPT DECIDES. Yield. A round over the full corpus is ~78k generations, about ten GPU
hours, and it is only worth spending if the verifier accepts often enough to leave a usable
corpus. Two modes: `build` writes a probe prompt file, `score` reads the generations back and
reports the acceptance rate per pair and per sample, at exact match and at Tanimoto thresholds.

THE INTENT IS THE PREFIX, NOT THE TARGET OF THE SAMPLING. Each probe prompt carries the author's
own intent sentence as the start of the response, so what gets sampled is the BRIDGE from that
intent to a molecule, and the human sentence stays the thing the eventual model learns to produce.
Sampling the intent too would hand the corpus over to the model's own voice entirely, which is the
failure we are trying to avoid.

    python experiments/covalentformer/rsft_probe.py build --in <corpus>/sft_pocket.jsonl \
        --out probe_prompts.jsonl --n 150
    python experiments/covalentformer/rsft_probe.py score --gens gens_probe.jsonl \
        --probe probe_prompts.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re

BRIDGE_CUE = ' The change:'


def build(a):
    rows = [json.loads(l) for l in open(os.path.expanduser(a.src))]
    tr = [r for r in rows if r.get('split') == 'train' and r.get('prompt')
          and r.get('analogue_smiles') and (r.get('sentence') or '').strip()]
    random.Random(a.seed).shuffle(tr)
    out = []
    for r in tr[:a.n]:
        intent = ' '.join((r['sentence']).split())
        # strip any computed edit sentence a cot corpus may have appended: the bridge is what we
        # are asking the model to produce, so handing it over would measure nothing.
        intent = re.split(r'\s*The change:', intent)[0].strip()
        out.append({'pair': r.get('pair'), 'prompt': r['prompt'] + intent + BRIDGE_CUE,
                    'gold_smiles': r['analogue_smiles'], 'input_smiles': r.get('input_smiles'),
                    'intent': intent})
    with open(os.path.expanduser(a.out), 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    print('probe prompts: %d (each one samples k bridges from the author\'s own intent)' % len(out))
    print('wrote %s' % a.out)
    return 0


def score(a):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)

    def canon(s):
        m = Chem.MolFromSmiles(s or '')
        return (Chem.MolToSmiles(m), m) if m else (None, None)

    probe = {}
    for l in open(os.path.expanduser(a.probe)):
        r = json.loads(l)
        probe[r['pair']] = r

    by_pair = collections.defaultdict(list)
    for l in open(os.path.expanduser(a.gens)):
        r = json.loads(l)
        p = r.get('pair') or r.get('id')
        s = r.get('gen_smiles')
        if s is None:
            m = re.search(r'SMILES:\s*(\S+)', r.get('completion') or '')
            s = m.group(1) if m else None
        by_pair[p].append(s)

    tally = collections.Counter()
    tcs = []
    samples = 0
    for p, gens in by_pair.items():
        q = probe.get(p)
        if not q:
            continue
        g_can, g_mol = canon(q['gold_smiles'])
        if g_mol is None:
            continue
        hit_exact = hit_99 = hit_80 = False
        for s in gens:
            samples += 1
            c, m = canon(s)
            if m is None:
                tally['unparsable sample'] += 1
                continue
            tc = DataStructs.TanimotoSimilarity(gen.GetFingerprint(m), gen.GetFingerprint(g_mol))
            tcs.append(tc)
            if c == g_can:
                hit_exact = True
                tally['sample matches the author\'s molecule exactly'] += 1
            if tc >= 0.99:
                hit_99 = True
            if tc >= 0.80:
                hit_80 = True
        tally['pairs probed'] += 1
        tally['pairs with an EXACT hit in k'] += hit_exact
        tally['pairs with a TC>=0.99 hit in k'] += hit_99
        tally['pairs with a TC>=0.80 hit in k'] += hit_80

    n = max(1, tally['pairs probed'])
    print('samples scored: %d over %d pairs (k ~ %.1f)' % (samples, n, samples / n))
    for k in ('pairs with an EXACT hit in k', 'pairs with a TC>=0.99 hit in k',
              'pairs with a TC>=0.80 hit in k'):
        print('  %-36s %5d  (%4.1f%% of pairs)' % (k, tally[k], 100.0 * tally[k] / n))
    print('  %-36s %5d' % ('unparsable samples', tally['unparsable sample']))
    if tcs:
        tcs.sort()
        print('  TC to the gold analogue: median %.3f  p90 %.3f  max %.3f'
              % (tcs[len(tcs) // 2], tcs[int(0.9 * len(tcs))], tcs[-1]))
    kept = tally['pairs with an EXACT hit in k']
    print('\nAT THIS YIELD a full round keeps ~%d of 9,794 pairs on exact match, ~%d at TC>=0.99.'
          % (round(9794 * kept / n), round(9794 * tally['pairs with a TC>=0.99 hit in k'] / n)))
    print('A corpus under ~2,000 accepted bridges is probably not worth a night; under ~10%%')
    print('acceptance the verifier has to loosen to a TC threshold, which weakens the guarantee')
    print('that the bridge actually explains THIS molecule.')
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--in', dest='src', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--n', type=int, default=150)
    b.add_argument('--seed', type=int, default=0)
    s = sub.add_parser('score')
    s.add_argument('--gens', required=True)
    s.add_argument('--probe', required=True)
    a = ap.parse_args()
    return build(a) if a.cmd == 'build' else score(a)


if __name__ == '__main__':
    raise SystemExit(main())
