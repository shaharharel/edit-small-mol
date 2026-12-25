#!/usr/bin/env python
"""Blind panel over EXISTING generations: same prompt, several arms, slots reshuffled per case.

WHY FROM EXISTING GENERATIONS. A chemist panel is the only instrument that answers "is this
reasoning any good", and every automatic metric we have measures something narrower: loss measures
imitation, change-match measures self-consistency, cite/precision measure whether a residue is in
the table. None of them can say whether an argument is one a medicinal chemist would make. The
generations already exist, so the panel costs no GPU.

WHY THE LITERATURE TEST SET AND NOT THE 262. Panels compare arms, so the arms must have seen the
SAME prompt. On the 262 set they did not: the training chain generates from eval262.jsonl (4 A
table, no residue block) while the machine-label arm and the checkpoint sweep used eval262_P3.jsonl
(5 A table plus residue block, 18 residues offered where the other offers 8). Judging those side
by side would score the context, not the model. On testset_M2 every arm saw one file.

THE KEY IS WRITTEN OUTSIDE THE PANEL DIRECTORY. Slots are reshuffled per case so a reviewer cannot
learn "C is always the new one", and the mapping lives in a separate file that is not handed out.

    python experiments/covalentformer/v6/build_agent_panel.py \
        --prompts testset_M2.jsonl --out panel.json --key panel_KEY.json \
        --arm baseline=gens_M2v2_testM2.jsonl --arm staged=gens_M2v2stg_testM2.jsonl --cases 12
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--arm', action='append', required=True, metavar='NAME=GENS')
    ap.add_argument('--dir', default='data/covf_M1_M2_eval')
    ap.add_argument('--out', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--cases', type=int, default=12)
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()

    P = {}
    for line in open(os.path.join(a.dir, a.prompts)):
        r = json.loads(line)
        P[r.get('pair') or r.get('id')] = r

    arms = {}
    for spec in a.arm:
        name, f = spec.split('=', 1)
        d = {}
        for line in open(os.path.join(a.dir, 'gens', f)):
            g = json.loads(line)
            d[g.get('pair') or g.get('id')] = g
        arms[name] = d

    shared = set(P)
    for d in arms.values():
        shared &= set(d)
    rng = random.Random(a.seed)
    keys = sorted(shared)
    rng.shuffle(keys)
    keys = keys[:a.cases]

    cases, key = [], []
    for i, k in enumerate(keys, 1):
        p = P[k]
        names = sorted(arms)
        rng.shuffle(names)
        slots = {}
        for letter, nm in zip('ABCDEFG', names):
            g = arms[nm][k]
            comp = g.get('completion') or ''
            smi = g.get('gen_smiles')
            if smi is None:
                m = re.search(r'SMILES:\s*(\S+)', comp)
                smi = m.group(1) if m else ''
            slots[letter] = {'reason': ' '.join(comp.split('SMILES:', 1)[0].split()),
                             'smiles': smi}
            key.append({'case': i, 'slot': letter, 'arm': nm, 'pair': k})
        cases.append({'case': i, 'target': p.get('target_name') or p.get('target_chembl_id'),
                      'input_smiles': p.get('input_smiles'),
                      'pocket': p.get('prompt'),
                      'proposals': slots})

    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or '.', exist_ok=True)
    json.dump({'what': 'blind panel over existing generations', 'prompts': a.prompts,
               'arms': len(arms), 'cases': cases},
              open(os.path.expanduser(a.out), 'w'), indent=1)
    json.dump(key, open(os.path.expanduser(a.key), 'w'), indent=1)
    print('panel: %d cases x %d arms -> %s' % (len(cases), len(arms), a.out))
    print('key (NOT for the reviewers): %s' % a.key)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
