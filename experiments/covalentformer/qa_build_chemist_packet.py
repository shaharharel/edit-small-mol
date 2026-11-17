#!/usr/bin/env python
"""Stratified samples of the two PocketPair-literature corpora, for chemists to read.

The computational audit can tell you that a reason names Lys745 and the contact table does not.
It cannot tell you whether the reason is CHEMISTRY -- whether a chemist reading the prompt alone
would call the stated edit and its justification sensible, and whether the pair shown is the pair
the sentence is about. That is what these packets are for.

STRATIFIED, NOT RANDOM, because the interesting failures are rare. A uniform 40-row sample of the
9k would contain about three residue-citing rows and would say nothing about the pocket question
that motivated the corpus. The strata are sampled evenly and the stratum is NOT written into the
packet -- a reviewer who knows a row was drawn because it cites a residue grades it differently.

    python experiments/covalentformer/qa_build_chemist_packet.py --n 40
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
AA3 = ('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val').split()
RES_RE = re.compile(r'\b(%s)[\s\-]?(\d{1,4})\b' % '|'.join(AA3 + [a.upper() for a in AA3]), re.I)


def stratum(r):
    cites = bool(RES_RE.search(r['sentence'] or ''))
    intent = 'design' if r.get('intent_class') == 'design_reason' else 'posthoc'
    gain = 'up' if (r.get('potency_gain_log') or 0) > 0 else 'flat_or_down'
    return '%s|%s|%s' % ('cites_residue' if cites else 'no_residue', intent, gain)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/pocketpair_lit')
    ap.add_argument('--out', default='data/pocketpair_lit/qa_packets')
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--seed', type=int, default=20261116)
    a = ap.parse_args()

    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    rng = random.Random(a.seed)
    for name in ('sft_pocket_9k.jsonl', 'sft_pocket_5k_potency.jsonl'):
        rows = [json.loads(l) for l in open(os.path.join(ROOT, a.dir, name))]
        used = [r for r in rows
                if r.get('verdict') != 'REJECT' and r.get('split') in ('train', 'val')]
        buckets = collections.defaultdict(list)
        for r in used:
            buckets[stratum(r)].append(r)
        for v in buckets.values():
            rng.shuffle(v)
        keys = sorted(buckets)
        picked, i = [], 0
        while len(picked) < a.n and any(buckets[k] for k in keys):
            k = keys[i % len(keys)]
            i += 1
            if buckets[k]:
                picked.append(buckets[k].pop())
        rng.shuffle(picked)

        tag = name.replace('sft_', '').replace('.jsonl', '')
        path = os.path.join(ROOT, a.out, 'qa_%s.md' % tag)
        with open(path, 'w') as fh:
            fh.write('# QA packet: %s   (%d of %d rows)\n\n' % (tag, len(picked), len(used)))
            fh.write('Each item is EXACTLY what the model is trained on: the prompt it reads and '
                     'the completion it must produce. Nothing has been added or cleaned.\n\n')
            for j, r in enumerate(picked, 1):
                fh.write('\n---\n\n## ITEM %d\n\n### PROMPT THE MODEL READS\n\n```\n%s```\n\n'
                         % (j, r['prompt']))
                fh.write('### COMPLETION THE MODEL MUST PRODUCE\n\n```\n%s\n```\n\n'
                         % r['completion'])
                fh.write('_(target %s; source paper %s)_\n' % (r['target'], r['doc_id']))
        json.dump([{k: r[k] for k in ('task_id', 'doc_id', 'target', 'target_chembl_id',
                                      'input_smiles', 'analogue_smiles', 'sentence',
                                      'intent_class', 'potency_gain_log', 'std_type', 'split')}
                   for r in picked],
                  open(os.path.join(ROOT, a.out, 'qa_%s.key.json' % tag), 'w'), indent=1)
        print('%-24s %3d items -> %s' % (tag, len(picked), path))
        print('   strata: %s' % dict(collections.Counter(stratum(r) for r in picked)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
