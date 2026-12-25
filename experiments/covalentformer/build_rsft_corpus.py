#!/usr/bin/env python
"""Keep only the sampled bridges that led to the chemist's actual molecule, and build a corpus.

WHY THIS IS THE ARM THAT MATTERS. The literature target is the author's intent and then a
molecule, with nothing in between; the machine corpus has a 79-word rationale that names the edit,
which is why its SMILES loss is 0.045 against the literature's 0.184 on edits of identical
difficulty. Supplying a COMPUTED middle step (add_edit_sentence.py) worked -- SMILES 0.1387 on
M1-v2 against an untreated 0.1837 -- but it has two limits a reviewer rightly pressed on: the
sentence is only as articulate as an MCS renderer can be, and the trained model emitted it in just
9% of its benchmark generations, so it tolerated the format rather than reasoning through it.

A sampled bridge has neither limit. It is the model's own sentence, so producing it at inference
is the behaviour being trained; and it is kept ONLY IF its continuation reproduced the molecule the
chemist really made, so it cannot be a plausible-sounding non-explanation. The verifier is exact
and ungameable, which is the part most reasoning work has to approximate with a reward model.

MEASURED YIELD. Over 150 probe pairs at k=4: 30.0% of pairs had at least one exact hit, 32.7% at
Tanimoto >= 0.99, 49.3% at >= 0.80, with 8.3% of samples unparsable.

THE PROMPT IS REBUILT FROM THE SOURCE CORPUS, NOT FROM THE SAMPLING PROMPT. Sampling appended the
author's intent and "The change:" to the prompt so that what got sampled was the bridge alone. A
training row must not inherit that: the model has to produce the intent as well, so the prompt
here is the original pocket prompt and the intent moves into the completion, ahead of the bridge.
Rows are keyed by pair id, which gen_from_prompts carries through untouched.

ONE BRIDGE PER PAIR. Where several samples hit, the SHORTEST accepted bridge is kept -- long
samples that happen to land tend to ramble through alternatives, and training on several bridges
for one pair would reintroduce the rationale multiplicity we spent a night measuring.

    python experiments/covalentformer/build_rsft_corpus.py \
        --gens gens_rsft_full.jsonl --source <corpus>/sft_pocket.jsonl \
        --out <corpus_rsft>/sft_pocket.jsonl [--accept exact|tc99]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

SMILES_MARK = '\nSMILES:'
CUE = 'The change:'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--source', required=True, help='the corpus the prompts were built from')
    ap.add_argument('--out', required=True)
    ap.add_argument('--accept', choices=['exact', 'tc99'], default='exact')
    ap.add_argument('--max-bridge-words', dest='max_words', type=int, default=60)
    a = ap.parse_args()

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    fpgen = rfg.GetMorganGenerator(radius=2, fpSize=2048)

    def canon(s):
        m = Chem.MolFromSmiles(s or '')
        return (Chem.MolToSmiles(m), m) if m else (None, None)

    src = {}
    for line in open(os.path.expanduser(a.source)):
        r = json.loads(line)
        if r.get('pair'):
            src[r['pair']] = r

    # ---- collect the accepted bridges
    best = {}
    tally = collections.Counter()
    for line in open(os.path.expanduser(a.gens)):
        g = json.loads(line)
        pair = g.get('pair')
        row = src.get(pair)
        if not row:
            tally['sample whose pair is not in the source corpus'] += 1
            continue
        gold_c, gold_m = canon(row.get('analogue_smiles'))
        got_c, got_m = canon(g.get('gen_smiles'))
        if gold_m is None:
            continue
        if got_m is None:
            tally['unparsable sample'] += 1
            continue
        if got_c == gold_c:
            ok = True
        elif a.accept == 'tc99':
            ok = DataStructs.TanimotoSimilarity(fpgen.GetFingerprint(got_m),
                                               fpgen.GetFingerprint(gold_m)) >= 0.99
        else:
            ok = False
        if not ok:
            tally['sample missed the molecule'] += 1
            continue
        # the bridge is what the model wrote after the cue, before its SMILES line
        comp = g.get('completion') or ''
        body = comp.split(SMILES_MARK, 1)[0]
        i = body.find(CUE)
        bridge = (body[i:] if i != -1 else CUE + ' ' + body).strip()
        bridge = ' '.join(bridge.split())
        if not bridge.endswith('.'):
            bridge += '.'
        if len(bridge.split()) > a.max_words:
            tally['accepted but the bridge rambles -- dropped'] += 1
            continue
        tally['accepted sample'] += 1
        if pair not in best or len(bridge) < len(best[pair]):
            best[pair] = bridge

    # ---- write the corpus: prompt as it was, intent then bridge then SMILES in the completion
    out_rows, kept = [], 0
    for pair, row in src.items():
        if row.get('split') != 'train':
            out_rows.append(row)                     # val and excluded pass through untouched
            continue
        bridge = best.get(pair)
        if bridge is None:
            # Kept with its ORIGINAL target. Dropping these would leave 2,748 train rows against
            # the baseline's 9,019, and any loss difference would then be corpus size rather than
            # bridge quality -- the cot arm made the same choice, carrying a bridge on 51.6% of
            # rows and leaving the rest as they were, so the arms stay one-variable.
            out_rows.append(row)
            tally['train row with no verified bridge -- target unchanged'] += 1
            continue
        r = dict(row)
        intent = ' '.join((row.get('sentence') or '').split())
        intent = re.split(r'\s*The change:', intent)[0].strip()
        comp = row['completion']
        cut = comp.find(SMILES_MARK)
        if cut == -1:
            continue
        head = (intent + ' ' + bridge).strip()
        r['completion'] = head + comp[cut:]
        r['sentence'] = intent                       # the multiplicity key stays the author's
        r['bridge_char_start'] = len(intent) + 1
        r['edit_sentence'] = bridge
        r['bridge_source'] = 'sampled_verified'
        out_rows.append(r)
        kept += 1

    os.makedirs(os.path.dirname(os.path.expanduser(a.out)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.out), 'w') as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + '\n')

    n_train = sum(1 for r in src.values() if r.get('split') == 'train')
    for k, v in tally.most_common():
        print('  %-48s %7d' % (k, v))
    print('pairs with a verified bridge: %d of %d train rows (%.1f%%)'
          % (kept, n_train, 100.0 * kept / max(1, n_train)))
    print('acceptance rule: %s' % a.accept)
    print('wrote %s (%d rows incl. val and excluded)' % (a.out, len(out_rows)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
