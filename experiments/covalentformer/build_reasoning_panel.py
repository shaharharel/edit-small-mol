#!/usr/bin/env python
"""A blind chemist panel on the MODEL'S OWN reasoning, with seeded controls.

WHY A NEW BUILDER AND NOT THE LITERATURE ONE. `lit_intent_review` shows a chemist a pair from a
paper and asks whether the paper's stated reason is sound. Here the sentence is the model's, the
analogue is the model's, and the question is different: does this rationale describe the edit this
model actually made, and is its structural claim supportable by the contact table the model was
shown. No panel has ever scored this model's sentences; the only reasoning percentages we hold
belong to a different model on a different corpus.

CONTROLS ARE SEEDED AND READ FIRST, because panel-to-panel drift in this programme has repeatedly
exceeded the differences being measured. Three kinds, interleaved and indistinguishable:

  reference   the corpus's own sentence for that pair, shown against the REFERENCE analogue. Our
              automatic check says these name a group that really changed 86.1% of the time, so a
              panel that does not rate them highest is not calibrated and the round is void.
  mismatch    a sentence written for a DIFFERENT pair, shown against this model's molecule. Its
              residues are real but belong elsewhere, so a reviewer who rates these as sound is
              not reading the contact table.
  model       the thing we actually want scored.

THE ANSWER KEY NEVER SHIPS. `items.json` carries no arm label; the mapping lives in a KEY file
written outside the app directory, and the scorer joins on card id. This is the same rule that
protects the double-labelling measurement elsewhere in the project.

THREE QUESTIONS, because "is this good" is not answerable:
  1. does the sentence describe the edit from the input to the molecule shown?   (faithful)
  2. is the structural claim supportable by the contact table shown?             (grounded)
  3. would you put this compound on a synthesis list?                            (useful)

    python experiments/covalentformer/build_reasoning_panel.py \
        --gens <full_greedy_gens.jsonl> --corpus <corpus_potency_pocket.jsonl> \
        --out experiments/covalentformer/reasoning_panel --n 90
"""
from __future__ import annotations

import argparse
import collections
import html
import json
import os
import random
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
RDLogger.DisableLog('rdApp.*')

AA = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS',
      'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}


def svg(smi, w=330, h=250):
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return '<div style="font:11px monospace;opacity:.6">unparseable</div>'
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    return d.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>\n", '')


def props(smi):
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return {}
    return {'MW': round(Descriptors.MolWt(m), 1), 'cLogP': round(Crippen.MolLogP(m), 2),
            'TPSA': round(rdMolDescriptors.CalcTPSA(m), 1)}


def contact_block(prompt, limit=24):
    """The rows the model was shown, so the reviewer can check a claim rather than trust it."""
    if not prompt or 'POCKET CONTACTS' not in prompt:
        return ''
    blk = prompt.split('POCKET CONTACTS', 1)[1]
    lines = [l.rstrip() for l in blk.splitlines() if l.strip()][:limit]
    return html.escape('\n'.join(lines))


def residues(t):
    return {m.group(0).upper() for m in re.finditer(r'[A-Z]{3}\d+', (t or '').upper())
            if m.group(0)[:3] in AA}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=90, help='total cards including controls')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    bench = {}
    for line in open(a.corpus):
        r = json.loads(line)
        if r.get('split') == 'val':
            bench.setdefault(r['input_smiles'], r)
    gens = [json.loads(l) for l in open(a.gens)]
    gens = [g for g in gens if g.get('input_smiles') in bench and g.get('gen_smiles')]
    random.shuffle(gens)

    # 60% model, 20% reference, 20% mismatch -- enough controls to detect a miscalibrated panel
    n_model = int(a.n * 0.6)
    n_ref = n_mis = (a.n - n_model) // 2
    picked, key = [], []
    pool = gens[:n_model + n_ref + n_mis]

    def card(cid, arm, inp, mol, sentence, b):
        return {
            'id': cid,
            'input_svg': svg(inp), 'mol_svg': svg(mol),
            'input_props': props(inp), 'mol_props': props(mol),
            'input_smiles': inp, 'mol_smiles': mol,
            'target': b.get('target') or b.get('target_chembl_id'),
            'reason': ' '.join((sentence or '').split()),
            'contacts': contact_block(b.get('prompt')),
            'n_residues_cited': len(residues(sentence)),
        }, {'id': cid, 'arm': arm, 'input_smiles': inp}

    for i, g in enumerate(pool):
        inp = g['input_smiles']
        b = bench[inp]
        cid = 'c%03d' % i
        if i < n_model:
            c, k = card(cid, 'model', inp, g.get('gen_smiles'), g.get('completion'), b)
        elif i < n_model + n_ref:
            # the corpus sentence beside the molecule it was written for
            c, k = card(cid, 'reference', inp, b.get('analogue_smiles'), b.get('sentence'), b)
        else:
            donor = random.choice([x for x in bench.values() if x['input_smiles'] != inp])
            c, k = card(cid, 'mismatch', inp, g.get('gen_smiles'), donor.get('sentence'), b)
        picked.append(c)
        key.append(k)

    random.shuffle(picked)
    os.makedirs(a.out, exist_ok=True)
    appdir = os.path.join(a.out, 'app')
    os.makedirs(appdir, exist_ok=True)
    json.dump(picked, open(os.path.join(appdir, 'items.json'), 'w'))
    # THE KEY LIVES OUTSIDE THE APP DIRECTORY, so a handed-over folder cannot carry the answers.
    json.dump(key, open(os.path.join(a.out, 'PANEL_KEY_DO_NOT_SHIP.json'), 'w'), indent=1)

    c = collections.Counter(k['arm'] for k in key)
    print('wrote %d cards to %s' % (len(picked), appdir))
    for k in sorted(c):
        print('   %-10s %3d' % (k, c[k]))
    print('key written to %s (never place this inside the app directory)'
          % os.path.join(a.out, 'PANEL_KEY_DO_NOT_SHIP.json'))
    print('\nquestions per card: faithful / grounded / useful')
    print('calibration rule: if the panel does not rate `reference` highest on `faithful`, the')
    print('round is void -- those sentences name a group that really changed 86.1% of the time.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
