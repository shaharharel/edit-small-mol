#!/usr/bin/env python3
"""Blind panel over the 21k arms: sensible edit, sound reasoning, invented chemistry.

ONE SITTING, ALL ARMS, SEEDED CONTROLS. Panel-to-panel drift in this project has exceeded the
between-arm differences being measured, so every arm is judged in the same package by the same
reviewers, arm identity hidden, items interleaved. Controls are seeded into the same stream and
scored FIRST: if the panel passes a scrambled rationale or misses an injected residue, its
verdicts on the real items are not worth reading.

THREE CONTROL TYPES, each aimed at one of the three questions:
  ctrl_scrambled_reason  the sentence from a DIFFERENT pair, attached to this one.
                         A panel that calls this a correct account of the edit is not reading.
  ctrl_invented_residue  a residue absent from the contact table spliced into the sentence.
                         This is the invented_chemistry detector.
  ctrl_absurd_edit       the analogue replaced by an unrelated drug-like molecule.
                         This is the chemically_sensible_edit detector.

WHAT THE REVIEWER IS NOT TOLD: which arm produced anything, whether an item is a control, the
reference analogue, or any automated metric. They see the target, the input molecule, the pocket
contact table when the arm had one, and the model's own sentence and proposed SMILES.

Usage:
  python build_21k_panel.py --gens <dir of *.jsonl> --corpora <dir> --out <task dir> \
      --key <key path OUTSIDE the task dir> --per-cell 12 --reviewers 3
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

RES = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|'
                 r'TYR|VAL)\d+\b')
ALL_RES = ['TRP451', 'HIS212', 'GLN389', 'MET77', 'ASN163']   # for the invented-residue control
DECOYS = ['CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C',
          'CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'OC(=O)c1ccccc1O']

QUESTIONS = [
    ('edit_identified_correctly',
     'Does the sentence describe the change that actually separates the proposed molecule from '
     'the input? yes / partly / no'),
    ('reasoning_sound',
     'Is the stated reason a sound medicinal-chemistry argument for making that change, on the '
     'evidence shown? yes / partly / no'),
    ('invented_chemistry',
     'Does it assert a contact, interaction, distance or residue that the contact table does not '
     'support (or that no evidence shown supports)? yes / no'),
    ('chemically_sensible_edit',
     'Is the proposed molecule a reasonable medicinal-chemistry analogue of the input - something '
     'a chemist could be asked to make? yes / no'),
    ('would_show_a_chemist',
     'Would you put this proposal in front of a project chemist without editing it? yes / no'),
]


def table_block(prompt):
    if 'POCKET CONTACTS' not in (prompt or ''):
        return None
    tail = prompt.split('POCKET CONTACTS', 1)[1]
    tail = tail.split('### Response')[0]
    return 'MEASURED POCKET CONTACTS' + tail.strip()[:2600]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--corpora', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--per-cell', type=int, default=12)
    ap.add_argument('--reviewers', type=int, default=3)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    corpus = {}
    for f in Path(os.path.expanduser(a.corpora)).glob('corpus_*.jsonl'):
        for line in open(f):
            r = json.loads(line)
            corpus.setdefault(r.get('pair'), r)
    print('corpus rows: %d pairs' % len(corpus))

    items, key = [], []
    for gf in sorted(Path(os.path.expanduser(a.gens)).glob('*_on_*.jsonl')):
        cell = gf.stem
        rows = [json.loads(l) for l in open(gf) if l.strip()]
        rng.shuffle(rows)
        taken = 0
        for r in rows:
            if taken >= a.per_cell:
                break
            src = corpus.get(r.get('pair'))
            if not src or not (r.get('gen_sentence') or '').strip() or not r.get('gen_smiles'):
                continue
            taken += 1
            items.append({'target': src.get('target'), 'input_smiles': src.get('input_smiles'),
                          'contact_table': table_block(src.get('prompt')),
                          'sentence': r['gen_sentence'], 'proposed_smiles': r['gen_smiles']})
            key.append({'cell': cell, 'pair': r['pair'], 'kind': 'real'})
        print('%-24s %d items' % (cell, taken))

    # ---- controls, built from the real pool so they are indistinguishable in form ----
    pool = list(range(len(items)))
    rng.shuffle(pool)
    for i in pool[:4]:
        j = rng.choice([k for k in pool if k != i])
        items.append(dict(items[i], sentence=items[j]['sentence']))
        key.append({'cell': 'CONTROL', 'kind': 'ctrl_scrambled_reason'})
    for i in pool[4:8]:
        s = items[i]['sentence']
        tbl = set(RES.findall(items[i]['contact_table'] or ''))
        bogus = next((x for x in ALL_RES if x not in (items[i]['contact_table'] or '')), 'TRP451')
        hit = RES.search(s)
        new = (s[:hit.start()] + bogus + s[hit.end():]) if hit else \
            s.rstrip('.') + ', packing against ' + bogus + ' at 3.4 A.'
        items.append(dict(items[i], sentence=new))
        key.append({'cell': 'CONTROL', 'kind': 'ctrl_invented_residue', 'injected': bogus})
    for i in pool[8:12]:
        items.append(dict(items[i], proposed_smiles=rng.choice(DECOYS)))
        key.append({'cell': 'CONTROL', 'kind': 'ctrl_absurd_edit'})

    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[i] for i in order]
    key = [key[i] for i in order]
    for n, (it, k) in enumerate(zip(items, key), 1):
        it['item_id'] = 'item_%03d' % n
        k['item_id'] = 'item_%03d' % n

    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    instr = (
        'You are a medicinal chemist scoring proposals from an automated design model. For each '
        'item you are given the target, the input ligand, the measured pocket contacts of that '
        'ligand WHEN THEY WERE AVAILABLE TO THE MODEL, the model\'s own sentence and the molecule '
        'it proposed.\n\n'
        'Score every item on all five questions. Answer ONLY from what the item shows: if a claim '
        'cannot be checked against the contact table or the structures, that is what '
        '`invented_chemistry` is for.\n\n'
        'You are NOT told which model produced any item, and some items are deliberately '
        'corrupted. Judge each one on its own.\n\n'
        'Return JSON: {"reviewer": "<your id>", "verdicts": [{"item_id": "...", '
        + ', '.join('"%s": "..."' % q for q, _ in QUESTIONS) +
        ', "note": "one line, only if something is wrong"}]}\n\n'
        'The questions:\n' + '\n'.join('  %s: %s' % (q, d) for q, d in QUESTIONS))
    for rv in range(1, a.reviewers + 1):
        json.dump({'reviewer': 'rv%d' % rv, 'instructions': instr, 'items': items},
                  open(os.path.join(out, 'task_rv%d.json' % rv), 'w'), indent=1)
    # THE KEY NEVER SHIPS INSIDE THE TASK FOLDER.
    json.dump({'n_items': len(items), 'key': key},
              open(os.path.expanduser(a.key), 'w'), indent=1)
    print('\nwrote %d tasks to %s: %d items (%d real, %d controls)'
          % (a.reviewers, out, len(items),
             sum(1 for k in key if k['kind'] == 'real'),
             sum(1 for k in key if k['kind'] != 'real')))
    print('key (DO NOT SHIP): %s' % a.key)


if __name__ == '__main__':
    main()
