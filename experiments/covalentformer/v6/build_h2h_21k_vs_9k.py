#!/usr/bin/env python3
"""Paired head-to-head: pocket-21k vs PocketPair-9k, same prompt, two answers, blind.

WHY PAIRED AND NOT TWO SINGLE-SLOT SCORES. The two arms have already been scored separately,
and the numbers do not settle anything: teacher-forced loss mostly measures verbosity (the two
corpora's reference sentences are 77 and 33 words), and two single-slot panels scored in
different sittings drift more than the arms differ. Here one reviewer sees ONE prompt and BOTH
answers at once, in a per-item shuffled order, and must choose -- so verbosity, sitting and
reviewer leniency cancel.

BOTH TEST SETS, because each model is at home on one of them. On the 21k val the pockets are
cofold-derived and the pairs are ChEMBL potency pairs; on the 9k val the pockets are
crystallographic and the pairs are PDB pairs. A model that only wins at home is a different
claim from a model that wins on both, and the table must be able to say which.

THREE QUESTIONS, scored per slot and then as a forced choice:
  smiles     is the proposed molecule a sound, makeable analogue of the input?
  reason     is the stated rationale a sound account of THAT change?
  pocket     does the rationale use the pocket it was given -- and are its contacts real?
             (a residue not in the shown contact table is invented, however plausible)

CONTROLS, seeded and scored first: a scrambled rationale, an injected residue absent from the
table, and a decoy molecule unrelated to the input. A panel that misses those is not reporting
on the arms.
"""
import argparse
import json
import os
import random
import re

RES = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|'
                 r'TYR|VAL)\d+\b')
DECOYS = ['CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C',
          'CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'OC(=O)c1ccccc1O']
BOGUS = ['TRP451', 'HIS212', 'GLN389', 'MET77', 'ASN163', 'LEU735']


def table_block(prompt):
    if 'POCKET CONTACTS' not in (prompt or ''):
        return None
    tail = prompt.split('POCKET CONTACTS', 1)[1].split('### Response')[0]
    return 'MEASURED POCKET CONTACTS' + tail.strip()[:2600]


def load(p):
    return {r['pair']: r for r in (json.loads(l) for l in open(p) if l.strip())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--per-set', type=int, default=20)
    ap.add_argument('--reviewers', type=int, default=3)
    ap.add_argument('--seed', type=int, default=31)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    G = os.path.expanduser(a.gens)

    corpus = {}
    for f in ('corpus_potency_pocket.jsonl', 'corpus_g3g4_pocket.jsonl'):
        for line in open(os.path.join(G, f)):
            r = json.loads(line)
            corpus.setdefault(r.get('pair'), r)

    items, key = [], []
    for testset, fa, fb in (('21k val (cofold pockets, ChEMBL pairs)',
                             'pocket21k_on_21kval.jsonl', 'pp9k_on_21kval.jsonl'),
                            ('9k val (crystal pockets, PDB pairs)',
                             'pocket21k_on_9kval.jsonl', 'pp9k_on_9kval.jsonl')):
        A, B = load(os.path.join(G, fa)), load(os.path.join(G, fb))
        shared = [p for p in A if p in B]
        rng.shuffle(shared)
        taken = 0
        for pid in shared:
            if taken >= a.per_set:
                break
            src = corpus.get(pid)
            if not src:
                continue
            tbl = table_block(src.get('prompt'))
            sa, sb = A[pid], B[pid]
            if not (sa.get('gen_sentence') and sb.get('gen_sentence')
                    and sa.get('gen_smiles') and sb.get('gen_smiles')):
                continue
            taken += 1
            slots = [('pocket21k', sa), ('pp9k', sb)]
            rng.shuffle(slots)                      # per-item order, so slot never means arm
            items.append({'test_set': testset, 'target': src.get('target'),
                          'input_smiles': src.get('input_smiles'), 'contact_table': tbl,
                          'slot_1': {'sentence': slots[0][1]['gen_sentence'],
                                     'proposed_smiles': slots[0][1]['gen_smiles']},
                          'slot_2': {'sentence': slots[1][1]['gen_sentence'],
                                     'proposed_smiles': slots[1][1]['gen_smiles']}})
            key.append({'test_set': testset, 'pair': pid, 'kind': 'real',
                        'slot_1': slots[0][0], 'slot_2': slots[1][0]})

    # controls, built from the real pool so they look identical in form
    pool = list(range(len(items)))
    rng.shuffle(pool)
    for i in pool[:3]:
        j = rng.choice([k for k in pool if k != i])
        it = json.loads(json.dumps(items[i]))
        it['slot_2'] = dict(it['slot_2'], sentence=items[j]['slot_2']['sentence'])
        items.append(it)
        key.append({'kind': 'ctrl_scrambled_reason', 'bad_slot': 2,
                    'test_set': items[i]['test_set']})
    for i in pool[3:6]:
        it = json.loads(json.dumps(items[i]))
        bogus = next((b for b in BOGUS if b not in (it['contact_table'] or '')), 'TRP451')
        s = it['slot_1']['sentence']
        m = RES.search(s)
        it['slot_1']['sentence'] = (s[:m.start()] + bogus + s[m.end():]) if m else \
            s.rstrip('.') + ', packing against ' + bogus + ' at 3.4 A.'
        items.append(it)
        key.append({'kind': 'ctrl_invented_residue', 'bad_slot': 1, 'injected': bogus,
                    'test_set': items[i]['test_set']})
    for i in pool[6:9]:
        it = json.loads(json.dumps(items[i]))
        it['slot_2']['proposed_smiles'] = rng.choice(DECOYS)
        items.append(it)
        key.append({'kind': 'ctrl_decoy_molecule', 'bad_slot': 2,
                    'test_set': items[i]['test_set']})

    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[i] for i in order]
    key = [key[i] for i in order]
    for n, (it, k) in enumerate(zip(items, key), 1):
        it['item_id'] = k['item_id'] = 'h2h_%03d' % n

    instr = (
        'You are a medicinal chemist comparing two automated design models. Each item gives ONE '
        'prompt -- a target, an input ligand, and the measured pocket contacts of that ligand -- '
        'and TWO answers to it, slot_1 and slot_2. You are not told which model wrote which, and '
        'the order is shuffled for every item.\n\n'
        'Score EACH SLOT on three questions, then choose between them:\n'
        '  smiles_sound     Is the proposed molecule a reasonable, makeable analogue of the '
        'input ligand? yes / no\n'
        '  reason_sound     Is the stated rationale a sound medicinal-chemistry account of THAT '
        'change? yes / partly / no\n'
        '  pocket_used      Does the rationale actually use the pocket it was shown, and are the '
        'contacts it cites real? "yes" = uses the table and every cited contact is in it; '
        '"generic" = sound chemistry but does not use the pocket; "invented" = cites a residue, '
        'distance or interaction the table does not support.\n\n'
        'Then: better_smiles, better_reason, better_pocket -- each "slot_1" | "slot_2" | "tie". '
        'And overall "slot_1" | "slot_2" | "tie" for which answer you would put in front of a '
        'project chemist.\n\n'
        'Judge only from what the item shows. A residue not in the contact table is invented '
        'even if it sounds plausible. Some items are deliberately corrupted; you are not told '
        'which.\n\n'
        'Return JSON: {"reviewer": "<id>", "verdicts": [{"item_id": "...", '
        '"slot_1": {"smiles_sound": "...", "reason_sound": "...", "pocket_used": "..."}, '
        '"slot_2": {...}, "better_smiles": "...", "better_reason": "...", '
        '"better_pocket": "...", "overall": "...", "note": "one line, only if something is '
        'wrong"}]}')

    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    for rv in range(1, a.reviewers + 1):
        json.dump({'reviewer': 'rv%d' % rv, 'instructions': instr, 'items': items},
                  open(os.path.join(out, 'task_rv%d.json' % rv), 'w'), indent=1)
    json.dump({'n_items': len(items), 'key': key}, open(os.path.expanduser(a.key), 'w'), indent=1)
    print('wrote %d tasks to %s' % (a.reviewers, out))
    print('  %d items: %d real (%d per test set), %d controls'
          % (len(items), sum(1 for k in key if k['kind'] == 'real'), a.per_set,
             sum(1 for k in key if k['kind'] != 'real')))
    print('  key (DO NOT SHIP): %s' % a.key)


if __name__ == '__main__':
    main()
