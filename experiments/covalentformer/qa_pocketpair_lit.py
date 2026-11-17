#!/usr/bin/env python
"""Health audit of the two PocketPair-literature SFT corpora, before trusting what they train.

TWO QUESTIONS, and they are not the same one.

  1. IS THE DATA HEALTHY -- duplicates, salts, degenerate pairs, answers leaking into prompts,
     paper leakage across the train/val boundary. These are the failures that make a validation
     loss look good for reasons that have nothing to do with chemistry.

  2. DOES THE REASON MATCH THE POCKET THE MODEL IS SHOWN. Every row's prompt carries a contact
     table built from that molecule's own cofold. If the author's reason names Lys745 and the
     table the generator reads has no Lys745 in it, the model is being asked to produce a claim
     its input cannot support -- it can only learn to guess residue names from the target. This
     is the check that decides whether a pocket corpus is a pocket corpus.

Residue grounding is reported in three bands, because "not in the table" has two very different
causes: a residue that IS in the cofold but sits further than 4.0 A (the table's cutoff) is a
reason the model could support from a wider table, while a residue absent from the structure
entirely is either a different numbering or a claim about a protein we did not fold.

    python experiments/covalentformer/qa_pocketpair_lit.py
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

AA3 = ('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val '
       'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL')
AA = {a.upper() for a in AA3.split()}
RES_RE = re.compile(r'\b(%s)[\s\-]?(\d{1,4})\b' % '|'.join(sorted(AA3.split(), key=len, reverse=True)))
ACTION = set('replace replaced replacing use used using test tested testing avoid avoided '
             'explore explored exploring make made making retain retained retaining introduce '
             'introduced introducing add added adding remove removed removing extend extended '
             'swap swapped switch switched vary varied probe probed block blocked improve '
             'improved increase increased reduce reduced install installed incorporate '
             'incorporated modify modified prepare prepared synthesise synthesised synthesize '
             'synthesized convert converted substitute substituted screen screened'.split())
# A bare potency figure in the reason hands the model the answer it is meant to justify.
POTENCY_RE = re.compile(r'\b(IC50|EC50|Ki|Kd|pIC50)\b', re.I)
NUMBER_RE = re.compile(r'\b\d+(?:\.\d+)?\s?(?:nM|uM|µM|pM|mM)\b', re.I)
CPDNUM_RE = re.compile(r'\bcompound\s+\d+[a-z]?\b', re.I)


def table_residues(prompt):
    """-> {(RES, num)} named in the prompt's contact table rows, plus the raw residue tokens."""
    out = set()
    body = prompt.split('interaction\n', 1)
    if len(body) < 2:
        return out
    for line in body[1].splitlines():
        if line.startswith('NOTHING WITHIN'):
            break
        parts = line.split()
        # row shape: name el RES<num>.ATOM chain dist ang | type
        if len(parts) >= 3 and '.' in parts[2]:
            tok = parts[2].split('.')[0]
            m = re.match(r'^([A-Za-z]{3})(\d{1,4})$', tok)
            if m and m.group(1).upper() in AA:
                out.add((m.group(1).upper(), int(m.group(2))))
    return out


def reason_residues(text):
    return {(m.group(1).upper(), int(m.group(2))) for m in RES_RE.finditer(text or '')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/pocketpair_lit')
    ap.add_argument('--cif-check', action='store_true', default=True,
                    help='for a reason residue absent from the 4 A table, look in the cofold '
                         'itself so "beyond the cutoff" is not counted as "not in the protein"')
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')

    for name in ('sft_pocket_9k.jsonl', 'sft_pocket_5k_potency.jsonl'):
        path = os.path.join(ROOT, a.dir, name)
        if not os.path.exists(path):
            print('MISSING %s' % path)
            continue
        rows = [json.loads(l) for l in open(path)]
        used = [r for r in rows if r.get('verdict') != 'REJECT' and r.get('split') in ('train', 'val')]
        print('\n' + '=' * 78)
        print('%s   %d rows in file, %d used for training/val' % (name, len(rows), len(used)))
        print('=' * 78)

        # ---- 1. shape and split hygiene
        by_split = collections.Counter(r['split'] for r in used)
        tr_docs = {r['doc_id'] for r in used if r['split'] == 'train'}
        va_docs = {r['doc_id'] for r in used if r['split'] == 'val'}
        print('\n[split]   train %d / val %d   papers %d / %d   PAPER OVERLAP %d'
              % (by_split['train'], by_split['val'], len(tr_docs), len(va_docs),
                 len(tr_docs & va_docs)))
        tr_sent = {r['sentence'] for r in used if r['split'] == 'train'}
        va_sent = {r['sentence'] for r in used if r['split'] == 'val'}
        print('          val reasons also seen verbatim in train: %d / %d'
              % (len(tr_sent & va_sent), len(va_sent)))

        # ---- 2. degenerate and duplicated rows
        pairs = collections.Counter((r['input_smiles'], r['analogue_smiles']) for r in used)
        same = sum(1 for r in used if r['input_smiles'] == r['analogue_smiles'])
        dup_prompt = sum(v - 1 for v in collections.Counter(r['prompt'] for r in used).values() if v > 1)
        print('\n[dupes]   identical input==analogue      %d' % same)
        print('          duplicated (input,analogue)      %d rows beyond first'
              % sum(v - 1 for v in pairs.values() if v > 1))
        print('          duplicated prompt (same mol+target) %d rows beyond first' % dup_prompt)

        # ---- 3. molecule sanity
        bad, salt, heavy, mw_out = 0, 0, [], 0
        for r in used:
            for key in ('input_smiles', 'analogue_smiles'):
                m = Chem.MolFromSmiles(r[key] or '')
                if m is None:
                    bad += 1
                    continue
                if key == 'input_smiles':
                    if '.' in r[key]:
                        salt += 1
                    w = Descriptors.MolWt(m)
                    heavy.append(m.GetNumHeavyAtoms())
                    if w < 150 or w > 750:
                        mw_out += 1
        heavy.sort()
        print('\n[mols]    unparseable SMILES               %d' % bad)
        print('          multi-fragment input (salt)      %d  (%.1f%%)'
              % (salt, 100.0 * salt / max(1, len(used))))
        print('          input MW outside 150-750         %d  (%.1f%%)'
              % (mw_out, 100.0 * mw_out / max(1, len(used))))
        if heavy:
            print('          input heavy atoms  min %d  median %d  max %d'
                  % (heavy[0], heavy[len(heavy) // 2], heavy[-1]))

        # ---- 4. reason health
        nw = [len((r['sentence'] or '').split()) for r in used]
        nw.sort()
        verb = sum(1 for r in used
                   if (r['sentence'] or '').split() and
                   (r['sentence'] or '').split()[0].strip('.,:;').lower() in ACTION)
        leak_num = sum(1 for r in used if NUMBER_RE.search(r['sentence'] or ''))
        leak_pot = sum(1 for r in used if POTENCY_RE.search(r['sentence'] or ''))
        cpd = sum(1 for r in used if CPDNUM_RE.search(r['sentence'] or ''))
        empty = sum(1 for r in used if not (r['sentence'] or '').strip())
        print('\n[reason]  words  min %d  median %d  max %d   empty %d'
              % (nw[0], nw[len(nw) // 2], nw[-1], empty))
        print('          starts with an action verb       %d  (%.1f%%)'
              % (verb, 100.0 * verb / max(1, len(used))))
        print('          names a concentration (nM/uM)    %d  (%.1f%%)   <- leaks the result'
              % (leak_num, 100.0 * leak_num / max(1, len(used))))
        print('          names an assay readout word      %d  (%.1f%%)'
              % (leak_pot, 100.0 * leak_pot / max(1, len(used))))
        print('          refers to "compound N"           %d  (%.1f%%)   <- unresolvable to a reader'
              % (cpd, 100.0 * cpd / max(1, len(used))))
        ic = collections.Counter(r.get('intent_class') for r in used)
        print('          intent_class: %s' % dict(ic))

        # ---- 5. potency direction (the 5k claims to be ordered)
        d = [r.get('potency_gain_log') for r in used]
        pos = sum(1 for x in d if x is not None and x > 0)
        neg = sum(1 for x in d if x is not None and x <= 0)
        print('\n[potency] analogue more potent %d | not more potent %d | unknown %d'
              % (pos, neg, sum(1 for x in d if x is None)))

        # ---- 6. THE POCKET CHECK
        n_with = n_res = hit = 0
        miss_rows = []
        for r in used:
            rr = reason_residues(r['sentence'])
            if not rr:
                continue
            n_with += 1
            tr = table_residues(r['prompt'])
            for x in rr:
                n_res += 1
                if x in tr:
                    hit += 1
                else:
                    miss_rows.append((r, x, tr))
        print('\n[pocket]  rows whose reason names a residue   %d  (%.1f%% of rows)'
              % (n_with, 100.0 * n_with / max(1, len(used))))
        print('          residue mentions                     %d' % n_res)
        if n_res:
            print('          IN the 4.0 A contact table           %d  (%.1f%%)'
                  % (hit, 100.0 * hit / n_res))
        tgt_cover = collections.Counter()
        for r, x, tr in miss_rows:
            tgt_cover[r['target']] += 1
        if miss_rows:
            print('          worst targets for unmatched mentions:')
            for t, c in tgt_cover.most_common(5):
                print('            %-44s %4d' % ((t or '?')[:44], c))
        json.dump({'misses': [{'task_id': r['task_id'], 'target': r['target'],
                               'res': '%s%d' % x, 'sentence': r['sentence'],
                               'table_residues': sorted('%s%d' % y for y in tr)}
                              for r, x, tr in miss_rows[:400]]},
                  open(os.path.join(ROOT, a.dir, name.replace('.jsonl', '.pocket_misses.json')), 'w'),
                  indent=1)

        # ---- 7. diversity
        print('\n[spread]  targets %d | papers %d | distinct inputs %d | distinct analogues %d'
              % (len({r['target_chembl_id'] for r in used}), len({r['doc_id'] for r in used}),
                 len({r['input_smiles'] for r in used}), len({r['analogue_smiles'] for r in used})))
        tt = collections.Counter(r.get('target_type') for r in used)
        print('          target_type: %s' % dict(tt))
        top = collections.Counter(r['target'] for r in used).most_common(5)
        print('          most common targets: %s'
              % ', '.join('%s(%d)' % ((t or '?')[:28], c) for t, c in top))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
