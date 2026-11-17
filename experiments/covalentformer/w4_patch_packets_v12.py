#!/usr/bin/env python
"""Bring an already-built w4 package up to the v12 contract WITHOUT re-selecting any pairs.

    python experiments/covalentformer/w4_patch_packets_v12.py \
        --pkg ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent

WHY A PATCH AND NOT A REBUILD. Everything v12 changes is presentation: fields dropped, fields added,
a per-task word budget. None of it changes WHICH pairs are in the batch, and the one parameter that
would -- the per-site cap -- was re-measured against an uncapped pool and left at 2. A rebuild would
re-run MCS on 10,000 pairs for an identical selection, and would also re-draw the double-labelling
assignment, invalidating ASSIGNMENTS.tsv and the worked example for no gain.

WHAT IT CHANGES, and why each one.

  packet.target_name           ADDED. The model's own prompt opens `TARGET: <name>`
                               (build_w3_pocket_prompts.py), so target identity is a model input.
                               Shipping only the ChEMBL ID left the labeller reasoning from strictly
                               less than the model will have.
  packet.closest_contact_A     REMOVED. Measured identical to min(dist_A) over the table in 1,172 of
                               1,172 packets. A derived field in a hand-labelling spec is a
                               liability: the day it disagrees with the table the labeller must pick
                               one, and rule 1b only accepts table values.
  task.tanimoto                REMOVED. Both SMILES are in front of the labeller, so a similarity
                               scalar tells a chemist nothing they cannot see, and it is the number
                               most likely to be misread as a measure of how big the edit is.
  task.n_edit_sites            ADDED. Connected components of the touched input atoms, walked
                               through the INPUT's bonds. Two atoms in one ring substituent are one
                               site; a methyl at one end and a fluorine at the other are two.
  task.word_budget             ADDED, and it is per task for a measured reason. 53.7% of tasks touch
                               one site, 33.2% two, 9.4% three, 2.3% four or more. Rule 10 requires
                               every change to be NAMED before any of it is reasoned about, so one
                               flat cap would force a four-site edit to choose between obeying rule
                               10 and obeying the cap. 70 words buys an anchor, the change and the
                               trade; each further site adds one more change to disclose, not
                               another argument, hence +20 and not +70. The base is 80, not the 70
                               first tried: writing the twelve worked labels at the new length put
                               the single-site ones at 66-81 words, so 70 was refusing honest
                               answers by a handful of words -- and refusing the no-pocket-basis
                               ones hardest, which are exactly the answers we must not discourage.

`delta_clogp`, `delta_heavy_atoms` and `delta_lipe` STAY. The non-pocket answer is a real answer and
these are what make it defensible: ClogP and heavy count together explain 0.6% of the variance in
gain size over 12,000 within-assay pairs, so they are in the packet precisely so a labeller can say
the gain is NOT this.

Idempotent: safe to re-run. Atom names in a packet are element+index in the input SMILES' atom order,
which is the same convention the builder verified per packet, so they can be mapped back to the
molecule here without re-deriving anything.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

WORD_MIN = 40
WORD_BASE = 80
WORD_PER_EXTRA_SITE = 20
WORD_CEILING = 130


def edit_sites(mol, atom_names):
    """Connected components, through the input's bonds, of the atoms this edit touches."""
    from rdkit import Chem  # noqa: F401  (imported for the caller's benefit / clarity)
    counts = collections.Counter()
    index = {}
    for at in mol.GetAtoms():
        el = at.GetSymbol()
        counts[el] += 1
        index['%s%d' % (el, counts[el])] = at.GetIdx()
    idx = [index[n] for n in atom_names if n in index]
    if len(idx) != len(atom_names):
        return None            # a name we cannot place: say nothing rather than guess
    target = set(idx)
    seen, n = set(), 0
    for i in idx:
        if i in seen:
            continue
        n += 1
        stack = [i]
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            for nb in mol.GetAtomWithIdx(j).GetNeighbors():
                k = nb.GetIdx()
                if k in target and k not in seen:
                    stack.append(k)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--chembl-db', default=os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db'))
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    names = {}
    if os.path.exists(a.chembl_db):
        con = sqlite3.connect(a.chembl_db)
        for cid, nm in con.execute('SELECT chembl_id, pref_name FROM target_dictionary'):
            if nm:
                names[cid] = nm
        con.close()
    print('target names available: %d' % len(names))

    pkg = os.path.expanduser(a.pkg)
    files = sorted(glob.glob(os.path.join(pkg, 'packets', '*.json')))
    if not files:
        print('no packets under %s' % pkg)
        return 1

    tally = collections.Counter()
    hist = collections.Counter()
    budget = collections.Counter()
    for f in files:
        p = json.load(open(f))
        tally['packets'] += 1

        if 'closest_contact_A' in p:
            p.pop('closest_contact_A')
            tally['dropped closest_contact_A'] += 1
        nm = names.get(p.get('target_chembl_id'))
        if nm and p.get('target_name') != nm:
            tally['added target_name'] += 1
        # insert target_name right after the id so the file reads in a sensible order
        out = {}
        for k, v in p.items():
            out[k] = v
            if k == 'target_chembl_id':
                out['target_name'] = nm
        p = out
        if nm is None:
            tally['target_name unavailable'] += 1

        mol = Chem.MolFromSmiles(p['input_smiles'])
        for t in p['tasks']:
            tally['tasks'] += 1
            if 'tanimoto' in t:
                t.pop('tanimoto')
                tally['dropped tanimoto'] += 1
            atoms = [x['atom'] for x in ((t.get('site_of_change') or {}).get('atoms') or [])]
            n = edit_sites(mol, atoms) if (mol is not None and atoms) else (0 if mol is not None else None)
            if n is None:
                # Cannot place the atoms, so cannot justify a larger budget than the base one.
                t['n_edit_sites'] = None
                wmax = WORD_BASE
                tally['edit sites unresolved'] += 1
            else:
                t['n_edit_sites'] = n
                wmax = min(WORD_BASE + WORD_PER_EXTRA_SITE * max(n - 1, 0), WORD_CEILING)
            t['word_budget'] = {'min': WORD_MIN, 'max': wmax}
            hist[n] += 1
            budget[wmax] += 1

        with open(f, 'w') as fh:
            json.dump(p, fh, indent=1)

    print()
    for k in sorted(tally):
        print('  %-28s %d' % (k, tally[k]))
    print('\nEDIT SITES per task')
    for k in sorted(hist, key=lambda x: (x is None, x)):
        print('  %-4s %6d  %5.1f%%' % (k, hist[k], 100.0 * hist[k] / max(tally['tasks'], 1)))
    print('\nWORD BUDGET (max) per task')
    for k in sorted(budget):
        print('  40-%-4d %6d  %5.1f%%' % (k, budget[k], 100.0 * budget[k] / max(tally['tasks'], 1)))
    mean = sum(k * v for k, v in budget.items()) / max(tally['tasks'], 1)
    print('  mean ceiling %.1f words' % mean)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
