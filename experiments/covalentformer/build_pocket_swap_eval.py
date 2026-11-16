#!/usr/bin/env python
"""Does the pocket in the prompt do any work? Re-ask the same questions with the wrong pocket.

THE QUESTION. Every PocketPair prompt carries a measured contact table, and the whole premise of
the corpus is that the model conditions its proposal on it. If the same model, given the same
target name and the same input ligand but ANOTHER protein's contacts, proposes the same molecule,
then the table is decoration and the arm is a SMILES-to-SMILES model with a long preamble. This is
the cheapest decisive test available: no training, one generation pass per mode.

TWO MODES, because the obvious swap has a tell.

  residues   (primary) keeps the atom column, the distances, the angles and the interaction text
             exactly as they are and rewrites only WHICH RESIDUE each ligand atom faces, drawing
             the replacements from a different target's table. The table stays perfectly
             consistent with the ligand -- same atoms, same geometry, same completeness line -- so
             a model that notices the change has noticed the residues, which is the claim.

  wholeblock replaces the entire contact block with another row's. Simpler, but the atom names in
             the table then do not match the input ligand's atoms, so a drop in quality could be
             the model reacting to an incoherent table rather than to the wrong pocket. Reported
             as a secondary.

The swap partner is always a DIFFERENT target, chosen deterministically from the seed so the
control is reproducible, and the TARGET line is left untouched -- the lie is in the evidence, not
in the question.

    python experiments/covalentformer/build_pocket_swap_eval.py --mode residues
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

HDR = 'MEASURED POCKET CONTACTS'
TABLE_HEAD = 'atom  el faces'
RESP = '### Response:'
# TYR33.OH -- residue name, residue number, then the atom within that residue
FACES = re.compile(r'^([A-Z]{3})(\d{1,4})(\.\S+)$')


def split_prompt(p):
    """-> (before, block, after) where `block` is the contact section including its header."""
    i = p.find(HDR)
    j = p.find(RESP)
    if i < 0 or j < 0 or j < i:
        return None
    return p[:i], p[i:j], p[j:]


def residue_tokens(block):
    """Every distinct RESxx in the `faces` column, in table order, with the atoms seen for it.

    The atom names matter: carrying the ORIGINAL residue's atom across the swap produces tokens
    like GLU562.OH, and glutamate has no OH. A reader -- or a model -- can spot that without
    knowing anything about the pocket, which would make the control measure impossible chemistry
    instead of the wrong pocket. So a donor residue is only ever written with its own atoms.
    """
    out, seen = [], {}
    for line in block.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        m = FACES.match(parts[2])
        if m:
            key = (m.group(1), m.group(2))
            if key not in seen:
                seen[key] = []
                out.append(key)
            if m.group(3) not in seen[key]:
                seen[key].append(m.group(3))
    return [(r, n, seen[(r, n)]) for r, n in out]


def remap_block(block, donors, rng):
    """Rewrite the faces column's residues using `donors`, keeping everything else byte-identical.

    The mapping is per-residue, not per-row: if three atoms all face TYR33 they must all still
    face the same (wrong) residue afterwards, or the table stops describing a protein.
    """
    mine = residue_tokens(block)
    if not mine or not donors:
        return None
    pick = list(donors)
    rng.shuffle(pick)
    while len(pick) < len(mine):           # a smaller donor pocket is reused rather than padded
        pick += list(donors)
    mapping = {(r, n): pick[k] for k, (r, n, _) in enumerate(mine)}

    out = []
    for line in block.splitlines(True):
        parts = line.split()
        if len(parts) >= 3:
            m = FACES.match(parts[2])
            if m and (m.group(1), m.group(2)) in mapping:
                dr, dn, datoms = mapping[(m.group(1), m.group(2))]
                old = parts[2]
                # the donor residue written with one of ITS OWN atoms, chosen by position so that
                # the same source atom always maps to the same donor atom within a table
                # (sum of character codes, not hash() -- str hashing is salted per process and the
                # control has to be byte-identical on every rebuild)
                suffix = datoms[sum(map(ord, m.group(3))) % len(datoms)]
                # replace on the exact column token, padded back to the same width so the table
                # keeps its alignment -- a ragged table is a second change we did not intend
                tok = '%s%s%s' % (dr, dn, suffix)
                line = line.replace(old, tok, 1)
                if len(tok) < len(old):
                    line = line.replace(tok, tok + ' ' * (len(old) - len(tok)), 1)
        out.append(line)
    return ''.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='data/pocketpair_lit/lit_common_eval.jsonl')
    ap.add_argument('--out', default='data/pocketpair_lit/lit_common_eval_swap.jsonl')
    ap.add_argument('--mode', choices=('residues', 'wholeblock'), default='residues')
    ap.add_argument('--seed', type=int, default=20261116)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(ROOT, a.eval))]
    rng = random.Random(a.seed)
    parts = {r['eval_id']: split_prompt(r['prompt']) for r in rows}
    bad = [k for k, v in parts.items() if v is None]
    if bad:
        print('WARNING: %d prompts have no contact block and are passed through unchanged' % len(bad))

    by_target = {}
    for r in rows:
        v = parts[r['eval_id']]
        if v:
            by_target.setdefault(r['target_chembl_id'], []).append(v[1])

    out, swapped, nodonor = [], 0, 0
    for r in rows:
        v = parts[r['eval_id']]
        rec = dict(r)
        rec['swap_mode'] = a.mode
        others = [t for t in by_target if t != r['target_chembl_id']]
        if v and others:
            donor_t = others[rng.randrange(len(others))]
            donor_block = by_target[donor_t][rng.randrange(len(by_target[donor_t]))]
            if a.mode == 'wholeblock':
                new = donor_block
            else:
                new = remap_block(v[1], residue_tokens(donor_block), rng)
            if new:
                rec['prompt'] = v[0] + new + v[2]
                rec['swap_donor_target'] = donor_t
                swapped += 1
            else:
                nodonor += 1
        else:
            nodonor += 1
        out.append(rec)

    path = os.path.join(ROOT, a.out)
    with open(path, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    print('mode %s: %d of %d prompts carry a foreign pocket (%d left unchanged) -> %s'
          % (a.mode, swapped, len(out), nodonor, path))

    # a swap that changed nothing would be an invisible no-op, so prove one row moved
    for r, o in zip(rows, out):
        if r['prompt'] != o['prompt']:
            da = [l for l in r['prompt'].splitlines() if l.startswith(('atom  el', 'C', 'N', 'O'))]
            db = [l for l in o['prompt'].splitlines() if l.startswith(('atom  el', 'C', 'N', 'O'))]
            print('\nexample %s (donor %s)' % (r['eval_id'], o.get('swap_donor_target')))
            for x, y in list(zip(da, db))[:4]:
                print('  was: %s\n  now: %s' % (x, y))
            break
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
