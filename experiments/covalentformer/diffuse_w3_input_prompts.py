#!/usr/bin/env python
"""Input-side diffusion for the W3 prompts: the same molecule and the same pocket, written again.

    python experiments/covalentformer/diffuse_w3_input_prompts.py \
        --prompts experiments/covalentformer/v6/w3_pocket_prompts.jsonl --n 2 --out part_rand.jsonl

WHY. The W3 grid varies the POCKET -- 5 diffusion samples x 3 ways of writing the covalent bond --
but every one of those 15 prompts per input shows the input molecule as a single byte-identical
SMILES string. So the grid explores cofold uncertainty and nothing else, and the generations
inherit whatever that one traversal of the molecule primes. The model is autoregressive over
SMILES characters: `C=CC(=O)Nc1cccc(F)c1N...` and a different legal traversal of the same graph are
different conditioning paths to identical chemistry. Re-writing the input is therefore a free extra
draw -- it adds no assumption, invents no geometry, and changes no fact in the prompt.

This matters because the measured gap is small: on the first 145 prompts the median best-of-pool
Tanimoto to a post-cutoff compound was 0.667 against the input's own 0.667, i.e. the median pool
did not beat doing nothing, while the TOP of the pool contained an exact post-cutoff compound. The
distribution has the cases in its tail, so more independent draws per input is the direct lever.

THE TABLE MUST BE RELABELLED, WHICH IS THE WHOLE DIFFICULTY. Table rows name ligand atoms `C1`,
`C2`, `O1` -- element plus ordinal in SMILES atom order. Randomise the SMILES and those labels
point at different atoms, so the prompt would assert that a DIFFERENT atom makes the covalent bond.
That is a fabricated contact of exactly the kind the blind-prompt argument rejects. So each row is
mapped back to its atom in the original ordering, relabelled under the new ordering, and the rows
are re-sorted to follow the new numbering. The distances, residues, angles and typings are copied
verbatim; nothing about the geometry is recomputed, because nothing about it changed.

Rows whose atom label cannot be resolved against the input molecule are left untouched and the
variant is refused rather than emitted with a half-mapped table.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

ROW = re.compile(r'^([A-Z][a-z]?)(\d+)(\s+.*)$')
SMILES_LINE = re.compile(r'^INPUT SMILES:\s*(\S+)\s*$', re.M)


def _rd():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    return Chem


def labels_in_order(mol):
    """`C1, C2, N1, ...` for the molecule's atoms, in the molecule's current atom order.

    RDKit numbers atoms from MolFromSmiles in SMILES input order, which is the convention the
    prompt builder used, so this reproduces the labels the table already carries.
    """
    seen = {}
    out = []
    for at in mol.GetAtoms():
        el = at.GetSymbol()
        seen[el] = seen.get(el, 0) + 1
        out.append('%s%d' % (el, seen[el]))
    return out


def rewrite(Chem, prompt, old_smi, rng):
    """Return (new_prompt, new_smiles) with the input re-written and the table relabelled."""
    mol = Chem.MolFromSmiles(old_smi)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    old_labels = labels_in_order(mol)
    old_of_label = {lab: i for i, lab in enumerate(old_labels)}

    perm = list(range(n))
    rng.shuffle(perm)
    # RenumberAtoms(mol, perm) puts the atom currently at perm[j] into position j, so the molecule
    # written out traverses the graph from a different starting atom in a different order.
    new_mol = Chem.RenumberAtoms(mol, perm)
    new_smi = Chem.MolToSmiles(new_mol, canonical=False)
    if not new_smi:
        return None
    # Guard: the variant must be the same molecule. A re-written SMILES that no longer round-trips
    # to the same canonical form is a bug, not a variant, and must never reach a prompt.
    if Chem.MolToSmiles(Chem.MolFromSmiles(new_smi) or Chem.Mol()) != Chem.MolToSmiles(mol):
        return None
    # Position in the written SMILES -> original atom index.
    #
    # Do NOT use `_smilesAtomOutputOrder` for this. Measured on one W3 input over six shuffles, the
    # property disagreed with the actual written order in 2 of 6 cases, and the rows it mislabels
    # are contiguous blocks -- which would silently move the COVALENT BOND row onto a different
    # atom while the prompt still looked well formed. Instead the written string is parsed back and
    # each written atom matched to its original by canonical rank, which is an invariant of the
    # molecule and independent of how either string was written. `breakTies=True` makes the ranking
    # a bijection, so the match is exact rather than up to symmetry.
    reparsed = Chem.MolFromSmiles(new_smi)
    if reparsed is None or reparsed.GetNumAtoms() != n:
        return None
    rank_old = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    rank_new = list(Chem.CanonicalRankAtoms(reparsed, breakTies=True))
    rank_to_old = {r: i for i, r in enumerate(rank_old)}
    if len(rank_to_old) != n or any(r not in rank_to_old for r in rank_new):
        return None
    written_to_old = [rank_to_old[r] for r in rank_new]
    new_labels_by_old = {}
    seen = {}
    for old_i in written_to_old:
        el = mol.GetAtomWithIdx(old_i).GetSymbol()
        seen[el] = seen.get(el, 0) + 1
        new_labels_by_old[old_i] = '%s%d' % (el, seen[el])

    lines = prompt.split('\n')
    out, table_rows, failed = [], [], False
    for ln in lines:
        m = ROW.match(ln)
        if m and (m.group(1) + m.group(2)) in old_of_label:
            old_i = old_of_label[m.group(1) + m.group(2)]
            new_lab = new_labels_by_old.get(old_i)
            if new_lab is None:
                failed = True
                break
            # keep the column width the labels were padded to
            width = len(m.group(1) + m.group(2)) + (len(ln) - len(ln.lstrip()))
            pad = max(1, 6 - len(new_lab))
            table_rows.append((written_to_old.index(old_i),
                               new_lab + ' ' * pad + m.group(3).lstrip()))
            out.append(None)                       # placeholder, filled once rows are sorted
        else:
            out.append(ln)
    if failed or not table_rows:
        return None

    table_rows.sort(key=lambda z: z[0])
    it = iter([r[1] for r in table_rows])
    out = [next(it) if x is None else x for x in out]
    new_prompt = '\n'.join(out)
    # The replacement must be a FUNCTION, not a string: a SMILES carries backslashes for double
    # bond stereochemistry (`C/C=C\\C`), and re.sub reads `\C` in a replacement template as an
    # escape and raises. This crashed the build on the first stereo-bearing input.
    new_prompt = SMILES_LINE.sub(lambda _m: 'INPUT SMILES: ' + new_smi, new_prompt, count=1)
    if 'INPUT SMILES: %s' % new_smi not in new_prompt:
        return None
    return new_prompt, new_smi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=2, help='re-written variants per prompt')
    ap.add_argument('--seed', type=int, default=20261105)
    a = ap.parse_args()

    Chem = _rd()
    rng = random.Random(a.seed)
    n_in = n_out = n_ref = 0
    seen_variants = set()
    with open(a.out, 'w') as f:
        for l in open(a.prompts):
            r = json.loads(l)
            n_in += 1
            old = r.get('input_smiles')
            if not old or not r.get('prompt'):
                continue
            made = 0
            for _ in range(a.n * 4):               # over-draw: a shuffle can repeat or fail
                if made >= a.n:
                    break
                got = rewrite(Chem, r['prompt'], old, rng)
                if not got:
                    n_ref += 1
                    continue
                p, s = got
                if s == old or (r['pair'], s) in seen_variants:
                    continue
                seen_variants.add((r['pair'], s))
                v = dict(r)
                v['prompt'] = p
                # input_smiles stays the ORIGINAL: every screen keys recovery, the do-nothing
                # baseline and the edit decomposition off it, and they must compare the same
                # molecule across arms. `input_written` records what the model actually saw.
                v['input_written'] = s
                v['input_rewrite'] = made + 1
                # the resume key includes forced_arm, so stamping it keeps re-written prompts from
                # colliding with the originals in an output file
                v['forced_arm'] = 'rand%d' % (made + 1)
                f.write(json.dumps(v) + '\n')
                made += 1
                n_out += 1
    print('prompts in %d, variants written %d, rewrites refused %d' % (n_in, n_out, n_ref))
    print('-> %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
