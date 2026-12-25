#!/usr/bin/env python
"""Alternative structural bridges to the plain MCS sentence, so the supervisor can be compared.

WHY REPLACE THE MCS SENTENCE. It works -- M1-v2 reached rationale 2.202 / SMILES 0.1387 against an
untreated 0.1837 -- but it has a ceiling it cannot pass. "*C(C)C is replaced by *C1CCCC1 at an
aliphatic N of the shared core" states WHAT changed and can never state WHY, and the arm trained on
it let residue naming collapse to 6.1% of generations: the structural step displaced the pocket
argument instead of joining it. The hindsight-distillation literature also names our earlier
copy-through defect -- a privileged teacher writing the answer into its own reasoning -- and
reports that once that contamination is filtered, the remaining gain is small. So the bridge's
CONTENT, not its presence, is what to iterate on.

THE STYLES

  mcs        the current sentence, for reference.

  grounded   the same transformation plus what the changed atom actually touches, read out of the
             prompt's own contact table: "...at C7, which faces GLN363.OE1 at 3.28 A (polar/apolar
             packing)". This injects pocket grounding DETERMINISTICALLY, with no sampling and no
             second model, and it is aimed squarely at the 6.1% collapse.

             THE GUARD THAT MAKES IT HONEST. The table's atom labels come from the COFOLD's atom
             order (build_w3_pocket_prompts.py:120 counts elements as the CIF presents them), not
             from RDKit's. Measured over 400 pairs they agree for only 80.2%, and where they
             disagree the element COUNTS differ too -- the cofolded ligand is not always the same
             heavy-atom set as the SMILES. A citation built on a mismatched row would name the
             wrong residue, silently, on one pair in five. So the grounded clause is emitted ONLY
             when the prompt's element sequence matches RDKit's exactly; otherwise the row falls
             back to the plain sentence and says nothing about the pocket.

  smirks     the transformation as a reaction string, "[*:1]OC >> [*:1]C(F)(F)F", with no prose.
             Compact and unambiguous: it tests whether the molecule objective needs a SENTENCE at
             all or merely a precise statement of the edit. If smirks matches grounded on SMILES
             loss but loses on the rationale segment, the bridge's value is specification, not
             reasoning -- which is worth knowing before building a teacher pipeline.

    python experiments/covalentformer/bridge_variants.py --in <corpus> --out <corpus> \
        --style grounded
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

SMILES_MARK = '\nSMILES:'
MAX_FRAG_ATOMS = 6
MAX_FRAG_FRACTION = 0.25
ROW = re.compile(r'^([A-Z][a-z]?\d+)\s+([A-Z][a-z]?)\s+(\S+)\s+\S+\s+([\d.]+)\s+\S*\s*\|\s*(.*)$',
                 re.M)


def table(prompt):
    """-> list of (label, element, facing, dist, interaction) in the order the prompt prints."""
    return [(m.group(1), m.group(2), m.group(3), m.group(4), m.group(5).strip())
            for m in ROW.finditer(prompt or '')]


def work(args):
    smi_a, smi_b, prompt, style = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS
    RDLogger.DisableLog('rdApp.*')
    a, b = Chem.MolFromSmiles(smi_a or ''), Chem.MolFromSmiles(smi_b or '')
    if a is None or b is None:
        return ''
    try:
        m = rdFMCS.FindMCS([a, b], timeout=3, completeRingsOnly=True, ringMatchesRingOnly=True,
                           atomCompare=rdFMCS.AtomCompare.CompareElements,
                           bondCompare=rdFMCS.BondCompare.CompareOrder)
    except Exception:
        return ''
    if m.canceled or not m.smartsString:
        return ''
    core = Chem.MolFromSmarts(m.smartsString)
    if core is None:
        return ''

    def side(mol):
        if not mol.GetSubstructMatch(core):
            return None
        try:
            rest = Chem.ReplaceCore(mol, core, labelByIndex=False)
        except Exception:
            return None
        if rest is None:
            return []
        try:
            frags = Chem.GetMolFrags(rest, asMols=True, sanitizeFrags=True)
        except Exception:
            return None
        out = []
        for f in frags:
            heavy = sum(1 for at in f.GetAtoms() if at.GetAtomicNum() > 0)
            if heavy > MAX_FRAG_ATOMS or heavy > MAX_FRAG_FRACTION * mol.GetNumHeavyAtoms():
                return None
            out.append(re.sub(r'\[\d+\*\]', '*', Chem.MolToSmiles(f)))
        return out

    la, lb = side(a), side(b)
    if la is None or lb is None:
        return ''
    if len(la) == 1 and len(lb) == 1 and la[0] == lb[0]:
        return ''
    if not (len(la) <= 1 and len(lb) <= 1 and (la or lb)):
        return ''

    if style == 'smirks':
        lhs = la[0] if la else '[*:1]'
        rhs = lb[0] if lb else '[*:1]'
        return 'The change: %s >> %s.' % (lhs, rhs)

    # ---- where on the input the edit sits.
    # The anchor is found through the CORE's shared indexing, not by scanning the input: for an
    # ADDITION the changed atoms exist only in the analogue, so scanning the input finds nothing
    # and the clause came out empty on exactly the rows that are most common here. Position j in
    # the core maps to hit_a[j] in the input and hit_b[j] in the analogue, so a core atom that
    # gained a substituent in the analogue can still be named by its INPUT atom -- which is what
    # the contact table describes.
    hit_a = a.GetSubstructMatch(core)
    hit_b = b.GetSubstructMatch(core)
    sa, sb = set(hit_a), set(hit_b)
    anchor_idx, anchor_at = None, None
    for j, ib in enumerate(hit_b):
        if any(nb.GetIdx() not in sb for nb in b.GetAtomWithIdx(ib).GetNeighbors()):
            if j < len(hit_a):
                anchor_idx = hit_a[j]
                anchor_at = a.GetAtomWithIdx(anchor_idx)
            break
    if anchor_idx is None:
        for j, ia in enumerate(hit_a):
            if any(nb.GetIdx() not in sa for nb in a.GetAtomWithIdx(ia).GetNeighbors()):
                anchor_idx, anchor_at = ia, a.GetAtomWithIdx(ia)
                break
    where = ''
    if anchor_at is not None:
        where = ('an aromatic %s' % anchor_at.GetSymbol()) if anchor_at.GetIsAromatic() \
            else ('an aliphatic %s' % anchor_at.GetSymbol())

    contact = ''
    if style == 'grounded' and anchor_idx is not None:
        rows = table(prompt)
        rd = [at.GetSymbol().upper() for at in a.GetAtoms()]
        # THE GUARD: only cite a row when the prompt's atom order provably matches RDKit's.
        if rows and [e.upper() for _l, e, _f, _d, _i in rows] == rd:
            lab, _el, facing, dist, inter = rows[anchor_idx]
            contact = (', at %s, which faces %s at %s A (%s)'
                       % (lab, facing, dist, inter or 'contact'))

    at_txt = contact if contact else ((' at %s of the shared core' % where) if where else '')
    if la and lb:
        return 'The change: %s is replaced by %s%s.' % (la[0], lb[0], at_txt)
    if lb:
        return 'The change: %s is added%s.' % (lb[0], at_txt)
    return 'The change: %s is removed%s.' % (la[0], at_txt)


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--style', choices=['mcs', 'grounded', 'smirks'], required=True)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.expanduser(a.src))]
    todo = [i for i, r in enumerate(rows)
            if r.get('split') in ('train', 'val') and r.get('completion')
            and r.get('input_smiles') and r.get('analogue_smiles')]
    with Pool(a.jobs) as p:
        out = p.map(work, [(rows[i]['input_smiles'], rows[i]['analogue_smiles'],
                            rows[i].get('prompt'), a.style) for i in todo], chunksize=16)

    tally = collections.Counter()
    for i, s in zip(todo, out):
        if not s:
            continue
        r = rows[i]
        comp = r['completion']
        cut = comp.find(SMILES_MARK)
        if cut == -1:
            continue
        head = comp[:cut].rstrip()
        r['completion'] = head + ' ' + s + comp[cut:]
        r['bridge_char_start'] = len(head) + 1      # `sentence` is NOT touched: it is the mult key
        r['edit_sentence'] = s
        r['bridge_style'] = a.style
        tally['described'] += 1
        if ' which faces ' in s:
            tally['...with a verified pocket citation'] += 1

    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    print('style %s | trainable %d | described %d (%.1f%%)'
          % (a.style, len(todo), tally['described'], 100.0 * tally['described'] / max(1, len(todo))))
    if a.style == 'grounded':
        print('  of those, pocket citation emitted: %d (%.1f%% -- the rest failed the atom-order '
              'guard)' % (tally['...with a verified pocket citation'],
                          100.0 * tally['...with a verified pocket citation']
                          / max(1, tally['described'])))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
