#!/usr/bin/env python
"""Put the computed structural change between the author's intent and the SMILES line.

WHY. The machine-label arm and the literature arms are not the same task, and the losses said so
only once the segments were split. The edits themselves are equally hard -- TC(input, analogue)
0.714 machine vs 0.721 literature, |dHeavy| 2.27 vs 2.50 -- yet the machine arm's SMILES loss is
0.045 against the literature's 0.184. The difference is the target prose: a machine rationale runs
79.2 words and SAYS WHAT IT IS ABOUT TO DO ("add a methyl at the 5-position to fill the shelf
against Leu146"), so by the time the model reaches "SMILES:" most of the answer is already
written. A literature rationale runs 24.7 words and states the author's INTENT ("improve
selectivity over PI3Kbeta"), which never names the structural change. The literature target is
missing the middle step, and the model has to jump from intent to a specific molecule.

WHAT THIS ADDS. The middle step, computed from the pair rather than invented: the maximum common
substructure of input and analogue, and the substituents that differ either side of it, rendered
as one sentence. The author's intent is left exactly as written and stays first, because it is the
part we actually want the model to learn to produce; the computed sentence follows it.

THIS IS TARGET SIDE, NOT PROMPT SIDE. The sentence describes the analogue, so it may only appear
in the completion -- which is the one place it cannot leak, because predicting it IS the task. It
goes nowhere near the prompt. A reader checking for leakage should confirm that `prompt` is
untouched here, and it is.

WHAT A FAILED DESCRIPTION DOES. If the MCS times out or the difference does not reduce to a clean
substituent swap, the row is written through UNCHANGED rather than carrying a vague sentence. A
hedge like "the molecule is modified" would be noise in every row that got one, and the arm would
measure the hedge instead of the idea.

    python experiments/covalentformer/add_edit_sentence.py \
        --in <corpus>/sft_pocket.jsonl --out <corpus_cot>/sft_pocket.jsonl --jobs 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
from multiprocessing import Pool

SMILES_MARK = '\nSMILES:'

# a leftover bigger than this is copy-through, not a description (see describe's docstring)
MAX_FRAG_ATOMS = 6
MAX_FRAG_FRACTION = 0.25


def describe(args):
    """-> one sentence naming the change WITH its attachment point, or '' if it is not clean.

    THREE THINGS THIS HAS TO GET RIGHT, each of which the first version got wrong.

    1. AN ATTACHMENT POINT. "C is added" names atoms and nothing else. A drug-like input has five
       to fifteen substitutable positions, so a sentence without a position leaves the analogue
       under-determined by about that factor, and an N-methyl reads identically to a C-methyl. The
       machine corpus we are trying to match says "add a methyl at the 5-position", and that
       position is most of why its SMILES loss is 0.045. Fragments are therefore rendered through
       ReplaceCore, which keeps a labelled attachment atom, and the sentence names the element and
       ring membership of the atom the group hangs from.

    2. A SIZE CAP. completeRingsOnly abandons a whole ring system when anything in it differs, so
       the "leftover" could be most of the molecule: measured over 6,504 descriptions, 35.7% ran
       past 20 characters, 9.2% past 40, and 2.0% reproduced more than half the analogue's heavy
       atoms -- the worst a 90% peptide printed twenty tokens before the SMILES line it is meant
       to predict. That is a copy-through channel: eval_smiles_loss would fall partly because the
       answer is sitting in the context, and the gain could not be separated out afterwards. Any
       leftover above MAX_FRAG_ATOMS heavy atoms, or above MAX_FRAG_FRACTION of the analogue, is
       refused.

    3. ONE CONVENTION. Cutting atoms out of a molecule leaves an open valence. RDKit fills it with
       implicit H on a plain atom but not on a bracket atom, so the old renderer emitted a methyl
       as `C` (methane) and an acetyl as `CC=O` (acetaldehyde) while leaving `O=[N+][O-]` valence
       deficient -- three conventions, with nothing to tell the model which one it was reading.
       ReplaceCore marks the cut explicitly with a dummy atom, so every fragment is rendered the
       same way.
    """
    smi_a, smi_b = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS
    RDLogger.DisableLog('rdApp.*')
    a, b = Chem.MolFromSmiles(smi_a or ''), Chem.MolFromSmiles(smi_b or '')
    if a is None or b is None:
        return ''
    try:
        m = rdFMCS.FindMCS([a, b], timeout=3, completeRingsOnly=True,
                           ringMatchesRingOnly=True,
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
        """-> (list of fragment SMILES with a labelled attachment, anchor description)."""
        if not mol.GetSubstructMatch(core):
            return None, ''
        try:
            rest = Chem.ReplaceCore(mol, core, labelByIndex=False)
        except Exception:
            return None, ''
        if rest is None:
            return [], ''
        try:
            frags = Chem.GetMolFrags(rest, asMols=True, sanitizeFrags=True)
        except Exception:
            return None, ''
        out = []
        for f in frags:
            heavy = sum(1 for at in f.GetAtoms() if at.GetAtomicNum() > 0)
            if heavy > MAX_FRAG_ATOMS or heavy > MAX_FRAG_FRACTION * mol.GetNumHeavyAtoms():
                return None, ''      # a fragment this big would be copying, not describing
            # The dummy's isotope label is the core atom's INDEX, which is arbitrary: two
            # chemically identical fragments came out as "*N is replaced by [3*]N" purely because
            # the core was numbered differently either side. Strip it, so the comparison and the
            # sentence both see chemistry only.
            out.append(re.sub(r'\[\d+\*\]', '*', Chem.MolToSmiles(f)))
        return out, anchor(mol)

    def anchor(mol):
        """Where the core was cut: the element and ring membership of the attachment neighbour."""
        hit = mol.GetSubstructMatch(core)
        if not hit:
            return ''
        hs = set(hit)
        for i in hit:
            at = mol.GetAtomWithIdx(i)
            for nb in at.GetNeighbors():
                if nb.GetIdx() not in hs:
                    return ('an aromatic %s' % at.GetSymbol()) if at.GetIsAromatic() \
                        else ('an aliphatic %s' % at.GetSymbol())
        return ''

    la, anc_a = side(a)
    lb, anc_b = side(b)
    if la is None or lb is None:
        return ''
    where = anc_b or anc_a
    at = (' at %s of the shared core' % where) if where else ''
    if len(la) == 1 and len(lb) == 1:
        if la[0] == lb[0]:
            return ''
        return 'The change: %s is replaced by %s%s.' % (la[0], lb[0], at)
    if not la and len(lb) == 1:
        return 'The change: %s is added%s.' % (lb[0], at)
    if len(la) == 1 and not lb:
        return 'The change: %s is removed%s.' % (la[0], at)
    return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.expanduser(a.src))]
    todo = [i for i, r in enumerate(rows)
            if r.get('split') in ('train', 'val') and r.get('completion')
            and r.get('input_smiles') and r.get('analogue_smiles')]
    with Pool(a.jobs) as p:
        sents = p.map(describe, [(rows[i]['input_smiles'], rows[i]['analogue_smiles'])
                                 for i in todo], chunksize=16)

    added = 0
    for i, s in zip(todo, sents):
        if not s:
            continue
        r = rows[i]
        comp = r['completion']
        cut = comp.find(SMILES_MARK)
        if cut == -1:
            continue
        # intent first, computed change second, SMILES last -- the author's words keep the position
        # we want the model to learn to fill.
        head = comp[:cut].rstrip()
        r['completion'] = head + ' ' + s + comp[cut:]
        # Where the computed bridge begins, in characters. train_sft.py turns this into its own
        # segment: the bridge is unique per row, so leaving it inside the rationale segment would
        # let --reason-weight inv_k scale it by 1/k -- down-weighting the one thing this arm
        # exists to teach, hardest in the biggest series, which is where the SAR is densest.
        r['bridge_char_start'] = len(head) + 1
        # `sentence` IS NOT TOUCHED. train_sft.py keys its multiplicity table on that exact string
        # (line 239), so appending here would split one author rationale into as many keys as it
        # has described analogues -- measured at mean k 1.32 against the baseline's 2.00, which
        # half-disables --reason-weight inv_k and makes this a two-variable arm. The computed
        # sentence lives in the completion, which is what the model is trained on, and in
        # `edit_sentence` for provenance.
        r['edit_sentence'] = s
        added += 1

    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    print('rows %d | describable pairs %d of %d trainable (%.1f%%)'
          % (len(rows), added, len(todo), 100.0 * added / max(1, len(todo))))
    print('prompts untouched: the computed sentence is target side only')
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
