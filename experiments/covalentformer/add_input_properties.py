#!/usr/bin/env python
"""Add the INPUT molecule's computed profile to an existing corpus's prompt. Input side only.

WHY THIS EXPERIMENT EXISTS. The split eval loss says the rationale costs 2.25 nats/token against
the SMILES line's 0.18, and both bottom at the same evaluation -- so the prose is ~12x harder per
token and the difficulty is not an artefact of when we stop. Classifying the 9,269 literature
rationales shows why: 47.1% rest on evidence the prompt does not contain -- cell and in vivo data
(18.8%), solubility and lipophilicity (13.6%), selectivity against another target (10.5%),
metabolism and clearance (6.8%), permeability and PK (5.8%). A contact table cannot imply "we
lowered logP to cut microsomal clearance".

This adds the part of that evidence which is computable from the INPUT ALONE: clogP, TPSA, MW,
heavy atoms, HBD/HBA, rotatable bonds, aromatic rings, fraction Csp3. It makes the physicochemical
family of rationales DIRECTIONALLY inferable -- a model can learn that a greasy, high-clogP input
invites a polarity-reducing edit -- without seeing anything about the analogue.

WHAT IS DELIBERATELY NOT ADDED. Nothing computed from `analogue_smiles`, and no potency. Those
are the label side: a delta clogP or a measured gain would let the model read the answer off the
prompt, and the corpus would stop measuring design reasoning. The invariant is that every number
in the prompt is derivable from the input molecule and its pocket.

COMPARABILITY. Only the prompt string changes: rows, splits, order, pair ids, completions and the
excluded rows are carried through untouched, so a run on this corpus differs from the baseline in
exactly one respect.

    python experiments/covalentformer/add_input_properties.py \
        --in <corpus>/sft_pocket.jsonl --out <corpus_P4>/sft_pocket.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

ANCHOR = '\nMEASURED POCKET CONTACTS'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')

    cache = {}

    def profile(smi):
        if smi in cache:
            return cache[smi]
        m = Chem.MolFromSmiles(smi or '')
        if m is None:
            cache[smi] = None
            return None
        txt = ('COMPUTED PROPERTIES of the input ligand (from its structure alone; nothing here '
               'describes the analogue):\n'
               'clogP %.2f | TPSA %.0f A^2 | MW %.0f | heavy atoms %d | HBD %d | HBA %d | '
               'rotatable bonds %d | aromatic rings %d | fraction Csp3 %.2f\n'
               % (Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m), Descriptors.MolWt(m),
                  m.GetNumHeavyAtoms(), Descriptors.NumHDonors(m), Descriptors.NumHAcceptors(m),
                  Descriptors.NumRotatableBonds(m), rdMolDescriptors.CalcNumAromaticRings(m),
                  rdMolDescriptors.CalcFractionCSP3(m)))
        cache[smi] = txt
        return txt

    n = added = skipped = 0
    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as out:
        for line in open(os.path.expanduser(a.src)):
            r = json.loads(line)
            n += 1
            p = r.get('prompt') or ''
            txt = profile(r.get('input_smiles'))
            i = p.find(ANCHOR)
            if txt and i != -1:
                # the properties go BEFORE the contact table, so the pocket stays the last thing
                # read before the response -- the ordering the earlier arms were trained with.
                r['prompt'] = p[:i] + '\n' + txt + p[i:]
                r['pocket_repr'] = (r.get('pocket_repr') or '') + '+inputprops'
                added += 1
            else:
                skipped += 1
            out.write(json.dumps(r) + '\n')
    print('rows %d | properties added %d | unchanged %d' % (n, added, skipped))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
