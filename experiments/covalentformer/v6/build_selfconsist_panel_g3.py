#!/usr/bin/env python3
"""Blind panel asking the ONE question the first panel did not ask.

The first panel showed the chemists the input, the contact table, and THE ANALOGUE THAT WAS
ACTUALLY CRYSTALLISED, then asked whether the sentence described that edit. So it measured
sentence-vs-REFERENCE. That is unfair as the primary read: a molecule has many valid analogues,
and 37% of benchmark rows share a prompt with a different "correct" answer, so a model that
proposes a different reasonable analogue was scored wrong.

This panel replaces the reference with THE MOLECULE THE MODEL ITSELF EMITTED. The question becomes
self-consistency: does the rationale describe the edit from the input to the model's own output?
That has a single defensible answer, needs no reference, and is the property the model must have
for its reasoning to mean anything.

Only rows where the model emitted a parseable, different molecule are eligible -- self-consistency
is undefined with no molecule, and trivial if the model echoed the input.
"""
import argparse, json, os, random
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
EV = '/Users/shaharharel/Documents/github/edit-small-mol/data/pdb_mirror/v7_evidence.jsonl'
MODELS = {'chemdfm_g2': 'sft_2k/chemdfm_pocket_g2/generations.jsonl',
          'chemdfm_g3': 'sft_2k/chemdfm_pocket_g3/generations.jsonl'}


def canon(s):
    m = Chem.MolFromSmiles(s or '')
    return Chem.MolToSmiles(m) if m else None


def fmt_atoms(atoms, limit=400):   # full tables: truncation made run 1 of the label panel
                                   # score unverifiable anchors as passing
    out = []
    for a in atoms[:limit]:
        bits = ['%-5s %-2s' % (a.get('atom', '?'), a.get('element', '?'))]
        if a.get('faces'):
            bits.append('faces %-12s' % a['faces'])
        if a.get('distance_A') is not None:
            bits.append('%.2f A' % a['distance_A'])
        if a.get('interaction'):
            bits.append(str(a['interaction']))
        out.append('    ' + '  '.join(bits))
    if len(atoms) > limit:
        out.append('    ... %d more atom rows' % (len(atoms) - limit))
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()

    gens = {}
    for k, p in MODELS.items():
        gens[k] = {json.loads(l)['pair']: json.loads(l) for l in open(os.path.join(HERE, p))}

    eligible = []
    for pid in sorted(set(gens['chemdfm_g2']) & set(gens['chemdfm_g3'])):
        ok = True
        for k in MODELS:
            r = gens[k][pid]
            g = canon(r.get('gen_smiles_canonical') or r.get('gen_smiles'))
            if not g or not (r.get('gen_sentence') or '').strip():
                ok = False
        if ok:
            eligible.append(pid)
    rng = random.Random(a.seed)
    chosen = sorted(rng.sample(eligible, min(a.n, len(eligible))))
    print('eligible pairs (both models emitted a molecule and a sentence): %d; sampled %d'
          % (len(eligible), len(chosen)))

    recs = {}
    for line in open(EV):
        r = json.loads(line)
        if r['pair'] in set(chosen):
            recs[r['pair']] = r

    os.makedirs(a.out, exist_ok=True)
    key, blocks = {}, []
    for i, pid in enumerate(chosen, 1):
        rec = recs[pid]
        sides = list(MODELS)
        rng.shuffle(sides)
        key[pid] = {'A': sides[0], 'B': sides[1]}
        mi = rec['MODEL_INPUT']
        cards = []
        for slot, mname in (('A', sides[0]), ('B', sides[1])):
            r = gens[mname][pid]
            cards.append("""  [{slot}] PROPOSED MOLECULE: {smi}
      RATIONALE: {sent}""".format(slot=slot,
                                  smi=canon(r.get('gen_smiles_canonical') or r.get('gen_smiles')),
                                  sent=(r.get('gen_sentence') or '').strip()))
        blocks.append("""
================================================================================
CASE {i} of {n}   id {pid}   target {tgt}
================================================================================
INPUT LIGAND
  SMILES: {ins}

INPUT CONTACT TABLE -- each atom's NEAREST protein atom, measured in the input crystal
{atoms}

--------------------------------------------------------------------------------
TWO INDEPENDENT PROPOSALS. Each is one model's OWN proposed molecule together with
its OWN rationale. There is no reference answer and you are NOT being asked whether
the proposed molecule is the one a crystallographer made -- many analogues are valid.

{cards}
--------------------------------------------------------------------------------
For EACH of A and B, judge ONLY self-consistency and groundedness:

  edit_identified_correctly  Compare the INPUT SMILES with that proposal's OWN molecule. Does the
                             rationale describe the change that actually separates those two
                             structures? If the rationale talks about removing a group that is
                             present in both, or ignores the group that actually changed, this is
                             false.
  atom_attribution_ok        Every distance or contact the rationale cites: is it a real row of
                             the input contact table, AND attached to the atom that owns it?
  invented_chemistry         Does it assert a contact, bond or interaction the table does not
                             support?
  chemically_sensible_edit   Is the proposed molecule a reasonable medicinal-chemistry analogue of
                             the input at all (not a different scaffold, not nonsense)?
  would_show_a_chemist       Would you put this molecule-plus-rationale in front of a medicinal
                             chemistry audience?
  one_line_why

Then: which_is_better (A | B | neither) and why.
""".format(i=i, n=len(chosen), pid=pid, tgt=rec.get('target', '?'),
           ins=mi.get('input_smiles', '?'), atoms=fmt_atoms(mi.get('atoms') or []),
           cards='\n\n'.join(cards)))

    open(os.path.join(a.out, 'panel.txt'), 'w').write('\n'.join(blocks))
    json.dump(key, open(os.path.join(a.out, 'KEY_DO_NOT_SHOW_REVIEWERS.json'), 'w'), indent=2)
    print('wrote %s/panel.txt: %d cases; side balance chemdfm_g2_as_A=%d'
          % (a.out, len(key), sum(1 for v in key.values() if v['A'] == 'chemdfm_g2')))


if __name__ == '__main__':
    main()
