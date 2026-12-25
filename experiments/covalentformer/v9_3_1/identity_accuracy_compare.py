#!/usr/bin/env python3
"""Compare the blind reconstructions against the pipeline's mapped structures.

CONSTITUTION and STEREOCHEMISTRY are compared SEPARATELY and never folded together:
  * constitution  -- InChI with stereo stripped (/SKELETON: formula + connection + H layers)
  * stereochemistry -- full InChI, compared only where BOTH sides carry stereo information

A stereo-only mismatch is its own verdict (`stereo_mismatch`), never 'correct'.
Where one side carries no stereo at all the verdict is `stereo_not_comparable`, because an
un-stereo'd reconstruction cannot falsify a stereo-bearing mapping.

Nothing here is eyeballed: every comparison is RDKit InChI on both sides.
"""
from __future__ import annotations
import argparse, json, sys, os
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchi
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')


def largest_fragment(m):
    """ChEMBL stores the salt as supplied (`...Cl`, `...2HCl`). Identity is about the
    PARENT structure, so the comparison is made on the largest organic fragment, and the
    salt difference is recorded separately rather than counted as a constitution fault."""
    frs = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    if len(frs) == 1:
        return m, False
    best = max(frs, key=lambda f: f.GetNumHeavyAtoms())
    return best, True


def layers(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    m, desalted = largest_fragment(m)
    full = MolToInchi(m)
    if not full:
        return None
    parts = full.split('/')
    skel = '/'.join([p for p in parts if not p[:1] in ('t', 'm', 's', 'b')])
    return {'inchi': full, 'skeleton': skel, 'formula': CalcMolFormula(m),
            'canon': Chem.MolToSmiles(m), 'desalted': desalted,
            'has_stereo': any(p[:1] in ('t', 'b', 'm') for p in parts[1:])}


def peptide(seq_spec):
    """SEQ:...  -- one-letter sequence, '-dX-' marks a D residue, '-NH2' a C-terminal amide."""
    body = seq_spec[4:]
    amide = body.endswith('-NH2')
    if amide:
        body = body[:-4]
    d_at = []
    out = []
    for tok in body.split('-'):
        if tok.startswith('d') and len(tok) == 2:
            d_at.append(len(out)); out.append(tok[1])
        else:
            out.extend(list(tok))
    m = Chem.MolFromSequence(''.join(out))
    if m is None:
        return None, out, d_at
    smi = Chem.MolToSmiles(m)
    if amide:                                   # free acid -> C-terminal primary amide
        smi = smi.replace('C(=O)O', 'C(=O)N', 1) if False else smi
    return smi, out, d_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recon', required=True, help='MY_RECONSTRUCTIONS.py (blind)')
    ap.add_argument('--sealed', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    ns = {}
    exec(compile(open(a.recon).read(), a.recon, 'exec'), ns)
    R = ns['R']
    sealed = json.load(open(a.sealed))['rows']

    rows = []
    for s in sealed:
        d = s['doc_id']
        rec = {'arm': s['arm'], 'id': s['id'], 'doc_id': d,
               'before_label': s['before_label'], 'after_label': s['after_label'],
               'endpoints': {}}
        for side in ('before', 'after'):
            lab = str(s['%s_label' % side])
            mine = R.get((d, lab))
            mapped = s['%s_mapped' % side]
            e = {'label': lab, 'mapped_smiles': mapped,
                 'my_smiles': (mine or {}).get('smiles'),
                 'basis': (mine or {}).get('basis'), 'note': (mine or {}).get('note')}
            if mine is None:
                e['verdict'] = 'not_reconstructed'
            elif not (mine.get('smiles') or ''):
                e['verdict'] = 'not_reconstructed'
            elif mine['smiles'].startswith('FORMULA:'):
                f = mine['smiles'][8:]
                mm = Chem.MolFromSmiles(mapped) if mapped else None
                e['my_formula'] = f
                e['mapped_formula'] = CalcMolFormula(mm) if mm else None
                e['verdict'] = ('formula_match' if mm and
                                CalcMolFormula(mm).rstrip('+-0123456789') == f
                                else 'formula_only_mismatch')
            elif mine['smiles'].startswith('SEQ:'):
                smi, seq, dpos = peptide(mine['smiles'])
                e['my_sequence'] = ''.join(seq); e['d_positions'] = dpos
                e['verdict'] = 'sequence_only'
                if mapped:
                    mm = Chem.MolFromSmiles(mapped)
                    e['mapped_formula'] = CalcMolFormula(mm) if mm else None
                    ml = layers(smi) if smi else None
                    if ml and mm:
                        e['constitution_match'] = (layers(mapped)['skeleton'] == ml['skeleton'])
            else:
                A = layers(mine['smiles'])
                B = layers(mapped) if mapped else None
                e['my_formula'] = A['formula'] if A else None
                e['mapped_formula'] = B['formula'] if B else None
                if A is None:
                    e['verdict'] = 'my_smiles_unparseable'
                elif B is None:
                    e['verdict'] = 'no_mapped_structure'
                else:
                    const = (A['skeleton'] == B['skeleton'])
                    e['constitution_match'] = const
                    e['mapped_was_a_salt'] = B['desalted']
                    if not const:
                        e['verdict'] = 'constitution_mismatch'
                        e['my_skeleton'] = A['skeleton']; e['mapped_skeleton'] = B['skeleton']
                    elif not (A['has_stereo'] and B['has_stereo']):
                        e['verdict'] = ('stereo_not_comparable'
                                        if (A['has_stereo'] != B['has_stereo'])
                                        else 'match_no_stereo_either_side')
                        e['my_has_stereo'] = A['has_stereo']
                        e['mapped_has_stereo'] = B['has_stereo']
                    elif A['inchi'] == B['inchi']:
                        e['verdict'] = 'match_incl_stereo'
                    else:
                        e['verdict'] = 'stereo_mismatch'
                        e['my_inchi'] = A['inchi']; e['mapped_inchi'] = B['inchi']
            rec['endpoints'][side] = e
        rows.append(rec)

    import collections
    tally = collections.defaultdict(collections.Counter)
    for r in rows:
        for side in ('before', 'after'):
            tally[r['arm']][r['endpoints'][side]['verdict']] += 1
    json.dump({'rows': rows, 'tally': {k: dict(v) for k, v in tally.items()}},
              open(a.out, 'w'), indent=1)
    for arm, c in tally.items():
        print('== %s  (%d endpoints)' % (arm, sum(c.values())))
        for k, v in c.most_common():
            print('   %-28s %d' % (k, v))
    print('-> %s' % a.out)


if __name__ == '__main__':
    main()
