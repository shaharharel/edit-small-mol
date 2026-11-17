#!/usr/bin/env python3
"""Molecule-level selection for ANY covalent prompt set -- programmes, BTK, mol1.

    python funnel_molecule_gates.py --gens gens_btk_int_ext.jsonl --out btk_survivors.json

WHY A SECOND FUNNEL. `funnel_mol1.py` is mol1-only by construction: it carries the published
atom-order map for one ligand, the CYS346 caveat, and an acrylamide warhead hardcoded because mol1
has one. The programmes and BTK have neither that atom map nor that warhead. What generalises is the
MOLECULE half of the 2026-10-29 split -- the gates that were measured to drop 68 of 181 round-1
candidates while losing zero chemist-approved ones (see validate_funnel.py) -- so that half lives
here, target-agnostic, and the sentence rules stay where their atom map is.

THE WARHEAD GATE IS READ OFF THE INPUT, NOT ASSUMED. Each programme has its own electrophile -- an
acrylamide for JAK3, a boronate for PSMB5, a nitrile for CathepsinK -- so the gate is: whatever
electrophile the INPUT carries, the analogue must still carry. That also makes the gate honest when
there is nothing to guard: `covalent_adduct_extraction_bug` recorded that most programme inputs were
extracted in their BOUND (adduct) form and have no free electrophile at all, in which case this gate
cannot fire and says so per input rather than passing silently.

DELIBERATELY NOT HERE: anything about the sentence. No word budget, no caveat wording, no contact
ownership. Those are rewritable defects and filtering molecules on them cost 89% of the recall.
Every surviving row keeps its sentence verbatim for a chemist to judge.
"""
import argparse
import collections
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Electrophiles these programmes actually use. Order matters only for reporting; a molecule may
# match several. METHACRYLAMIDE is listed as its own class because an alpha-methyl acrylamide is a
# DEACTIVATED warhead -- the edit that adds that methyl keeps the substructure and kills the
# chemistry, which is why the acrylamide check alone is not sufficient.
WARHEADS = [
    ('acrylamide',        '[CH2]=[CH]C(=O)[NX3]'),
    ('methacrylamide',    '[CH2]=[C]([CH3])C(=O)[NX3]'),
    ('vinyl_sulfone',     '[CH2]=[CH][SX4](=O)=O'),
    ('chloroacetamide',   '[Cl,Br,I][CH2]C(=O)[NX3]'),
    ('propargylamide',    '[CH]#[C]C(=O)[NX3]'),
    ('fumarate',          '[#6]C(=O)/C=C/C(=O)[#6,#8,#7]'),
    ('nitrile',           '[NX1]#[CX2]'),
    ('boronic',           '[BX3]([OX2,OX1])[OX2,OX1]'),
    ('epoxyketone',       'C1OC1C(=O)'),
    ('aldehyde',          '[CX3H1](=O)[#6]'),
    ('cyanamide',         '[NX3][CX2]#[NX1]'),
    ('sulfonyl_fluoride', '[F][SX4](=O)=O'),
    ('alpha_ketoamide',   'C(=O)C(=O)[NX3]'),
]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def compile_warheads():
    from rdkit import Chem
    out = []
    for name, sma in WARHEADS:
        p = Chem.MolFromSmarts(sma)
        assert p is not None, 'bad SMARTS for %s: %s' % (name, sma)
        out.append((name, p))
    return out


def warheads_in(mol, pats):
    return {n for n, p in pats if mol.HasSubstructMatch(p)}


def contact_table(row, prompts):
    """The per-atom table out of the prompt the model actually saw, keyed by `pair`.

    Sliced from the prompt text rather than recomputed from the structure: recomputing could
    disagree with what was in front of the model, and a reviewer would then be checking a claim
    against a table the model never read.

    It has to come from the PROMPT file, not from the generation file: sample_programmes.py writes
    the row's metadata and its generations but not the prompt, and the programme rows' MODEL_INPUT
    is the structured dict rather than the rendered table. So --prompts is required whenever the
    task builder will need tables.
    """
    p = (prompts.get(row.get('pair')) or {}).get('prompt') or ''
    i = p.find('atom  el faces')
    if i < 0:
        return ''
    j = p.find('### Response', i)
    return p[i:j if j > 0 else len(p)].rstrip()


def molecule_failures(inp_mol, gen_smi, rw, pats):
    """-> list of blocking failures. Empty means a chemist should see this page."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    gen = rw.mol(gen_smi)
    if gen is None:
        return ['does not parse']
    bad = []
    if inp_mol is not None and Chem.MolToSmiles(gen) == Chem.MolToSmiles(inp_mol):
        bad.append('echoes the input')
    if inp_mol is not None:
        d = gen.GetNumHeavyAtoms() - inp_mol.GetNumHeavyAtoms()
        if abs(d) > rw.SINGLE_STEP_MAX:
            bad.append('not one step (%+d heavy atoms, max %d)' % (d, rw.SINGLE_STEP_MAX))
    if inp_mol is not None:
        had, has = warheads_in(inp_mol, pats), warheads_in(gen, pats)
        # 'methacrylamide' is not a way of keeping an acrylamide
        lost = {w for w in had if w != 'methacrylamide'} - has
        if lost:
            bad.append('warhead lost: %s' % ', '.join(sorted(lost)))
        if 'acrylamide' in had and 'methacrylamide' in has - had:
            bad.append('warhead deactivated (alpha-methyl acrylamide)')
    mw = Descriptors.MolWt(gen)
    if not 120.0 <= mw <= 900.0:
        bad.append('MW %.0f outside 120-900' % mw)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True, help='output of sample_programmes.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='', help='cohort name recorded in the output')
    ap.add_argument('--prompts', help='the prompt file these generations came from; its rendered '
                                      'contact table is carried through for the chemist task')
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    rw = load('rw', 'reward_verifiers.py')
    pats = compile_warheads()

    prompts = {}
    if a.prompts:
        for l in open(a.prompts):
            if l.strip():
                r = json.loads(l)
                prompts[r.get('pair')] = r

    rows = [json.loads(l) for l in open(a.gens) if l.strip()]
    per_input, kept, stage = [], [], collections.Counter()
    for r in rows:
        inp = r.get('input_smiles') or ''
        im = rw.mol(inp)
        had = warheads_in(im, pats) if im is not None else set()
        ct = contact_table(r, prompts)
        seen, k, n = set(), 0, 0
        for g in r.get('generations') or []:
            sent = ' '.join((g.get('gen_sentence') or '').split())
            smi = g.get('gen_smiles') or ''
            m = rw.mol(smi)
            key = (Chem.MolToSmiles(m) if m is not None else None, sent)
            if key[0] is None or key in seen:
                continue
            seen.add(key)
            n += 1
            stage['unique_parsing'] += 1
            mf = molecule_failures(im, smi, rw, pats)
            for f in mf:
                stage['fail: ' + f.split(':')[0].split('(')[0].strip()] += 1
            if mf:
                continue
            stage['molecule_ok'] += 1
            k += 1
            kept.append({
                'pair': r.get('pair'), 'programme': r.get('programme'),
                'target': r.get('target'), 'pdb': r.get('pdb'), 'site': r.get('site'),
                'input_code': r.get('input_code'), 'input_smiles': inp,
                'reference_smiles': r.get('reference_smiles'),
                'decode': g.get('decode'), 'sentence': sent, 'smiles': smi,
                'input_warheads': sorted(had),
            })
        # The contact table the model was given, carried once per input rather than per candidate.
        # A reviewer cannot judge a cited distance without it, and round 2 put it in the batch
        # header -- which only worked because that round held one input molecule.
        per_input.append({'pair': r.get('pair'), 'programme': r.get('programme'),
                          'input_code': r.get('input_code'),
                          'input_smiles': inp, 'target': r.get('target'),
                          'contact_table': ct,
                          # An input extracted in its BOUND form has no free electrophile, yet its
                          # table still asserts the bond. Recording both stops the chemist task
                          # telling a reviewer "not covalent" above a table that says otherwise.
                          'covalent_in_table': 'COVALENT BOND' in ct,
                          'input_warheads': sorted(had), 'unique': n, 'survivors': k})

    inert = [p for p in per_input if not p['input_warheads']]
    print('%s%s' % (a.label and a.label + ': ', os.path.basename(a.gens)))
    print('  prompts %d   unique parsing candidates %d   MOLECULE-GATE SURVIVORS %d'
          % (len(rows), stage['unique_parsing'], stage['molecule_ok']))
    for key in sorted(k for k in stage if k.startswith('fail: ')):
        print('      %-34s %d' % (key[6:], stage[key]))
    if inert:
        print('  NOTE: %d of %d inputs carry no free electrophile, so the warhead gate cannot fire '
              'for them\n        (%s) -- see covalent_adduct_extraction_bug'
              % (len(inert), len(rows), ', '.join(str(p['input_code']) for p in inert[:8])))
    by = collections.Counter(c['programme'] or '?' for c in kept)
    if len(by) > 1:
        print('  survivors by programme: %s' % dict(by))
    print('  distinct molecules among survivors: %d'
          % len({Chem.MolToSmiles(rw.mol(c['smiles'])) for c in kept}))
    json.dump({'gens': os.path.basename(a.gens), 'label': a.label,
               'stages': dict(stage), 'per_input': per_input, 'kept': kept},
              open(a.out, 'w'), indent=1)
    print('  wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
