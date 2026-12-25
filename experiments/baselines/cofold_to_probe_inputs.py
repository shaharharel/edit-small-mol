"""Split cofold CIFs into the receptor PDB + reference-ligand SDF that PROBE and Vina expect.

WHY THIS IS NEEDED. PROBE takes CrossDocked2020-style file inputs: a receptor PDB and a 3D
reference ligand that defines the docking box. Our pipeline carries pockets as CONTACT TABLES and
poses as Boltz cofold CIFs, so none of the eight structural baselines can read our data directly.
This is the adapter, and it is the only reason Delete and Diffleop stalled too.

The cofolds are cleanly separable: chain A is protein (e.g. 659 residues), chain B is a single
`LIG1` residue. So the split is by entity type, not by a name whitelist -- a whitelist would break
the moment a cofold carried a cofactor or an ion.

LIGAND BOND ORDERS. A CIF ligand gives coordinates and elements but no bond orders, and Vina and
PROBE both need a real molecule. We reconstruct orders by matching against the input SMILES we
already hold for that case, which is the same trick the v2_G finetune used for parent-SMILES bond
reconstruction. If the template does not match the atom count we write the ligand WITHOUT orders
and flag the row, rather than silently handing downstream tools a molecule with invented bonds.
"""
import argparse
import glob
import json
import os

import gemmi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')


def split_cif(path, out_pdb, out_sdf, template_smiles=None):
    """Return (ok, note). Writes receptor PDB and ligand SDF."""
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()

    lig_atoms = []
    model = st[0]
    # collect the ligand before deleting it from the structure
    for ch in model:
        for res in ch:
            if res.het_flag == 'H' or res.name.startswith('LIG'):
                for at in res:
                    lig_atoms.append((at.element.name, at.pos.x, at.pos.y, at.pos.z))
    if not lig_atoms:
        return False, 'no ligand residue found'

    # receptor = everything that is a polymer. Removing ligands and waters by entity type rather
    # than by name, so a cofactor or metal in a future cofold is handled rather than silently kept.
    rec = gemmi.read_structure(path)
    rec.setup_entities()
    rec.remove_alternative_conformations()
    rec.remove_ligands_and_waters()
    rec.remove_hydrogens()
    rec.remove_empty_chains()
    if sum(len(ch) for m in rec for ch in m) == 0:
        return False, 'receptor empty after stripping ligands'
    os.makedirs(os.path.dirname(out_pdb) or '.', exist_ok=True)
    rec.write_pdb(out_pdb)

    # build the ligand: coordinates from the CIF, bond orders from the SMILES we already hold
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(lig_atoms))
    for i, (el, x, y, z) in enumerate(lig_atoms):
        a = Chem.Atom(el.capitalize())
        mol.AddAtom(a)
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    m = mol.GetMol()
    m.AddConformer(conf, assignId=True)
    note = 'coords only, no bond orders'
    if template_smiles:
        tmpl = Chem.MolFromSmiles(template_smiles)
        if tmpl is not None:
            tmpl_noh = Chem.RemoveHs(tmpl)
            if tmpl_noh.GetNumAtoms() == m.GetNumAtoms():
                try:
                    # A CIF ligand is an atom cloud with NO bonds, and
                    # AssignBondOrdersFromTemplate matches a template against existing
                    # connectivity -- with zero bonds it fails "No matching found" on every
                    # case. So infer connectivity from the 3D coordinates first, then let the
                    # template supply the orders.
                    from rdkit.Chem import rdDetermineBonds
                    rw = Chem.RWMol(m)
                    rdDetermineBonds.DetermineConnectivity(rw)
                    m = AllChem.AssignBondOrdersFromTemplate(tmpl_noh, rw.GetMol())
                    note = 'bond orders from input SMILES'
                except Exception as e:
                    note = 'template match failed: %s' % str(e)[:60]
            else:
                note = ('template atom count %d != cif %d, orders NOT assigned'
                        % (tmpl_noh.GetNumAtoms(), m.GetNumAtoms()))
    os.makedirs(os.path.dirname(out_sdf) or '.', exist_ok=True)
    w = Chem.SDWriter(out_sdf)
    w.write(m)
    w.close()
    return True, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default='data/report_cofolds/manifest.json',
                    help='entries with cif + case; smiles looked up from --eval when possible')
    ap.add_argument('--eval', default='data/v6_eval/v6_heldout_eval.jsonl')
    ap.add_argument('--out-dir', default='data/baselines/probe_inputs')
    ap.add_argument('--csv', default='data/baselines/probe_inputs/inputs.csv')
    a = ap.parse_args()

    smi_by_target = {}
    if os.path.exists(a.eval):
        for l in open(a.eval):
            r = json.loads(l)
            smi_by_target.setdefault(r.get('target_chembl_id'), r.get('input_smiles'))

    entries = json.load(open(a.manifest)) if os.path.exists(a.manifest) else []
    root = os.path.dirname(a.manifest) or '.'
    rows, notes = [], []
    for e in entries:
        name = e.get('name') or ''
        # The manifest stores `name`, not a path. Boltz lays each run out as
        # boltz_results_<name>/predictions/<name>/<name>_model_0.cif -- derive it, and fall back to
        # a glob so a changed layout surfaces as a miss on one case rather than on all 30.
        cif = e.get('cif') or os.path.join(root, 'boltz_results_%s' % name, 'predictions',
                                           name, '%s_model_0.cif' % name)
        if not os.path.exists(cif):
            hits = glob.glob(os.path.join(root, '**', '%s_model_0.cif' % name), recursive=True)
            cif = hits[0] if hits else None
        if not cif:
            notes.append((name or '?', 'cif missing'))
            continue
        safe = ''.join(ch if (ch.isalnum() or ch in '_-') else '_' for ch in name)
        pdb = os.path.join(a.out_dir, safe + '_rec.pdb')
        sdf = os.path.join(a.out_dir, safe + '_lig.sdf')
        tmpl = e.get('smiles') or smi_by_target.get(e.get('target'))
        try:
            ok, note = split_cif(cif, pdb, sdf, tmpl)
        except Exception as ex:
            ok, note = False, 'exception: %s' % str(ex)[:80]
        notes.append((name, note))
        if ok:
            rows.append({'id': safe, 'smiles': tmpl or '',
                         'receptor': os.path.relpath(pdb, a.out_dir),
                         'reference_ligand': os.path.relpath(sdf, a.out_dir)})

    os.makedirs(os.path.dirname(a.csv) or '.', exist_ok=True)
    import csv as _csv
    with open(a.csv, 'w', newline='') as f:
        w = _csv.DictWriter(f, fieldnames=['id', 'smiles', 'receptor', 'reference_ligand'])
        w.writeheader()
        w.writerows(rows)

    ok_orders = sum(1 for _, n in notes if n == 'bond orders from input SMILES')
    print('converted %d of %d cofolds -> %s' % (len(rows), len(entries), a.csv))
    print('  ligands with real bond orders : %d' % ok_orders)
    print('  ligands coords-only (flagged) : %d' % (len(rows) - ok_orders))
    for n, note in notes[:6]:
        print('   %-28s %s' % (n[:28], note))


if __name__ == '__main__':
    main()
