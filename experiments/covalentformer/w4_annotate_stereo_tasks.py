#!/usr/bin/env python
"""Annotate the stereochemistry-only tasks, which the site-of-change code cannot describe.

    python experiments/covalentformer/w4_annotate_stereo_tasks.py --pkg <task_package_dir>

WHY THIS EXISTS. `site_of_change` is built from an MCS between input and analogue, and reports the
input atoms that were removed plus the input atoms a new group hangs off. For an edit that changes
only a stereocentre both sets are empty: every atom survives and nothing is added. The packet then
says `n_site_rows: 0, edit_site_in_contact: false`, which reads as "this edit touches nothing in the
pocket" when the truth is the opposite -- the whole molecule is in the pocket and its configuration
at one carbon has flipped. 86 of 10,000 tasks are this case, with gains up to 1.28 log, and
stereochemistry is the most pocket-dependent edit class we have: an inverted centre points the same
substituent at a different wall. Handing it over unlabelled would discard the clearest pocket signal
in the batch, and handing it over as `false` would teach the labeller to write "no pocket basis".

WHAT IT WRITES. For each task whose site rows are empty, the stereo-insensitive canonical SMILES of
input and analogue are compared. If they are equal the edit is stereochemistry (or, where the
analogue leaves a centre unspecified, a racemate against a single enantiomer), and the task gains:

  edit_type         STEREOCHEMISTRY | STEREOCHEMISTRY_UNSPECIFIED | UNDESCRIBED
  stereo_centres    one row per centre whose tag differs, with the input atom name, the input and
                    analogue CIP tags, and that atom's own contact row -- so the labeller can cite
                    it under rule 1 like any other row.
  site_of_change.note  a sentence saying what the empty atom list means, because the field stays
                    empty and a reader who skips the note would misread it.

An UNDESCRIBED task -- empty site rows and NOT a stereochemistry match -- is a bug in the site code,
not a chemistry class, so those are reported and left for inspection rather than quietly annotated.
"""
from __future__ import annotations

import argparse
import glob
import json
import os


def _flat(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    m = Chem.Mol(m)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def _tags(smi):
    """{atom_idx: CIP tag} for every atom carrying, or able to carry, a tag."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    Chem.AssignStereochemistry(m, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    out = {}
    for a in m.GetAtoms():
        if a.HasProp('_CIPCode'):
            out[a.GetIdx()] = a.GetProp('_CIPCode')
        elif a.HasProp('_ChiralityPossible'):
            out[a.GetIdx()] = 'unspecified'
    return m, out


def _strict_site(packet, analogue_smiles):
    """Re-localise an edit the permissive MCS flattened. Returns site rows, or None.

    The builder runs FindMCS with ringMatchesRingOnly and matches the result back through a generic
    SMARTS, so an aliphatic ring maps onto an aromatic one atom-for-atom and a cyclohexyl->phenyl
    swap registers as no change at all. The same is true of a substituent walked around a ring and of
    a spiro ring opened to a fused one: the atom count is identical, so `changed` and the added set
    are both empty. Retrying with exact bond orders and whole rings only, on the handful of tasks
    that came back empty, localises them properly -- it is far too slow to use on all 10,000.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    A = Chem.MolFromSmiles(packet['input_smiles'])
    B = Chem.MolFromSmiles(analogue_smiles)
    if A is None or B is None:
        return None
    try:
        mcs = rdFMCS.FindMCS([A, B], timeout=20, completeRingsOnly=True,
                             ringMatchesRingOnly=True,
                             bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                             atomCompare=rdFMCS.AtomCompare.CompareElements)
        core = Chem.MolFromSmarts(mcs.smartsString) if mcs.smartsString else None
        mA = A.GetSubstructMatch(core) if core else ()
        mB = B.GetSubstructMatch(core) if core else ()
    except Exception:
        return None
    if not mA:
        return None

    rows = packet['pocket_contacts']
    keep = set(mA)
    changed = [i for i in range(A.GetNumAtoms()) if i not in keep]
    b2a = {b: mA[k] for k, b in enumerate(mB)}
    attach = []
    for j in range(B.GetNumAtoms()):
        if j in set(mB):
            continue
        for nb in B.GetAtomWithIdx(j).GetNeighbors():
            k = nb.GetIdx()
            if k in b2a and b2a[k] not in attach:
                attach.append(b2a[k])

    def row(i, role):
        r = rows[i] if i < len(rows) else {}
        return {'atom': r.get('atom', 'atom_%d' % i), 'el': r.get('el'), 'role': role,
                'faces': r.get('faces'), 'dist_A': r.get('dist_A'),
                'interaction': r.get('interaction')}

    out = ([row(i, 'CHANGED') for i in changed] +
           [row(i, 'ATTACHMENT POINT') for i in attach if i not in set(changed)])
    return out or None


def annotate(packet):
    """Returns (n_stereo, n_unspecified, n_undescribed); mutates packet in place."""
    from rdkit import Chem
    ns = nu = nx = nr = 0
    inp = packet['input_smiles']
    flat_in = _flat(inp)
    mi, ti = _tags(inp)
    # atom NAMES in pocket_contacts are element+running index in input SMILES atom order, which is
    # the order the cif was written in -- so row i is input atom i. Verified 50/50 cifs.
    # NAME IT contact_rows, NOT rows. The loop below rebinds a local `rows` to the result of
    # _strict_site(), which returns the EDIT's site rows or None. Sharing one name meant that after
    # the first isosteric task in a packet, the stereochemistry branch further down indexed the
    # edit's site rows by input-atom index instead of the contact table -- and crashed outright when
    # _strict_site returned None. Tranche 1 was annotated with this bug present.
    contact_rows = packet['pocket_contacts']

    for t in packet['tasks']:
        soc = t.get('site_of_change') or {}
        if soc.get('atoms'):
            continue
        fa = _flat(t['analogue_smiles'])
        if fa is None or flat_in is None or fa != flat_in:
            # not a stereochemistry edit -- the permissive MCS flattened a real change
            site_rows = _strict_site(packet, t['analogue_smiles'])
            if site_rows:
                soc['atoms'] = site_rows
                soc['n_input_atoms_changed'] = sum(1 for r in site_rows if r['role'] == 'CHANGED')
                soc['n_atoms_added_to_input'] = sum(1 for r in site_rows
                                                    if r['role'] == 'ATTACHMENT POINT')
                soc['n_site_rows'] = len(site_rows)
                soc['edit_site_in_contact'] = any(r['faces'] for r in site_rows)
                t['edit_type'] = 'ISOSTERIC_OR_ISOMERIC'
                t['site_of_change'] = soc
                nr += 1
                continue
            t['edit_type'] = 'UNDESCRIBED'
            soc['note'] = ('No site rows could be derived for this edit. Do not read that as "no '
                           'pocket involvement" -- it means the tool could not localise the change. '
                           'Say so and set reason_class no_pocket_basis.')
            t['site_of_change'] = soc
            nx += 1
            continue

        ma, ta = _tags(t['analogue_smiles'])
        # same heavy-atom graph, so RDKit's canonical ranking aligns the two molecules
        oi = list(Chem.CanonicalRankAtoms(Chem.MolFromSmiles(flat_in)))
        oa = list(Chem.CanonicalRankAtoms(Chem.MolFromSmiles(fa)))
        amap = {}
        inv = {r: j for j, r in enumerate(oa)}
        for i, r in enumerate(oi):
            if r in inv:
                amap[i] = inv[r]

        centres, unspec = [], False
        for i, tag_i in sorted(ti.items()):
            j = amap.get(i)
            tag_j = ta.get(j) if j is not None else None
            if tag_j is None or tag_j == tag_i:
                continue
            if 'unspecified' in (tag_i, tag_j):
                unspec = True
            row = contact_rows[i] if i < len(contact_rows) else {}
            centres.append({
                'atom': row.get('atom', 'atom_%d' % i),
                'input_config': tag_i,
                'analogue_config': tag_j,
                'faces': row.get('faces'),
                'dist_A': row.get('dist_A'),
                'interaction': row.get('interaction'),
            })

        if not centres:
            t['edit_type'] = 'UNDESCRIBED'
            soc['note'] = ('The two structures differ only in stereochemistry, but no differing '
                           'centre could be assigned. Set reason_class no_pocket_basis.')
            t['site_of_change'] = soc
            nx += 1
            continue

        t['edit_type'] = 'STEREOCHEMISTRY_UNSPECIFIED' if unspec else 'STEREOCHEMISTRY'
        t['stereo_centres'] = centres
        soc['note'] = ('The atom list is empty because NO ATOM WAS ADDED OR REMOVED: this edit '
                       'changes configuration only. `edit_site_in_contact: false` is meaningless '
                       'here -- read `stereo_centres` instead, which gives each inverted centre and '
                       'its own contact row. The same substituents are presented to different walls '
                       'of this pocket, so a contact-based reason is legitimate; cite the centre\'s '
                       'row, or a row it is bonded to, under the usual rules.')
        soc['edit_site_in_contact'] = any(c['faces'] for c in centres)
        t['site_of_change'] = soc
        if unspec:
            nu += 1
        else:
            ns += 1
    return ns, nu, nx, nr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True, help='task package dir holding packets/')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    S = U = X = R = 0
    touched = []
    for f in sorted(glob.glob(os.path.join(a.pkg, 'packets', '*.json'))):
        p = json.load(open(f))
        if not any(not (t.get('site_of_change') or {}).get('atoms') for t in p['tasks']):
            continue
        s, u, x, r = annotate(p)
        S += s
        U += u
        X += x
        R += r
        touched.append(os.path.basename(f))
        if not a.dry_run:
            json.dump(p, open(f, 'w'), indent=1)
    print('packets touched        %d' % len(touched))
    print('STEREOCHEMISTRY        %d' % S)
    print('..._UNSPECIFIED        %d' % U)
    print('ISOSTERIC_OR_ISOMERIC  %d  (re-localised with a strict MCS)' % R)
    print('UNDESCRIBED (inspect)  %d' % X)
    if a.dry_run:
        print('\n(dry run -- nothing written)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
