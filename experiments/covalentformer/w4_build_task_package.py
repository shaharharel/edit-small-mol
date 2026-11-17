#!/usr/bin/env python
"""Build the external labelling package for W4 hit-to-lead intent.

    python experiments/covalentformer/w4_build_task_package.py \
        --cif-dir data/w4_cifs --task-dir ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent \
        --max-packets 10000 --double 1500

ONE FILE PER POCKET, NOT PER PAIR. 426 input molecules carry ~11,500 pairs, a median of 24 analogues
each. A pair-per-file layout would show a labeller the same contact table 24 times in 24 files, so
each packet here is one cofold job -- the input, its pocket, read once -- carrying its analogues as a
list of tasks. That is also how the work is actually done: understand the site, then rule on each
edit in it.

`site_of_change` IS COMPUTED, AND ITS MAPPING IS VERIFIED, NOT ASSUMED. The labeller needs to know
which rows of the contact table the edit touches. That requires mapping MCS atom indices onto our
atom names, and our names are ours: a cofold has no CCD names, so atoms are element+index in the
order the mmCIF lists them. The mapping is only valid if that order is the input SMILES' own atom
order -- checked here per packet by comparing the element sequences, and the packet is REJECTED if
they disagree. A silently wrong site_of_change would point the labeller at the wrong atoms while
looking perfectly well formed, which is worse than omitting the field.

WHAT IS NOT SHIPPED. No analogue structure, of any kind. In v10 of the contract the analogue's own
crystal was shown and 24% of the first 2,000 labels named a residue that existed only on that side --
every one a claim the model, which never sees an analogue structure, can only fabricate. Here there
is nothing to be tempted by: whatever the new atoms touch is a hypothesis and the contract says so.

POTENCY IS SHIPPED, DELIBERATELY. The labeller is told the analogue is more potent and by how much,
because that is how they find the reason; the contract then forbids the sentence from saying it. The
measurement is an input to their judgement, not a withheld answer, so there is no key to leak and
none is held back.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
V6 = os.path.join(HERE, 'v6')


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# Bondi van der Waals radii, enough to say whether a printed contact is tighter than two atoms of
# those elements should sit. The protein atom's element is its PDB atom name's leading character,
# which is exact for the atoms this table can name (N, O, C, S) and never guessed.
_VDW = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'F': 1.47, 'CL': 1.75, 'BR': 1.85,
        'I': 1.98, 'P': 1.80, 'SE': 1.90, 'B': 1.92}


def tight_contacts(table, cap=6, degree=None):
    """Re-present the contact table as the evidence for a crowding or desolvation argument.

    WHY THIS EXISTS. Two thirds of the pairs do not grow -- they delete, swap or flip -- and for
    those the growth block is the wrong evidence entirely. A med-chem review pointed out the right
    evidence is already in the packet and simply not surfaced: the contact rows that sit closer
    than the two elements' van der Waals sum. No new data, no new geometry, just a view.

    THE 2.5 A FLOOR IS NOT A STYLE CHOICE. The contract already tells labellers that anything below
    about 2.5 A is a modelling failure and must not carry an argument. Printing those rows here
    would invite exactly the argument the contract forbids, so they are excluded rather than shown.
    And the block is called TIGHT CONTACTS, never clashes: naming it for the conclusion is the same
    promotion trap rule 4 exists to stop.
    """
    out = []
    for r in table:
        if not r.get('faces') or r.get('dist_A') is None:
            continue
        d = float(r['dist_A'])
        if d < 2.5 or d > 3.4:
            continue
        pel = r['faces'].split('.')[1][0].upper()
        vs = _VDW.get(r['el'].upper(), 1.7) + _VDW.get(pel, 1.7)
        # A DEFICIT THAT ROUNDS TO ZERO IS NOT A TIGHT CONTACT. The filter was `d < vs`, which let
        # through 25 rows across the full build whose printed `short_by_A` is 0.00 -- a contact
        # sitting exactly at the van der Waals sum, shown under a heading that invites a crowding
        # argument. 0.05 A is the smallest deficit worth printing at two decimal places.
        if vs - d < 0.05:
            continue
        # WHICH DIRECTION THE EDIT MOVES THE DEFICIT, as a fact rather than an inference. Two trial
        # labellers and a reviewing chemist each worked this out for themselves and got different
        # answers: replacing a ring nitrogen 2.76 A from a threonine OG1 with CARBON takes the
        # deficit from 0.31 to 0.46 A -- worse, and six labels sold it as relief -- while replacing
        # it with FLUORINE takes it to 0.23 A, better, and there the relief claim is correct. The
        # reviewer marked both wrong. Nobody should be doing this arithmetic by hand, so the sum
        # for each element a chemist might put at that position ships with the row.
        # ONLY ELEMENTS THAT COULD ACTUALLY SIT THERE. The first version priced C/N/O/F/Cl/Br/S
        # for every row regardless of the atom's connectivity, and two trial labels scored zero
        # because of it: the input's para RING NITROGEN is 2.76 A from a threonine OG1, the
        # analogues put F at the para SUBSTITUENT position, and both labellers read `F: 0.23` off
        # this table and argued fluorine fits the tight slot. It cannot -- a ring atom cannot be a
        # halogen; what sits there is the ring CARBON bearing that F, at 0.46, which is worse. An
        # atom with two or more heavy neighbours is in the skeleton and can only become C/N/O/S; a
        # terminal atom can become a halogen.
        deg = (degree or {}).get(r['atom'])
        cands = (('C', 'N', 'O', 'S') if deg is not None and deg >= 2
                 else ('C', 'N', 'O', 'F', 'CL', 'BR', 'S'))
        swaps = {el: round(_VDW[el] + _VDW.get(pel, 1.7) - d, 2) for el in cands}
        out.append({'atom': r['atom'], 'faces': r['faces'], 'dist_A': round(d, 2),
                    'vdw_sum_A': round(vs, 2), 'short_by_A': round(vs - d, 2),
                    'short_by_if_this_atom_became': swaps,
                    'interaction': r['interaction']})
    out.sort(key=lambda x: -x['short_by_A'])
    return out[:cap]


def _at_site(growth, soc, lig_nbr, lig_idx):
    """Targets of the growth rows whose anchor SURVIVES this edit and carries its new atoms.

    THE ANCHOR MUST STILL EXIST IN THE ANALOGUE. The first version accepted any anchor sitting at
    the edit site, and two trial labellers independently found the same falsehood passing clean: a
    whole-group replacement with a net atom gain is indistinguishable, to that test, from growth
    along a surviving vector. In one case the anchor was a carbon of a spiro-decane the edit
    DELETES entirely -- "the new aromatic grows toward ILE372.CG2 one heavy atom away" passed both
    of rule 1c's conditions and the anchor does not exist in the product.

    `site_of_change` already distinguishes the two cases and we were throwing the distinction away:
    an ATTACHMENT POINT is an input atom the analogue KEEPS and now hangs new atoms on, which is
    exactly a growth anchor; a CHANGED atom is one the edit altered or removed, which is not. So
    the anchor must be an attachment point, or be bonded to one and itself unchanged.
    """
    if not growth or lig_nbr is None:
        return []
    atoms = soc or []
    attach = {x['atom'] for x in atoms if x.get('role') == 'ATTACHMENT POINT'}
    changed = {x['atom'] for x in atoms if x.get('role') == 'CHANGED'}
    if not attach:
        return []            # nothing was hung on a surviving atom, so nothing grew from one
    site = attach
    # NO NEIGHBOUR EXPANSION. The first version also admitted atoms BONDED to an attachment
    # point, and a trial labeller showed what that does to the contract's own promise: rule 1c says
    # the list holds rows whose anchor "hangs new atoms on", while the expansion made it rows NEAR
    # the edit -- on one task the listed row's anchor was not in site_of_change.atoms at all. Four
    # or five tasks in that packet would have invited `grown_toward` on a vector nothing grew along.
    # The list now means exactly what it is documented to mean, and `atoms_added_at` says how much.
    return [g['target'] for g in growth if g['anchor_atom'] in site]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cif-dir', default='data/w4_cifs')
    ap.add_argument('--pairs', default='data/w4_pairs/w4_pairs.csv')
    ap.add_argument('--evidence', default='data/pdb_mirror/v7_evidence.jsonl')
    ap.add_argument('--task-dir', required=True)
    ap.add_argument('--max-packets', type=int, default=10000,
                    help='cap on TASKS (pairs), not on pocket files')
    ap.add_argument('--double', type=int, default=1500,
                    help='tasks marked for independent double labelling')
    ap.add_argument('--cap-per-site', type=int, default=2,
                    help='at most this many analogues per edit POSITION within a pocket, highest '
                         'gain first; 0 = no cap. The key is the set of INPUT atoms the edit '
                         'touches, so it records WHERE the edit happened and nothing about WHAT was '
                         'put there: adding Cl, Br or I at one ring carbon gives all three the same '
                         'key. Do NOT set this to 1 on that basis -- those three are three distinct '
                         'design decisions about size, polarisability and halogen bonding, and '
                         'collapsing them discards real SAR. 2 stops one position from consuming a '
                         'packet while keeping a pairwise comparison at every position.')
    ap.add_argument('--cap-per-pocket', type=int, default=12,
                    help='at most this many analogues per pocket, largest gains first; 0 = no cap. '
                         'THE DEFAULT IS NOT A STYLE CHOICE. Uncapped, the walk takes every '
                         'qualifying analogue from each pocket in turn and spends the whole task '
                         'budget on the first few hundred: the first build put 10,000 tasks on 371 '
                         'inputs across 91 targets, a median of 24 analogues per pocket. Those 24 '
                         'are mostly one substituent walk round one ring, so their labels are '
                         'heavily correlated and the effective sample size is a small fraction of '
                         'the task count -- in a dataset whose entire claim is that effect depends '
                         'on pocket, pockets are the axis that must not be starved. At 8 the same '
                         '10,000 tasks span ~1,250 pockets and ~160 targets. It costs the labeller '
                         'more pocket-reading per label, which is the trade being made here.')
    ap.add_argument('--exclude-tasks', default=None,
                    help='JSON list, or a directory of submission/packet files, whose task_ids are '
                         'already labelled and must not appear again. TRANCHE 2 IS NOT A REBUILD: '
                         'the pool has grown (2,054 cofolds -> 3,793) and the per-site cap left '
                         'good analogues on the shelf, so a second batch must subtract what tranche '
                         '1 took rather than re-select from scratch -- otherwise it re-labels the '
                         'same best-gain analogue of every pocket and buys nothing.')
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db',
                    help='only used to look up target pref_name; missing is tolerated')
    ap.add_argument('--min-contacts', type=int, default=10)
    ap.add_argument('--clash-floor', type=float, default=2.2)
    ap.add_argument('--max-dist', type=float, default=4.0)
    ap.add_argument('--shell-dist', type=float, default=0.0,
                    help='if > --max-dist, each packet also carries GROWTH OPPORTUNITIES: up to six '
                         '(anchor ligand atom -> target residue ATOM) rows in the window between the '
                         'two distances, with exit-vector angle, path clearance, how many heavy '
                         'atoms would be needed, and enclosure. This is the w5 change; 0 reproduces '
                         'the 4 A package exactly. It sits at PACKET level because it is a property '
                         'of the input in its pocket, exactly like the contact table -- not of any '
                         'one analogue.')
    ap.add_argument('--seed', type=int, default=20261106)
    ap.add_argument('--shard', type=int, default=0,
                    help='build only jobs whose index mod --n-shards equals this, for running N '
                         'copies in parallel. THE COMMENT ABOVE THE POCKET LOOP CLAIMED THIS WAS '
                         'ALREADY HAPPENING AND IT WAS NOT: the loop is serial, so a 10,000-task '
                         'build ran one core at 99%% while the other fifteen idled, ~14 h for '
                         'tranche 3. Pockets are genuinely independent -- both caps are per-pocket '
                         '(seen_site is created inside the loop) and the only cross-job state is a '
                         'counter and the read-only exclusion set -- so sharding changes nothing '
                         'except who computes what. Pass --max-packets large with a shard and apply '
                         'the task budget when merging, in sorted job order, which reproduces the '
                         'serial selection exactly rather than approximately.')
    ap.add_argument('--n-shards', type=int, default=1)
    a = ap.parse_args()

    import numpy as np
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')

    sys.path.insert(0, os.path.join(ROOT, 'src'))
    ev4 = load_mod(os.path.join(V6, 'evidence_v4.py'), 'ev4')
    w3 = load_mod(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3pp')
    # the growth block is imported, not reimplemented: a second copy of this geometry is how the
    # shipped packets come to disagree with the ones we QA'd
    w5 = load_mod(os.path.join(HERE, 'w4_build_labelling_packets.py'), 'w5growth')

    task_dir = os.path.expanduser(a.task_dir)
    pack_dir = os.path.join(task_dir, 'packets')
    os.makedirs(pack_dir, exist_ok=True)
    os.makedirs(os.path.join(task_dir, 'submissions'), exist_ok=True)

    # targets with a deposited structure -> pose_source is a crystal-backed pocket for calibration
    cryst = set()
    if os.path.exists(a.evidence):
        with open(a.evidence) as fh:
            for line in fh:
                try:
                    cryst.add(json.loads(line)['target'])
                except Exception:
                    pass

    # Target NAMES, so the packet matches what the model's prompt is given. Missing is tolerated and
    # left as null rather than faked: a wrong protein name is worse than no name.
    tgt_names = {}
    if os.path.exists(a.chembl_db):
        import sqlite3
        con = sqlite3.connect(a.chembl_db)
        for cid, nm in con.execute('SELECT chembl_id, pref_name FROM target_dictionary'):
            if nm:
                tgt_names[cid] = nm
        con.close()
    print('target names available %d' % len(tgt_names))

    # task_ids already spent, so tranche 2 subtracts tranche 1 instead of re-selecting over it
    spent = set()
    if a.exclude_tasks:
        ex = os.path.expanduser(a.exclude_tasks)
        if os.path.isdir(ex):
            import glob as _g
            for _f in _g.glob(os.path.join(ex, '*.json')):
                try:
                    _d = json.load(open(_f))
                except ValueError:
                    continue
                for _t in (_d.get('tasks', []) if isinstance(_d, dict) else _d):
                    if isinstance(_t, dict) and _t.get('task_id'):
                        spent.add(_t['task_id'])
        else:
            spent = set(json.load(open(ex)))
        print('excluding %d already-labelled task(s)' % len(spent))

    pairs = pd.read_csv(a.pairs)
    pairs['job'] = pairs.anchor_id + '__' + pairs.target_chembl_id
    by_job = {k: v for k, v in pairs.groupby('job')}

    cifs = {}
    for d, _, fs in os.walk(a.cif_dir):
        for f in fs:
            if f.endswith('_model_0.cif'):
                cifs[f[:-len('_model_0.cif')]] = os.path.join(d, f)
    print('cofolds on disk %d ; pair rows %d' % (len(cifs), len(pairs)))

    rng = np.random.default_rng(a.seed)
    shadow = open(os.path.join(task_dir, '..', 'w5_growth_shadow.jsonl'), 'w')
    tally = {k: 0 for k in ('pocket files', 'tasks', 'reject clash', 'reject few contacts',
                            'reject atom-order mismatch', 'reject no queue row', 'mcs failures',
                            'skip duplicate edit site', 'skip already labelled',
                            'packets with growth rows', 'growth rows emitted')}
    rows = []
    n_tasks = 0

    # MCS dominates the runtime (one per pair, ~24 pairs a pocket), and the pockets are independent,
    # so the pocket loop is farmed out. A 5 s MCS timeout on 10,000 pairs is hours of wall clock for
    # work that is embarrassingly parallel; 1 s is ample for same-series pairs at Tanimoto >= 0.6.
    jobs = sorted(cifs)
    if a.n_shards > 1:
        jobs = [j for i, j in enumerate(jobs) if i % a.n_shards == a.shard]
        print('shard %d/%d: %d of %d jobs' % (a.shard, a.n_shards, len(jobs), len(cifs)))
    for job in jobs:
        if n_tasks >= a.max_packets:
            break
        grp = by_job.get(job)
        if grp is None:
            tally['reject no queue row'] += 1
            continue
        try:
            prot, lig = w3.read_cofold(cifs[job])
        except Exception:
            tally['reject no queue row'] += 1
            continue
        if not prot or not lig:
            tally['reject no queue row'] += 1
            continue

        anchor_smiles = grp.iloc[0].anchor_smiles
        A = Chem.MolFromSmiles(anchor_smiles)
        # The mapping that site_of_change depends on: mmCIF ligand order == SMILES atom order.
        if A is None or A.GetNumAtoms() != len(lig) or \
           [x.GetSymbol() for x in A.GetAtoms()] != [L['el'] for L in lig]:
            tally['reject atom-order mismatch'] += 1
            continue

        lig_degree = {lig[i]['name']: A.GetAtomWithIdx(i).GetDegree()
                      for i in range(min(len(lig), A.GetNumAtoms()))}

        # ---- the contact table, and the pocket size, measured separately (see note in builder) ----
        lxyz = np.asarray([L['xyz'] for L in lig])
        residues = set()
        for P in prot:
            if float(np.min(np.linalg.norm(lxyz - np.asarray(P['xyz']), axis=1))) <= a.max_dist:
                residues.add('%s%s' % (P['res'], P['rn']))

        table, closest, per_atom_d = [], 1e9, {}
        for i, L in enumerate(lig):
            best, bd = w3.nearest(L, prot)
            per_atom_d[i] = bd
            if bd < closest:
                closest = bd
            if best is None or bd > a.max_dist:
                table.append({'atom': L['name'], 'el': L['el'], 'faces': None, 'chain': None,
                              'dist_A': None, 'angle_deg': None,
                              'interaction': 'no contact within %.1f A' % a.max_dist})
                continue
            typ, ang = ev4.type_contact(L['el'], best, bd)
            table.append({'atom': L['name'], 'el': L['el'],
                          'faces': '%s%s.%s' % (best['res'], best['rn'], best['name']),
                          'chain': best['chain'], 'dist_A': round(bd, 2),
                          'angle_deg': ang, 'interaction': typ})

        if closest < a.clash_floor:
            tally['reject clash'] += 1
            continue
        if len(residues) < a.min_contacts:
            tally['reject few contacts'] += 1
            continue

        growth, growth_supp, lig_nbr, lig_idx = [], {}, None, {}
        if a.shell_dist > a.max_dist:
            # hydrogen counts from the INPUT SMILES, index-aligned to the cif ligand order that
            # was verified above. This is what makes `anchor_kind` chemically true rather than
            # merely geometric.
            hcount = [x.GetTotalNumHs() for x in A.GetAtoms()]
            growth, supp, capped = w5.growth_rows(lig, prot, lxyz, a.max_dist, a.shell_dist, np,
                                                  hcount=hcount)
            growth_supp = dict(supp)
            # adjacency and a name->index map, so each TASK can be told which growth rows sit at
            # ITS edit site. Without this the block is edit-invariant: 3,992 distinct blocks over
            # 20,978 packets, 96.1% of them shared with a sibling analogue of the same input. A
            # med-chem review called that correctly -- an identical six-row menu cannot be evidence
            # for this edit over its siblings. The contact table had the same problem and w4 solved
            # it with site_of_change; this is the same fix applied to the shell.
            lig_nbr = w5.lig_neighbours(lig, lxyz, np)
            lig_idx = {L['name']: i for i, L in enumerate(lig)}
            # the shadow record: reachable rows the cap dropped, plus every residue name in the
            # 4-7 A window, so a groundedness measure can tell "reachable but capped" from
            # "invented". It is written OUTSIDE the packet directory and never handed out.
            shadow.write(json.dumps({
                'packet_id': job,
                'cap': 6,
                'ranking': 'polar/S first, then atoms_needed, then exit-vector angle',
                'shipped': [g['target'] for g in growth],
                'reachable_but_capped': [{k: v for k, v in g.items()} for g in capped],
                'shell_residues_4_7A': sorted({
                    '%s%s' % (P['res'], P['rn']) for P in prot
                    if a.max_dist < float(np.min(np.linalg.norm(lxyz - np.asarray(P['xyz']),
                                                                axis=1))) <= a.shell_dist}),
            }) + '\n')
            tally['packets with growth rows'] += 1 if growth else 0
            tally['growth rows emitted'] += len(growth)

        g = grp.sort_values('gain', ascending=False)

        tasks = []
        # HOW THE TASK BUDGET IS SPREAD OVER POCKETS. Uncapped, the walk takes every qualifying
        # analogue from each pocket in turn, so the first 10,000-task build spent its whole budget on
        # 387 pockets: 371 input molecules across 91 targets, a median of 24 analogues each, landing
        # on a median of 9 distinct positions and touching only 5 pocket residues between them. For a
        # dataset whose claim is that an edit's effect depends on the pocket, pockets are the axis
        # that must not be starved -- 24 analogues of one binder are far less informative than 24
        # different binding sites, and their labels are correlated besides.
        #
        # Two caps, because two different things are being limited. cap_per_site bounds how many
        # analogues may share one edit POSITION, which stops a long halogen or alkyl walk at a single
        # ring carbon from consuming the packet; it is not a claim that those analogues are
        # equivalent, which is why the default is 2 and not 1 (see the flag's help). cap_per_pocket
        # bounds the packet outright. At 2 and 12 the same 10,000 tasks span ~990 pockets with ~7
        # distinct positions each. Position is only known after the MCS, so this is a post-filter and
        # saves no MCS time; it spends the labelling budget better, which is the point.
        seen_site = {}
        for _, r in g.iterrows():
            B = Chem.MolFromSmiles(r.analogue_smiles)
            if B is None:
                tally['mcs failures'] += 1
                continue
            try:
                mcs = rdFMCS.FindMCS([A, B], timeout=1, ringMatchesRingOnly=True,
                                     maximizeBonds=False)
                core = Chem.MolFromSmarts(mcs.smartsString) if mcs.smartsString else None
                mA = A.GetSubstructMatch(core) if core else ()
                mB = B.GetSubstructMatch(core) if core else ()
            except Exception:
                tally['mcs failures'] += 1
                continue
            keep = set(mA)
            # CHANGED: an input atom the analogue does not have.
            changed = [i for i in range(A.GetNumAtoms()) if i not in keep]
            # ATTACHMENT POINT: an input atom the analogue KEEPS but now carries new atoms on. A
            # pure addition changes no input atom at all, so `changed` is empty for it and a site
            # built from `changed` alone would tell the labeller the edit touches nothing -- which
            # is how a two-chlorine addition came back as `n_input_atoms_changed: 0`. The attachment
            # point is where that edit actually happens, and it is the row whose contact the new
            # group is grown from.
            b2a = {b: mA[k] for k, b in enumerate(mB)} if mA and mB else {}
            newB = [j for j in range(B.GetNumAtoms()) if j not in set(mB)]
            attach = []
            for j in newB:
                for nb in B.GetAtomWithIdx(j).GetNeighbors():
                    k = nb.GetIdx()
                    if k in b2a and b2a[k] not in attach:
                        attach.append(b2a[k])
            # STEREOCHEMISTRY, WHICH THE MCS CANNOT SEE. The match is over the molecular GRAPH, so
            # an inversion at a conserved centre changes no atom and adds none: `site_of_change`
            # reports nothing and the labeller is told the edit touches nothing. A med-chem reviewer
            # scoring the trial labels found the consequence -- the input is the R epimer and every
            # analogue that keeps that centre is S, and the labellers named the inversion only on
            # the one task where the packet gave them nothing else to say. 13 of 33 trial tasks and
            # 17 of 120 differ in CIP codes with no field mentioning it. CIP codes are compared here
            # directly, per conserved atom, and reported in the labeller's own atom names.
            Chem.AssignStereochemistry(A, cleanIt=True, force=True, flagPossibleStereoCenters=True)
            Chem.AssignStereochemistry(B, cleanIt=True, force=True, flagPossibleStereoCenters=True)
            a2b = {v: k for k, v in b2a.items()}
            stereo = []
            for i in range(A.GetNumAtoms()):
                ai = A.GetAtomWithIdx(i)
                ca = ai.GetPropsAsDict().get('_CIPCode') if ai.HasProp('_CIPCode') else None
                j = a2b.get(i)
                cb = None
                if j is not None:
                    bj = B.GetAtomWithIdx(j)
                    cb = bj.GetPropsAsDict().get('_CIPCode') if bj.HasProp('_CIPCode') else None
                if j is not None and ca != cb:
                    # IS IT AN INVERSION OR JUST A RELABEL? A trial labeller pointed out that a
                    # CIP descriptor can flip because the centre inverted OR because the
                    # substituents around it changed and re-ranked, and the field gave them no way
                    # to tell -- they checked first-shell priorities by hand. If every neighbour of
                    # the centre maps through the match to a neighbour of the same element, the
                    # surroundings are intact and a flipped descriptor means a real inversion.
                    nb_a = sorted(n.GetSymbol() for n in A.GetAtomWithIdx(i).GetNeighbors())
                    nb_b = sorted(n.GetSymbol() for n in B.GetAtomWithIdx(j).GetNeighbors())
                    mapped = all(a2b.get(n.GetIdx()) is not None
                                 for n in A.GetAtomWithIdx(i).GetNeighbors())
                    same_env = (nb_a == nb_b) and mapped
                    stereo.append({'atom': lig[i]['name'],
                                   'input': ca, 'analogue': cb,
                                   'what': ('inverted' if ca and cb else
                                            'lost' if ca and not cb else 'gained'),
                                   'substituents_unchanged': bool(same_env),
                                   'is_cip_relabelling': bool(ca and cb and not same_env),
                                   'read_as': ('the atoms bonded to this centre are the same '
                                               'elements and all map across, so a flipped '
                                               'descriptor is an inversion here -- what hangs '
                                               'further out may still differ'
                                               if same_env and ca and cb else
                                               'the descriptor moved, but the groups around this '
                                               'centre also changed, so this may be re-ranking '
                                               'rather than inversion' if ca and cb else
                                               'the centre is no longer defined' if ca else
                                               'a new centre')})
            site = sorted(set(changed) | set(attach))
            # HOW MANY NEW ATOMS EACH ANCHOR ACTUALLY CARRIES. `n_atoms_added_to_input` is a count
            # over the whole edit, and a trial labeller showed what that lets through: a pure
            # nitrogen walk (4-pyridyl to 2-pyridyl) remaps three atoms and adds nothing to any
            # anchor, yet `grown_toward` passed because 3 >= the 2 atoms the shelf needed. The reach
            # test has to be local. Each connected island of new atoms is attributed to the input
            # atom(s) it hangs from, walking the ANALOGUE's bonds and never crossing into the
            # conserved core.
            _newset = set(newB)
            added_at, spliced = {}, {}
            _unseen = set(newB)
            while _unseen:
                _stack = [_unseen.pop()]
                comp, roots = [], set()
                while _stack:
                    j = _stack.pop()
                    comp.append(j)
                    for nb in B.GetAtomWithIdx(j).GetNeighbors():
                        k = nb.GetIdx()
                        if k in _newset and k in _unseen:
                            _unseen.discard(k)
                            _stack.append(k)
                        elif k in b2a:
                            roots.add(b2a[k])
                # A PENDANT GROUP IS GROWTH; A RING OR LINKER REPLACEMENT IS NOT. An island of
                # new atoms bonded to TWO OR MORE conserved atoms is spliced into the skeleton --
                # a heteroaryl swap, a ring contraction, a different linker -- and it did not grow
                # out along any single anchor's vector. Attributing its whole size to each root is
                # what made a lactam-ring ethyl plus a heteroaryl fluorine read as "two new atoms
                # on C8", which is the exact false `grown_toward` a trial labeller got past the
                # gate. Only a one-rooted island counts, and it counts for that root alone.
                if len(roots) == 1:
                    i = next(iter(roots))
                    added_at[lig[i]['name']] = added_at.get(lig[i]['name'], 0) + len(comp)
                else:
                    spliced[len(comp)] = sorted(lig[i]['name'] for i in roots)
            def _row(i, role):
                return {'atom': lig[i]['name'], 'el': lig[i]['el'], 'role': role,
                        'faces': table[i]['faces'], 'dist_A': table[i]['dist_A'],
                        'interaction': table[i]['interaction']}
            soc = ([_row(i, 'CHANGED') for i in changed] +
                   [_row(i, 'ATTACHMENT POINT') for i in attach if i not in set(changed)])
            in_contact = bool(site) and min(per_atom_d[i] for i in site) <= a.max_dist

            # HOW MANY SEPARATE PLACES THIS EDIT TOUCHES, and from that the task's own word budget.
            # Connected components of the touched input atoms, walked through the INPUT's bonds: two
            # atoms in the same ring substituent are one site, a methyl at one end and a fluorine at
            # the other are two. Measured on this batch: 53.7% of tasks touch one site, 33.2% two,
            # 9.4% three, 2.3% four or more. That distribution is why the word budget cannot be one
            # constant. Rule 10 requires every change to be NAMED before any of it is reasoned
            # about, so a flat cap that fits a methyl->ethyl forces a four-site edit to choose
            # between obeying rule 10 and obeying the cap -- and the previous contract's flat 35
            # demonstrably bound: across 18,119 labels the longest reached 33.
            _S = set(site)
            _seen, _sites = set(), 0
            for _i in site:
                if _i in _seen:
                    continue
                _sites += 1
                _st = [_i]
                while _st:
                    _j = _st.pop()
                    if _j in _seen:
                        continue
                    _seen.add(_j)
                    for _nb in A.GetAtomWithIdx(_j).GetNeighbors():
                        if _nb.GetIdx() in _S and _nb.GetIdx() not in _seen:
                            _st.append(_nb.GetIdx())
            # 80 buys an anchor, the change, and why the trade is worth making here; each further
            # site adds one more change to disclose, not another whole argument, hence +20 not +70.
            word_max = min(80 + 20 * max(_sites - 1, 0), 130)

            if ('%s::%s' % (job, r.analogue_id)) in spent:
                tally['skip already labelled'] += 1
                continue

            # g is sorted by descending gain, so the first analogue reaching a site is its best one.
            sig = tuple(site)
            if a.cap_per_site and seen_site.get(sig, 0) >= a.cap_per_site:
                tally['skip duplicate edit site'] += 1
                continue
            seen_site[sig] = seen_site.get(sig, 0) + 1

            tasks.append({
                'task_id': '%s::%s' % (job, r.analogue_id),
                'analogue_smiles': r.analogue_smiles,
                'analogue_chembl_id': r.analogue_id,
                'potency_gain_log': round(float(r.gain), 2),
                'delta_lipe': round(float(r.dlipe), 2),
                'delta_clogp': round(float(r.dclogp), 2),
                'delta_heavy_atoms': int(r.dhac),
                # `tanimoto` is NOT shipped. It was, and it had no job: both SMILES are in front of
                # the labeller, so a similarity scalar tells a chemist nothing they cannot see, and
                # it is the number most likely to be misread as a measure of how big the edit is.
                'n_edit_sites': _sites,
                'word_budget': {'min': 40, 'max': word_max},
                'site_of_change': {
                    'n_input_atoms_changed': len(changed),
                    'n_atoms_added_to_input': len(newB),
                    'n_site_rows': len(soc),
                    'edit_site_in_contact': in_contact,
                    # WHEN THIS FIELD IS LYING, SAY SO. The MCS is run with ringMatchesRingOnly, so
                    # it can map one saturated ring onto a different saturated ring of the same
                    # size and report that nothing changed. An adversarial reviewer found the case:
                    # a spiro[4.5]decane to tetrahydroisoquinoline swap ships 0 changed, 0 added, 0
                    # sites. The contract calls site_of_change "the field to read first", so a
                    # silent zero is the worst possible failure -- it tells the labeller the edit
                    # touches nothing. If the two graphs differ but the MCS found no difference,
                    # the field is unresolved and the labeller is told to work from the SMILES.
                    'unresolved': bool(not changed and not newB and
                                       Chem.MolToSmiles(Chem.MolFromSmiles(
                                           Chem.MolToSmiles(A, isomericSmiles=False)))
                                       != Chem.MolToSmiles(Chem.MolFromSmiles(
                                           Chem.MolToSmiles(B, isomericSmiles=False)))),
                    'atoms': soc,
                },
                # Two labels in the trial miscounted this by hand -- "one rotatable bond is removed"
                # for a net zero, "three" for a net two -- so it is measured rather than estimated.
                'delta_rotatable_bonds': (rdMolDescriptors.CalcNumRotatableBonds(B)
                                          - rdMolDescriptors.CalcNumRotatableBonds(A)),
                'analogue_formula': rdMolDescriptors.CalcMolFormula(B),
                # NO GATE, DELIBERATELY. An earlier version shipped `growth_citable` -- net
                # heavy-atom gain AND a linked row -- and would have had the checker reject a
                # shell citation outside it. That is the wrong instrument twice over. The prompt
                # the model sees must be identical for every molecule, or the presence of the
                # block becomes a signal about the edit; and deciding when a growth row is the
                # real reason is exactly the judgement we are paying chemists for and want the
                # model to learn from the labels. So every packet carries the whole block, and
                # the only thing enforced is that a cited row is named with its anchor atom.
                # WHICH GROWTH ROWS BELONG TO THIS EDIT. A row qualifies when its anchor atom is
                # one the edit touched, or is bonded to one: that is what makes the row a statement
                # about this analogue rather than about the pocket. Everything else in the block
                # stays visible as site context, and the contract forbids citing it as the reason.
                'growth_rows_at_edit_site': _at_site(growth, soc, lig_nbr, lig_idx),
                'atoms_added_at': added_at,
                'stereo_change': stereo,
                # Centres that are UNDEFINED in either structure. A reviewing chemist noted that
                # nothing in the packet mentions the input's own unspecified centre, and no label
                # noticed it -- an undefined centre means a mixture, and only one epimer can make
                # the contact a label might reason from.
                'undefined_centres': {
                    'input': [lig[i]['name'] for i in range(A.GetNumAtoms())
                              if i < len(lig) and A.GetAtomWithIdx(i).HasProp('_ChiralityPossible')
                              and not A.GetAtomWithIdx(i).HasProp('_CIPCode')],
                    'analogue_count': sum(1 for x in B.GetAtoms()
                                          if x.HasProp('_ChiralityPossible')
                                          and not x.HasProp('_CIPCode')),
                },
                # WHICH TIGHT CONTACTS THIS EDIT REPLACES THE ATOM OF. A reviewing chemist asked
                # for the deficit to be printed for the element the analogue actually places at
                # that position. The match cannot supply that -- a changed atom has no counterpart
                # to read an element from -- but it can say that the atom is being replaced AT ALL,
                # which is the fact both broken labels missed: they priced fluorine at a ring site
                # their own edit fills with carbon. Paired with the connectivity restriction on the
                # deficit table, the error is now blocked twice.
                'tight_contacts_whose_atom_this_edit_replaces': sorted(
                    {t['faces'] for t in tight_contacts(table, degree=lig_degree)
                     if t['atom'] in {lig[i]['name'] for i in changed}}),
                # `tight_contacts_at_edit_site` was dropped here: it shipped bare residue
                # strings that duplicated the block, and across 33 reviewed labels not one used it.
                # The rows themselves carry the ligand atom, which is what a labeller matches
                # against site_of_change.
            })
            n_tasks += 1
            if n_tasks >= a.max_packets:
                break
            if a.cap_per_pocket and len(tasks) >= a.cap_per_pocket:
                break
        if not tasks:
            continue

        tgt = grp.iloc[0].target_chembl_id
        packet = {
            'packet_id': job,
            'target_chembl_id': tgt,
            # The MODEL's prompt opens `TARGET: <name>` (build_w3_pocket_prompts.py), so the target's
            # identity is a model input, not a labeller privilege -- shipping only the ChEMBL ID left
            # the labeller reasoning from less than the model will have. Both are shipped so they
            # match. `closest_contact_A` is NOT shipped: it was exactly min(dist_A) over the table in
            # 1,172 of 1,172 packets, and a derived field in a hand-labelling spec is a liability --
            # the day it disagrees with the table the labeller has to pick one, and rule 1b only
            # accepts table values.
            'target_name': tgt_names.get(tgt),
            'pose_source': 'cofold',
            'target_has_deposited_structure': bool(tgt in cryst) or any(
                t in cryst for t in [tgt]),
            'input_chembl_id': grp.iloc[0].anchor_id,
            'input_smiles': anchor_smiles,
            'input_formula': rdMolDescriptors.CalcMolFormula(A),
            'input_rotatable_bonds': rdMolDescriptors.CalcNumRotatableBonds(A),
            'n_contact_residues': len(residues),
            'pocket_contacts': table,
            # GROWTH OPPORTUNITIES sits beside the contact table, at packet level, because it
            # describes the same object: this input, in this pocket. It says where a group COULD be
            # added, not where one was -- so it is evidence about the site, not a hint about any
            # analogue, and the contract has to stop a labeller reading it as the latter.
            'growth_opportunities': growth,
            'tight_contacts': tight_contacts(table, degree=lig_degree),
            'growth_window_A': [a.max_dist, a.shell_dist] if a.shell_dist > a.max_dist else None,
            'growth_suppressed': growth_supp,
            'assay_id': int(grp.iloc[0].assay_id_a) if grp.iloc[0].assay_id_a == grp.iloc[0].assay_id_a else None,
            'doc_type': grp.iloc[0].doc_type,
            'tasks': tasks,
        }
        # internal ranking fields (leading underscore) never ship: they are what the review
        # deleted -- a constant verdict, a never-True flag, and a clearance number that reads as
        # BLOCKED to a chemist while the row asserts the opposite.
        packet['growth_opportunities'] = [{k: v for k, v in g.items() if not k.startswith('_')}
                                          for g in packet['growth_opportunities']]
        with open(os.path.join(pack_dir, '%s.json' % job), 'w') as fh:
            json.dump(packet, fh, indent=1)
        tally['pocket files'] += 1
        tally['tasks'] += len(tasks)
        rows.append({'packet_id': job, 'target': tgt, 'n_tasks': len(tasks),
                     'n_contact_residues': len(residues),
                     'median_gain': round(float(g.gain.median()), 2),
                     'pose_source': 'cofold'})

    # ---- double-labelling assignment: whole pocket files, so both labellers see the same site ----
    rows.sort(key=lambda r: -r['n_tasks'])
    want, got = a.double, 0
    order = list(range(len(rows)))
    rng.shuffle(order)
    dbl = set()
    for i in order:
        if got >= want:
            break
        dbl.add(rows[i]['packet_id'])
        got += rows[i]['n_tasks']
    for r in rows:
        r['double'] = 'true' if r['packet_id'] in dbl else 'false'

    with open(os.path.join(task_dir, 'ASSIGNMENTS.tsv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, delimiter='\t',
                           fieldnames=['packet_id', 'target', 'n_tasks', 'n_contact_residues',
                                       'median_gain', 'pose_source', 'double'])
        w.writeheader()
        for r in sorted(rows, key=lambda x: (-x['n_tasks'], x['packet_id'])):
            w.writerow(r)

    json.dump({'tally': tally, 'n_double_tasks': got, 'args': vars(a)},
              open(os.path.join(task_dir, 'BUILD.json'), 'w'), indent=1)

    print()
    for k, v in tally.items():
        print('  %-28s %6d' % (k, v))
    print('\n  double-labelled tasks        %6d across %d pocket files' % (got, len(dbl)))
    print('  wrote %s' % pack_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
