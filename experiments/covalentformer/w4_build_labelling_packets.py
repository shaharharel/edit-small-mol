#!/usr/bin/env python
"""Turn finished W4 cofolds into intent-labelling packets, one per DIRECTED pair.

    python experiments/covalentformer/w4_build_labelling_packets.py \
        --cif-dir data/w4_cifs --out data/w4_pairs/w4_packets.jsonl

WHAT A PACKET IS, AND WHY IT DIFFERS FROM EVERY EARLIER ROUND. The labeller sees the WEAKER
compound, its measured pocket contacts, the STRONGER compound, and the measured potency difference
between them in a single assay. They write why a chemist would have made that change. Earlier
crystal rounds could not ask this: their direction was a coin flip, so the brief correctly forbade
writing intent and the corpus carried it on 0.04% of sentences. Here direction is a measured
within-assay delta, so the question is answerable from the evidence shown.

The analogue and the delta are INPUTS here, not a withheld answer -- the labeller's output is the
intent sentence. That is why both appear in the packet, and it does not violate the rule against
shipping answer keys in a task folder: there is no multiple choice to leak.

CONTACT TYPING IS BORROWED, NOT REIMPLEMENTED. Rows come from `evidence_v4.type_contact` through
`build_w3_pocket_prompts.read_cofold`, the same path the adapter's own training rows were built
with. Re-deriving the table here would produce prompts in a dialect the model never saw, and the
interaction vocabulary (salt bridges, metal rules, backbone exclusions) is precisely where a
re-implementation would drift.

TWO STRUCTURAL REJECTS, BOTH MEASURED RATHER THAN ASSUMED:
  * fewer than --min-contacts residues within 4.0 A means there is no pocket to describe. An
    unconstrained cofold can park a ligand on the surface, and the resulting table reads perfectly
    while meaning nothing -- the failure that is worse than a crash.
  * any protein-ligand heavy-atom pair closer than --clash-floor is a steric clash, not a contact.
    The QA pass found a pose at 1.71 A; a labeller shown that row would be asked to rationalise an
    impossibility.

Rejects are counted and written to a side file, never silently dropped, because the reject RATE is
itself the quality statement about this cofold batch.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
V6 = os.path.join(HERE, 'v6')


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m



# covalent radii, enough to decide "is this a bond" from coordinates alone
_RCOV = {'C': 0.76, 'N': 0.71, 'O': 0.66, 'S': 1.05, 'F': 0.57, 'CL': 1.02, 'BR': 1.20,
         'I': 1.39, 'P': 1.07, 'B': 0.84, 'SE': 1.20}
_MAX_HEAVY = {'C': 4, 'N': 3, 'O': 2, 'S': 2, 'P': 4, 'B': 3}
_MONOVALENT = {'F', 'CL', 'BR', 'I'}

# WHICH PROTEIN ATOM A CHEMIST ACTUALLY GROWS TOWARD. The first pass ranked every atom of every
# shell residue and handed back rows like `ASP168.CG` -- the carboxylate STEM. The med chemist's
# objection was exact: "I grow toward GLU166.OE2, not GLU166.CB". A stem carbon is never the thing
# you are reaching for; it is merely the nearest atom of a residue whose business end points
# elsewhere, and a row naming it sends the labeller at the wrong vector. So the target set is
# restricted per residue to the atoms that can actually receive an interaction: backbone N and O,
# side-chain polar atoms, and for the hydrophobic residues the TERMINAL carbons that line a
# subpocket. CA, C and the side-chain stems are excluded outright.
_BACKBONE_TARGETS = {'N', 'O', 'OXT'}
_SIDECHAIN_TARGETS = {
    'ASP': {'OD1', 'OD2'}, 'GLU': {'OE1', 'OE2'},
    'ASN': {'OD1', 'ND2'}, 'GLN': {'OE1', 'NE2'},
    'LYS': {'NZ'}, 'ARG': {'NE', 'NH1', 'NH2'},
    'HIS': {'ND1', 'NE2', 'CE1', 'CD2'},
    'SER': {'OG'}, 'THR': {'OG1', 'CG2'}, 'TYR': {'OH', 'CE1', 'CE2', 'CZ'},
    'TRP': {'NE1', 'CZ2', 'CZ3', 'CH2'}, 'CYS': {'SG'}, 'MET': {'SD', 'CE'},
    'PHE': {'CD1', 'CD2', 'CE1', 'CE2', 'CZ'},
    'LEU': {'CD1', 'CD2'}, 'ILE': {'CD1', 'CG2'}, 'VAL': {'CG1', 'CG2'},
    'ALA': {'CB'}, 'PRO': {'CG'}, 'GLY': set(),
}
# how close the grown atom has to end up to count as having reached the target
_CONTACT_REACH = {'N': 3.0, 'O': 3.0, 'S': 3.6, 'C': 3.9}


def is_target_atom(res, name):
    return name in _BACKBONE_TARGETS or name in _SIDECHAIN_TARGETS.get(res.upper(), set())


def atoms_needed(d, target_el):
    """Smallest number of added heavy atoms whose last atom lands in contact range of the target.

    A chain of n atoms hung off the anchor reaches about 1.5 A for the first bond and ~1.25 A per
    further atom once the zig-zag is projected onto the vector; the last atom then does not have to
    touch the target, only to sit at interaction distance from it. The old `ceil((d-1.5)/1.3)`
    ignored that last term and so asked for three atoms across the 5.5-6.5 A band where a chemist
    hangs two -- a -CH2-OH reaches an H-bond acceptor at 5.75 A.
    """
    reach_needed = d - _CONTACT_REACH.get(target_el.upper(), 3.9) + 0.3   # 0.3 A of slack
    for n in range(1, 9):
        if 1.5 + 1.25 * (n - 1) >= reach_needed:
            return n
    return 9


def lig_neighbours(lig, lxyz, np):
    """Ligand connectivity from coordinates. Shared with the package builder, which needs the same
    adjacency to decide whether a growth row's anchor sits at the edit site -- a second copy of this
    rule would let the two disagree about which atoms are bonded."""
    nbr = [[] for _ in lig]
    for i in range(len(lig)):
        for j in range(i + 1, len(lig)):
            ri = _RCOV.get(lig[i]['el'].upper(), 0.8)
            rj = _RCOV.get(lig[j]['el'].upper(), 0.8)
            if float(np.linalg.norm(lxyz[i] - lxyz[j])) < (ri + rj) * 1.3:
                nbr[i].append(j)
                nbr[j].append(i)
    return nbr


def growth_rows(lig, prot, lxyz, near_cut, far_cut, np, hcount=None):
    """One row per (anchor ligand atom -> target protein atom) that a 1-2 atom edit could reach.

    Anchors are heavy atoms that still carry a hydrogen (fewer heavy neighbours than their element
    allows) PLUS terminal monovalent substituents -- F, Cl, Br, I and one-neighbour O/N -- which a
    chemist replaces rather than adds to. Dropping the latter would discard the commonest growth
    handle in a real series: a halogen pointing straight at the residue you want.
    """
    import math
    P = np.asarray([p['xyz'] for p in prot])
    L = lxyz
    nbr = lig_neighbours(lig, L, np)

    anchors = []
    supp_pre = collections.Counter()
    # REAL VALENCE, NOT GEOMETRY, WHEN WE CAN HAVE IT. `hcount[i]` is the hydrogen count RDKit
    # assigns atom i of the INPUT SMILES, and the caller has already verified that the mmCIF ligand
    # order is the SMILES atom order, so the mapping is sound. Counting heavy neighbours alone gets
    # the chemistry wrong in a way a trial labeller caught immediately: a pyridine ring nitrogen has
    # two heavy neighbours out of a possible three, so it reads as having a free valence, when what
    # it actually has is a lone pair -- you cannot hang a neutral substituent off it. The same test
    # keeps the cases that ARE real: a pyrrole or triazole N-H has a hydrogen and N-alkylation is
    # an everyday edit. Without hcount we fall back to the geometric rule and say so.
    for i, Lat in enumerate(lig):
        el = Lat['el'].upper()
        n = len(nbr[i])
        if n == 1 and (el in _MONOVALENT or el in ('O', 'N')):
            # A TERMINAL O OR N IS NOT AUTOMATICALLY REPLACEABLE. One heavy neighbour is also what a
            # carbonyl, sulfonyl or nitrile atom has, because it is DOUBLE or TRIPLE bonded to that
            # neighbour -- and a chemist cannot swap a ketone oxygen for a side chain. A med-chem
            # review caught this: 89.8% of the `replace O` rows in a 400-input sample pointed at a
            # carbonyl (73.1%) or a sulfonyl/sulfoxide oxygen (16.7%), and only 10.2% at a hydroxyl.
            # Bond length separates them without needing bond orders we do not have: C=O is ~1.23 A
            # against ~1.43 A for C-OH, and anything hung off sulfur in this set is S=O.
            j = nbr[i][0]
            d1 = float(np.linalg.norm(L[i] - L[j]))
            if el in ('O', 'N') and hcount is not None and i < len(hcount):
                if hcount[i] == 0:
                    supp_pre['terminal O/N with no hydrogen to replace'] += 1
                    continue
            elif el in ('O', 'N'):
                if lig[j]['el'].upper() == 'S':
                    supp_pre['terminal O/N double-bonded to S'] += 1
                    continue
                if d1 < (1.33 if el == 'O' else 1.28):
                    supp_pre['terminal O/N double or triple bonded'] += 1
                    continue
            anchors.append((i, 'replace %s' % Lat['el'], L[i] - L[nbr[i][0]]))
        elif (hcount[i] > 0) if (hcount is not None and i < len(hcount)) \
                else n < _MAX_HEAVY.get(el, 0):
            # a hydrogen to replace: the move is to ADD, vector = away from the mean of neighbours
            if n == 0:
                continue
            v = L[i] - np.mean(L[nbr[i]], axis=0)
            anchors.append((i, 'free %s' % Lat['el'], v))
    if not anchors:
        return [], supp_pre, []

    best, supp = {}, collections.Counter(supp_pre)
    for pj, Pat in enumerate(prot):
        if not is_target_atom(Pat['res'], Pat['name']):
            continue
        d_all = np.linalg.norm(L - P[pj], axis=1)
        if float(d_all.min()) <= near_cut or float(d_all.min()) > far_cut:
            continue                                   # already touching, or out of reach
        # ONE ROW PER RESIDUE, not per atom: a phenylalanine offers five terminal carbons and a
        # tyrosine four, and five rows naming the same ring is one opportunity padded out to five.
        key = '%s%s' % (Pat['res'], Pat['rn'])
        label = '%s%s.%s' % (Pat['res'], Pat['rn'], Pat['name'])
        for i, kind, vec in anchors:
            d = float(np.linalg.norm(P[pj] - L[i]))
            if d <= near_cut or d > far_cut:
                continue
            to = P[pj] - L[i]
            nv = float(np.linalg.norm(vec)); nt = float(np.linalg.norm(to))
            if nv < 1e-6 or nt < 1e-6:
                continue
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(vec, to)) / (nv * nt)))))
            # Path clearance: sample the MIDDLE of the segment only, and ignore the two ends'
            # own chemistry. The first version sampled from the anchor outward against every other
            # atom, so the anchor's own bonded neighbours -- 1.5 A away by definition -- put every
            # single row under the 2.6 A floor and 100% of rows came back BLOCKED. The same applies
            # at the far end, where the target's own residue surrounds it.
            steps = max(2, int(d))
            clear = 9.9
            skip_l = set(nbr[i]) | {i}
            same_res = np.asarray([(p['res'] == Pat['res'] and p['rn'] == Pat['rn'])
                                   for p in prot])
            for k in range(steps):
                t = 0.30 + 0.60 * (k / max(steps - 1, 1))      # 30%..90% along the vector
                pt = L[i] + to * t
                dp = np.linalg.norm(P - pt, axis=1); dl = np.linalg.norm(L - pt, axis=1)
                dp[same_res] = 9.9
                for q in skip_l:
                    dl[q] = 9.9
                clear = min(clear, float(dp.min()), float(dl.min()))
            verdict = ('WRONG-VECTOR' if ang > 90 else
                       'BLOCKED' if clear < 2.6 else 'REACHABLE')
            # enclosure at the midpoint separates a subpocket from bulk solvent
            mid = L[i] + to * 0.5
            enc = int((np.linalg.norm(P - mid, axis=1) <= 5.0).sum())
            # is the target polar atom already partnered?
            sat = None
            if Pat['el'].upper() in ('N', 'O'):
                dd = np.linalg.norm(P - P[pj], axis=1); dd[pj] = 9.9
                sat = bool(((dd <= 3.2) & np.asarray(
                    [p['el'].upper() in ('N', 'O') for p in prot])).sum())
            # WHAT A ROW PRINTS, after a med-chem review deleted four fields.
            #   verdict          was 'REACHABLE' on 121,642 of 121,642 rows -- the filter below
            #                    drops everything else, so printing it says nothing.
            #   target_satisfied was never True (None 93%, False 7%), same reason.
            #   target_el        is already in the atom name.
            #   path_clear_A     spanned 2.60-4.08 A with a median of 2.92: pre-filtered into
            #                    near-constancy AND actively misleading, because a C...C van der
            #                    Waals sum is 3.4 A, so 'clearance 2.71' reads to a chemist as
            #                    BLOCKED when the row is asserting the opposite.
            # vector_deg becomes three words, because the number invited false precision on a
            # modelled pose. The internal row keeps the raw values for ranking and QA.
            row = {'target': label, 'anchor_atom': lig[i]['name'], 'anchor_kind': kind,
                   'dist_A': round(d, 2),
                   'vector': ('on-vector' if ang <= 30 else
                              'needs a bend' if ang <= 60 else 'off-vector'),
                   'atoms_needed': atoms_needed(d, Pat['el']),
                   'enclosure': enc,
                   'pocket_here': ('solvent-facing rim' if enc < 10 else
                                   'enclosed sub-pocket' if enc > 20 else 'partly enclosed'),
                   '_vector_deg': round(ang), '_path_clear_A': round(clear, 2),
                   '_target_el': Pat['el'], '_verdict': verdict, '_target_satisfied': sat}
            cur = best.get(key)
            rank = (verdict != 'REACHABLE', row['atoms_needed'], ang)
            if cur is None or rank < (cur['_verdict'] != 'REACHABLE',
                                      cur['atoms_needed'], cur['_vector_deg']):
                best[key] = row

    out = []
    for row in best.values():
        if row['_verdict'] != 'REACHABLE':
            supp['blocked or wrong vector'] += 1; continue
        if row['_target_satisfied']:
            supp['target already partnered'] += 1; continue
        if row['_target_el'].upper() == 'C' and row['enclosure'] < 8:
            supp['hydrophobic facing solvent'] += 1; continue
        out.append(row)
    # THE CAP RESERVES SLOTS FOR POLAR TARGETS. Ranked on (atoms_needed, angle) alone the list
    # fills with 4.3 A carbon rows -- "hang a methyl at this phenyl ring" -- because every pocket
    # has a dozen of those and they always need exactly one atom. The rows worth citing are the
    # ones a chemist would act on: an unpaired Lys NZ or Ser OG at 5 A that two atoms would reach.
    # So up to four polar targets are taken first, then carbons fill the remaining slots, and both
    # kinds appear in every packet that has both.
    out.sort(key=lambda r: (r['atoms_needed'], r['_vector_deg']))
    polar = [r for r in out if r['_target_el'].upper() in ('N', 'O', 'S')]
    apolar = [r for r in out if r['_target_el'].upper() not in ('N', 'O', 'S')]
    keep = polar[:4] + apolar[:6 - len(polar[:4])]
    keep += [r for r in polar[4:] if len(keep) < 6]
    if len(out) > len(keep):
        supp['beyond the cap of 6'] += len(out) - len(keep)
    # THE CAPPED ROWS ARE RECORDED, NOT JUST COUNTED. 22,064 rows across the corpus are REACHABLE
    # and dropped only because six slots were full, so "absent from the block" does not mean "not
    # reachable" -- and a later groundedness measure that treats block membership as the oracle
    # would score those citations as inventions. They go to a shadow file keyed by packet, which
    # NEVER ships inside a labeller packet; `dropped` is returned for the caller to write there.
    dropped = [r for r in out if r not in keep]
    keep.sort(key=lambda r: (r['_target_el'].upper() not in ('N', 'O', 'S'),
                             r['atoms_needed'], r['_vector_deg']))
    return keep, supp, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cif-dir', required=True,
                    help='directory of <anchor>__<target>_model_0.cif files pulled from the VMs')
    ap.add_argument('--pairs', default='data/w4_pairs/w4_pairs.csv')
    ap.add_argument('--queue', default='data/w4_pairs/w4_cofold_queue.csv')
    ap.add_argument('--out', default='data/w4_pairs/w4_packets.jsonl')
    ap.add_argument('--min-contacts', type=int, default=10)
    ap.add_argument('--clash-floor', type=float, default=2.2)
    ap.add_argument('--max-dist', type=float, default=4.0)
    ap.add_argument('--only-ids', default=None,
                    help='JSON list of packet ids (ANCHOR__TARGET::ANALOGUE) to emit, and only '
                         'those. The 7 A rebuild must cover the SAME rows the 4 A corpus was '
                         'labelled on, or the two labelling rounds are not comparable: pointing '
                         'this at a cif directory alone gave 81%% of the 21k jobs and a tail of '
                         'jobs that are not in the corpus at all.')
    ap.add_argument('--shell-dist', type=float, default=0.0,
                    help='if > --max-dist, append a REACHABLE SHELL block listing residues between '
                         'the two distances: what a group could be grown toward. 0 disables it.')
    a = ap.parse_args()

    import numpy as np
    import pandas as pd

    sys.path.insert(0, os.path.join(ROOT, 'src'))
    ev4 = load_mod(os.path.join(V6, 'evidence_v4.py'), 'ev4')
    w3 = load_mod(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3pp')

    # THE CUTOFF LIVES IN TWO PLACES AND BOTH MUST MOVE. `--max-dist` only decides which rows this
    # script keeps. evidence_v4.CONTACT_CUTOFF is a module constant used for polar-partner search,
    # interaction typing, the "no partner within X A" wording and the header line that tells the
    # labeller what the table covers. Leaving it at 4.0 while emitting rows out to 7.0 would hand a
    # labeller 7 A rows typed under 4 A rules beneath a header claiming 4.0 A -- three silent
    # inconsistencies in the one artefact whose whole job is to be trustworthy.
    if abs(a.max_dist - ev4.CONTACT_CUTOFF) > 1e-6:
        print('contact cutoff: evidence_v4 %.1f A -> %.1f A (typing, partners and header follow)'
              % (ev4.CONTACT_CUTOFF, a.max_dist))
        ev4.CONTACT_CUTOFF = a.max_dist

    pairs = pd.read_csv(a.pairs)
    pairs['job'] = pairs.anchor_id + '__' + pairs.target_chembl_id
    by_job = {k: v for k, v in pairs.groupby('job')}

    only, only_jobs = None, None
    if a.only_ids:
        only = set(json.load(open(a.only_ids)))
        only_jobs = {i.split('::')[0] for i in only}
        print('restricted to %d packet ids over %d cofold jobs' % (len(only), len(only_jobs)))

    cifs = []
    for d, _, fs in os.walk(a.cif_dir):
        for f in fs:
            if f.endswith('_model_0.cif'):
                if only_jobs is not None and f[:-len('_model_0.cif')] not in only_jobs:
                    continue
                cifs.append(os.path.join(d, f))
    print('cif files found %d' % len(cifs))
    if only_jobs is not None:
        missing = only_jobs - {os.path.basename(c)[:-len('_model_0.cif')] for c in cifs}
        print('cofold jobs wanted but absent from --cif-dir: %d' % len(missing))

    out = open(a.out, 'w')
    rej = open(a.out.replace('.jsonl', '_rejects.jsonl'), 'w')
    tally = Counter()
    n_pack = 0
    for p in sorted(cifs):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        grp = by_job.get(job)
        if grp is None:
            tally['cif with no queue row'] += 1
            continue
        try:
            prot, lig = w3.read_cofold(p)
        except Exception as e:
            tally['cif unreadable'] += 1
            rej.write(json.dumps({'job': job, 'why': 'unreadable: %s' % e}) + '\n')
            continue
        if not lig or not prot:
            tally['no ligand or no protein'] += 1
            rej.write(json.dumps({'job': job, 'why': 'empty chain'}) + '\n')
            continue

        # The TABLE is one row per ligand atom -> its nearest protein atom, which is the format the
        # training rows use. The POCKET SIZE is a different question and must not be read off that
        # table: a residue can be packed against the ligand without ever being the closest atom to
        # any single ligand atom, so counting only row owners undercounts the pocket and rejected
        # good cofolds at 57% when a direct 4.0 A count accepted 95%.
        residues = set()
        lxyz = np.asarray([L['xyz'] for L in lig])
        for P in prot:
            if float(np.min(np.linalg.norm(lxyz - np.asarray(P['xyz']), axis=1))) <= a.max_dist:
                residues.add('%s%s' % (P['res'], P['rn']))

        rows, closest = [], 1e9
        for L in lig:
            best, bd = w3.nearest(L, prot)
            if bd < closest:
                closest = bd
            if best is None or bd > a.max_dist:
                continue
            typ, ang = ev4.type_contact(L['el'], best, bd)
            rows.append({'atom': L['name'], 'el': L['el'],
                         'faces': '%s%s.%s' % (best['res'], best['rn'], best['name']),
                         'chain': best['chain'], 'dist_A': round(bd, 2),
                         'angle_deg': ang, 'interaction': typ})

        # ---- GROWTH OPPORTUNITIES: where a group could be added, and from which atom ----
        # The first version of this block listed shell RESIDUES with scalar fields, and a med
        # chemist's verdict was blunt: "a residue list is not a growth prompt; growth is a vector
        # problem and every field you emit is a scalar". One field was worse than useless --
        # "ligand heavy atoms within 7 A" is a proxy for proximity to the ligand centroid, so it
        # rewarded exactly the buried-middle case it was supposed to exclude.
        #
        # Rebuilt keyed on (ANCHOR LIGAND ATOM -> TARGET RESIDUE ATOM). Free valence is derived
        # geometrically rather than by mapping cif atom names back to SMILES: the cofold carries no
        # hydrogens, and that mapping is the step the structure review flagged as error-prone.
        shell_rows, suppressed = [], collections.Counter()
        if a.shell_dist > a.max_dist:
            shell_rows, suppressed, _dropped = growth_rows(lig, prot, lxyz, a.max_dist,
                                                            a.shell_dist, np)

        if closest < a.clash_floor:
            tally['REJECT steric clash'] += 1
            rej.write(json.dumps({'job': job, 'why': 'clash %.2f A' % closest}) + '\n')
            continue
        if len(residues) < a.min_contacts:
            tally['REJECT too few contacts'] += 1
            rej.write(json.dumps({'job': job, 'why': '%d residues within %.1f A'
                                  % (len(residues), a.max_dist)}) + '\n')
            continue
        tally['accepted cofolds'] += 1

        for _, r in grp.iterrows():
            if only is not None and '%s::%s' % (job, r.analogue_id) not in only:
                tally['row not in --only-ids'] += 1
                continue
            out.write(json.dumps({
                'packet_id': '%s::%s' % (job, r.analogue_id),
                'target': r.target_chembl_id,
                'cofold_job': job,
                'input_smiles': r.anchor_smiles,
                'input_chembl_id': r.anchor_id,
                'pocket_contacts': rows,
                'growth_opportunities': shell_rows,
                'growth_window_A': [a.max_dist, a.shell_dist] if a.shell_dist > a.max_dist else None,
                'growth_suppressed': dict(suppressed),
                'n_contact_residues': len(residues),
                'closest_contact_A': round(closest, 2),
                'analogue_smiles': r.analogue_smiles,
                'analogue_chembl_id': r.analogue_id,
                'potency_gain_log': round(float(r.gain), 2),
                'delta_lipe': round(float(r.dlipe), 2),
                'delta_clogp': round(float(r.dclogp), 2),
                'delta_heavy_atoms': int(r.dhac),
                'tanimoto': round(float(r.tc), 3),
                'assay_id': int(r.assay_id_a) if r.assay_id_a == r.assay_id_a else None,
                'doc_id': int(r.doc_id) if r.doc_id == r.doc_id else None,
                'doc_type': r.doc_type,
                'task': ('State, in one sentence, why a medicinal chemist would make this change '
                         'to the input compound. Cite only residues that appear in the contact '
                         'table or in the reachable shell. A contact-table residue is one the '
                         'ligand already touches; a shell residue is one it does NOT touch but '
                         'could be grown toward, so say which you mean.'
                         if shell_rows else
                         'State, in one sentence, why a medicinal chemist would make this change '
                         'to the input compound, citing only residues present in the contact '
                         'table.'),
            }) + '\n')
            n_pack += 1
    out.close()
    rej.close()

    print('\n%-30s %6d' % ('packets written', n_pack))
    for k, v in tally.most_common():
        print('%-30s %6d' % (k, v))
    acc = tally['accepted cofolds']
    tot = acc + tally['REJECT steric clash'] + tally['REJECT too few contacts']
    if tot:
        print('\ncofold acceptance rate %.1f%% (%d of %d)' % (100.0 * acc / tot, acc, tot))
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
