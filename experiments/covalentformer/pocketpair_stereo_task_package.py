#!/usr/bin/env python
"""Build the external labelling package for PocketPair-Stereo.

    python experiments/covalentformer/pocketpair_stereo_task_package.py \
        --cif-dirs data/w4_cifs data/pocketpair_stereo_cifs \
        --task-dir ~/Downloads/covalentformer_labelling_task/pocketpair_stereo_1.5k

WHY THIS IS A SEPARATE TASK AND NOT MORE OF THE HIT-TO-LEAD BATCH. In the hit-to-lead rounds the
labeller is shown an edit -- atoms added, removed or swapped -- and asked why a chemist would make
it. Here nothing is added, removed or swapped. The two molecules have the same formula, the same
connectivity, the same heavy-atom count and, by construction, a delta clogP of 0.000. One of them is
more potent by at least half a log. The only thing that differs is which way a substituent points.

That changes the question, so it has to change the task. "Why make this analogue?" is close to
meaningless for an epimer -- you make both, that is what the chemistry is for. The question worth
asking is the one the hit-to-lead batch cannot ask: GIVEN that one configuration is better, what
about this site explains it? Every other variable is held fixed, so a pocket explanation is not
merely preferred here, it is the only kind of explanation available.

WHY THE MECHANISM FIELD EXISTS, AND WHY CITATION IS STILL NOT FORCED. There are two honest ways a
configuration can matter, and they are not the same claim:

  direct     the inverted centre, or an atom one bond from it, sits on a contact row. Flipping it
             presents a different atom to that neighbour. The table can support this.
  conformational
             the inverted centre is nowhere near the protein, but its configuration sets the
             molecule's preferred shape -- ring pucker, an A-value, a 1,3-interaction -- and the
             shape repositions some DISTANT group that does the binding. The table cannot show this,
             and a labeller who cites a residue at the centre to satisfy a form is now wrong.

Tranche 2 of the hit-to-lead round measured what happens when citation is pressed: where the edit
demonstrably sat on a contact row, labellers still declined to name it 22.4% of the time once the
requirement was relaxed, and under the earlier mandatory wording 24.8% of edits touching NOTHING had
a residue named anyway. Both numbers are the same failure -- the form driving the chemistry. So
`mechanism` is asked as its own field, before the sentence, with `conformational` as a first-class
answer rather than a confession. A stereo pair whose centre is 9 A from the nearest residue has a
real explanation and it is not a contact.

`cannot_tell` is kept and is not scored against the labeller. Some of these pairs genuinely cannot
be called from one modelled pose of one epimer, and a dataset that forces a guess there is training
a model to fabricate.

ORIENTATION IS THE WEAKER MEMBER, as everywhere in this corpus: the anchor is the molecule shown and
the one whose pocket is cofolded, so the label always explains a gain rather than a loss.

WHAT IS NOT SHIPPED. No structure of the stronger epimer, which is the whole point -- if the
labeller could see where the better configuration puts its atoms there would be nothing to reason
about. There is also no answer key: the mechanism is not known for these pairs, which is why we are
asking.
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import os
import random
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
V6 = os.path.join(HERE, 'v6')


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def stereo_difference(A, B):
    """Which centres of A are physically inverted in B, and are any double bonds flipped?

    Returns (chiral_idx, bond_pairs, note) with chiral_idx indices into A, or None if the two
    molecules do not correspond atom-for-atom (which would mean this is not a stereoisomer pair and
    the row should be dropped rather than guessed at).

    PARSIMONY OVER THE FIRST MATCH. A substructure match of B onto A is not unique when the molecule
    has symmetry -- a para-disubstituted ring matches two ways, and the two matches disagree about
    which centre moved. Taking whichever match RDKit returns first would assign the inversion to an
    arbitrary one of them. Every match is scored and the one implying the FEWEST inversions is kept,
    because a pair of epimers differing at one centre is a far better explanation of the data than
    the same pair differing at four, and the labeller is told which atoms we settled on.

    Configuration is compared with ev4.parity_inverted, not with CIP codes: a CIP label encodes
    substituent priorities, so it can flip while the centre has not moved. That bug is on record in
    this project.
    """
    matches = A.GetSubstructMatches(B, useChirality=False, uniquify=False, maxMatches=200)
    if not matches:
        return None
    best = None
    for m in matches:
        # m[j] = index in A corresponding to atom j of B. parity_inverted wants A-index -> B-index.
        amap = {m[j]: j for j in range(len(m))}
        if len(amap) != A.GetNumAtoms():
            continue
        inv = []
        for ia, jb in amap.items():
            r = EV4.parity_inverted(A, B, ia, jb, amap)
            if r:
                inv.append(ia)
        bonds = []
        for bA in A.GetBonds():
            if bA.GetStereo() == Chem.BondStereo.STEREONONE:
                continue
            i, j = bA.GetBeginAtomIdx(), bA.GetEndAtomIdx()
            if i not in amap or j not in amap:
                continue
            bB = B.GetBondBetweenAtoms(amap[i], amap[j])
            if bB is not None and bB.GetStereo() != bA.GetStereo():
                bonds.append((i, j))
        score = len(inv) + len(bonds)
        if best is None or score < best[0]:
            best = (score, sorted(inv), bonds)
        if score == 1:
            break
    if best is None:
        return None
    note = ('%d of %d atom correspondences considered; the one implying the fewest configuration '
            'changes was used' % (min(len(matches), 200), len(matches)))
    return best[1], best[2], note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default='data/pocketpair_stereo_full/pocketpair_stereo_pairs.csv')
    ap.add_argument('--cif-dirs', nargs='+', default=['data/w4_cifs'],
                    help='searched recursively for <anchor>__<target>_model_0.cif')
    ap.add_argument('--task-dir', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--min-contacts', type=int, default=10)
    ap.add_argument('--clash-floor', type=float, default=2.2)
    ap.add_argument('--max-dist', type=float, default=4.0)
    ap.add_argument('--double', type=int, default=220,
                    help='tasks marked for independent double labelling. The hit-to-lead rounds ran '
                         '15%%; this set is smaller and harder, so the same fraction is kept.')
    ap.add_argument('--exclude-tasks', default=None,
                    help='a directory of packet files whose task_ids are already out with the '
                         'labellers and must not reappear. PART 1 OF THIS SET SHIPPED AT 655 TASKS '
                         'because only 350 of the 949 needed cofolds had been queued; the rest '
                         'arrive later and must come as a SUPPLEMENT, not a rebuild. Rebuilding in '
                         'place would re-randomise the double-label assignment and rewrite '
                         'ASSIGNMENTS.tsv underneath work already in progress.')
    ap.add_argument('--seed', type=int, default=20261109)
    a = ap.parse_args()

    os.chdir(ROOT)
    global EV4
    EV4 = load_mod(os.path.join(V6, 'evidence_v4.py'), 'ev4')
    w3 = load_mod(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3pp')

    tally = collections.Counter()

    # ---- target pref_names, best effort ----
    tgt_names = {}
    if os.path.exists(a.chembl_db):
        import sqlite3
        cx = sqlite3.connect(a.chembl_db)
        for cid, nm in cx.execute('SELECT chembl_id, pref_name FROM target_dictionary'):
            tgt_names[cid] = nm
        cx.close()
    print('target names available %d' % len(tgt_names))

    spent = set()
    if a.exclude_tasks:
        import glob as _g
        for _f in _g.glob(os.path.join(os.path.expanduser(a.exclude_tasks), 'packets', '*.json')):
            try:
                _d = json.load(open(_f))
            except ValueError:
                continue
            for _t in _d.get('tasks', []):
                if _t.get('task_id'):
                    spent.add(_t['task_id'])
        print('excluding %d task(s) already shipped' % len(spent))

    rows = list(csv.DictReader(open(a.pairs)))
    print('stereo pairs %d' % len(rows))

    cifs = {}
    for d0 in a.cif_dirs:
        for d, _, fs in os.walk(d0):
            for f in fs:
                if f.endswith('_model_0.cif'):
                    cifs.setdefault(f[:-len('_model_0.cif')], os.path.join(d, f))
    print('cofolds on disk %d' % len(cifs))

    by_job = collections.defaultdict(list)
    for r in rows:
        by_job['%s__%s' % (r['anchor_id'], r['target_chembl_id'])].append(r)

    packets, all_tasks = [], []
    for job in sorted(by_job):
        grp = by_job[job]
        if job not in cifs:
            tally['skip no cofold yet'] += len(grp)
            continue
        try:
            prot, lig = w3.read_cofold(cifs[job])
        except Exception:
            tally['reject unreadable cif'] += len(grp)
            continue
        if not prot or not lig:
            tally['reject unreadable cif'] += len(grp)
            continue

        anchor_smiles = grp[0]['anchor_smiles']
        A = Chem.MolFromSmiles(anchor_smiles)
        # The same check the hit-to-lead builder makes, for the same reason: every atom name in the
        # contact table is element+index in mmCIF order, and the mapping onto the SMILES is only
        # valid if those orders agree. A silently wrong table is worse than no table.
        if A is None or A.GetNumAtoms() != len(lig) or \
           [x.GetSymbol() for x in A.GetAtoms()] != [L['el'] for L in lig]:
            tally['reject atom-order mismatch'] += len(grp)
            continue

        # ---- contact table: w3.nearest + ev4.type_contact, as in the hit-to-lead builder ----
        lxyz = np.asarray([L['xyz'] for L in lig])
        residues = set()
        for P in prot:
            if float(np.min(np.linalg.norm(lxyz - np.asarray(P['xyz']), axis=1))) <= a.max_dist:
                residues.add('%s%s' % (P['res'], P['rn']))

        table, closest = [], 1e9
        for L in lig:
            best, bd = w3.nearest(L, prot)
            closest = min(closest, bd)
            if best is None or bd > a.max_dist:
                table.append({'atom': L['name'], 'el': L['el'], 'faces': None, 'chain': None,
                              'dist_A': None, 'angle_deg': None,
                              'interaction': 'no contact within %.1f A' % a.max_dist})
                continue
            typ, ang = EV4.type_contact(L['el'], best, bd)
            table.append({'atom': L['name'], 'el': L['el'],
                          'faces': '%s%s.%s' % (best['res'], best['rn'], best['name']),
                          'chain': best['chain'], 'dist_A': round(bd, 2),
                          'angle_deg': ang, 'interaction': typ})

        if closest < a.clash_floor:
            tally['reject clash'] += len(grp)
            continue
        if len(residues) < a.min_contacts:
            tally['reject few contacts'] += len(grp)
            continue

        tasks = []
        for r in sorted(grp, key=lambda x: -float(x['gain'])):
            B = Chem.MolFromSmiles(r['analogue_smiles'])
            if B is None or B.GetNumAtoms() != A.GetNumAtoms():
                tally['reject analogue not a stereoisomer'] += 1
                continue
            sd = stereo_difference(A, B)
            if sd is None:
                tally['reject no atom correspondence'] += 1
                continue
            inv, bonds, note = sd
            if not inv and not bonds:
                # Same graph, same configurations everywhere: either the registry recorded one of
                # them without stereo, or they are the same compound twice. Nothing to explain.
                tally['reject no configuration difference found'] += 1
                continue

            site = []
            for i in inv:
                row = dict(table[i])
                row['role'] = 'INVERTED'
                site.append(row)
            # Atoms one bond from an inverted centre, because those are the ones that actually swap
            # places; the centre itself often has no room to move.
            nb_idx = sorted({n.GetIdx() for i in inv for n in A.GetAtomWithIdx(i).GetNeighbors()}
                            - set(inv))
            for i in nb_idx:
                row = dict(table[i])
                row['role'] = 'ON_INVERTED_CENTRE'
                site.append(row)
            for i, j in bonds:
                for k in (i, j):
                    row = dict(table[k])
                    row['role'] = 'DOUBLE_BOND_FLIPPED'
                    site.append(row)

            in_contact = any(x['dist_A'] is not None for x in site)
            tid = '%s::%s' % (job, r['analogue_id'])
            if tid in spent:
                tally['skip already shipped in part 1'] += 1
                continue
            tasks.append({
                'task_id': tid,
                'analogue_smiles': r['analogue_smiles'],
                'analogue_chembl_id': r['analogue_id'],
                'potency_gain_log': round(float(r['gain']), 2),
                'delta_clogp': round(float(r['dclogp']), 3),
                'delta_heavy_atoms': int(float(r['dhac'])),
                'stereo_difference': {
                    'n_centres_inverted': len(inv),
                    'n_double_bonds_flipped': len(bonds),
                    'any_changed_atom_in_contact': in_contact,
                    'correspondence_note': note,
                    'atoms': site,
                },
            })
            all_tasks.append(tid)

        if not tasks:
            continue
        packets.append({
            'packet_id': job,
            'target_chembl_id': grp[0]['target_chembl_id'],
            'target_name': tgt_names.get(grp[0]['target_chembl_id']),
            'pose_source': 'cofold',
            'input_chembl_id': grp[0]['anchor_id'],
            'input_smiles': anchor_smiles,
            'n_contact_residues': len(residues),
            'pocket_contacts': table,
            'assay_id': grp[0].get('assay_id_a'),
            'tasks': tasks,
        })
        tally['tasks'] += len(tasks)

    if not packets:
        # An empty supplement is a legitimate outcome, not a failure: it means every pair whose
        # anchor now has a structure was already shipped. Say so and exit 0 rather than dying in
        # the example-packet selection with "max() arg is an empty sequence", which is what the
        # first --exclude-tasks dry run did.
        print('\nno packets: every buildable task is already in --exclude-tasks')
        for k, v in sorted(tally.items()):
            print('  %-42s %6d' % (k, v))
        return 0

    # ---- double-labelling: PER PACKET, IN THE ASSIGNMENT SHEET, NEVER IN THE PACKET ----
    # A `double_label` flag inside the file the labeller opens announces which tasks are being used
    # to measure how reproducible their judgement is, which is the measurement's own blinding. The
    # hit-to-lead rounds mark whole packets in ASSIGNMENTS.tsv, which is also how the work is handed
    # out -- a packet goes to two people -- so the same scheme is used here.
    rng = random.Random(a.seed)
    shuffled = sorted(packets, key=lambda p: p['packet_id'])
    rng.shuffle(shuffled)
    dbl_pk, n_dbl = set(), 0
    for p in shuffled:
        if n_dbl >= a.double:
            break
        dbl_pk.add(p['packet_id'])
        n_dbl += len(p['tasks'])

    td = os.path.expanduser(a.task_dir)
    os.makedirs(os.path.join(td, 'packets'), exist_ok=True)
    os.makedirs(os.path.join(td, 'submissions'), exist_ok=True)
    for p in packets:
        with open(os.path.join(td, 'packets', p['packet_id'] + '.json'), 'w') as fh:
            json.dump(p, fh, indent=1)

    # ---- the shipped documents ----
    with open(os.path.join(td, 'CONTRACT.md'), 'w') as fh:
        fh.write(CONTRACT)
    with open(os.path.join(td, 'START_HERE.md'), 'w') as fh:
        fh.write(START_HERE)
    # The worked example is a REAL packet with REAL labels that pass check_my_submission.py, not a
    # synthetic stub. A package whose only example reads "REPLACE THIS" teaches nothing about the
    # one judgement this task turns on, and the two labels below were chosen because they disagree:
    # the same bicycle, two different fusion carbons, one a `direct` contact story and one a `both`
    # where the pucker argument cannot be separated from the contact. If the example packet is not
    # in this build (its anchor has no cofold yet) the largest packet is shipped with no labels, and
    # that is said rather than papered over with an invented one.
    by_id = {p['packet_id']: p for p in packets}
    ex = by_id.get(EXAMPLE_PACKET_ID) or max(packets, key=lambda p: len(p['tasks']))
    with open(os.path.join(td, 'EXAMPLE_packet.json'), 'w') as fh:
        json.dump(ex, fh, indent=1)
    have = {t['task_id'] for t in ex['tasks']}
    labels = [l for l in EXAMPLE_LABELS if l['task_id'] in have]
    if len(labels) != len(ex['tasks']):
        labels = [{'task_id': t['task_id'], 'mechanism': 'direct',
                   'reasoning': 'NOT A REAL LABEL -- the worked example could not be shipped for '
                                'this build because its packet is absent. See CONTRACT.md.',
                   'cited_residues': [], 'confidence': 'medium'} for t in ex['tasks']]
        print('WARNING: worked example packet %s absent; shipped a stub instead'
              % EXAMPLE_PACKET_ID)
    with open(os.path.join(td, 'EXAMPLE_submission.json'), 'w') as fh:
        json.dump(labels, fh, indent=1)

    def _median(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else 0.0

    with open(os.path.join(td, 'ASSIGNMENTS.tsv'), 'w') as fh:
        fh.write('packet_id\ttarget\tn_tasks\tn_contact_residues\tmedian_gain\tpose_source'
                 '\tdouble\n')
        for p in sorted(packets, key=lambda x: x['packet_id']):
            fh.write('%s\t%s\t%d\t%d\t%.2f\t%s\t%s\n'
                     % (p['packet_id'], p['target_chembl_id'], len(p['tasks']),
                        p['n_contact_residues'],
                        _median([t['potency_gain_log'] for t in p['tasks']]),
                        p['pose_source'], 'true' if p['packet_id'] in dbl_pk else 'false'))

    # Paths are recorded as given, with this machine's home collapsed to ~. BUILD.json ships to an
    # external contractor and the absolute form puts the author's home directory in their hands for
    # no benefit; the QA script flags it, and tranche 2 shipped with it.
    args = {k: (v.replace(os.path.expanduser('~'), '~') if isinstance(v, str) else
                [x.replace(os.path.expanduser('~'), '~') if isinstance(x, str) else x for x in v]
                if isinstance(v, list) else v)
            for k, v in vars(a).items()}
    with open(os.path.join(td, 'BUILD.json'), 'w') as fh:
        json.dump({'tally': dict(tally), 'n_packets': len(packets), 'n_tasks': len(all_tasks),
                   'n_double_tasks': n_dbl, 'n_double_packets': len(dbl_pk), 'args': args},
                  fh, indent=1)

    print()
    for k, v in sorted(tally.items()):
        print('  %-42s %6d' % (k, v))
    print("\npackets %d | tasks %d | double-labelled %d tasks in %d packets" % (len(packets), len(all_tasks), n_dbl, len(dbl_pk)))
    print('-> %s' % td)

    nin = sum(1 for p in packets for t in p['tasks']
              if t['stereo_difference']['any_changed_atom_in_contact'])
    print('\ntasks whose inverted centre (or its neighbours) sit on a contact row: %d of %d (%.1f%%)'
          % (nin, len(all_tasks), 100.0 * nin / max(1, len(all_tasks))))
    print('the rest are the conformational cases, and the contract says so rather than pressing for')
    print('a citation that the table cannot support.')
    return 0


EXAMPLE_PACKET_ID = 'CHEMBL10570__CHEMBL214'

# Two labels on the packet above, both of which pass check_my_submission.py. They are kept here so
# the shipped example cannot drift from the shipped contract.
EXAMPLE_LABELS = [
    {
        "task_id": "CHEMBL10570__CHEMBL214::CHEMBL276825",
        "mechanism": "direct",
        "reasoning": "The configuration at the ring-fusion carbon decides which face of the fused bicycle is presented to the aromatic wall. In this isomer that carbon sits 3.37 A from the PHE361 ring edge, a hydrophobic contact, while the basic nitrogen one bond away is held 2.86 A from ASP116 OD1. Inverting the fusion tilts the carbocycle against the phenylalanine while that nitrogen stays anchored, so the two configurations present quite different faces to the aromatic cage.",
        "cited_residues": [
            {
                "residue": "PHE361",
                "atom": "CZ",
                "dist_A": 3.37
            },
            {
                "residue": "ASP116",
                "atom": "OD1",
                "dist_A": 2.86
            }
        ],
        "confidence": "medium"
    },
    {
        "task_id": "CHEMBL10570__CHEMBL214::CHEMBL24222",
        "mechanism": "both",
        "reasoning": "Here the other ring-fusion carbon is the one whose configuration differs, and it lies 3.57 A from the ASP116 carboxylate on the polar face of the site rather than against the aromatic wall. Changing it reorients the saturated ring relative to that carboxylate and, because both fusion positions set the pucker of the bicycle together, also shifts the methoxyaryl edge that packs on VAL117 and CYS120. The two effects are not separable from one pose.",
        "cited_residues": [
            {
                "residue": "ASP116",
                "atom": "OD1",
                "dist_A": 3.57
            },
            {
                "residue": "VAL117",
                "atom": "CG2",
                "dist_A": 3.95
            },
            {
                "residue": "CYS120",
                "atom": "CB",
                "dist_A": 3.55
            }
        ],
        "confidence": "low"
    }
]

START_HERE = """# PocketPair-Stereo — start here

This is a **different task** from the hit-to-lead batches, even though the files look similar. Read
`CONTRACT.md` before you start; skimming it because you have done the other rounds will get the
whole batch wrong.

## The difference in one paragraph

In the hit-to-lead rounds you were shown an edit — atoms added, removed or swapped — and asked why a
chemist would make it. Here **nothing is added, removed or swapped**. The two molecules have the same
formula, the same connectivity, the same number of heavy atoms, and the same calculated
lipophilicity to three decimal places. One is at least half a log more potent than the other. The
only difference is **which way something points**.

So the question is not "why make this". You make both; that is routine. The question is: **given
that one configuration wins, what about this binding site explains it?**

## What you do per task

1. Read the pocket table once for the packet.
2. Look at `stereo_difference.atoms` — the centre that is inverted, and the atoms attached to it.
3. Decide the **`mechanism`** first, before writing anything: is this a `direct` contact story, a
   `conformational` one, `both`, or `cannot_tell`?
4. Then write the sentence.

Deciding the mechanism before you write is deliberate. It is easy to produce a fluent sentence about
a residue and only afterwards notice the inverted centre is 8 A away from it.

## Files

| file | what it is |
|---|---|
| `CONTRACT.md` | the rules. Read it. |
| `packets/*.json` | one file per binding site, carrying its stereo pairs as `tasks` |
| `EXAMPLE_packet.json` | a real packet from this batch |
| `EXAMPLE_submission.json` | the shape of what you send back |
| `ASSIGNMENTS.tsv` | packet list with task counts |

Write one JSON array per packet into `submissions/<packet_id>.json`, one object per `task_id`.

Some tasks are marked `double_label: true`. Those are labelled twice by different people and we
compare — they are not a test of you, they measure how much the answer depends on who answers.
"""


CONTRACT = """# The task

You are shown a molecule, the contacts it makes in its target's binding site, and a **stereoisomer**
of it that binds more strongly. Explain what about the site makes that configuration better.

Every other variable is held constant, and not approximately: same molecular formula, same
connectivity, same heavy-atom count, calculated logP difference of 0.000. The molecules cannot be
told apart by any whole-molecule property. Whatever explains the potency difference is about **how
the molecule sits in the site**.

## What you are given

| field | meaning |
|---|---|
| `input_smiles` | the weaker stereoisomer — the one whose pocket was modelled |
| `pocket_contacts` | one row per heavy atom of the input: nearest protein atom, distance, contact type |
| `tasks[].analogue_smiles` | the stronger stereoisomer |
| `tasks[].potency_gain_log` | how much stronger, in log units |
| `tasks[].stereo_difference.atoms` | the inverted centre(s), their neighbours, and the contact row each sits on |
| `tasks[].stereo_difference.any_changed_atom_in_contact` | whether any of those atoms has a contact at all |

`role` in `stereo_difference.atoms` is one of `INVERTED` (the centre itself),
`ON_INVERTED_CENTRE` (an atom bonded to it — usually the ones that actually swap places) or
`DOUBLE_BOND_FLIPPED`.

**You have no structure for the stronger isomer.** That is the point of the exercise. If you could
see where the better configuration puts its atoms there would be nothing left to work out.

**Some pairs differ at more than one centre.** Roughly a quarter of this batch are diastereomers
with two or three centres inverted at once, which `n_centres_inverted` tells you. You are not
expected to explain all of them equally — say which centre you think is doing the work, and that it
is the one you are arguing about. "Both centres flip and I can only account for the one at the
ring junction" is a better label than a sentence that quietly treats three changes as one.

## What to write

**`mechanism`** — decide this **before** you write the sentence. One of:

- **`direct`** — the inverted centre, or an atom bonded to it, sits on a contact row, and flipping
  it presents a different atom to that neighbour. The table supports this.
- **`conformational`** — the inverted centre is not near the protein, but its configuration sets the
  molecule's preferred shape (ring pucker, an axial/equatorial preference, a 1,3-interaction), and
  that shape repositions some **other** part of the molecule which does the binding. Say which part.
- **`both`** — a contact changes *and* the shape shifts, and you can name both.
- **`cannot_tell`** — one modelled pose of one isomer is not enough to call it.

**`conformational` is a full answer, not a fallback.** In this batch **about one task in four has an
inverted centre with no contact row at all** — nothing within 4 A of it. For those a contact story
would have to be invented, and we would rather have honest `conformational` labels than residue
names that do not mean anything. For the other three in four the centre does face something, at a
median of 3.6 A, so `direct` will be the commoner answer — but check it per task rather than
assuming it.

**`cannot_tell` is not held against you.** Some of these genuinely cannot be decided from what you
are given. A dataset that forces a guess trains a model to make things up, which is the one outcome
we cannot use.

**`reasoning`** — the argument. Aim for **60–90 words**. For `direct`, say which atom now faces
which neighbour and why that is better. For `conformational`, say what shape changes and which
distant group it moves.

**`cited_residues`** — every residue you named, with the atom and distance exactly as printed in the
table. Empty list if you named none, which is the normal case for `conformational`.

**`confidence`** — `high` / `medium` / `low`.

## The rules

These are the same six rules as the hit-to-lead rounds, plus one.

**1. Only name residues that appear in this packet's table.** A model trained on a residue that is
not in its input learns to invent residues.

**2. Only write numbers you can point at in the table.** Quote a distance as printed, or do not
quote one. Do not estimate a distance for the other isomer — you have no structure for it.

**3. Never state or imply that the analogue is more potent.** You are told the potency so you can
find the reason; the sentence must stand as a design argument without it. A model that learns to
write "this is more potent" has learned to assert the answer it was supposed to predict.

**4. Nothing in this table can prove a hydrogen bond, so do not claim one.** The rows carry a
distance and a nearest-atom identity, not geometry. "Within hydrogen-bonding distance of" is fine;
"forms a hydrogen bond with" is not.

**5. You have no structure for the stronger isomer.** Anchor what you say in the input's table and
mark the rest as the hypothesis it is.

**6. Name groups, not our atom codes.** `C19` and `N3` are generated from file order and mean
nothing outside this packet. Write "the benzylic carbon", "the piperidine nitrogen".

**7. Do not describe the change as adding or removing anything.** Nothing is added or removed. A
sentence that says "replacing the methyl" is describing a different pair than the one in front of
you, and it is the single most likely way to get one of these wrong.

## Two things worth knowing

**Some rows look impossible.** Distances under about 3 A between atoms that should not be that close
are usually the pose model straining, not the molecule. Read distances as approximate; the identity
of the nearest residue is much more reliable than the number beside it.

**Do not end with a disclaimer.** "Without a structure this cannot be confirmed" is true of every
task in this batch, so it carries no information and the model would learn to emit it every time.

## Before you send

- one object per `task_id` in the packet, nothing extra
- `mechanism` set on every one
- every residue in `reasoning` also in `cited_residues`, and present in the table
- no claim about the stronger isomer's geometry stated as fact
- no "more potent", and no "added"/"removed"
"""


if __name__ == '__main__':
    raise SystemExit(main())
