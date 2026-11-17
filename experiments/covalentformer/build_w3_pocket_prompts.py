#!/usr/bin/env python
"""W3 stage 3d: cofold -> pocket-bearing prompts, one per pose and per bond treatment.

    python experiments/covalentformer/build_w3_pocket_prompts.py \
        --cov-dir ~/w3_cov_out/.../predictions --kin-dir ~/w3_kin_out/.../predictions

WHY THIS FILE EXISTS. The 164 W3 prompts that already existed are the BLIND variant: they say
"No pocket structure is provided." That was the right call when the series had no structures, and
`build_retrospective_prompts.py` argues the case in its own docstring -- a fabricated contact table
licenses fabricated geometry. It is the wrong call now that every series input has been cofolded,
and it cannot support the thing W3 is for, which is showing a pocket-driven explanation of a real
SAR move. Blind prompting is also straightforwardly out of distribution: 0 of the adapter's 12,392
training rows lack a contact table, and the `strip_pocket` arm showed what the model does without
one -- it named a residue in 87.5% of sentences while 95.3% of those residues existed nowhere.

The contact typing calls `evidence_v4.type_contact` directly, exactly as `build_mol1_prompt.py`
does, so the typing conventions (covalent ceilings, salt bridges, metal rules, backbone
exclusions) are the ones the training rows were built with. Nothing about the table format is
reimplemented here.

MANY PROMPTS PER INPUT, ON PURPOSE. A cofold is noisy and we want a few strong cases out of a lot
of attempts, so each input becomes several prompts rather than one:

  POSES.  One prompt per diffusion sample. These are not rerolls of the same table: a 1-2 A
          coordinate change flips WHICH protein atom is nearest, and contact ownership is the
          failure mode that dominates cofold prompts (29% correct on mol1's cofold against 70% on
          crystals). Covalent inputs are ordered by how close that pose put the bond to its ideal,
          so the prompt set leans on the poses that got the chemistry right.

  BOND TREATMENTS, for covalent rows only -- three ways to write the one row that matters:
            as_modelled   the cofold's own length. The baseline that failed: mol1's prompt printed
                          1.40 A against a 1.81 A ideal, four times, and three external chemists
                          failed 142 of 181 candidates on that assertion.
            no_length     the bond asserted, the length declared not measurable. This took mol1's
                          usable funnel from 11% to 30% and would_make_it from 13% to 22%.
            ideal_length  the bond asserted at the IDEAL length for that adduct, labelled as an
                          ideal rather than a measurement. W3's 26 constrained rows came back at a
                          median 1.57 A where an acrylamide adduct should sit at 1.81, so the ideal
                          is closer to the truth than what Boltz produced.

  The ideal is PER WARHEAD CLASS, from `src/data/utils/warheads.IDEAL_BOND`, not a constant.
  W3 alone spans acrylamide (sp3 C-S, 1.81), propiolamide (sp2 vinyl sulfide, 1.77) and
  cyanoacetamide (thioimidate, 1.77); a boronic acid would be B-S at 1.93 and a sulfonyl fluoride
  forms an S-S thiosulfonate at 2.05, i.e. not a C-S bond at all.

EVERY PROMPT DISCLOSES THAT IT IS A PREDICTION. The header says cofold, not crystal, and names the
pose. Contacts the poses disagree about are flagged `uncertain`, which is a channel the model was
trained to respect ("Where a contact is flagged uncertain, do not cite it as established") rather
than a note for the reader.

The series answer key (late_smiles / early_smiles / input_pact / cutoff_year) is carried through on
every row for the item-8 screen and never appears in the prompt text.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
V6 = os.path.join(ROOT, 'experiments/covalentformer/v6')
sys.path.insert(0, os.path.join(ROOT, 'src'))
from data.utils.warheads import find_warhead, ideal_bond  # noqa: E402

CUTOFF = 4.0
OWNER_DISAGREE_FRAC = 0.5      # owner must win more than half the poses to be stated plainly
DIST_SPREAD_UNCERTAIN = 1.0    # A, across poses, beyond which the distance is called uncertain

INSTRUCTION = (
    'You are a medicinal chemist proposing a single-step analogue of a ligand whose crystal '
    'structure in its target binding site has been measured.\n'
    "You are given the ligand's SMILES and, where available, a table of its measured protein "
    'contacts: for each ligand heavy atom, the nearest protein atom it faces, the distance, the '
    'angle where one is defined, and the interaction typing.\n'
    'Propose one analogue and state what the change does to that binding site, in a single '
    'sentence.\n'
    'Name only residues that appear in the contact table you were given. Where a contact is '
    'flagged uncertain, do not cite it as established. Then give the analogue\'s SMILES on its '
    'own line.\n'
    "Answer with the sentence, then a line of the form 'SMILES: <smiles>'."
)
ALPACA = '### Instruction:\n%s\n\n### Input:\n%s\n\n### Response:\n'


def load_ev4():
    spec = importlib.util.spec_from_file_location('ev4', os.path.join(V6, 'evidence_v4.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_cofold(cif):
    """(protein atoms, ligand atoms) shaped for evidence_v4.type_contact."""
    import gemmi
    st = gemmi.read_structure(str(cif))
    prot, lig = [], []
    counts: Counter = Counter()
    for model in st:
        for chain in model:
            for res in chain:
                for atom in res:
                    el = atom.element.name
                    if el == 'H':
                        continue
                    xyz = (atom.pos.x, atom.pos.y, atom.pos.z)
                    if chain.name == 'A':
                        prot.append({'name': atom.name, 'el': el, 'res': res.name,
                                     'rn': str(res.seqid.num), 'chain': chain.name, 'xyz': xyz})
                    elif chain.name == 'B':
                        # A cofold has no CCD atom names, so names are element+index. They are
                        # internally consistent and are NOT the names a crystallographer would use.
                        counts[el] += 1
                        lig.append({'name': '%s%d' % (el, counts[el]), 'el': el,
                                    'ccd_name': atom.name, 'xyz': xyz})
        break
    return prot, lig


def d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def nearest(L, prot):
    best, bd = None, 1e9
    for P in prot:
        dd = d(L['xyz'], P['xyz'])
        if dd < bd:
            best, bd = P, dd
    return best, bd


def owner_key(P):
    return None if P is None else '%s%s.%s' % (P['res'], P['rn'], P['name'])


def build_rows(ev4, prot, lig, consensus, cys_rn, warhead_name, bond_mode, bond_info, pose_tag):
    """One table. `consensus` maps ligand atom name -> (owner_counter, distances across poses)."""
    rows, named = [], set()
    no_contact = []
    for L in lig:
        best, bd = nearest(L, prot)
        own, dists = consensus.get(L['name'], (Counter(), []))
        n_poses = max(sum(own.values()), 1)
        top_owner, top_n = (own.most_common(1)[0] if own else (None, 0))
        spread = (max(dists) - min(dists)) if len(dists) > 1 else 0.0
        flags = []
        if top_owner and top_n / n_poses <= OWNER_DISAGREE_FRAC:
            flags.append('uncertain: the %d cofold poses disagree about which protein atom is '
                         'nearest (this one wins %d of them)' % (n_poses, top_n))
        if spread >= DIST_SPREAD_UNCERTAIN:
            flags.append('uncertain: this distance varies by %.2f A across the %d poses'
                         % (spread, n_poses))

        if best is None or bd > CUTOFF:
            no_contact.append(L['name'])
            continue
        typ, ang = ev4.type_contact(L['el'], best, bd)
        is_cov_atom = (warhead_name is not None and L['name'] == warhead_name
                       and best['res'] == 'CYS' and best['rn'] == str(cys_rn)
                       and best['name'] == 'SG')
        if is_cov_atom:
            acc, pair, ideal, adduct = bond_info
            base = 'COVALENT BOND to %s%s.%s' % (best['res'], best['rn'], best['name'])
            if bond_mode == 'as_modelled':
                typ = ('%s [declared by the pose provenance (%s), NOT inferred from this '
                       'distance; %s]' % (base, pose_tag, adduct))
                shown_d = '%5.2f' % bd
            elif bond_mode == 'no_length':
                typ = ('%s [asserted by the pose provenance (%s); this is a cofold, not a '
                       'crystal, so the BOND is asserted while its LENGTH is not measurable here '
                       'and no distance is given for it; %s]' % (base, pose_tag, adduct))
                shown_d = '    -'
            else:  # ideal_length
                typ = ('%s [asserted by the pose provenance (%s); the distance shown is the IDEAL '
                       '%s length for this adduct (%s), not a measurement of this pose, which '
                       'modelled it at %.2f A]' % (base, pose_tag, pair, adduct, bd))
                shown_d = '%5.2f' % ideal
        else:
            shown_d = '%5.2f' % bd
        if flags:
            typ = '%s [%s]' % (typ, '; '.join(flags))
        named.add('%s%s' % (best['res'], best['rn']))
        rows.append('%-5s %-2s %-15s %-6s %5s  %4s | %s'
                    % (L['name'], L['el'], owner_key(best), best['chain'], shown_d,
                       ('-' if ang is None else '%.0f' % ang), typ))
    if no_contact:
        rows.append('NOTHING WITHIN %.1f A (listed, so the table is complete): %s'
                    % (CUTOFF, ', '.join(no_contact)))
    rows.append('COVERAGE: %d of %d input heavy atoms have a row' % (len(rows) - 1, len(lig)))
    rows.append('POSE PROVENANCE: %s. These coordinates are PREDICTED by a cofold, not measured '
                'in a crystal; predicted poses carry 1-2 A error, which perturbs every distance '
                'and can change which protein atom is nearest.' % pose_tag)
    return '\n'.join(rows), named


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cov-dir', default=None, help='predictions dir for the covalent batch')
    ap.add_argument('--kin-dir', default=None, help='predictions dir for the kinase batch')
    ap.add_argument('--manifest', default=os.path.join(ROOT, 'data/w3_cofold_yaml/manifest.json'))
    ap.add_argument('--series-prompts', default=os.path.join(V6, 'retrospective_prompts.jsonl'))
    ap.add_argument('--out', default=os.path.join(V6, 'w3_pocket_prompts.jsonl'))
    ap.add_argument('--max-poses', type=int, default=5)
    ap.add_argument('--bond-modes', default='no_length,ideal_length,as_modelled')
    a = ap.parse_args()

    ev4 = load_ev4()
    man = json.load(open(a.manifest))
    series = {}
    for l in open(a.series_prompts):
        r = json.loads(l)
        series[r['pair']] = r
    modes = [m.strip() for m in a.bond_modes.split(',') if m.strip()]

    dirs = []
    for root in (a.cov_dir, a.kin_dir):
        if root and os.path.isdir(root):
            dirs += sorted(glob.glob(os.path.join(root, 'w3_*')))
    print('cofold dirs found: %d' % len(dirs))

    out = open(a.out, 'w')
    n_rows = 0
    stats = Counter()
    for dpath in dirs:
        name = os.path.basename(dpath)
        rec = man.get(name)
        if not rec:
            stats['no manifest entry'] += 1
            continue
        ser = series.get(rec.get('pair'))
        if not ser:
            stats['no series row'] += 1
            continue
        cifs = sorted(glob.glob(os.path.join(dpath, '%s_model_*.cif' % name)))[:a.max_poses]
        if not cifs:
            stats['no cif'] += 1
            continue
        con = rec.get('constraint') or {}
        cys_rn = con.get('cys')
        wh = find_warhead(rec['input_smiles'])
        bond_info = ideal_bond(wh[0]) if wh else None
        covalent = bool(cys_rn and bond_info)

        # first pass: per-atom owner and distance across all poses, for the uncertainty flags
        parsed, consensus = [], {}
        for cif in cifs:
            prot, lig = read_cofold(cif)
            parsed.append((cif, prot, lig))
            for L in lig:
                best, bd = nearest(L, prot)
                if best is None or bd > CUTOFF:
                    continue
                own, ds = consensus.setdefault(L['name'], (Counter(), []))
                own[owner_key(best)] += 1
                ds.append(bd)

        # order poses by how close they put the bond to its ideal (covalent rows only)
        order = list(range(len(parsed)))
        if covalent:
            def bond_err(i):
                _, prot, lig = parsed[i]
                sg = [P for P in prot if P['res'] == 'CYS' and P['rn'] == str(cys_rn)
                      and P['name'] == 'SG']
                if not sg:
                    return 99.0
                w = min(lig, key=lambda L: d(L['xyz'], sg[0]['xyz']))
                return abs(d(w['xyz'], sg[0]['xyz']) - bond_info[2])
            order = sorted(order, key=bond_err)

        for rank, i in enumerate(order):
            cif, prot, lig = parsed[i]
            sample = int(cif.rsplit('_model_', 1)[1].split('.')[0])
            warhead_name = None
            if covalent:
                sg = [P for P in prot if P['res'] == 'CYS' and P['rn'] == str(cys_rn)
                      and P['name'] == 'SG']
                if sg:
                    w = min(lig, key=lambda L: d(L['xyz'], sg[0]['xyz']))
                    if w['el'] == bond_info[1].split('-')[0] and d(w['xyz'], sg[0]['xyz']) < 3.0:
                        warhead_name = w['name']
            use_modes = modes if warhead_name else ['no_length']
            pose_tag = '%s cofold, diffusion sample %d of %d' % (name, sample, len(parsed))
            for mode in use_modes:
                table, named = build_rows(ev4, prot, lig, consensus, cys_rn, warhead_name,
                                          mode, bond_info, pose_tag)
                block = ('TARGET: %s\nINPUT SMILES: %s\n\n'
                         'MEASURED POCKET CONTACTS of the input ligand, one row per heavy atom '
                         '(nearest protein atom within %.1f A):\n'
                         '%-5s %-2s %-15s %-6s %5s  %4s | %s\n%s'
                         % (rec.get('target'), rec['input_smiles'], CUTOFF,
                            'atom', 'el', 'faces', 'chain', 'dist', 'ang', 'interaction', table))
                row = {
                    'pair': rec.get('pair'), 'target': rec.get('target'),
                    'programme': rec.get('programme'), 'stratum': rec.get('stratum'),
                    'cofold': name, 'pose_sample': sample, 'pose_rank': rank,
                    'bond_mode': mode if warhead_name else 'none',
                    'warhead_class': wh[0] if wh else None,
                    'warhead_reversible': bool(wh[1]) if wh else None,
                    'cys': cys_rn, 'table_residues': sorted(named),
                    'input_smiles': rec['input_smiles'],
                    'cutoff_year': ser.get('cutoff_year'), 'input_pact': ser.get('input_pact'),
                    'late_smiles': ser.get('late_smiles'), 'early_smiles': ser.get('early_smiles'),
                    'split': 'w3_pocket', 'programme_id': 'w3_pocket/%s' % rec.get('target'),
                    'prompt': ALPACA % (INSTRUCTION, block),
                }
                out.write(json.dumps(row) + '\n')
                n_rows += 1
                stats['covalent prompts' if warhead_name else 'non-covalent prompts'] += 1
    out.close()
    print('prompts written: %d -> %s' % (n_rows, a.out))
    for k, v in stats.most_common():
        print('  %-24s %d' % (k, v))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
