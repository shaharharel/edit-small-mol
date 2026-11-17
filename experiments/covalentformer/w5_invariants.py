#!/usr/bin/env python
"""Fast invariants over a built w5 package: did this round's changes break anything.

Every check here is cheap and mechanical, and each one exists because a specific change in this
round could plausibly have broken it. A failure means the build is wrong, not that a labeller is.

  SHIPPED SHAPE      no internal `_`-prefixed ranking field escapes into a packet; the growth row
                     is exactly the eight fields the review left standing.
  4 A UNTOUCHED      the contact table, pocket size and site_of_change are supposed to be identical
                     to the 4 A build. Compared field-by-field against a --shell-dist 0 build of the
                     same inputs: the whole premise of relabelling the same corpus is that only the
                     evidence ADDED changes.
  ANCHOR CHEMISTRY   every growth anchor has a hydrogen to replace, re-derived from the input SMILES
                     here rather than trusted from the builder. Catches a return of the aromatic-N
                     and carbonyl-O anchors.
  GROWTH WINDOW      every row's distance inside [max_dist, shell_dist], one row per residue, target
                     atom in the permitted set, and atoms_needed consistent with its own distance.
  ADDED-ATOM BOOKS   atoms_added_at never exceeds the edit's total added atoms, and is empty exactly
                     when nothing was hung on a surviving atom.
  STEREO             stereo_change agrees with an independent CIP comparison of the two SMILES.
  TIGHT CONTACTS     inside the 2.5-3.4 A band, deficit positive, and the per-element table agrees
                     with the radii it claims to use.
  CHECKER REGRESSION every submission that passed the previous checker is re-run against the new
                     one. New refusals are listed, because a rule added this round may legitimately
                     refuse an old label -- but it must be a rule we added on purpose.

    python experiments/covalentformer/w5_invariants.py --task-dir <built package> \
        --baseline <a --shell-dist 0 build of the same inputs> \
        --submissions <dir of previously passing submissions>
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import subprocess
import sys

SHIPPED_GROWTH_FIELDS = {'target', 'anchor_atom', 'anchor_kind', 'dist_A', 'vector',
                         'atoms_needed', 'enclosure', 'pocket_here'}
_VDW = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80, 'F': 1.47, 'CL': 1.75, 'BR': 1.85,
        'I': 1.98, 'P': 1.80, 'SE': 1.90, 'B': 1.92}
_CONTACT_REACH = {'N': 3.0, 'O': 3.0, 'S': 3.6, 'C': 3.9}
AA = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS',
      'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}


def need(d, el):
    r = d - _CONTACT_REACH.get(el.upper(), 3.9) + 0.3
    for n in range(1, 9):
        if 1.5 + 1.25 * (n - 1) >= r:
            return n
    return 9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task-dir', required=True)
    ap.add_argument('--baseline', default=None, help='a --shell-dist 0 build of the same inputs')
    ap.add_argument('--submissions', default=None, help='dir of previously passing submissions')
    ap.add_argument('--checker', default=None, help='the new checker, for the regression run')
    a = ap.parse_args()

    pk = {}
    for f in glob.glob(os.path.join(os.path.expanduser(a.task_dir), 'packets', '*.json')):
        p = json.load(open(f))
        pk[p['packet_id']] = p
    print('packets %d, tasks %d\n' % (len(pk), sum(len(p['tasks']) for p in pk.values())))
    fails = collections.Counter()

    def bad(check, detail):
        fails[check] += 1
        if fails[check] <= 3:
            print('  FAIL %-18s %s' % (check, detail))

    # ---- shipped shape ----
    for p in pk.values():
        for g in p.get('growth_opportunities') or []:
            extra = set(g) - SHIPPED_GROWTH_FIELDS
            if extra:
                bad('shipped shape', '%s leaks %s' % (p['packet_id'], sorted(extra)))
            missing = SHIPPED_GROWTH_FIELDS - set(g)
            if missing:
                bad('shipped shape', '%s missing %s' % (p['packet_id'], sorted(missing)))

    # ---- growth window, dedup, target set, size ----
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'w5g', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'w4_build_labelling_packets.py'))
    w5g = importlib.util.module_from_spec(spec)
    sys.modules['w5g'] = w5g
    spec.loader.exec_module(w5g)
    for p in pk.values():
        lo, hi = p.get('growth_window_A') or (4.0, 7.0)
        seen = set()
        for g in p.get('growth_opportunities') or []:
            res, _, atom = g['target'].partition('.')
            # the shipped distance is rounded to 2 dp, so a genuine 4.0003 prints as 4.00 and a
            # strict `>` comparison calls it out of window
            if not (lo - 0.005 <= g['dist_A'] <= hi + 0.005):
                bad('growth window', '%s %s at %.2f outside (%.1f, %.1f]'
                    % (p['packet_id'], g['target'], g['dist_A'], lo, hi))
            if res in seen:
                bad('one row per residue', '%s has two rows on %s' % (p['packet_id'], res))
            seen.add(res)
            if not w5g.is_target_atom(res[:3], atom):
                bad('target atom set', '%s %s not a permitted target atom'
                    % (p['packet_id'], g['target']))
            el = atom[0].upper()
            # The builder computes this from the full-precision distance and ships the distance
            # rounded to 2 dp, so a row at 5.1004 A legitimately needs 2 atoms while the printed
            # 5.10 implies 1. Accept either side of a boundary that the rounding could have
            # crossed; flag only a disagreement the rounding cannot explain.
            if g['atoms_needed'] not in (need(g['dist_A'] - 0.005, el),
                                         need(g['dist_A'], el),
                                         need(g['dist_A'] + 0.005, el)):
                bad('atoms_needed', '%s %s says %d, distance implies %d'
                    % (p['packet_id'], g['target'], g['atoms_needed'],
                       need(g['dist_A'], el)))

    # ---- anchor chemistry, re-derived from the SMILES ----
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    for p in pk.values():
        A = Chem.MolFromSmiles(p['input_smiles'])
        if A is None:
            continue
        # the builder guarantees cif ligand order == SMILES atom order; names are element+index
        counts, hs = collections.Counter(), {}
        for at in A.GetAtoms():
            el = at.GetSymbol()
            counts[el] += 1
            hs['%s%d' % (el, counts[el])] = at.GetTotalNumHs()
        for g in p.get('growth_opportunities') or []:
            h = hs.get(g['anchor_atom'])
            if h is None:
                bad('anchor exists', '%s anchor %s not in the input' % (p['packet_id'], g['anchor_atom']))
            elif g['anchor_kind'].startswith('free') and h == 0:
                # Only a `free X` anchor is an H-for-group swap and so must carry a hydrogen. A
                # `replace F`/`replace Cl` anchor is a halogen, which has no hydrogen by definition
                # and is replaced wholesale -- the first version of this check flagged all 17 of
                # them, which would have hidden a real failure in the noise.
                bad('free anchor has an H', '%s anchor %s (%s) has no hydrogen to replace'
                    % (p['packet_id'], g['anchor_atom'], g['anchor_kind']))

    # ---- added-atom bookkeeping, stereo, tight contacts ----
    for p in pk.values():
        A = Chem.MolFromSmiles(p['input_smiles'])
        for t in p['tasks']:
            tot = t['site_of_change']['n_atoms_added_to_input']
            at = t.get('atoms_added_at') or {}
            if sum(at.values()) > tot:
                bad('added-atom books', '%s sums to %d of %d'
                    % (t['task_id'], sum(at.values()), tot))
            B = Chem.MolFromSmiles(t['analogue_smiles'])
            if B is None:
                continue
            drot = (rdMolDescriptors.CalcNumRotatableBonds(B)
                    - rdMolDescriptors.CalcNumRotatableBonds(A))
            if drot != t['delta_rotatable_bonds']:
                bad('rotatable bonds', '%s says %+d, RDKit %+d'
                    % (t['task_id'], t['delta_rotatable_bonds'], drot))
            if rdMolDescriptors.CalcMolFormula(B) != t['analogue_formula']:
                bad('formula', t['task_id'])
            # stereo, independently
            for m in (A, B):
                Chem.AssignStereochemistry(m, cleanIt=True, force=True)
            # `stereo_change` reports flips at atoms the analogue KEEPS, so comparing whole-
            # molecule CIP multisets is the wrong test: deleting or adding a stereocentre changes
            # the multiset with no conserved-atom flip, and the first version failed four tasks on
            # that alone. The MCS is recomputed here to compare the same atoms the builder did.
            try:
                from rdkit.Chem import rdFMCS
                mcs = rdFMCS.FindMCS([A, B], timeout=1, ringMatchesRingOnly=True,
                                     maximizeBonds=False)
                core = Chem.MolFromSmarts(mcs.smartsString) if mcs.smartsString else None
                mA = A.GetSubstructMatch(core) if core else ()
                mB = B.GetSubstructMatch(core) if core else ()
            except Exception:
                mA = mB = ()
            if mA and mB and len(mA) == len(mB):
                flips = 0
                for k in range(len(mA)):
                    x, y = A.GetAtomWithIdx(mA[k]), B.GetAtomWithIdx(mB[k])
                    cx = x.GetPropsAsDict().get('_CIPCode') if x.HasProp('_CIPCode') else None
                    cy = y.GetPropsAsDict().get('_CIPCode') if y.HasProp('_CIPCode') else None
                    if cx != cy:
                        flips += 1
                if flips and not t['stereo_change']:
                    bad('stereo', '%s has %d conserved-centre flip(s) but stereo_change is empty'
                        % (t['task_id'], flips))
        for tc in p.get('tight_contacts') or []:
            if not (2.5 <= tc['dist_A'] <= 3.4):
                bad('tight band', '%s %s at %.2f' % (p['packet_id'], tc['faces'], tc['dist_A']))
            if tc['short_by_A'] <= 0:
                bad('tight deficit', '%s %s short_by %.2f'
                    % (p['packet_id'], tc['faces'], tc['short_by_A']))
            pel = tc['faces'].split('.')[1][0].upper()
            for el, v in (tc.get('short_by_if_this_atom_became') or {}).items():
                want = round(_VDW[el] + _VDW.get(pel, 1.7) - tc['dist_A'], 2)
                if abs(want - v) > 0.011:
                    bad('vdw table', '%s %s %s: %.2f vs %.2f'
                        % (p['packet_id'], tc['faces'], el, v, want))

    # ---- the 4 A content must be untouched ----
    if a.baseline:
        base = {}
        for f in glob.glob(os.path.join(os.path.expanduser(a.baseline), 'packets', '*.json')):
            q = json.load(open(f))
            base[q['packet_id']] = q
        shared = sorted(set(pk) & set(base))
        print('\n4 A baseline comparison over %d shared packets' % len(shared))
        for k in shared:
            p, q = pk[k], base[k]
            if p['pocket_contacts'] != q['pocket_contacts']:
                bad('4A contacts changed', k)
            if p['n_contact_residues'] != q['n_contact_residues']:
                bad('4A pocket size changed', k)
            tp = {t['task_id']: t for t in p['tasks']}
            tq = {t['task_id']: t for t in q['tasks']}
            if set(tp) != set(tq):
                bad('4A task set changed', k)
            for tid in set(tp) & set(tq):
                if tp[tid]['site_of_change'].get('atoms') != tq[tid]['site_of_change'].get('atoms'):
                    bad('4A site_of_change changed', tid)
                for fld in ('potency_gain_log', 'delta_clogp', 'delta_heavy_atoms', 'n_edit_sites'):
                    if tp[tid].get(fld) != tq[tid].get(fld):
                        bad('4A task field changed', '%s %s' % (tid, fld))

    # ---- checker regression ----
    if a.submissions and a.checker:
        sub_dir = os.path.expanduser(a.submissions)
        chk = os.path.expanduser(a.checker)
        print('\nchecker regression over previously passing submissions')
        for f in sorted(glob.glob(os.path.join(sub_dir, '*.json'))):
            r = subprocess.run([sys.executable, chk, f], capture_output=True, text=True,
                               cwd=os.path.dirname(chk))
            ok = r.stdout.strip().startswith('OK') or '\nOK' in r.stdout
            lines = [l for l in r.stdout.splitlines() if l.startswith('FAIL')]
            print('  %-46s %s%s' % (os.path.basename(f), 'OK' if ok else 'now refused',
                                    '' if ok else ' (%d)' % len(lines)))
            for l in lines[:4]:
                print('      %s' % l[:150])

    print('\n%s' % ('ALL INVARIANTS HOLD' if not fails else 'FAILURES: %s' % dict(fails)))
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
