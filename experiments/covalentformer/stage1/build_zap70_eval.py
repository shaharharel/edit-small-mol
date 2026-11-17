#!/usr/bin/env python
"""Build the ZAP70 leave-one-out evaluation set for BOTH architectures.

THE TEST, per #233 and unchanged: ZAP70 has no hit->analogue pairs, so retrieval is posed as
LEAVE-ONE-OUT over the known actives. Each active seeds in turn; the target set is the OTHER
actives. "Did the model produce a known ZAP70 binder it was not given" is well-posed without
pairs, and has both floors -- the seed itself (a copier scores whatever the seed scores) and a
random covalent draw.

THE POCKET, and the approximation being made EXPLICITLY. The 56-d vector lives in a
LIGAND-SPECIFIC reaction frame, so strictly every seed wants its own cofolded pose. The ChEMBL
actives have no poses; the 59 distinct posed molecules we do have are our OWN generated
compounds with unmeasured activity. Seed quality dominates a retrieval test, so the seeds are the
REAL actives and the pocket is a representative vector taken from the reactive poses
(constraint_proj / inpaint_fixed, 1.78-1.95 A electrophile->SG, i.e. formed-bond geometry).

That approximation has a measured size: across 80 reactive poses the pocket vectors differ by
mean pairwise L2 4.39 against a mean-vector norm of 21.85, about 20%. It is NOT assumed harmless.
--n-pockets emits the same seeds under several DIFFERENT pose-derived vectors so the spread in
the downstream metric can be reported rather than asserted. And the standing result that the
model barely uses the pocket at all (#244, shuffle beats real 18/18) bounds the cost from the
other side.

RXN VECTOR. ZAP70-Cys346 is a cysteine acrylamide reaction: electrophile C, nucleophile CYS.
pre = post = [elem one-hot, nuc one-hot, geometry], delta = 0.

The geometry is MEASURED FROM THE POSE, not declared unknown. My first version of this file set
both validity flags to 0 on the reasoning that we have no crystal structure -- which was wrong
twice over. The pose IS the geometry (1.85 A electrophile->SG, i.e. formed-bond), and a zero
validity flag appears in 0.0% of the 2,360 training rows, so "unknown" is an input the model has
literally never seen. One component, n_ifp, has no ZAP70 producer; it is filled from the training
median and that substitution is printed at build time rather than buried.

PROMPT FORMAT, now RESOLVED. An earlier version of this file carried its own hand-written rung-3
instruction and it was wrong twice over -- a collapsed pocket rendering and a generic task line
where the corpus uses one of six OP-SPECIFIC clauses. #248 is the precedent for how badly that
reads: a format mismatch and a capability loss are indistinguishable in the score. The prompt is
now built by rung3_prompt.build_instruction, which reproduces the trained corpus CHARACTER-EXACTLY
on 2360/2360 train and 373/373 test rows.
"""
from __future__ import annotations
import os, sys, csv, json, math, argparse, random
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, '..', 'stage0'))
from build_covrxn_features import NUC_RES, ELEMS

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

ACRYL = Chem.MolFromSmarts('C=CC(=O)[NX3]')


def rxn_vector(ang, dih, n_ifp, elem='C', nuc='CYS'):
    """21-d state, doubled + zero delta = 63-d, exactly rxn_state()'s layout.

    ang/dih come from the POSE (measured by zap70_pocket_adapter.rxn_geometry). An earlier version
    of this function set both validity flags to 0 to signal "unknown". That was a silent
    out-of-distribution input: 0.0% of the 2,360 training rows carry a zero flag, so the model has
    never seen one. n_ifp has no ZAP70 producer and is supplied from the TRAINING MEDIAN by the
    caller -- the one genuinely substituted number, named rather than hidden.
    """
    e = np.zeros(len(ELEMS), np.float32)
    if elem not in ELEMS:
        sys.exit('FATAL: electrophile element %r absent from ELEMS %s' % (elem, ELEMS))
    e[ELEMS.index(elem)] = 1.0
    n = np.zeros(len(NUC_RES), np.float32)
    if nuc not in NUC_RES:
        sys.exit('FATAL: nucleophile %r absent from NUC_RES %s' % (nuc, NUC_RES))
    n[NUC_RES.index(nuc)] = 1.0
    g = np.array([
        ang / 180.0, 1.0,
        math.sin(math.radians(dih)), math.cos(math.radians(dih)), 1.0,
        n_ifp / 50.0,
    ], np.float32)
    state = np.concatenate([e, n, g])
    # pre == post, delta == 0: the reaction is a single known cysteine-acrylamide addition and we
    # have ONE pose, not a before/after pair. 0.3% of training rows also carry a zero delta.
    return np.concatenate([state, state, np.zeros_like(state)])


# The rung-3 prompt is NOT rebuilt here. This file used to carry its own hand-written renderer,
# and it was wrong in two ways at once: a collapsed pocket rendering and a generic task line
# where the corpus uses an OP-specific one. rung3_prompt.build_instruction reproduces the trained
# corpus CHARACTER-EXACTLY on 2360/2360 train and 373/373 test rows, and that is the only
# renderer allowed to touch a ZAP70 prompt.
from rung3_prompt import build_instruction                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--actives', default='data/zap70/docking_results.csv')
    ap.add_argument('--pockets', required=True, help='jsonl from zap70_pocket_adapter.py')
    ap.add_argument('--n-pockets', type=int, default=3,
                    help='distinct pose-derived vectors to emit, to measure the approximation')
    ap.add_argument('--acryl-only', action='store_true',
                    help='restrict seeds to acrylamide actives (matched to our covalent training)')
    ap.add_argument('--op', default='GROW',
                    help='which of the six trained task clauses to ask for (ZAP70 rows have no '
                         'op label, so this is a CHOICE and is stamped into every row)')
    ap.add_argument('--seed', type=int, default=20260922)
    ap.add_argument('--train', default='data/covrxn_clean2/train.jsonl',
                    help='source of the n_ifp median, the one substituted feature')
    ap.add_argument('--out-dir', default='data/zap70')
    a = ap.parse_args()
    rng = random.Random(a.seed)

    pk = [json.loads(l) for l in open(a.pockets)]
    if not pk:
        sys.exit('FATAL: no pocket vectors in %s' % a.pockets)
    # pick n distinct pose-derived vectors, spread across the file rather than the first n
    idx = sorted(rng.sample(range(len(pk)), min(a.n_pockets, len(pk))))
    chosen = [pk[i] for i in idx]
    print('pocket vectors: %d available, using %d (pose idx %s)'
          % (len(pk), len(chosen), [c['idx'] for c in chosen]))

    rows = list(csv.DictReader(open(a.actives)))
    acts = []
    for r in rows:
        m = Chem.MolFromSmiles(r['smiles'])
        if m is None:
            continue
        if a.acryl_only and not m.HasSubstructMatch(ACRYL):
            continue
        acts.append({'chembl': r['chembl_id'], 'smiles': Chem.MolToSmiles(m),
                     'pIC50': float(r['pIC50_exp'])})
    print('seeds: %d actives%s' % (len(acts), ' (acrylamide only)' if a.acryl_only else ''))

    # n_ifp: no ZAP70 producer exists, so take the TRAINING MEDIAN and say so out loud. It is the
    # only fabricated component of the reaction vector; everything else is measured from the pose.
    tr = np.array([json.loads(l)['rxn'] for l in open(a.train)], dtype=float)
    n_ifp = float(np.median(tr[:, 20]) * 50.0)       # index 20 = last of the pre-state's 21 dims
    print('n_ifp substituted from the training median: %.1f  (the ONE fabricated rxn feature)'
          % n_ifp)
    if (tr[:, 16] == 0).any() or (tr[:, 19] == 0).any():
        print('NOTE: some training rows DO carry zero validity flags.')

    os.makedirs(a.out_dir, exist_ok=True)
    tag = '_acryl' if a.acryl_only else ''

    for pi, p in enumerate(chosen):
        ang = p.get('angle_elec_nuc_cb'); dih = p.get('dihedral_nbr_elec_nuc_cb')
        if ang is None or dih is None:
            sys.exit('FATAL: pose %s carries no measured reaction geometry. Re-run '
                     'zap70_pocket_adapter.py with the current version, which emits it; do NOT '
                     'fall back to zero validity flags -- the model has never seen them.'
                     % p.get('idx'))
        rxn = rxn_vector(ang, dih, n_ifp).tolist()
        print('  pose %s geometry: angle %.1f deg, dihedral %.1f deg' % (p['idx'], ang, dih))
        # --- CovRXN format -------------------------------------------------------------------
        fc = os.path.join(a.out_dir, 'zap70_covrxn%s_p%d.jsonl' % (tag, pi))
        with open(fc, 'w') as fo:
            for s in acts:
                fo.write(json.dumps({
                    'hit': s['smiles'],
                    # LEAVE-ONE-OUT: the "analogue" slot holds the seed itself so the harness has a
                    # parseable reference; the REAL target set is every OTHER active and is applied
                    # at scoring time, never here.
                    'analogue': s['smiles'],
                    'protein': 'ZAP70', 'op': a.op, 'warhead': 'KEEP',
                    'rxn': rxn, 'pocket': p['pocket'],
                    'chembl': s['chembl'], 'pIC50': s['pIC50'], 'pocket_pose': p['idx'],
                }) + '\n')
        # --- LLM rung-3 format ---------------------------------------------------------------
        fl = os.path.join(a.out_dir, 'zap70_rung3%s_p%d.jsonl' % (tag, pi))
        with open(fl, 'w') as fo:
            for s in acts:
                # op=GROW -> "grow the substituent", one of the SIX task clauses the corpus uses.
                # ZAP70 rows carry no op label, so one must be chosen; GROW is the hit-to-lead
                # default and is named here rather than left implicit. Changing it changes the
                # task the model is asked to do, not just the wording.
                instr = build_instruction(s['smiles'], p['pocket'], a.op, elec='C')
                fo.write(json.dumps({
                    'instruction': instr,
                    'output': 'Residue: CYS\nAnalogue: %s' % s['smiles'],
                    'hit': s['smiles'], 'analogue': s['smiles'],
                    'nucleophile': 'CYS', 'op': a.op, 'warhead': 'KEEP',
                    'chembl': s['chembl'], 'pIC50': s['pIC50'], 'pocket_pose': p['idx'],
                }) + '\n')
        print('  pose %d -> %s , %s (%d rows each)' % (p['idx'], fc, fl, len(acts)))

    print('\nSCORING NOTE, so it is not lost: the reference in these files is the SEED, which makes'
          '\nexact-match against it a COPY detector, not a retrieval score. Retrieval must be scored'
          '\nagainst the other actives with the seed EXCLUDED -- that is the leave-one-out.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
