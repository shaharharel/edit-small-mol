#!/usr/bin/env python
"""Draw input and analogue side by side with the edit highlighted, for the 2D A/B trial.

    python experiments/covalentformer/w4_render_task_2d.py \
        --pkg ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent \
        --tasks /tmp/trial_tasks.json --out-dir /tmp/arm_a/png

WHAT IS HIGHLIGHTED, AND WHY IT IS NOT DECORATION. On the INPUT, the atoms of `site_of_change` --
the atoms the edit touches, which are the atoms whose contact rows the labeller is supposed to
reason from. On the ANALOGUE, the atoms absent from the MCS, i.e. what the edit put there. So the
picture answers the one question SMILES makes expensive: where did the change happen, and what is
now in that place. It does NOT add information to the packet; the contact table remains the only
evidence and the drawing carries no distances.

The input's contacting atoms are NOT annotated with residue labels. That was the first design and it
is wrong for a trial: it would put pocket information into the arm that has pictures and none into
the arm that does not, so a difference between the arms could be the residues rather than the
drawing. Both arms get exactly the same evidence; only the depiction differs.

Atom names in a packet are element+index in the input SMILES' atom order, the convention the builder
verified per packet, so they map back without re-deriving anything.
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def name_index(mol):
    counts, index = collections.Counter(), {}
    for at in mol.GetAtoms():
        el = at.GetSymbol()
        counts[el] += 1
        index['%s%d' % (el, counts[el])] = at.GetIdx()
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--tasks', required=True, help='JSON list of task_ids to render')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--size', type=int, default=520)
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Draw, rdFMCS, AllChem
    from rdkit.Chem.Draw import rdMolDraw2D
    RDLogger.DisableLog('rdApp.*')

    pkg = os.path.expanduser(a.pkg)
    out = os.path.expanduser(a.out_dir)
    os.makedirs(out, exist_ok=True)
    want = set(json.load(open(a.tasks)))

    by_packet = collections.defaultdict(list)
    for t in want:
        by_packet[t.split('::')[0]].append(t)

    done = 0
    for pid, tids in sorted(by_packet.items()):
        packet = json.load(open(os.path.join(pkg, 'packets', '%s.json' % pid)))
        A = Chem.MolFromSmiles(packet['input_smiles'])
        if A is None:
            continue
        idx = name_index(A)
        tasks = {t['task_id']: t for t in packet['tasks']}
        for tid in sorted(tids):
            t = tasks.get(tid)
            if t is None:
                continue
            B = Chem.MolFromSmiles(t['analogue_smiles'])
            if B is None:
                continue
            # CHANGED and ATTACHMENT POINT are different claims and must not look the same.
            # Painting them one colour made whole RETAINED rings light up as "this changed", which
            # three of four trial labellers reported independently.
            soc = (t.get('site_of_change') or {}).get('atoms') or []
            chg = [idx[x['atom']] for x in soc if x['atom'] in idx and x.get('role') == 'CHANGED']
            att = [idx[x['atom']] for x in soc if x['atom'] in idx and x.get('role') != 'CHANGED']
            hi_a = chg + att

            mcs = rdFMCS.FindMCS([A, B], timeout=20, completeRingsOnly=True,
                                 ringMatchesRingOnly=True)
            mA = mB = ()
            if mcs and mcs.numAtoms:
                q = Chem.MolFromSmarts(mcs.smartsString)
                mA, mB = A.GetSubstructMatch(q), B.GetSubstructMatch(q)

            # THE ANALOGUE SIDE IS NOT JUST "ATOMS OUTSIDE THE MCS". For CF3 -> CH3 the methyl
            # carbon maps onto the CF3 carbon, so nothing is outside the MCS and the analogue panel
            # came out completely unpainted -- the labeller saw three atoms removed and no sign of
            # what replaced them. Measured directly: hi_b was empty for that swap. The analogue site
            # is therefore the unmatched atoms PLUS the atoms matched to an input atom that is
            # itself part of the edit, which makes the two panels symmetric.
            a2b = {a: b for a, b in zip(mA, mB)}
            site_a = set(hi_a)
            hi_b = [j for j in range(B.GetNumAtoms()) if j not in set(mB)]
            hi_b += [a2b[i] for i in site_a if i in a2b]
            hi_b = sorted(set(hi_b))

            # COMMON-CORE ALIGNMENT. Left to itself RDKit lays the analogue out in its own atom
            # order, often rotated or mirrored, so the two panels cannot be diffed by eye -- every
            # trial labeller said so. Generating the analogue's depiction against the input's
            # coordinates through the MCS puts the shared core in the same place in both frames,
            # which is the single change that makes a side-by-side pair readable as a pair.
            AllChem.Compute2DCoords(A)
            aligned = False
            if mA and mB:
                try:
                    AllChem.GenerateDepictionMatching2DStructure(
                        B, A, atomMap=list(zip(mB, mA)), acceptFailure=True)
                    aligned = True
                except Exception:
                    aligned = False
            if not aligned:
                AllChem.Compute2DCoords(B)

            # A TRANSLUCENT BAND, NOT A TRACED OUTLINE. At width 20 the highlight drew a thick
            # parallel line along every bond, and a fully highlighted SATURATED ring then read as
            # aromatic -- reproduced directly: 4-methylcyclohexyl rendered as a quinoid ring, and a
            # methyl was read as a vinyl. That is a wrong-structure error caused by the annotation,
            # which is worse than no annotation. Width 8 with a pale fill keeps bond order legible.
            CHG_A, ATT_A = (1.0, 0.72, 0.45), (0.80, 0.88, 1.0)
            CHG_B = (0.55, 0.85, 0.60)

            def _inc(mol, atoms):
                keep = set(atoms)
                return [b.GetIdx() for b in mol.GetBonds()
                        if b.GetBeginAtomIdx() in keep and b.GetEndAtomIdx() in keep]

            hc_a = {i: CHG_A for i in chg}
            hc_a.update({i: ATT_A for i in att if i not in set(chg)})
            hb_a = _inc(A, chg)
            hc_b = {i: CHG_B for i in hi_b}
            hb_b = _inc(B, hi_b)

            d = rdMolDraw2D.MolDraw2DCairo(a.size, a.size)
            d.drawOptions().addStereoAnnotation = True   # the batch has stereochemistry-only edits
            d.drawOptions().highlightBondWidthMultiplier = 8
            d.drawOptions().fillHighlights = True
            rdMolDraw2D.PrepareAndDrawMolecule(
                d, A, highlightAtoms=list(hc_a), highlightAtomColors=hc_a,
                highlightBonds=hb_a, highlightBondColors={i: CHG_A for i in hb_a})
            d.FinishDrawing()
            png_a = d.GetDrawingText()

            d2 = rdMolDraw2D.MolDraw2DCairo(a.size, a.size)
            d2.drawOptions().addStereoAnnotation = True
            d2.drawOptions().highlightBondWidthMultiplier = 8
            d2.drawOptions().fillHighlights = True
            rdMolDraw2D.PrepareAndDrawMolecule(
                d2, B, highlightAtoms=list(hc_b), highlightAtomColors=hc_b,
                highlightBonds=hb_b, highlightBondColors={i: CHG_B for i in hb_b})
            d2.FinishDrawing()
            png_b = d2.GetDrawingText()

            safe = tid.replace('::', '--')
            with open(os.path.join(out, '%s__input.png' % safe), 'wb') as fh:
                fh.write(png_a)
            with open(os.path.join(out, '%s__analogue.png' % safe), 'wb') as fh:
                fh.write(png_b)
            done += 1

    print('rendered %d task(s) into %s' % (done, out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
