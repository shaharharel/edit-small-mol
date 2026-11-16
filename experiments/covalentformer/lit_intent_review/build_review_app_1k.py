#!/usr/bin/env python3
"""Build the 1,000-card design-intent review app from a pre-selected JSONL.

WHY A SECOND BUILDER RATHER THAN A FLAG ON THE FIRST. `build_review_app.py` does its own sampling:
it reads a resolved-pairs CSV plus the raw submissions and packets, strata-quotas them and draws
100 cards. The selection for this round was made upstream instead -- potency-ordered within-assay
triplets, salts stripped to the parent, MW filtered, classified by whether the stated reason makes a
structural claim, and interleaved one structural / one not across the first 200 slots. Folding all
of that into the old builder's quota logic would have meant two sampling schemes fighting each
other. This reads the finished selection and renders it, nothing more.

WHAT IS PRESERVED FROM THE ORIGINAL, deliberately:
  * the potency delta is withheld until a verdict is submitted (`after_submit`). Told the analogue
    is a hundred times better, a reviewer rationalises almost any reason for it. This matters more
    here than it did at 101 cards: 58.8% of the full literature set are edits that did NOT improve
    potency, and this round is drawn from the 41.2% that did.
  * the paper quote is carried but shown behind a toggle, so the reason is judged as a reason.
  * the property table stays short -- MW, cLogP, TPSA, HBD, HBA, RotB. A longer table reads as the
    thing under review, and it is not.
  * changed atoms are highlighted on both depictions via the MCS.

WHAT IS NEW:
  * `structure`: present only when the pair's reason makes a structural claim AND we hold a cofolded
    complex. It carries the pocket evidence (target, which residues the input contacts, whether both
    molecules have a pose) and the pose paths, so the card can render a structure note above the
    property block and make the molecule clickable.
  * `slot` and `arm`, so the interleaved head is served in order rather than shuffled.

    python build_review_app_1k.py \
        --selection data/lit_triplets/report_1k_potency_ordered.jsonl --out app
"""
import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (AllChem, Crippen, Descriptors, rdDepictor, rdFMCS,
                        rdMolDescriptors)
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog('rdApp.*')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def svg(mol, highlight=(), w=230, h=180):
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=list(highlight),
                                       highlightAtomColors={i: (1.0, 0.62, 0.21)
                                                            for i in highlight})
    d.FinishDrawing()
    return d.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>\n", '')


def changed(a, b):
    """Changed atoms on each side, AND the analogue redrawn on the input's frame.

    The two jobs share one MCS on purpose. Drawing each molecule with its own Compute2DCoords
    laid the same scaffold out differently on the two halves of a card -- on the BTK pair the
    core came out top-left in one and mirrored bottom-right in the other -- so every atom moved
    and the reviewer had to re-derive the structure before they could see the edit. Constraining
    the analogue to the input's coordinates leaves only the part that actually changed moving.
    """
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(a)
    try:
        r = rdFMCS.FindMCS([a, b], timeout=6, ringMatchesRingOnly=True)
        if not r or not r.smartsString:
            rdDepictor.Compute2DCoords(b)
            return (), ()
        p = Chem.MolFromSmarts(r.smartsString)
        ma, mb = set(a.GetSubstructMatch(p)), set(b.GetSubstructMatch(p))
        try:
            rdDepictor.GenerateDepictionMatching2DStructure(b, a, refPatt=p)
        except Exception:
            rdDepictor.Compute2DCoords(b)   # an unconstrained drawing beats no drawing
        return (tuple(i for i in range(a.GetNumAtoms()) if i not in ma),
                tuple(i for i in range(b.GetNumAtoms()) if i not in mb))
    except Exception:
        rdDepictor.Compute2DCoords(b)
        return (), ()


def props(m):
    return {'MW': round(Descriptors.MolWt(m), 1),
            'cLogP': round(Crippen.MolLogP(m), 2),
            'TPSA': round(rdMolDescriptors.CalcTPSA(m), 1),
            'HBD': rdMolDescriptors.CalcNumHBD(m),
            'HBA': rdMolDescriptors.CalcNumHBA(m),
            'RotB': rdMolDescriptors.CalcNumRotatableBonds(m)}


def pose_index():
    """(canonical SMILES, target) -> cif path.

    KEYED ON THE PAIR, NOT THE MOLECULE. The first version keyed on SMILES alone -- "find any
    cofold of this molecule" -- and 73 of 100 review cards ended up showing a pocket from a
    different protein than the card named: a molecule folded against thrombin attached to a card
    whose target was factor Xa, so the reviewer judged a pocket claim against the wrong structure.
    The cofold job name is ANCHOR__TARGET and already carries both halves; the only safe key is
    both.
    """
    idx = {}
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        if '__' not in job:
            continue
        anchor_id, target = job.split('__', 1)
        idx.setdefault((anchor_id, target), p)
    return idx


def chembl_id_map(smiles_iter):
    """canonical SMILES -> ChEMBL molecule id, so a pose can be looked up by (anchor_id, target)."""
    import sqlite3
    db = os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db')
    if not os.path.exists(db):
        return {}
    con = sqlite3.connect(db)
    want = sorted({s for s in smiles_iter if s})
    out = {}
    for i in range(0, len(want), 900):
        c = want[i:i+900]
        for smi, cid in con.execute(
                'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                'JOIN molecule_dictionary md USING (molregno) '
                'WHERE cs.canonical_smiles IN (%s)' % ','.join('?'*len(c)), c):
            out.setdefault(smi, cid)
    return out


def contacts_for(cif, smiles, max_dist=4.0, cap=8):
    """The residues this molecule touches, for the structure note. Read straight from the pose."""
    try:
        import numpy as np
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'w3', os.path.join(ROOT, 'experiments/covalentformer/build_w3_pocket_prompts.py'))
        w3 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(w3)
        prot, lig = w3.read_cofold(cif)
        if not prot or not lig:
            return None
        lxyz = np.asarray([L['xyz'] for L in lig])
        res = {}
        for P in prot:
            d = float(np.min(np.linalg.norm(lxyz - np.asarray(P['xyz']), axis=1)))
            if d <= max_dist:
                k = '%s%s' % (P['res'], P['rn'])
                res[k] = min(res.get(k, 9.9), round(d, 2))
        return sorted(res.items(), key=lambda kv: kv[1])[:cap]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selection', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'app'))
    ap.add_argument('--no-contacts', action='store_true',
                    help='skip reading poses for the contact list (much faster)')
    a = ap.parse_args()

    sel = [json.loads(l) for l in open(os.path.expanduser(a.selection))]
    sel.sort(key=lambda r: r['slot'])
    print('selection: %d cards' % len(sel))

    # POSES ARE ALWAYS INDEXED. The first version gated this on --no-contacts, which conflated
    # two different costs: building the SMILES->cif index is seconds, while reading every pose to
    # list its contacts is minutes. The flag now only skips the latter.
    poses = pose_index()
    idmap = chembl_id_map([r['input_smiles'] for r in sel] + [r['analogue_smiles'] for r in sel])
    print('poses indexed: %d (molecule, target) pairs | molecule ids resolved: %d'
          % (len(poses), len(idmap)))

    # THE RANKED PAPER LIST, not the extraction packets. Packets exist for the 98 papers that went
    # through a labelling round; this selection spans 493, so reading metadata from packets left
    # four fifths of the cards with no title, journal or doi -- the citation line the reviewer uses
    # to know what they are looking at.
    import csv as _csv
    docmeta = {}
    for d in _csv.DictReader(open(os.path.join(ROOT, 'data/literature_intent_papers_ranked.csv'))):
        docmeta[str(d['doc_id'])] = {'title': d.get('title'), 'journal': d.get('journal'),
                                     'year': d.get('year'), 'doi': d.get('doi')}
    print('document metadata available for %d papers' % len(docmeta))

    cards, n_struct, n_pose = [], 0, 0
    for r in sel:
        ma = Chem.MolFromSmiles(r['input_parent'])
        mb = Chem.MolFromSmiles(r['analogue_parent'])
        if ma is None or mb is None:
            continue
        ha, hb = changed(ma, mb)
        fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, 2048)
        fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, 2048)
        pk = docmeta.get(str(r['doc_id']), {})
        card = {
            'id': '%s|%s|%s' % (r['doc_id'], r['label_a'], r['label_b']),
            'slot': r['slot'], 'arm': r['arm'],
            'episode_id': '%s#%s' % (r['doc_id'], r['label_a']),
            'doc_id': r['doc_id'],
            'title': pk.get('title') or '', 'journal': pk.get('journal'),
            'year': pk.get('year'), 'doi': pk.get('doi'),
            'target': r.get('target_chembl_id'),
            'label_a': r['label_a'], 'label_b': r['label_b'],
            'smiles_a': r['input_parent'], 'smiles_b': r['analogue_parent'],
            'svg_a': svg(ma, ha), 'svg_b': svg(mb, hb),
            'props_a': props(ma), 'props_b': props(mb),
            'mw_max': round(max(Descriptors.MolWt(ma), Descriptors.MolWt(mb)), 1),
            'reason': r['reason'],
            # the toggle shows the paper's OWN sentence; the card shows the normalised intent.
            # They are different fields and conflating them is what put prose on every card.
            'quote': ' '.join((r.get('reason_verbatim') or r.get('evidence_quote') or '')
                              .split())[:600],
            'section': r.get('section'),
            'intent_class': r.get('intent_class'),
            'was_salt': r.get('was_salt', False),
            # THE STRUCTURE NOTE. Only when the reason makes a structural claim AND we hold a pose:
            # a pocket card beside a solubility argument is decoration, and 74% of these reasons
            # are not about the site at all.
            'structure': None,
            'after_submit': {
                'std_type': r.get('std_type'), 'p_input': r.get('p_input'),
                'p_analogue': r.get('p_analogue'), 'delta': r.get('delta_p'),
                'assay_id': r.get('assay_id'),
                'tanimoto': round(DataStructs.TanimotoSimilarity(fa, fb), 3),
            },
        }
        if r['n_structural'] >= 1:
            # the pose must be of THIS molecule against THIS card's target, or it does not ship
            tgt = r.get('target_chembl_id')
            ida = idmap.get(r['input_smiles'])
            idb = idmap.get(r['analogue_smiles'])
            pa = poses.get((ida, tgt)) if (ida and tgt) else None
            pb = poses.get((idb, tgt)) if (idb and tgt) else None
            if pa:
                n_pose += 1
                card['structure'] = {
                    'target': r.get('target_chembl_id'),
                    'signals': [k for k, v in r['structural_signals'].items() if v],
                    'job': os.path.basename(os.path.dirname(pa)),
                    'pose_a': os.path.relpath(pa, ROOT),
                    'pose_b': os.path.relpath(pb, ROOT) if pb else None,
                    'both_poses': bool(pb),
                    'contacts': None if a.no_contacts else contacts_for(pa, r['input_parent']),
                }
        card['is_structural'] = r['n_structural'] >= 1
        if card['is_structural']:
            n_struct += 1
        cards.append(card)

    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    json.dump(cards, open(os.path.join(out, 'items.json'), 'w'))
    print('wrote %s/items.json: %d cards from %d papers'
          % (out, len(cards), len({c['doc_id'] for c in cards})))
    print('  structural reasons   %d' % n_struct)
    print('  with a structure note%d' % n_pose)
    print('  both poses           %d' % sum(1 for c in cards
                                            if (c['structure'] or {}).get('both_poses')))
    head = cards[:200]
    print('  head alternates      %s'
          % all(head[i]['is_structural'] and not head[i+1]['is_structural']
                for i in range(0, min(len(head), 200) - 1, 2)))
    print('  cards with a title   %d' % sum(1 for c in cards if c['title']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
