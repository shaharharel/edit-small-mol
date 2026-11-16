#!/usr/bin/env python
"""Redraw every card's two molecules on one shared frame, in place in a built items.json.

THE PROBLEM. The builder draws each molecule with its own call to Compute2DCoords, so the two
depictions on a card are laid out independently. On the BTK pair (122776|6|7) that puts the
pyrrolopyrimidine core top-left in the input and bottom-right, mirrored, in the analogue. The
edit is a piperidine shrinking to an azetidine -- about twelve atoms out of forty -- and a
reviewer cannot see it, because every atom on the card has moved. They end up re-deriving the
structure instead of judging the reason, which is the one thing we asked them for.

THE FIX. The MCS is already computed to highlight the changed atoms; it is reused here as a
depiction template, so the shared scaffold gets the SAME coordinates in both drawings and only
the part that actually changed moves.

IN PLACE, AND ONLY THE TWO SVG FIELDS. Rebuilding items.json from the corpus would re-derive
every field, and the live file is what 200 cards' worth of ids and reviewer progress point at.
This rewrites svg_a and svg_b and copies everything else through byte-for-byte, so a card a
reviewer has already judged is the same card afterwards.

    python experiments/covalentformer/lit_intent_review/align_app_depictions.py \
        --items app/items.json --out app/items.json
"""
from __future__ import annotations

import argparse
import json
import os

from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog('rdApp.*')


def svg(mol, highlight=(), w=230, h=180):
    """Identical to the builder's, so a redrawn card is indistinguishable from a rebuilt one."""
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=list(highlight),
                                       highlightAtomColors={i: (1.0, 0.62, 0.21)
                                                            for i in highlight})
    d.FinishDrawing()
    return d.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>\n", '')


def aligned_pair(sa, sb, timeout=6):
    """-> (svg_a, svg_b, note). One MCS, used for BOTH the highlight and the shared frame."""
    a, b = Chem.MolFromSmiles(sa or ''), Chem.MolFromSmiles(sb or '')
    if a is None or b is None:
        return None, None, 'unparseable'
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(a)

    patt, ha, hb, note = None, (), (), 'aligned'
    try:
        r = rdFMCS.FindMCS([a, b], timeout=timeout, ringMatchesRingOnly=True)
        if r and r.smartsString and not r.canceled:
            patt = Chem.MolFromSmarts(r.smartsString)
    except Exception:
        patt = None
    if patt is not None:
        ma, mb = set(a.GetSubstructMatch(patt)), set(b.GetSubstructMatch(patt))
        ha = tuple(i for i in range(a.GetNumAtoms()) if i not in ma)
        hb = tuple(i for i in range(b.GetNumAtoms()) if i not in mb)

    # the analogue is built AROUND the shared scaffold's coordinates. acceptFailure is not used:
    # if the constrained layout cannot be made, an unconstrained one is better than no drawing,
    # and the card is counted as unaligned rather than quietly reported as aligned.
    try:
        if patt is None:
            raise ValueError('no mcs')
        rdDepictor.GenerateDepictionMatching2DStructure(b, a, refPatt=patt)
    except Exception:
        rdDepictor.Compute2DCoords(b)
        note = 'no shared frame'
    return svg(a, ha), svg(b, hb), note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--timeout', type=int, default=6)
    a = ap.parse_args()

    raw = json.load(open(a.items))
    items = raw if isinstance(raw, list) else raw.get('items', [])
    done, skipped, notes = 0, 0, {}
    for it in items:
        sa, sb = it.get('smiles_a'), it.get('smiles_b')
        if not (sa and sb and it.get('svg_a')):
            skipped += 1
            continue
        va, vb, note = aligned_pair(sa, sb, a.timeout)
        notes[note] = notes.get(note, 0) + 1
        if va and vb:
            it['svg_a'], it['svg_b'] = va, vb
            done += 1
        else:
            skipped += 1

    tmp = a.out + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(raw, fh)
    os.replace(tmp, a.out)
    print('redrawn %d cards, skipped %d -> %s' % (done, skipped, a.out))
    print('  %s' % notes)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
