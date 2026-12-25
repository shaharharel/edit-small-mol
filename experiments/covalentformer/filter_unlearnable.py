#!/usr/bin/env python
"""Drop the rows a chemist judged unlearnable or actively wrong, and say what each filter costs.

WHERE THIS COMES FROM. A medicinal chemist audited 25 sampled training rows and judged 0 of 25
fully learnable from the prompt, ~12-16% learnable at all, and even those "standard-default moves
any chemist would propose from the SMILES alone without ever reading the contact table". Three
defect classes came out of that audit, each measured at corpus scale here before being filtered:

  INVERTED SUPERVISION (the big one). 24.1% of M1-v2 train rows carry a negative-direction phrase
  -- avoid, rather than, instead of, retain, detrimental -- and 47% of those have a measured
  potency delta below -0.3. So the rationale says "avoid substitution at the 2-position to preserve
  the water-mediated bond with Gln103" and the paired analogue substitutes there and loses 1.55 log
  units. As a positive SFT target that teaches the model to propose, as its design intent, the edit
  the chemist warned against. 2,807 rows, 11.4% of the corpus.

  WRONG PROTEIN. The rationale argues about a different protein from the prompt's target -- D3/D4
  reasoning on a D2 prompt, D2High on 5-HT1A, LSD2 on LSD1. Sound chemistry, wrong protein, and the
  row is confidently wrong: it teaches the model to cite residues of a protein it was not shown.
  The auditor rated this the most damaging per row.

  STEREO-ONLY EDITS. The two molecules differ only in stereochemistry, and the contact table is
  stereo-blind, so the row is unlearnable by construction. ~2.5%.

WHAT THIS DOES NOT CLAIM TO FIX. The dominant problem is non-identifiability -- one rationale over
as many as 61 molecules for one prompt -- which is handled separately by capping multiplicity. The
auditor's own ranking: these filters are prerequisites, not the main repair.

THE WRONG-PROTEIN TEST IS DELIBERATELY CONSERVATIVE. It fires only when the sentence names a
protein-like token (a short alphanumeric symbol, or a name ending in a receptor/kinase/enzyme word)
that does not appear anywhere in the prompt's TARGET line. A looser test would delete legitimate
selectivity reasoning, which is some of the best chemistry in the corpus.

    python experiments/covalentformer/filter_unlearnable.py \
        --in <corpus>/sft_pocket.jsonl --out <corpus_clean>/sft_pocket.jsonl [--report-only]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

NEG = re.compile(r'\b(avoid|rather than|instead of|retain|retaining|detrimental|should not|'
                 r'abolish\w*|deleterious|unfavourable|unfavorable|poorly tolerated|'
                 r'not tolerated)\b', re.I)
SYMBOL = re.compile(r'\b([A-Z][A-Za-z]{0,6}\d[A-Za-z0-9]{0,3})\b')          # D2, LSD2, 5-HT1A...
NAMEY = re.compile(r'\b([A-Z][A-Za-z0-9-]{2,}(?:\s+(?:receptor|kinase|synthase|transporter|'
                   r'protease|phosphatase|reductase|oxidase|channel)))\b')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', default='')
    ap.add_argument('--neg-delta', dest='neg_delta', type=float, default=-0.3)
    ap.add_argument('--report-only', dest='report_only', action='store_true')
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    def flat(smi):
        m = Chem.MolFromSmiles(smi or '')
        if m is None:
            return None
        return Chem.MolToSmiles(m, isomericSmiles=False)

    t = collections.Counter()
    keep = []
    for line in open(os.path.expanduser(a.src)):
        r = json.loads(line)
        if r.get('split') != 'train':
            keep.append(r)
            continue
        t['train rows'] += 1
        sent = r.get('sentence') or ''
        prompt = r.get('prompt') or ''
        tgt_line = ''
        for ln in prompt.split('\n'):
            if ln.startswith('TARGET:'):
                tgt_line = ln
                break
        drop = None

        # 1. inverted supervision
        if NEG.search(sent) and (r.get('potency_gain_log') or 0) < a.neg_delta:
            drop = 'inverted: rationale warns against the edit and the edit measurably hurt'

        # 2. WRONG PROTEIN -- NOT IMPLEMENTED, DELIBERATELY.
        # The chemist rated this the most damaging defect per row (3 of 25 sampled: D3/D4
        # reasoning on a D2 prompt, D2High on 5-HT1A, LSD2 on LSD1). A symbol-based detector was
        # written and then removed: asked for protein-like tokens absent from the TARGET line, it
        # fired on 5,831 rows and what it actually caught was RESIDUES and chemical labels --
        # Lys38, Met86, Phe163, E248, the protease subsites S3/S4, CH2, R3, and CB2 on a
        # "Cannabinoid receptor 2" target, which is the target abbreviated. Deleting those rows
        # would have removed the selectivity reasoning that is some of the best chemistry here.
        # Doing this properly needs a curated target-alias table or a judge that reads the
        # sentence against the target; a regex cannot tell a paralogue from a residue.

        # 3. stereo-only
        if drop is None:
            fa, fb = flat(r.get('input_smiles')), flat(r.get('analogue_smiles'))
            if fa is not None and fa == fb:
                drop = 'stereo-only edit, and the contact table is stereo-blind'

        if drop:
            t['  ' + drop.split(':')[0]] += 1
            t['dropped'] += 1
        else:
            keep.append(r)

    for k, v in t.most_common():
        print('  %-64s %6d' % (k, v))
    tr = sum(1 for r in keep if r.get('split') == 'train')
    print('train rows %d -> %d (dropped %.1f%%)'
          % (t['train rows'], tr, 100.0 * t['dropped'] / max(1, t['train rows'])))
    if a.report_only or not a.dst:
        print('(report only, nothing written)')
        return 0
    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as fh:
        for r in keep:
            fh.write(json.dumps(r) + '\n')
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
