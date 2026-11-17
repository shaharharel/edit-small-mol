#!/usr/bin/env python
"""Per-arm MOLECULE quality and REASONING groundedness for the pocket cohort ablation.

The cohort scorer (score_pocket_swap_cohort.py) answers "does the output CHANGE when the
pocket changes" -- divergence, recovery, citation fidelity. It cannot answer "are the
molecules or the reasoning WORSE", because a different molecule is not a worse molecule.
This file answers that, and keeps the two questions apart:

  MOLECULES   validity, QED, SA, MW, and -- the one that matters -- Tc to the INPUT
              molecule. The task is an analogue edit, so drifting away from the input is
              not creativity, it is losing the brief. Also tracks the two degenerate
              escapes: returning the input unchanged, and collapsing the 8 samples onto
              one answer.

  REASONING   residues NAMED in the sentence, split three ways: named and in the table the
              model was shown, named and in the TRUE pocket, named and in neither (i.e.
              invented). strip_pocket's citation fidelity of 0.036 says it stops citing the
              table; only the "invented" column distinguishes stopping from hallucinating,
              and those are opposite conclusions about whether the reasoning degrades.

Sampled generations only -- the greedy draw is generations[0] and would weight one decode
differently across arms.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.Chem import rdMolDescriptors
from rdkit import DataStructs

RDLogger.DisableLog('rdApp.*')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GENS = os.path.join(ROOT, 'experiments/covalentformer/v6/pocket_swap_cohort_gens.jsonl')
OUT = os.path.join(ROOT, 'results/paper_evaluation/pocket_arm_quality.json')

try:  # RDKit ships sascorer in Contrib, which is not on sys.path by default
    from rdkit.Chem import RDConfig
    sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
    import sascorer
except Exception:
    sascorer = None

MFP = rfg.GetMorganGenerator(radius=2, fpSize=2048)
RESIDUE = re.compile(r'\b([A-Z]{3})\s?(\d{1,4})\b')
DIST = re.compile(r'\d\.\d{1,2}\s?(?:A|Å)')
ARMS = ['true', 'true_b', 'corrupt_25', 'corrupt_50', 'swap_all',
        'shuffle_residue', 'shuffle_dist', 'strip_pocket']


def mol(s):
    return Chem.MolFromSmiles(s) if s else None


def main():
    rows = [json.loads(l) for l in open(GENS)]
    per_arm = defaultdict(lambda: defaultdict(list))

    for r in rows:
        arm = r.get('swap_arm')
        if arm not in ARMS:
            continue
        inp = mol(r.get('input_smiles'))
        inp_fp = MFP.GetFingerprint(inp) if inp else None
        inp_can = Chem.MolToSmiles(inp) if inp else None
        shown = {x.upper() for x in (r.get('table_residues') or [])}
        true_res = {x.upper() for x in (r.get('true_table_residues') or [])}

        gens = [g for g in r['generations'] if g.get('decode') != 'greedy']
        cans = []
        for g in gens:
            m = mol(g.get('gen_smiles'))
            per_arm[arm]['valid'].append(1.0 if m else 0.0)
            if m:
                can = Chem.MolToSmiles(m)
                cans.append(can)
                per_arm[arm]['qed'].append(QED.qed(m))
                per_arm[arm]['mw'].append(Descriptors.MolWt(m))
                per_arm[arm]['logp'].append(Crippen.MolLogP(m))
                per_arm[arm]['heavy'].append(m.GetNumHeavyAtoms())
                per_arm[arm]['rotb'].append(rdMolDescriptors.CalcNumRotatableBonds(m))
                if sascorer is not None:
                    per_arm[arm]['sa'].append(sascorer.calculateScore(m))
                if inp_fp is not None:
                    per_arm[arm]['tc_to_input'].append(
                        DataStructs.TanimotoSimilarity(inp_fp, MFP.GetFingerprint(m)))
                    per_arm[arm]['dheavy'].append(
                        abs(m.GetNumHeavyAtoms() - inp.GetNumHeavyAtoms()))
                    per_arm[arm]['is_input'].append(1.0 if can == inp_can else 0.0)

            sent = g.get('gen_sentence') or ''
            named = {a.upper() + b for a, b in RESIDUE.findall(sent)}
            per_arm[arm]['n_named'].append(float(len(named)))
            per_arm[arm]['has_dist'].append(1.0 if DIST.search(sent) else 0.0)
            per_arm[arm]['sent_chars'].append(float(len(sent)))
            if named:
                per_arm[arm]['frac_in_shown'].append(len(named & shown) / len(named))
                per_arm[arm]['frac_in_true'].append(len(named & true_res) / len(named))
                per_arm[arm]['frac_invented'].append(
                    len(named - shown - true_res) / len(named))
            per_arm[arm]['names_any'].append(1.0 if named else 0.0)

        if gens:
            per_arm[arm]['uniq_frac'].append(len(set(cans)) / len(gens))

    cols = ['valid', 'qed', 'sa', 'tc_to_input', 'dheavy', 'is_input', 'uniq_frac',
            'mw', 'logp', 'rotb', 'names_any', 'n_named', 'frac_in_shown',
            'frac_in_true', 'frac_invented', 'has_dist', 'sent_chars']
    res = {a: {c: (float(np.mean(per_arm[a][c])) if per_arm[a][c] else None)
               for c in cols} for a in ARMS}
    for a in ARMS:
        res[a]['n_gen'] = len(per_arm[a]['valid'])

    hdr = ['arm', 'valid', 'QED', 'SA', 'Tc→input', 'dHeavy', '=input',
           'uniq', 'names', '#res', 'in_shown', 'in_true', 'invent', 'has_d']
    keys = ['valid', 'qed', 'sa', 'tc_to_input', 'dheavy', 'is_input', 'uniq_frac',
            'names_any', 'n_named', 'frac_in_shown', 'frac_in_true', 'frac_invented',
            'has_dist']
    print('%-16s' % hdr[0] + ''.join('%9s' % h for h in hdr[1:]))
    for a in ARMS:
        line = '%-16s' % a
        for k in keys:
            v = res[a][k]
            line += '%9s' % ('--' if v is None else '%.3f' % v)
        print(line)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print('\nwrote %s' % OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
