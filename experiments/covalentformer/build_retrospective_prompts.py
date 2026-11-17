#!/usr/bin/env python
"""W3 stage 3: turn the year-split series into prompts in the format the model was trained on.

The prompt is the BLIND variant (`sft_blind.jsonl`), verbatim, including the
"No pocket structure is provided." line. ChEMBL series have no deposited pocket for most
members, and inventing a contact table would be worse than omitting it: the model is
trained to cite only residues it was shown, so a fabricated table would license fabricated
geometry. Blind also makes the test harder and cleaner -- it asks whether the model can
advance a series from ligand structure alone.

WHICH EARLY MEMBERS BECOME PROMPTS. Not all of them. A chemist advances the compounds that
look worth advancing, so we take the most potent early members, which is both the realistic
choice and keeps the generation budget finite. `--per-series` controls it.

WHAT GETS CARRIED THROUGH for scoring, never into the prompt:
    late_smiles   every post-cutoff member -- the answer key
    early_smiles  every pre-cutoff member -- needed because a generation that reproduces a
                  molecule already known BEFORE the cutoff is not a prediction, and the
                  existing known-SAR scorer already learned this lesson the hard way.
"""
from __future__ import annotations

import argparse
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V6 = os.path.join(ROOT, 'experiments/covalentformer/v6')

# Taken verbatim from sft_blind.jsonl so the prompt distribution is the training one.
TEMPLATE = """### Instruction:
You are a medicinal chemist proposing a single-step analogue of a ligand whose crystal structure in its target binding site has been measured.
You are given the ligand's SMILES and, where available, a table of its measured protein contacts: for each ligand heavy atom, the nearest protein atom it faces, the distance, the angle where one is defined, and the interaction typing.
Propose one analogue and state what the change does to that binding site, in a single sentence.
Name only residues that appear in the contact table you were given. Where a contact is flagged uncertain, do not cite it as established. Then give the analogue's SMILES on its own line.
Answer with the sentence, then a line of the form 'SMILES: <smiles>'.

### Input:
TARGET: %s
INPUT SMILES: %s

No pocket structure is provided.

### Response:
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--series', default=os.path.join(
        ROOT, 'data/tier4_scored/sec7_retrospective_series.json'))
    ap.add_argument('--leakage', default=os.path.join(
        ROOT, 'results/paper_evaluation/sec7_retrospective_leakage.json'))
    ap.add_argument('--per-series', type=int, default=4)
    ap.add_argument('--kinase-controls', type=int, default=21,
                    help='how many non-covalent series to carry as the control stratum')
    ap.add_argument('--allow-degraded', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(V6, 'retrospective_prompts.jsonl'))
    a = ap.parse_args()

    series = json.load(open(a.series))['series']
    leak = {(s['target_chembl_id'], s['scaffold']): s
            for s in json.load(open(a.leakage))['series']}

    ok = {'usable'} | ({'degraded'} if a.allow_degraded else set())
    clean = []
    for s in series:
        v = leak.get((s['target_chembl_id'], s['scaffold']))
        if v and v['verdict'] in ok:
            s = dict(s); s['leakage_verdict'] = v['verdict']
            clean.append(s)
    cov = [s for s in clean if s['stratum'] == 'covalent']
    kin = [s for s in clean if s['stratum'] == 'kinase']
    random.Random(a.seed).shuffle(kin)
    kin = kin[:a.kinase_controls]
    chosen = cov + kin
    print('series: %d covalent + %d kinase controls (leakage %s)'
          % (len(cov), len(kin), '/'.join(sorted(ok))))

    rows = []
    for s in chosen:
        cut = s['cutoff_year']
        early = [m for m in s['members'] if m['year'] <= cut]
        late = [m for m in s['members'] if m['year'] > cut]
        late_smis = sorted({m['smiles'] for m in late})
        early_smis = sorted({m['smiles'] for m in early})
        # most potent early members first; unmeasured potency goes last
        early.sort(key=lambda m: (m['pact'] is None, -(m['pact'] or 0)))
        for m in early[:a.per_series]:
            rows.append(dict(
                pair='%s/%s' % (s['target_chembl_id'], m['mol']),
                programme=s['target_name'] or s['target_chembl_id'],
                target=s['target_chembl_id'],
                stratum=s['stratum'], leakage_verdict=s['leakage_verdict'],
                scaffold=s['scaffold'], cutoff_year=cut,
                input_smiles=m['smiles'], input_mol=m['mol'],
                input_year=m['year'], input_pact=m['pact'],
                n_early=len(early_smis), n_late=len(late_smis),
                late_smiles=late_smis, early_smiles=early_smis,
                split='retrospective',
                prompt=TEMPLATE % (s['target_chembl_id'], m['smiles'])))

    with open(a.out, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    nc = sum(1 for r in rows if r['stratum'] == 'covalent')
    print('wrote %s' % a.out)
    print('  %d prompts (%d covalent, %d control) over %d series'
          % (len(rows), nc, len(rows) - nc, len(chosen)))
    print('  answer-key size: %d late molecules total'
          % sum(r['n_late'] for r in rows))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
