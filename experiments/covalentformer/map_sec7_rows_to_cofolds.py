#!/usr/bin/env python
"""Give the sec7 working CSV the id column the pose stage merges on, by matching SMILES.

WHY THIS IS NEEDED. All five pose samples crashed instantly with `KeyError: 'rescue_row_id'`
and the chain reported "phase4 OK" anyway, so sec7_145_full.csv was written with 35 of its 112
columns empty -- every Boltz confidence, every geometry term, the Vina rescore, the strain and
the pKa. The crash is a naming mismatch, not a missing computation:

    sec7_145_working.csv   row_id = covalentformer_sec7_<N>   (the cohort's own numbering)
    cofold predictions     item_<K> / decoy_item_<K>          (the Boltz YAML names)
    rescue_78_phase3.py    merges on `rescue_row_id`          (the rescue_78 cohort's name)

A SMILES join cannot work and the reason is informative: the 176 cofold entries hold only 124
distinct molecules, because the cohort kept one row per GENERATION and the model proposed several
of them more than once (one SMILES is shared by 8 item ids). So the join is POSITIONAL -- the CSV
and the manifest were written by the same pass in the same order -- but it is positional and
VERIFIED, never positional and assumed: every one of the 176 rows must agree with its manifest
entry on canonical SMILES or the script refuses and changes nothing. A silent positional join is
how a pose gets attached to the wrong molecule, which produces a complete, plausible, wrong table.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def canon(s):
    m = Chem.MolFromSmiles(str(s)) if s and str(s) != 'nan' else None
    return Chem.MolToSmiles(m) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--working', default=os.path.join(
        ROOT, 'data/tier4_scored/sec7_145_working.csv'))
    ap.add_argument('--manifest', default=os.path.join(
        ROOT, 'data/boltz_sec7_145/sec7_manifest.json'))
    ap.add_argument('--pred-dir', default=os.path.join(
        ROOT, 'data/boltz_sec7_145/sec7_out/boltz_results_sec7_stage/predictions'))
    ap.add_argument('--sample', type=int, default=4,
                    help='which diffusion sample to require on disk when reporting coverage')
    a = ap.parse_args()

    man = json.load(open(a.manifest))['items']
    df = pd.read_csv(a.working)
    if 'smiles' not in df.columns:
        print('REFUSING: no smiles column in %s' % a.working)
        return 2
    if len(man) != len(df):
        print('REFUSING: %d manifest entries against %d CSV rows -- the positional'
              ' correspondence cannot be checked' % (len(man), len(df)))
        return 2

    bad = [(i, df['row_id'][i], man[i]['name']) for i in range(len(df))
           if canon(df['smiles'][i]) != canon(man[i]['smiles'])]
    if bad:
        print('REFUSING: %d of %d rows disagree with their manifest entry on canonical SMILES,'
              ' e.g. %s' % (len(bad), len(df), bad[:3]))
        return 2
    names = [it['name'] for it in man]
    df['rescue_row_id'] = names
    miss = 0
    print('%d rows, all verified against the manifest by canonical SMILES (%d distinct molecules)'
          % (len(df), df['smiles'].map(canon).nunique()))

    on_disk = 0
    for n in names:
        if n and os.path.exists(os.path.join(a.pred_dir, n, '%s_model_%d.cif' % (n, a.sample))):
            on_disk += 1
    print('%d of those have model_%d.cif on disk' % (on_disk, a.sample))
    if on_disk < 0.9 * (len(df) - miss):
        print('WARNING: fewer than 90%% of matched rows have a structure -- check --pred-dir')

    df.to_csv(a.working, index=False)
    print('rewrote %s with a rescue_row_id column' % a.working)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
