#!/usr/bin/env python
"""W3 stage 3a: cofold every retrospective series input, so the series can be prompted WITH a pocket.

WHY THIS EXISTS. The surviving adapters are all the POCKET arm (checked: no blind arm was ever
trained on this corpus), and the ChEMBL series have no deposited structure for their input
molecule. There were three ways out and only one of them is honest:

  fabricate a contact table      REJECTED. The model is trained to cite only residues it was
                                 shown, so an invented table licenses invented geometry.
  prompt the pocket arm blind    REJECTED. 0 of its 12,392 training rows lack a contact table;
                                 blind prompting is straightforwardly out of distribution.
  COFOLD the input molecule      what this script prepares. The contact table is then derived
                                 from a predicted structure, exactly as mol1's was
                                 (`pdb: boltz_cofold`), and carries the same disclosure.

The disclosure travels with every number this produces: these are PREDICTED poses, 1-2 A
coordinate error, and the mol1 experience says the error lands hardest on the number the prompt is
most confident about. That is why the prompt builder downstream must use the `no_length` treatment
for any covalent contact rather than printing a cofold bond length.

PROTEIN SEQUENCES come from the local ChEMBL 36 database via target_components ->
component_sequences, so the sequence is the one ChEMBL itself associates with the target whose
activities defined the series. No manual UniProt lookups, nothing to transcribe wrongly.

MSA: --use_msa_server, one alignment per distinct target (10-ish, not 164), because the YAMLs are
grouped by target and Boltz caches per sequence. The sec7 run used a pre-computed ZAP70 MSA and
deliberately did NOT hit the server, to keep the alignment identical to an earlier batch; here
there is no earlier batch to match, so the server is the simplest correct option.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB = os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db')


def sequences_for(targets):
    """{target_chembl_id: sequence}. Longest component wins for multi-component targets."""
    con = sqlite3.connect(DB)
    q = """SELECT td.chembl_id, cs.sequence
           FROM target_dictionary td
           JOIN target_components tc ON tc.tid = td.tid
           JOIN component_sequences cs ON cs.component_id = tc.component_id
           WHERE td.chembl_id IN (%s) AND cs.sequence IS NOT NULL""" % (
        ','.join('?' * len(targets)))
    out = {}
    for tid, seq in con.execute(q, tuple(targets)):
        # a protein complex can list several chains; the series' potency was measured against the
        # target as a whole, and the binding site we need is on its principal (longest) chain
        if tid not in out or len(seq) > len(out[tid]):
            out[tid] = seq
    con.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompts', default=os.path.join(
        ROOT, 'experiments/covalentformer/v6/retrospective_prompts.jsonl'))
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'data/w3_cofold_yaml'))
    ap.add_argument('--usable-only', action='store_true', default=True,
                    help='drop series the leakage checker called degraded or unusable')
    ap.add_argument('--manifest', default=None)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.prompts)]
    if a.usable_only:
        before = len(rows)
        rows = [r for r in rows if r.get('leakage_verdict') == 'usable']
        print('leakage filter: %d -> %d prompts (dropped degraded/unusable series)'
              % (before, len(rows)))

    targets = sorted({r['target'] for r in rows})
    seqs = sequences_for(targets)
    missing = [t for t in targets if t not in seqs]
    if missing:
        # loud, not silent: a target with no sequence cannot be cofolded and its series must be
        # declared dropped rather than quietly vanish from the denominator
        print('NO SEQUENCE for %d targets, their prompts are dropped: %s'
              % (len(missing), ', '.join(missing)))
        rows = [r for r in rows if r['target'] in seqs]

    os.makedirs(a.out_dir, exist_ok=True)
    manifest = {}
    for i, r in enumerate(rows):
        stem = 'w3_%04d' % i
        seq = seqs[r['target']]
        with open(os.path.join(a.out_dir, stem + '.yaml'), 'w') as f:
            f.write('version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: %s\n'
                    '  - ligand:\n      id: B\n      smiles: \'%s\'\n'
                    % (seq, r['input_smiles']))
        manifest[stem] = dict(pair=r['pair'], programme=r['programme'], target=r['target'],
                              input_smiles=r['input_smiles'], stratum=r['stratum'],
                              cutoff_year=r['cutoff_year'], seq_len=len(seq))

    mpath = a.manifest or os.path.join(a.out_dir, 'manifest.json')
    json.dump(manifest, open(mpath, 'w'), indent=1)
    print('wrote %d YAMLs + %s' % (len(manifest), mpath))
    print('%d distinct targets, %d distinct sequences (so that many MSAs, not %d)'
          % (len(targets), len({m['seq_len'] for m in manifest.values()}), len(manifest)))
    bysl = sorted({(m['seq_len'], m['target']) for m in manifest.values()})
    for sl, t in bysl:
        n = sum(1 for m in manifest.values() if m['target'] == t)
        print('   %-14s %4d residues  %3d inputs' % (t, sl, n))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
