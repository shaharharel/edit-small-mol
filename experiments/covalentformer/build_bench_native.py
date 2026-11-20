#!/usr/bin/env python
"""Re-cut the 262-pair benchmark into the pocket form M1/M2/M3 were actually trained on.

WHY. The shipped benchmark prompt is a 4.0 A contact table with NO residue block -- byte-for-byte
g2's training context, because the benchmark IS g2's val split. M1, M2 and M3 all train on a 5.0 A
table PLUS the 5.0 A residue block, so their rows on that benchmark measure a context mismatch on
top of model quality: for M3 the half of the pocket the v15 round exists to use is simply absent
from the prompt. Measured consequence -- M3 cites residues at normalised distance rank 0.510,
indistinguishable from drawing uniformly from the table, against the crystallographers' 0.373.

WHAT CHANGES AND WHAT DOES NOT. Same 262 pairs, same input molecules, same reference analogues,
same instruction string as the arm's own training corpus. Only the pocket representation changes:

    --form P3  5.0 A per-atom contact table + the 5.0 A residue block   (M1/M2/M3's native form)
    --form P0  no pocket at all                                          (the ablation)

The contacts are recomputed from the DEPOSITED CRYSTAL in data/pdb_mirror, not from a cofold, so
this is the same structure the 4 A table came from, read at a wider cutoff. A pair whose crystal
or ligand copy cannot be read is dropped and counted -- never silently passed through with its old
prompt, which would mix two pocket forms inside one benchmark and make the row meaningless.

    python experiments/covalentformer/build_bench_native.py \
        --in data/covf_M1_M2_eval/eval262.jsonl \
        --out data/covf_M1_M2_eval/eval262_P3.jsonl --form P3
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
V6 = os.path.join(HERE, 'v6')


# The 20 standard residues. evidence_v4 has no AA set to borrow -- the first draft of this
# script tested `hasattr(ev4, 'AA')` inside the inner loop, which is False, so the condition
# collapsed to `if False: continue` and waters, ions and the analogue's own hetero atoms would
# have entered the contact table as if they were protein.
AA = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS',
      'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--form', choices=['P3', 'P0'], default='P3')
    ap.add_argument('--cutoff', type=float, default=5.0)
    a = ap.parse_args()

    os.chdir(ROOT)
    ev4 = load(os.path.join(V6, 'evidence_v4.py'), 'ev4')
    pot = load(os.path.join(HERE, 'build_potency_corpus.py'), 'potcorp')

    rows = [json.loads(l) for l in open(os.path.expanduser(a.src))]
    print('benchmark rows: %d | form %s | cutoff %.1f A' % (len(rows), a.form, a.cutoff))

    tally = collections.Counter()
    out = []
    for r in rows:
        # the pair id is "<PDB> <input ligand>-><analogue ligand>"
        m = re.match(r'^(\S+)\s+(\S+)->(\S+)$', r['pair'])
        if not m:
            tally['pair id not parseable -- dropped'] += 1
            continue
        pid, lig_in = m.group(1), m.group(2)
        if a.form == 'P0':
            mi = {'input_smiles': r['input_smiles']}
            prompt = pot.alpaca_prompt(pot.render_prompt(r['target'], mi, pocket=False))
            q = dict(r)
            q['prompt'] = prompt
            q['pocket_repr'] = 'none'
            q['table_residues'] = []
            q['block_only_residues'] = []
            out.append(q)
            tally['P0 prompt built'] += 1
            continue

        prot, lig, _w = ev4.read_cx(pid, lig_in)
        if not prot or not lig:
            tally['crystal or ligand copy unreadable -- dropped'] += 1
            continue
        # per-ligand-atom nearest protein atom within the cutoff, and every residue within it
        atoms, res = [], {}
        for L in lig:
            best, bd = None, 1e9
            for p in prot:
                if p['res'].upper() not in AA:
                    continue
                dx = p['xyz'][0] - L['xyz'][0]
                dy = p['xyz'][1] - L['xyz'][1]
                dz = p['xyz'][2] - L['xyz'][2]
                d = (dx * dx + dy * dy + dz * dz) ** 0.5
                if d <= a.cutoff:
                    k = '%s%s' % (p['res'], p['rn'])
                    res[k] = min(res.get(k, 9.9), round(d, 2))
                if d < bd:
                    best, bd = p, d
            if best is not None and bd <= a.cutoff:
                atoms.append({'atom': L['name'], 'element': L.get('el') or '',
                              'faces': '%s%s.%s' % (best['res'], best['rn'], best['name']),
                              'chain': best.get('ch') or '-', 'distance_A': round(bd, 2),
                              'interaction': ''})
            else:
                atoms.append({'atom': L['name'], 'element': L.get('el') or '',
                              'faces': '', 'chain': '-', 'distance_A': None,
                              'interaction': 'no contact within %.1f A' % a.cutoff})
        if not res:
            tally['no residue within cutoff -- dropped'] += 1
            continue
        mi = {'input_smiles': r['input_smiles'], 'cutoff_A': a.cutoff, 'atoms': atoms,
              'residues': [{'residue': k, 'closest_A': v}
                           for k, v in sorted(res.items(), key=lambda kv: kv[1])]}
        q = dict(r)
        q['prompt'] = pot.alpaca_prompt(pot.render_prompt(r['target'], mi))
        q['pocket_repr'] = 'table+block%.0fA' % a.cutoff
        tbl = {x['faces'].split('.')[0] for x in atoms if x.get('faces')}
        q['table_residues'] = sorted(tbl)
        q['block_only_residues'] = sorted(set(res) - tbl)
        q['n_atom_rows'] = len(atoms)
        out.append(q)
        tally['P3 prompt built'] += 1

    with open(os.path.expanduser(a.dst), 'w') as fh:
        for q in out:
            fh.write(json.dumps(q) + '\n')
    for k, v in tally.most_common():
        print('  %-48s %4d' % (k, v))
    if a.form == 'P3' and out:
        t = [len(q['table_residues']) for q in out]
        b = [len(q['block_only_residues']) for q in out]
        print('residues per prompt: table %.1f | block-only %.1f | total %.1f'
              % (sum(t) / len(t), sum(b) / len(b), (sum(t) + sum(b)) / len(t)))
    print('wrote %s (%d rows)' % (a.dst, len(out)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
