#!/usr/bin/env python
"""Does a literature reason's residue claim sit in the pocket the generator is shown?

THE AUDIT THIS ANSWERS. 24% of residue mentions in the PocketPair-literature corpora appear in
the 4.0 A contact table that the prompt carries. That number on its own is uninterpretable,
because "absent from the table" has four causes that call for four different decisions:

  IN TABLE      <= 4.0 A of the ligand. The model can support the claim from its input.
  NEAR          4-8 A. Really in the pocket, just outside the cutoff. A wider table fixes it.
  FAR           > 8 A. In this protein but not in this site -- the author is talking about a
                different binding mode, a different ligand, or a second site.
  NUMBER CLASH  the residue number exists in the fold but carries a DIFFERENT amino acid. That
                is a numbering mismatch (construct offset, isoform), not a chemistry error.
  ABSENT        the number is not in the fold at all: a truncated construct, or the wrong protein.

Only NEAR is fixable by changing our prompt. FAR and ABSENT are rows whose reason the input
cannot justify at any cutoff, and a model trained on them learns to emit residue names from the
target alone. That is the decision this script exists to inform.

    python experiments/covalentformer/qa_pocket_grounding.py --corpus sft_pocket_9k.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

AA3 = ('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val').split()
AA = {a.upper() for a in AA3}
RES_RE = re.compile(r'\b(%s)[\s\-]?(\d{1,4})\b'
                    % '|'.join(AA3 + [a.upper() for a in AA3]), re.I)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def reason_residues(text):
    out = set()
    for m in RES_RE.finditer(text or ''):
        if m.group(1).upper() in AA:
            out.add((m.group(1).upper(), int(m.group(2))))
    return out


def table_residues(prompt):
    out = set()
    body = prompt.split('interaction\n', 1)
    if len(body) < 2:
        return out
    for line in body[1].splitlines():
        if line.startswith('NOTHING WITHIN'):
            break
        p = line.split()
        if len(p) >= 3 and '.' in p[2]:
            m = re.match(r'^([A-Za-z]{3})(\d{1,4})$', p[2].split('.')[0])
            if m and m.group(1).upper() in AA:
                out.add((m.group(1).upper(), int(m.group(2))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default='sft_pocket_9k.jsonl')
    ap.add_argument('--dir', default='data/pocketpair_lit')
    ap.add_argument('--near', type=float, default=8.0)
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    w3 = load(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3pp')

    rows = [json.loads(l) for l in open(os.path.join(ROOT, a.dir, a.corpus))]
    used = [r for r in rows if r.get('verdict') != 'REJECT' and r.get('split') in ('train', 'val')]
    # only rows whose reason makes a residue claim can be graded
    claims = [(r, reason_residues(r['sentence'])) for r in used]
    claims = [(r, s) for r, s in claims if s]
    print('%s: %d rows used, %d make a residue claim (%d mentions)'
          % (a.corpus, len(used), len(claims), sum(len(s) for _, s in claims)))

    # the same (molecule, target) pose index the corpus was built with
    pose = {}
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        if '__' in job:
            anchor, tgt = job.split('__', 1)
            pose.setdefault((anchor, tgt), p)
    import sqlite3
    idmap = {}
    db = os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db')
    con = sqlite3.connect(db)
    want = sorted({r['input_smiles'] for r, _ in claims})
    for i in range(0, len(want), 900):
        c = want[i:i + 900]
        for smi, cid in con.execute(
                'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                'JOIN molecule_dictionary md USING (molregno) '
                'WHERE cs.canonical_smiles IN (%s)' % ','.join('?' * len(c)), c):
            idmap.setdefault(smi, cid)
    print('poses indexed %d | molecule ids resolved %d/%d' % (len(pose), len(idmap), len(want)))

    # per-cofold residue geometry: (RES,num) -> min distance to any ligand heavy atom
    geo_cache = {}

    def geometry(cif):
        if cif in geo_cache:
            return geo_cache[cif]
        try:
            prot, lig = w3.read_cofold(cif)
        except Exception:
            geo_cache[cif] = None
            return None
        best, present = {}, {}
        lxyz = [L['xyz'] for L in lig]
        for p in prot:
            key = (p['res'].upper(), int(p['rn']))
            present[int(p['rn'])] = p['res'].upper()
            x, y, z = p['xyz']
            d = min(((x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2) ** 0.5
                    for q in lxyz) if lxyz else 1e9
            if key not in best or d < best[key]:
                best[key] = d
        geo_cache[cif] = (best, present)
        return geo_cache[cif]

    band = collections.Counter()
    detail = []
    for r, res in claims:
        cif = pose.get((idmap.get(r['input_smiles']), r.get('target_chembl_id')))
        tr = table_residues(r['prompt'])
        g = geometry(cif) if cif else None
        for x in sorted(res):
            if x in tr:
                band['IN TABLE (<=4.0 A)'] += 1
                continue
            if g is None:
                band['POSE UNREADABLE'] += 1
                continue
            best, present = g
            if x in best:
                d = best[x]
                b = ('NEAR (4-%.0f A)' % a.near) if d <= a.near else 'FAR (> %.0f A)' % a.near
                band[b] += 1
                detail.append({'task_id': r['task_id'], 'target': r['target'],
                               'res': '%s%d' % x, 'band': b, 'dist_A': round(d, 2),
                               'sentence': r['sentence']})
            elif x[1] in present:
                band['NUMBER CLASH (fold has %s there)' % 'another residue'] += 1
                detail.append({'task_id': r['task_id'], 'target': r['target'],
                               'res': '%s%d' % x, 'band': 'NUMBER CLASH',
                               'fold_has': present[x[1]], 'sentence': r['sentence']})
            else:
                band['ABSENT from the fold'] += 1
                detail.append({'task_id': r['task_id'], 'target': r['target'],
                               'res': '%s%d' % x, 'band': 'ABSENT', 'sentence': r['sentence']})

    tot = sum(band.values())
    print('\nresidue mentions, graded against the molecule\'s own cofold   (n=%d)' % tot)
    order = ['IN TABLE (<=4.0 A)', 'NEAR (4-%.0f A)' % a.near, 'FAR (> %.0f A)' % a.near,
             'NUMBER CLASH (fold has another residue there)', 'ABSENT from the fold',
             'POSE UNREADABLE']
    for k in order:
        if band.get(k):
            print('  %-46s %5d  %5.1f%%' % (k, band[k], 100.0 * band[k] / tot))
    for k, v in band.items():
        if k not in order:
            print('  %-46s %5d  %5.1f%%' % (k, v, 100.0 * v / tot))
    supportable = band.get('IN TABLE (<=4.0 A)', 0) + band.get('NEAR (4-%.0f A)' % a.near, 0)
    print('\n  supportable from a pocket table (<= %.0f A): %d / %d = %.1f%%'
          % (a.near, supportable, tot, 100.0 * supportable / max(1, tot)))

    out = os.path.join(ROOT, a.dir, a.corpus.replace('.jsonl', '.grounding.json'))
    json.dump({'bands': dict(band), 'near_cutoff_A': a.near, 'detail': detail[:1500]},
              open(out, 'w'), indent=1)
    print('  wrote %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
