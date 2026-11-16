#!/usr/bin/env python
"""Can per-target renumbering rescue the residue claims, and how far does it get?

THE PROBLEM. About a third of the residues our literature reasons name exist in the cofold under
that number but carry a DIFFERENT amino acid. "Ser195" lands on PRO195, 37.7 A from the ligand.
Three different things produce that symptom and they lead opposite ways:

  A TRUNCATED CONSTRUCT. The cofold was built from a fragment -- the queue has a length cap -- so
  the model's residue 1 is not the sequence's residue 1. The paper is right and our table is
  mislabelled. Fixed exactly, by aligning the folded chain back onto the full sequence.

  A LEGACY CONVENTION. The paper numbers by chymotrypsin, or by the mature protein after signal
  peptide cleavage. There is no second sequence to align to, so alignment cannot fix it; only a
  per-family lookup could, and a constant offset sometimes approximates it.

  A WRONG CLAIM. Different isoform, homologue, or an author writing about a protein we never
  folded. Nothing fixes this and it should be dropped, not renumbered.

This script separates the three and sizes each, so the decision to invest in renumbering is made
on the split rather than on the headline. Two mappings are tried per target, in order:

  1. ALIGNMENT of the cofold's own chain A onto the canonical sequence it was folded from. Exact
     substring first (a clean truncation), then a global aligner. This is the principled one.
  2. A CONSTANT OFFSET k, scanned per target, accepted only when it explains a clear majority of
     that target's clashes AND the shifted residues land within 5 A of the ligand. The pocket
     check is not optional: with 20 amino acids a random shift matches one claim in twenty, so
     identity agreement alone is numerology.

    python experiments/covalentformer/qa_renumber_by_alignment.py --corpus sft_pocket_9k.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

AA3 = ('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val').split()
AA = {a.upper() for a in AA3}
RES_RE = re.compile(r'\b(%s)[\s\-]?(\d{1,4})\b' % '|'.join(AA3 + [a.upper() for a in AA3]), re.I)
THREE_TO_ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
    'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}
POCKET_R = 5.0


def cited(text):
    """{number: THREE_LETTER} as the reason wrote it."""
    return {int(m.group(2)): m.group(1).upper() for m in RES_RE.finditer(text or '')}


def chain_a(cif):
    """-> (one-letter sequence in residue order, [resnum...], {resnum: 3-letter}, {resnum: dist})."""
    from build_w3_pocket_prompts import read_cofold
    prot, lig = read_cofold(cif)
    lxyz = [L['xyz'] for L in lig]
    seen, order, name, dist = set(), [], {}, {}
    for a in prot:
        rn = int(a['rn'])
        res = a['res'].upper()
        if res not in AA:
            continue
        if rn not in seen:
            seen.add(rn)
            order.append(rn)
            name[rn] = res
        x, y, z = a['xyz']
        d = min(((x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2) ** .5
                for q in lxyz) if lxyz else 1e9
        if rn not in dist or d < dist[rn]:
            dist[rn] = d
    order.sort()
    seq = ''.join(THREE_TO_ONE.get(name[r], 'X') for r in order)
    return seq, order, name, dist


def map_to_canonical(seq, order, canon):
    """{cofold resnum: canonical 1-based position}, or None if the chain cannot be placed.

    Exact substring first: a cofold built from a contiguous slice of the sequence places with no
    ambiguity and no scoring choices. Only when that fails is an aligner used, and the result is
    rejected unless it is nearly exact -- a mediocre alignment here would invent a renumbering and
    then report the claims it 'rescued', which is worse than reporting none.
    """
    if not seq or not canon:
        return None, 'no sequence'
    i = canon.find(seq)
    if i >= 0:
        return {rn: i + k + 1 for k, rn in enumerate(order)}, 'exact slice'
    try:
        from Bio import Align
    except Exception:
        return None, 'no aligner'
    al = Align.PairwiseAligner()
    al.mode = 'global'
    al.open_gap_score, al.extend_gap_score = -11, -1
    al.target_end_gap_score = al.query_end_gap_score = 0.0
    al.match_score, al.mismatch_score = 1, -1
    try:
        a = al.align(canon, seq)[0]
    except Exception:
        return None, 'alignment failed'
    out, ident = {}, 0
    for (cs, ce), (qs, qe) in zip(a.aligned[0], a.aligned[1]):
        for k in range(ce - cs):
            out[order[qs + k]] = cs + k + 1
            ident += (canon[cs + k] == seq[qs + k])
    if not out or ident < 0.95 * len(seq):
        return None, 'alignment poor (%.0f%% identity)' % (100.0 * ident / max(1, len(seq)))
    return out, 'aligned'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='data/pocketpair_lit')
    ap.add_argument('--corpus', default='sft_pocket_9k.jsonl')
    ap.add_argument('--seqs', default='data/lit_cofold/lit_target_seqs.json')
    ap.add_argument('--cap', type=int, default=400, help='offset scan half-width')
    ap.add_argument('--out', default='')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    seqs = {k: (v.get('seq') if isinstance(v, dict) else v)
            for k, v in json.load(open(os.path.join(ROOT, a.seqs))).items()}
    rows = [r for r in (json.loads(l) for l in open(os.path.join(ROOT, a.dir, a.corpus)))
            if r.get('split') in ('train', 'val') and r.get('sentence')]
    rows = [r for r in rows if cited(r['sentence'])]
    if a.limit:
        rows = rows[:a.limit]
    print('rows whose reason names a residue: %d' % len(rows))

    # The corpus row does not carry its cofold path, so it is resolved the way the review app
    # does it: the job name is ANCHOR__TARGET, and the key must be BOTH halves -- keying on the
    # molecule alone once attached a thrombin pocket to a factor Xa card.
    import glob
    import sqlite3
    poses = {}
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        if '__' in job:
            poses.setdefault(tuple(job.split('__', 1)), p)
    db = os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db')
    ids = {}
    if os.path.exists(db):
        con = sqlite3.connect(db)
        want = sorted({r['input_smiles'] for r in rows if r.get('input_smiles')})
        for i in range(0, len(want), 900):
            c = want[i:i + 900]
            for smi, cid in con.execute(
                    'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                    'JOIN molecule_dictionary md USING (molregno) '
                    'WHERE cs.canonical_smiles IN (%s)' % ','.join('?' * len(c)), c):
                ids.setdefault(smi, cid)
    print('cofold jobs indexed: %d | input molecules resolved to a ChEMBL id: %d/%d'
          % (len(poses), len(ids), len({r['input_smiles'] for r in rows})))

    cache, band = {}, collections.Counter()
    per_target = collections.defaultdict(list)
    details = []
    for r in rows:
        cif = poses.get((ids.get(r.get('input_smiles')), r.get('target_chembl_id')))
        if not cif:
            band['NO COFOLD FOUND FOR THIS PAIR'] += len(cited(r['sentence']))
            continue
        if cif not in cache:
            try:
                cache[cif] = chain_a(cif)
            except Exception as e:
                cache[cif] = None
                print('  could not read %s (%s)' % (cif, e))
        if cache[cif] is None:
            continue
        seq, order, name, dist = cache[cif]
        canon = seqs.get(r.get('target_chembl_id')) or ''
        amap, how = map_to_canonical(seq, order, canon)
        inv = {v: k for k, v in (amap or {}).items()}
        for num, want in cited(r['sentence']).items():
            got = name.get(num)
            d = dist.get(num)
            if got == want and d is not None and d <= POCKET_R:
                v = 'ALREADY IN POCKET'
            elif got == want:
                v = 'ALREADY, BUT FAR'
            else:
                # the paper's number read as CANONICAL, translated into this cofold's numbering
                rn2 = inv.get(num)
                g2 = name.get(rn2) if rn2 else None
                d2 = dist.get(rn2) if rn2 else None
                if g2 == want and d2 is not None and d2 <= POCKET_R:
                    v = 'RESCUED BY ALIGNMENT'
                elif g2 == want:
                    v = 'ALIGNMENT MATCHES, STILL FAR'
                elif got is None:
                    v = 'NUMBER NOT IN THE MODEL'
                else:
                    v = 'STILL A CLASH'
                    per_target[r['target_chembl_id']].append((num, want, cif))
            band[v] += 1
            details.append({'task_id': r.get('task_id'), 'target': r.get('target_chembl_id'),
                            'cited': '%s%d' % (want, num), 'verdict': v,
                            'cofold_has': got, 'dist': (round(d, 1) if d is not None else None),
                            'mapping': how})

    total = sum(band.values())
    print('\nRESIDUE MENTIONS: %d' % total)
    for k, n in band.most_common():
        print('  %-32s %5d  %4.1f%%' % (k, n, 100.0 * n / max(1, total)))

    # what is left: is a constant offset, pocket-validated, any help?
    print('\nSTILL A CLASH, by target (top 10 of %d):' % len(per_target))
    for t, items in sorted(per_target.items(), key=lambda kv: -len(kv[1]))[:10]:
        print('  %-16s %3d mentions' % (t, len(items)))
    rescuable = 0
    for t, items in per_target.items():
        cifs = {c for _, _, c in items}
        best = (0, 0)
        for k in range(-a.cap, a.cap + 1):
            if k == 0:
                continue
            hit = 0
            for num, want, c in items:
                seq, order, name, dist = cache[c]
                if name.get(num + k) == want and (dist.get(num + k, 1e9) <= POCKET_R):
                    hit += 1
            if hit > best[0]:
                best = (hit, k)
        if best[0] >= max(3, 0.6 * len(items)):
            rescuable += best[0]
    print('\nof the %d remaining clashes, a pocket-validated constant offset would rescue %d (%.0f%%)'
          % (band['STILL A CLASH'], rescuable,
             100.0 * rescuable / max(1, band['STILL A CLASH'])))

    if a.out:
        p = os.path.join(ROOT, a.out)
        json.dump({'bands': dict(band), 'details': details}, open(p, 'w'), indent=1)
        print('wrote %s' % p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
