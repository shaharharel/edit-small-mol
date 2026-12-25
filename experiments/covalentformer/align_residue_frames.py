#!/usr/bin/env python
"""Align a paper's residue numbering to the canonical sequence, then measure pocket coverage.

THE PROBLEM THIS SOLVES. Rationales name residues ("replace the methyl to reach Asp478"), and the
prompt carries a Boltz 5 A pocket whose residues are numbered against the ChEMBL canonical
sequence. A naive comparison says only 28.1% of mentions are in the pocket -- but 56.1% are the
RIGHT RESIDUE TYPE at a different number, which is the signature of two numbering frames, not of
false claims. Papers number by their own construct: mature chain vs precursor, isoform, or an
author convention. Asp478 in the paper can be the same aspartate the canonical sequence calls 451.

Measuring that as a miss understates the data and, worse, would make a real grounding signal look
like noise. The model is given the contact table precisely so it can make pocket-ligand claims, so
how often the literature's claims land in the pocket is the number that says whether that is
learnable at all.

HOW THE ALIGNMENT WORKS. Per (paper, target) -- not per mention, because a frame is a property of
the paper -- collect every residue mention and look for a single integer offset d such that
`sequence[n + d - 1] == type` for as many mentions as possible. An offset supported by two or more
independent mentions is evidence of a frame; a single mention can be explained by coincidence at
many offsets, so those are left at d = 0 and reported separately rather than quietly aligned.

WHAT WOULD MAKE THIS CIRCULAR, AND IS AVOIDED. Fitting d to maximise POCKET membership would
manufacture the result. The offset is fitted only against the SEQUENCE (does this position hold
that residue type at all), which the pocket does not enter; pocket membership is then measured
under the fitted offset. The pose and the paper stay independent.

    python experiments/covalentformer/align_residue_frames.py \
        --corpus data/v6_corpus_delta/sft_pocket_9k.jsonl --out data/v6_eval/residue_frames.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sqlite3

AA3 = {'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE', 'G': 'GLY', 'H': 'HIS',
       'I': 'ILE', 'K': 'LYS', 'L': 'LEU', 'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN',
       'R': 'ARG', 'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR'}
TO1 = {v: k for k, v in AA3.items()}

RES3 = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP'
                  r'|TYR|VAL)\s*-?\s*(\d{1,4})\b', re.I)
# one-letter form, e.g. D478 or C481. Requires >=2 digits so it cannot swallow "C1"/"R2" from a
# substituent label, which is the commonest false positive in this text.
RES1 = re.compile(r'\b([ACDEFGHIKLMNPQRSTVWY])(\d{2,4})\b')

SEQ_SQL = """
SELECT cs.sequence FROM target_dictionary td
JOIN target_components tc ON tc.tid = td.tid
JOIN component_sequences cs ON cs.component_id = tc.component_id
WHERE td.chembl_id = ? AND cs.sequence IS NOT NULL ORDER BY length(cs.sequence) DESC
"""


def mentions(text):
    out = set()
    for m in RES3.finditer(text or ''):
        out.add((m.group(1).upper(), int(m.group(2))))
    for m in RES1.finditer(text or ''):
        out.add((AA3[m.group(1)], int(m.group(2))))
    return out


def pocket_residues(prompt):
    """Residues the prompt actually shows: the per-atom table plus the closest-approach block."""
    return {(m.group(1).upper(), int(m.group(2))) for m in RES3.finditer(prompt or '')}


def fit_offset(ments, seq, span, min_support):
    """-> (offset, support). Fitted against the SEQUENCE only, never against the pocket."""
    if not seq:
        return 0, 0
    votes = collections.Counter()
    for typ, n in ments:
        one = TO1.get(typ)
        if not one:
            continue
        for d in range(-span, span + 1):
            i = n + d - 1
            if 0 <= i < len(seq) and seq[i] == one:
                votes[d] += 1
    if not votes:
        return 0, 0
    # prefer the best-supported offset; break ties toward the smallest shift
    best = max(votes.items(), key=lambda kv: (kv[1], -abs(kv[0])))
    return (best[0], best[1]) if best[1] >= min_support else (0, votes.get(0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--span', type=int, default=250, help='offset search half-width')
    ap.add_argument('--min-support', type=int, default=2,
                    help='mentions that must agree on an offset before it is believed. One '
                         'mention matches at many offsets by chance, so singletons stay at 0.')
    ap.add_argument('--out')
    a = ap.parse_args()

    cx = sqlite3.connect(a.chembl_db)
    seqs = {}

    def seq_of(t):
        if t not in seqs:
            row = cx.execute(SEQ_SQL, (t,)).fetchone()
            seqs[t] = row[0] if row else None
        return seqs[t]

    # group by (paper, target): a numbering frame belongs to a paper, not to a mention
    grp = collections.defaultdict(lambda: {'ments': set(), 'pocket': set(), 'rows': 0})
    for line in open(a.corpus):
        r = json.loads(line)
        reason = (r.get('completion') or '').split('SMILES:')[0]
        ms = mentions(reason)
        if not ms:
            continue
        k = (r.get('doc_id'), r.get('target_chembl_id'))
        g = grp[k]
        g['ments'] |= ms
        g['pocket'] |= pocket_residues(r.get('prompt'))
        g['rows'] += 1

    st = collections.Counter()
    offs = collections.Counter()
    detail = {}
    for (doc, tgt), g in grp.items():
        seq = seq_of(tgt)
        d, sup = fit_offset(g['ments'], seq, a.span, a.min_support)
        offs[d] += 1
        hit = sum(1 for (t, n) in g['ments'] if (t, n + d) in g['pocket'])
        raw = sum(1 for (t, n) in g['ments'] if (t, n) in g['pocket'])
        inseq = 0
        for t, n in g['ments']:
            i = n + d - 1
            if seq and 0 <= i < len(seq) and seq[i] == TO1.get(t):
                inseq += 1
        st['papers'] += 1
        st['mentions'] += len(g['ments'])
        st['raw_in_pocket'] += raw
        st['aligned_in_pocket'] += hit
        st['aligned_in_sequence'] += inseq
        st['frame_shifted'] += 1 if d else 0
        detail['%s|%s' % (doc, tgt)] = {'offset': d, 'support': sup,
                                        'mentions': len(g['ments']),
                                        'raw_in_pocket': raw, 'aligned_in_pocket': hit,
                                        'aligned_in_sequence': inseq}

    m = st['mentions']
    print('papers x targets with a residue mention : %d' % st['papers'])
    print('  of which a non-zero frame offset fits : %d' % st['frame_shifted'])
    print('residue mentions                        : %d' % m)
    print('  the named residue EXISTS at that position in the canonical sequence')
    print('    after frame alignment               : %d (%.1f%%)'
          % (st['aligned_in_sequence'], 100 * st['aligned_in_sequence'] / m))
    print('  the named residue is IN THE 5A POCKET of that ligand')
    print('    raw, no alignment                   : %d (%.1f%%)'
          % (st['raw_in_pocket'], 100 * st['raw_in_pocket'] / m))
    print('    after frame alignment               : %d (%.1f%%)'
          % (st['aligned_in_pocket'], 100 * st['aligned_in_pocket'] / m))
    print('offsets found (top)                     : %s' % offs.most_common(8))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump({'summary': dict(st), 'offsets': {str(k): v for k, v in offs.items()},
                   'per_paper': detail}, open(a.out, 'w'), indent=1)
        print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
