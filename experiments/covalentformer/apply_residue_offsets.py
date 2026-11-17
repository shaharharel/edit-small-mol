#!/usr/bin/env python
"""P3: translate a paper's residue numbering into the structure's, in the completion.

WHY THE NUMBERS DISAGREE AT ALL. Medicinal chemists do not number by UniProt. Serine-protease
papers use chymotrypsin numbering, so factor X's catalytic serine is Ser195 in every paper ever
written and residue 419 in the sequence we folded. Neuraminidase papers use N2 numbering whatever
subtype was assayed; acetylcholinesterase uses Torpedo; ER-beta papers often quote ER-alpha. Our
cofolds are numbered 1..N along the canonical sequence -- verified, 245 of 255 place at offset 0 --
so the mismatch is entirely on the paper's side and one integer per target reconciles it.

WHAT THIS DOES, AND WHAT IT REFUSES TO DO. For a target carrying an accepted offset k, a mention
`Ser195` in the completion is rewritten to `Ser419` ONLY IF residue 195+k in that row's own cofold
really is a serine. A mention that does not check out is left exactly as the author wrote it: the
offset is a per-target constant and the acceptance test it passed is statistical, so individual
mentions still have to earn the rewrite. Nothing is ever deleted.

THE PROMPT IS NOT TOUCHED. The contact table already speaks the structure's numbering; it is the
completion that speaks the paper's. Rewriting the completion is what makes the two agree, and it
is the direction that makes the target learnable: a model cannot be taught to predict a residue
number that contradicts the table it was given.

SCOPE, measured: 16 targets carry an accepted offset and they cover 154 of 7,098 trainable rows
(2.2%). This cannot move a training curve and must not be tested as if it could. Its payoff is
grounding -- over the 9k's 880 residue mentions it takes the share supportable from the prompt
from 28% to 66%, and in the review app it turned 10 of 46 cards from a false accusation into a
correct contact.

    python experiments/covalentformer/apply_residue_offsets.py \
        --in data/pocketpair_lit_v3/sft_pocket_9k.jsonl \
        --out data/pocketpair_lit_v3/sft_pocket_9k_P3.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

AA3 = ('Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val').split()
MENTION = re.compile(r'\b(%s)([\s\-]?)(\d{1,4})\b' % '|'.join(AA3 + [a.upper() for a in AA3]),
                     re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--offsets', default='data/pocketpair_lit/residue_offsets.json')
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    a = ap.parse_args()

    from qa_renumber_by_alignment import chain_a

    off = {t: v['offset'] for t, v in
           json.load(open(os.path.join(ROOT, a.offsets)))['offsets'].items()}
    print('targets carrying an accepted offset: %d' % len(off))

    rows = [json.loads(l) for l in open(a.src)]
    touched = [r for r in rows if r.get('target_chembl_id') in off
               and r.get('split') in ('train', 'val') and MENTION.search(r.get('sentence') or '')]
    print('rows on an offset target that name a residue: %d of %d trainable'
          % (len(touched), sum(1 for r in rows if r.get('split') in ('train', 'val'))))
    if not touched:
        print('nothing to do')
        return 0

    poses = {}
    for p in glob.glob(os.path.join(ROOT, 'data/complexes/*/*/*/*/predictions/*/*_model_0.cif')):
        job = os.path.basename(p)[:-len('_model_0.cif')]
        if '__' in job:
            poses.setdefault(tuple(job.split('__', 1)), p)
    con = sqlite3.connect(os.path.join(ROOT, a.chembl_db))
    want, ids = sorted({r['input_smiles'] for r in touched}), {}
    for i in range(0, len(want), 900):
        c = want[i:i + 900]
        for smi, cid in con.execute(
                'SELECT cs.canonical_smiles, md.chembl_id FROM compound_structures cs '
                'JOIN molecule_dictionary md USING (molregno) '
                'WHERE cs.canonical_smiles IN (%s)' % ','.join('?' * len(c)), c):
            ids.setdefault(smi, cid)

    cache, tally = {}, collections.Counter()
    changed_rows, examples = 0, []
    out = []
    for r in rows:
        if r not in touched:
            out.append(r)
            continue
        cif = poses.get((ids.get(r['input_smiles']), r['target_chembl_id']))
        if not cif:
            tally['no cofold to verify against -- left alone'] += 1
            out.append(r)
            continue
        if cif not in cache:
            try:
                cache[cif] = chain_a(cif)
            except Exception:
                cache[cif] = None
        if not cache[cif]:
            tally['cofold unreadable -- left alone'] += 1
            out.append(r)
            continue
        _, _, name, _ = cache[cif]
        k = off[r['target_chembl_id']]
        hits = []

        def sub(m):
            aa, sep, num = m.group(1), m.group(2), int(m.group(3))
            if name.get(num) == aa.upper():
                tally['already agrees with the structure'] += 1
                return m.group(0)
            if name.get(num + k) == aa.upper():
                tally['RENUMBERED'] += 1
                hits.append('%s%d->%d' % (aa, num, num + k))
                return '%s%s%d' % (aa, sep, num + k)
            tally['shift does not check out -- left as the author wrote it'] += 1
            return m.group(0)

        new = MENTION.sub(sub, r['sentence'])
        if new != r['sentence']:
            r = dict(r)
            r['sentence'] = new
            r['completion'] = '%s\nSMILES: %s' % (new, r['analogue_smiles'])
            r['residue_numbering'] = 'structure (offset %+d applied)' % k
            changed_rows += 1
            if len(examples) < 6:
                examples.append((r.get('target'), ', '.join(hits)))
        out.append(r)

    with open(a.dst, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    print('\nmentions:')
    for k_, v in tally.most_common():
        print('  %-52s %5d' % (k_, v))
    print('\nrows rewritten: %d (%.2f%% of trainable)'
          % (changed_rows,
             100.0 * changed_rows / sum(1 for r in rows if r.get('split') in ('train', 'val'))))
    for t, h in examples:
        print('  %-42s %s' % (str(t)[:42], h))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
