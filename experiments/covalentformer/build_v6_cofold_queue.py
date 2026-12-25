#!/usr/bin/env python
"""Build the cofold queue the v6 external corpus needs, AFTER the potency flip.

THE FLIP CHANGES WHICH MOLECULE WE COFOLD, so it has to be applied before the queue is built.
`delta = log10(va) - log10(vb)` on nM values, so delta > 0 means the author's edit improved
potency and mol_a is the input. For the 16,741 pairs where it fell, the useful training direction
is the reverse -- the less potent compound is the input and the author's starting material is the
target -- so the input molecule is mol_b. Build the queue off mol_a and we would cofold the wrong
molecule in more than half the rows.

What that costs, measured: 13,615 improving pairs become 30,356, and the complexes needed go
11,781 -> 21,607 with reuse of the finished campaign falling from 12.2% to 5.3%, because the
weaker member of a down-pair was almost never queued before. 1.35 pairs per complex, against 3.5
on the previous campaign -- cofolding is now the dominant cost per training row, not the labelling.

TWO HARD LIMITS, both already measured on the last campaign and not negotiable here:
  * targets with no protein sequence in ChEMBL at all (cell-based and complex targets) can never
    be pocket-conditioned. Last time that was 2,733 complexes and only 16 of 178 skipped targets
    had a recoverable sequence, so this is not a lookup failure to work around.
  * the 1,187-residue fold cap. 978 complexes went over it last time. EGFR at 1,210 aa is the
    canonical casualty -- see w4_cofold_queue_length_cap_drops_egfr.

ORDER IS A DELIVERABLE. Sorted by pairs-unlocked descending, so a run cut short on preemptible
hardware is still the most valuable slice. Be warned that the tail is long here: the top 2,000
complexes carry only 7,412 of 27,546 pairs, so unlike the last campaign there is no small prefix
that buys most of the corpus.

    python experiments/covalentformer/build_v6_cofold_queue.py \
        --pairs data/lit_extract/v6_pairs_resolved.csv \
        --have /tmp/pose_keys.txt --out-dir data/v6_cofold
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
from collections import Counter, defaultdict

CAP = 1187  # residues; the queue-length cap the fold stack imposes

SEQ_SQL = """
SELECT cs.sequence
FROM target_dictionary td
JOIN target_components tc ON tc.tid = td.tid
JOIN component_sequences cs ON cs.component_id = tc.component_id
WHERE td.chembl_id = ? AND cs.sequence IS NOT NULL
ORDER BY length(cs.sequence) DESC
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--have', help='file of <mol>__<target> keys already cofolded, one per line')
    ap.add_argument('--no-flip', action='store_true',
                    help="keep the author's direction: the input is always mol_a, so a pair whose "
                         'edit LOST potency contributes its mol_a. Half the size of the flipped '
                         'queue and reuses 12.2% of the finished campaign instead of 5.3%, at the '
                         'cost of 16,741 improving pairs that only exist when flipped.')
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    have = set()
    if a.have and os.path.exists(a.have):
        have = set(open(a.have).read().split())

    # (input molecule, target) -> pairs it unlocks, plus the input SMILES
    npairs = Counter()
    smi = {}
    flipped = 0
    rows = 0
    for r in csv.DictReader(open(a.pairs)):
        if r['delta'] in ('', 'None'):
            continue
        d = float(r['delta'])
        if d == 0:
            continue
        rows += 1
        if d > 0 or a.no_flip:
            mid, ms = r['mol_a_id'], r['mol_a']
        else:
            mid, ms = r['mol_b_id'], r['mol_b']
            flipped += 1
        tgt = r['target_chembl_id']
        if not (mid and ms and tgt):
            continue
        npairs[(mid, tgt)] += 1
        smi[mid] = ms

    cx = sqlite3.connect(a.chembl_db)
    seqs = {}

    def seq_of(tgt):
        if tgt not in seqs:
            row = cx.execute(SEQ_SQL, (tgt,)).fetchone()
            seqs[tgt] = row[0] if row else None
        return seqs[tgt]

    st = Counter()
    queue = []
    for (mid, tgt), n in npairs.most_common():
        if ('%s__%s' % (mid, tgt)) in have:
            st['already_cofolded'] += 1
            st['pairs_already'] += n
            continue
        s = seq_of(tgt)
        if not s:
            st['no_sequence'] += 1
            st['pairs_no_sequence'] += n
            continue
        if len(s) > CAP:
            st['over_cap'] += 1
            st['pairs_over_cap'] += n
            continue
        queue.append((mid, smi[mid], tgt, len(s), n))

    os.makedirs(a.out_dir, exist_ok=True)
    qp = os.path.join(a.out_dir, 'v6_cofold_queue.csv')
    with open(qp, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['anchor_id', 'anchor_smiles', 'target_chembl_id', 'slen', 'n_pairs',
                    'cum_pairs'])
        cum = 0
        for mid, ms, tgt, sl, n in queue:
            cum += n
            w.writerow([mid, ms, tgt, sl, n, cum])

    used = sorted({t for _, _, t, _, _ in queue})
    sp = os.path.join(a.out_dir, 'v6_target_seqs.json')
    json.dump({t: seqs[t] for t in used}, open(sp, 'w'))

    per_target = defaultdict(int)
    for _, _, t, _, n in queue:
        per_target[t] += 1

    print('delta rows            : %d  (flipped %d)' % (rows, flipped))
    print('complexes wanted      : %d' % len(npairs))
    for k, pk in (('already_cofolded', 'pairs_already'), ('no_sequence', 'pairs_no_sequence'),
                  ('over_cap', 'pairs_over_cap')):
        print('  %-20s %6d   (%d pairs)' % (k, st[k], st[pk]))
    print('QUEUE                 : %d complexes over %d targets' % (len(queue), len(used)))
    print('pairs they unlock     : %d of %d' % (sum(n for *_, n in queue), rows))
    print('median complexes/target: %d, max %d'
          % (sorted(per_target.values())[len(per_target) // 2], max(per_target.values())))
    print('wrote %s and %s' % (qp, sp))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
