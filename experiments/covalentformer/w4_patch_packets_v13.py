#!/usr/bin/env python
"""Fix the packet defects a pre-send review found in the tranche-2 package.

    python experiments/covalentformer/w4_patch_packets_v13.py --pkg <package dir>

Each of these is a thing the packet ASSERTS that is either false or contradicts the contract the
same package ships. A labeller reading them has no way to know which to believe.

  task.word_budget        REMOVED. v12 computed a per-task budget with a hard floor of 40 words.
                          v13's contract makes length a 60-90 word TARGET, not a gate, because the
                          floor bought padding: half of the previous round's labels ended on a
                          disclaimer about the pose, which is the cheapest way to fill a quota. The
                          field stayed in the packets after the contract changed, so every task
                          carried a machine-readable floor contradicting the prose.
  task.n_edit_sites       KEPT but no longer used for anything. It counts connected components of
                          touched atoms, which is a reasonable statistic and a poor instruction.
  packet.n_contact_residues
                          RECOMPUTED. It disagreed with the table in 2,203 of 2,213 packets -- it
                          was counting rows, or atoms, rather than distinct residues. ASSIGNMENTS.tsv
                          prints it as "pocket size", so the number a coordinator used to balance
                          work was wrong in 99.5% of rows.
  row.interaction         REWORDED. 1,793 rows said "treat the crystal model as uncertain" on
                          packets whose `target_has_deposited_structure` is false. There is no
                          crystal. It now says "treat the modelled geometry as uncertain", which is
                          what was meant and what is true.

`pose_source` is 'cofold' in every packet of this batch, so the contract no longer says "most" or
tells the labeller to check which they have; that is handled in CONTRACT.md, not here.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    a = ap.parse_args()
    pkg = os.path.expanduser(a.pkg)
    files = sorted(glob.glob(os.path.join(pkg, 'packets', '*.json')))
    if not files:
        print('no packets under %s' % pkg)
        return 1

    t = collections.Counter()
    for f in files:
        p = json.load(open(f))
        t['packets'] += 1

        n = len({r['faces'].split('.')[0] for r in p['pocket_contacts'] if r.get('faces')})
        if p.get('n_contact_residues') != n:
            p['n_contact_residues'] = n
            t['n_contact_residues corrected'] += 1

        for r in p['pocket_contacts']:
            it = r.get('interaction') or ''
            if 'crystal model as uncertain' in it:
                r['interaction'] = it.replace('treat the crystal model as uncertain',
                                              'treat the modelled geometry as uncertain')
                t['interaction text corrected'] += 1

        for task in p['tasks']:
            t['tasks'] += 1
            if 'word_budget' in task:
                task.pop('word_budget')
                t['word_budget removed'] += 1

        with open(f, 'w') as fh:
            json.dump(p, fh, indent=1)

    for k in sorted(t):
        print('  %-32s %d' % (k, t[k]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
