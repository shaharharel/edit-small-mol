#!/usr/bin/env python
"""How much labellable material exists, how much is spent, and what the binding constraint is.

    python experiments/covalentformer/w4_pool_status.py

WHY THIS EXISTS. "How many more can we label?" was answered three times in one session by
re-deriving it from four files, and the answer came out differently each time because the obvious
denominator is the wrong one. The queue CSV is not the job list, the chunk directories are not
progress, and the pair count is not the pool. This prints the funnel once, from the files of record.

THE BINDING CONSTRAINT IS COFOLDS, NOT PAIRS. 58,352 pairs were selected, but a pair is only
labellable if its ANCHOR has a cofolded structure -- the packet is built around the input's measured
contact table, so no structure means no task. Pairs whose anchor has no cif are not lost, they are
waiting on GPU.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def tranche_tasks(d):
    """task_ids already built into a package (spent, whether or not labels came back)."""
    out = set()
    for f in glob.glob(os.path.join(d, 'packets', '*.json')):
        try:
            p = json.load(open(f))
        except ValueError:
            continue
        for t in p.get('tasks', []):
            if t.get('task_id'):
                out.add(t['task_id'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=os.path.join(ROOT, 'data/w4_pairs/w4_pairs.csv'))
    ap.add_argument('--selection', default=os.path.join(ROOT, 'data/w4_pairs/w4_selection.json'))
    ap.add_argument('--cif-dir', default=os.path.join(ROOT, 'data/w4_cifs'))
    ap.add_argument('--tranches', nargs='*', default=[
        os.path.expanduser('~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent'),
        os.path.expanduser('~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t2')])
    a = ap.parse_args()

    print('SELECTION FUNNEL  (how 856k within-assay pairs became the w4 corpus)')
    if os.path.exists(a.selection):
        sel = json.load(open(a.selection))
        for row in sel.get('funnel', []):
            print('  %-48s %8d' % (row['step'], row['pairs']))
        ar = sel.get('args', {})
        print('  %-48s %8s' % ('-> anchors selected', sel.get('n_anchors')))
        print('  %-48s %8s' % ('-> pairs delivered', sel.get('n_pairs')))
        print('  thresholds: |delta| >= %s log, d_LipE > %s, Morgan Tc >= %s, cell assays %s'
              % (ar.get('min_delta'), ar.get('min_dlipe'), ar.get('min_tc'),
                 'DROPPED' if ar.get('drop_cell_assays') else 'KEPT and tagged'))

    rows = list(csv.DictReader(open(a.pairs)))
    anchors = {}
    for r in rows:
        anchors.setdefault((r['anchor_id'], r['target_chembl_id']), 0)
        anchors[(r['anchor_id'], r['target_chembl_id'])] += 1

    cifs = set()
    for d, _, fs in os.walk(a.cif_dir):
        for f in fs:
            if f.endswith('_model_0.cif'):
                cifs.add(f[:-len('_model_0.cif')])

    have = {k: v for k, v in anchors.items() if ('%s__%s' % k) in cifs}
    print('\nCOFOLD COVERAGE  (the binding constraint)')
    print('  %-48s %8d' % ('anchor-target jobs needed', len(anchors)))
    print('  %-48s %8d' % ('cofolded structures on disk', len(cifs)))
    print('  %-48s %8d' % ('jobs WITH a structure', len(have)))
    print('  %-48s %8d' % ('pairs behind those jobs (labellable ceiling)', sum(have.values())))
    print('  %-48s %8d' % ('pairs still waiting on GPU', len(rows) - sum(have.values())))

    print('\nSPENT SO FAR')
    spent = set()
    for t in a.tranches:
        if not os.path.isdir(os.path.join(t, 'packets')):
            print('  %-48s %8s' % (os.path.basename(t), 'not built'))
            continue
        s = tranche_tasks(t)
        npk = len(glob.glob(os.path.join(t, 'packets', '*.json')))
        print('  %-48s %8d tasks in %d packets' % (os.path.basename(t), len(s), npk))
        spent |= s
    print('  %-48s %8d' % ('distinct tasks spent across tranches', len(spent)))

    # A task is one (anchor, target, analogue); the ceiling above counts pairs, which is the same
    # unit. What is left is the ceiling minus what has been built, before the per-site cap, which
    # removes roughly 45% again -- see --cap-per-site in the builder.
    left = sum(have.values()) - len(spent)
    print('\n  %-48s %8d' % ('pairs with a structure, not yet built into a task', max(left, 0)))
    print('  %-48s %8s' % ('   expected after the per-site cap of 2', '~%d' % int(max(left, 0) * 0.55)))
    print('\n  Raising --cap-per-site, or cofolding the %d jobs that have no structure, are the two'
          % (len(anchors) - len(have)))
    print('  ways to enlarge this. The second is worth more: it adds whole pockets and targets.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
