#!/usr/bin/env python3
"""Cut a send-ready tranche out of the full version B package.

The full package is 4,046 papers. Measured marginal value says a first read on any paper beats a
second read on the richest one (19.5 / 8.3 / 3.0 pairs per submission for a first read on a
rich / some / none paper, against 2.0 for a second read on a rich one), so a fixed submission
budget buys the most pairs at ONE labeller per paper, spread as wide as the budget allows.

One exception is kept: a small double-read block. At one labeller there is no overlap, so per-worker
recall becomes unmeasurable and a worker who quietly returns nothing looks identical to a barren
paper. Double-reading a few of the richest papers costs well under 1% of the yield and keeps a live
recall estimate, measured the same way version A's 78.1% was.

Papers are taken in the full package's rank order (rich -> some -> none, then expected pairs), and
the contract, checker and examples are copied byte-for-byte so this tranche is the same job.
"""
import argparse
import csv
import json
import os
import shutil

COPY = ['START_HERE.md', 'CONTRACT.md', 'check_my_submission.py',
        'EXAMPLE_submission.json', 'EXAMPLE_paper.txt']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sar_rationale_v2'))
    ap.add_argument('--out', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sar_rationale_v2_tranche1'))
    ap.add_argument('--submissions', type=int, default=1500,
                    help='total submission budget for the tranche')
    ap.add_argument('--qc-double-read', type=int, default=50,
                    help='richest N papers to assign two labellers, purely to keep recall '
                         'measurable')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(a.src, 'ASSIGNMENTS.tsv')), delimiter='\t'))
    rows = [r for r in rows if r.get('priority') == 'A']
    n_papers = a.submissions - a.qc_double_read
    if n_papers > len(rows):
        n_papers = len(rows)
    take = rows[:n_papers]
    for i, r in enumerate(take):
        r['labelers_wanted'] = 2 if i < a.qc_double_read else 1

    pdir = os.path.join(a.out, 'papers')
    if os.path.exists(pdir):
        shutil.rmtree(pdir)
    os.makedirs(pdir)
    os.makedirs(os.path.join(a.out, 'submissions'), exist_ok=True)

    missing = []
    for r in take:
        s = os.path.join(a.src, 'papers', '%s.txt' % r['pmid'])
        if not os.path.exists(s):
            missing.append(r['pmid'])
            continue
        shutil.copy2(s, os.path.join(pdir, '%s.txt' % r['pmid']))
    if missing:
        print('WARNING: %d papers missing from the source package' % len(missing))
        take = [r for r in take if r['pmid'] not in set(missing)]

    fn = list(take[0].keys())
    with open(os.path.join(a.out, 'ASSIGNMENTS.tsv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, delimiter='\t', fieldnames=fn, extrasaction='ignore')
        w.writeheader()
        for r in take:
            w.writerow(r)

    for f in COPY:
        s = os.path.join(a.src, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(a.out, f))
        else:
            print('  WARNING: %s missing from the source package' % f)
    open(os.path.join(a.out, 'submissions', 'README.txt'), 'w').write(
        'Put your finished files here, named  <pmid>__<your_id>.json\n\n'
        'Run the checker FROM THE TASK FOLDER:\n'
        '    python check_my_submission.py submissions/<pmid>__<your_id>.json\n')

    subs = sum(int(r['labelers_wanted']) for r in take)
    size = sum(os.path.getsize(os.path.join(pdir, f)) for f in os.listdir(pdir))
    import collections
    band = collections.Counter(r.get('narrative') for r in take)
    print('papers            %d' % len(take))
    print('submissions       %d  (%d papers double-read for recall QC)'
          % (subs, a.qc_double_read))
    print('bands             %s' % dict(band))
    print('total size        %.1f MB' % (size / 1e6))
    print('\nwrote %s' % a.out)
    json.dump({'papers': len(take), 'submissions': subs,
               'qc_double_read': a.qc_double_read, 'bands': dict(band)},
              open(os.path.join(a.out, 'TRANCHE.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
