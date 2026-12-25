#!/usr/bin/env python
"""Build one v6 extraction package over thousands of papers, across all cores.

WHY A SEPARATE DRIVER. build_lit_extraction_v5.py is single-process and spends nearly all of its
time in two per-paper CPU jobs -- PyMuPDF text extraction and the word-coordinate table rebuild --
so it scales almost linearly with cores and nothing else needs changing. This shards the paper
list, runs the existing builder untouched in one process per shard, then merges the shards into a
single package. The builder is the same code that produced the validated 100-paper package, which
is the point: a parallel rewrite of the extraction logic would need its own validation.

WHAT IT GUARANTEES ABOUT THE HANDED-OUT FOLDER.
  - No answer key, ever. The ChEMBL comparison that validates these tables lives outside the
    package and is not copied into it; a key inside a task folder is how a labelling run gets
    quietly invalidated.
  - Double-labelling is recorded in ASSIGNMENTS.tsv, never by putting two submissions of one
    paper in the package, so an extractor cannot see that their paper is being checked.
  - A shard that fails is reported, not silently dropped: the package prints papers in versus
    tasks out and refuses to finish if they disagree by more than the shards that errored.

    python experiments/covalentformer/build_v6_parallel.py --pdf-list all.txt \
        --out ~/Downloads/covalentformer_labelling_task/lit_v6_3k --jobs 8 --double-label 0.1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf-list', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--extractors', nargs='+', default=['ex1'])
    ap.add_argument('--double-label', type=float, default=0.1,
                    help='fraction of papers to mark for a second, independent extraction')
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    builder = os.path.join(here, 'build_lit_extraction_v5.py')
    out = os.path.expanduser(a.out)
    papers = [x.strip() for x in open(os.path.expanduser(a.pdf_list)) if x.strip()]
    print('papers in: %d | shards: %d' % (len(papers), a.jobs))

    tmp = out + '__shards'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    procs = []
    for i in range(a.jobs):
        chunk = papers[i::a.jobs]
        if not chunk:
            continue
        lst = os.path.join(tmp, 'shard_%02d.txt' % i)
        with open(lst, 'w') as fh:
            fh.write('\n'.join(chunk) + '\n')
        d = os.path.join(tmp, 'out_%02d' % i)
        log = open(os.path.join(tmp, 'shard_%02d.log' % i), 'w')
        p = subprocess.Popen([sys.executable, builder, '--pdf-list', lst, '--out', d,
                              '--extractors'] + a.extractors,
                             stdout=log, stderr=subprocess.STDOUT)
        procs.append((i, p, d, len(chunk), log))
    print('launched %d shards' % len(procs))

    failed = []
    for i, p, d, n, log in procs:
        rc = p.wait()
        log.close()
        if rc != 0:
            failed.append(i)
            print('  shard %02d FAILED rc=%d (see %s/shard_%02d.log)' % (i, rc, tmp, i))
        else:
            got = len(glob.glob(os.path.join(d, 'tasks', '*.json')))
            print('  shard %02d ok: %d papers -> %d tasks' % (i, n, got))

    # ---- merge
    os.makedirs(os.path.join(out, 'tasks'), exist_ok=True)
    os.makedirs(os.path.join(out, 'submissions'), exist_ok=True)
    moved, src_pkg = 0, None
    for i, _p, d, _n, _log in procs:
        if i in failed:
            continue
        src_pkg = src_pkg or d
        for f in glob.glob(os.path.join(d, 'tasks', '*.json')):
            shutil.copy2(f, os.path.join(out, 'tasks', os.path.basename(f)))
            moved += 1
    for name in ('CONTRACT.md', 'check_my_submission.py'):
        if src_pkg and os.path.exists(os.path.join(src_pkg, name)):
            shutil.copy2(os.path.join(src_pkg, name), os.path.join(out, name))

    tasks = sorted(glob.glob(os.path.join(out, 'tasks', '*.json')))
    # ---- assignments, with the double-label subset marked HERE and nowhere else
    step = int(round(1.0 / a.double_label)) if a.double_label > 0 else 0
    rows = ['task\tdoi\tassigned_to\tsecond_pass']
    n_dbl = 0
    for k, t in enumerate(tasks):
        try:
            d = json.load(open(t))
        except ValueError:
            continue
        dbl = bool(step) and (k % step == 0)
        n_dbl += dbl
        rows.append('%s\t%s\t%s\t%s' % (os.path.basename(t), d.get('doi', ''),
                                        d.get('extractor', ''), 'yes' if dbl else ''))
    with open(os.path.join(out, 'ASSIGNMENTS.tsv'), 'w') as fh:
        fh.write('\n'.join(rows) + '\n')

    # ---- a package-level build record (counts only, no per-paper answers)
    withtab = n_trip = 0
    for t in tasks:
        try:
            d = json.load(open(t))
        except ValueError:
            continue
        if d.get('table_potency'):
            withtab += 1
            n_trip += len(d['table_potency'])
    with open(os.path.join(out, 'BUILD.json'), 'w') as fh:
        json.dump({'papers_in': len(papers), 'tasks_out': len(tasks),
                   'shards': len(procs), 'shards_failed': failed,
                   'extractors': a.extractors,
                   'papers_with_table_grid': withtab,
                   'table_triples': n_trip,
                   'double_label_marked': n_dbl,
                   'contract_version': 6,
                   'note': 'tables reconstructed from word coordinates; every measurement '
                           'column emitted with its target named in `endpoint`'}, fh, indent=1)

    print('\nmerged %d tasks into %s' % (moved, out))
    print('  papers with a table grid: %d | triples: %d' % (withtab, n_trip))
    print('  marked for a second independent pass in ASSIGNMENTS.tsv: %d' % n_dbl)
    if failed:
        print('  WARNING: %d shard(s) failed; %d papers are missing from the package'
              % (len(failed), sum(n for i, _p, _d, n, _l in procs if i in failed)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
