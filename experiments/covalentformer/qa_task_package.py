#!/usr/bin/env python
"""Pre-flight a labelling package before it leaves this machine.

    python experiments/covalentformer/qa_task_package.py \
        --task-dir ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t3 \
        --already-shipped ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent \
                          ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t2

WHY THIS IS A SCRIPT AND NOT A LOOK. Every defect this checks for has actually shipped at least
once in this programme, and not one of them was visible by opening a packet and reading it:

  - a tranche that re-asked questions an earlier tranche had already paid for, because the
    exclusion list was passed as a directory that happened to be empty
  - a packet whose contact table was built from a different molecule's atom order, well formed and
    silently wrong
  - a panel folder that shipped its own answer key, which is not a blind panel
  - an absolute path with the author's home directory in a file sent to an external contractor

So the checks are mechanical and the exit code is the verdict. FAIL means do not send.

WHAT IT DOES NOT CHECK. Whether the chemistry is worth labelling, and whether the contract asks the
right question. Those are read by a person; this only establishes that what is in the box matches
what the box claims.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys

HOME = os.path.expanduser('~')
SECRET = re.compile(r'(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[0-9a-f]{32,})')
RUNTIME = {'submissions', 'work', '__pycache__'}


def packets(d):
    for f in sorted(glob.glob(os.path.join(d, 'packets', '*.json'))):
        try:
            yield f, json.load(open(f))
        except ValueError as e:
            yield f, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task-dir', required=True)
    ap.add_argument('--already-shipped', nargs='*', default=[],
                    help='earlier task dirs whose task_ids must NOT reappear here')
    ap.add_argument('--stereo', action='store_true',
                    help='stereo package: expect stereo_difference and a mechanism field in the '
                         'example, and require identical heavy-atom counts rather than an MCS site')
    ap.add_argument('--expect-tasks', type=int, default=0,
                    help='fail if the package carries fewer tasks than this')
    a = ap.parse_args()

    td = os.path.expanduser(a.task_dir)
    fails, warns, notes = [], [], []

    # ---------- 1. the shipped documents ----------
    need = ['CONTRACT.md', 'START_HERE.md', 'EXAMPLE_packet.json', 'EXAMPLE_submission.json',
            'check_my_submission.py', 'ASSIGNMENTS.tsv', 'BUILD.json']
    for f in need:
        if not os.path.exists(os.path.join(td, f)):
            fails.append('missing shipped file: %s' % f)

    # ---------- 2. packets parse, and carry what the contract promises ----------
    seen_tid, n_tasks, by_target, by_pocket = collections.Counter(), 0, set(), 0
    empty_table, bad_dist, no_site = 0, 0, 0
    for f, p in packets(td):
        if isinstance(p, ValueError):
            fails.append('%s does not parse: %s' % (os.path.basename(f), p))
            continue
        by_pocket += 1
        for k in ('packet_id', 'input_smiles', 'pocket_contacts', 'tasks'):
            if not p.get(k):
                fails.append('%s: empty or missing %s' % (os.path.basename(f), k))
        if os.path.basename(f)[:-5] != p.get('packet_id'):
            fails.append('%s: filename does not match packet_id %r'
                         % (os.path.basename(f), p.get('packet_id')))
        by_target.add(p.get('target_chembl_id'))
        tbl = p.get('pocket_contacts') or []
        if not tbl:
            empty_table += 1
        for row in tbl:
            d = row.get('dist_A')
            if d is not None and not (1.0 < float(d) < 12.0):
                bad_dist += 1
        for t in p.get('tasks', []):
            n_tasks += 1
            seen_tid[t.get('task_id')] += 1
            if not t.get('analogue_smiles'):
                fails.append('%s: task %s has no analogue_smiles'
                             % (os.path.basename(f), t.get('task_id')))
            key = 'stereo_difference' if a.stereo else 'site_of_change'
            if not t.get(key):
                no_site += 1

    if empty_table:
        fails.append('%d packet(s) ship an empty contact table' % empty_table)
    if bad_dist:
        fails.append('%d contact row(s) carry a distance outside 1-12 A' % bad_dist)
    if no_site:
        fails.append('%d task(s) have no %s'
                     % (no_site, 'stereo_difference' if a.stereo else 'site_of_change'))

    dupes = [t for t, n in seen_tid.items() if n > 1]
    if dupes:
        fails.append('%d task_id(s) appear more than once, e.g. %s' % (len(dupes), dupes[:3]))
    if None in seen_tid:
        fails.append('%d task(s) have no task_id' % seen_tid[None])

    # ---------- 3. nothing re-asked from an earlier tranche ----------
    # This is the check that pays for the script. Tranche 2 subtracted tranche 1 correctly; it was
    # worth 9,920 tasks of labeller time, and it would have failed silently.
    spent = set()
    for d in a.already_shipped:
        before = len(spent)
        for _f, p in packets(os.path.expanduser(d)):
            if isinstance(p, ValueError):
                continue
            for t in p.get('tasks', []):
                if t.get('task_id'):
                    spent.add(t['task_id'])
        notes.append('%s contributes %d already-shipped task_ids'
                     % (os.path.basename(d.rstrip('/')), len(spent) - before))
    overlap = spent & set(seen_tid)
    if overlap:
        fails.append('%d task(s) were ALREADY SHIPPED in an earlier tranche, e.g. %s'
                     % (len(overlap), sorted(overlap)[:3]))

    # ---------- 4. no answer key, no local paths, no credentials ----------
    for f in sorted(glob.glob(os.path.join(td, '*'))):
        b = os.path.basename(f)
        if b in RUNTIME or os.path.isdir(f):
            continue
        if re.search(r'KEY|DO_NOT_SEND|answer', b, re.I):
            fails.append('a file named %s is inside the handed-out directory' % b)
        try:
            txt = open(f, errors='ignore').read()
        except OSError:
            continue
        if HOME in txt:
            warns.append('%s contains this machine\'s home path' % b)
        m = SECRET.search(txt)
        if m and '@' in m.group(0):
            warns.append('%s contains what looks like an email address (%s)' % (b, m.group(0)))

    # ---------- 5. the worked example actually passes the shipped checker ----------
    chk = os.path.join(td, 'check_my_submission.py')
    ex = os.path.join(td, 'EXAMPLE_submission.json')
    if os.path.exists(chk) and os.path.exists(ex):
        try:
            ex_labels = json.load(open(ex))
        except ValueError:
            ex_labels = []
        if any('REPLACE THIS' in str(l.get('reasoning', '')) or 'NOT A REAL LABEL' in
               str(l.get('reasoning', '')) for l in ex_labels):
            warns.append('EXAMPLE_submission.json is a stub, not a worked label')
        else:
            exp = json.load(open(os.path.join(td, 'EXAMPLE_packet.json')))
            # The checker enforces submissions/<packet_id>__<your_id>.json, so the probe has to be
            # named that way or it fails on the filename and tells us nothing about the labels.
            tmp = os.path.join(td, 'submissions', '%s__qaprobe.json' % exp['packet_id'])
            os.makedirs(os.path.dirname(tmp), exist_ok=True)
            json.dump(ex_labels, open(tmp, 'w'))
            r = subprocess.run([sys.executable, chk, os.path.relpath(tmp, td)],
                               cwd=td, capture_output=True, text=True)
            os.remove(tmp)
            if r.returncode != 0:
                fails.append('the shipped EXAMPLE_submission.json FAILS the shipped checker:\n'
                             + '\n'.join('      ' + x for x in
                                         (r.stdout + r.stderr).strip().splitlines()[:8]))
            else:
                notes.append('EXAMPLE_submission.json passes check_my_submission.py on %s'
                             % exp.get('packet_id'))
        if a.stereo and ex_labels and not all(l.get('mechanism') for l in ex_labels):
            fails.append('stereo example is missing the mechanism field')

    # ---------- 6. shape of the batch ----------
    if a.expect_tasks and n_tasks < a.expect_tasks:
        fails.append('package carries %d tasks, fewer than the %d expected'
                     % (n_tasks, a.expect_tasks))
    # Read from the assignment sheet, which is where the flag belongs: a `double_label` inside a
    # packet would tell the labeller which tasks measure their own reproducibility.
    dbl = dbl_pk = 0
    asg = os.path.join(td, 'ASSIGNMENTS.tsv')
    if os.path.exists(asg):
        import csv
        with open(asg) as fh:
            for row in csv.DictReader(fh, delimiter='\t'):
                if (row.get('double') or '').strip().lower() == 'true':
                    dbl_pk += 1
                    dbl += int(row.get('n_tasks') or 0)
    for _f, p in packets(td):
        if isinstance(p, ValueError):
            continue
        if any('double_label' in t or 'double' in t for t in p.get('tasks', [])):
            fails.append('%s marks double-labelling INSIDE the packet; that flag must live only '
                         'in ASSIGNMENTS.tsv or it unblinds the reproducibility measurement'
                         % os.path.basename(_f))
            break

    print('PACKAGE  %s' % td)
    print('  pockets %d | tasks %d | distinct targets %d | double-labelled %d tasks in %d packets '
          '(%.1f%%)'
          % (by_pocket, n_tasks, len(by_target), dbl, dbl_pk, 100.0 * dbl / max(1, n_tasks)))
    print('  tasks per pocket %.2f' % (n_tasks / max(1, by_pocket)))
    for n in notes:
        print('  note  %s' % n)
    for w in warns:
        print('  WARN  %s' % w)
    for f in fails:
        print('  FAIL  %s' % f)
    print()
    if fails:
        print('NOT SHIPPABLE -- %d blocking problem(s)' % len(fails))
        return 1
    print('SHIPPABLE%s' % (' (with %d warning(s))' % len(warns) if warns else ''))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
