#!/usr/bin/env python
"""Did changing the contract change what labellers cite? Same tasks, two rounds.

THE ONE QUESTION. v14 offered ~11 block-only residues per packet -- 46% of the pocket, in 100% of
packets -- and got 0 citations from them across 31,256 residue mentions. The cause was ours: rule 1
still said "only name residues that appear in this packet's TABLE", and `cited_residues` demanded an
atom that a block residue does not have, so the permission in the appended section was unreachable.
v15 rewrites the rule, makes `atom` nullable, and puts the surrounding residues on `site_of_change`,
the field the contract calls the one to read first.

WHY THE PILOT IS DRAWN FROM ALREADY-LABELLED POCKETS. Because then the comparison is PAIRED: the
same packet, the same analogue, two contracts. A difference cannot be explained by one round drawing
easier chemistry. The unpaired totals are reported too, but the paired number is the result.

    python experiments/covalentformer/w4_compare_rounds.py \
        --old ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_5A \
        --new ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_v15_pilot4k
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

RES = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|'
                 r'TYR|VAL)\s?-?\s?(\d{1,4})\b', re.I)


def named(text):
    return {('%s%s' % (m.group(1), m.group(2))).upper() for m in RES.finditer(text or '')}


def packet_sets(pkt):
    """(table residues, block-only residues, {task_id: residues surrounding its edit atoms})."""
    tbl = {r['faces'].split('.')[0].upper()
           for r in (pkt.get('pocket_contacts') or []) if r.get('faces')}
    blk = {b['residue'].upper() for b in (pkt.get('pocket_residues') or [])} - tbl
    around = {}
    for t in pkt.get('tasks') or []:
        s = set()
        for at in ((t.get('site_of_change') or {}).get('atoms') or []):
            for r in (at.get('surrounding_residues') or []):
                s.add(str(r.get('residue', '')).upper())
        around[t.get('task_id')] = s
    return tbl, blk, around


def read_round(d):
    """-> {(packet, task_id): [label, ...]}, and the packet index."""
    pkts = {os.path.basename(f)[:-5]: json.load(open(f))
            for f in glob.glob(os.path.join(d, 'packets', '*.json'))}
    out = collections.defaultdict(list)
    for f in glob.glob(os.path.join(d, 'submissions', '*.json')):
        pid = '__'.join(os.path.basename(f).split('__')[:2])
        try:
            labs = json.load(open(f))
        except Exception:
            continue
        if not isinstance(labs, list):
            labs = [labs]
        for lab in labs:
            out[(pid, lab.get('task_id'))].append(lab)
    return out, pkts


def tally(labels, pkts, tag):
    t = collections.Counter()
    per_labeller = collections.defaultdict(collections.Counter)
    for (pid, tid), labs in labels.items():
        pkt = pkts.get(pid)
        if not pkt:
            continue
        tbl, blk, around = packet_sets(pkt)
        for lab in labs:
            t['labels'] += 1
            n = named(lab.get('reasoning'))
            if n:
                t['labels naming a residue'] += 1
            who = lab.get('labeller') or lab.get('your_id') or '?'
            for r in n:
                t['mentions'] += 1
                per_labeller[who]['mentions'] += 1
                if r in blk:
                    t['BLOCK-ONLY'] += 1
                    per_labeller[who]['block'] += 1
                elif r in tbl:
                    t['in the contact table'] += 1
                else:
                    t['supported by neither'] += 1
                if r in (around.get(tid) or set()):
                    t['within 5 A of a CHANGED atom'] += 1
            # did they use the new citation form at all
            for c in (lab.get('cited_residues') or []):
                if isinstance(c, dict) and c.get('atom') in (None, '', 'null'):
                    t['cited_residues entries with a null atom'] += 1
    m = max(1, t['mentions'])
    print('\n%s' % tag)
    print('  labels %d | naming a residue %d (%.0f%%) | mentions %d'
          % (t['labels'], t['labels naming a residue'],
             100.0 * t['labels naming a residue'] / max(1, t['labels']), t['mentions']))
    for k in ('in the contact table', 'BLOCK-ONLY', 'supported by neither',
              'within 5 A of a CHANGED atom', 'cited_residues entries with a null atom'):
        print('    %-42s %6d  %5.1f%%' % (k, t[k], 100.0 * t[k] / m))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True)
    ap.add_argument('--new', required=True)
    a = ap.parse_args()

    old, old_p = read_round(os.path.expanduser(a.old))
    new, new_p = read_round(os.path.expanduser(a.new))
    print('old round: %d labelled tasks | new round: %d' % (len(old), len(new)))
    if not new:
        print('\nthe new round has no submissions yet -- nothing to compare')
        return 0

    to = tally(old, old_p, 'OLD  %s' % os.path.basename(a.old.rstrip('/')))
    tn = tally(new, new_p, 'NEW  %s' % os.path.basename(a.new.rstrip('/')))

    # ---- the paired read: tasks labelled in BOTH rounds
    shared = sorted(set(old) & set(new))
    print('\nPAIRED on %d tasks labelled in both rounds' % len(shared))
    if not shared:
        print('  none -- the pilot did not draw from the old round, so only the totals above compare')
        return 0
    g = collections.Counter()
    for key in shared:
        pid, tid = key
        pkt = new_p.get(pid) or old_p.get(pid)
        if not pkt:
            continue
        tbl, blk, around = packet_sets(pkt)
        ob = any(named(l.get('reasoning')) & blk for l in old[key])
        nb = any(named(l.get('reasoning')) & blk for l in new[key])
        g['block in neither' if not ob and not nb else
          'block in BOTH' if ob and nb else
          'block only in the NEW round' if nb else 'block only in the OLD round'] += 1
    n = max(1, sum(g.values()))
    for k, v in g.most_common():
        print('  %-30s %5d  %5.1f%%' % (k, v, 100.0 * v / n))
    gained = g['block only in the NEW round']
    print('\n  tasks that gained a block-only citation: %d of %d (%.1f%%)'
          % (gained, n, 100.0 * gained / n))
    print('  block-only share of mentions: %.1f%% -> %.1f%%'
          % (100.0 * to['BLOCK-ONLY'] / max(1, to['mentions']),
             100.0 * tn['BLOCK-ONLY'] / max(1, tn['mentions'])))
    print('\nIf this stayed near zero the contract was not the binding constraint, and the next '
          'thing to question is the TASK: a labeller explaining one edit may simply have no use '
          'for a residue that touches none of its atoms.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
