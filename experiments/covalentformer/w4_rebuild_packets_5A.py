#!/usr/bin/env python
"""Rebuild the W4 labelling packets at a 5 A contact table, plus the residue block.

WHY REBUILD RATHER THAN RE-DERIVE. The T2 and T3 packages already define exactly the scope we want
to relabel -- 3,234 distinct pockets carrying 19,976 analogue tasks -- and every field in them
except the pocket was produced by code that has since been patched twice (v12, v13) and validated
against a reviewer panel. Re-deriving pairs, MCS maps and site_of_change from the CSVs would put
all of that at risk to change one measurement. So each shipped packet is read, its POCKET fields
are recomputed from the same cofold at 5 A, and every other byte is copied through.

WHAT CHANGES, AND WHY EACH ONE HAS TO

  pocket_contacts   recomputed at 5.0 A instead of 4.0. Measured on the literature rationales,
                    22.1% of the residue mentions that are correct and within 5 A sit in the
                    4-5 A band -- invisible at the old cutoff, and more than the per-residue
                    block contributes uniquely.
  pocket_residues   NEW. One row per residue within 5 A with its closest approach. This is the
                    same content the model is given at inference as the POCKET RESIDUES block.
                    It exists because the contact table lists one partner per LIGAND atom, so a
                    residue that is never the closest partner to any single atom cannot appear in
                    it at any cutoff -- 16.2% of correctly-cited residues are in that position.
  site_of_change    its per-atom `faces` and `dist_A` are READ OFF the contact table, so they move
                    with the cutoff and are recomputed from the same pass. Not recomputing them
                    would leave an edit atom labelled "no contact within 4.0 A" beside a table
                    that now shows its contact.
  n_contact_residues  follows the new cutoff.

WHY THE LABELLERS MUST SEE BOTH. 100% of the residue mentions in the 21k's existing labels are
residues the 4 A table named -- 5,963 of 5,963. That is not a coincidence, it is the ceiling of
what the labellers were shown, and it is why the model trained on those labels names a block-only
residue 0% of the time even when the block is in its prompt. The supervision cannot reference what
the labeller never saw. This package is what fixes that.

    python experiments/covalentformer/w4_rebuild_packets_5A.py \
        --src ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t3 \
              ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t2 \
        --out ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_5A
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'v6'))


RESIDUE_RE = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|'
                        r'THR|TRP|TYR|VAL)\s?-?\s?(\d{1,4})\b', re.I)


def named_residues(text):
    return {('%s%s' % (m.group(1), m.group(2))).upper() for m in RESIDUE_RE.finditer(text or '')}


def pose_index():
    """Every cofolded pose on this machine, found by WALKING rather than by counting slashes.

    This globbed data/complexes/*/*/*/*/predictions/*/ -- exactly four directories deep. The
    cofold runs are not all four deep: w4_21k/stereo/pp_stereo3_out/chunk_008/boltz_results_*/
    is five, and data/w4_cifs holds 3,920 more under a layout of its own. The pattern found
    11,223 of 12,130 poses, so 907 pockets were reported as `NO COFOLD -- packet dropped` when
    their structure was sitting on disk -- a build short of its task budget looks like an
    exhausted pool rather than a path bug.
    """
    out = {}
    for root in ('data/complexes', 'data/w4_cifs'):
        for p in glob.glob(os.path.join(ROOT, root, '**', 'predictions', '*', '*_model_0.cif'),
                           recursive=True):
            out.setdefault(os.path.basename(p)[:-len('_model_0.cif')], p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', nargs='+', required=True,
                    help='shipped packages to take packets from, HIGHEST PRIORITY FIRST: a packet '
                         'present in two rounds is taken from the first one named, so the newest '
                         "contract's version of its tasks wins")
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-dist', dest='max_dist', type=float, default=5.0)
    ap.add_argument('--block-dist', dest='block_dist', type=float, default=5.0)
    ap.add_argument('--labellers', type=int, default=5)
    ap.add_argument('--double-frac', dest='double_frac', type=float, default=0.15)
    ap.add_argument('--pilot-labels', dest='pilot_labels', type=int, default=0,
                    help='build a PILOT of about this many labels instead of the full scope, and '
                         'choose its pockets from those that already carry labels in --compare-to. '
                         'Same tasks, two contracts: the only way to tell a contract change from a '
                         'change of pocket.')
    ap.add_argument('--compare-to', dest='compare_to', default='',
                    help='a package whose submissions define the pilot pool')
    ap.add_argument('--exclude-labelled', dest='exclude_labelled', default='',
                    help='the INVERSE of --compare-to: drop every pocket that already carries a '
                         'submission in this package. This is how the rest of a round goes out '
                         'after a pilot without re-sending the pilot itself -- labellers are paid '
                         'per task and a re-sent task is both a cost and a corrupted comparison.')
    ap.add_argument('--target-labels', dest='target_labels', type=int, default=0,
                    help='pick the double-labelled set so that TASKS + RE-READS lands on this '
                         'number, instead of double-labelling a blind fraction of packets. The '
                         'distinct content is what it is -- 13,983 analogues over 3,293 pockets -- '
                         'and the previous corpus reached 24,381 rows only because T2 and T3 '
                         'labelled overlapping packet sets. Asking for a label count makes the '
                         're-reads deliberate, and a re-read is worth having: it is agreement '
                         'data, which the old overlap produced only by accident.')
    ap.add_argument('--fields-like', dest='fields_like', default='',
                    help='drop every packet-level and task-level field that this reference '
                         'package does not also carry. A round assembled from several sources '
                         'inherits their extra fields: pulling tasks from w5_hit2lead_shell '
                         'brought `growth_opportunities`, `tight_contacts`, `atoms_added_at` and '
                         'four more into packets whose CONTRACT.md documents none of them. An '
                         'undocumented field is not a bonus -- `growth_opportunities` lists '
                         'protein atoms in the 4-5 A window, which is an invitation to assert an '
                         'interaction the checker cannot test, and whatever a labeller reads '
                         'there the MODEL never sees. Point this at the round whose labels the '
                         'model was trained on and the task is the same task.')
    ap.add_argument('--furniture-from', dest='furniture_from', default='',
                    help='the package to take CONTRACT.md and EXAMPLE_submission.json from, when '
                         'the FIRST --src has none. Both were read from src[0] alone, and '
                         'w5_hit2lead_shell ships packets and an assignment sheet with no '
                         'contract -- so naming it first produced a 10,006-task package with NO '
                         'CONTRACT.md at all, silently. The contract must already be v15 '
                         '(it is copied verbatim, never amended, when it names `pocket_residues`).')
    ap.add_argument('--union-tasks', dest='union_tasks', action='store_true',
                    help='a packet present in several --src packages keeps the FIRST package\'s '
                         'body, and its task list becomes the union of all of them. Without this '
                         'the later packages\' tasks are invisible: w5_hit2lead_shell carries all '
                         '3,992 pockets, so naming it first shadowed 9,241 tasks that exist only '
                         'in the two w4 rounds, and a round built to label 10,000 new analogues '
                         'found 7,619. Tasks are deduped by task_id and the first package wins any '
                         'collision, so this can only add content, never change a shipped task.')
    ap.add_argument('--max-tasks', dest='max_tasks', type=int, default=0,
                    help='stop adding packets once this many DISTINCT tasks are in hand, in sorted '
                         'packet order. This is the budget to set for a round of new content; '
                         '--target-labels counts TASKS + RE-READS and will meet a 10,000 target by '
                         'double-labelling half the round, which buys agreement data, not labels.')
    ap.add_argument('--exclude-task-ids', dest='exclude_task_ids', nargs='+', default=[],
                    help='packages whose SUBMISSIONS name tasks that are already labelled: those '
                         'tasks are dropped and the rest of their packet is kept. This is the '
                         'task-level counterpart of --exclude-labelled, which drops the whole '
                         'POCKET. Pocket-level exclusion is right after a pilot, when a pocket is '
                         'either done or untouched; it is wrong for a NEW round, because a pocket '
                         'carries a median of 5 analogues and the earlier rounds took the '
                         'best-gain few from each -- 16,860 tasks across the shipped packages have '
                         'never been labelled and 13,359 of them sit in pockets that already have '
                         'a submission. Excluding by pocket would have thrown away 10,000 of the '
                         '16,860 and then reported a short round as an exhausted pool.')
    ap.add_argument('--second-reads', dest='second_reads', nargs='+', default=[],
                    help='packages whose submissions already exist. Build a round of SECOND READS: '
                         'only the tasks that currently carry exactly ONE label, so the round adds '
                         'agreement data instead of new content. The v15 round covered all 13,983 '
                         'tasks with 16,011 labels; v14 reached 24,383 on the SAME 13,983 tasks '
                         'purely because T2 and T3 overlapped by accident. This flag makes that '
                         'redundancy deliberate and aimed.')
    ap.add_argument('--second-read-filter', dest='second_read_filter', default='',
                    choices=['', 'block_cited'],
                    help='block_cited: re-read only the tasks whose ONE existing label cites a '
                         'residue that appears solely in `pocket_residues`. Agreement overall is '
                         'already measured to +-0.03 on 2,028 pairs and more of it buys decimal '
                         'places. This does not: among the doubled tasks, when one labeller cites '
                         'a block residue the other does so only 58% of the time, and 25.3% of the '
                         'singly-labelled tasks rest their block citation on one person. Whether '
                         "the v15 effect is a property of the task or a habit of the labeller is "
                         'the headline result of the round, and it is answered by re-reading those '
                         'specific tasks rather than a random sample of all of them.')
    ap.add_argument('--second-read-labels', dest='second_read_labels', type=int, default=0,
                    help='how many second reads to send. Default 0 = every singly-labelled task.')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    import numpy as np
    import importlib.util

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m

    w3 = load(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3pp')
    ev4 = load(os.path.join(HERE, 'v6', 'evidence_v4.py'), 'ev4')

    poses = pose_index()
    # The contract and checker are written FIRST from now on. They are the cheap part and the part
    # most likely to be wrong, and discovering a formatting error in them after a 14-minute packet
    # loop wastes the loop.
    src_dirs = [os.path.expanduser(s) for s in a.src]

    # one entry per packet id, taken from the first package that has it
    chosen = {}
    extra_tasks = collections.defaultdict(dict)
    for i, d in enumerate(src_dirs):
        for f in sorted(glob.glob(os.path.join(d, 'packets', '*.json'))):
            pid = os.path.basename(f)[:-5]
            if pid not in chosen:
                chosen[pid] = f
            elif a.union_tasks:
                for t in (json.load(open(f)).get('tasks') or []):
                    if t.get('task_id'):
                        extra_tasks[pid].setdefault(t['task_id'], t)
    if a.union_tasks:
        print('union of task lists: %d packet(s) gained tasks from a lower-priority package'
              % sum(1 for pid in extra_tasks if extra_tasks[pid]))

    if a.exclude_labelled:
        ex_dir = os.path.expanduser(a.exclude_labelled)
        done = {'__'.join(os.path.basename(x).split('__')[:2])
                for x in glob.glob(os.path.join(ex_dir, 'submissions', '*.json'))}
        if not done:
            raise SystemExit('--exclude-labelled %s has no submissions: refusing to build, because '
                             'an empty exclusion silently re-sends the whole round' % ex_dir)
        before = len(chosen)
        chosen = {k: v for k, v in chosen.items() if k not in done}
        print('excluding %d pockets already labelled in %s: %d -> %d packets'
              % (len(done), os.path.basename(ex_dir), before, len(chosen)))

    # ---- SECOND READS. A task with two labels has its agreement datum already; a task with one
    # does not. Selecting whole packets would re-send tasks that are already doubled, which the
    # labellers are paid for and which buys nothing, so the packet's `tasks` list is FILTERED to
    # the ones that need a read and the rest of the packet is byte-identical to the round it came
    # from. The first read is never shown -- a labeller who sees it is agreeing with it, not
    # labelling independently -- and the fact that this is a re-read lives in ASSIGNMENTS.tsv only.
    want_tasks, prior_by_pid = None, {}
    if a.exclude_task_ids:
        if a.second_reads:
            raise SystemExit('--exclude-task-ids and --second-reads both filter the task list to '
                             'opposite sets: one wants the tasks that ARE labelled, the other the '
                             'ones that are not. Build them as two rounds.')
        done = set()
        for d in [os.path.expanduser(x) for x in a.exclude_task_ids]:
            subs = glob.glob(os.path.join(d, 'submissions', '*.json'))
            if not subs:
                raise SystemExit('--exclude-task-ids %s has no submissions: refusing to build, '
                                 'because an empty exclusion silently re-sends labelled work' % d)
            for f in subs:
                try:
                    recs = json.load(open(f))
                except ValueError:
                    continue
                for r in (recs if isinstance(recs, list) else [recs]):
                    if isinstance(r, dict) and r.get('task_id'):
                        done.add(r['task_id'])
        want_tasks, kept = {}, 0
        for pid, f in chosen.items():
            ids = {t.get('task_id') for t in (json.load(open(f)).get('tasks') or [])}
            ids |= set(extra_tasks.get(pid) or ())
            fresh = {x for x in ids if x and x not in done}
            if fresh:
                want_tasks[pid] = fresh
                kept += len(fresh)
        chosen = {k: chosen[k] for k in want_tasks}
        print('excluding %d already-labelled task(s): %d unlabelled task(s) across %d packet(s)'
              % (len(done), kept, len(chosen)))
    if a.second_reads:
        counts = collections.Counter()
        one_label = {}
        who = collections.defaultdict(set)
        for d in [os.path.expanduser(x) for x in a.second_reads]:
            subs = glob.glob(os.path.join(d, 'submissions', '*.json'))
            if not subs:
                raise SystemExit('--second-reads %s has no submissions: a round of second reads '
                                 'over an unlabelled package is just the first round again' % d)
            for f in subs:
                pid = '__'.join(os.path.basename(f).split('__')[:2])
                lab = os.path.basename(f)[:-5].split('__')[-1]
                try:
                    L = json.load(open(f))
                except Exception:
                    continue
                for row in (L if isinstance(L, list) else [L]):
                    counts[(pid, row.get('task_id'))] += 1
                    one_label[(pid, row.get('task_id'))] = row.get('reasoning') or ''
                    who[pid].add(lab)
        singles = sorted(k for k, v in counts.items() if v == 1)
        if a.second_read_filter == 'block_cited':
            # The block-only set is per PACKET, so it is read from the source packets once.
            blk = {}
            for d in src_dirs:
                for f in glob.glob(os.path.join(d, 'packets', '*.json')):
                    pid = os.path.basename(f)[:-5]
                    if pid in blk:
                        continue
                    pp = json.load(open(f))
                    tbl = {r['faces'].split('.')[0].upper()
                           for r in (pp.get('pocket_contacts') or []) if r.get('faces')}
                    blk[pid] = {b['residue'].upper()
                                for b in (pp.get('pocket_residues') or [])} - tbl
            before_f = len(singles)
            singles = [k for k in singles
                       if named_residues(one_label.get(k, '')) & blk.get(k[0], set())]
            print('block_cited filter: %d -> %d singly-labelled tasks whose label cites a '
                  'block-only residue' % (before_f, len(singles)))
        print('already labelled: %d tasks | exactly one label: %d | two or more: %d'
              % (len(counts), len(singles), sum(1 for v in counts.values() if v > 1)))
        if not singles:
            raise SystemExit('every labelled task already carries two labels -- nothing to re-read')
        by_pid = collections.defaultdict(list)
        for pid, tid in singles:
            by_pid[pid].append(tid)
        order = sorted(by_pid)
        random.seed(a.seed)
        random.shuffle(order)
        want_tasks, got = {}, 0
        for pid in order:
            if a.second_read_labels and got >= a.second_read_labels:
                break
            if pid not in chosen:
                continue
            want_tasks[pid] = set(by_pid[pid])
            got += len(by_pid[pid])
        prior_by_pid = {pid: ','.join(sorted(who[pid])) for pid in want_tasks}
        chosen = {k: chosen[k] for k in want_tasks}
        print('second reads: %d packets carrying %d tasks' % (len(chosen), got))

    if a.pilot_labels:
        pool = None
        if a.compare_to:
            cmp_dir = os.path.expanduser(a.compare_to)
            pool = {'__'.join(os.path.basename(x).split('__')[:2])
                    for x in glob.glob(os.path.join(cmp_dir, 'submissions', '*.json'))}
            print('pilot pool: %d pockets already labelled in %s'
                  % (len(pool), os.path.basename(cmp_dir)))
        cand = sorted(k for k in chosen if pool is None or k in pool)
        random.seed(a.seed)
        random.shuffle(cand)
        keep, got = [], 0
        for k in cand:
            if got >= a.pilot_labels:
                break
            n = len(json.load(open(chosen[k])).get('tasks') or [])
            keep.append(k)
            got += n
        chosen = {k: chosen[k] for k in keep}
        print('pilot: %d pockets carrying ~%d tasks' % (len(chosen), got))
    print('packets to rebuild: %d (from %s)'
          % (len(chosen), ', '.join(os.path.basename(d) for d in src_dirs)))

    out = os.path.expanduser(a.out)
    os.makedirs(os.path.join(out, 'packets'), exist_ok=True)
    os.makedirs(os.path.join(out, 'submissions'), exist_ok=True)

    pk_fields = tk_fields = None
    if a.fields_like:
        ref = os.path.expanduser(a.fields_like)
        pk_fields, tk_fields = set(), set()
        for f in sorted(glob.glob(os.path.join(ref, 'packets', '*.json')))[:400]:
            d0 = json.load(open(f))
            pk_fields |= set(d0.keys())
            for t0 in (d0.get('tasks') or []):
                tk_fields |= set(t0.keys())
        if not pk_fields:
            raise SystemExit('--fields-like %s has no packets to read a field set from' % ref)
        print('field set from %s: %d packet fields, %d task fields'
              % (os.path.basename(ref), len(pk_fields), len(tk_fields)))

    tally = collections.Counter()
    rows, n_tasks = [], 0
    for pid, path in sorted(chosen.items()):
        if a.max_tasks and n_tasks >= a.max_tasks:
            tally['task budget reached -- packet not built'] += 1
            continue
        d = json.load(open(path))
        if extra_tasks.get(pid):
            have = {t.get('task_id') for t in (d.get('tasks') or [])}
            d['tasks'] = (d.get('tasks') or []) + [t for tid, t in sorted(extra_tasks[pid].items())
                                                   if tid not in have]
        cif = poses.get(pid)
        if not cif:
            tally['NO COFOLD -- packet dropped'] += 1
            continue
        try:
            prot, lig = w3.read_cofold(cif)
        except Exception:
            tally['cofold unreadable -- packet dropped'] += 1
            continue
        if not prot or not lig:
            tally['empty cofold -- packet dropped'] += 1
            continue

        lxyz = np.asarray([L['xyz'] for L in lig])
        # the block: one row per residue, closest approach, exactly the inference content
        near = {}
        for P in prot:
            dd = float(np.min(np.linalg.norm(lxyz - np.asarray(P['xyz']), axis=1)))
            if dd <= a.block_dist:
                k = '%s%s' % (P['res'], P['rn'])
                if k not in near or dd < near[k]:
                    near[k] = round(dd, 2)

        # PER-ATOM SURROUNDINGS -- the v15 change that matters. In v14 the block sat in its own
        # field and 0 of 31,256 residue citations came from it, because `site_of_change` (which the
        # contract calls the field to read first) reports only each changed atom's single NEAREST
        # partner, so explaining an edit through it always lands on a contact-table residue. Here
        # every ligand atom also carries the residues within the cutoff OF THAT ATOM, so the
        # surrounding pocket is on the main path instead of in an appendix.
        surround = {}
        for L in lig:
            near_a = {}
            for P in prot:
                dd = float(np.linalg.norm(np.asarray(P['xyz']) - np.asarray(L['xyz'])))
                if dd <= a.block_dist:
                    k = '%s%s' % (P['res'], P['rn'])
                    if k not in near_a or dd < near_a[k]:
                        near_a[k] = round(dd, 2)
            surround[L['name']] = [{'residue': k, 'dist_A': v}
                                   for k, v in sorted(near_a.items(), key=lambda kv: kv[1])]

        table, by_atom = [], {}
        for L in lig:
            best, bd = w3.nearest(L, prot)
            if best is None or bd > a.max_dist:
                row = {'atom': L['name'], 'el': L['el'], 'faces': None, 'chain': None,
                       'dist_A': None, 'angle_deg': None,
                       'interaction': 'no contact within %.1f A' % a.max_dist}
            else:
                typ, ang = ev4.type_contact(L['el'], best, bd)
                row = {'atom': L['name'], 'el': L['el'],
                       'faces': '%s%s.%s' % (best['res'], best['rn'], best['name']),
                       'chain': best['chain'], 'dist_A': round(bd, 2),
                       'angle_deg': ang, 'interaction': typ}
            table.append(row)
            by_atom[L['name']] = row

        before = len(d.get('pocket_contacts') or [])
        if len(table) != before:
            # the ligand atom order is the packet's own; a different length means a different
            # ligand and the packet must not be silently rewritten
            tally['ATOM COUNT MISMATCH -- packet dropped'] += 1
            continue

        d['pocket_contacts'] = table
        d['pocket_residues'] = [{'residue': k, 'closest_A': v}
                                for k, v in sorted(near.items(), key=lambda kv: kv[1])]
        d['n_contact_residues'] = len(near)
        d['pocket_cutoff_A'] = a.max_dist
        d['pocket_residues_cutoff_A'] = a.block_dist

        # site_of_change reads off the table, so it moves with the cutoff
        for t in d.get('tasks') or []:
            soc = t.get('site_of_change') or {}
            n_in = 0
            for at in soc.get('atoms') or []:
                row = by_atom.get(at.get('atom'))
                if not row:
                    continue
                at['faces'] = row['faces']
                at['dist_A'] = row['dist_A']
                at['surrounding_residues'] = surround.get(at.get('atom'), [])
                n_in += bool(row['faces'])
            if 'atoms' in soc:
                soc['n_site_rows'] = sum(1 for x in soc['atoms'] if x.get('faces'))
                soc['edit_site_in_contact'] = n_in > 0
            t.pop('word_budget', None)   # removed by the v13 patch; never reintroduce it

        if want_tasks is not None:
            keep_ids = want_tasks.get(pid) or set()
            d['tasks'] = [t for t in (d.get('tasks') or []) if t.get('task_id') in keep_ids]
            if not d['tasks']:
                tally['no task left after the task filter -- packet dropped'] += 1
                continue

        if pk_fields is not None:
            for k in [k for k in d if k not in pk_fields]:
                d.pop(k)
                tally['packet field dropped: ' + k] += 1
            for t in (d.get('tasks') or []):
                for k in [k for k in t if k not in tk_fields]:
                    t.pop(k)
                    tally['task field dropped: ' + k] += 1
        json.dump(d, open(os.path.join(out, 'packets', pid + '.json'), 'w'), indent=1)
        tally['packets rebuilt'] += 1
        n_tasks += len(d.get('tasks') or [])
        gains = sorted(t.get('potency_gain_log') or 0 for t in (d.get('tasks') or []))
        rows.append({'packet_id': pid, 'target': d.get('target_chembl_id'),
                     'n_tasks': len(d.get('tasks') or []),
                     'n_contact_residues': len(near),
                     'median_gain': round(gains[len(gains) // 2], 2) if gains else 0,
                     'pose_source': d.get('pose_source') or 'cofold'})

    # ---- the assignment sheet, in the shape the previous rounds used
    random.seed(a.seed)
    rows.sort(key=lambda r: r['packet_id'])
    if a.second_reads:
        dbl = set()
    elif a.target_labels:
        want = a.target_labels - n_tasks
        order = [r['packet_id'] for r in rows]
        random.shuffle(order)
        size = {r['packet_id']: r['n_tasks'] for r in rows}
        dbl, got = set(), 0
        for pid in order:
            if got >= want:
                break
            dbl.add(pid)
            got += size[pid]
        print('double set chosen for a %d-label target: %d packets, %d re-reads'
              % (a.target_labels, len(dbl), got))
    else:
        k = int(round(a.double_frac * len(rows)))
        dbl = set(random.sample([r['packet_id'] for r in rows], k)) if k else set()
    import csv
    cols = ['packet_id', 'target', 'n_tasks', 'n_contact_residues', 'median_gain',
            'pose_source', 'double']
    if prior_by_pid:
        # `double` is false for every row: this round IS the second read, so reading it twice more
        # would make three. `do_not_assign_to` is the only thing that makes the datum worth having
        # -- a second read by the labeller who wrote the first is not independent.
        cols.append('do_not_assign_to')
        for r in rows:
            r['do_not_assign_to'] = prior_by_pid.get(r['packet_id'], '')
    with open(os.path.join(out, 'ASSIGNMENTS.tsv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols, delimiter='\t')
        w.writeheader()
        for r in rows:
            r['double'] = 'true' if r['packet_id'] in dbl else 'false'
            w.writerow(r)

    # ---- the furniture, carried over from the newest shipped round so nothing about the job
    # changes except the pocket
    # THE CHECKER COMES FROM THE REPO, not from the previous round. Inheriting T3's copy shipped a
    # checker that validated residue citations against `pocket_contacts` ONLY, so a labeller citing
    # a residue the new contract had just permitted failed rule 1 with "do not name a residue the
    # model cannot see". The packet and the rules disagreed and the labeller could not tell which
    # to believe -- the labellers found it before we did.
    # THE V15 CHECKER, NOT V14. v14's rule 2 built its allowed-distance set from `pocket_contacts`
    # only, so a labeller citing "GLY190 at 3.23 A" -- a block residue, which the v15 contract
    # explicitly invites -- failed as a fabricated number. The v15 round shipped the fixed file only
    # because it was copied in by hand after this script ran; the line below was still naming v14.
    chk = os.path.join(HERE, 'w4_check_my_submission_v15.py')
    # checked again at the very end, after the contract branch has had its chance to write it

    shutil.copy(chk, os.path.join(out, 'check_my_submission.py'))
    furn = [src_dirs[0]] + ([os.path.expanduser(a.furniture_from)] if a.furniture_from else [])
    for f in ['EXAMPLE_submission.json']:
        for d in furn:
            s = os.path.join(d, f)
            if os.path.exists(s):
                shutil.copy(s, os.path.join(out, f))
                break

    # CONTRACT.md is carried over and AMENDED, never rewritten: the labellers have worked to this
    # document for three rounds and the job has not changed. One row joins the table of what they
    # are given, and one section explains the second projection -- because a reader who meets
    # `pocket_residues` with no explanation will reasonably assume it is a different site.
    src_c = ''
    for d in furn:
        if os.path.exists(os.path.join(d, 'CONTRACT.md')):
            src_c = os.path.join(d, 'CONTRACT.md')
            break
    # A V15 CONTRACT IS COPIED, NOT AMENDED, whatever kind of round this is. The amendment below
    # rewrites v14's rule 1, and it refuses to build when it cannot find that text -- correct for
    # a v14 source, wrong for a v15 one, where the right action is to ship the document unchanged.
    # This was gated on --second-reads, which made "is the source already v15" a property of the
    # round type rather than of the file.
    already_v15 = bool(src_c) and 'pocket_residues' in open(src_c).read()
    if already_v15 and os.path.exists(src_c):
        # A SECOND READ IS THE SAME JOB. The source round IS v15, so there is no v14 rule 1 left to
        # rewrite and the amendment below would refuse to build -- correctly: it is guarding against
        # shipping a contract that forbids what the packets invite. Here the contract already says
        # the right thing, so it is copied byte for byte. Nothing about this round differs from the
        # one that produced the first read, and that is the point: a re-read under a changed
        # contract measures the contract, not agreement.
        c = open(src_c).read()
        if 'pocket_residues' not in c:
            raise SystemExit('REFUSING TO BUILD: %s is not a v15 contract (no mention of '
                             '`pocket_residues`), so these second reads would be taken under the '
                             'rules that produced zero block citations.' % src_c)
        open(os.path.join(out, 'CONTRACT.md'), 'w').write(c)
        # NAME THE FILE IT ACTUALLY CAME FROM. This printed src_dirs[0] regardless, so a
        # contract taken from --furniture-from was reported as coming from a package that has
        # no contract at all -- the one line in the log a reader would use to check this.
        print('contract copied verbatim from %s (already v15: same job, same rules)'
              % os.path.dirname(src_c).split(os.sep)[-1])
    elif os.path.exists(src_c):
        c = open(src_c).read()
        # v15 REWRITES THE RULE, it does not append to it. v14 added a section at the bottom
        # saying a block residue may be cited, and left rule 1 reading "only name residues that
        # appear in this packet's table" and `cited_residues` demanding "the atom and distance
        # exactly as the table prints them". A block residue HAS no atom, so the permission was
        # unreachable: 0 of 31,256 citations used it. The rule and the field spec are what a
        # labeller works from, so those are what change here.
        # EXACT TEXT, copied from the shipped contract including its line breaks and em-dash.
        # A near-miss here replaces nothing and ships a contract that still forbids what the new
        # round is testing -- which is precisely how v14 went out.
        r1_old = ("**1. Only name residues that appear in this packet's table.** The model that "
                  "learns from these\nlabels sees the same table you do. A residue it cannot see "
                  "is a residue it will learn to invent. In\nan earlier round 24% of labels named "
                  "a residue that was not on the input side.")
        r1_new = ("**1. Only name residues this packet shows you -- in EITHER view.** "
                  "`pocket_contacts` and `pocket_residues` are two projections of one pocket, and "
                  "a residue in either is fair to name. The model that learns from these labels "
                  "sees both, exactly as you do. A residue in NEITHER is one it will learn to "
                  "invent.\n\nAbout half the residues lining the site appear only in "
                  "`pocket_residues`, because the contact table lists one protein atom per LIGAND "
                  "atom and a residue that is never the closest thing to any single atom cannot "
                  "appear in it. Those residues are real and they are often the ones that explain "
                  "an edit -- what the new group is growing INTO, rather than what one atom "
                  "touches. In the previous round nobody cited one, because this rule said "
                  "\"the table\". It does not any more.")
        if r1_old in c:
            c = c.replace(r1_old, r1_new, 1)
        else:
            raise SystemExit('REFUSING TO BUILD: rule 1 was not found in %s, so the contract would '
                             'ship still saying "only name residues that appear in this packet\'s '
                             'table" while the packets invite block citations. Fix the match string '
                             'against the real text.' % src_c)
        cr_old = ("**`cited_residues`** \u2014 every residue you named, with the atom and distance "
                  "exactly as the table\nprints them. Empty list if you named none.")
        cr_new = ("**`cited_residues`** -- every residue you named. For a residue from the contact "
                  "table, give\n`atom` and `dist_A` exactly as the table prints them. For a "
                  "residue that appears only in\n`pocket_residues` there IS no atom: leave "
                  "`atom` null and give its closest approach as\n`dist_A`. Empty list if you "
                  "named none.")
        if cr_old in c:
            c = c.replace(cr_old, cr_new, 1)
        else:
            raise SystemExit('REFUSING TO BUILD: the cited_residues spec was not found in %s. It '
                             'demands an atom that a block residue does not have, so leaving it '
                             'unchanged makes the permission unreachable.' % src_c)
        row = ('| `pocket_contacts` | one row per heavy atom of the input: which protein atom is '
               'nearest, how far, and what kind of contact it is |')
        new_row = (row + '\n| `pocket_residues` | **NEW** — one row per RESIDUE within %.1f A of '
                   'any atom of the input, with how close it comes. The same pocket as '
                   '`pocket_contacts`, projected the other way |' % a.block_dist)
        if row in c:
            c = c.replace(row, new_row, 1)
        c += ('\n\n---\n\n## NEW IN THIS ROUND — the pocket around each edit, not just its nearest atom'
              '\n\nTwo things about the pocket changed, and nothing else about the job did.'
              '\n\n**The contact table now reaches %(tbl).1f A instead of 4.0 A.** Rows you have not '
              'seen before will appear. They are real contacts; 4.0 A was simply a tighter cutoff '
              'than the chemistry warranted, and the band between 4 and %(tbl).1f A turns out to carry '
              'a fifth of the residues that published papers actually discuss.'
              '\n\n**`pocket_residues` is new.** The contact table lists, for each atom of the '
              'input, the ONE protein atom nearest to it. That means a residue which lines the '
              'pocket but is never the closest thing to any single atom cannot appear in it at '
              'any cutoff — about half the residues within %(blk).1f A are in exactly that position. '
              '`pocket_residues` lists every one of them with its closest approach.'
              '\n\nThey are two views of ONE pocket, not two pockets. A residue in both is the '
              'same residue. Use whichever supports the point you are making: the contact table '
              'when the argument is about a specific atom-to-atom interaction, `pocket_residues` '
              'when it is about what surrounds the edit.'
              '\n\n**`site_of_change` now carries `surrounding_residues` for each changed atom** '
              '-- every residue within %(blk).1f A of THAT ATOM, nearest first. This is the field to '
              'read first, as before, and it now tells you what the edit is growing into and not '
              'only what its nearest atom touches. Rule 1 and `cited_residues` were rewritten to '
              'match: a residue from either view is citable, and a residue with no atom is cited '
              'with `atom` null and its closest approach as `dist_A`.'
              '\n\nWHY THIS CHANGED. The previous round offered the residue block and not one '
              'label in 24,383 cited from it -- 0 of 31,256 residue mentions -- because rule 1 '
              'still said "the table" and the submission format demanded an atom that a block '
              'residue does not have. That was our defect, not yours.'
              '\n\nEverything else still holds: cite what the packet supports, and do not reason '
              'about what the analogue touches, since no analogue structure is shown.'
              # DICT formatting on purpose: a mapping ignores keys the string does not use, so
              # the placeholder COUNT stops being something to get right. Positional args were
              # wrong in both directions here -- once too few, once too many -- and each time the
              # error fired only after every packet had been written.
              % {'tbl': a.max_dist, 'blk': a.block_dist})
        open(os.path.join(out, 'CONTRACT.md'), 'w').write(c)
    ex = rows[0]['packet_id'] if rows else None
    if ex:
        shutil.copy(os.path.join(out, 'packets', ex + '.json'),
                    os.path.join(out, 'EXAMPLE_packet.json'))

    json.dump({'what': ('W4 hit-to-lead intent, SECOND READS of singly-labelled tasks'
                        if a.second_reads else
                        'W4 hit-to-lead intent, relabelled at a 5 A contact table + residue block'),
               'second_reads_of': [os.path.expanduser(x) for x in a.second_reads],
               'contract_version': 15,
               'packets_from': src_dirs,
               'pocket_cutoff_A': a.max_dist, 'pocket_residues_cutoff_A': a.block_dist,
               'n_packets': len(rows), 'n_tasks': n_tasks,
               'n_labellers': a.labellers, 'double_frac': a.double_frac,
               'n_double_packets': len(dbl), 'seed': a.seed,
               'n_rereads': sum(r['n_tasks'] for r in rows if r['packet_id'] in dbl),
               'n_labels_total': n_tasks + sum(r['n_tasks'] for r in rows
                                               if r['packet_id'] in dbl),
               'checker': 'w4_check_my_submission_v15.py (block residues citable with a null atom)',
               'tally': dict(tally)},
              open(os.path.join(out, 'BUILD.json'), 'w'), indent=1)

    for kk, v in tally.most_common():
        print('  %-40s %5d' % (kk, v))
    print('packets %d | tasks %d | double-labelled packets %d (%.0f%%)'
          % (len(rows), n_tasks, len(dbl), 100.0 * len(dbl) / max(1, len(rows))))
    print('contact residues per packet: %.1f (was ~%.1f at 4.0 A)'
          % (sum(r['n_contact_residues'] for r in rows) / max(1, len(rows)), 0.0))
    # A PACKAGE WITHOUT ITS CONTRACT IS NOT A PACKAGE. Both the contract branches are
    # conditional, and when neither fired -- the first --src had no CONTRACT.md -- the build
    # printed "wrote <dir>" over a package whose labellers had no rules at all. Checked here
    # rather than in the branches so no future branch can reintroduce the same silence.
    must = ['CONTRACT.md', 'check_my_submission.py', 'ASSIGNMENTS.tsv', 'BUILD.json']
    missing = [f for f in must if not os.path.exists(os.path.join(out, f))]
    if missing:
        raise SystemExit('REFUSING TO SHIP %s: missing %s. Name a v15 package in '
                         '--furniture-from.' % (out, ', '.join(missing)))
    print('wrote %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
