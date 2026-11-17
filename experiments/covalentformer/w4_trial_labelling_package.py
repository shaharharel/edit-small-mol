#!/usr/bin/env python
"""Trial a labelling package before it is handed to anyone: does the checker actually refuse bad work?

    # 1. pick a packet and print what you need to write labels for it
    python experiments/covalentformer/w4_trial_labelling_package.py --pkg <dir> --pick

    # 2. once <dir>/submissions/<packet>__example.json exists, prove the gates fire
    python experiments/covalentformer/w4_trial_labelling_package.py --pkg <dir> --gates

WHY THIS IS A SCRIPT AND NOT A ONE-OFF. The first time this was done by hand it found two defects
that would have reached the labellers: the checker split a submission filename on the first '__',
but a packet_id contains one itself, so NO valid filename could pass -- every labeller would have
been blocked on their first submission; and 79 stereochemistry-only tasks were being presented as
`edit_site_in_contact: false` with no site rows, which reads as "this edit touches nothing in the
pocket" when in fact nothing moved and the configuration inverted. Neither is visible from reading
the documents. Both were found only by running a real submission and then breaking it on purpose.

A checker that passes good work is not evidence of anything; the gates are what protect the dataset,
and an untested gate is an assumption. So --gates takes a submission that PASSES, mutates it twelve
ways, and asserts the checker refuses each one with the right rule. It fails loudly if any mutation
slips through, because a silent gate is worse than no gate: it produces a corpus that looks checked.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import subprocess
import sys


def pick(pkg, min_tasks, lo, hi):
    best = []
    for f in sorted(glob.glob(os.path.join(pkg, 'packets', '*.json'))):
        p = json.load(open(f))
        nc = len(p['pocket_contacts'])
        ts = p['tasks']
        if len(ts) < min_tasks or not (lo <= nc <= hi):
            continue
        frac = sum(1 for t in ts if (t.get('site_of_change') or {}).get('edit_site_in_contact')) / len(ts)
        # a teaching example needs BOTH kinds of answer in it: all-contact teaches that naming a
        # residue is always available, all-no-contact teaches that `no_pocket_basis` is the default.
        best.append((abs(frac - 0.65), p['packet_id'], len(ts), nc, round(frac, 2), f))
    best.sort()
    if not best:
        print('no packet matched; relax --min-tasks or the contact range')
        return 1
    _, pid, nt, nc, frac, f = best[0]
    p = json.load(open(f))
    print('PACKET %s   target %s   pose %s   doc %s' % (pid, p['target_chembl_id'],
                                                        p['pose_source'], p.get('doc_type')))
    print('input  %s' % p['input_smiles'])
    print('%d tasks, %d contact rows, %.0f%% with the edit site in contact\n' % (nt, nc, 100 * frac))
    print('CONTACT ROWS (these and only these may be cited)')
    for r in p['pocket_contacts']:
        if r.get('faces'):
            print('  %-5s %-16s %5s  %s' % (r['atom'], r['faces'], r['dist_A'], r['interaction']))
    print('\nTASKS')
    for t in p['tasks']:
        s = t.get('site_of_change') or {}
        print('  %s  gain %.2f  dLipE %s  dclogp %s  dheavy %s  %s' % (
            t['task_id'].split('::')[-1], t['potency_gain_log'], t['delta_lipe'],
            t['delta_clogp'], t['delta_heavy_atoms'], t.get('edit_type', '')))
        print('     %s' % t['analogue_smiles'])
        for a in (s.get('atoms') or []):
            print('       %-5s %-18s %-5s %s' % (a['atom'], a.get('faces'), a.get('dist_A'),
                                                 (a.get('interaction') or '')[:46]))
        for c in (t.get('stereo_centres') or []):
            print('       STEREO %s %s->%s  %s %s' % (c['atom'], c['input_config'],
                                                      c['analogue_config'], c.get('faces'),
                                                      c.get('dist_A')))
    print('\nwrite labels to %s/submissions/%s__example.json' % (pkg, pid))
    return 0


# Each mutation names the rule it must trip. The checker's message has to MATCH, not merely be
# non-empty: a filename error that happens to reject a text mutation would otherwise read as a
# working gate.
#
# v12 PADDING. Every mutated text must still clear the 40-word floor, or the checker refuses it for
# LENGTH and the gate under test is never reached. That is a false pass that looks like a working
# gate, which is the exact failure this script exists to prevent.
PAD = (' The remainder of this text exists only to clear the forty word floor, so that the rule '
       'under test is the thing being measured here and not the length of what was written.')

# v13 removed the two length gates: length is a TARGET (60-90 words), printed as a note and never
# refused, because the previous round's hard floor bought padding rather than content.
MUTATIONS = [
    ('outcome stated (contract rule 3)', 'rule 3',
     lambda t, ctx: dict(t, reasoning='Adding this group improves potency 10-fold at this target.' + PAD)),
    ('residue absent from table (contract rule 1)', 'rule 1 --',
     lambda t, ctx: dict(t, reasoning='The new group turns toward %s at the back of the site.'
                         % ctx['absent_res'] + PAD,
                         cited_residues=[{'residue': ctx['absent_res'], 'atom': 'CB',
                                          'dist_A': 3.4}])),
    # The fabricated number has to be one THIS table does not contain. A fixed constant does not
    # work: about a quarter of plausible 2-decimal distances are genuine rows of a 25-row pocket, so
    # a hard-coded 3.12 is a real value in some packets and the checker is right to accept it -- six
    # of forty packets "failed" this mutation before it was computed per packet, and every one of
    # those was the test being wrong, not the gate.
    ('invented number (contract rule 2)', 'rule 2',
     lambda t, ctx: dict(t, reasoning=('The added atom sits %s A from the face described above.'
                                       % ctx['absent_number']) + PAD, cited_residues=[])),
    ('packing upgraded (contract rule 4)', 'rule 4',
     lambda t, ctx: (dict(t, reasoning=('The new substituent hydrogen bonds to %s %s at %s A.'
                                        % (ctx['pack_res'], ctx['pack_atom'], ctx['pack_dist'])) + PAD,
                          cited_residues=[{'residue': ctx['pack_res'], 'atom': ctx['pack_atom'],
                                           'dist_A': ctx['pack_dist']}])
                     if ctx['pack_res'] else None)),
    ('cited atom/distance mismatch', 'but not with atom',
     lambda t, ctx: (dict(t, reasoning=('The edit sits against %s as the table describes.'
                                        % ctx['any_res']) + PAD,
                          cited_residues=[{'residue': ctx['any_res'], 'atom': 'XX9', 'dist_A': 9.99}])
                     if ctx['any_res'] else None)),
    # v12 replaced the reason_class gate with this one. The FLOOR is what stops a restated
    # difference passing as a reason, so the floor is itself a rule and has to be tested.
    ('invalid confidence', 'confidence',
     lambda t, ctx: dict(t, confidence='pretty sure')),
    # 175 words, above the 130 ceiling, so it trips on every task whatever its own budget is.
    ('empty reasoning', 'reasoning is empty',
     lambda t, ctx: dict(t, reasoning='   ')),
    ('named residue not cited', 'not in cited_residues',
     lambda t, ctx: (dict(t, reasoning=('The edit sits against %s as the table describes.'
                                        % ctx['any_res']) + PAD,
                          cited_residues=[]) if ctx['any_res'] else None)),
    ('cited_residues omitted', 'cited_residues is required',
     lambda t, ctx: {k: v for k, v in t.items() if k != 'cited_residues'}),
    ('unknown task_id', 'not a task_id',
     lambda t, ctx: dict(t, task_id='NOT__A__REAL::TASK')),
]


def _synth(pkg, pid):
    """A minimal submission that MUST pass: no residue named, no number quoted, no claim made.

    Hand-written labels prove the gates on one contact table. They say nothing about the other
    thousand-odd packets, whose tables differ in which residues appear, which rows are flagged
    uncertain, and which are packing-only -- and the gates branch on exactly those. This builds a
    valid-by-construction baseline for any packet so the mutations can be run across many of them
    cheaply. It deliberately asserts nothing chemical: its only job is to be accepted, so that a
    refusal afterwards is attributable to the mutation and not to the baseline.
    """
    packet = json.load(open(os.path.join(pkg, 'packets', '%s.json' % pid)))
    sub = [{'task_id': t['task_id'],
            'reasoning': 'The edited atoms have no row in this table that supports a named '
                         'contact, so nothing measured here can be pointed at for this change. '
                         'Whatever the reason for it was, this pocket as tabulated does not '
                         'record it, and I would rather say that plainly than reach for a '
                         'residue that the table does not put anywhere near these atoms.',
            'cited_residues': [],
            'confidence': 'low'} for t in packet['tasks']]
    p = os.path.join(pkg, 'submissions', '%s__synthbase.json' % pid)
    json.dump(sub, open(p, 'w'), indent=1)
    return p


def gates(pkg, verbose, synth_n=0):
    if synth_n:
        ids = [os.path.basename(f)[:-5]
               for f in sorted(glob.glob(os.path.join(pkg, 'packets', '*.json')))]
        step = max(1, len(ids) // synth_n)
        picked = ids[::step][:synth_n]
        bad = 0
        for pid in picked:
            p = _synth(pkg, pid)
            try:
                print('\n--- %s (synthetic baseline)' % pid)
                if gates_one(pkg, p, pid, verbose):
                    bad += 1
            finally:
                os.remove(p)
        print('\n%d of %d packets had a gate failure' % (bad, len(picked)))
        return 1 if bad else 0

    subs = [f for f in glob.glob(os.path.join(pkg, 'submissions', '*__example.json'))]
    if not subs:
        print('no <packet>__example.json in %s/submissions -- run --pick and write one first' % pkg)
        return 2
    path = subs[0]
    pid = os.path.basename(path)[:-len('__example.json')]
    return gates_one(pkg, path, pid, verbose)


def gates_one(pkg, path, pid, verbose):
    packet = json.load(open(os.path.join(pkg, 'packets', '%s.json' % pid)))

    # a residue appearing ONLY in packing/hydrophobic rows, for the rule 9b mutation
    kinds, pair = {}, {}
    for r in packet['pocket_contacts']:
        if not r.get('faces'):
            continue
        res, _, atom = r['faces'].partition('.')
        kinds.setdefault(res, set()).add(r['interaction'] or '')
        pair.setdefault(res, (atom, r['dist_A']))
    packing = [res for res, ks in kinds.items()
               if ks and all(k.startswith(('polar/apolar packing', 'hydrophobic contact')) for k in ks)
               and 'unusually close' not in ' '.join(ks)]
    # Mirror the checker's accept-set exactly: the 2-decimal table values, their 1-decimal
    # roundings, and the bare-integer escape it allows for ring sizes and counts.
    tn = {round(float(r['dist_A']), 2) for r in packet['pocket_contacts']
          if r.get('dist_A') is not None}
    ok = tn | {round(x, 1) for x in tn}
    # v13 also whitelists the TASK's own numbers -- the potency gain, clogP movement and
    # heavy-atom change are handed to the labeller, so quoting them is not fabrication. The
    # invented number must avoid those too, or the gate "fails" on a value the checker is right
    # to accept. One packet in forty hit exactly that.
    own = set()
    for t in packet['tasks']:
        for k in ('potency_gain_log', 'delta_clogp', 'delta_heavy_atoms', 'delta_lipe'):
            v = t.get(k)
            if isinstance(v, (int, float)):
                own |= {round(abs(float(v)), 2), round(abs(float(v)), 1)}
    absent = next((v for v in (round(2.50 + 0.01 * i, 2) for i in range(151))
                   if v not in ok and v not in own and v != float(int(v))), 9.87)
    # A residue the checker will actually look up: present in a row that is NOT flagged uncertain,
    # since a residue appearing only in an uncertain row is refused by a different message and the
    # mutation would be testing the wrong gate.
    usable = [res for res, ks in kinds.items()
              if not any('unusually close' in k or 'uncertain' in k for k in ks)]
    present = {r['faces'].split('.')[0].upper() for r in packet['pocket_contacts'] if r.get('faces')}
    absent_res = next(('ALA%d' % n for n in range(100, 999) if 'ALA%d' % n not in present), 'ALA997')
    ctx = {'absent_number': absent, 'absent_res': absent_res,
           'pack_res': packing[0] if packing else None,
           'pack_atom': pair[packing[0]][0] if packing else None,
           'pack_dist': pair[packing[0]][1] if packing else None,
           'any_res': usable[0] if usable else None}

    def run(p):
        r = subprocess.run([sys.executable, 'check_my_submission.py', os.path.relpath(p, pkg)],
                           cwd=pkg, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    rc, out = run(path)
    if rc != 0:
        print('the baseline submission does not pass; fix it before testing the gates:\n%s' % out)
        return 1
    print('baseline PASSES  (%s)' % os.path.basename(path))

    good = json.load(open(path))
    tmp = os.path.join(pkg, 'submissions', '%s__gatetrial.json' % pid)
    failures, skipped = [], []
    try:
        for name, expect, fn in MUTATIONS:
            bad = copy.deepcopy(good)
            m = fn(copy.deepcopy(bad[0]), ctx)
            if m is None:
                skipped.append(name)
                continue
            bad[0] = m
            json.dump(bad, open(tmp, 'w'), indent=1)
            rc, out = run(tmp)
            hit = expect.lower() in out.lower()
            if rc == 0:
                failures.append('%s -- ACCEPTED, gate did not fire' % name)
            elif not hit:
                failures.append('%s -- rejected but not for the right reason (wanted %r)'
                                % (name, expect))
            print('  %-34s %s' % (name, 'refused' if rc and hit else 'PROBLEM'))
            if verbose and rc:
                print('      %s' % out.strip().splitlines()[0])
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    for s in skipped:
        print('  %-34s skipped (this packet has no row of the needed kind)' % s)
    if failures:
        print('\n%d GATE FAILURE(S):' % len(failures))
        for f in failures:
            print('  %s' % f)
        return 1
    print('\nall %d applicable gates refused their mutation.' % (len(MUTATIONS) - len(skipped)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--pick', action='store_true')
    ap.add_argument('--gates', action='store_true')
    ap.add_argument('--min-tasks', type=int, default=6)
    ap.add_argument('--contacts', default='14,36')
    ap.add_argument('-v', '--verbose', action='store_true')
    ap.add_argument('--synth', type=int, default=0,
                    help='with --gates: instead of a hand-written example, build a '
                         'valid-by-construction baseline for this many packets spread across the '
                         'batch and run every mutation against each. Proves the gates on contact '
                         'tables nobody labelled by hand.')
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.contacts.split(','))
    if a.pick:
        return pick(a.pkg, a.min_tasks, lo, hi)
    if a.gates:
        return gates(a.pkg, a.verbose, a.synth)
    ap.error('choose --pick or --gates')


if __name__ == '__main__':
    raise SystemExit(main())
