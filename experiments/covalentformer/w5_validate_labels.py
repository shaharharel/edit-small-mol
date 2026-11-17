#!/usr/bin/env python
"""Computational validation of w5 labels -- the things `check_my_submission.py` cannot see.

The checker is a hygiene gate: residues exist, numbers are quotable, roles are supported, the
outcome is not stated. It passes a file that is internally consistent and still useless. These are
the failure modes that survive it, each one something we have actually been burned by:

  SIBLING COLLAPSE. The growth block and the contact table are properties of the input, identical
  for every analogue of it -- 96.1% of packets share their block with a sibling. If the LABELS come
  back near-identical across the siblings too, then the corpus is a pocket description repeated N
  times and the model will learn to emit a pocket description. This is the single most important
  number here, because it is the label-layer version of the defect the cohort found in the prompt.

  DICTATION. A label that transcribes the row it cites teaches transcription. Measured as the
  fraction of a label's content words that are lifted from its own packet's printed rows.

  ROLE HYGIENE BEYOND THE CHECKER. The checker enforces `grown_toward` only where it can: reach and
  edit-site membership. It cannot tell whether a `contact` role was used for a residue that is in
  fact only a growth target, nor whether `available_not_taken` is being used as a loophole to
  mention a shelf with no argument attached.

  TABLE USE BY EDIT TYPE. If nobody cites `tight_contacts` on the edits that shrank, that block is
  decoration and should come out before 21k labels are bought.

  OUTCOME LEAKAGE BY NUMBER. Rule 3 is enforced by word list. A label can still leak the answer by
  quoting the potency gain as a bare number, which the word list never sees.

    python experiments/covalentformer/w5_validate_labels.py --task-dir <trial dir>
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics as st

STOP = set('''a an the and or of to in on at from for with by as is are was were be been it its
this that these those which who whom whose into onto over under more less than then so such but if
not no nor only also both each any all some one two three new would could should may might can
will shall do does did done have has had having here there where when while because since although
though however therefore thus hence rather both either neither'''.split())

RES_RE = re.compile(r'\b([A-Z]{3})[- ]?(\d{1,4})\b')
NUM_RE = re.compile(r'\d+\.\d+')


def words(t):
    return [w for w in re.findall(r"[a-z][a-z'-]+", (t or '').lower()) if w not in STOP]


def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if (A | B) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task-dir', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    d = os.path.expanduser(a.task_dir)

    packets = {}
    for f in glob.glob(os.path.join(d, 'packets', '*.json')):
        p = json.load(open(f))
        packets[p['packet_id']] = p

    subs = []
    for f in sorted(glob.glob(os.path.join(d, 'submissions', '*.json'))):
        pid = os.path.basename(f).split('__')
        pid = '%s__%s' % (pid[0], pid[1])
        try:
            rows = json.load(open(f))
        except ValueError:
            print('UNPARSEABLE %s' % f)
            continue
        subs.append((os.path.basename(f), pid, rows))
    if not subs:
        return print('no submissions in %s' % os.path.join(d, 'submissions'))

    report = {}
    print('submissions %d over %d packets\n' % (len(subs), len({s[1] for s in subs})))

    # ---------------- per-label measurements ----------------
    roles = collections.Counter()
    by_edit = collections.defaultdict(collections.Counter)
    wc, dict_frac, miscited, bare_gain = [], [], [], []
    no_arg_not_taken = []
    for fname, pid, rows in subs:
        pk = packets.get(pid)
        if pk is None:
            print('submission for an unknown packet: %s' % fname)
            continue
        tasks = {t['task_id']: t for t in pk['tasks']}
        # every token printed in this packet's three tables, for the dictation measure
        printed = []
        for r in pk['pocket_contacts']:
            printed += words(r.get('interaction'))
        for g in pk.get('growth_opportunities') or []:
            printed += words(g.get('anchor_kind')) + words(g.get('vector')) + words(g.get('pocket_here'))
        for t in pk.get('tight_contacts') or []:
            printed += words(t.get('interaction'))
        printed = set(printed)
        growth_atoms = {(x['target'].partition('.')[0], x['target'].partition('.')[2])
                        for x in (pk.get('growth_opportunities') or [])}
        contact_atoms = {(r['faces'].partition('.')[0], r['faces'].partition('.')[2])
                         for r in pk['pocket_contacts'] if r.get('faces')}
        for lab in rows:
            tid = lab.get('task_id')
            t = tasks.get(tid)
            if t is None:
                continue
            sent = lab.get('reasoning') or lab.get('sentence') or ''
            w = words(sent)
            wc.append(len(sent.split()))
            dict_frac.append(len([x for x in w if x in printed]) / max(len(w), 1))
            kind = ('grew' if t['delta_heavy_atoms'] > 0 else
                    'shrank' if t['delta_heavy_atoms'] < 0 else 'same count')
            for c in (lab.get('cited_residues') or []):
                role = c.get('role')
                roles[role] += 1
                by_edit[kind][role] += 1
                key = (str(c.get('residue', '')).upper(), str(c.get('atom')))
                if role == 'contact' and key in growth_atoms and key not in contact_atoms:
                    miscited.append((tid, key, 'contact role on a growth-only atom'))
                if role == 'available_not_taken':
                    # a loophole if the residue is named with no clause saying it was not used
                    near = re.search(r'(not (taken|used|exploited|pursued)|left (open|empty|'
                                     r'unused)|without (using|reaching)|does not (reach|extend))',
                                     sent, re.I)
                    if not near:
                        no_arg_not_taken.append((tid, key))
            # bare potency number: rule 3's word list cannot see it
            gain = t.get('potency_gain_log')
            if isinstance(gain, (int, float)):
                for n in NUM_RE.findall(sent):
                    if abs(float(n) - abs(float(gain))) < 0.005:
                        bare_gain.append((tid, n))

    print('ROLE USE (%d citations)' % sum(roles.values()))
    for r, n in roles.most_common():
        print('  %-22s %3d (%.0f%%)' % (r, n, 100*n/sum(roles.values())))
    print('\nROLE BY EDIT TYPE -- the test of rule 1c')
    for kind in ('grew', 'shrank', 'same count'):
        c = by_edit[kind]
        print('  %-11s %s' % (kind, dict(c) if c else '(no citations)'))

    print('\nLENGTH    mean %.0f words, range %d-%d' % (st.mean(wc), min(wc), max(wc)))
    print('DICTATION fraction of content words lifted from the packet\'s own rows: '
          'mean %.3f max %.3f' % (st.mean(dict_frac), max(dict_frac)))

    if miscited:
        print('\nROLE MISUSE the checker cannot catch: %d' % len(miscited))
        for x in miscited[:6]:
            print('   %s %s -- %s' % x)
    else:
        print('\nROLE MISUSE the checker cannot catch: none')
    if no_arg_not_taken:
        print('available_not_taken with no not-taken clause in the text: %d' % len(no_arg_not_taken))
        for x in no_arg_not_taken[:6]:
            print('   %s %s' % x)
    else:
        print('available_not_taken always accompanied by an explicit not-taken clause')
    if bare_gain:
        print('POTENCY LEAKED AS A BARE NUMBER (rule 3 word list is blind to this): %d' % len(bare_gain))
        for x in bare_gain[:6]:
            print('   %s quotes %s' % x)
    else:
        print('no label quotes the potency gain as a bare number')

    # ---------------- sibling collapse ----------------
    print('\nSIBLING COLLAPSE -- do the analogues of one input get distinguishable labels')
    worst = []
    for fname, pid, rows in subs:
        texts = [(r.get('task_id'), words(r.get('reasoning') or r.get('sentence') or ''))
                 for r in rows]
        if len(texts) < 2:
            continue
        sims = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                s = jaccard(texts[i][1], texts[j][1])
                sims.append((s, texts[i][0], texts[j][0]))
        sims.sort(reverse=True)
        print('  %-44s n=%2d  median %.2f  max %.2f' %
              (pid, len(texts), st.median([s[0] for s in sims]), sims[0][0]))
        worst += sims[:2]
    worst.sort(reverse=True)
    if worst:
        print('  most similar sibling pairs:')
        for s, x, y in worst[:4]:
            print('    %.2f  %s  vs  %s' % (s, x.split('::')[-1], y.split('::')[-1]))
        print('  reading: >0.6 median means the labels are describing the pocket, not the edit.')

    if a.out:
        json.dump({'roles': dict(roles),
                   'role_by_edit': {k: dict(v) for k, v in by_edit.items()},
                   'dictation_mean': st.mean(dict_frac),
                   'words_mean': st.mean(wc),
                   'role_misuse': len(miscited),
                   'not_taken_without_clause': len(no_arg_not_taken),
                   'bare_gain_leaks': len(bare_gain)}, open(a.out, 'w'), indent=1)
        print('\nwritten to %s' % a.out)


if __name__ == '__main__':
    raise SystemExit(main())
