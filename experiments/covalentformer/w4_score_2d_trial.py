#!/usr/bin/env python
"""Score the with-2D / without-2D crossover on the w4 labelling task.

    python experiments/covalentformer/w4_score_2d_trial.py --dir <trial dir>

THE DESIGN THIS SCORES. 50 tasks, each labelled TWICE -- once with depictions, once without -- by
different labellers, with every labeller working in both arms. So an arm difference cannot be a
task-difficulty difference (identical 50 tasks on both sides) and cannot be a labeller-skill
difference (identical labellers on both sides). Comparisons below are PAIRED on task_id.

THE MEASURE THAT MATTERS IS NOT THE SELF-REPORT. Asking someone whether a picture helped them
measures whether they liked it. The pre-registered objective measure here is ANCHORING ACCURACY:
did the label cite a residue that the edit ACTUALLY touches, as given by the task's own
site_of_change rows? That is the one thing a depiction is supposed to buy -- seeing WHERE the change
is -- and it is gradeable without a chemist. A picture that people enjoy but that does not move
anchoring is not worth rendering ten thousand times.

Rule compliance is scored inline rather than by calling check_my_submission.py, because that script
requires every task of a packet to be present and this trial deliberately takes ONE task per packet
from fifty different packets.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

BANNED = [r'\bimprove[sd]?\b', r'\bimprovement\b', r'\bmore potent\b', r'\bless potent\b',
          r'\bmore active\b', r'\bbetter (?:affinity|binding|potency)\b', r'\bpotency gain\b',
          r'\bgains? potency\b', r'\bboosts? (?:potency|affinity)\b',
          r'\b\d+(?:\.\d+)?\s*-?\s*fold\b', r'\bIC50\b', r'\bEC50\b', r'\bKi\b', r'\bKd\b',
          r'\bpIC50\b', r'\bnM\b', r'\b[µu]M\b', r'\bhigher affinity\b']
BANNED_RE = [re.compile(p, re.I) for p in BANNED]
RES_RE = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|'
                    r'TYR|VAL)\s?-?\s?(\d{1,4})\b', re.I)
NUM_RE = re.compile(r'(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(?![A-Za-z0-9])')
UNCERTAIN = re.compile(r'uncertain|unusually close', re.I)
PACKING = ('polar/apolar packing', 'hydrophobic contact')
UPGRADE = re.compile(r'\b(reach(?:es|ing)?|pairs? with|engag(?:es|ing)|hydrogen[- ]bonds? to|'
                     r'h-bonds? to|coordinat(?:es|ing)|contacting|'
                     r'(?:makes?|forms?|is in|are in)\s+contact\s+with)\b', re.I)


def residues_the_edit_touches(task):
    """Residues on the edit's OWN contact rows -- the ground truth for anchoring."""
    out = set()
    for row in ((task.get('site_of_change') or {}).get('atoms') or []):
        if row.get('faces') and not UNCERTAIN.search(row.get('interaction') or ''):
            out.add(row['faces'].split('.')[0].upper())
    return out


def score_label(lab, item):
    rows = item['pocket_contacts']
    allowed, by_res = {}, collections.defaultdict(list)
    for r in rows:
        if not r.get('faces') or UNCERTAIN.search(r.get('interaction') or ''):
            continue
        res, _, atom = r['faces'].partition('.')
        allowed.setdefault(res.upper(), set()).add((atom, r.get('dist_A')))
        by_res[res.upper()].append(r)
    table_numbers = {round(float(r['dist_A']), 2) for r in rows if r.get('dist_A') is not None}
    ok_numbers = table_numbers | {round(x, 1) for x in table_numbers}

    text = (lab.get('reasoning') or '').strip()
    nw = len(text.split())
    wb = item['word_budget']
    breaks = []

    if nw < wb['min'] or nw > wb['max']:
        breaks.append('word_budget')
    if any(rx.search(text) for rx in BANNED_RE):
        breaks.append('rule6_outcome')

    named = {('%s%s' % (m[0], m[1])).upper() for m in RES_RE.findall(text)}
    if any(r not in allowed for r in named):
        breaks.append('rule1_phantom_residue')
    for n in NUM_RE.findall(text):
        v = round(float(n), 2)
        if v not in ok_numbers and not (v == float(int(v)) and abs(v) <= 12):
            breaks.append('rule1b_phantom_number')
            break
    for res in named:
        kinds = {(r.get('interaction') or '') for r in by_res.get(res, [])}
        if kinds and all(any(k.startswith(p) for p in PACKING) for k in kinds) and UPGRADE.search(text):
            breaks.append('rule9b_packing_upgraded')
            break
    for c in (lab.get('cited_residues') or []):
        if not isinstance(c, dict):
            continue
        res = str(c.get('residue', '')).upper()
        if res not in allowed or (str(c.get('atom')), c.get('dist_A')) not in allowed[res]:
            breaks.append('cited_row_mismatch')
            break

    truth = residues_the_edit_touches(item)
    cited = {str(c.get('residue', '')).upper() for c in (lab.get('cited_residues') or [])
             if isinstance(c, dict)}
    cited |= named
    return {
        'words': nw, 'breaks': sorted(set(breaks)), 'clean': not breaks,
        'anchored': bool(truth and (cited & truth)),
        'anchorable': bool(truth),
        'cited_any': bool(cited),
        'named_offsite': bool(cited and truth and not (cited & truth)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    a = ap.parse_args()
    d = os.path.expanduser(a.dir)

    items = {}
    for who in ('L1', 'L2', 'L3', 'L4'):
        for it in json.load(open(os.path.join(d, 'brief_%s.json' % who))):
            items[(who, it['task_id'])] = it

    recs = []
    missing = []
    for who in ('L1', 'L2', 'L3', 'L4'):
        p = os.path.join(d, 'out_%s.json' % who)
        if not os.path.exists(p):
            missing.append(who)
            continue
        for lab in json.load(open(p)):
            it = items.get((who, lab['task_id']))
            if it is None:
                continue
            s = score_label(lab, it)
            s.update({'who': who, 'arm': it['arm'], 'task_id': lab['task_id'],
                      'n_edit_sites': it['n_edit_sites'],
                      'found': lab.get('found_the_change'),
                      'effort': lab.get('effort_1to5'),
                      'conf': lab.get('confidence')})
            recs.append(s)
    if missing:
        print('NO OUTPUT YET FROM: %s\n' % ', '.join(missing))
    if not recs:
        return 1

    def arm(x):
        return [r for r in recs if r['arm'] == x]

    print('labels scored: %d  (with %d / without %d)'
          % (len(recs), len(arm('with')), len(arm('without'))))
    print()
    print('%-34s %>10s %10s' % ('measure', 'WITH 2D', 'WITHOUT') if False else
          '%-34s %10s %10s' % ('measure', 'WITH 2D', 'WITHOUT'))
    print('-' * 56)

    def pct(rs, f):
        rs = [r for r in rs if f(r) is not None]
        return 100.0 * sum(1 for r in rs if f(r)) / len(rs) if rs else float('nan')

    def line(label, f, fmt='%9.1f%%'):
        w, o = pct(arm('with'), f), pct(arm('without'), f)
        print(('%-34s ' + fmt + ' ' + fmt) % (label, w, o))

    line('anchored on a touched residue', lambda r: r['anchored'] if r['anchorable'] else None)
    line('named only OFF-site residues', lambda r: r['named_offsite'] if r['anchorable'] else None)
    line('cited no residue at all', lambda r: not r['cited_any'])
    line('clean (no rule break)', lambda r: r['clean'])
    for b in ('word_budget', 'rule1_phantom_residue', 'rule1b_phantom_number',
              'rule9b_packing_upgraded', 'cited_row_mismatch', 'rule6_outcome'):
        line('  break: %s' % b, lambda r, b=b: b in r['breaks'])
    line('self-report: change found instantly', lambda r: r['found'] == 'instant')
    line('self-report: struggled to find it', lambda r: r['found'] == 'struggled')

    for nm, f in (('mean words', lambda r: r['words']), ('mean effort 1-5', lambda r: r['effort'])):
        vs = [[f(r) for r in arm(x) if f(r) is not None] for x in ('with', 'without')]
        if vs[0] and vs[1]:
            print('%-34s %10.1f %10.1f' % (nm, sum(vs[0]) / len(vs[0]), sum(vs[1]) / len(vs[1])))

    # PAIRED on task_id: the same task seen both ways. This is the comparison the design buys.
    byt = collections.defaultdict(dict)
    for r in recs:
        byt[r['task_id']][r['arm']] = r
    both = [v for v in byt.values() if 'with' in v and 'without' in v]
    print('\nPAIRED on the same task, n=%d' % len(both))
    for nm, f in (('anchored', lambda r: r['anchored']), ('clean', lambda r: r['clean'])):
        wonly = sum(1 for v in both if f(v['with']) and not f(v['without']))
        oonly = sum(1 for v in both if f(v['without']) and not f(v['with']))
        print('  %-12s only WITH: %-3d   only WITHOUT: %-3d   tied: %d'
              % (nm, wonly, oonly, len(both) - wonly - oonly))

    print('\nby edit complexity (anchoring %)')
    for n in sorted({r['n_edit_sites'] for r in recs}):
        sub = [r for r in recs if r['n_edit_sites'] == n and r['anchorable']]
        w = [r for r in sub if r['arm'] == 'with']
        o = [r for r in sub if r['arm'] == 'without']
        if w and o:
            print('  %d site(s), n=%-3d  with %5.1f%%   without %5.1f%%'
                  % (n, len(sub), 100.0 * sum(r['anchored'] for r in w) / len(w),
                     100.0 * sum(r['anchored'] for r in o) / len(o)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
