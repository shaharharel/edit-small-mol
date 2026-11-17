#!/usr/bin/env python
"""Mechanical quality pass over a returned w4 labelling batch, plus inter-labeller agreement.

    python experiments/covalentformer/w4_eval_submissions.py \
        --pkg ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent

WHAT THIS CAN AND CANNOT SAY. It measures the things a machine can check: whether a residue exists
in the packet the labeller was given, whether a number can be pointed at, whether a packing row was
upgraded into chemistry, whether the outcome was stated, whether the budget was respected. Those are
the failures that silently ruined earlier rounds, and they are necessary but nowhere near
sufficient. Reasoning CORRECTNESS, whether a design INTENT is actually present, and whether the
argument is genuinely POCKET-RELATED are judgement calls; they are scored separately by readers.

The one quality signal here that is not mechanical is AGREEMENT. 1,500 tasks were labelled twice by
independent labellers. Where two chemists independently anchor on the same residue, the anchor is
probably real; where they diverge, at least one is reading the pocket differently. That is the
closest thing to ground truth this batch contains, and it costs nothing to compute.

Prior art in this programme: on 240 blind cases with 3 judges, Fleiss kappa was 0.671 for chemical
correctness, 0.355 for intent usefulness and 0.135 for intent clarity. Expect agreement on the
ANCHOR to be far higher than agreement on the REASON; they are different claims.
"""
from __future__ import annotations

import argparse
import collections
import glob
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

# Rule 11 forbids the packet's own ligand atom names in prose -- they are ours (element+index) and
# mean nothing outside the packet. The checker never enforced this, so it is measured here.
LIGATOM_RE = re.compile(r'\b(?:C|N|O|S|F|P|B|Si|Cl|Br|I)\d{1,2}\b')


def analyse(lab, task, packet):
    rows = packet['pocket_contacts']
    allowed, by_res = {}, collections.defaultdict(list)
    for r in rows:
        if not r.get('faces') or UNCERTAIN.search(r.get('interaction') or ''):
            continue
        res, _, atom = r['faces'].partition('.')
        allowed.setdefault(res.upper(), set()).add((atom, r.get('dist_A')))
        by_res[res.upper()].append(r)
    tn = {round(float(r['dist_A']), 2) for r in rows if r.get('dist_A') is not None}
    ok_numbers = tn | {round(x, 1) for x in tn}

    text = (lab.get('reasoning') or lab.get('sentence') or '').strip()
    nw = len(text.split())
    wb = task.get('word_budget') or {'min': 40, 'max': 80}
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
    cited = []
    for c in (lab.get('cited_residues') or []):
        if not isinstance(c, dict):
            continue
        res = str(c.get('residue', '')).upper()
        cited.append(res)
        if res not in allowed or (str(c.get('atom')), c.get('dist_A')) not in allowed[res]:
            breaks.append('cited_row_mismatch')
    if named - set(cited):
        breaks.append('named_not_cited')
    if LIGATOM_RE.search(text):
        breaks.append('rule11_ligand_atom_name')

    truth = set()
    for row in ((task.get('site_of_change') or {}).get('atoms') or []):
        if row.get('faces') and not UNCERTAIN.search(row.get('interaction') or ''):
            truth.add(row['faces'].split('.')[0].upper())

    return {'words': nw, 'breaks': sorted(set(breaks)), 'clean': not breaks,
            'cited': set(cited) | named, 'truth': truth,
            'on_site': bool(truth and ((set(cited) | named) & truth)),
            'anchorable': bool(truth), 'no_residue': not (set(cited) | named),
            'conf': lab.get('confidence'), 'text': text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--dump-sample', default=None, help='write N labels for human/judge scoring')
    ap.add_argument('--sample-n', type=int, default=150)
    a = ap.parse_args()
    pkg = os.path.expanduser(a.pkg)

    packets, recs = {}, []
    for f in sorted(glob.glob(os.path.join(pkg, 'submissions', '*.json'))):
        base = os.path.basename(f)[:-5]
        pid, _, who = base.rpartition('__')
        pp = os.path.join(pkg, 'packets', '%s.json' % pid)
        if not os.path.exists(pp):
            continue
        if pid not in packets:
            packets[pid] = json.load(open(pp))
        packet = packets[pid]
        tasks = {t['task_id']: t for t in packet['tasks']}
        try:
            labs = json.load(open(f))
        except ValueError:
            print('UNPARSEABLE %s' % base)
            continue
        for lab in labs:
            t = tasks.get(lab.get('task_id'))
            if t is None:
                continue
            r = analyse(lab, t, packet)
            r.update({'who': who, 'task_id': lab['task_id'], 'packet_id': pid,
                      'n_edit_sites': t.get('n_edit_sites')})
            recs.append(r)

    prim = [r for r in recs if r['who'] != 'example']
    print('labels analysed: %d  (%s)' % (len(prim), dict(collections.Counter(r['who'] for r in prim))))
    print()
    n = len(prim)
    print('MECHANICAL COMPLIANCE')
    print('  clean, no rule break        %5.1f%%' % (100.0 * sum(r['clean'] for r in prim) / n))
    cb = collections.Counter(b for r in prim for b in r['breaks'])
    for b, c in cb.most_common():
        print('    %-28s %5.1f%%  (%d)' % (b, 100.0 * c / n, c))
    print()
    anch = [r for r in prim if r['anchorable']]
    print('POCKET RELATEDNESS (mechanical proxy)')
    print('  cited a residue the edit touches   %5.1f%%  (n=%d)'
          % (100.0 * sum(r['on_site'] for r in anch) / len(anch), len(anch)))
    print('  cited NO residue at all            %5.1f%%' % (100.0 * sum(r['no_residue'] for r in prim) / n))
    print('  cited only residues OFF the site   %5.1f%%'
          % (100.0 * sum(1 for r in anch if not r['on_site'] and not r['no_residue']) / len(anch)))
    print()
    print('  mean words %.1f' % (sum(r['words'] for r in prim) / n))
    print('  confidence %s' % dict(collections.Counter(r['conf'] for r in prim)))

    # AGREEMENT on the double-labelled tasks
    byt = collections.defaultdict(dict)
    for r in prim:
        byt[r['task_id']][r['who']] = r
    both = [v for v in byt.values() if len(v) >= 2]
    print('\nINTER-LABELLER AGREEMENT  (n=%d double-labelled tasks)' % len(both))
    if both:
        same_any, jac, both_none, one_none = 0, [], 0, 0
        for v in both:
            x, y = list(v.values())[:2]
            A, B = x['cited'], y['cited']
            if not A and not B:
                both_none += 1
                continue
            if not A or not B:
                one_none += 1
            if A & B:
                same_any += 1
            jac.append(len(A & B) / max(len(A | B), 1))
        m = len(both)
        print('  share >=1 cited residue      %5.1f%%' % (100.0 * same_any / m))
        print('  mean Jaccard of cited sets   %5.3f' % (sum(jac) / max(len(jac), 1)))
        print('  both cited no residue        %5.1f%%' % (100.0 * both_none / m))
        print('  exactly one cited none       %5.1f%%' % (100.0 * one_none / m))
        cc = sum(1 for v in both if len(set(r['conf'] for r in v.values())) == 1)
        print('  same confidence level        %5.1f%%' % (100.0 * cc / m))

    if a.dump_sample:
        import random
        rng = random.Random(20261107)
        samp = rng.sample(prim, min(a.sample_n, len(prim)))
        out = []
        for r in samp:
            p = packets[r['packet_id']]
            t = {x['task_id']: x for x in p['tasks']}[r['task_id']]
            out.append({'task_id': r['task_id'], 'target_name': p.get('target_name'),
                        'input_smiles': p['input_smiles'], 'analogue_smiles': t['analogue_smiles'],
                        'potency_gain_log': t['potency_gain_log'],
                        'delta_clogp': t['delta_clogp'], 'delta_heavy_atoms': t['delta_heavy_atoms'],
                        'n_edit_sites': t.get('n_edit_sites'),
                        'site_of_change': t['site_of_change'],
                        'pocket_contacts': p['pocket_contacts'],
                        'label_reasoning': r['text'], 'label_confidence': r['conf'],
                        'mechanical_breaks': r['breaks']})
        json.dump(out, open(a.dump_sample, 'w'), indent=1)
        print('\nwrote %d labels for judging to %s' % (len(out), a.dump_sample))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
