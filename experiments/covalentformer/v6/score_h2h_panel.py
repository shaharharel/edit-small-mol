#!/usr/bin/env python3
"""Aggregate a head-to-head panel into the report's sensible/reasoning cells.

    python score_h2h_panel.py --scores <dir of batch_NN_revX.json> \
        --key ~/Downloads/covalentformer_labelling_task/desro_vs_chemdfm_h2h_KEY.json

WHY THIS PANEL AND NOT THE SINGLE-SLOT ONE. The report's own note says borrowing a published
single-slot panel for a cross-arm comparison repeats a comparison "already known to be invalid: a
different reviewer pool, a single-slot design, and an undecidable-ownership rule that put
attribution at 68.8% where the strict reading gives ~46%". The h2h builder puts a number on the
drift: the same arm scored would_show_a_chemist 12.5% in one panel and 25.6% in another, which is
larger than most differences between arms. So an arm's absolute score is only meaningful against
another arm scored in the SAME sitting by the SAME reviewers on the SAME cases, which is what this
panel is and what this script reads.

Consequence for the table: the numbers this prints are comparable TO EACH OTHER and not to the
published cells. Both arms are reported from this panel, including the control, so the comparison
never leans on a cell that came from a different reviewer pool.

MAJORITY OF THREE, NOT POOLED MEAN. Three reviewers judge every slot. A pooled mean lets one
reviewer's systematically harsher bar move the arm's score; a majority vote asks the question the
column actually means -- would most reviewers call this sound. Both are printed, because when they
disagree the disagreement is the finding, and per-reviewer rates are printed too so a single
outlying reviewer is visible rather than averaged away.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

FIELDS = ['edit_identified_correctly', 'atom_attribution_ok', 'invented_chemistry',
          'chemically_sensible_edit', 'would_show_a_chemist']
# The two report columns, and which rubric field each one is.
COLS = {'sensible': 'chemically_sensible_edit', 'reasoning': 'would_show_a_chemist'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--panel', required=True,
                    help='the panel.txt, which is what maps case number -> pair id')
    a = ap.parse_args()

    # The key is keyed by PAIR ID ("28IO A1JY9->A1JY6"), not by case number, so the panel file is
    # what joins them. Reading the case->pair mapping out of the panel rather than trusting the
    # key's dict order: both happen to be in panel order today, and relying on that would break
    # silently the first time a panel is rebuilt with a different seed.
    key = json.load(open(os.path.expanduser(a.key)))
    case_pair = {}
    for line in open(os.path.expanduser(a.panel)):
        m = re.match(r'^CASE (\d+) of \d+\s+id (.+?)\s+target ', line)
        if m:
            case_pair[int(m.group(1))] = m.group(2).strip()
    print('panel cases parsed: %d' % len(case_pair))

    slot_arm = {}
    for c, pair in case_pair.items():
        if pair in key and isinstance(key[pair], dict):
            slot_arm[c] = key[pair]
    unmatched = sorted(set(case_pair) - set(slot_arm))
    if unmatched:
        print('  WARNING: %d case(s) had no key entry by pair id, e.g. %s'
              % (len(unmatched), [case_pair[c] for c in unmatched[:3]]))

    # reviewer -> case -> slot -> record
    got = collections.defaultdict(dict)
    # A REVIEW MAY BE KEYED BY CASE NUMBER OR BY PAIR ID. The human batches are keyed "case 7";
    # a panel whose rubric asks for the case id back gets keys like "28IO A1JY9->A1JZT", and
    # pulling the first digits out of that yields 28 -- a real case number in a long panel, so
    # the judgement is silently filed against the WRONG case rather than dropped. Pair ids are
    # resolved against the panel first, and only a key with no pair id is read as a number.
    pair_case = {v: k for k, v in case_pair.items()}
    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.scores), 'batch_*_rev*.json'))
                   or glob.glob(os.path.join(os.path.expanduser(a.scores), 'review_*.json')))
    for f in files:
        m = re.search(r'_rev([A-Z])', os.path.basename(f)) or \
            re.search(r'review_(\w+)', os.path.basename(f))
        rev = m.group(1)
        try:
            d = json.load(open(f))
        except ValueError as e:
            print('  SKIP %s does not parse: %s' % (os.path.basename(f), e))
            continue
        for ck, rec in d.items():
            k = ck.strip()
            if k in pair_case:
                got[rev][pair_case[k]] = rec
                continue
            mm = re.search(r'(\d+)', k)
            if not mm:
                print('  SKIP unresolvable case key %r in %s' % (ck, os.path.basename(f)))
                continue
            got[rev][int(mm.group(1))] = rec
    print('reviewer files read: %d  (%s)' % (len(files), ', '.join(sorted(got))))

    # arm -> field -> list of (case, reviewer, bool)
    obs = collections.defaultdict(lambda: collections.defaultdict(list))
    missing_key, scored_cases = 0, set()
    for rev, cases in got.items():
        for c, rec in cases.items():
            sa = slot_arm.get(c)
            if not sa:
                missing_key += 1
                continue
            scored_cases.add(c)
            for slot in ('A', 'B'):
                arm = sa.get(slot)
                r = rec.get(slot)
                if not arm or not isinstance(r, dict):
                    continue
                for fl in FIELDS:
                    if isinstance(r.get(fl), bool):
                        obs[arm][fl].append((c, rev, r[fl]))
    if missing_key:
        print('  WARNING: %d scored case(s) have no key entry and were dropped' % missing_key)
    print('cases with at least one score: %d' % len(scored_cases))

    arms = sorted(obs)
    print('\nper-reviewer rates (pooled over that reviewer\'s cases), to expose an outlier:')
    for arm in arms:
        for fl in FIELDS:
            per = collections.defaultdict(list)
            for c, rev, v in obs[arm][fl]:
                per[rev].append(v)
            if not per:
                continue
            bits = '  '.join('%s %3.0f%%(n=%d)' % (rv, 100.0 * sum(vs) / len(vs), len(vs))
                             for rv, vs in sorted(per.items()))
            print('  %-14s %-26s %s' % (arm, fl, bits))

    print('\nMAJORITY OF REVIEWERS (the headline), with pooled in brackets:')
    out = {}
    for arm in arms:
        out[arm] = {}
        print('  %s' % arm)
        for fl in FIELDS:
            bycase = collections.defaultdict(list)
            for c, _rev, v in obs[arm][fl]:
                bycase[c].append(v)
            if not bycase:
                continue
            maj = sum(1 for c, vs in bycase.items() if sum(vs) * 2 > len(vs))
            pooled = [v for vs in bycase.values() for v in vs]
            n3 = sum(1 for vs in bycase.values() if len(vs) >= 3)
            out[arm][fl] = {'majority_pct': 100.0 * maj / len(bycase), 'n_cases': len(bycase),
                            'pooled_pct': 100.0 * sum(pooled) / len(pooled),
                            'cases_with_3_reviewers': n3}
            print('    %-26s %5.1f%%  [pooled %5.1f%%]  n=%d cases, %d with all 3'
                  % (fl, 100.0 * maj / len(bycase), 100.0 * sum(pooled) / len(pooled),
                     len(bycase), n3))

    # COVERAGE GUARD. A majority of three is only a majority of three where three reviewers
    # actually scored the case. Part-way through a panel the reviewer files cover DISJOINT case
    # sets -- batch_01 by reviewers A and B, batch_02 by C -- and then two things go wrong at once:
    # the majority rule over two reviewers demands unanimity and reads low, and the per-reviewer
    # table above compares reviewers on different molecules. Both look like results. So the
    # headline is labelled by its worst coverage rather than printed bare.
    cov = collections.Counter()
    for arm in arms:
        for fl in FIELDS:
            bycase = collections.defaultdict(list)
            for c, _rev, v in obs[arm][fl]:
                bycase[c].append(v)
            for c, vs in bycase.items():
                cov[len(vs)] += 1
            break
        break
    full = cov.get(3, 0)
    total_cases = sum(cov.values())
    complete = full == total_cases and total_cases > 0
    print('\nreviewer coverage over scored cases: %s'
          % ', '.join('%d reviewer(s): %d case(s)' % (k, v) for k, v in sorted(cov.items())))
    if not complete:
        print('  *** PROVISIONAL: %d of %d scored cases have all three reviewers. The majority'
              % (full, total_cases))
        print('      rule needs unanimity where only two have scored, so these read LOW, and the')
        print('      per-reviewer table above compares reviewers on DIFFERENT cases. Do not put')
        print('      these in the report. Re-run when all 12 reviewer files are present.')

    print('\nTHE TWO REPORT COLUMNS, both arms from THIS panel%s:'
          % (' -- PROVISIONAL, DO NOT PUBLISH' if not complete else ''))
    print('  %-14s %10s %10s' % ('arm', 'sensible', 'reasoning'))
    for arm in arms:
        s = out[arm].get(COLS['sensible'], {}).get('majority_pct')
        r = out[arm].get(COLS['reasoning'], {}).get('majority_pct')
        print('  %-14s %9s %10s' % (arm, '%.1f%%' % s if s is not None else '--',
                                    '%.1f%%' % r if r is not None else '--'))
    print('\n  These are comparable to each other and NOT to the published cells, which came from a')
    print('  different reviewer pool and a single-slot design. The control is reported from this')
    print('  panel for exactly that reason.')

    # best_overall, which the single-slot design cannot ask at all
    pick = collections.Counter()
    for rev, cases in got.items():
        for c, rec in cases.items():
            b = rec.get('best_overall')
            sa = slot_arm.get(c) or {}
            if b in ('A', 'B') and sa.get(b):
                pick[sa[b]] += 1
            elif b == 'none':
                pick['none'] += 1
    if pick:
        tot = sum(pick.values())
        print('\nbest_overall, pooled over reviewer-cases (n=%d):' % tot)
        for k, v in pick.most_common():
            print('  %-14s %4d  %5.1f%%' % (k, v, 100.0 * v / tot))

    print()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
