#!/usr/bin/env python
"""Do agent reviewers reproduce the human panel? The gate before any agent-scored cell is reported.

WHY THIS EXISTS. `sensible` and `reasoning` are the two columns no script produces, and running
them with agent judges is the plan. But a previous agent-judgement round on 613 candidates scored
`would_make` at 0.61 while `explanation sound` came in at 0.08 -- the agents agreed about molecules
and disagreed about prose, which is exactly the axis the panel is for. So agent scores are not
trusted until they are measured against something.

WHAT THEY ARE MEASURED AGAINST. There is already a human panel and it costs nothing new: ChemDFM
g2 vs g3, three blind reviewers, 16 pairs, 48 judgements per arm, side randomised, unblinded
2026-10-16, humans preferred g3 31 to 13 with all three reviewers independently agreeing. The agents
judged the SAME 16 cases under the SAME contract with the side randomisation untouched.

WHAT COUNTS AS PASSING. Three readings, reported together rather than collapsed:
  1. the ARM verdict -- does the agent panel also prefer g3, and by a margin of the same sign?
  2. per-case preference agreement against the human majority, with the chance rate stated;
  3. per-field agreement on the five booleans, which is where a judge that is right for the wrong
     reason shows up.
A panel that reproduces the arm verdict but not the per-case detail is usable for ranking arms and
not for explaining a single case; that distinction is the point of reporting all three.

    python score_agent_calibration.py --human-dir <panel dir> --agent <f.json> [--agent ...]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

FIELDS = ['edit_identified_correctly', 'atom_attribution_ok', 'invented_chemistry',
          'chemically_sensible_edit', 'would_show_a_chemist']


def majority(vals):
    """True/False by majority; None if the voters tie or nobody voted."""
    v = [x for x in vals if isinstance(x, bool)]
    if not v:
        return None
    t = sum(v)
    return None if t * 2 == len(v) else (t * 2 > len(v))


def pref_majority(vals):
    c = collections.Counter(x for x in vals if x in ('A', 'B', 'neither'))
    if not c:
        return None
    top, n = c.most_common(1)[0]
    # a 1-1-1 split is not a verdict
    return None if sum(1 for k, m in c.items() if m == n) > 1 else top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--human-dir', required=True)
    ap.add_argument('--agent', action='append', required=True)
    ap.add_argument('--key', default='', help='the unblinding key; used ONLY to report the arm '
                                              'verdict, never to score a judge')
    a = ap.parse_args()

    hum = {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.human_dir), 'review_*.json'))):
        hum[os.path.basename(f)[7:-5]] = json.load(open(f))
    ag = {}
    for f in a.agent:
        ag[os.path.basename(f)] = json.load(open(os.path.expanduser(f)))
    print('human reviewers: %s' % ', '.join(sorted(hum)))
    print('agent reviewers: %s' % ', '.join(sorted(ag)))

    cases = sorted(set().union(*[set(d) for d in hum.values()]))
    shared = [c for c in cases if all(c in d for d in ag.values())]
    print('cases: human %d | judged by every agent %d' % (len(cases), len(shared)))
    missing = [c for c in cases if c not in shared]
    if missing:
        print('  NOT judged by every agent, excluded: %s' % ', '.join(missing))

    # ---- 1. the arm verdict
    key = json.load(open(os.path.expanduser(a.key))) if a.key else {}
    def arm_tally(panel):
        t = collections.Counter()
        for c in shared:
            for who, d in panel.items():
                e = d.get(c) or {}
                # the human reviews name it `which_is_better`, the agent reviews `preferred`.
                p = e.get('preferred', e.get('which_is_better'))
                if p in ('A', 'B'):
                    t[(key.get(c, {}) or {}).get(p, p)] += 1
                elif p == 'neither':
                    t['neither'] += 1
        return t
    print('\n1. ARM VERDICT (all judgements pooled)')
    print('   humans: %s' % dict(arm_tally(hum)))
    print('   agents: %s' % dict(arm_tally(ag)))

    # ---- 2. per-case preference agreement vs the human majority
    hit = tot = 0
    for c in shared:
        h = pref_majority([(hum[w].get(c) or {}).get('preferred',
                           (hum[w].get(c) or {}).get('which_is_better')) for w in hum])
        g = pref_majority([(ag[w].get(c) or {}).get('preferred',
                           (ag[w].get(c) or {}).get('which_is_better')) for w in ag])
        if h is None or g is None:
            continue
        tot += 1
        hit += (h == g)
    print('\n2. PER-CASE PREFERENCE, agent majority vs human majority')
    print('   agree %d/%d = %.0f%%   (chance with 3 options ~33%%, with 2 ~50%%)'
          % (hit, tot, 100.0 * hit / max(1, tot)))

    # ---- 3. per-field agreement
    print('\n3. PER-FIELD AGREEMENT (majority vs majority, both sides of every case)')
    print('   %-28s %8s %8s %8s' % ('field', 'agree', 'human+', 'agent+'))
    for fld in FIELDS:
        n = okc = hp = gp = 0
        for c in shared:
            for side in ('A', 'B'):
                h = majority([((hum[w].get(c) or {}).get(side) or {}).get(fld) for w in hum])
                g = majority([((ag[w].get(c) or {}).get(side) or {}).get(fld) for w in ag])
                if h is None or g is None:
                    continue
                n += 1
                okc += (h == g)
                hp += h
                gp += g
        if n:
            print('   %-28s %7.0f%% %7.0f%% %7.0f%%'
                  % (fld, 100.0 * okc / n, 100.0 * hp / n, 100.0 * gp / n))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
