#!/usr/bin/env python
"""Score the controlled rationale panel. Panel sensitivity FIRST, then the real items.

READING ORDER IS NOT A STYLE CHOICE. The controls are scored before anything else because
they decide whether the rest of the numbers mean anything. If reviewers do not reject the
seeded v1 fragments, the truncations and the chemistry-swaps, the instrument is blind and its
verdicts on the real rationales carry no information -- which is exactly how the FIRST chemist
panel on this corpus passed while missing the defect that mattered (it never asked whether the
intent sentence was usable English, so 58% noun-phrase fragments went unreported until the user
read the data).

THE THREE CONTROL TYPES AND WHAT EACH PROVES:
  ctrl_v1_fragment   a real v1 `purpose` string, verbatim. Rejecting it proves the panel can
                     see the fragment defect at all.
  ctrl_truncated     a real v2 rationale cut mid-clause. Rejecting it proves sentence_quality
                     is being read rather than skimmed.
  ctrl_swapped_chem  a real rationale grafted onto a DIFFERENT episode's passage and
                     compounds. This is the mislinked-rationale disaster, synthesised. It is
                     the only control that tests whether the panel can protect us from v2's
                     rationale->compound linking step, so its detection rate is reported
                     separately and weighted hardest.

Reviewer identity comes from the FILENAME, not from a field in the payload: the reviewers were
asked for {"verdicts": {...}} only, so keying on a `reviewer` field silently collapsed all
three into one and reported zero items with full coverage.

Usage:
  python scripts/extraction/score_rationale_panel.py \
      --returned <scratch>/rationale_panel/returned \
      --key <scratch>/rationale_panel__KEY.json
"""
import argparse
import collections
import itertools
import json
import os
import re
from pathlib import Path

FIELDS = ('sentence_quality', 'states_intent', 'chemistry_correct', 'briefable')
# what counts as the panel rejecting an item
REJECTED = {'sentence_quality': {'fragment'},
            'states_intent': {'outcome_only', 'goal_only', 'neither'},
            'chemistry_correct': {'wrong'},
            'briefable': {'no'}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--returned', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--json-out')
    a = ap.parse_args()

    key = json.loads(Path(os.path.expanduser(a.key)).read_text())
    ctrl = key['controls']

    V = collections.defaultdict(dict)
    files = sorted(Path(os.path.expanduser(a.returned)).glob('*.json'))
    for f in files:
        m = re.match(r'(chem\d+)__', f.name)
        rv = m.group(1) if m else f.stem          # reviewer from the FILENAME
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        for k, v in (d.get('verdicts') or {}).items():
            V[k][rv] = v
    revs = sorted({r for v in V.values() for r in v})
    full = [k for k in V if len(V[k]) == len(revs)]
    print(f'{len(files)} chunk files, reviewers {revs}')
    print(f'{len(V)} items reviewed, {len(full)} by all {len(revs)}\n')
    if not V:
        return

    def maj(k, q):
        c = collections.Counter(V[k][r].get(q) for r in V[k])
        top, n = c.most_common(1)[0]
        return top if (n > 1 or len(V[k]) == 1) else None

    # ---------- 1. PANEL SENSITIVITY ----------
    print('=== PANEL SENSITIVITY (read this before anything else) ===')
    print(f'{"control type":20} {"n":>3} {"rejected on briefable":>22} '
          f'{"flagged on any field":>21}')
    print('-' * 70)
    sens = {}
    for t in ('ctrl_v1_fragment', 'ctrl_truncated', 'ctrl_swapped_chem'):
        ids = [k for k in V if ctrl.get(k) == t]
        if not ids:
            continue
        rej = sum(1 for k in ids if maj(k, 'briefable') == 'no')
        anyf = sum(1 for k in ids
                   if any(maj(k, q) in REJECTED[q] for q in FIELDS))
        sens[t] = dict(n=len(ids), rejected=rej / len(ids), flagged=anyf / len(ids))
        print(f'{t:20} {len(ids):3} {rej}/{len(ids)} = {rej/len(ids):13.0%} '
              f'{anyf}/{len(ids)} = {anyf/len(ids):12.0%}')
    allc = [k for k in V if ctrl.get(k, 'real') != 'real']
    rej_all = sum(1 for k in allc if maj(k, 'briefable') == 'no')
    print(f'{"ALL CONTROLS":20} {len(allc):3} {rej_all}/{len(allc)} = '
          f'{rej_all/max(len(allc),1):13.0%}')
    blind = rej_all / max(len(allc), 1) < 0.8
    print('\n  VERDICT: ' + ('PANEL IS BLIND (<80% of controls rejected) -- the real-item '
                             'scores below carry NO information'
                             if blind else
                             'panel is sensitive (>=80% of controls rejected) -- real-item '
                             'scores are meaningful'))

    # ---------- 2. REAL ITEMS ----------
    real = [k for k in V if ctrl.get(k, 'real') == 'real']
    print(f'\n=== REAL v2 RATIONALES (n={len(real)}) ===')
    dist = {}
    for q in FIELDS:
        c = collections.Counter(maj(k, q) for k in real)
        dist[q] = {str(x): n for x, n in c.items()}
        tot = sum(c.values())
        print(f'  {q:20} ' + '  '.join(f'{x}={n} ({n/tot:.0%})'
                                       for x, n in c.most_common()))
    good = sum(1 for k in real if maj(k, 'sentence_quality') == 'good')
    di = sum(1 for k in real if maj(k, 'states_intent') == 'design_intent')
    ok = sum(1 for k in real if maj(k, 'chemistry_correct') == 'correct')
    over = sum(1 for k in real if maj(k, 'chemistry_correct') == 'overstated')
    wrong = sum(1 for k in real if maj(k, 'chemistry_correct') == 'wrong')
    br = sum(1 for k in real if maj(k, 'briefable') == 'yes')
    n = max(len(real), 1)
    print(f'\n  well-formed sentence      {good}/{len(real)} = {good/n:.1%}')
    print(f'  states a design intent    {di}/{len(real)} = {di/n:.1%}')
    print(f'  chemistry CORRECT         {ok}/{len(real)} = {ok/n:.1%}')
    print(f'  chemistry OVERSTATED      {over}/{len(real)} = {over/n:.1%}')
    print(f'  chemistry WRONG           {wrong}/{len(real)} = {wrong/n:.1%}   <-- the '
          f'mislinking rate on real data')
    print(f'  BRIEFABLE (chemist would act on it) {br}/{len(real)} = {br/n:.1%}')
    # the honest headline: usable means well-formed AND an intent AND chemistry correct
    usable = sum(1 for k in real
                 if maj(k, 'sentence_quality') == 'good'
                 and maj(k, 'states_intent') == 'design_intent'
                 and maj(k, 'chemistry_correct') == 'correct')
    print(f'\n  USABLE (good sentence + design intent + correct chemistry) '
          f'{usable}/{len(real)} = {usable/n:.1%}')

    # ---------- 3. AGREEMENT ----------
    if len(revs) > 1 and full:
        print(f'\n=== AGREEMENT (items with all {len(revs)} reviewers, n={len(full)}) ===')
        for q in FIELDS:
            una = pw = pwn = 0
            for k in full:
                vals = [V[k][r].get(q) for r in revs]
                if len(set(vals)) == 1:
                    una += 1
                for x, y in itertools.combinations(vals, 2):
                    pwn += 1
                    pw += (x == y)
            print(f'  {q:20} unanimous {una/len(full):6.1%}  pairwise {pw/max(pwn,1):6.1%}')

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(
            {'sensitivity': sens, 'controls_rejected': rej_all / max(len(allc), 1),
             'panel_blind': blind, 'n_real': len(real), 'distributions': dist,
             'usable': usable / n}, indent=1))
        print(f'\nwrote {a.json_out}')


if __name__ == '__main__':
    main()
