#!/usr/bin/env python
"""Score the paired three-arm intent panel, the one section 3's double-bar cells are waiting on.

WHY THIS IS NOT THE PUBLISHED g3+g4 PANEL. The `sensible`/`reasoning` columns already in section 3
come from an in-house round (16 cases, 3 reviewers, 48 judgements) scored under an earlier
ownership rule. This panel is a different instrument: 3 reviewers x 3 blind slots per case, with a
freshly retrained g3+g4 CONTROL (`g3g4_sib`) scored in the same sitting, and the strict ownership
rule. Its control row reads 6.9% on reasoning where the published g3+g4 column reads 46.5% -- same
model family, different ruler. So these numbers belong in their own column pair alongside the old
ones, never substituted into them, and the control row has to be shown or the arm numbers mean
nothing.

Slot->arm is held in intent_eval_KEY.json and the reviewers never saw it. Reviewer files live in
score_out/batch_NN_rev{A,B,C}.json, keyed by case id then by SLOT letter.

Default aggregation is majority-of-3 reviewers per (case, arm, axis); `--agg any|all|perlabel` are
reported too because the three disagree on `reasoning` by ~4 points and picking one after seeing
them would be the same error that killed the 0.469 claim.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

AXES = ['chemically_sensible_edit', 'would_show_a_chemist', 'edit_identified_correctly',
        'atom_attribution_ok', 'invented_chemistry', 'intent_stated', 'intent_is_specific',
        'intent_is_useful']
ARMS = ['g3g4_sib', 'intent', 'intent_ext']
LABEL = {'g3g4_sib': 'g3+g4 control (retrained, same sitting)',
         'intent': 'g3+g4+intent', 'intent_ext': 'g3+g4+intent (ext)'}


def load(root):
    key = json.load(open(os.path.join(root, 'intent_eval_KEY.json')))
    # votes[(case, arm, axis)] -> list of bools, one per reviewer that scored it
    votes = collections.defaultdict(list)
    revs, files = set(), sorted(glob.glob(os.path.join(root, 'intent_eval/score_out/*.json')))
    for f in files:
        rev = os.path.basename(f).split('_rev')[1].split('.')[0]
        revs.add(rev)
        for case, slots in json.load(open(f)).get('cases', {}).items():
            if case not in key:
                continue
            for slot, scores in slots.items():
                arm = key[case].get(slot)
                if arm is None:
                    continue
                for ax in AXES:
                    if ax in scores and scores[ax] is not None:
                        votes[(case, arm, ax)].append(bool(scores[ax]))
    return key, votes, sorted(revs), files


def aggregate(votes, cases, arm, ax, agg):
    """Collapse reviewers to one verdict per case. Returns a list of 0/1, one per scored case."""
    out = []
    for c in cases:
        v = votes.get((c, arm, ax))
        if not v:
            continue
        if agg == 'majority':
            out.append(int(sum(v) * 2 > len(v)))
        elif agg == 'any':
            out.append(int(any(v)))
        elif agg == 'all':
            out.append(int(all(v)))
        else:                                    # perlabel: every judgement its own row
            out.extend(int(x) for x in v)
    return out


def mcnemar(votes, cases, a, b, ax):
    """Paired, because every case carries all three arms. Exact binomial on discordant pairs."""
    from scipy.stats import binomtest
    nb = na = 0
    for c in cases:
        va, vb = votes.get((c, a, ax)), votes.get((c, b, ax))
        if not va or not vb:
            continue
        xa, xb = int(sum(va) * 2 > len(va)), int(sum(vb) * 2 > len(vb))
        if xb > xa:
            nb += 1
        elif xa > xb:
            na += 1
    n = na + nb
    p = binomtest(nb, n, 0.5).pvalue if n else float('nan')
    return nb, na, float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task'))
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    key, votes, revs, files = load(a.root)
    cases = sorted({c for (c, _, _) in votes})
    print('panel: %d cases, %d reviewers (%s), %d reviewer-files, %d judgements'
          % (len(cases), len(revs), ','.join(revs), len(files),
             sum(len(v) for v in votes.values())))
    ncov = collections.Counter(len(v) for v in votes.values())
    print('reviewers per (case,arm,axis): %s' % dict(sorted(ncov.items())))

    res = {}
    for agg in ['majority', 'any', 'all', 'perlabel']:
        print('\n== aggregation: %s ==' % agg)
        print('%-40s %s' % ('arm', ' '.join('%18s' % x[:18] for x in
              ['chem_sensible', 'would_show', 'intent_stated', 'intent_specific',
               'intent_useful'])))
        for arm in ARMS:
            cells = []
            for ax in ['chemically_sensible_edit', 'would_show_a_chemist', 'intent_stated',
                       'intent_is_specific', 'intent_is_useful']:
                v = aggregate(votes, cases, arm, ax, agg)
                cells.append('%18s' % ('%.3f (n=%d)' % (sum(v) / len(v), len(v)) if v else '-'))
                res.setdefault(agg, {}).setdefault(arm, {})[ax] = (
                    [sum(v), len(v)] if v else None)
            print('%-40s %s' % (LABEL[arm], ' '.join(cells)))

    print('\n== paired McNemar vs the control, majority-of-3 (positive = arm better) ==')
    res['mcnemar'] = {}
    for ax in ['chemically_sensible_edit', 'would_show_a_chemist', 'intent_is_useful',
               'intent_is_specific']:
        for arm in ['intent', 'intent_ext']:
            nb, na, p = mcnemar(votes, cases, 'g3g4_sib', arm, ax)
            print('  %-26s %-12s +%d/-%d   p=%.4g' % (ax, arm, nb, na, p))
            res['mcnemar']['%s|%s' % (ax, arm)] = [nb, na, p]

    if a.out:
        json.dump({'cases': len(cases), 'reviewers': sorted(revs), 'results': res},
                  open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
