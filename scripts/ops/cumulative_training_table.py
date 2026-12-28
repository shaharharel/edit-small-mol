#!/usr/bin/env python
"""The cumulative training table, assembled from PULLED ARTIFACTS rather than from reports.

WHY IT RECOMPUTES NOTHING. Every figure is read out of a run's own early_stopping.json,
resolved_config.json or resolved_budget.json. A table that derives a value is a second
implementation of a metric that already exists, and it can drift from the artifact it describes.

WHY EVERY ROW IS MARKED `full` OR `diagnostic`. The user's constraint is that no training
recommendation may rest on a reduced or historical population -- which makes every fit_only_v3 arm
diagnostic, and every subset/pool arm diagnostic, whatever its result. The mark is therefore a
property of the POPULATION the arm trained, read from its own records path, not a judgement about
its outcome.

VALUE FIRST, STEP SECOND. "Delaying the minimum without improving its value does not count", so a
table that leads with the step invites exactly the reading the bar excludes.

WHY best_epoch COMES FROM THE ARTIFACT AND NEVER FROM A CONSOLE LINE. `NEW MIN` prints on every
improvement and the run continues past it, so THE LAST SUCH LINE IS NOT THE MINIMUM. Reading it that
way produced a published 0.59-0.77 epoch band whose true values are 0.59-0.94 -- a 59% spread
against a 30% one -- across four arms, by two people independently. This table reads `best_epoch`
out of early_stopping.json, and that is the only reason it carried the corrected figures (0.94, 0.70
and 0.59) while the hand-read band was wrong on three of four arms.

WHY EVERY ROW CARRIES ITS OWN STATUS, AND WHY A DIMENSION IS RESOLVED ONLY WHEN EVERY ARM IT RESTS
ON HAS STOPPED. A combined claim is no stronger than its weakest input while reading as stronger
than either -- a true statement and a provisional one joined by "and" launders the second. Each
input is correctly labelled where it is written, so no per-input check catches it: only the summary
can, which makes it this table's job rather than a reviewer's.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# population marks, keyed on the panel a run names in its own resolved_config
FULL = {
    'matched_core_train_v2_scoped__HISTORICAL_SAFE.jsonl': 'full/core-7569',
    'm5h_train_v1__HISTORICAL_SAFE.jsonl': 'full/m5h-18945',
}


def _mark(panel):
    if not panel:
        return 'UNKNOWN'
    base = os.path.basename(panel)
    if base in FULL:
        return FULL[base]
    if 'frac' in base or 'pool' in base:
        return 'diagnostic/subset'
    if 'fit_only' in base:
        return 'diagnostic/historical'
    return 'diagnostic/other:%s' % base


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs-dir', default='data/covf_v93_runs')
    ap.add_argument('--out', default=None)
    ap.add_argument('--running', nargs='*', default=[],
                    help='names of arms still RUNNING, which have no artifact and so cannot appear '
                         'above. A dimension resting on any of them is OPEN.')
    a = ap.parse_args()

    rows = []
    for name in sorted(os.listdir(a.runs_dir)):
        d = os.path.join(a.runs_dir, name)
        es = os.path.join(d, 'early_stopping.json')
        if not os.path.isfile(es):
            continue
        try:
            e = json.load(open(es))
        except Exception:
            continue
        cfg = {}
        rc = os.path.join(d, 'resolved_config.json')
        if os.path.isfile(rc):
            try:
                cfg = json.load(open(rc))
            except Exception:
                pass
        bud = {}
        rb = os.path.join(d, 'resolved_budget.json')
        if os.path.isfile(rb):
            try:
                bud = json.load(open(rb))
            except Exception:
                pass
        best = e.get('best_value')
        # best_step is recorded as an EPOCH on some runs -- report BOTH and never convert one
        # into the other, because steps/epoch differs by task and by sampler on the same panel.
        # STOPPED, read from the ARTIFACT'S EXISTENCE rather than asserted: early_stopping.json is
        # written at the END of a run, so a running arm has none and is ABSENT from this table
        # entirely. A table listing only stopped arms reads as "these are all the arms", which is
        # an absence presenting as completeness -- hence the running-arms note printed below.
        rows.append({
            'status': 'STOPPED (early_stopping.json present)',
            'run': name,
            'task': (cfg.get('tasks') or ['?'])[0] if isinstance(cfg.get('tasks'), list)
                    else cfg.get('tasks') or '?',
            'population': _mark(cfg.get('records')),
            'best_value': best,
            'best_epoch': e.get('best_epoch'),
            'n_trained_evals': e.get('n_trained_evals'),
            'max_steps': bud.get('max_steps'),
            'steps_per_epoch': bud.get('steps_per_epoch'),
            'unit': bud.get('per_epoch_unit_name'),
            'sampler': cfg.get('sampler'),
            'rank': cfg.get('rank'), 'alpha': cfg.get('alpha'),
            'dropout': cfg.get('dropout'), 'lr': cfg.get('lr'),
            'target_modules': cfg.get('target_modules', 'NOT RECORDED (predates the fix)'),
            'monitor': os.path.basename(cfg.get('monitor') or '') or None,
            # THREE STATES, NOT TWO. `train_diagnostic` entered resolved_config only at commit
            # e8699cd8ff8f, so a run that PASSED the flag before that records nothing -- and
            # reading the absence as "no gap" reported 0 of 8 arms with a gap when M5-S and both
            # LoRA arms demonstrably have one, measured from their train.out [gap] lines. That is
            # the absent-field-as-zero trap in the table built to summarise the campaign.
            #
            # The authoritative source for whether a gap EXISTS is the run's train.out, which is
            # on the host rather than here. So this column reports what resolved_config can
            # support and never converts silence into a negative.
            'train_diagnostic': (os.path.basename(cfg.get('train_diagnostic'))
                                 if cfg.get('train_diagnostic')
                                 else ('NOT RECORDED -- resolved_config predates the echo fix; '
                                       'read [gap] lines in train.out to settle it'
                                       if cfg else 'NO resolved_config')),
        })

    rows.sort(key=lambda r: (r['best_value'] is None, r['best_value'] or 0))
    print('CUMULATIVE TRAINING TABLE -- every figure READ from the run\'s own artifacts')
    print('value first, step second, population marked full/diagnostic\n')
    hdr = '%-30s %-6s %-20s %10s %8s %6s %-16s'
    print(hdr % ('run', 'task', 'population', 'best VALUE', 'best ep', 'evals', 'sampler'))
    print('-' * 100)
    for r in rows:
        print(hdr % (r['run'][:30], str(r['task'])[:6], r['population'][:20],
                     ('%.4f' % r['best_value']) if r['best_value'] is not None else 'n/a',
                     ('%.2f' % r['best_epoch']) if r['best_epoch'] is not None else 'n/a',
                     r['n_trained_evals'] or 'n/a', str(r['sampler'])[:16]))
    print()
    n_gap = sum(1 for r in rows if 'TRAIN_DIAGNOSTIC' in str(r['train_diagnostic']))
    n_unk = sum(1 for r in rows if 'NOT RECORDED' in str(r['train_diagnostic'])
                or 'NO resolved_config' in str(r['train_diagnostic']))
    print('  gap CONFIRMED from resolved_config: %d of %d' % (n_gap, len(rows)))
    print('  gap NOT DETERMINABLE from resolved_config: %d (predates the echo fix -- NOT a zero;'
          % n_unk)
    print('    M5-S and both LoRA arms passed the flag and DO have [gap] lines in train.out)')
    full = [r for r in rows if r['population'].startswith('full')]
    print('  arms on a FULL population: %d of %d -- only these may support a recommendation'
          % (len(full), len(rows)))
    print()
    print('  EVERY ROW ABOVE IS A STOPPED ARM. A running arm has no early_stopping.json and is')
    print('  ABSENT here, not absent-as-zero -- so this table is NOT the full set of arms, and a')
    print('  dimension resting on any running arm is OPEN however its rows here read.')
    if a.running:
        print('  RUNNING and therefore absent: %s' % ', '.join(a.running))
    else:
        print('  RUNNING arms: NOT SUPPLIED -- pass --running to name them. Their absence from this')
        print('    list is not evidence that none are running.')
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump({'rows': rows, 'n_with_gap': n_gap,
                       'n_full_population': len(full)}, fh, indent=1, sort_keys=True)
        print('  wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
