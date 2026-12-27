#!/usr/bin/env python
"""Per-component train/validation curves and the TRAIN-VALIDATION GAP, per arm. CPU only.

THE GAP IS THE PRIMARY READOUT, NOT ||dW||. Per-parameter update magnitude describes how far the
adapter MOVED, not whether it GENERALISED: a large update with a small held-out gap is not
overfitting, and a small update with a large gap still is. ||dW|| stays as a descriptive column
(adapter_update_magnitude.py) and the gap decides.

WHAT THE GAP SEPARATES, which is the distinction the user calls essential:
  training falls while validation rises  -> OVERFITTING
  training and validation both flatten   -> OPTIMIZATION SATURATION
Only the first is addressed by a smaller adapter or stronger regularization.

TWO HONEST LIMITS, printed with every table rather than in a footnote:
  - TRAINING per-field values are SINGLE-BATCH and noisy. Two adjacent steps are different
    minibatches, so any one difference conflates batch variation with learning. A DIRECTION over
    many points is interpretable; a step-to-step delta is not.
  - VALIDATION values come from end-of-run artifacts, so a LIVE arm has training only until it
    finishes. A missing validation column is reported as not-yet-written, never as flat.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _train_series(run_dir):
    p = os.path.join(run_dir, 'train_log.jsonl')
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p)]


def _frozen(run_dir):
    """The step-0 diagnostic, which is the LEFTMOST column of every series.

    A SERIES READ FROM ITS SECOND POINT ONWARD IS NOT THE SERIES. M1's product went
    frozen 0.5631 -> 0.4569 at step 27 (-18.9%) and then 0.4623, 0.4743: it LEARNED AND THEN
    STOPPED, which a reader starting at the first trained point sees as 'flat, never learned'.
    Those are different findings and only the frozen column separates them.
    """
    p = os.path.join(run_dir, 'early_stopping.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    for h in d.get('history') or []:
        if not h.get('is_trained'):
            return {'value': h.get('value'),
                    'fields': (h.get('detail') or {}).get('field_values') or {}}
    return None


def _val_series(run_dir, steps_per_epoch=None):
    p = os.path.join(run_dir, 'early_stopping.json')
    if not os.path.exists(p):
        return None                      # NOT an empty list: absent != no evaluations
    d = json.load(open(p))
    out = []
    for h in d.get('history') or []:
        if not h.get('is_trained'):
            continue
        ep = h.get('epoch')
        det = h.get('detail') or {}
        out.append({'epoch': ep,
                    # the history entry carries `epoch`, NOT `step`; derived and labelled
                    'step_derived': int(round(ep * steps_per_epoch)) if (ep and steps_per_epoch)
                                    else None,
                    'value': h.get('value'),
                    'fields': det.get('field_values') or {},
                    'rows_scored': det.get('monitor_rows_scored'),
                    'prompts': det.get('distinct_prompts_scored'),
                    'papers': det.get('distinct_papers_scored')})
    return out


def table(run_dir, label, steps_per_epoch):
    tr = _train_series(run_dir)
    va = _val_series(run_dir, steps_per_epoch)
    print('=== %s ===' % label)
    if not tr:
        print('  no train_log.jsonl -- NOT EXAMINABLE, not zero')
        return
    if va is None:
        print('  validation: early_stopping.json NOT YET WRITTEN (end-of-run artifact).')
        print('  Reporting the TRAINING half only; the gap is unavailable rather than zero.')
    fz = _frozen(run_dir)
    by_step = {r['step']: r for r in tr}
    if fz:
        print('  FROZEN (step 0, the leftmost column -- a series read from its second point')
        print('  onward is not the series):  aggregate %.4f  per-field %s'
              % (fz['value'], {k: round(v, 4) for k, v in sorted(fz['fields'].items())}))
    else:
        print('  FROZEN: not recorded in this artifact -- reported as absent, not as zero')
    print('  %-7s %-9s | %s' % ('step', 'val_aggr', 'per-field  TRAIN -> VAL   (gap)'))
    for v in (va or []):
        s = v['step_derived']
        t = by_step.get(s) or {}
        tf = t.get('field_losses') or {}
        vf = v['fields'] or {}
        parts = []
        for f in sorted(set(tf) | set(vf)):
            a, b = tf.get(f), vf.get(f)
            if a is None or b is None:
                parts.append('%s %s' % (f, 'train' if b is None else 'val'))
            else:
                parts.append('%s %.4f->%.4f (%+.4f)' % (f, a, b, b - a))
        print('  %-7s %-9.4f | %s' % (s, v['value'], '  '.join(parts)))
        ct = [x for k, x in (tf or {}).items() if not k.startswith('_')]
        cv = [x for k, x in (vf or {}).items() if not k.startswith('_')]
        if ct and cv:
            tm, vm = sum(ct) / len(ct), sum(cv) / len(cv)
            fzc = [x for k, x in ((fz or {}).get('fields') or {}).items()
                   if not k.startswith('_')]
            fzm = (sum(fzc) / len(fzc)) if fzc else None
            # ABSOLUTE LEVELS BESIDE THE GAP: a ratio alone cannot distinguish a gap that
            # widened because TRAINING improved from one that widened because VALIDATION
            # deteriorated, and those imply different remedies.
            print('           content-only  train %.4f  val %.4f  gap %+.4f%s'
                  % (tm, vm, vm - tm,
                     ('   (frozen val %.4f, val moved %+.4f from frozen)' % (fzm, vm - fzm))
                     if fzm is not None else ''))
        if v['rows_scored'] is not None:
            print('           %s' % ('denominator: %s rows, %s prompts, %s papers'
                                     % (v['rows_scored'], v['prompts'], v['papers'])))
    print('  LIMITS: training values are SINGLE-BATCH (direction over many points is')
    print('  interpretable, a step-to-step delta is not). Steps are DERIVED from epoch.')
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', action='append', required=True,
                    metavar='DIR:LABEL:STEPS_PER_EPOCH',
                    help='repeatable. STEPS_PER_EPOCH is required because the history carries '
                         'epoch rather than step, and guessing it mislabels every row.')
    a = ap.parse_args()
    print('PER-COMPONENT TRAIN/VALIDATION TABLE -- the GAP is the primary readout')
    print()
    for spec in a.run:
        parts = spec.split(':')
        if len(parts) != 3:
            raise SystemExit('REFUSING: --run wants DIR:LABEL:STEPS_PER_EPOCH, got %r' % spec)
        table(parts[0], parts[1], int(parts[2]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
