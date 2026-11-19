#!/usr/bin/env python
"""Print the checkpoint directory with the lowest eval_loss, and prove it still exists.

WHY THIS IS NOT THE TRAINER'S JOB HERE. `--save-total-limit` makes train_sft.py set
`save_only_model=True` and `load_best_model_at_end=False`, because reloading a best checkpoint the
retention policy may already have deleted is a crash. The consequence is that `<out>/adapter` holds
the LAST state -- at early stopping that is `patience` evaluations PAST the best one, which for
patience 10 and 50-step evals is 4,000 training samples of pure overfitting. M1 and M2 were scored
on their best checkpoints only because it was pinned by hand afterwards; nothing in the chain did
it, and nothing would have said so if it had not been.

AND THE RETENTION POLICY CAN EAT IT. Keeping 4 checkpoints keeps the last 200 steps. The best sits
up to 500 steps back. So the chain must ask for at least patience+1 checkpoints, and this script
FAILS LOUDLY rather than silently falling back to the last one if the best is gone -- scoring the
wrong checkpoint is the kind of error that looks like a result.

    python pick_best_checkpoint.py --run sft_runs/M3_w4_v15        # -> prints the path
"""
from __future__ import annotations

import argparse
import json
import os
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='the training out dir')
    ap.add_argument('--log', default='', help='train log; default <run>.train.log')
    a = ap.parse_args()

    run = os.path.expanduser(a.run)
    log = a.log or run + '.train.log'
    if not os.path.exists(log):
        raise SystemExit('no train log at %s' % log)

    # The step is the progress-bar count that PRECEDES the metrics dict on the same carriage-return
    # line; eval_loss is printed by the trainer's own logger and carries no step of its own.
    best, cur = None, None
    for line in open(log, errors='replace').read().replace('\r', '\n').split('\n'):
        m = re.search(r'\|\s*(\d+)/\d+\s*\[', line)
        if m:
            cur = int(m.group(1))
        m = re.search(r"'eval_loss':\s*'?([0-9.]+)", line)
        if m and cur is not None:
            v = float(m.group(1))
            if best is None or v < best[1]:
                best = (cur, v)
    if best is None:
        raise SystemExit('no eval_loss found in %s' % log)

    step, loss = best
    d = os.path.join(run, 'checkpoint-%d' % step)
    if not os.path.isdir(d):
        have = sorted(int(x.split('-')[1]) for x in os.listdir(run)
                      if x.startswith('checkpoint-'))
        raise SystemExit('REFUSING: best eval_loss %.4f is checkpoint-%d and it is GONE. Kept: %s. '
                         'Raise --save-total-limit above the patience and rerun; scoring the last '
                         'checkpoint instead would report a model nobody chose.'
                         % (loss, step, have))
    json.dump({'best_step': step, 'best_eval_loss': loss, 'checkpoint': d},
              open(os.path.join(run, 'best_checkpoint.json'), 'w'), indent=1)
    print(d)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
