#!/usr/bin/env python3
"""Reclaim checkpoint disk without destroying the ability to select a checkpoint.

THE SHAPE OF THE WASTE. A checkpoint here is 800 MB: a 263 MB LoRA adapter and 526 MB of Adam
state (first and second moments, two floats per trainable parameter). The adapter is what
generation scoring and inference need. The optimizer state is needed by exactly ONE checkpoint --
the newest -- because that is what `--resume auto` reads when a preemptible instance comes back.
On every older checkpoint it is dead weight, and it is two thirds of the bill.

So the default pass (`--stale-optimizer`) deletes optimizer.pt, scheduler.pt and rng_state.pth
from every checkpoint EXCEPT the newest, and keeps all adapters. An 8-checkpoint arm goes from
6.3 GB to 2.2 GB and nothing that can be scored is lost.

WHY NOT JUST KEEP THE BEST ONE. Because "best" means best eval loss, and on this project eval loss
has repeatedly anti-selected: within one v6 R arm the loss-best checkpoint scored +0.003 on the
objective and a later, worse-loss checkpoint +0.020, and one documented arm had its LOWEST-loss
checkpoint be the worst it produced (45% of claims correct against 77%). The v8 joint arm's loss
is additionally known to be a rationale metric -- its molecule tokens cost 0.083 nats/token and
barely move -- so a loss-ranked prune discards precisely the checkpoints worth generating from.
`--keep best,final` therefore exists but is NOT the default, and is meant for AFTER an arm has
been scored by generation, with `--keep-steps` naming the generation winner as well.

SAFETY. Dry run unless --apply. The default pass is safe to run against a LIVE training run
precisely because it never touches the newest checkpoint, and the newest is the only one a
trainer writes -- older directories are closed and immutable once written. It never deletes an
adapter unless explicitly asked with --drop-adapters, and never removes a directory whose
adapter_model.safetensors is missing or suspiciously small: a truncated checkpoint is a bug to
look at, not a thing to tidy away. --drop-adapters IS unsafe on a live run, since the step the
trainer is about to save could be the one you meant to keep; run it after an arm has stopped.

Usage:
  python prune_checkpoints.py /mnt/covfout/v8_runs/v8all                       # report only
  python prune_checkpoints.py /mnt/covfout/v8_runs/v8all --stale-optimizer --apply
  python prune_checkpoints.py /mnt/covfout/v8_runs/v8all --keep best,final --drop-adapters --apply
"""
import argparse
import glob
import json
import os
import shutil

TRANSIENT = ('optimizer.pt', 'scheduler.pt', 'rng_state.pth')
MIN_ADAPTER_BYTES = 1 << 20          # 1 MiB; a real LoRA r=16 adapter here is ~263 MB


def steps(d):
    try:
        return int(os.path.basename(d).rsplit('-', 1)[1])
    except (IndexError, ValueError):
        return -1


def human(n):
    for u in ('B', 'K', 'M', 'G', 'T'):
        if n < 1024:
            return '%.1f%s' % (n, u)
        n /= 1024.0
    return '%.1fP' % n


def dir_bytes(d):
    t = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                t += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return t


def best_step(run):
    """Lowest eval_loss across every checkpoint's trainer_state, and the last step seen."""
    best, last = None, None
    for d in sorted(glob.glob(os.path.join(run, 'checkpoint-*')), key=steps):
        p = os.path.join(d, 'trainer_state.json')
        if not os.path.exists(p):
            continue
        try:
            s = json.load(open(p))
        except (ValueError, OSError):
            continue
        for h in s.get('log_history', []):
            if 'eval_loss' in h:
                if best is None or h['eval_loss'] < best[1]:
                    best = (h['step'], h['eval_loss'])
                last = h['step']
    return best, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='run directories holding checkpoint-*')
    ap.add_argument('--stale-optimizer', action='store_true',
                    help='drop optimizer/scheduler/rng state from every checkpoint but the '
                         'newest. Keeps all adapters. This is the safe default pass.')
    ap.add_argument('--keep', default='',
                    help='comma list of best,final -- which checkpoints survive as directories. '
                         'Only meaningful with --drop-adapters. Use AFTER generation scoring.')
    ap.add_argument('--keep-steps', default='',
                    help='comma list of extra step numbers to keep, e.g. the generation winner')
    ap.add_argument('--drop-adapters', action='store_true',
                    help='actually delete non-kept checkpoint DIRECTORIES, adapters included. '
                         'Irreversible: the adapter is the only copy of that training state.')
    ap.add_argument('--apply', action='store_true', help='without this, only report')
    a = ap.parse_args()

    for run in a.runs:
        cks = sorted(glob.glob(os.path.join(run, 'checkpoint-*')), key=steps)
        if not cks:
            print('%s: no checkpoints' % run)
            continue
        newest = cks[-1]
        best, last = best_step(run)
        keep = set()
        want = {x.strip() for x in a.keep.split(',') if x.strip()}
        if 'best' in want and best:
            keep.add(best[0])
        if 'final' in want:
            keep.add(steps(newest))
        for x in a.keep_steps.split(','):
            if x.strip().isdigit():
                keep.add(int(x.strip()))

        print('\n=== %s' % run)
        print('    %d checkpoints, %s on disk | best eval %.4f at step %s | newest step %d'
              % (len(cks), human(dir_bytes(run)),
                 best[1] if best else float('nan'), best[0] if best else '?', steps(newest)))
        if want and not a.drop_adapters:
            print('    --keep given without --drop-adapters: directories are NOT removed, only '
                  'stale optimizer state is considered')

        freed = 0
        for d in cks:
            st = steps(d)
            ad = os.path.join(d, 'adapter_model.safetensors')
            ok_adapter = os.path.exists(ad) and os.path.getsize(ad) >= MIN_ADAPTER_BYTES
            if not ok_adapter:
                print('    SKIP %s: adapter missing or %s -- look at this rather than delete it'
                      % (os.path.basename(d), human(os.path.getsize(ad)) if os.path.exists(ad)
                         else 'absent'))
                continue

            if a.drop_adapters and want and st not in keep:
                sz = dir_bytes(d)
                print('    %s DIR  %s (%s)' % ('rm' if a.apply else 'would rm',
                                               os.path.basename(d), human(sz)))
                if a.apply:
                    shutil.rmtree(d)
                freed += sz
                continue

            if a.stale_optimizer and d != newest:
                for f in TRANSIENT:
                    p = os.path.join(d, f)
                    if os.path.exists(p):
                        sz = os.path.getsize(p)
                        print('    %s %s/%s (%s)' % ('rm' if a.apply else 'would rm',
                                                     os.path.basename(d), f, human(sz)))
                        if a.apply:
                            os.remove(p)
                        freed += sz
        print('    %s %s' % ('freed' if a.apply else 'would free', human(freed)))
        if not a.apply:
            print('    (dry run -- add --apply)')
        if d == newest and a.stale_optimizer:
            print('    kept optimizer state on %s so --resume auto still works'
                  % os.path.basename(newest))


if __name__ == '__main__':
    main()
