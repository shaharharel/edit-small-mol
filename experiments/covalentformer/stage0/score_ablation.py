#!/usr/bin/env python
"""THE CovRXN ABLATION TABLE: does real conditioning beat DERANGED conditioning?

WHAT IS BEING COMPARED, and why the control changed. The first control was `--no-rxn --no-pocket`,
and it was WORTHLESS: its held-out loss sat at 1.7753 to four decimals for all 8 epochs, its
train_lg never descended (1.8184 -> 1.8172), and 1.7753 is bit-identical to the full arm's own
`gateoff` column -- i.e. it was a frozen forward pass, not a trained arm. A control that cannot
learn cannot bound anything. `--shuffle-train` replaces it: the model trains NORMALLY, with the
same capacity and the same optimisation, on conditioning vectors that have been DERANGED. If the
reaction and pocket channels carry information, the real arm must beat it.

THE SELECTION RULE IS FIXED HERE, IN CODE, AND IT WAS CHOSEN BEFORE THE THIRD SEED LANDED.
  PRIMARY   = fixed epoch 0
  SECONDARY = each arm's own argmin, reported but NOT headlined
This is not a stylistic choice. In the first two seeds the two arms take their minima at DIFFERENT
epochs (full at ep0, shuffle at ep1), so an argmin-vs-argmin contrast silently rewards whichever
arm happens to have a later minimum -- and it flips the sign of the result: argmin gives +0.0174
(shuffle wins 2/2), fixed ep0 gives -0.0036 (sign-unstable, a null). #164 is the precedent: an
argmin-only comparison was filed as significant and the rule was never named. It is named now.

WHAT THE SIGN MEANS. delta = full - shuffle, on a LOSS, so:
  delta < 0  the real conditioning arm is BETTER  (the architecture bought something)
  delta > 0  the DERANGED arm is better           (the channels are noise or worse)

WHY NO POOLING AND NO MEAN-AS-HEADLINE. n=3 seeds. The mean of three numbers whose signs disagree
is not an effect size, it is an average of a coin flip, so the SIGN COUNT is printed first and the
mean second. The device noise floor is ~0.002 (#168) and is printed alongside so that any delta
smaller than it is visibly inside the noise rather than merely small.
"""
from __future__ import annotations
import os, sys, json, argparse

NOISE_FLOOR = 0.002          # measured, #168: same seed + same code diverges by this much


def load(d, arm, seed):
    p = os.path.join(d, 'ABL_%s_s%s_history.json' % (arm, seed))
    if not os.path.exists(p):
        return None
    h = json.load(open(p))
    hist = h.get('history')
    if not hist:
        # A checkpoint whose history is empty is a run that was KILLED, not a run that finished.
        # Silently treating it as missing would hide a truncated arm; say so.
        print('  WARNING: %s has no history -- truncated run, NOT a result' % p)
        return None
    return hist


def pick(hist, rule):
    if rule == 'ep0':
        return hist[0]
    return min(hist, key=lambda e: e['true'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='ckpt_abl')
    ap.add_argument('--arms', default='full,shuf')
    ap.add_argument('--seeds', default='20260921,101,303')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    arms = a.arms.split(',')
    seeds = a.seeds.split(',')
    if len(arms) != 2:
        sys.exit('this table is a PAIRED two-arm contrast; got %d arms' % len(arms))
    A, B = arms

    rows = {}
    print('per-seed values (held-out `true`, lower is better)\n')
    print('%-6s %-10s %8s %8s %8s %9s' % ('arm', 'seed', 'ep0', 'argmin', 'at_ep', 'gate_end'))
    print('-' * 56)
    for arm in arms:
        for s in seeds:
            h = load(a.dir, arm, s)
            if h is None:
                print('%-6s %-10s %s' % (arm, s, '   MISSING / TRUNCATED'))
                continue
            e0, am = pick(h, 'ep0'), pick(h, 'argmin')
            rows[(arm, s)] = {'ep0': e0['true'], 'argmin': am['true'], 'at': am['epoch'],
                              'gate': h[-1]['gate']}
            print('%-6s %-10s %8.4f %8.4f %8d %+9.4f'
                  % (arm, s, e0['true'], am['true'], am['epoch'], h[-1]['gate']))

    out = {'arms': arms, 'seeds': seeds, 'noise_floor': NOISE_FLOOR, 'rules': {}}
    for rule, label in (('ep0', 'PRIMARY (pre-registered)'), ('argmin', 'SECONDARY (reported only)')):
        ds, cells = [], []
        for s in seeds:
            if (A, s) in rows and (B, s) in rows:
                d = rows[(A, s)][rule] - rows[(B, s)][rule]
                ds.append(d)
                cells.append({'seed': s, A: rows[(A, s)][rule], B: rows[(B, s)][rule], 'delta': d})
        print('\n%s -- rule=%s   delta = %s - %s   (negative => REAL conditioning wins)'
              % (label, rule, A, B))
        if not ds:
            print('  no complete pairs yet'); out['rules'][rule] = None; continue
        for c in cells:
            flag = 'inside noise' if abs(c['delta']) < NOISE_FLOOR else ''
            print('  s%-10s %s %.4f   %s %.4f   delta %+.4f  %s'
                  % (c['seed'], A, c[A], B, c[B], c['delta'], flag))
        npos = sum(1 for d in ds if d > 0)
        # SIGN COUNT FIRST. With n=3 and disagreeing signs the mean is not an effect size.
        print('  SIGN: %d/%d favour %s (deranged)   mean %+.4f   floor %.4f'
              % (npos, len(ds), B, sum(ds) / len(ds), NOISE_FLOOR))
        if npos not in (0, len(ds)):
            print('  VERDICT: SIGN-UNSTABLE across seeds -> this is a NULL, not an effect. '
                  'Do not quote the mean as a result.')
        elif max(abs(d) for d in ds) < NOISE_FLOOR:
            print('  VERDICT: consistent in sign but every cell is INSIDE the device noise floor.')
        else:
            print('  VERDICT: consistent in sign at n=%d, largest cell %.4f (%.1fx floor).'
                  % (len(ds), max(abs(d) for d in ds), max(abs(d) for d in ds) / NOISE_FLOOR))
        out['rules'][rule] = {'cells': cells, 'n_pos': npos, 'mean': sum(ds) / len(ds)}

    # The gate sign is a third, independent read on whether the channel means anything. A channel
    # whose learned gate does not even agree in SIGN across seeds is not encoding a stable
    # direction, whatever the loss says.
    gs = [rows[(A, s)]['gate'] for s in seeds if (A, s) in rows]
    if len(gs) >= 2:
        print('\ngate (end of training) on the %s arm: %s' % (A, ', '.join('%+.4f' % g for g in gs)))
        if min(gs) < 0 < max(gs):
            print('  the learned gate DISAGREES IN SIGN across seeds -- the channel is not '
                  'encoding a reproducible direction.')
    out['gate_' + A] = gs

    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
