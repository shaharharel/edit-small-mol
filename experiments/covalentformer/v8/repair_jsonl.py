#!/usr/bin/env python3
"""Drop lines a killed writer left half-written, and report what was lost.

A preemption can stop a generation mid-line. `gen_from_prompts --resume` keys on prompt text and
appends, so the next run writes a fresh record straight after the truncated fragment, producing one
line that is two half-records spliced together. json.loads dies on it and the whole scoring run
fails -- after hours of generation that is the expensive way to find out.

This keeps every line that parses, drops the rest, and prints the count so the loss is visible
rather than silent. It also reports prompts left with FEWER samples than the budget: those rows are
still scorable but at a smaller best-of-N, so a run that lost many of them must be read as a
mixed-budget result, not as the budget it was launched with.
"""
import argparse, collections, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path', required=True)
    ap.add_argument('--out', default=None, help='default: rewrite in place via a .tmp file')
    ap.add_argument('--expect', type=int, default=0, help='samples per prompt, to report shortfalls')
    a = ap.parse_args()

    good, bad = [], 0
    with open(a.path) as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                json.loads(line)
            except Exception:
                bad += 1
                continue
            good.append(line)
    out = a.out or a.path
    tmp = out + '.tmp'
    with open(tmp, 'w') as fh:
        fh.writelines(good)
    os.replace(tmp, out)
    print('kept %d lines, dropped %d malformed -> %s' % (len(good), bad, out))

    if a.expect:
        c = collections.Counter(json.loads(l)['pair'] for l in good)
        short = {k: v for k, v in c.items() if v < a.expect}
        print('prompts %d | with full %d samples: %d | short: %d'
              % (len(c), a.expect, len(c) - len(short), len(short)))
        if short:
            print('   shortfall sizes:', dict(collections.Counter(short.values())))


if __name__ == '__main__':
    main()
