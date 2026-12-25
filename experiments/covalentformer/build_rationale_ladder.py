#!/usr/bin/env python
"""Build M-shaped prompt files for a LADDER of rationale sources, to price rationale quality.

THE QUESTION. M given the chemist's rationale recovers a real series member 32.8% of the time and
the exact labelled compound 14.3%, against the joint model's 19.0% / 1.6% writing its own. That is
a big number, and before building an architecture on it we need to know WHAT about the rationale
earns it. Three hypotheses, all testable with generation alone because M's weights are fixed:

  (a) the rationale carries the chemist's INTENT     -> only a correct rationale helps
  (b) the rationale just makes the prompt LONGER     -> any fluent text helps
  (c) the rationale leaks the ANSWER                 -> a mismatched rationale still helps

The ladder separates them. Every rung is the same M adapter on the same 1,176 held-out prompts,
differing only in which sentence is pasted before `SMILES:`.

  oracle      the paper's own rationale for that row          (hypothesis ceiling; measured 32.8%)
  pipeline    v6R's generated rationale for that row          (the FULL R->M stream number)
  joint_self  v6cap3's own rationale for that row             (does a self-written reason help a
                                                               SEPARATE molecule head, or only the
                                                               network that wrote it?)
  v53         v5.3's rationale for that row                   (fluent, 100% judged "design", but
                                                               24.2% of its structural claims are
                                                               contradicted by the contact table --
                                                               so this separates FLUENCY from TRUTH)
  shuffled    ANOTHER prompt's chemist rationale              (THE CRITICAL NULL. If this scores
                                                               like oracle, the gain is length, not
                                                               intent, and the whole R->M premise
                                                               collapses. The 2026-11 run scored
                                                               0.000 here on 262 rows; it needs
                                                               re-measuring on v6 at 1,176.)
  none        no rationale at all                             (M's own floor)

`shuffled` is offset by a fixed stride rather than a random permutation so the pairing is
reproducible, and it is offset within the SAME file so every rationale used is a real one -- a
nonsense string would test something else.

    python experiments/covalentformer/build_rationale_ladder.py \
        --eval data/v6_eval/v6_heldout_eval.jsonl \
        --gens pipeline=data/v6_results/gens_v6R.jsonl \
        --gens joint_self=data/v6_results/gens_v6cap3.jsonl \
        --gens v53=data/v6_results/gens_v53ctrl_heldout.jsonl \
        --out-dir data/v6_eval/ladder
"""
from __future__ import annotations

import argparse
import json
import os

MARK = '\nSMILES:'


def reason_of(row):
    return (row.get('completion') or '').split('SMILES:')[0].strip()


def write(path, ev, sentences):
    """One M-shaped prompt per eval row. A row whose sentence is empty is DROPPED, not blanked:
    an empty rationale is the `none` rung, and silently mixing it into another rung would make two
    rungs differ by more than the sentence."""
    n = 0
    with open(path, 'w') as fh:
        for i, r in enumerate(ev):
            s = (sentences[i] or '').strip()
            if not s:
                continue
            d = dict(r)
            d['prompt'] = r['prompt'].rstrip() + '\n\n' + s + MARK
            d['ladder_sentence'] = s
            fh.write(json.dumps(d) + '\n')
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', required=True)
    ap.add_argument('--gens', action='append', default=[], metavar='NAME=PATH')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--shuffle-stride', type=int, default=457,
                    help='coprime-ish offset for the mismatched-rationale control; fixed so the '
                         'pairing is reproducible across runs')
    a = ap.parse_args()

    ev = [json.loads(l) for l in open(a.eval)]
    os.makedirs(a.out_dir, exist_ok=True)
    N = len(ev)
    print('eval rows: %d' % N)

    refs = [(r.get('ref_reason') or '').strip() for r in ev]
    rungs = {'oracle': refs}

    for spec in a.gens:
        name, path = spec.split('=', 1)
        rows = [json.loads(l) for l in open(path)]
        if len(rows) != N:
            print('  WARNING %s has %d rows against %d eval rows -- aligning by index'
                  % (name, len(rows), N))
        rungs[name] = [reason_of(rows[i]) if i < len(rows) else '' for i in range(N)]

    # the critical null: row i gets row (i+stride)'s chemist rationale
    rungs['shuffled'] = [refs[(i + a.shuffle_stride) % N] for i in range(N)]

    for name, sents in rungs.items():
        p = os.path.join(a.out_dir, 'ladder_%s.jsonl' % name)
        n = write(p, ev, sents)
        words = [len(s.split()) for s in sents if s.strip()]
        print('  %-11s %5d prompts | mean %.1f words' % (name, n, sum(words) / max(1, len(words))))

    # the `none` rung: prompt unchanged except the marker, so M is asked for a molecule with no reason
    p = os.path.join(a.out_dir, 'ladder_none.jsonl')
    with open(p, 'w') as fh:
        for r in ev:
            d = dict(r)
            d['prompt'] = r['prompt'].rstrip() + MARK
            d['ladder_sentence'] = ''
            fh.write(json.dumps(d) + '\n')
    print('  %-11s %5d prompts | no rationale' % ('none', len(ev)))

    # guard: oracle and shuffled must differ on nearly every row, or the stride landed on duplicates
    same = sum(1 for i in range(N) if refs[i] and refs[i] == rungs['shuffled'][i])
    print('\nshuffled rows that accidentally equal their own rationale: %d (%.1f%%)'
          % (same, 100 * same / N))
    assert same < 0.05 * N, 'stride collided too often -- pick another'
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
