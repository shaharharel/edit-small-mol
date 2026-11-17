#!/usr/bin/env python3
"""How much does R vary across samples of the same prompt, and is that variance calibrated?

    python r_variance.py --samples <generations_samples.jsonl>

WHY VARIANCE IS A PROPERTY TO MEASURE, NOT A DEFECT TO MINIMISE. R is a sampler, not a function.
12,392 training rows sit on 3,494 distinct prompts and 2,489 of those prompts carry more than one
gold sentence, so the target is a distribution and a model that collapsed to one answer per prompt
would be wrong about the data. The question is therefore not "how little does R vary" but "does R
vary like the chemists vary".

THE HUMAN REFERENCE. The same question was measured on people: 1,501 tranche-2 tasks were labelled
twice, independently, by different labellers in different files. Those rereads gave

  residue sets identical     0.761
  residue sets share >=1     0.933
  reasoning word Jaccard     0.319 median, and no two labels were byte-identical

That is the yardstick. R matching it means R's spread is the spread the task actually has; R far
below it means mode collapse; R far above it means R is unstable where people are not.

WHAT IS COMPUTED. Per prompt, over the k samples: the mean pairwise residue-set Jaccard and the
identical/any-shared rates (comparable to the two human numbers above), the mean pairwise word
Jaccard of the sentence text, how many distinct residue sets and distinct sentences the k samples
produce, and the grounded rate. Pairwise rather than against-the-gold on purpose: this measures R's
own dispersion, independently of whether any sample is right.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
import statistics

WORD = re.compile(r"[a-z0-9]+")


def jac(a, b):
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', required=True)
    ap.add_argument('--show', type=int, default=0, help='print this many prompts in full')
    a = ap.parse_args()

    byp = collections.defaultdict(list)
    for line in open(a.samples):
        r = json.loads(line)
        byp[r['pair']].append(r)

    res_j, txt_j, ident, anysh = [], [], [], []
    n_res_sets, n_sentences, grounded, n_named = [], [], [], []
    per_prompt = {}
    for pair, rs in byp.items():
        sets = [frozenset(x.get('named_residues') or []) for x in rs]
        txts = [frozenset(WORD.findall((x.get('gen_sentence') or '').lower())) for x in rs]
        pairs = list(itertools.combinations(range(len(rs)), 2))
        rj = [jac(sets[i], sets[j]) for i, j in pairs]
        tj = [jac(txts[i], txts[j]) for i, j in pairs]
        res_j.append(statistics.mean(rj))
        txt_j.append(statistics.mean(tj))
        # The two human-comparable rates, computed over the same pairwise combinations.
        ident.append(statistics.mean([1.0 if sets[i] == sets[j] else 0.0 for i, j in pairs]))
        anysh.append(statistics.mean([1.0 if (sets[i] & sets[j]) else 0.0 for i, j in pairs]))
        n_res_sets.append(len(set(sets)))
        n_sentences.append(len({(x.get('gen_sentence') or '').strip() for x in rs}))
        grounded.extend([x.get('groundedness') for x in rs if x.get('groundedness') is not None])
        n_named.extend([len(x.get('named_residues') or []) for x in rs])
        per_prompt[pair] = (statistics.mean(rj), statistics.mean(tj), len(set(sets)))

    k = statistics.mode([len(v) for v in byp.values()])
    print('prompts %d | samples per prompt %d' % (len(byp), k))
    print()
    print('R SAMPLING SPREAD (pairwise, within prompt)            R          chemists reread')
    print('  residue sets identical                           %6.3f          0.761' % statistics.mean(ident))
    print('  residue sets share at least one                  %6.3f          0.933' % statistics.mean(anysh))
    print('  sentence word Jaccard (median of per-prompt mean) %6.3f          0.319' % statistics.median(txt_j))
    print()
    print('  residue-set Jaccard, mean %.3f  median %.3f' % (statistics.mean(res_j), statistics.median(res_j)))
    print('  distinct residue sets per prompt: mean %.2f of %d  (%s)'
          % (statistics.mean(n_res_sets), k, dict(sorted(collections.Counter(n_res_sets).items()))))
    print('  distinct sentences per prompt:    mean %.2f of %d  (%s)'
          % (statistics.mean(n_sentences), k, dict(sorted(collections.Counter(n_sentences).items()))))
    print('  grounded rate over all %d samples: %.3f' % (len(grounded), statistics.mean(grounded)))
    print('  residues named per sentence: mean %.2f' % statistics.mean(n_named))

    collapsed = sum(1 for v in n_sentences if v == 1)
    print()
    print('  prompts where all %d samples are the SAME sentence: %d (%.1f%%)'
          % (k, collapsed, 100.0 * collapsed / len(byp)))
    print('  prompts where all %d samples share one residue set: %d (%.1f%%)'
          % (k, sum(1 for v in n_res_sets if v == 1), 100.0 * sum(1 for v in n_res_sets if v == 1) / len(byp)))

    # The read follows the measurement rather than a prior about which way it would go.
    HU_IDENT, HU_ANY = 0.761, 0.933
    mi, ma, g = statistics.mean(ident), statistics.mean(anysh), statistics.mean(grounded)
    print()
    print('READ (R is a sampler by design, so the target is the chemists\' column, not zero spread)')
    if mi > HU_IDENT + 0.1:
        print('  MODE COLLAPSE. R agrees with itself far more than two chemists agree with each')
        print('  other, so it is not reproducing the spread the task has, and it cannot supply the')
        print('  diverse rationales M is meant to choose among.')
    elif mi < HU_IDENT - 0.1:
        print('  OVER-DISPERSED. R agrees with itself on the exact residue set %.3f of the time'
              % mi)
        print('  against %.3f for two chemists on the same task, and shares even one residue %.3f'
              % (HU_IDENT, ma))
        print('  against %.3f. With a grounded rate of %.3f the samples are not inventing'
              % (HU_ANY, g))
        print('  residues -- they are each picking DIFFERENT real rows. So the variance is not in')
        print('  the wording, it is in WHICH CONTACT the intent is about, and R has no stable view')
        print('  of which one matters.')
        print('  Consequence to check in the pipeline arm: if recovery@8 is respectable while')
        print('  recovery@1 is poor, R is buying lottery tickets rather than reasoning, and a')
        print('  pocket-computed reward on R (C.3) is the targeted fix.')
    else:
        print('  CALIBRATED. R\'s spread matches the human rereads, which is the intended shape.')

    if a.show:
        print()
        worst = sorted(per_prompt.items(), key=lambda kv: kv[1][0])[:a.show]
        for pair, (rj, tj, ns) in worst:
            print('--- %s  residue-J %.2f  text-J %.2f  %d distinct residue sets' % (pair, rj, tj, ns))
            for x in byp[pair]:
                print('    [%d] %s' % (x.get('sample_index', -1), (x.get('gen_sentence') or '')[:150]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
