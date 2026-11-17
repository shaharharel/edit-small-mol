#!/usr/bin/env python3
"""The pocket ablation at cohort scale: many held-out (molecule, target) inputs, not one.

WHY THIS EXISTS ALONGSIDE build_pocket_swap_variants.py. That script ablates ONE input (mol1) at
128 samples per arm. Reviewed against the published protocol (Gao et al., Rethinking Specificity
in SBDD, ICML 2024; SelectBench 2026) that design has two defects, both fatal to a claim:

  1. n = 1 target. The unit of analysis in every published pocket ablation is the POCKET, with
     samples aggregated per pocket and then compared across pockets. 128 samples on one molecule
     buy a tight interval around a single pocket and zero generalisation. Fixed here: 64 inputs,
     8 samples each, paired across inputs.
  2. Citation fidelity alone measures PARROTING, not use. A model that copies residue tokens out
     of its prompt scores perfectly while proposing the identical molecule in every arm. Fixed in
     score_pocket_swap_cohort.py, which leads with output divergence between arms and with
     reference-analogue recovery per arm; the citation probe is kept as necessary-not-sufficient.

The inputs are the 262 held-out VAL rows of sft_pocket.jsonl: real crystal contact tables, and
each one carries the reference analogue the chemists actually made, which is what makes a per-arm
recovery rate possible at all.

THE DECOY IS A REAL POCKET FROM ANOTHER PROTEIN IN THE SAME COHORT, which is what Gao et al. do
("for each i sample k != i"), rather than the single hand-picked decoy of the mol1 script. Two
decoy strengths, because SelectBench's central finding is that selectivity decays with pocket
similarity and a far decoy alone proves little:

    swap_far    decoy pocket with the LOWEST residue-set Jaccard to the true one
    swap_near   decoy pocket with the HIGHEST Jaccard -- the same-family distractor, the hard case

Plus the two arms that separate pocket COMPOSITION from pocket GEOMETRY, which nothing published
does and which is what licenses a mechanism claim rather than a correlation:

    shuffle_residue   identities permuted across rows, multiset preserved
    shuffle_dist      identities kept, distance column permuted
    strip_pocket      table removed (reported, never the primary comparison: it changes prompt
                      length, so a gain against it is confounded with "longer prompt helps")

FORMATTING IS HELD CONSTANT AND THE SCRIPT PROVES IT. Every arm is derived from the same
canonicalised rows, so row count, column widths and atom-name distribution are identical by
construction; the per-arm character length is printed so the claim is checkable rather than
asserted.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random

from build_pocket_swap_variants import (ROW_RE, is_covalent, residue_of, rewrite, split_prompt,
                                        _merge)

HERE = os.path.dirname(os.path.abspath(__file__))


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 0.0


def arms_for(row, decoy_far, decoy_near, rnd):
    """All arms for one input row. Returns {arm: rows} or None if the prompt has no table."""
    try:
        head, hdr, rows, tail = split_prompt(row['prompt'])
    except AssertionError:
        return None
    cov = [r for r in rows if is_covalent(r)]
    non = [r for r in rows if not is_covalent(r)]
    if not non:
        return None
    # canonicalise atom names once, so no arm can be identified by them
    non = [rewrite(r, new_res=residue_of(r)) if residue_of(r) else r for r in non]
    out = {'true': _merge(rows, cov, non)}
    # THE NOISE FLOOR, and the ablation is uninterpretable without it. Sampling at temperature
    # 0.9 means two independent draws from the SAME prompt already disagree, so a drop in
    # molecular overlap under a scrambled pocket proves nothing until it is compared against the
    # drop between two true-pocket draws. The mol1 pilot made this concrete: overlap with the
    # true arm fell to 0.09-0.11 in every ablated arm, which looks decisive until you ask what
    # true-vs-true would have given. `true_b` is a byte-identical prompt under a different pair
    # id, so it draws independent samples and measures exactly that.
    out['true_b'] = _merge(rows, cov, non)

    def graft(pool):
        pool = list(pool)
        if not pool:
            return None
        mapping, new = {}, []
        for r in non:
            res = residue_of(r)
            if res is None:
                new.append(r)
                continue
            if res not in mapping:
                mapping[res] = pool[len(mapping) % len(pool)]
            new.append(rewrite(r, new_res=mapping[res]))
        return _merge(rows, cov, new)

    g = graft(decoy_far)
    if g:
        out['swap_all'] = g

    # GRADED CORRUPTION, which replaces the "near decoy" arm the first version had. The intent of
    # that arm was SelectBench's hard case -- a pocket similar to the true one -- but the cohort
    # has almost no close homologs: the highest residue-set Jaccard available to any input was
    # 0.389 and the median 0.040, so "near" was not near and the arm proved nothing a far decoy
    # did not. Replacing a fraction of the residues with the decoy's gives a real dose-response
    # axis (0% / 25% / 50% / 100%) under our own control, and a monotone trend across it is much
    # harder to explain away than a single binary swap.
    for frac in (0.25, 0.5):
        rows_c, mapping = [], {}
        swapped = set()
        cand = [residue_of(r) for r in non if residue_of(r)]
        uniq = sorted(set(cand))
        k = max(1, int(round(frac * len(uniq))))
        chosen_res = set(rnd.sample(uniq, min(k, len(uniq))))
        pool = list(decoy_far)
        for r in non:
            res = residue_of(r)
            if res is None or res not in chosen_res:
                rows_c.append(r)
                continue
            if res not in mapping:
                mapping[res] = pool[len(mapping) % len(pool)]
            swapped.add(res)
            rows_c.append(rewrite(r, new_res=mapping[res]))
        out['corrupt_%d' % int(frac * 100)] = _merge(rows, cov, rows_c)

    present = [residue_of(r) for r in non if residue_of(r)]
    perm = list(present)
    rnd.shuffle(perm)
    it, new = iter(perm), []
    for r in non:
        new.append(rewrite(r, new_res=next(it)) if residue_of(r) else r)
    out['shuffle_residue'] = _merge(rows, cov, new)

    dists = [ROW_RE.match(r).group('dist') for r in non if ROW_RE.match(r)]
    rnd.shuffle(dists)
    it, new = iter(dists), []
    for r in non:
        new.append(rewrite(r, new_dist=next(it)) if ROW_RE.match(r) else r)
    out['shuffle_dist'] = _merge(rows, cov, new)

    out['strip_pocket'] = list(cov) if cov else []
    return head, hdr, tail, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(
        HERE, 'sft_out_g3g4_intent_int_ext/sft_pocket.jsonl'))
    ap.add_argument('--n-inputs', type=int, default=64)
    ap.add_argument('--out', default=os.path.join(HERE, 'pocket_swap_cohort.jsonl'))
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    val = []
    for line in open(a.data):
        d = json.loads(line)
        if (d.get('split') == 'val' and d.get('table_residues')
                and 'MEASURED POCKET CONTACTS' in d.get('prompt', '')):
            val.append(d)
    print('%d held-out val rows with a real contact table' % len(val))

    # one input per TARGET, so the cohort is not 20 rows of the same pocket: the unit of analysis
    # is the pocket, and repeated pockets would inflate the effective sample size
    by_t = {}
    for d in val:
        by_t.setdefault(d['target'], []).append(d)
    rnd = random.Random(a.seed)
    targets = sorted(by_t)
    rnd.shuffle(targets)
    chosen = [by_t[t][0] for t in targets[:a.n_inputs]]
    print('%d distinct targets available, using %d' % (len(by_t), len(chosen)))

    # decoy assignment: for each input, the other input whose pocket shares the FEWEST residues
    # (far) and the MOST (near). Both are real pockets of other proteins in this same cohort.
    n = 0
    lens = collections.defaultdict(list)
    with open(a.out, 'w') as f:
        for i, row in enumerate(chosen):
            mine = row['table_residues']
            others = [(jaccard(mine, o['table_residues']), k)
                      for k, o in enumerate(chosen) if k != i
                      and o['target'] != row['target']]
            if not others:
                continue
            others.sort()
            far = chosen[others[0][1]]
            near = chosen[others[-1][1]]
            built = arms_for(row, far['table_residues'], near['table_residues'], rnd)
            if built is None:
                continue
            head, hdr, tail, arms = built
            for arm, rws in arms.items():
                prompt = head + '\n'.join(hdr + rws) + '\n\n' + tail
                lens[arm].append(len(prompt))
                d = dict(row)
                d.update(pair='%s::%s' % (row['pair'], arm),
                         # sample_programmes.py logs r['programme'] and dies with a KeyError
                         # without it -- which is exactly what happened on the first attempt:
                         # the run produced one row, crashed, and the scorer then reported
                         # "1 inputs x 1 arms" as though it were a result.
                         programme='pocket_ablation/%s' % row['target'],
                         prompt=prompt, swap_arm=arm,
                         input_pair=row['pair'],
                         table_residues=sorted({residue_of(r) for r in rws if residue_of(r)}),
                         true_table_residues=sorted({residue_of(r) for r in arms['true']
                                                     if residue_of(r)}),
                         decoy_far_target=far['target'], decoy_near_target=near['target'],
                         decoy_near_jaccard=round(others[-1][0], 4),
                         decoy_far_jaccard=round(others[0][0], 4),
                         reference_analogue=row.get('analogue_smiles'),
                         POCKET_ABLATION=True)
                f.write(json.dumps(d) + '\n')
                n += 1
        # the loader's required excluded REJECT row
        d = dict(chosen[0])
        d.update(pair='pocketswap loader-required reject', split='excluded', verdict='REJECT',
                 completion='', swap_arm='excluded', programme='pocket_ablation/reject',
                 POCKET_ABLATION=True)
        f.write(json.dumps(d) + '\n')

    print('wrote %s (%d prompt rows)' % (a.out, n))
    print('\nprompt length per arm -- these must be close, or `strip_pocket` and the swaps are')
    print('confounded with prompt length:')
    for arm in sorted(lens):
        v = lens[arm]
        print('  %-16s n=%3d  mean %6.0f chars  min %5d  max %5d'
              % (arm, len(v), sum(v) / len(v), min(v), max(v)))
    nj = [json.loads(l).get('decoy_near_jaccard') for l in open(a.out)]
    nj = [x for x in nj if x is not None]
    if nj:
        # kept only as a REPORTED COVARIATE now that the near-decoy arm is gone: it is the reason
        # that arm was dropped, and a reader should see the number rather than take the claim
        print('\nclosest available decoy pocket, residue-set Jaccard: median %.3f  max %.3f'
              % (sorted(nj)[len(nj) // 2], max(nj)))
        print('  -> no close homolog exists in this cohort, which is why the hard case is')
        print('     approached by graded corruption (corrupt_25 / corrupt_50) instead.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
