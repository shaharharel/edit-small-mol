#!/usr/bin/env python3
"""Emit the generation prompt files for the held-out benchmark, one per arm kind.

Each output row carries the benchmark metadata that scoring needs -- pair, doc_id, the reference
analogue, the row's own input, the tier -- because gen_from_prompts.py copies every field of a
prompt row onto its generations and drops only `prompt`. Scoring then needs no join back to the
corpus and cannot mis-align.

THE ARM KINDS, and what each one is for:

  joint       the joint model's own task: context -> rationale + SMILES. Comparable to v6cap3.
  R           context -> rationale alone.
  M_oracle    context + the PAPER'S OWN rationale + "SMILES:" -> analogue. The ceiling for M: it
              is told the right reason by a human.
  M_swap_pair context + a rationale taken from ANOTHER PAIR IN THE SAME PAPER. This is the sharp
              molecule-dependence test. Same paper means same target, same series, same writing
              style, so anything M loses here it lost because the rationale pointed at a different
              molecule -- not because the topic changed.
  M_swap_doc  context + a rationale from a DIFFERENT PAPER. The loose control. A model that scores
              the same on oracle and swap_doc is not reading the rationale at all.

WHY BOTH SWAPS. A within-paper swap alone can be defended as "the analogues are similar anyway",
and a cross-paper swap alone can be dismissed as "the rationale was obviously irrelevant". The
pair of them brackets the claim: oracle > swap_pair > swap_doc is what genuine conditioning looks
like, and oracle == swap_pair says the rationale is being used as topic, not as instruction.

The swap is SEEDED and recorded in `swap_source_pair`, so a surprising row can be read back.

Usage:
  python make_bench_prompts.py --corpus-dir /mnt/covfout/v8_corpora/sft_out_v8b \
      --bench eval_bench.json --out-dir /mnt/covfout/v8_bench/prompts
"""
import argparse
import collections
import json
import os
import random

MARK = '\nSMILES: '
JOINT_CLAUSE = ('propose one analogue and give the design reason for it. Answer with the reason, '
                'then a line beginning "SMILES: " and nothing else.')
R_CLAUSE = ('give the design reason for the analogue that should be made next. Answer with the '
            'reason alone; do not write a SMILES.')


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus-dir', required=True, help='joint corpus dir, val split is the bench')
    ap.add_argument('--bench', required=True, help='eval_bench.json from build_eval_set.py')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--arm', default='pocket')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    bench = json.load(open(a.bench))
    tier = {}
    for t, docs in bench['tiers'].items():
        for d in docs:
            tier[d] = t

    rows = [json.loads(l) for l in open(os.path.join(a.corpus_dir, 'sft_%s.jsonl' % a.arm))
            if l.strip()]
    val = [r for r in rows if r.get('split') == 'val']
    missing = {r['doc_id'] for r in val} - set(tier)
    assert not missing, 'val holds %d papers absent from the bench: %s' % (
        len(missing), sorted(missing)[:5])

    by_doc = collections.defaultdict(list)
    for r in val:
        by_doc[r['doc_id']].append(r)
    rng = random.Random(a.seed)
    docs = sorted(by_doc)

    def meta(r):
        return {'pair': r['pair'], 'doc_id': r['doc_id'], 'tier': tier[r['doc_id']],
                'target_chembl_id': r.get('target_chembl_id'),
                'ref_analogue': r['analogue_smiles'], 'input_smiles': r['input_smiles'],
                'ref_sentence': r['sentence'],
                'is_covalent': bool(bench['papers'][r['doc_id']]['is_covalent'])}

    joint, rr, mo, msp, msd = [], [], [], [], []
    n_no_sibling = 0
    for d in docs:
        rs = by_doc[d]
        for r in rs:
            ctx = r['prompt']                       # the joint prompt, as trained
            m = meta(r)
            joint.append(dict(m, prompt=ctx))
            rr.append(dict(m, prompt=ctx.replace(JOINT_CLAUSE, R_CLAUSE)))
            mo.append(dict(m, prompt='%s%s\nSMILES:' % (ctx, r['sentence']),
                           rationale_source='oracle', swap_source_pair=r['pair']))

            # same paper, different pair -- skip rows whose paper has no other sentence
            sib = [x for x in rs if x['pair'] != r['pair'] and x['sentence'] != r['sentence']]
            if sib:
                s = rng.choice(sib)
                msp.append(dict(m, prompt='%s%s\nSMILES:' % (ctx, s['sentence']),
                                rationale_source='swap_pair', swap_source_pair=s['pair'],
                                swap_sentence=s['sentence']))
            else:
                n_no_sibling += 1

            # different paper
            od = rng.choice([x for x in docs if x != d])
            s = rng.choice(by_doc[od])
            msd.append(dict(m, prompt='%s%s\nSMILES:' % (ctx, s['sentence']),
                            rationale_source='swap_doc', swap_source_pair=s['pair'],
                            swap_sentence=s['sentence']))

    out = a.out_dir
    n = {
        'joint': write(os.path.join(out, 'joint.jsonl'), joint),
        'R': write(os.path.join(out, 'R.jsonl'), rr),
        'M_oracle': write(os.path.join(out, 'M_oracle.jsonl'), mo),
        'M_swap_pair': write(os.path.join(out, 'M_swap_pair.jsonl'), msp),
        'M_swap_doc': write(os.path.join(out, 'M_swap_doc.jsonl'), msd),
    }
    tc = collections.Counter(tier[d] for d in docs)
    print('bench val: %d rows over %d papers (tiers: %s)' % (len(val), len(docs), dict(tc)))
    for k, v in n.items():
        print('   %-12s %5d prompts -> %s/%s.jsonl' % (k, v, out, k))
    if n_no_sibling:
        print('   %d rows had no sibling rationale in their paper and are absent from M_swap_pair;'
              % n_no_sibling)
        print('   score swap_pair against ORACLE RESTRICTED TO THE SAME ROWS, not the full oracle.')


if __name__ == '__main__':
    main()
