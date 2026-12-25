#!/usr/bin/env python3
"""Build M prompts carrying R's OWN generated rationale: the end-to-end R->M pipeline cell.

WHY IT IS BUILT BY SUBSTITUTION. An M_oracle prompt is exactly `ctx + the paper's sentence +
"\\nSMILES:"`. Rebuilding the context from the corpus would risk a different byte string and make
the pipeline incomparable with the oracle and swap arms, so the context is recovered from the
oracle prompt by removing that known suffix, and only the sentence is swapped. If the suffix is not
found the row is dropped loudly rather than silently mis-built.

ONE RATIONALE PER ROW, NOT EIGHT. R produced 8 samples per row. Feeding every one of them to M
would give the pipeline an 8x larger guess budget than the oracle arm it is compared against, and
exact% is extremely sensitive to that budget (the paper-bag null reaches 54% purely on budget). So
one R sample per row is used -- by default sample_idx 0 -- and M then draws its usual 8.
"""
import argparse, collections, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oracle', required=True, help='M_oracle.jsonl prompt set')
    ap.add_argument('--r-gens', required=True, help='R.gens.jsonl from the R arm')
    ap.add_argument('--out', required=True)
    ap.add_argument('--r-sample', type=int, default=0)
    a = ap.parse_args()

    rg = {}
    for l in open(a.r_gens):
        if not l.strip():
            continue
        g = json.loads(l)
        if int(g.get('sample_idx', 0)) != a.r_sample:
            continue
        rg[g['pair']] = (g.get('completion') or '').strip()

    out, stat = [], collections.Counter()
    for l in open(a.oracle):
        if not l.strip():
            continue
        r = json.loads(l)
        suffix = '%s\nSMILES:' % r['ref_sentence']
        if not r['prompt'].endswith(suffix):
            stat['suffix_mismatch'] += 1
            continue
        gen = rg.get(r['pair'])
        if not gen:
            stat['no_R_rationale'] += 1
            continue
        ctx = r['prompt'][:-len(suffix)]
        out.append(dict(r, prompt='%s%s\nSMILES:' % (ctx, gen),
                        rationale_source='pipeline_R', r_rationale=gen))
        stat['built'] += 1

    with open(a.out, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')
    print('built %d pipeline prompts -> %s' % (stat['built'], a.out))
    for k in ('suffix_mismatch', 'no_R_rationale'):
        if stat[k]:
            print('   DROPPED %-18s %d' % (k, stat[k]))
    if stat['suffix_mismatch']:
        print('   suffix mismatches mean the oracle set and this script disagree on the template;'
              ' fix before trusting the numbers.')


if __name__ == '__main__':
    main()
