#!/usr/bin/env python
"""Turn an R arm's generated rationales into prompts for the M arm.

WHY THIS EXISTS. v6cap1 is an R-only arm: 0 of 1,176 generations carry a SMILES, so it cannot be
compared with v6cap3 (joint) on any molecule metric. The like-for-like comparison is the pipeline
  R(v6cap1) -> rationale -> M(v6M) -> molecule
scored against v6cap3's joint output on the same inputs, with the same gates.

The M prompt is R's own prompt with the rationale written into the Response block, exactly as the
ablation's conditioning files do it -- the rationale, then a bare "SMILES: " for M to complete.
Reusing R's prompt verbatim keeps the pocket table and target identical between the two arms, so
the only difference being tested is which model wrote the reasoning.
"""
from __future__ import annotations

import argparse
import json
import re


def rationale_of(completion):
    """R emits an optional SITE: line then the rationale. Keep the rationale only."""
    c = completion or ''
    c = c.split('SMILES:')[0]
    c = re.sub(r'^SITE:[^\n]*\n', '', c)
    return c.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r-gens', required=True, help='jsonl from the R arm')
    ap.add_argument('--prompts', default=None,
                    help='the prompt file the R arm was run on. gen_from_prompts does NOT copy '
                         'the prompt into its output, so without this every row is skipped for '
                         '"no Response marker" and 0 M prompts get written -- which is exactly '
                         'what happened on the first report-case run.')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', nargs='*', default=None,
                    help='restrict to these case names (the report cases)')
    a = ap.parse_args()

    byid = {}
    if a.prompts:
        for line in open(a.prompts):
            line = line.strip()
            if line:
                q = json.loads(line)
                byid[q.get('eval_id')] = q.get('prompt')
        print('  prompt index: %d rows' % len(byid))

    n_out = n_skip = 0
    with open(a.out, 'w') as fh:
        for line in open(a.r_gens):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if a.cases and str(r.get('case')) not in a.cases:
                continue
            reason = rationale_of(r.get('completion'))
            base = r.get('prompt') or byid.get(r.get('eval_id')) or ''
            if not reason or not base:
                n_skip += 1
                continue
            # R's prompt already ends at the Response marker; write the rationale in and leave
            # SMILES: for M. If the marker is absent the prompt is unusable rather than guessable.
            if '### Response:' not in base:
                n_skip += 1
                continue
            head = base.split('### Response:')[0] + '### Response:\n'
            fh.write(json.dumps({
                'prompt': head + reason + '\nSMILES: ',
                'rationale_given': reason,
                'case': r.get('case'), 'eval_id': r.get('eval_id'),
                'doc_id': r.get('doc_id'), 'input_smiles': r.get('input_smiles'),
                'target': r.get('target'), 'target_chembl_id': r.get('target_chembl_id'),
            }) + '\n')
            n_out += 1
    print('  wrote %d M prompts, skipped %d (no rationale or no Response marker)' % (n_out, n_skip))


if __name__ == '__main__':
    main()
