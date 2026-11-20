#!/usr/bin/env python
"""Pool the machine labels and the literature labels into ONE corpus: the M5 arm.

M4 trained them in SEQUENCE -- M3's adapter, then M2's data -- and the second stage overwrote the
first: residue naming fell 98.0% to 22.3% and 21% of the residues M4 names are supported by
neither the contact table nor the block, where M3's were 0 of 400. That is forgetting, and it is
a property of the ORDER, not of the two label sources. Pooling asks the other question: shown both
kinds of rationale in one pass, does the model keep the grounding of one and the chemistry of the
other, or average them?

WHAT IS AND IS NOT HELD FIXED. Same model, same LoRA, same prompt form (5 A table + 5 A residue
block), same `inv_k` rationale weighting. Only the training set changes. Rows keep their own
`sentence`, so `inv_k` still divides by that rationale's own multiplicity -- pooling two corpora
with different multiplicity profiles (M3's k = 1.000, M2's 2.10) would otherwise reweight M2's
rows by M3's statistics.

THE VAL SPLIT IS POOLED TOO, AND THAT IS A CHOICE WORTH SEEING. A single-source val set would
select the checkpoint that is best on ONE label style -- which is exactly the quantity under test.
Both val halves go in, so model selection answers "best on both" and the per-source losses stay
separately reportable because every row keeps its `source` tag.

    python experiments/covalentformer/build_mixed_corpus.py \
        --in machine=<M3 corpus> --in literature=<M2 corpus> --out <dir>
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', action='append', required=True, metavar='TAG=PATH',
                    help='an sft_pocket.jsonl per label source')
    ap.add_argument('--out', required=True, help='directory; writes sft_pocket.jsonl into it')
    ap.add_argument('--arm', default='pocket')
    a = ap.parse_args()

    os.makedirs(os.path.expanduser(a.out), exist_ok=True)
    dst = os.path.join(os.path.expanduser(a.out), 'sft_%s.jsonl' % a.arm)
    seen_prompt_completion = set()
    tally = collections.Counter()
    rows = []
    for spec in a.src:
        tag, path = spec.split('=', 1)
        for line in open(os.path.expanduser(path)):
            r = json.loads(line)
            if r.get('arm') != a.arm:
                tally['%s: other arm' % tag] += 1
                continue
            # THE REJECT ROWS TRAVEL WITH THE CORPUS. They carry split "excluded" and an empty
            # completion, and load_rows_jsonl asserts `ex and all(...)` -- it requires at least
            # one of them as proof that the file is a real arm export and not a hand-filtered
            # subset. Dropping them made the first M5 launch die on that assertion after the
            # model had loaded. They can never reach training: every consumer filters on `split`.
            if r.get('split') == 'excluded':
                if r.get('verdict') == 'REJECT' and not r.get('completion'):
                    r['label_source'] = tag
                    rows.append(r)
                    tally['%s: excluded (REJECT) carried through' % tag] += 1
                else:
                    tally['%s: excluded but not a clean REJECT -- dropped' % tag] += 1
                continue
            if r.get('split') not in ('train', 'val'):
                tally['%s: unknown split %r' % (tag, r.get('split'))] += 1
                continue
            # A pair labelled by BOTH sources would otherwise appear twice with two rationales,
            # which is legitimate -- it is two opinions about one edit -- but an identical
            # (prompt, completion) pair is a duplicate and is dropped.
            key = (r.get('prompt'), r.get('completion'))
            if key in seen_prompt_completion:
                tally['%s: exact duplicate dropped' % tag] += 1
                continue
            seen_prompt_completion.add(key)
            r['label_source'] = tag
            rows.append(r)
            tally['%s: %s' % (tag, r['split'])] += 1

    with open(dst, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    for k, v in sorted(tally.items()):
        print('  %-40s %6d' % (k, v))
    tr = [r for r in rows if r['split'] == 'train']
    print('excluded (REJECT) rows carried: %d'
          % sum(1 for r in rows if r['split'] == 'excluded'))
    mult = collections.Counter(r.get('sentence') for r in tr)
    k = sorted(mult.values())
    va = [r for r in rows if r['split'] == 'val']
    print('pooled: %d train | %d val' % (len(tr), len(va)))
    print('rationale multiplicity over the pooled train half: %d distinct, mean %.2f, max %d'
          % (len(mult), sum(k) / max(1, len(k)), k[-1] if k else 0))
    print('wrote %s' % dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
