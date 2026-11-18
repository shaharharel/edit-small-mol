#!/usr/bin/env python
"""Drop rows longer than the training max_length, measured with the REAL tokenizer.

WHY THIS IS NOT A WORD COUNT. The corpus builder prints prompt+completion WORDS because it runs on
a laptop with no model weights, and on this corpus that proxy is wrong by about 3x: a 2,238-word p99
row is ~6,500 ChemDFM tokens. Training with max_length=2560 against an unfiltered corpus means the
loader silently truncates -- and a truncated row can lose the molecule it was supposed to teach,
which is the one part of the label that cannot be partially right.

WHY IT RUNS ON THE GPU HOST. Only the host that will train has the tokenizer, and a filter run
against a different tokenizer than the trainer uses is not a filter, it is a guess.

WHY IT CHECKS THE LOADER. `load_rows_jsonl` asserts that excluded rows exist and are well formed. A
corpus that passes the length filter and fails that assert dies ten seconds into training, after
the model has loaded and the queue has moved on. Better to find it here.

    python filter_by_tokens.py --in sft_out_M2/sft_pocket.jsonl --out sft_out_M2f/sft_pocket.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--model', default='chemdfm')
    ap.add_argument('--max-length', type=int, default=2560)
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import train_sft as T
    tok = T.build_tokenizer(T.MODELS[a.model], a.model)

    rows = [json.loads(l) for l in open(a.src)]
    keep, dropped, lens = [], [], []
    for r in rows:
        # An excluded (REJECT) row is never fed through the model, so its length is irrelevant and
        # dropping it for length would break the loader's assert for no gain.
        if r.get('split') not in ('train', 'val'):
            keep.append(r)
            continue
        n = len(tok(r['prompt'] + r['completion'])['input_ids']) + 1
        lens.append(n)
        (keep if n <= a.max_length else dropped).append(r)

    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    with open(a.dst, 'w') as fh:
        for r in keep:
            fh.write(json.dumps(r) + '\n')

    lens.sort()
    c = collections.Counter(r.get('split') for r in keep)
    print('%s -> %s' % (a.src, a.dst))
    print('  tokens: median %d  p99 %d  max %d' %
          (lens[len(lens) // 2], lens[int(.99 * len(lens))], lens[-1]))
    print('  dropped over %d tokens: %d of %d trainable (%.1f%%)' %
          (a.max_length, len(dropped), len(lens), 100.0 * len(dropped) / max(1, len(lens))))
    print('  kept: train %d  val %d  excluded %d' % (c['train'], c['val'], c['excluded']))

    from sft_data import load_rows_jsonl
    tr = len(load_rows_jsonl(a.dst, 'pocket', 'train'))
    va = len(load_rows_jsonl(a.dst, 'pocket', 'val'))
    print('  LOADER ACCEPTS IT: train %d val %d' % (tr, va))
    if not tr or not va:
        raise SystemExit('the loader returned an empty split -- refusing to call this ready')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
