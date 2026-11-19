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
    ap.add_argument('--val-cap', dest='val_cap', type=int, default=0,
                    help='keep at most this many val rows, sampled ROUND-ROBIN over the held-out '
                         'targets so every target survives. A val split is a yardstick, and an '
                         'oversized one is paid for on every evaluation: 2,024 rows at 3.5 it/s is '
                         '~10 min an eval against ~6 min of training between them, i.e. most of the '
                         'GPU spent measuring. 600 rows carry a standard error near 0.017, already '
                         'finer than the 0.0035 that separated M1\'s last four checkpoints -- the '
                         'fix for THAT is a bigger val set than M1 had, which 600 is, not a bigger '
                         'one than the signal needs.')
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

    if a.val_cap:
        val = [r for r in keep if r.get('split') == 'val']
        if len(val) > a.val_cap:
            by_t = collections.OrderedDict()
            for r in sorted(val, key=lambda r: str(r.get('pair') or '')):
                by_t.setdefault(str(r.get('target_chembl_id') or r.get('target') or '?'),
                                []).append(r)
            picked, keys = [], list(by_t)
            i = 0
            while len(picked) < a.val_cap and any(by_t[k] for k in keys):
                b = by_t[keys[i % len(keys)]]
                if b:
                    picked.append(b.pop(0))
                i += 1
            drop = {id(r) for r in val} - {id(r) for r in picked}
            keep = [r for r in keep if id(r) not in drop]
            print('  val capped: %d -> %d rows over %d targets'
                  % (len(val), len(picked), len({str(r.get('target_chembl_id')) for r in picked})))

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
