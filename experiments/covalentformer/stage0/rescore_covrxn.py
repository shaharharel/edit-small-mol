#!/usr/bin/env python
"""Re-score a CovRXN checkpoint on the CURRENT valid loader, so arms are comparable.

WHY THIS IS NOT OPTIONAL. The `full` arm was trained and evaluated BEFORE the valid-order fix;
every arm since runs on the seeded permutation. The eval loss is a ROW-weighted mean of
PER-BATCH TOKEN-means, so it depends on which rows are batched together -- change the order and
the number moves even when the model does not.

The size of that movement is measurable exactly, because the step-0 gate line scores the FROZEN
PRIOR: identical weights, identical 505 rows, nothing model-dependent. It reads 1.807828 in the
`full` arm and 1.773509 in `rxn_only` -- an offset of 0.0343 from ordering alone. The apparent
"rxn_only beats full by 0.0835" is only 2.4x that, i.e. 41% of the headline is estimator. This is
the same straddle that cost #59/#151/#152; the fix is to put both arms on ONE order, not to argue
about which is right.
"""
from __future__ import annotations
import os, sys, json, glob, argparse, random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_covrxn as T                                            # noqa: E402
from train_covrxn import CovRXN, CovData, collate, evaluate         # noqa: E402
import torch.nn as nn                                               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', default='data/covrxn')
    ap.add_argument('--prior', default=None)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default=None)
    # DE-LEAK. data/covrxn/valid.jsonl is protein-disjoint and NOTHING MORE: 19.4% of its rows
    # touch a train molecule and 13.5% have the ANALOGUE -- the half the model must GENERATE --
    # already in train. build_covrxn_features.py never applied the filter that
    # build_training_data.py applies for the baseline. Clean counts match the standing facts
    # (mpro 1895 exactly, valid 407, test 387), which is how the omission was found.
    ap.add_argument('--deleak', action='store_true')
    ap.add_argument('--split', default='valid')
    a = ap.parse_args()
    torch.manual_seed(20260921); np.random.seed(20260921); random.seed(20260921)

    prior = a.prior or sorted(glob.glob(os.path.join(
        os.environ.get('REINVENT', '.'), '**', 'mol2mol_*_similarity.prior'), recursive=True))[0]
    pk = torch.load(prior, map_location='cpu', weights_only=False)
    _v = pk['vocabulary']
    vocab = _v if isinstance(_v, T.Vocabulary) else T.Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = T.SMILESTokenizer()

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    npm = dict(ck['network_parameter'])
    sd = ck['network_state']
    # Which channels this checkpoint ACTUALLY has -- read from the weights, never assumed.
    use_rxn = any(k.startswith('rxn_enc.') for k in sd)
    use_pocket = any(k.startswith('pocket_enc.') for k in sd)
    n_tok = int(sd['rxn_enc.net.4.bias'].numel() // npm['model_dimension']) if use_rxn else \
            int(sd['pocket_enc.net.4.bias'].numel() // npm['model_dimension'])
    print('ckpt %s | use_rxn=%s use_pocket=%s n_tok=%d' % (a.ckpt, use_rxn, use_pocket, n_tok))

    model = CovRXN(use_rxn=use_rxn, use_pocket=use_pocket, n_tok=n_tok, **npm)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not unexp, unexp[:5]
    model.to(a.device).eval()

    va = CovData(os.path.join(a.data, a.split + '.jsonl'), vocab, tok, aug=1)
    if a.deleak:
        tr_rows = [json.loads(l) for l in open(os.path.join(a.data, 'train.jsonl'))]
        seen = {r['hit'] for r in tr_rows} | {r['analogue'] for r in tr_rows}
        keep = [i for i, r in enumerate(va.rows)
                if r['hit'] not in seen and r['analogue'] not in seen]
        print('  DE-LEAK: %d -> %d rows (dropped %d, %.1f%%)'
              % (len(va.rows), len(keep), len(va.rows) - len(keep),
                 100.0 * (len(va.rows) - len(keep)) / max(len(va.rows), 1)))
        va = torch.utils.data.Subset(va, keep)
        n_valid = len(keep)
    else:
        n_valid = len(va.rows)
    va = torch.utils.data.Subset(va, torch.randperm(
        len(va), generator=torch.Generator().manual_seed(12345)).tolist())
    dva = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False, collate_fn=collate)
    crit = nn.CrossEntropyLoss(ignore_index=0)

    e = evaluate(model, dva, crit, a.device)
    print('  valid rows %d (SEEDED ORDER -- same as every post-fix arm)' % n_valid)
    for k in ('true', 'gateoff_rxn', 'gateoff_pocket', 'gateoff_both', 'shuffled'):
        print('    %-16s %.6f' % (k, e[k]))
    out = {'ckpt': a.ckpt, 'valid_rows': n_valid, 'order': 'seeded_perm_12345', 'deleak': a.deleak, 'split': a.split,
           'use_rxn': use_rxn, 'use_pocket': use_pocket, **{('valid_' + k): v for k, v in e.items()},
           'benefit_rxn': e['gateoff_rxn'] - e['true'] if use_rxn else 0.0,
           'benefit_pocket': e['gateoff_pocket'] - e['true'] if use_pocket else 0.0,
           'benefit_both': e['gateoff_both'] - e['true'],
           'benefit_vs_shuffled': e['shuffled'] - e['true']}
    p = a.out or (os.path.splitext(a.ckpt)[0] + '_rescore.json')
    json.dump(out, open(p, 'w'), indent=2)
    print('  benefit rxn %+.4f pocket %+.4f both %+.4f shuf %+.4f'
          % (out['benefit_rxn'], out['benefit_pocket'], out['benefit_both'],
             out['benefit_vs_shuffled']))
    print('wrote %s' % p)


if __name__ == '__main__':
    main()
