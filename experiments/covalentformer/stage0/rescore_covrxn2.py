#!/usr/bin/env python
"""Re-score v2 checkpoints reporting the GENERATIVE and AUX losses SEPARATELY.

WHY THIS IS NOT OPTIONAL. Each arm logged a single `valid` number equal to lg + lam*la, and lam
DIFFERS BY ARM (aux 1.0, noaux 0.0, auxonly aux-only). So noaux's 1.0295 is a pure generative
loss while aux's 3.7308 is generative PLUS a full-weight aux term. Comparing those two columns
would be comparing different quantities and calling the difference an effect -- the same
estimator straddle that has cost this build repeatedly. Here lg and la are reported separately
for every arm, on ONE loader, so the columns are commensurable.

Also reports the aux accuracy under TRUE and DERANGED pocket at EVAL time, from the SAME
checkpoint, so dependence is measured without needing a second training run.
"""
from __future__ import annotations
import os, sys, json, glob, argparse, collections
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_covrxn as T                                              # noqa: E402
from train_covrxn import CovData, collate                             # noqa: E402
from train_covrxn2 import CovRXN2, NUC, nuc_label                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/covrxn_clean2')
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--prior', default=None)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='ckpt_covrxn2/RESCORE.json')
    a = ap.parse_args()
    torch.manual_seed(20260921)

    prior = a.prior or sorted(glob.glob(os.path.join(
        os.environ.get('REINVENT', '.'), '**', 'mol2mol_*_similarity.prior'), recursive=True))[0]
    pk = torch.load(prior, map_location='cpu', weights_only=False)
    _v = pk['vocabulary']
    vocab = _v if isinstance(_v, T.Vocabulary) else T.Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = T.SMILESTokenizer()

    va = CovData(os.path.join(a.data, 'valid.jsonl'), vocab, tok, aug=1)
    vl = [nuc_label(np.array(r['rxn'])) for r in va.rows]
    cnt = collections.Counter([x for x in vl if x >= 0])
    floor = max(cnt.values()) / max(sum(cnt.values()), 1)
    n_valid = len(va.rows)
    va = torch.utils.data.Subset(va, torch.randperm(
        len(va), generator=torch.Generator().manual_seed(12345)).tolist())
    dva = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False, collate_fn=collate)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    aux_crit = nn.CrossEntropyLoss(ignore_index=-100)

    print('valid rows %d | aux floor (majority %s) %.1f%%\n'
          % (n_valid, NUC[cnt.most_common(1)[0][0]], 100 * floor))
    print('%-10s %12s %10s %12s %14s %12s'
          % ('arm', 'GEN loss', 'AUX loss', 'aux acc', 'aux DERANGED', 'dep gap'))
    out = {}
    for c in a.ckpts:
        ck = torch.load(c, map_location='cpu', weights_only=False)
        npm = dict(ck['network_parameter'])
        m = CovRXN2(use_rxn=True, use_pocket=True, n_tok=4, **npm)
        miss, unexp = m.load_state_dict(ck['network_state'], strict=False)
        assert not unexp, unexp[:5]
        m.to(a.device).eval()
        g = l = gn = 0.0
        ok = okd = tot = 0
        with torch.no_grad():
            for b in dva:
                if b is None:
                    continue
                src, sm, tgt, rxn, pocket = [x.to(a.device) for x in b]
                y = torch.tensor([nuc_label(r.cpu().numpy()) for r in rxn],
                                 dtype=torch.long, device=a.device)
                k = src.size(0)
                ti, to = tgt[:, :-1], tgt[:, 1:]
                tm = (ti != 0).unsqueeze(-2) & T.subsequent_mask(ti.size(1)).to(a.device)
                logits = m.generator(m.forward_cov(src, sm, ti, tm, rxn, pocket))
                g += float(crit(logits.reshape(-1, logits.size(-1)), to.reshape(-1))) * k
                al = m.aux_logits(src, sm, pocket)
                l += float(aux_crit(al, y)) * k
                gn += k
                msk = y != -100
                ok += int((al.argmax(-1) == y)[msk].sum()); tot += int(msk.sum())
                # derangement at EVAL: same checkpoint, pocket rows shuffled
                idx = torch.randperm(pocket.size(0), device=a.device)
                ad = m.aux_logits(src, sm, pocket[idx])
                okd += int((ad.argmax(-1) == y)[msk].sum())
        name = os.path.basename(c).replace('_best.pt', '')
        acc, accd = ok / max(tot, 1), okd / max(tot, 1)
        print('%-10s %12.6f %10.4f %11.1f%% %13.1f%% %+11.1f pt'
              % (name, g / gn, l / gn, 100 * acc, 100 * accd, 100 * (acc - accd)))
        out[name] = {'gen_loss': g / gn, 'aux_loss': l / gn, 'aux_acc': acc,
                     'aux_acc_deranged': accd, 'dependence_gap': acc - accd,
                     'aux_floor': floor, 'n_valid': n_valid}
    json.dump(out, open(a.out, 'w'), indent=2)
    print('\nGEN loss is now COMMENSURABLE across arms (each arm logged lg + lam*la with a')
    print('DIFFERENT lam, so the training-time `valid` column was not).')
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
