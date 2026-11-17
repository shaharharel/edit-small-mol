#!/usr/bin/env python
"""Is the v3 aux head reading its own LABEL out of the reaction vector?

THE SUSPICION, stated precisely. `nuc_label` takes the target from rxn[6:15] -- the PRE-block
nucleophile one-hot -- and its docstring says "TARGET ONLY -- never a head input". In v3 that
sentence is not enforced anywhere:

    trunk():      cond = cat([rxn_enc(rxn), pocket_enc(pocket)])   <- rxn[6:15] enters here
                  mem_f, cond_f = fuse(mem, cond)                  <- and propagates to BOTH
    aux_logits(): pc = cond_f.mean(1)                              <- averages the rxn tokens in
                  pm = pool(mem_f)                                 <- mem_f is gated-fused with rxn

So there are TWO candidate paths from the label to the head, and `aux_logits`'s own comment
("The reaction vector is NEVER read here") is a claim about v2's design that v3 inherited
textually without inheriting the property.

THE TEST IS EXACT, NOT STATISTICAL. If the aux head is genuinely rxn-free then DERANGING the
reaction vector across the batch -- holding the molecule and the pocket fixed -- must leave the
aux logits BIT-IDENTICAL. Any nonzero delta is a leak, and its size is not the point: the
existence is. We then report the quantity that says how much the reported accuracy was worth:
accuracy with the true rxn vs accuracy with a deranged one.

    honest head   -> max|dlogit| == 0.0   and   acc_true == acc_deranged
    leaking head  -> max|dlogit| >  0.0   and   acc_true >> acc_deranged

A derangement, not a shuffle: torch.randperm leaves ~1/B rows holding their OWN rxn vector, which
biases this test TOWARD "no leak". Reuse train_covrxn3.derange, which asserts zero fixed points.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_covrxn3 as T3
from reinvent.models.transformer.core.vocabulary import Vocabulary, SMILESTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prior', default=T3.T.PRIOR)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--split', default='valid')
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--batches', type=int, default=8)
    ap.add_argument('--no-rxn', action='store_true')
    ap.add_argument('--no-pocket', action='store_true')
    ap.add_argument('--n-tok', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--legacy-aux', action='store_true',
                    help='score the PRE-FIX aux path (pool(mem_f) + cond_f.mean), for checkpoints '
                         'trained before 2026-09-22')
    a = ap.parse_args()
    torch.manual_seed(12345)

    ck = torch.load(a.prior, map_location='cpu', weights_only=False)
    _v = ck['vocabulary']
    vocab = _v if isinstance(_v, Vocabulary) else Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = SMILESTokenizer()
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)['network_state']
    use_fp = any(k.startswith('fp_proj.') for k in sd)
    # Read the ARMS off the weights, not off the command line. Passing --no-rxn by hand for a
    # 12-checkpoint sweep is exactly how an arm gets scored under the wrong architecture.
    has_rxn = any(k.startswith('rxn_enc.') for k in sd)
    has_pk = any(k.startswith('pocket_enc.') for k in sd)
    if (not has_rxn) != a.no_rxn or (not has_pk) != a.no_pocket:
        print('  arms read from WEIGHTS: use_rxn=%s use_pocket=%s' % (has_rxn, has_pk))
    a.no_rxn, a.no_pocket = not has_rxn, not has_pk
    model = T3.CovRXN3(use_rxn=not a.no_rxn, use_pocket=not a.no_pocket,
                       n_tok=a.n_tok, heads=a.heads, use_fp=use_fp,
                       **dict(ck['network_parameter']))
    model.load_state_dict(ck['network_state'], strict=False)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not unexp, 'checkpoint has unexpected keys: %s' % unexp[:5]
    model.to(a.device).eval()

    ds = T3.CovData3(os.path.join(a.data, a.split + '.jsonl'), vocab, tok, aug=1, want_fp=use_fp)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=False, collate_fn=T3.collate3)

    worst = 0.0
    n = ok_t = ok_d = 0
    agree = 0
    with torch.no_grad():
        for bi, b in enumerate(dl):
            if b is None or bi >= a.batches:
                if bi >= a.batches:
                    break
                continue
            src, sm, tgt, rxn, pocket, fp = [x.to(a.device) for x in b]
            y = torch.tensor([T3.nuc_label(r.cpu().numpy()) for r in rxn],
                             dtype=torch.long, device=a.device)
            keep = y >= 0
            if int(keep.sum()) == 0:
                continue
            p = T3.derange(rxn.size(0), a.device)

            def logits(rx):
                mem_f, _m2, key_pad, cond_f, _at, aux_ctx = model.trunk(src, sm, rx, pocket)
                if not a.legacy_aux:
                    return model.aux_logits(aux_ctx, key_pad, fp)[0]
                # LEGACY PATH, reproduced verbatim so checkpoints trained BEFORE the fix can be
                # scored as they actually ran. Reading them through the fixed head would return
                # 0.0 trivially -- the new code has no rxn on the aux path for ANY weights -- and
                # would say nothing about what those arms' filed aux accuracies were worth.
                pm, _ = model.pool(mem_f, key_pad)
                pc = cond_f.mean(1) if cond_f is not None else torch.zeros_like(pm)
                parts = [model.ln_m(pm), model.ln_c(pc)]
                if model.use_fp:
                    parts.append(model.fp_proj(fp))
                return model.aux(torch.cat(parts, dim=-1))

            lt, ld = logits(rxn), logits(rxn[p])
            worst = max(worst, float((lt - ld).abs().max()))
            ok_t += int((lt.argmax(-1) == y)[keep].sum())
            ok_d += int((ld.argmax(-1) == y)[keep].sum())
            agree += int((lt.argmax(-1) == ld.argmax(-1))[keep].sum())
            n += int(keep.sum())

    # Floor: the majority nucleophile class on THIS split. A leaking head falls toward it.
    ys = [T3.nuc_label(np.asarray(r['rxn'])) for r in ds.rows]
    ys = [c for c in ys if c >= 0]
    floor = max(ys.count(c) for c in set(ys)) / max(len(ys), 1)

    leak = worst > 0.0
    print('rows scored         %d' % n)
    print('max |d logit| under rxn derangement   %.6e' % worst)
    print('aux acc, TRUE rxn                     %.1f%%' % (100.0 * ok_t / max(n, 1)))
    print('aux acc, DERANGED rxn                 %.1f%%' % (100.0 * ok_d / max(n, 1)))
    print('argmax agreement true vs deranged     %.1f%%' % (100.0 * agree / max(n, 1)))
    print('majority-class floor                  %.1f%%' % (100.0 * floor))
    print()
    if leak:
        print('LEAK CONFIRMED. The aux head reads the reaction vector, which CONTAINS its own '
              'label (rxn[6:15]). The reported aux accuracy is %.1f%% but only %.1f%% of it '
              'survives removing the label from the input -- the rest is readthrough.'
              % (100.0 * ok_t / max(n, 1), 100.0 * ok_d / max(n, 1)))
    else:
        print('NO LEAK: aux logits are bit-identical under rxn derangement.')
    print(json.dumps({'ckpt': os.path.basename(a.ckpt), 'split': a.split, 'n': n,
                      'max_dlogit': worst, 'acc_true': ok_t / max(n, 1),
                      'acc_deranged': ok_d / max(n, 1), 'floor': floor, 'leak': leak}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
