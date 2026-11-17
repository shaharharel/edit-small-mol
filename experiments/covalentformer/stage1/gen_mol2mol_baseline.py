#!/usr/bin/env python
"""The MOL2MOL comparator: analogue generation with NO covalent component at all.

WHY THIS FILE EXISTS. Every CovRXN retrieval number so far has been quoted against the COPY floor
(generate the input back) and the RANDOM floor (draw from the covalent training pool). Both are
floors that a real method should clear trivially, and the user's objection is exactly right: "COPY
floor is not interesting -- I want to compare to mol2mol, which is for analogue generation but
without our covalent component." A floor tells you the number is not zero. It does not tell you
whether the reaction and pocket arms bought anything over the prior they were initialised from.

WHAT THE COMPARATOR IS. The bare Mol2Mol prior -- the SAME checkpoint every CovRXN arm is
initialised from, before it ever saw a covalent complex, a 63-d reaction vector or a 56-d pocket
vector. It is not a weaker model of the same thing; it is the SAME MODEL minus the contribution
this whole build is trying to measure. If CovRXN does not beat it, the covalent machinery has
bought nothing, and that is a result worth having.

THE COMPARISON IS EXACT, not merely fair. CovRXN(use_rxn=False, use_pocket=False) IS an
EncoderDecoder: encode_cov() returns (mem, src_mask) untouched when neither channel exists, so the
prior runs through the IDENTICAL decode loop as every CovRXN arm -- same vocabulary, same
tokenizer, same sampling schedule, same per-draw seeds (base+j), same record shape. Nothing in the
harness differs between the arms except the weights. A separate sampler would have reintroduced
the estimator straddle this build has already paid for five times (#151, #152, #59).

WHAT IT CANNOT TELL YOU. The prior was trained on general medicinal-chemistry analogue pairs, so
it has no reason to keep a warhead and no way to know which residue is attacked. A win for CovRXN
on warhead retention is therefore expected and nearly uninformative; the load-bearing columns are
EXACT match and nn_true against the SAME 373 held-out analogues.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'stage0'))
import train_covrxn as T                                            # noqa: E402
from train_covrxn import CovRXN                                     # noqa: E402
from generate_covrxn import decode, canon                           # noqa: E402  SAME decode path
from rdkit import RDLogger                                          # noqa: E402
RDLogger.DisableLog('rdApp.*')


def load_prior(prior_path, device):
    """Instantiate the BARE prior as a CovRXN with both channels off.

    Both flags off is not a convenience: it is what makes the comparison exact. With no channel,
    CovRXN.encode_cov is the identity over (mem, src_mask), so the object is an EncoderDecoder
    that happens to be reachable from the CovRXN decode loop. Loading the prior into a plain
    EncoderDecoder instead would have meant a second sampler.
    """
    if not os.path.exists(prior_path):
        sys.exit('FATAL: Mol2Mol prior not found at %r. This is the checkpoint every CovRXN arm '
                 'was initialised from; without it there is no comparator, only floors.'
                 % prior_path)
    pk = torch.load(prior_path, map_location='cpu', weights_only=False)
    _v = pk['vocabulary']
    vocab = _v if isinstance(_v, T.Vocabulary) else T.Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = T.SMILESTokenizer()
    npm = dict(pk['network_parameter'])
    model = CovRXN(use_rxn=False, use_pocket=False, **npm)
    miss, unexp = model.load_state_dict(pk['network_state'], strict=False)
    # `unexpected` must be EMPTY. A non-empty list means the prior carries weights this class has
    # no home for, i.e. it is not the architecture we think it is, and every number below would be
    # measured on a partially-initialised model. That failure mode is silent, so it is an assert.
    assert not unexp, 'prior carries unexpected weights: %s' % unexp[:5]
    if miss:
        print('  NOTE: %d missing keys (expected 0 for a bare prior): %s' % (len(miss), miss[:5]))
    model.to(device).eval()
    print('prior %s | d_model %s | vocab %d | channels: NONE (this is the point)'
          % (prior_path, npm.get('model_dimension'), len(vocab.tokens())))
    return model, vocab, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prior', default=T.PRIOR)
    ap.add_argument('--data', required=True, help='covrxn_clean2 split, or a zap70_covrxn_p*.jsonl')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--temp', type=float, default=0.7)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seed', type=int, default=20260922)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--n', type=int, default=0, help='0 = all rows')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    # Same guard as the CovRXN sampler, for the same reason: k identical greedy decodes reported
    # under a "@k=10" label is a k=1 number wearing a k=10 badge.
    if a.k > 1 and a.temp <= 0:
        sys.exit('FATAL: --k %d with --temp 0 returns k IDENTICAL greedy decodes.' % a.k)

    rows = [json.loads(l) for l in open(a.data)]
    if a.n:
        rows = rows[:a.n]
    print('rows %d | k %d | temp %.2f' % (len(rows), a.k, a.temp))

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model, vocab, tok = load_prior(a.prior, a.device)

    # The channels do not exist, but decode() takes the tensors positionally. Zeros are passed and
    # are provably ignored: encode_cov returns before touching them when both flags are False.
    zr = torch.zeros(a.bs, T.RXN_DIM)
    zp = torch.zeros(a.bs, T.POCKET_DIM)

    gens = [[] for _ in rows]
    seeds = [a.seed + j for j in range(a.k)]
    for j, s in enumerate(seeds):
        for i0 in range(0, len(rows), a.bs):
            chunk = rows[i0:i0 + a.bs]
            out = decode(model, vocab, tok, chunk,
                         zr[:len(chunk)], zp[:len(chunk)], a.device, temp=a.temp, seed=s)
            for t_, g in zip(range(i0, i0 + len(chunk)), out):
                gens[t_].append(g)
        print('  draw %d/%d done (seed %d)' % (j + 1, a.k, s))

    recs = []
    for r, gs in zip(rows, gens):
        recs.append({'input': r['hit'], 'ref': r['analogue'], 'protein': r.get('protein'),
                     'op': r.get('op'), 'gen_smiles_k': gs, 'canon_k': [canon(g) for g in gs]})
    nv = sum(1 for r in recs if any(r['canon_k']))
    print('rows with >=1 parseable generation: %d/%d (%.1f%%)'
          % (nv, len(recs), 100.0 * nv / max(len(recs), 1)))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump({'summary': {'arm': 'MOL2MOL_PRIOR', 'prior': a.prior, 'data': a.data,
                           'k': a.k, 'temp': a.temp, 'seeds': seeds, 'n': len(recs)},
               'records': recs}, open(a.out, 'w'), indent=1)
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
