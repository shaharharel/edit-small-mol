#!/usr/bin/env python
"""A TRAINED CovRXN arm on the covalent-program benchmark, with its conditioning NULLED.

THE SCOPE LIMIT, STATED BEFORE THE CODE BECAUSE IT BOUNDS EVERY NUMBER THIS FILE PRODUCES.
ChEMBL program members are SMILES with a potency value. They carry no crystal pocket and no
pre/post covalent state, so the 63-d reaction vector and the 56-d pocket vector DO NOT EXIST for
these rows and cannot be faked. This arm therefore measures exactly one thing:

    does covalent fine-tuning improve the GENERATOR, with the conditioning channels given null
    input -- i.e. is CovRXN a better analogue model than the prior it started from?

It does NOT measure whether the reaction or pocket channels help. That question is unanswerable on
this benchmark and no result here may be quoted as evidence either way.

WHY ZEROS AND NOT channels-off. The arms were TRAINED with the channels present, so their decoder
weights were shaped alongside a live channel; instantiating them with use_rxn=False would drop
real parameters and load a different model (and `gen_mol2mol_baseline`'s assert would fire, which
is how this was caught rather than silently mis-measured). Keeping the channels and feeding zeros
is the faithful "no information" condition for a model that HAS the machinery.

THE ZERO-INPUT IS NOT NECESSARILY A ZERO CONTRIBUTION, and the check is printed rather than
assumed: if the channel encoder has a bias, a zero vector still yields a constant offset. The
script measures the actual channel output on a zero input and says so, so the reader knows whether
"nulled" means silent or merely constant.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'stage0'))
import train_covrxn as T                                            # noqa: E402
# THE v3 CLASS, not the v2 one. The ABL_* checkpoints were trained by train_covrxn3.py and carry a
# FusionBlock and an aux head (`fuse.*`, `log_var`) that CovRXN has no home for: instantiating the
# v2 class dropped 37 trained tensors and would have measured a partially-loaded model. Caught by
# running ONE case and reading the load report instead of asserting it away.
from train_covrxn3 import CovRXN3                                   # noqa: E402
from generate_covrxn import decode, canon                           # noqa: E402  SAME decode path
from rdkit import RDLogger                                          # noqa: E402
RDLogger.DisableLog('rdApp.*')


def load_arm(path, device):
    if not os.path.exists(path):
        sys.exit('FATAL: checkpoint not found: %r' % path)
    pk = torch.load(path, map_location='cpu', weights_only=False)
    _v = pk['vocabulary']
    vocab = _v if isinstance(_v, T.Vocabulary) else T.Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = T.SMILESTokenizer()
    npm = dict(pk['network_parameter'])
    model = CovRXN3(use_rxn=True, use_pocket=True, **npm)
    miss, unexp = model.load_state_dict(pk['network_state'], strict=False)
    # Reported, not asserted: a trained arm legitimately differs from the prior, and I want to SEE
    # the difference rather than have an assert hide it behind a crash.
    print('  load: %d missing, %d unexpected' % (len(miss), len(unexp)))
    # NOW an assert: with the right class there is no legitimate reason for trained tensors to be
    # homeless, and a silent partial load is precisely the defect this file already hit once.
    assert not unexp, ('checkpoint carries %d weights this class cannot hold: %s -- wrong '
                       'architecture, refusing to measure a partially-loaded model'
                       % (len(unexp), unexp[:5]))
    if miss:
        print('    missing[:5]:', miss[:5])
    if unexp:
        print('    unexpected[:5]:', unexp[:5])
    model.to(device).eval()
    return model, vocab, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--arm', default='COVRXN')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--temp', type=float, default=0.7)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seed', type=int, default=20260922)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    if a.k > 1 and a.temp <= 0:
        sys.exit('FATAL: --k %d with --temp 0 returns k IDENTICAL greedy decodes.' % a.k)

    rows = [json.loads(l) for l in open(a.data)]
    print('rows %d | k %d | temp %.2f | ckpt %s' % (len(rows), a.k, a.temp, a.ckpt))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    model, vocab, tok = load_arm(a.ckpt, a.device)

    # Is the nulled channel SILENT or merely CONSTANT? Measured, printed, never assumed.
    with torch.no_grad():
        zr1 = torch.zeros(1, T.RXN_DIM, device=a.device)
        zp1 = torch.zeros(1, T.POCKET_DIM, device=a.device)
        for name, enc, z in (('rxn', getattr(model, 'rxn_enc', None), zr1),
                             ('pocket', getattr(model, 'pocket_enc', None), zp1)):
            if enc is None:
                print('  channel %-7s ABSENT' % name); continue
            try:
                o = enc(z)
                o = o[0] if isinstance(o, (tuple, list)) else o
                print('  channel %-7s on ZERO input: |out| = %.6g  -> %s'
                      % (name, float(o.abs().max()),
                         'SILENT' if float(o.abs().max()) < 1e-8 else 'CONSTANT, not silent'))
            except Exception as e:
                print('  channel %-7s probe failed (%s) -- treat "nulled" as UNVERIFIED'
                      % (name, type(e).__name__))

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
        print('  draw %d/%d done' % (j + 1, a.k), flush=True)

    recs = [{'input': r['hit'], 'ref': r['analogue'], 'protein': r.get('program'),
             'gen_smiles_k': gs, 'canon_k': [canon(g) for g in gs]}
            for r, gs in zip(rows, gens)]
    nv = sum(1 for r in recs if any(r['canon_k']))
    print('rows with >=1 parseable generation: %d/%d (%.1f%%)'
          % (nv, len(recs), 100.0 * nv / max(len(recs), 1)))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump({'summary': {'arm': a.arm, 'ckpt': a.ckpt, 'data': a.data, 'k': a.k,
                           'temp': a.temp, 'seeds': seeds, 'n': len(recs),
                           'SCOPE': 'conditioning channels fed ZEROS -- says nothing about '
                                    'whether the rxn/pocket channels help'},
               'records': recs}, open(a.out, 'w'), indent=1)
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
