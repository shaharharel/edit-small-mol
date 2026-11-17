#!/usr/bin/env python
"""Generate molecules from a CovRXN arm under TRUE vs DERANGED conditioning.

WHY THIS TEST, AND WHY THIS FORM. Every CovRXN number so far is a held-out LOSS, and on
de-leaked rows the loss says real conditioning is worth -0.000584 against a model TRAINED on
deranged conditioning -- 3.4x below the ~0.002 device noise floor, i.e. a clean null. Loss
nulls are easy to wave away ("the channel is used, just not for likelihood"), so this asks the
question the architecture actually claims to answer: does the conditioning change the MOLECULE?

THE CONTRAST IS EXACT. For each hit we decode TWICE from the SAME checkpoint with the SAME
seed, once with its own conditioning vectors and once with another row's. Hit, seed, decoding
schedule and weights are all held fixed, so the only difference is the conditioning. No matched
control model is needed and none of the estimator straddles that cost this project repeatedly
can arise -- it is one model, one set of rows, one seed.

PRIMARY READOUT: CHANGE RATE = fraction of hits whose generated SMILES DIFFERS between the two
conditionings, after canonicalisation. A channel that steers generation must move this well
above 0. A channel that is decorative leaves it near 0. There is no null-is-0.5 trap here: the
null is literally zero change, because identical inputs give identical outputs.

The derangement is a FIXED SHIFT (row i gets row i+1's conditioning), not a random permutation,
so it is reproducible from the seed alone and every row is guaranteed a different partner --
a random permutation leaves ~1/n rows paired with themselves, which would silently dilute the
change rate.

Greedy decoding by default: sampling noise would show up as "change" even with an inert
channel, which is exactly the false positive this test exists to avoid. --temp>0 enables
multinomial sampling for the cohort-quality panel, where diversity is wanted.
"""
from __future__ import annotations
import os, sys, json, glob, argparse, random, collections
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_covrxn as T                                            # noqa: E402
from train_covrxn import CovRXN, CovData                            # noqa: E402
from rdkit import Chem, RDLogger                                    # noqa: E402
RDLogger.DisableLog('rdApp.*')


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


@torch.no_grad()
def decode(model, vocab, tok, rows, rxn, pocket, dev, max_len=128, temp=0.0, seed=0):
    """Batch greedy/multinomial decode. Returns one SMILES string per row."""
    torch.manual_seed(seed)
    enc = [np.asarray(vocab.encode(tok.tokenize(r['hit']))).astype(np.int64)[:max_len]
           for r in rows]
    B, K = len(enc), max(len(e) for e in enc)
    src = torch.zeros(B, K, dtype=torch.long)
    sm = torch.zeros(B, 1, K, dtype=torch.bool)
    for i, e in enumerate(enc):
        src[i, :len(e)] = torch.tensor(e); sm[i, 0, :len(e)] = True
    src, sm = src.to(dev), sm.to(dev)
    if hasattr(model, 'trunk'):                      # CovRXN3: cross-attention fusion
        mem, m2, _kp, _cf, _at, _ax = model.trunk(src, sm, rxn.to(dev), pocket.to(dev))
    else:                                            # CovRXN / CovRXN2: appended tokens
        mem, m2 = model.encode_cov(src, sm, rxn.to(dev), pocket.to(dev))

    start = vocab['^'] if '^' in vocab.tokens() else 1
    end = vocab['$'] if '$' in vocab.tokens() else 2
    ys = torch.full((B, 1), start, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    for _ in range(max_len - 1):
        # Must match training EXACTLY: batch_loss builds (ti != 0).unsqueeze(-2) & subsequent_mask.
        # With only subsequent_mask the decoder emitted '$' at step 0 for every row and validity
        # was 0.0%; with the padding term it decodes normally.
        tm = (ys != 0).unsqueeze(-2) & T.subsequent_mask(ys.size(1)).to(dev)
        logits = model.generator(model.decode(mem, m2, ys, tm))[:, -1, :]
        if temp > 0:
            nxt = torch.multinomial(torch.softmax(logits / temp, -1), 1).squeeze(1)
        else:
            nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, 0), nxt)
        ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
        done = done | (nxt == end)
        if bool(done.all()):
            break
    out = []
    for i in range(B):
        toks = []
        for t_ in ys[i, 1:].tolist():
            if t_ in (0, end):
                break
            toks.append(t_)
        try:
            # vocab.decode returns a LIST OF TOKENS in this REINVENT build, not a string.
            d = vocab.decode(toks)
            out.append(''.join(d) if isinstance(d, (list, tuple)) else str(d).replace(' ', ''))
        except Exception:
            out.append('')
    return out



def _global_partners(rows, seed=0):
    """Partner for every row, chosen across the WHOLE split, preferring a different protein.

    Guarantees no row keeps its own conditioning VECTOR (not merely its own index): two distinct
    rows of the same protein frequently carry an identical pocket vector, so index-inequality is
    not enough and was exactly what the chunk-local roll got wrong."""
    rng = random.Random(seed)
    n = len(rows)
    order = list(range(n))
    part = [None] * n
    for i in range(n):
        cands = [j for j in order
                 if rows[j]['protein'] != rows[i]['protein']
                 and rows[j]['pocket'] != rows[i]['pocket']]
        if not cands:                      # singleton protein pathologies: fall back on vector
            cands = [j for j in order if rows[j]['pocket'] != rows[i]['pocket']]
        part[i] = rng.choice(cands)
    return part


def load_model(ckpt_path, device, prior=None):
    """Rebuild a CovRXN/2/3 model FROM ITS WEIGHTS, plus the prior's vocabulary and tokenizer.

    Extracted from main() so the ZAP70 harness (stage1/gen_zap70_covrxn.py) loads checkpoints
    through the SAME code path rather than a second copy of it. Every branch here was paid for by
    a real failure -- the unset-$REINVENT IndexError, the v2 aux head landing in `unexpected`, the
    three v2 head variants, the unconditioned baseline with no channel to derive n_tok from -- and
    a duplicate would have had to rediscover all of them. #157 is the standing reminder that a
    refactor claimed in a comment and not performed is worse than no refactor, so this one is a
    real extraction: main() calls it and holds no copy.

    Returns (model, vocab, tok, use_rxn, use_pocket).
    """
    # The glob below searches $REINVENT, which is UNSET on both boxes -- so it searched '.',
    # matched nothing, and died on [0] with a bare IndexError that names neither the variable
    # nor the path it wanted. Fall back to the same constant every other script in the build
    # already resolves (train_covrxn.PRIOR), and FAIL LOUDLY if even that is absent.
    if not prior:
        cands = sorted(glob.glob(os.path.join(
            os.environ.get('REINVENT', '.'), '**', 'mol2mol_*_similarity.prior'), recursive=True))
        prior = cands[0] if cands else getattr(T, 'PRIOR', None)
    if not prior or not os.path.exists(prior):
        sys.exit('FATAL: no Mol2Mol prior found. $REINVENT=%r, train_covrxn.PRIOR=%r. '
                 'Pass --prior explicitly.' % (os.environ.get('REINVENT'), getattr(T, 'PRIOR', None)))
    pk = torch.load(prior, map_location='cpu', weights_only=False)
    _v = pk['vocabulary']
    vocab = _v if isinstance(_v, T.Vocabulary) else T.Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = T.SMILESTokenizer()

    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd, npm = ck['network_state'], dict(ck['network_parameter'])
    use_rxn = any(k.startswith('rxn_enc.') for k in sd)
    use_pocket = any(k.startswith('pocket_enc.') for k in sd)
    # An UNCONDITIONED checkpoint (the plan-item-1 baseline cov_none) has NEITHER channel, so
    # deriving n_tok from one of them raises KeyError. n_tok is unused when there is no channel.
    if use_rxn or use_pocket:
        n_tok = int((sd['rxn_enc.net.4.bias'] if use_rxn else
                     sd['pocket_enc.net.4.bias']).numel() // npm['model_dimension'])
    else:
        n_tok = 4
    # HARNESS SELF-CHECK, free of charge: a model with no conditioning input CANNOT respond to a
    # deranged one, so its change rate must be EXACTLY 0.0%. Anything else means the true and
    # deranged passes are not actually running the same model, and every change rate on the books
    # would be suspect.
    if not (use_rxn or use_pocket):
        print('  UNCONDITIONED checkpoint -- change rate MUST come out 0.0%; any other value '
              'indicts the harness, not the model')
    # v2 checkpoints carry an aux.* head. Loading one into the v1 class puts those keys in
    # `unexpected` and the assert below fires -- so generation on every v2 arm would have died
    # at the moment it was needed. Pick the class from the WEIGHTS, not from an argument.
    is_v3 = any(k.startswith('fuse.') for k in sd)
    is_v2 = (not is_v3) and any(k.startswith('aux.') for k in sd)
    aux_lin = aux_raw = False
    if is_v3:
        from train_covrxn3 import CovRXN3
        # v3's head shape is fixed (linear over [pooled mem, pooled cond, (fp)]); --use-fp is the
        # only variant and it is visible as fp_proj.* in the weights.
        use_fp = any(k.startswith('fp_proj.') for k in sd)
        heads = 4
        model = CovRXN3(use_rxn=use_rxn, use_pocket=use_pocket, n_tok=n_tok,
                        heads=heads, use_fp=use_fp, **npm)
    elif is_v2:
        from train_covrxn2 import CovRXN2
        # READ THE HEAD SHAPE FROM THE WEIGHTS. v2 grew three head variants (2-layer MLP, linear,
        # ungated raw-pocket) and a sampler that assumes one of them silently fails on the other
        # two -- which is exactly what killed the first full sampling sweep.
        aux_lin = 'aux.weight' in sd
        aux_drop = 0.5 if 'aux.1.weight' in sd else 0.0
        aux_raw = 'pk_raw.weight' in sd
        model = CovRXN2(use_rxn=use_rxn, use_pocket=use_pocket, n_tok=n_tok,
                        aux_linear=aux_lin, aux_drop=aux_drop, aux_raw_pocket=aux_raw, **npm)
    else:
        model = CovRXN(use_rxn=use_rxn, use_pocket=use_pocket, n_tok=n_tok, **npm)
    miss, unexp = model.load_state_dict(sd, strict=False)
    assert not unexp, unexp[:5]
    print('  checkpoint class: %s' % ('CovRXN3 (cross-attention fusion)' if is_v3 else
          (('CovRXN2 aux=%s raw_pocket=%s' % ('linear' if aux_lin else 'mlp', aux_raw))
           if is_v2 else 'CovRXN')))
    model.to(device).eval()
    print('ckpt %s | rxn=%s pocket=%s n_tok=%d' % (ckpt_path, use_rxn, use_pocket, n_tok))
    return model, vocab, tok, use_rxn, use_pocket


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', default='data/covrxn_clean')
    ap.add_argument('--split', default='test')
    ap.add_argument('--prior', default=None)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=20260921)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)

    model, vocab, tok, use_rxn, use_pocket = load_model(a.ckpt, a.device, a.prior)

    rows = [json.loads(l) for l in open(os.path.join(a.data, a.split + '.jsonl'))]
    trn = {json.loads(l)['analogue'] for l in open(os.path.join(a.data, 'train.jsonl'))}
    print('  %s rows %d  (data=%s)' % (a.split, len(rows), a.data))

    # GLOBAL, PROTEIN-AWARE DERANGEMENT. The first version rolled WITHIN each bs=64 chunk, and
    # the test file is protein-ordered, so 81.1% of partners shared the row's own protein and
    # 46.8% of rows received a pocket vector BYTE-IDENTICAL to their own -- the pocket is derived
    # from the hit complex, so a same-protein partner often IS the same pocket. Half of
    # pocket_only's "deranged" rows were therefore never deranged, and every change rate was a
    # lower bound. This is the same defect that made the loss shuffle-control a near no-op, and
    # I reintroduced it here. Partners are now chosen across the WHOLE split, preferring a
    # DIFFERENT protein, and the result is asserted before any decoding happens.
    part = _global_partners(rows, seed=a.seed)
    bad_p = sum(1 for i, j in enumerate(part) if rows[j]['protein'] == rows[i]['protein'])
    bad_v = sum(1 for i, j in enumerate(part) if rows[j]['pocket'] == rows[i]['pocket'])
    print('  derangement: same-protein partners %d/%d (%.1f%%), identical-pocket %d (%.1f%%)'
          % (bad_p, len(rows), 100.0 * bad_p / len(rows), bad_v, 100.0 * bad_v / len(rows)))
    assert bad_v == 0, 'derangement left %d rows with their own pocket vector' % bad_v

    recs = []
    for i0 in range(0, len(rows), a.bs):
        chunk = rows[i0:i0 + a.bs]
        prt = [rows[part[i0 + k]] for k in range(len(chunk))]
        rxn = torch.tensor([r['rxn'] for r in chunk], dtype=torch.float)
        pk_ = torch.tensor([r['pocket'] for r in chunk], dtype=torch.float)
        rxn_d = torch.tensor([r['rxn'] for r in prt], dtype=torch.float)
        pk_d = torch.tensor([r['pocket'] for r in prt], dtype=torch.float)
        idx = None
        gt = decode(model, vocab, tok, chunk, rxn, pk_, a.device, temp=a.temp, seed=a.seed)
        gd = decode(model, vocab, tok, chunk, rxn_d, pk_d, a.device,
                    temp=a.temp, seed=a.seed)
        for r, t_, d_ in zip(chunk, gt, gd):
            recs.append({'hit': r['hit'], 'analogue': r['analogue'], 'protein': r.get('protein'),
                         'op': r.get('op'), 'gen_true': t_, 'gen_deranged': d_,
                         'canon_true': canon(t_), 'canon_deranged': canon(d_)})

    n = len(recs)
    valid = [r for r in recs if r['canon_true']]
    both = [r for r in recs if r['canon_true'] and r['canon_deranged']]
    changed = [r for r in both if r['canon_true'] != r['canon_deranged']]
    copied = [r for r in valid if r['canon_true'] == canon(r['hit'])]
    novel = [r for r in valid if r['canon_true'] not in trn]
    uniq = len({r['canon_true'] for r in valid})
    print('\n  rows %d | valid %d (%.1f%%) | both-valid %d' % (n, len(valid),
          100.0 * len(valid) / max(n, 1), len(both)))
    print('  CHANGE RATE (true vs deranged conditioning) %d/%d = %.1f%%'
          % (len(changed), len(both), 100.0 * len(changed) / max(len(both), 1)))
    print('  copied-the-hit %.1f%% | unique %d | novel-vs-train %.1f%%'
          % (100.0 * len(copied) / max(len(valid), 1), uniq,
             100.0 * len(novel) / max(len(valid), 1)))
    per = collections.Counter(r['protein'] for r in changed)
    summ = {'ckpt': a.ckpt, 'data': a.data, 'split': a.split, 'temp': a.temp, 'seed': a.seed,
            'n': n, 'n_valid': len(valid), 'n_both_valid': len(both),
            'n_changed': len(changed),
            'change_rate': len(changed) / max(len(both), 1),
            'validity': len(valid) / max(n, 1),
            'copy_rate': len(copied) / max(len(valid), 1),
            'uniqueness': uniq / max(len(valid), 1),
            'novelty': len(novel) / max(len(valid), 1)}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as fo:
        json.dump({'summary': summ, 'records': recs}, fo, indent=1)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
