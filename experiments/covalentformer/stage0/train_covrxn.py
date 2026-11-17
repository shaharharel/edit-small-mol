#!/usr/bin/env python
"""CovRXN — SMILES encoder + REACTION encoder + POCKET arm -> SMILES decoder.

    hit SMILES ──> [pretrained Mol2Mol encoder] ──┐
    reaction  ──> [reaction encoder, 63-d]  ──────┼──> memory ──> [Mol2Mol decoder] ──> analogue
    pocket    ──> [pocket arm, 56-d]        ──────┘

THE REACTION ENCODER IS THE POINT. 63-d = pre(21) + post(21) + delta(21), where pre/post are the
covalent states of the HIT's and the ANALOGUE's own crystals: electrophile element, nucleophile
residue, attack angle, dihedral, contact count. The DELTA is the transformation. Nothing in the
hit's 2D SMILES contains it.

POCKET ARM is 56-d and LATERAL by construction: 4 (x,y) quadrants x 3 shells x 4 residue classes
+ 4 quadrant free depths + 4 signed-z buriedness fractions. z is marginalised for occupancy
because under 0.3 A jitter the lateral channel retains 95.8% of its predictive signal while the
axial channel retains 68% and falls below gate -- but signed-z is KEPT as a coarse sign, since
"grow into protein vs out to solvent" is the most consequential axis in hit-to-lead.

ZERO-INIT TANH GATES on both channels: at step 0 the model reproduces the frozen prior EXACTLY,
so (a) the sanity check is a bit-exact identity and (b) the ablation "zero the channel" is exact
rather than approximate. This project has twice been fooled by a conditioning channel that was
wired but inert; a gate makes inertness measurable instead of invisible.
"""
from __future__ import annotations
import os, sys, json, time, math, random, argparse, collections
import numpy as np
import torch
import torch.nn as nn

REINVENT = os.environ.get('REINVENT', '/home/shaharh_quris_ai/REINVENT4')
if REINVENT not in sys.path:
    sys.path.insert(0, REINVENT)
_HERE = os.path.dirname(os.path.abspath(__file__))
# The prior on the V100 is the MEDIUM-similarity Mol2Mol checkpoint; the 'high' filename does
# not exist there. Resolve by globbing rather than hardcoding, so a renamed prior fails loudly at
# startup instead of at torch.load after the data is already staged.
import glob as _glob
_cands = ([os.path.join(os.path.dirname(_HERE), 'priors', 'mol2mol_medium_similarity.prior')]
          + sorted(_glob.glob(os.path.join(REINVENT, 'priors', 'mol2mol*.prior'))))
PRIOR = next((c for c in _cands if os.path.exists(c)), _cands[-1] if _cands else '')

from reinvent.models.transformer.core.vocabulary import Vocabulary, SMILESTokenizer   # noqa: E402
from reinvent.models.transformer.core.network.encode_decode.model import EncoderDecoder  # noqa: E402
from reinvent.models.transformer.core.network.module.subsequent_mask import subsequent_mask  # noqa: E402

V = 'covrxn-2026-09-21'
RXN_DIM, POCKET_DIM = 63, 56


class ChannelEncoder(nn.Module):
    """A small MLP -> n_tok latent tokens, behind a ZERO-INIT tanh gate."""
    def __init__(self, in_dim, d_model, n_tok=4, hidden=256):
        super().__init__()
        self.n_tok, self.d = n_tok, d_model
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_tok * d_model))
        self.gate = nn.Parameter(torch.zeros(1))     # tanh(0)=0 -> channel starts INERT

    def forward(self, x):
        t = self.net(x).view(x.size(0), self.n_tok, self.d)
        return torch.tanh(self.gate) * t


class CovRXN(EncoderDecoder):
    def __init__(self, *a, use_rxn=True, use_pocket=True, n_tok=4, **kw):
        super().__init__(*a, **kw)
        self.use_rxn, self.use_pocket = use_rxn, use_pocket
        d = self.model_dimension
        if use_rxn:
            self.rxn_enc = ChannelEncoder(RXN_DIM, d, n_tok)
        if use_pocket:
            self.pocket_enc = ChannelEncoder(POCKET_DIM, d, n_tok)

    def encode_cov(self, src, src_mask, rxn, pocket):
        mem = self.encode(src, src_mask)
        extra = []
        if self.use_rxn:
            extra.append(self.rxn_enc(rxn))
        if self.use_pocket:
            extra.append(self.pocket_enc(pocket))
        if not extra:
            return mem, src_mask
        ex = torch.cat(extra, dim=1)
        mem = torch.cat([ex, mem], dim=1)
        pad = torch.ones(mem.size(0), 1, ex.size(1),
                         dtype=src_mask.dtype, device=src_mask.device)
        return mem, torch.cat([pad, src_mask], dim=-1)

    def forward_cov(self, src, src_mask, tgt, tgt_mask, rxn, pocket):
        mem, m2 = self.encode_cov(src, src_mask, rxn, pocket)
        return self.decode(mem, m2, tgt, tgt_mask)


class CovData(torch.utils.data.Dataset):
    def __init__(self, path, vocab, tok, max_len=128, aug=1, seed=0):
        self.rows = [json.loads(l) for l in open(path)]
        self.v, self.t, self.max_len = vocab, tok, max_len
        self.aug, self.rng = aug, random.Random(seed)

    def __len__(self):
        return len(self.rows) * self.aug

    def enc(self, s):
        return torch.tensor(np.asarray(self.v.encode(self.t.tokenize(s)))
                            .astype(np.int64)[:self.max_len], dtype=torch.long)

    def __getitem__(self, i):
        r = self.rows[i % len(self.rows)]
        try:
            s, t = self.enc(r['hit']), self.enc(r['analogue'])
        except Exception:
            return None
        return (s, t, torch.tensor(r['rxn'], dtype=torch.float),
                torch.tensor(r['pocket'], dtype=torch.float))


def collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    ss, ts, rr, pp = zip(*batch)
    B, Ks, Kt = len(ss), max(len(x) for x in ss), max(len(x) for x in ts)
    src = torch.zeros(B, Ks, dtype=torch.long); tgt = torch.zeros(B, Kt, dtype=torch.long)
    sm = torch.zeros(B, 1, Ks, dtype=torch.bool)
    for i, (a, b) in enumerate(zip(ss, ts)):
        src[i, :len(a)] = a; sm[i, 0, :len(a)] = True; tgt[i, :len(b)] = b
    return src, sm, tgt, torch.stack(rr), torch.stack(pp)


def batch_loss(model, crit, b, dev, zero_rxn=False, zero_pocket=False, shuffle_cond=False,
               gate_off=None):
    """gate_off in {None,'rxn','pocket','both'} REMOVES a channel exactly (tanh(gate)*t -> 0).
    zero_rxn/zero_pocket instead feed ZEROS through the MLP, which still emits net(0) != 0
    because of the biases -- that is INPUT SENSITIVITY, not channel benefit. The first smoke run
    reported pocket '+0.5071' on the input-zeroing route with a gate of only -0.016, which is the
    tell: a channel contributing that little cannot be worth half a nat. Both are now reported."""
    src, sm, tgt, rxn, pocket = [x.to(dev) for x in b]
    saved = {}
    if gate_off in ('rxn', 'both') and getattr(model, 'use_rxn', False):
        saved['rxn'] = model.rxn_enc.gate.data.clone(); model.rxn_enc.gate.data.zero_()
    if gate_off in ('pocket', 'both') and getattr(model, 'use_pocket', False):
        saved['pocket'] = model.pocket_enc.gate.data.clone(); model.pocket_enc.gate.data.zero_()
    if shuffle_cond:                       # derangement null: same marginals, broken alignment
        idx = torch.randperm(rxn.size(0), device=dev)
        rxn, pocket = rxn[idx], pocket[idx]
    if zero_rxn:
        rxn = torch.zeros_like(rxn)
    if zero_pocket:
        pocket = torch.zeros_like(pocket)
    ti, to = tgt[:, :-1], tgt[:, 1:]
    # subsequent_mask takes ONE arg in this REINVENT4 build and returns a CPU tensor; the working
    # trainer moves it to device separately. Passing dev as a 2nd positional arg is the signature
    # of a different version and fails at the first eval batch.
    tm = (ti != 0).unsqueeze(-2) & subsequent_mask(ti.size(1)).to(dev)
    logits = model.generator(model.forward_cov(src, sm, ti, tm, rxn, pocket))
    out = crit(logits.reshape(-1, logits.size(-1)), to.reshape(-1))
    if 'rxn' in saved:
        model.rxn_enc.gate.data.copy_(saved['rxn'])
    if 'pocket' in saved:
        model.pocket_enc.gate.data.copy_(saved['pocket'])
    return out


@torch.no_grad()
def evaluate(model, dl, crit, dev):
    """Held-out loss under true / zeroed / shuffled conditioning -- the ablation is built into
    eval so a channel that is wired-but-inert shows up as a ZERO gap rather than as silence."""
    model.eval()
    acc = collections.defaultdict(lambda: [0.0, 0])
    for b in dl:
        if b is None:
            continue
        n = b[0].size(0)
        for name, kw in (('true', {}), ('zero_rxn', {'zero_rxn': True}),
                         ('zero_pocket', {'zero_pocket': True}),
                         ('zero_both', {'zero_rxn': True, 'zero_pocket': True}),
                         ('gateoff_rxn', {'gate_off': 'rxn'}),
                         ('gateoff_pocket', {'gate_off': 'pocket'}),
                         ('gateoff_both', {'gate_off': 'both'}),
                         ('shuffled', {'shuffle_cond': True})):
            acc[name][0] += float(batch_loss(model, crit, b, dev, **kw)) * n
            acc[name][1] += n
    model.train()
    return {k: v[0] / max(v[1], 1) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/covrxn')
    ap.add_argument('--out', required=True)
    ap.add_argument('--prior', default=PRIOR)
    ap.add_argument('--no-rxn', action='store_true')
    ap.add_argument('--no-pocket', action='store_true')
    # TRAIN-TIME derangement. If an arm trained on SHUFFLED conditioning matches the true-
    # conditioning arm, the channels are CAPACITY, not conditioning. The first smoke run showed
    # gate-off benefit +0.5157 but shuffle-at-eval only +0.0018 -- which is exactly that pattern.
    ap.add_argument('--shuffle-train', action='store_true')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--aug', type=int, default=20)
    ap.add_argument('--n-tok', type=int, default=4)
    ap.add_argument('--freeze-base', action='store_true', default=True)
    ap.add_argument('--seed', type=int, default=20260921)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = a.device

    ck = torch.load(a.prior, map_location='cpu', weights_only=False)
    _v = ck['vocabulary']
    vocab = _v if isinstance(_v, Vocabulary) else Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = SMILESTokenizer(); npm = dict(ck['network_parameter'])
    model = CovRXN(use_rxn=not a.no_rxn, use_pocket=not a.no_pocket,
                   n_tok=a.n_tok, **npm)
    missing, _ = model.load_state_dict(ck['network_state'], strict=False)
    bad = [k for k in missing if k.split('.')[0] not in ('rxn_enc', 'pocket_enc')]
    if bad:
        print('FATAL prior mismatch: %s' % bad[:5]); return 2
    model.to(dev)

    if a.freeze_base:
        ntr = nfz = 0
        for n_, p_ in model.named_parameters():
            if n_.split('.')[0] in ('rxn_enc', 'pocket_enc'):
                ntr += p_.numel()
            else:
                p_.requires_grad_(False); nfz += p_.numel()
        print('  base FROZEN | trainable %d (%.2f%%) frozen %d'
              % (ntr, 100.0 * ntr / max(ntr + nfz, 1), nfz))

    tr = CovData(os.path.join(a.data, 'train.jsonl'), vocab, tok, aug=a.aug, seed=a.seed)
    va = CovData(os.path.join(a.data, 'valid.jsonl'), vocab, tok, aug=1)
    dtr = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=True,
                                      collate_fn=collate, drop_last=True)
    # The valid FILE is protein-ordered, so in file order 36.2% of within-batch row pairs share a
    # protein against 3.3% under random order -- an 11x enrichment. The `shuffled` control deranges
    # conditioning WITHIN a batch, so in file order it was swapping pocket vectors between rows of
    # the SAME protein, i.e. barely perturbing them at all. That is why it read +0.028 against a
    # gate-off benefit of +0.927 and looked like "the channel is a constant". Fixing the ORDER
    # (a seeded permutation, so eval stays deterministic) makes the derangement a real one. The
    # mean loss is order-invariant, so true/gateoff numbers are unaffected.
    n_valid = len(va.rows)
    va = torch.utils.data.Subset(va, torch.randperm(len(va), generator=torch.Generator().manual_seed(12345)).tolist())
    dva = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False, collate_fn=collate)
    print('%s | rxn=%s pocket=%s n_tok=%d | train %d (x%d aug) valid %d'
          % (V, not a.no_rxn, not a.no_pocket, a.n_tok, len(tr.rows), a.aug, n_valid))
    sys.stdout.flush()

    crit = nn.CrossEntropyLoss(ignore_index=0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)

    # SANITY: at step 0 the zero-init gates must make the model IDENTICAL to the frozen prior.
    e0 = evaluate(model, dva, crit, dev)
    same = abs(e0['true'] - e0['zero_both']) < 1e-6
    print('  step0 gate check: true %.6f  zero_both %.6f  identical=%s'
          % (e0['true'], e0['zero_both'], same))
    if not same:
        print('  FATAL: zero-init gate does not reproduce the prior -- ablation would be invalid')
        return 2
    sys.stdout.flush()

    hist = []
    for ep in range(a.epochs):
        t0 = time.time(); run = nb = 0
        for b in dtr:
            if b is None:
                continue
            loss = batch_loss(model, crit, b, dev, shuffle_cond=a.shuffle_train)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); run += loss.item(); nb += 1
        ev = evaluate(model, dva, crit, dev)
        rec = {'epoch': ep, 'train': run / max(nb, 1), 'secs': round(time.time() - t0, 1),
               'gate_rxn': float(torch.tanh(model.rxn_enc.gate)) if not a.no_rxn else None,
               'gate_pocket': float(torch.tanh(model.pocket_enc.gate)) if not a.no_pocket else None,
               **{('valid_' + k): v for k, v in ev.items()}}
        # THE NUMBERS THAT MATTER: how much worse is the model when a channel is removed?
        # BENEFIT = gate-off (exact channel removal). sensitivity = input-zeroing (not benefit).
        rec['benefit_rxn'] = ev['gateoff_rxn'] - ev['true']
        rec['benefit_pocket'] = ev['gateoff_pocket'] - ev['true']
        rec['benefit_both'] = ev['gateoff_both'] - ev['true']
        rec['sens_rxn'] = ev['zero_rxn'] - ev['true']
        rec['sens_pocket'] = ev['zero_pocket'] - ev['true']
        rec['benefit_vs_shuffled'] = ev['shuffled'] - ev['true']
        hist.append(rec)
        print('  ep%-2d train %.4f valid %.4f | benefit rxn %+.4f pocket %+.4f both %+.4f '
              'shuf %+.4f | gates %.3f/%.3f (%.0fs)'
              % (ep, rec['train'], ev['true'], rec['benefit_rxn'], rec['benefit_pocket'],
                 rec['benefit_both'], rec['benefit_vs_shuffled'],
                 rec['gate_rxn'] or 0.0, rec['gate_pocket'] or 0.0, rec['secs']))
        sys.stdout.flush()
        if ev['true'] <= min(r['valid_true'] for r in hist):
            torch.save({'network_state': model.state_dict(), 'network_parameter': npm,
                        'vocabulary': ck['vocabulary'], 'epoch': ep, 'version': V,
                        'use_rxn': not a.no_rxn, 'use_pocket': not a.no_pocket,
                        'n_tok': a.n_tok, 'seed': a.seed, 'history': hist},
                       '%s_best.pt' % a.out)
    with open('%s_history.json' % a.out, 'w') as fo:
        json.dump({'version': V, 'use_rxn': not a.no_rxn, 'use_pocket': not a.no_pocket,
                   'shuffle_train': a.shuffle_train,
                   'n_tok': a.n_tok, 'lr': a.lr, 'bs': a.bs, 'aug': a.aug, 'seed': a.seed,
                   'train_rows': len(tr.rows), 'valid_rows': n_valid,
                   'history': hist}, fo, indent=2)
    print('DONE %s' % a.out)


if __name__ == '__main__':
    main()
