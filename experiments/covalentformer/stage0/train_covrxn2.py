#!/usr/bin/env python
"""CovRXN v2 — the conditioning is made LOAD-BEARING by an auxiliary task it alone can solve.

WHY v1 FAILED, MEASURED NOT GUESSED. v1's only objective was P(analogue | hit). A pretrained
Mol2Mol prior already models that, so the conditioning channels received gradient only through
their marginal contribution to SMILES likelihood -- which is zero. Measured on the de-leaked
valid set: a model trained on DERANGED conditioning (shufctl 0.813747) TIES the real-conditioning
arm (rxn_only 0.814331); the effect is -0.000583, 3.4x below the ~0.002 device noise floor. The
channels converged to generic capacity, which is why removing one costs ~0.97 nats even in the
noise-trained arm and why the two channels are mutually substitutable.

WHAT CHANGED, AND THE MEASUREMENT THAT JUSTIFIES IT. stage0/gate_aux_post.py asked whether the
POCKET predicts the post-reaction state beyond what the hit's own 2D structure gives. On
protein-disjoint 5-fold logistic regression:
    nucleophile   floor 70.9% | hit alone 81.2% | hit+pocket 91.3%  -> POCKET ADDS +10.2 pt
    electrophile  floor 93.3% | hit alone 93.9% | hit+pocket 92.4%  -> pocket adds -1.5 pt
That split is exactly what chemistry predicts: the ELECTROPHILE is the ligand's own property and
the hit already determines it, while the NUCLEOPHILE is the PROTEIN's and only the pocket knows
it. So the auxiliary task is nucleophile classification and NOTHING ELSE. Adding electrophile
would hand the head a target that is 93.9% solvable from the hit, diluting the gradient with the
2D prior -- the same mistake as conditioning on a field the input already determines.

TWO TRAPS THIS FILE IS BUILT TO AVOID:
 1. THE IDENTITY MAP. The reaction vector is [pre(21), post(21), delta(21)] -- the post state,
    INCLUDING the nucleophile one-hot at indices 6:15 and 27:36, is inside the input. An
    auxiliary head reading the reaction encoder would be predicting its own input and would
    train to ~100% while proving nothing. That is the INTENT failure (H(INTENT|other fields) =
    0.0000) one level up. v2 therefore does NOT use the reaction vector at all: the aux head
    reads POOLED HIT MEMORY + POCKET TOKENS only, and the label is asserted to be absent from
    the head's inputs by construction.
 2. CAPACITY MASQUERADING AS CONDITIONING. Every v2 arm ships with a --shuffle-train control
    that deranges the pocket across rows. If the aux head trains equally well on deranged
    pockets, it has learned the marginal nucleophile distribution, not pocket-conditioned
    chemistry. This is non-negotiable: the v1 conclusion was only reachable because that control
    existed.
"""
from __future__ import annotations
import os, sys, json, glob, math, random, argparse, collections
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_covrxn as T                                              # noqa: E402
from train_covrxn import CovRXN, CovData, collate                     # noqa: E402

NUC = ['CYS', 'SER', 'THR', 'TYR', 'LYS', 'ASP', 'GLU', 'HIS', 'SEC']


def nuc_label(rxn):
    """Nucleophile class from the PRE block (indices 6:15). Used ONLY as a TARGET."""
    b = rxn[6:15]
    return int(np.argmax(b)) if max(b) > 0 else -100        # -100 = ignore_index


class CovRXN2(CovRXN):
    """v1 backbone + an auxiliary nucleophile head fed by HIT MEMORY + POCKET ONLY.

    --aux-fp REPLACES the hit half with an ECFP4 FINGERPRINT. The measured motivation: a plain
    logistic regression on ECFP4 with NO POCKET reaches 81.2% nucleophile accuracy, while this
    head WITH pocket reaches 74.6%. A head that underperforms a linear probe on strictly less
    information is starved of substrate, not incapable of the task. The suspect is the hit half:
    mean-pooled output of a FROZEN seq2seq encoder, which was never trained to be a molecule
    representation. If swapping it for ECFP4 moves accuracy toward the 91.3% hit+pocket ceiling,
    the gap was representation; if it does not, the architecture is the limit."""

    def __init__(self, *a, n_nuc=len(NUC), aux_fp=0, aux_linear=False, aux_drop=0.0, aux_raw_pocket=False, **kw):
        super().__init__(*a, **kw)
        d = self.model_dimension
        self.aux_fp = aux_fp
        self.aux_raw_pocket = aux_raw_pocket
        if aux_raw_pocket:
            self.pk_raw = nn.Linear(T.POCKET_DIM, d)
        in_dim = (aux_fp if aux_fp else d) + d
        # LayerNorm EACH HALF before concatenation. Pooled encoder states are ~unit scale; the
        # 56-d pocket vector is raw COUNTS (0-60) and free depths in Angstrom. Concatenating them
        # raw into an MLP lets the large-magnitude half dominate the first layer. A logistic
        # regression with L2 is insensitive to this, which is exactly why the linear probe hits
        # 90.6% on the same tensor the head reads at 74.6-79.8%.
        self.ln_hit = nn.LayerNorm(aux_fp if aux_fp else d)
        self.ln_pk = nn.LayerNorm(d)
        # CAPACITY CONTROL. The 2-layer head (134,665 params) drives TRAIN LOSS TO 0.0000 AT
        # EPOCH 1 on 2,360 rows and then learns nothing for seven more epochs while valid climbs.
        # A logistic regression on the IDENTICAL tensor and the IDENTICAL rows reaches 90.6%
        # precisely because L2 stops it memorising. --aux-linear makes the head a single linear
        # layer (the probe's own form); --aux-drop adds dropout to the MLP variant.
        # INDEX STABILITY MATTERS. Inserting nn.Dropout unconditionally renumbers this Sequential
        # from (0=Linear, 2=Linear) to (1=Linear, 4=Linear), which makes every checkpoint written
        # before the change fail to load with an unexpected-key assertion. Dropout modules are
        # added ONLY when they are actually on.
        if aux_linear:
            self.aux = nn.Linear(in_dim, n_nuc)
        elif aux_drop > 0:
            self.aux = nn.Sequential(nn.Dropout(aux_drop), nn.Linear(in_dim, d), nn.GELU(),
                                     nn.Dropout(aux_drop), nn.Linear(d, n_nuc))
        else:
            self.aux = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, n_nuc))

    def aux_logits(self, src, src_mask, pocket, fp=None):
        # THE POCKET REACHES THIS HEAD ONLY THROUGH A ZERO-INIT GATE. ChannelEncoder returns
        # tanh(gate) * t with gate initialised to 0, so at step 0 `pk` is EXACTLY ZERO and stays
        # near zero for as long as that one scalar stays near zero. The head therefore learns to
        # solve the task from the HIT ALONE -- and it lands exactly where a hit-only probe lands:
        # 76-80% trained, vs 77.4% for the frozen-encoder-only probe and 90.7% for encoder+pocket.
        # --aux-raw-pocket gives the head an UNGATED view of the raw 56-d pocket vector, which is
        # the substrate the 90.6% probe used. The generative path keeps its gated tokens
        # untouched, so this changes what the AUX head sees and nothing else.
        """Pool the hit encoder and the pocket tokens. The REACTION VECTOR IS NEVER READ HERE --
        it contains the label at indices 6:15, so using it would be predicting the input."""
        if self.aux_fp:
            hit = fp                                         # ECFP4, no encoder pass at all
        else:
            mem = self.encode(src, src_mask)                 # hit only
            m = src_mask.squeeze(1).unsqueeze(-1).float()
            hit = (mem * m).sum(1) / m.sum(1).clamp(min=1.0)
        pk = self.pk_raw(pocket) if self.aux_raw_pocket else self.pocket_enc(pocket).mean(1)                 # pocket tokens, gated
        return self.aux(torch.cat([self.ln_hit(hit), self.ln_pk(pk)], dim=-1))


def batch_loss2(model, crit, aux_crit, b, dev, lam, shuffle_cond=False, aux_only=False):
    src, sm, tgt, rxn, pocket = [x.to(dev) for x in b]
    y = torch.tensor([nuc_label(r.cpu().numpy()) for r in rxn], dtype=torch.long, device=dev)
    if shuffle_cond:                       # derangement null: pocket loses its row alignment
        idx = torch.randperm(pocket.size(0), device=dev)
        pocket = pocket[idx]
    al = model.aux_logits(src, sm, pocket)
    la = aux_crit(al, y)
    if aux_only:
        return la, la, (al.argmax(-1) == y).float()[y != -100]
    ti, to = tgt[:, :-1], tgt[:, 1:]
    tm = (ti != 0).unsqueeze(-2) & T.subsequent_mask(ti.size(1)).to(dev)
    logits = model.generator(model.forward_cov(src, sm, ti, tm, rxn, pocket))
    lg = crit(logits.reshape(-1, logits.size(-1)), to.reshape(-1))
    return lg + lam * la, la, (al.argmax(-1) == y).float()[y != -100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/covrxn_clean2')
    ap.add_argument('--prior', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--aug', type=int, default=20)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--n-tok', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20260921)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--shuffle-train', action='store_true')
    ap.add_argument('--aux-only', action='store_true')
    ap.add_argument('--aux-lr-mult', type=float, default=1.0)
    ap.add_argument('--aux-linear', action='store_true')
    ap.add_argument('--aux-raw-pocket', action='store_true')
    ap.add_argument('--aux-drop', type=float, default=0.0)
    ap.add_argument('--aux-wd', type=float, default=0.0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = a.device

    prior = a.prior or sorted(glob.glob(os.path.join(
        os.environ.get('REINVENT', '.'), '**', 'mol2mol_*_similarity.prior'), recursive=True))[0]
    ck = torch.load(prior, map_location='cpu', weights_only=False)
    _v = ck['vocabulary']
    vocab = _v if isinstance(_v, T.Vocabulary) else T.Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = T.SMILESTokenizer(); npm = dict(ck['network_parameter'])
    model = CovRXN2(use_rxn=True, use_pocket=True, n_tok=a.n_tok,
                    aux_linear=a.aux_linear, aux_drop=a.aux_drop,
                    aux_raw_pocket=a.aux_raw_pocket, **npm)
    miss, _ = model.load_state_dict(ck['network_state'], strict=False)
    NEWMOD = ('rxn_enc', 'pocket_enc', 'aux', 'ln_hit', 'ln_pk', 'pk_raw')
    bad = [k for k in miss if k.split('.')[0] not in NEWMOD]
    assert not bad, bad[:5]
    model.to(dev)
    ntr = nfz = 0
    for n_, p_ in model.named_parameters():
        if n_.split('.')[0] in NEWMOD:
            ntr += p_.numel()
        else:
            p_.requires_grad_(False); nfz += p_.numel()
    print('  base FROZEN | trainable %d (%.2f%%)' % (ntr, 100.0 * ntr / (ntr + nfz)))

    tr = CovData(os.path.join(a.data, 'train.jsonl'), vocab, tok, aug=a.aug, seed=a.seed)
    va = CovData(os.path.join(a.data, 'valid.jsonl'), vocab, tok, aug=1)
    n_valid = len(va.rows)
    # majority-class floor for the aux task, on the VALID fold, computed from the data itself
    vl = [nuc_label(np.array(r['rxn'])) for r in va.rows]
    cnt = collections.Counter([x for x in vl if x >= 0])
    floor = max(cnt.values()) / max(sum(cnt.values()), 1)
    print('  aux floor (valid majority = %s) %.1f%%'
          % (NUC[cnt.most_common(1)[0][0]], 100 * floor))
    va = torch.utils.data.Subset(va, torch.randperm(
        len(va), generator=torch.Generator().manual_seed(12345)).tolist())
    dtr = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=True, collate_fn=collate,
                                      drop_last=True)
    dva = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False, collate_fn=collate)
    print('%s | lam %.2f aux_only %s shuffle_train %s | train %d valid %d'
          % ('covrxn2', a.lam, a.aux_only, a.shuffle_train, len(tr.rows), n_valid))

    crit = nn.CrossEntropyLoss(ignore_index=0)
    aux_crit = nn.CrossEntropyLoss(ignore_index=-100)
    # Separate param group for the aux head: it only ever sees gradient through lam*la, so at a
    # shared lr it is effectively trained at lam x the nominal rate.
    auxp = [p for n_, p in model.named_parameters()
            if p.requires_grad and n_.split('.')[0] in ('aux', 'ln_hit', 'ln_pk')]
    rest = [p for n_, p in model.named_parameters()
            if p.requires_grad and n_.split('.')[0] not in ('aux', 'ln_hit', 'ln_pk')]
    opt = torch.optim.AdamW([{'params': rest, 'lr': a.lr, 'weight_decay': 0.0},
                             {'params': auxp, 'lr': a.lr * a.aux_lr_mult,
                              'weight_decay': a.aux_wd}])
    print('  aux param group lr x%.1f (%d params)' % (a.aux_lr_mult, sum(p.numel() for p in auxp)))
    hist = []; best = 1e9
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    for ep in range(a.epochs):
        model.train(); tot = n = 0
        for b in dtr:
            if b is None:
                continue
            loss, la, acc = batch_loss2(model, crit, aux_crit, b, dev, a.lam,
                                        shuffle_cond=a.shuffle_train, aux_only=a.aux_only)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); tot += loss.detach().item(); n += 1
        model.eval(); vt = vn = 0.0; accs = []
        with torch.no_grad():
            for b in dva:
                if b is None:
                    continue
                k = b[0].size(0)
                loss, la, acc = batch_loss2(model, crit, aux_crit, b, dev, a.lam,
                                            aux_only=a.aux_only)
                vt += float(loss) * k; vn += k
                if acc.numel():
                    accs.append(acc.mean().item() * acc.numel()); 
        va_loss = vt / max(vn, 1)
        aux_acc = sum(accs) / max(vn, 1)
        gp = float(torch.tanh(model.pocket_enc.gate))
        print('  ep%-2d train %.4f | valid %.4f | gate_pk %+.4f | AUX nuc acc %.1f%% '
              '(floor %.1f%%, %+.1f pt)'
              % (ep, tot / max(n, 1), va_loss, gp, 100 * aux_acc, 100 * floor,
                 100 * (aux_acc - floor)), flush=True)
        hist.append({'epoch': ep, 'train': tot / max(n, 1), 'valid': va_loss,
                     'aux_acc': aux_acc, 'aux_floor': floor})
        if va_loss < best:
            best = va_loss
            torch.save({'network_state': model.state_dict(), 'network_parameter': npm,
                        'vocabulary': vocab}, '%s_best.pt' % a.out)
    json.dump({'args': vars(a), 'aux_floor': floor, 'history': hist},
              open('%s_history.json' % a.out, 'w'), indent=2)
    print('DONE %s' % a.out)


if __name__ == '__main__':
    main()
