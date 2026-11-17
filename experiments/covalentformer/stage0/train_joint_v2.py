#!/usr/bin/env python
"""JOINT v2 — the two things v1 got wrong, plus role.

WHAT v1 DID AND WHY IT WAS NOT A FAIR TEST
------------------------------------------
v1 concluded "joint conditioning is null, 5/5 configs". That conclusion rested on a POOLED
held-out BENEFIT. Recomputing PER PARAM from v1's own recorded `per_param_valid` shows the
pooled number was hiding real structure:

    buried_sasa        +0.0274 +0.0232 -0.0134 +0.0063 +0.0189   4/5 POSITIVE, up to 10x floor
    linker_atom_count  +0.0030 +0.0033 +0.0010 +0.0017 +0.0018   5/5 POSITIVE
    pocket_occupancy   -0.0220 -0.0175 -0.0963 -0.0309 -0.0414   0/5, and it is +0.0052 ALONE

So joint training HELPS two params and actively DAMAGES pocket_occupancy. The pooled mean
(-0.0021) averaged a +0.027 and a -0.096 into "null". Never quote the pooled number again.

FIX 1 — THE DIRECTION VECTOR WAS SHARED ACROSS PARAMS.
v1 used `param_emb(p) + instr_emb(d)` with instr_emb over {SAME,UP,DOWN,CHANGED}. That means
ONE vector for "UP" regardless of whether UP means "more twisted" (planarity) or "more buried
surface" (buried_sasa). Six tasks pull that single vector in six unrelated directions. The
`factorised` config gave the two channels separate memory ROWS but still shared the direction
vector, so it never tested this. v2 uses a single PARAM x DIRECTION table: every (param,
direction) pair gets its OWN embedding, nothing is shared. This is the prime suspect for
pocket_occupancy's reversal.

FIX 2 — ROLE WAS MISSING ENTIRELY.
role is the project's strongest steering result (4 classes, all bracketing baseline, p down to
8e-121) and it was not in the joint pool at all. It is added here as a first-class instruction
with its own 4 direction slots.

FIX 3 — PER-PARAM EVERYTHING.
Held-out loss, both nulls, and BENEFIT are reported PER PARAM at every epoch. A pooled scalar
is still printed but is explicitly labelled as a mix artifact.

MODES
  cond=pairtable  PARAM x DIRECTION table, one fused memory row      (the fix)
  cond=shared     v1 behaviour: param_emb + shared instr_emb         (the control)
  cond=rows       PARAM x DIRECTION table, TWO rows (param, dir)     (row-vs-sum ablation)
  mode=none       no conditioning at all                             (BENEFIT denominator)
"""
from __future__ import annotations
import os, sys, csv, json, time, random, argparse, collections

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_steer_v5 import PRIOR, subsequent_mask                    # noqa: E402
from reinvent.models.transformer.core.vocabulary import Vocabulary, SMILESTokenizer  # noqa: E402
from reinvent.models.transformer.core.network.encode_decode.model import EncoderDecoder  # noqa: E402

V2 = 'joint-v2-2026-09-18'

# Per-param direction vocabularies. These are NOT interchangeable -- acyl_N_motif has no UP,
# role has no UP/DOWN. v1 fed UP to acyl_N_motif, a token it had never seen, which is what
# produced 4,171 "invalid SMILES" that looked like a model result.
DIRS = {
    'warhead_planarity':  ['SAME', 'UP', 'DOWN'],
    'linker_atom_count':  ['SAME', 'UP', 'DOWN'],
    'buried_sasa':        ['SAME', 'UP', 'DOWN'],
    'pocket_occupancy':   ['SAME', 'UP', 'DOWN'],
    'theta_bd':           ['SAME', 'UP', 'DOWN'],
    'acyl_N_motif':       ['SAME', 'CHANGED'],
    'role':               ['EDIT_WARHEAD', 'EDIT_LINKER', 'EDIT_SCAFFOLD', 'EDIT_DECORATION'],
    # COVALENT HIT-TO-LEAD edit grammar (the three fields that survived both the input-entropy
    # gate and the field-vs-field redundancy gate). OP is the primary: P0 = 0.357 on de-leaked
    # test against 6 populated classes. WARHEAD is secondary -- P0 = 0.890 there, because only
    # 11.0% of de-leaked test rows are swaps, so a model that never swaps scores 89%.
    'OP':                 ['GROW', 'TRIM', 'REPLACE', 'LINK_EXTEND', 'LINK_SHORTEN', 'NONE'],
    'WARHEAD':            ['KEEP', 'SWAP'],
}
OPPOSITE = {'UP': 'DOWN', 'DOWN': 'UP', 'SAME': 'SAME', 'CHANGED': 'SAME',
            # COVALENT EDIT GRAMMAR. Without these entries OPPOSITE.get(d,'SAME') returns 'SAME',
            # which is NOT in DIRS['OP'], so JointData2 falls back to `fd = d` -- the "flipped"
            # instruction is the SAME instruction and GAP_flip is structurally 0.0000 rather than
            # measured. That is exactly what the first baseline eval printed for both params, and
            # it would have been read as "the model ignores direction" when nothing was flipped.
            'GROW': 'TRIM', 'TRIM': 'GROW',
            'LINK_EXTEND': 'LINK_SHORTEN', 'LINK_SHORTEN': 'LINK_EXTEND',
            'REPLACE': 'NONE', 'NONE': 'REPLACE',
            'KEEP': 'SWAP', 'SWAP': 'KEEP',
            # role has no natural opposite; the flip null rotates to the NEXT class, which is
            # the honest analogue of "ask for a different thing" for a categorical.
            'EDIT_WARHEAD': 'EDIT_LINKER', 'EDIT_LINKER': 'EDIT_WARHEAD',
            'EDIT_SCAFFOLD': 'EDIT_DECORATION', 'EDIT_DECORATION': 'EDIT_SCAFFOLD'}


def build_vocab(params):
    """Flat (param, direction) -> id. Nothing shared across params."""
    pairs = [(p, d) for p in params for d in DIRS[p]]
    return {pd: i for i, pd in enumerate(pairs)}, pairs


class JointNet2(EncoderDecoder):
    def __init__(self, *a, mode='instr', n_pairs=32, n_params=7, cond='pairtable', **kw):
        super().__init__(*a, **kw)
        self.mode, self.cond = mode, cond
        if mode == 'instr':
            if cond == 'shared':                       # v1 control
                self.param_emb = nn.Embedding(n_params, self.model_dimension)
                self.instr_emb = nn.Embedding(4, self.model_dimension)
            else:                                      # pairtable / rows
                self.pair_emb = nn.Embedding(n_pairs, self.model_dimension)
                if cond == 'rows':
                    self.param_emb = nn.Embedding(n_params, self.model_dimension)

    def encode_cond(self, src, src_mask, cond):
        """cond is (B,3): [pair_id, param_id, shared_dir_id]."""
        mem = self.encode(src, src_mask)
        if self.mode == 'none':
            return mem, src_mask
        if self.cond == 'shared':
            rows = (self.param_emb(cond[:, 1].long()) +
                    self.instr_emb(cond[:, 2].long())).unsqueeze(1)
        elif self.cond == 'rows':
            rows = torch.cat([self.param_emb(cond[:, 1].long()).unsqueeze(1),
                              self.pair_emb(cond[:, 0].long()).unsqueeze(1)], dim=1)
        else:                                          # pairtable
            rows = self.pair_emb(cond[:, 0].long()).unsqueeze(1)
        mem = torch.cat([rows, mem], dim=1)
        pad = torch.ones(mem.size(0), 1, rows.size(1),
                         dtype=src_mask.dtype, device=src_mask.device)
        return mem, torch.cat([pad, src_mask], dim=-1)

    def forward_cond(self, src, src_mask, tgt, tgt_mask, cond):
        mem, m2 = self.encode_cond(src, src_mask, cond)
        return self.decode(mem, m2, tgt, tgt_mask)


SHARED_DIR = {'SAME': 0, 'UP': 1, 'DOWN': 2, 'CHANGED': 3,
              'EDIT_WARHEAD': 0, 'EDIT_LINKER': 1, 'EDIT_SCAFFOLD': 2, 'EDIT_DECORATION': 3}


class JointData2(torch.utils.data.Dataset):
    def __init__(self, path, vocab, tok, pair2i, params, max_len=128, limit=0):
        self.rows = [r for r in csv.DictReader(open(path))
                     if r.get('anchor', '').strip() and r.get('target', '').strip()
                     and (r.get('param'), r.get('instr')) in pair2i]
        if limit:
            self.rows = self.rows[:limit]
        self.v, self.t, self.max_len = vocab, tok, max_len
        self.pair2i = pair2i
        self.p2i = {p: i for i, p in enumerate(params)}

    def __len__(self):
        return len(self.rows)

    def enc(self, s):
        return torch.tensor(np.asarray(self.v.encode(self.t.tokenize(s)))
                            .astype(np.int64)[:self.max_len], dtype=torch.long)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            s, t = self.enc(r['anchor']), self.enc(r['target'])
        except Exception:
            return None
        p, d = r['param'], r['instr']
        fd = OPPOSITE.get(d, 'SAME')
        if (p, fd) not in self.pair2i:                 # param lacks that direction -> hold
            fd = d
        cond = (self.pair2i[(p, d)],  self.p2i[p], SHARED_DIR.get(d, 0))
        flip = (self.pair2i[(p, fd)], self.p2i[p], SHARED_DIR.get(fd, 0))
        return s, t, cond, flip, self.p2i[p]


def collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    ss, ts, cs, fs, ps = zip(*batch)
    B, Ks, Kt = len(ss), max(len(x) for x in ss), max(len(x) for x in ts)
    src = torch.zeros(B, Ks, dtype=torch.long); tgt = torch.zeros(B, Kt, dtype=torch.long)
    sm = torch.zeros(B, 1, Ks, dtype=torch.bool)
    for i, (a, b) in enumerate(zip(ss, ts)):
        src[i, :len(a)] = a; sm[i, 0, :len(a)] = True; tgt[i, :len(b)] = b
    return (src, sm, tgt, torch.tensor(cs, dtype=torch.long),
            torch.tensor(fs, dtype=torch.long), torch.tensor(ps, dtype=torch.long))


def batch_loss(model, crit, src, sm, tgt, cond, dev, reduce=True):
    src, sm, tgt, cond = src.to(dev), sm.to(dev), tgt.to(dev), cond.to(dev)
    ti, to = tgt[:, :-1], tgt[:, 1:]
    tm = (ti != 0).unsqueeze(-2) & subsequent_mask(ti.size(1), dev)
    logits = model.generator(model.forward_cond(src, sm, ti, tm, cond))
    if reduce:
        return crit(logits.reshape(-1, logits.size(-1)), to.reshape(-1))
    per = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                      to.reshape(-1), ignore_index=0, reduction='none')
    per = per.view(to.size(0), -1)
    ntok = (to != 0).sum(1).clamp(min=1)
    return (per.sum(1) / ntok)                          # PER ROW, so per-param is exact


@torch.no_grad()
def evaluate(model, dl, crit, dev, seed, params):
    """PER-PARAM valid / GAP_perm / GAP_flip. Pooled is computed but labelled a mix artifact."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])   # base, perm, flip, n
    for b in dl:
        if b is None:
            continue
        src, sm, tgt, cond, flip, pid = b
        base = batch_loss(model, crit, src, sm, tgt, cond, dev, reduce=False).cpu()
        perm_idx = torch.randperm(cond.size(0), generator=g)
        perm = batch_loss(model, crit, src, sm, tgt, cond[perm_idx], dev, reduce=False).cpu()
        flp = batch_loss(model, crit, src, sm, tgt, flip, dev, reduce=False).cpu()
        for i, p in enumerate(pid.tolist()):
            a = acc[params[p]]
            a[0] += float(base[i]); a[1] += float(perm[i]); a[2] += float(flp[i]); a[3] += 1
    model.train()
    out = {}
    tb = tp = tf = tn = 0.0
    for k, (b_, p_, f_, n) in acc.items():
        if not n:
            continue
        out[k] = {'valid': b_ / n, 'gap_perm': (p_ - b_) / n, 'gap_flip': (f_ - b_) / n, 'n': n}
        tb += b_; tp += p_; tf += f_; tn += n
    pooled = {'valid': tb / tn, 'gap_perm': (tp - tb) / tn, 'gap_flip': (tf - tb) / tn,
              'n': int(tn), 'WARNING': 'POOLED IS A MIX ARTIFACT -- quote per-param'}
    return out, pooled


def make_loader(ds, a, epoch, params):
    if a.sched == 'balanced':
        cnt = collections.Counter(r['param'] for r in ds.rows)
        w = [1.0 / max(cnt[r['param']], 1) for r in ds.rows]
        s = torch.utils.data.WeightedRandomSampler(w, len(ds.rows), replacement=True)
        return torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=s,
                                           collate_fn=collate, drop_last=True)
    if a.sched == 'alternating':
        byp = collections.defaultdict(list)
        for i, r in enumerate(ds.rows):
            byp[r['param']].append(i)
        rng = random.Random(a.seed + epoch); runs = []
        for p, idx in byp.items():
            rng.shuffle(idx); runs += [idx[i:i + a.bs] for i in range(0, len(idx), a.bs)]
        rng.shuffle(runs)
        return torch.utils.data.DataLoader(ds, batch_size=a.bs,
                                           sampler=[i for r in runs for i in r],
                                           collate_fn=collate, drop_last=True)
    return torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True,
                                       collate_fn=collate, drop_last=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/joint2')
    ap.add_argument('--cond', choices=['pairtable', 'shared', 'rows'], default='pairtable')
    ap.add_argument('--sched', choices=['mixed', 'balanced', 'alternating'], default='mixed')
    ap.add_argument('--mode', choices=['none', 'instr'], default='instr')
    ap.add_argument('--out', required=True)
    ap.add_argument('--prior', default=PRIOR)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=20260918)
    ap.add_argument('--params', default='', help='comma list to SUBSET tasks (ablations)')
    ap.add_argument('--loss-weight', choices=['none','inv'], default='none',
                    help='inv = weight each row by 1/sqrt(rows for its param)')
    ap.add_argument('--init', default='',
                    help='init from a JOINT checkpoint instead of the prior (freeze-then-adapt '
                         'phase 2). Its params list must match this run exactly.')
    ap.add_argument('--freeze', choices=['none', 'topdec'], default='none',
                    help='topdec = freeze encoder + decoder layers 0..N-2; train only the top '
                         'decoder layer, the norms, the generator and (instr arm) the cond table')
    ap.add_argument('--adapt-param', default='',
                    help='restrict TRAINING rows to this one param. Validation stays full, so '
                         'every per-param cell is still reported and cross-task damage is visible.')
    a = ap.parse_args()
    dev = a.device
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)

    trf, vaf = os.path.join(a.data, 'joint_train.csv'), os.path.join(a.data, 'joint_valid.csv')
    params = sorted({r['param'] for r in csv.DictReader(open(trf)) if r.get('param')})
    if a.params:
        keep = set(x.strip() for x in a.params.split(',') if x.strip())
        params = [p for p in params if p in keep]
        assert params, 'no params left after --params subset'
    pair2i, pairs = build_vocab(params)

    ck = torch.load(a.prior, map_location='cpu', weights_only=False)
    _v = ck['vocabulary']
    vocab = _v if isinstance(_v, Vocabulary) else Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = SMILESTokenizer(); npm = dict(ck['network_parameter'])
    model = JointNet2(mode=a.mode, n_pairs=len(pairs), n_params=len(params),
                      cond=a.cond, **npm)
    missing, _ = model.load_state_dict(ck['network_state'], strict=False)
    bad = [k for k in missing if not k.split('.')[0] in ('pair_emb', 'param_emb', 'instr_emb')]
    if bad:
        print('FATAL: prior did not load for %s' % bad[:5]); return 2

    if a.init:
        # FREEZE-THEN-ADAPT phase 2. The prior load above supplied vocabulary and shapes; this
        # overwrites the weights with a trained joint trunk. The params list must match EXACTLY:
        # pair_emb rows are indexed by (param, direction) position, so a different params list
        # silently remaps every instruction to the wrong embedding row.
        ick = torch.load(a.init, map_location='cpu', weights_only=False)
        if list(ick.get('params', [])) != list(params):
            print('FATAL: --init params %s != this run %s' % (ick.get('params'), params)); return 2
        if ick.get('mode') != a.mode:
            print('FATAL: --init mode %s != --mode %s (arms must not be crossed)'
                  % (ick.get('mode'), a.mode)); return 2
        miss, unexp = model.load_state_dict(ick['network_state'], strict=False)
        print('  init from %s (epoch %s) | missing %d unexpected %d'
              % (a.init, ick.get('epoch'), len(miss), len(unexp)))
    model.to(dev)

    if a.freeze == 'topdec':
        # Train ONLY the top decoder layer + norms + generator + (instr arm) the cond table.
        # Both arms keep trainable trunk parameters, so the instr-vs-none BENEFIT contrast stays
        # structurally the same as in full fine-tuning -- it is not an instr-arm-only capacity gift.
        nlayer = len(model.decoder.layers)
        keep = ('pair_emb', 'param_emb', 'instr_emb', 'generator',
                'decoder.norm', 'decoder.layers.%d.' % (nlayer - 1))
        ntr = nfz = 0
        for n_, p_ in model.named_parameters():
            if any(k in n_ for k in keep):
                ntr += p_.numel()
            else:
                p_.requires_grad_(False); nfz += p_.numel()
        print('  freeze=topdec | trainable %d (%.1f%%)  frozen %d'
              % (ntr, 100.0 * ntr / max(ntr + nfz, 1), nfz))

    tr = JointData2(trf, vocab, tok, pair2i, params, limit=a.limit)
    va = JointData2(vaf, vocab, tok, pair2i, params,
                    limit=(a.limit // 10 if a.limit else 0))
    if a.adapt_param:
        n0 = len(tr.rows)
        tr.rows = [r for r in tr.rows if r['param'] == a.adapt_param]
        assert tr.rows, 'no train rows for --adapt-param %s' % a.adapt_param
        # VALIDATION IS DELIBERATELY NOT FILTERED: adapting on one param and scoring on all five
        # is the only way to see whether the adaptation costs the other four.
        print('  adapt-param=%s | train rows %d -> %d (valid left FULL at %d)'
              % (a.adapt_param, n0, len(tr.rows), len(va)))
    dva = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False, collate_fn=collate)
    print('%s | cond=%s sched=%s mode=%s | %d params, %d (param,dir) pairs | train %d valid %d'
          % (V2, a.cond, a.sched, a.mode, len(params), len(pairs), len(tr), len(va)))
    print('  train mix: %s' % dict(collections.Counter(r['param'] for r in tr.rows)))
    sys.stdout.flush()

    cnt_p = collections.Counter(r['param'] for r in tr.rows)
    # 1/sqrt(n) rather than 1/n: full inverse-frequency would hand a 514-row param 78x the
    # per-row weight of a 40,000-row one and make the gradient all noise. sqrt is the usual
    # compromise and is stated here so the choice is checkable rather than implicit.
    PW = [(1.0 / max(cnt_p.get(p, 1), 1) ** 0.5) for p in params]
    _m = sum(PW) / len(PW); PW = [x / _m for x in PW]
    if a.loss_weight == 'inv':
        print('  loss weights: %s' % {p: round(w, 3) for p, w in zip(params, PW)})

    crit = nn.CrossEntropyLoss(ignore_index=0)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    hist = []
    for ep in range(a.epochs):
        t0 = time.time(); run = nb = 0
        for b in make_loader(tr, a, ep, params):
            if b is None:
                continue
            src, sm, tgt, cond, _f, _p = b
            if a.loss_weight == 'inv':
                per = batch_loss(model, crit, src, sm, tgt, cond, dev, reduce=False)
                w = torch.tensor([PW[int(x)] for x in _p.tolist()],
                                 dtype=per.dtype, device=per.device)
                loss = (per * w).sum() / w.sum()
            else:
                loss = batch_loss(model, crit, src, sm, tgt, cond, dev)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); run += loss.item(); nb += 1
            if nb % 500 == 0:
                print('    ep%d step %d train %.4f' % (ep, nb, run / nb)); sys.stdout.flush()
        per, pooled = evaluate(model, dva, crit, dev, a.seed, params)
        rec = {'epoch': ep, 'train': run / max(nb, 1), 'pooled': pooled, 'per_param': per,
               'secs': round(time.time() - t0, 1)}
        hist.append(rec)
        print('  ep%d train %.4f | pooled %.4f (MIX ARTIFACT)' % (ep, rec['train'], pooled['valid']))
        for p in sorted(per):
            d = per[p]
            print('      %-20s valid %.4f  GAP_perm %+.4f  GAP_flip %+.4f  (n=%d)'
                  % (p, d['valid'], d['gap_perm'], d['gap_flip'], d['n']))
        sys.stdout.flush()
        if pooled['valid'] <= min(r['pooled']['valid'] for r in hist):
            torch.save({'network_state': model.state_dict(), 'network_parameter': npm,
                        'vocabulary': ck['vocabulary'], 'mode': a.mode, 'cond': a.cond,
                        'sched': a.sched, 'params': params, 'pairs': pairs,
                        'seed': a.seed, 'epoch': ep, 'version': V2, 'history': hist},
                       '%s_best.pt' % a.out)
    with open('%s_history.json' % a.out, 'w') as fo:
        json.dump({'cond': a.cond, 'sched': a.sched, 'mode': a.mode, 'seed': a.seed,
                   'init': a.init, 'freeze': a.freeze, 'adapt_param': a.adapt_param,
                   'lr': a.lr, 'bs': a.bs, 'loss_weight': a.loss_weight,
                   'params': params, 'pairs': [list(x) for x in pairs],
                   'train_rows': len(tr), 'valid_rows': len(va),
                   'version': V2, 'history': hist}, fo, indent=2)
    print('DONE %s' % a.out)


if __name__ == '__main__':
    main()
