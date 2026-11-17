#!/usr/bin/env python
"""JOINT MULTI-INSTRUCTION training: one model that obeys EVERY steering param.

The single-param trainer (train_steer_v5.py) hardcodes a 4-token instruction vocabulary
(SAME/UP/DOWN/CHANGED) and has NO param channel, so pooling its data would train a model
that knows a direction was requested but not OF WHAT. This adds the missing axis.

FIVE CONFIGURATIONS, differing in how the instruction is REPRESENTED and how the params are
ORDERED during training:

  mixed        pooled rows, one fused memory row (param_emb + dir_emb).   Natural mix.
  factorised   pooled rows, TWO memory rows [param_row, dir_row].         Natural mix.
  balanced     pooled rows, fused row, but a WeightedRandomSampler that equalises the
               PARAMS. This exists because the natural mix is brutally skewed --
               acyl_N_motif brings 40,000 train rows and pocket_occupancy brings 514, 78x.
               Without it "joint" means "the two ligand params, plus noise".
  alternating  one param per batch, cycling. Tests whether interleaved single-param
               batches beat a shuffled pool -- the gradient for each param stays coherent
               within a step instead of being averaged across params.
  curriculum   high-data params for the first half of training, then all params. Tests
               whether the pocket params (which are tiny) learn better on top of an
               already-competent editor than from scratch alongside it.

CONTROL ARM. Every config trains a matching mode='none' arm on the SAME row order and the
SAME sampler, so BENEFIT is a conditioning contrast and not an ordering contrast. This is
not optional: the config changes what the model sees, so a shared control would confound
the instruction with the curriculum.

THE TWO NULLS, and why joint needs a different permutation than single-param:
  GAP_perm  permutes the (param, dir) PAIR across the batch -- destroys both axes.
  GAP_flip  reverses the DIRECTION and keeps the PARAM -- isolates directionality, and is
            the null that a model exploiting param-specific priors cannot fake.
Both are seeded. An unseeded null is a different number every time it is quoted.
"""
from __future__ import annotations
import os, sys, csv, json, time, random, argparse, collections

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_steer_v5 import (PRIOR, subsequent_mask, SteerData, collate,     # noqa: E402
                            INSTR, I2N, OPPOSITE)
from reinvent.models.transformer.core.vocabulary import Vocabulary, SMILESTokenizer  # noqa: E402
from reinvent.models.transformer.core.network.encode_decode.model import EncoderDecoder  # noqa: E402

JOINT_V = 'joint-v1-2026-09-18'


class JointNet(EncoderDecoder):
    """EncoderDecoder with BOTH a param channel and a direction channel."""

    def __init__(self, *a, mode='instr', n_params=8, fuse='sum', **kw):
        super().__init__(*a, **kw)
        self.mode, self.fuse = mode, fuse
        if mode == 'instr':
            self.instr_emb = nn.Embedding(len(INSTR), self.model_dimension)
            self.param_emb = nn.Embedding(n_params, self.model_dimension)

    def encode_cond(self, src, src_mask, cond):
        """cond is (B,2): column 0 = param id, column 1 = direction id."""
        mem = self.encode(src, src_mask)
        if self.mode == 'none':
            return mem, src_mask
        p = self.param_emb(cond[:, 0].long()).unsqueeze(1)
        d = self.instr_emb(cond[:, 1].long()).unsqueeze(1)
        rows = (p + d) if self.fuse == 'sum' else torch.cat([p, d], dim=1)
        mem = torch.cat([rows, mem], dim=1)
        pad = torch.ones(mem.size(0), 1, rows.size(1),
                         dtype=src_mask.dtype, device=src_mask.device)
        return mem, torch.cat([pad, src_mask], dim=-1)

    def forward_cond(self, src, src_mask, tgt, tgt_mask, cond):
        mem, m2 = self.encode_cond(src, src_mask, cond)
        return self.decode(mem, m2, tgt, tgt_mask)


class JointData(SteerData):
    """Rows carry a `param` column; cond becomes a (param_id, dir_id) pair."""

    def __init__(self, path, vocab, tok, params, max_len=128, limit=0):
        super().__init__(path, vocab, tok, max_len=max_len, limit=limit)
        self.p2i = {p: i for i, p in enumerate(params)}

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            s, t = self.enc(r['anchor']), self.enc(r['target'])
        except Exception:
            return None
        d = r.get('instr', 'SAME')
        pi = self.p2i.get(r.get('param', ''), 0)
        # cond and flip are PAIRS. flip keeps the param and reverses only the direction.
        return (s, t, (pi, I2N.get(d, 0)), (pi, I2N.get(OPPOSITE.get(d, 'SAME'), 0)))


def joint_collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    ss, ts, cs, fs = zip(*batch)
    B, Ks, Kt = len(ss), max(len(x) for x in ss), max(len(x) for x in ts)
    src = torch.zeros(B, Ks, dtype=torch.long)
    tgt = torch.zeros(B, Kt, dtype=torch.long)
    sm = torch.zeros(B, 1, Ks, dtype=torch.bool)
    for i, (a, b) in enumerate(zip(ss, ts)):
        src[i, :len(a)] = a; sm[i, 0, :len(a)] = True
        tgt[i, :len(b)] = b
    return (src, sm, tgt, torch.tensor(cs, dtype=torch.long),
            torch.tensor(fs, dtype=torch.long))


def batch_loss(model, crit, src, sm, tgt, cond, dev):
    src, sm, tgt, cond = src.to(dev), sm.to(dev), tgt.to(dev), cond.to(dev)
    ti, to = tgt[:, :-1], tgt[:, 1:]
    tm = (ti != 0).unsqueeze(-2) & subsequent_mask(ti.size(1), dev)
    logits = model.generator(model.forward_cond(src, sm, ti, tm, cond))
    return crit(logits.reshape(-1, logits.size(-1)), to.reshape(-1))


@torch.no_grad()
def evaluate(model, dl, crit, dev, seed, params):
    """(valid, gap_perm, gap_flip) overall, plus per-param valid loss.

    PER-PARAM IS REPORTED SEPARATELY AND NEVER POOLED AWAY. The valid mix is as skewed as
    the train mix, so a single pooled number for a joint model mostly measures whichever
    param brought the most rows -- the exact trap that made every pooled role figure in
    this project a mix artifact.
    """
    model.eval()
    g = torch.Generator().manual_seed(seed)
    tot = totp = totf = n = 0.0
    pl = collections.defaultdict(lambda: [0.0, 0])
    for b in dl:
        if b is None:
            continue
        src, sm, tgt, cond, flip = b
        l = batch_loss(model, crit, src, sm, tgt, cond, dev).item()
        tot += l; n += 1
        perm = cond[torch.randperm(cond.size(0), generator=g)]
        totp += batch_loss(model, crit, src, sm, tgt, perm, dev).item()
        totf += batch_loss(model, crit, src, sm, tgt, flip, dev).item()
        for pi in cond[:, 0].unique().tolist():
            m = cond[:, 0] == pi
            if int(m.sum()) < 2:
                continue
            sub = batch_loss(model, crit, src[m], sm[m], tgt[m], cond[m], dev).item()
            pl[params[pi]][0] += sub; pl[params[pi]][1] += 1
    model.train()
    if not n:
        return None, None, None, {}
    return (tot / n, (totp - tot) / n, (totf - tot) / n,
            {k: round(v[0] / v[1], 4) for k, v in pl.items() if v[1]})


def make_loader(ds, a, config, params, epoch):
    """Row ORDER is what distinguishes alternating/curriculum from mixed."""
    if config == 'balanced':
        cnt = collections.Counter(r.get('param', '') for r in ds.rows)
        w = [1.0 / max(cnt[r.get('param', '')], 1) for r in ds.rows]
        samp = torch.utils.data.WeightedRandomSampler(w, len(ds.rows), replacement=True)
        return torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=samp,
                                           collate_fn=joint_collate, drop_last=True)
    if config == 'alternating':
        # ONE PARAM PER BATCH, cycling. Build an index order that groups by param in
        # batch-sized runs, then interleaves those runs round-robin across params.
        byp = collections.defaultdict(list)
        for i, r in enumerate(ds.rows):
            byp[r.get('param', '')].append(i)
        rng = random.Random(a.seed + epoch)
        runs = []
        for p, idx in byp.items():
            rng.shuffle(idx)
            runs += [idx[i:i + a.bs] for i in range(0, len(idx), a.bs)]
        rng.shuffle(runs)
        order = [i for run in runs for i in run]
        return torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=order,
                                           collate_fn=joint_collate, drop_last=True)
    if config == 'curriculum':
        # First half of training: only params with >= 5000 rows. Then everything.
        cnt = collections.Counter(r.get('param', '') for r in ds.rows)
        big = {p for p, c in cnt.items() if c >= 5000}
        keep = ([i for i, r in enumerate(ds.rows) if r.get('param', '') in big]
                if epoch < a.epochs // 2 else list(range(len(ds.rows))))
        rng = random.Random(a.seed + epoch); rng.shuffle(keep)
        return torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=keep,
                                           collate_fn=joint_collate, drop_last=True)
    return torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True,
                                       collate_fn=joint_collate, drop_last=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/joint')
    ap.add_argument('--config', required=True,
                    choices=['mixed', 'factorised', 'balanced', 'alternating', 'curriculum'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', choices=['none', 'instr'], default='instr')
    ap.add_argument('--prior', default=PRIOR)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=20260916)
    a = ap.parse_args()

    dev = (('cuda' if torch.cuda.is_available() else 'cpu')
           if a.device == 'auto' else a.device)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)

    trf = os.path.join(a.data, 'joint_train.csv')
    vaf = os.path.join(a.data, 'joint_valid.csv')
    params = sorted({r['param'] for r in csv.DictReader(open(trf)) if r.get('param')})
    assert params, 'no `param` column in %s -- this is the JOINT trainer' % trf

    ck = torch.load(a.prior, map_location='cpu', weights_only=False)
    _v = ck['vocabulary']
    vocab = _v if isinstance(_v, Vocabulary) else Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = SMILESTokenizer()
    npm = dict(ck['network_parameter'])
    fuse = 'rows' if a.config == 'factorised' else 'sum'
    model = JointNet(mode=a.mode, n_params=len(params), fuse=fuse, **npm)
    missing, _ = model.load_state_dict(ck['network_state'], strict=False)
    bad = [k for k in missing if not (k.startswith('instr_emb') or k.startswith('param_emb'))]
    if bad:
        print('  FATAL: prior did not load for %s' % bad[:5]); return 2
    model.to(dev)

    tr = JointData(trf, vocab, tok, params, limit=a.limit)
    va = JointData(vaf, vocab, tok, params, limit=(a.limit // 10 if a.limit else 0))
    dva = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False,
                                      collate_fn=joint_collate)
    cnt = collections.Counter(r.get('param', '') for r in tr.rows)
    print('%s | config=%s fuse=%s mode=%s | train %d valid %d | params %d'
          % (JOINT_V, a.config, fuse, a.mode, len(tr), len(va), len(params)))
    print('  train mix: %s' % dict(cnt)); sys.stdout.flush()

    crit = nn.CrossEntropyLoss(ignore_index=0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    hist = []
    for ep in range(a.epochs):
        t0 = time.time(); run = nb = 0
        dtr = make_loader(tr, a, a.config, params, ep)
        for b in dtr:
            if b is None:
                continue
            src, sm, tgt, cond, _ = b
            loss = batch_loss(model, crit, src, sm, tgt, cond, dev)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item(); nb += 1
            if nb % 400 == 0:
                print('    ep%d step %d  train %.4f' % (ep, nb, run / nb)); sys.stdout.flush()
        v, gp, gf, pv = evaluate(model, dva, crit, dev, a.seed, params)
        rec = {'epoch': ep, 'train': run / max(nb, 1), 'valid': v, 'gap_perm': gp,
               'gap_flip': gf, 'per_param_valid': pv, 'secs': round(time.time() - t0, 1)}
        hist.append(rec)
        print('  ep%d  train %.4f  valid %.4f  GAP_perm %+.4f  GAP_flip %+.4f  (%.0fs)'
              % (ep, rec['train'], v, gp, gf, rec['secs']))
        print('       per-param valid: %s' % pv); sys.stdout.flush()
        # BEST-ONLY. Saving every epoch filled a 291 GB disk and killed 13 of 16 arms.
        if v is not None and v <= min(r['valid'] for r in hist):
            torch.save({'network_state': model.state_dict(), 'network_parameter': npm,
                        'vocabulary': ck['vocabulary'], 'mode': a.mode, 'config': a.config,
                        'fuse': fuse, 'params': params, 'instr_vocab': INSTR,
                        'seed': a.seed, 'epoch': ep, 'version': JOINT_V,
                        'history': hist}, '%s_best.pt' % a.out)
    with open('%s_history.json' % a.out, 'w') as fo:
        json.dump({'config': a.config, 'fuse': fuse, 'mode': a.mode, 'seed': a.seed,
                   'params': params, 'train_rows': len(tr), 'valid_rows': len(va),
                   'train_mix': dict(cnt), 'version': JOINT_V, 'history': hist}, fo, indent=2)
    print('DONE %s' % a.out)


if __name__ == '__main__':
    main()
