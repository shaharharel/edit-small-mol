"""INDEPENDENT recomputation of GAP_neg from the checkpoints. Written from the definition, not
by calling score_steer_arms.score(). Saves per-row losses so every downstream stat is rederivable."""
import os, sys, json
sys.path.insert(0, '/Users/shaharharel/Documents/github/REINVENT4')
CF = '/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer'
sys.path.insert(0, CF)
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
import train_phaseA as TA

OUT = '/tmp/qa2'
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
ARMS = ('none', 'extent', 'topodiam', 'resid')


def load(ckpt):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    _v = ck['vocabulary']
    vocab = _v if isinstance(_v, TA.Vocabulary) else TA.Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    m = TA.PhaseA(mode='geom', **dict(ck['network_parameter']))
    m.load_state_dict(ck['model_state'], strict=True)
    m.to(DEV).eval()
    return m, vocab, ck


def rowloss(model, loader, transform):
    """token-weighted; returns (row_loss_sum, row_ntok) arrays in loader order"""
    rl, rt = [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            src, sm, tgt, cond, _r = batch
            src, sm, tgt, cond = src.to(DEV), sm.to(DEV), tgt.to(DEV), cond.to(DEV)
            c = transform(cond)
            ti, to = tgt[:, :-1], tgt[:, 1:]
            tm = TA.subsequent_mask(ti.size(1), DEV) & (ti != 0).unsqueeze(-2)
            lg = model.generator(model.forward_cond(src, sm, ti, tm, c))
            m = (to != 0)
            if not m.any():
                continue
            lo = F.cross_entropy(lg.reshape(-1, lg.size(-1)), to.reshape(-1),
                                 reduction='none').view(to.shape) * m
            rl.append(lo.sum(1).detach().cpu().double().numpy())
            rt.append(m.sum(1).detach().cpu().numpy())
    return np.concatenate(rl), np.concatenate(rt).astype(float)


def neg(c):
    return torch.stack([-c[:, 0], c[:, 1]], 1)


def run(outdir, armdir, tag, arms=ARMS, ep=2, n_perm=20, perm_seeds=(20260915, 777, 31337)):
    res = {}
    for arm in arms:
        ck = os.path.join(outdir, 'ckpt_%s' % arm, 'ep%d.ckpt' % ep)
        vcsv = os.path.join(armdir, '%s_valid.csv' % arm)
        model, vocab, ckd = load(ck)
        stamp = ckd.get('valid_file')
        assert stamp is None or os.path.basename(stamp) == os.path.basename(vcsv), (stamp, vcsv)
        ds = TA.RoleData(vcsv, vocab, TA.SMILESTokenizer(), 'geom')
        dl = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=TA.collate)
        l_true, ntok = rowloss(model, dl, lambda c: c)
        l_neg, _ = rowloss(model, dl, neg)
        l_zero, _ = rowloss(model, dl, lambda c: torch.zeros_like(c))
        df = pd.read_csv(vcsv)
        assert len(df) == len(ntok), (len(df), len(ntok))
        dv = df['d'].values.astype(float)
        base = l_true.sum() / ntok.sum()
        r = dict(arm=arm, loss_true=float(base),
                 GAP_neg=float((l_neg.sum() - l_true.sum()) / ntok.sum()),
                 GAP_zero=float((l_zero.sum() - l_true.sum()) / ntok.sum()),
                 n_rows=int(len(ntok)), n_tok=float(ntok.sum()))
        # -- permutation, several INDEPENDENT seeds, full-set
        for ps in perm_seeds:
            g = torch.Generator().manual_seed(ps)
            gaps = []
            for _ in range(n_perm):
                vals = torch.tensor(dv, dtype=torch.float32)[torch.randperm(len(dv), generator=g)]
                st = {'off': 0}
                def t(c, _v=vals, _s=st):
                    n = c.size(0)
                    col = _v[_s['off']:_s['off'] + n].to(c.device).to(c.dtype)
                    _s['off'] += n
                    assert col.numel() == n
                    return torch.stack([col, c[:, 1]], 1)
                lp, _ = rowloss(model, dl, t)
                gaps.append((lp.sum() - l_true.sum()) / ntok.sum())
            gaps = np.array(gaps)
            r['GAP_perm_%d_mean' % ps] = float(gaps.mean())
            r['GAP_perm_%d_sd' % ps] = float(gaps.std(ddof=1))
            r['ratio_neg_over_perm_%d' % ps] = float(r['GAP_neg'] / gaps.mean()) if gaps.mean() else None
        np.savez(os.path.join(OUT, 'rows_%s_%s.npz' % (tag, arm)),
                 l_true=l_true, l_neg=l_neg, l_zero=l_zero, ntok=ntok, d=dv,
                 comp=pd.factorize(df['_comp'])[0] if '_comp' in df else np.arange(len(df)),
                 anchor=pd.factorize(df['anchor'])[0])
        # oracle ceiling
        k = df.groupby('anchor')['anchor'].transform('size').values.astype(float)
        r['ceiling_oracle'] = float(np.log(k).sum() / ntok.sum())
        res[arm] = r
        print(json.dumps(r, indent=1), flush=True)
    json.dump(res, open(os.path.join(OUT, 'recompute_%s.json' % tag), 'w'), indent=1)
    return res


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir'); ap.add_argument('--armdir'); ap.add_argument('--tag')
    ap.add_argument('--arms', default=','.join(ARMS)); ap.add_argument('--ep', type=int, default=2)
    ap.add_argument('--perm-seeds', default='20260915,777,31337')
    a = ap.parse_args()
    run(a.outdir, a.armdir, a.tag, tuple(a.arms.split(',')), a.ep,
        perm_seeds=tuple(int(x) for x in a.perm_seeds.split(',')))
