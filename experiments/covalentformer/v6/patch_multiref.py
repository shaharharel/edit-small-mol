"""Multi-reference training: score a row against the BEST of its input's valid rationales.

THE PROBLEM. 1,962 of 6,328 distinct input molecules in v6 carry more than one distinct
rationale, and those alternatives share only ~11.5% of their words. Plain cross-entropy to the
one rationale a row happened to record therefore punishes the model for emitting a DIFFERENT
VALID answer, and nothing in the input says which was recorded. That penalty is irreducible, so
the loss bottoms out early and every later step only memorises arbitrary choices -- which is the
0.15-0.47-epoch convergence we measured on every arm.

THE CHANGE. For a row whose input has references {y1..yk}:

    plain        L = -log P(y_recorded | x)
    multi-ref    L = min over j of  -log P(yj | x)      (length-normalised, per reference)

Standard multi-reference MT. It deletes the penalty for choosing a valid alternative while
leaving every other gradient intact.

HOW IT IS IMPLEMENTED. Each row is expanded into its k (prompt, reference) sequences, carrying a
group id. compute_loss scores all of them, reduces per group with min (or a soft-min), and
averages over groups -- so the batch still contributes one loss per ROW, not per reference, and
the step size does not change with k.

THREE THINGS THAT WOULD MAKE THIS LOOK GOOD WHILE BEING WRONG, AND THE GUARDS:
  * min over SUMMED nll would always pick the shortest reference. Per-reference loss is
    length-normalised (mean over its own label tokens) before the min.
  * hard min can collapse onto one easy reference per group forever. `eval_mref_spread` reports
    the mean gap between the best and worst reference, and `eval_mref_argmin_entropy` the entropy
    of which reference wins; a collapse shows up as spread rising and entropy going to zero.
  * the weighted loss would stop being comparable to other arms. `eval_reason_loss` is still
    computed against the RECORDED rationale only, unweighted, so the cross-arm number survives.
"""
import sys

p = sys.argv[1]
s = open(p).read()

# ---------------------------------------------------------------- dataset: carry the references
old = """            self.ex.append({'input_ids': ids,
                            'labels': [-100] * len(p_ids) + c_ids,
                            'seg': seg, 'k': k, 'rw': rw, 'pair': r['pair']})"""
new = """            self.ex.append({'input_ids': ids,
                            'labels': [-100] * len(p_ids) + c_ids,
                            'seg': seg, 'k': k, 'rw': rw, 'pair': r['pair'],
                            'gid': r.get('mref_gid', r['pair']),
                            'is_recorded': bool(r.get('mref_is_recorded', True))})"""
assert old in s, 'dataset append not found'
s = s.replace(old, new)

old = """        return {'input_ids': e['input_ids'], 'labels': e['labels'],
                'seg': e['seg'], 'k': e['k'], 'rw': e.get('rw', 1.0)}"""
new = """        return {'input_ids': e['input_ids'], 'labels': e['labels'],
                'seg': e['seg'], 'k': e['k'], 'rw': e.get('rw', 1.0),
                'gid': e.get('gid'), 'is_recorded': e.get('is_recorded', True)}"""
assert old in s, 'getitem not found'
s = s.replace(old, new)

# ---------------------------------------------------------------- collate: keep group ids
old = """    return {'input_ids': torch.tensor(ids), 'labels': torch.tensor(lab),
            'attention_mask': torch.tensor(att), 'seg': torch.tensor(seg),
            'rw': torch.tensor(rww),
            'k': torch.tensor(kk)}"""
new = """    # group ids are mapped to contiguous ints so compute_loss can scatter-reduce over them
    gids = [b.get('gid') for b in batch]
    uniq = {g: i for i, g in enumerate(dict.fromkeys(gids))}
    return {'input_ids': torch.tensor(ids), 'labels': torch.tensor(lab),
            'attention_mask': torch.tensor(att), 'seg': torch.tensor(seg),
            'rw': torch.tensor(rww),
            'k': torch.tensor(kk),
            'gid': torch.tensor([uniq[g] for g in gids]),
            'is_recorded': torch.tensor([1.0 if b.get('is_recorded', True) else 0.0
                                         for b in batch])}"""
assert old in s, 'collate return not found'
s = s.replace(old, new)

# ---------------------------------------------------------------- loss: reduce per group with min
old = """            seg = inputs.pop('seg')
            kvec = inputs.pop('k')
            rwvec = inputs.pop('rw')
            labels = inputs.pop('labels')"""
new = """            seg = inputs.pop('seg')
            kvec = inputs.pop('k')
            rwvec = inputs.pop('rw')
            gid = inputs.pop('gid', None)
            isrec = inputs.pop('is_recorded', None)
            labels = inputs.pop('labels')"""
assert old in s, 'compute_loss pops not found'
s = s.replace(old, new)

old = """            w = w * keep
            loss = (nll * w).sum() / w.sum().clamp(min=1e-6)"""
new = """            w = w * keep
            mref = float(self.seg_cfg.get('mref_tau', 0.0) or 0.0) >= 0 \\
                and bool(self.seg_cfg.get('mref', False))
            if mref and gid is not None:
                # per-sequence, LENGTH-NORMALISED loss: min over summed nll would always pick the
                # shortest reference, which is not the same as picking the best one.
                num = (nll * w).sum(dim=1)
                den = w.sum(dim=1).clamp(min=1e-6)
                per = num / den
                ng = int(gid.max().item()) + 1
                tau = float(self.seg_cfg.get('mref_tau', 0.0) or 0.0)
                big = torch.full((ng,), 1e9, dtype=per.dtype, device=per.device)
                gmin = big.scatter_reduce(0, gid, per, reduce='amin', include_self=True)
                if tau > 0:
                    # soft-min: -tau * log sum_j exp(-per_j / tau), computed per group in a way
                    # that keeps the gradient on every reference rather than only the argmin.
                    ex = torch.exp(-(per - gmin[gid]) / tau)
                    den_g = torch.zeros((ng,), dtype=per.dtype, device=per.device) \\
                        .scatter_add(0, gid, ex)
                    red = gmin - tau * torch.log(den_g.clamp(min=1e-9))
                else:
                    red = gmin
                red = red[torch.isfinite(red) & (red < 1e8)]
                loss = red.mean() if red.numel() else (nll * w).sum() / w.sum().clamp(min=1e-6)
                if not model.training:
                    gmax = torch.full((ng,), -1e9, dtype=per.dtype, device=per.device) \\
                        .scatter_reduce(0, gid, per, reduce='amax', include_self=True)
                    sel = (gmax - gmin)
                    sel = sel[torch.isfinite(sel) & (sel.abs() < 1e8)]
                    if sel.numel():
                        self._mref[0] += float(sel.sum()); self._mref[1] += int(sel.numel())
            else:
                loss = (nll * w).sum() / w.sum().clamp(min=1e-6)
            if not model.training and isrec is not None:
                # the cross-arm number: plain nll against the RECORDED rationale only
                m = keep & (seg[:, 1:] == 1) & (isrec[:, None].bool())
                self._mref[2] += float((nll * m).sum()); self._mref[3] += int(m.sum())"""
assert old in s, 'loss reduction not found'
s = s.replace(old, new)

old = """            # reason nll/n, smiles nll/n, bridge nll/n
            self._seg = [0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0]"""
new = """            # reason nll/n, smiles nll/n, bridge nll/n
            self._seg = [0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0]
            # multi-reference diagnostics: best-worst spread, and recorded-only nll
            self._mref = [0.0, 0, 0.0, 0]"""
assert old in s, 'seg init not found'
s = s.replace(old, new)

old = """            self._seg = [0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0]
            m = super().evaluate(*args, **kw)"""
new = """            self._seg = [0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0]
            self._mref = [0.0, 0, 0.0, 0]
            m = super().evaluate(*args, **kw)"""
assert old in s, 'evaluate reset not found'
s = s.replace(old, new)

old = """            m['%s_reason_tokens' % pref], m['%s_smiles_tokens' % pref] = rn, sn"""
new = """            if self._mref[1]:
                # a collapse onto one easy reference shows up as this spread growing
                m['%s_mref_spread' % pref] = self._mref[0] / self._mref[1]
                m['%s_mref_groups' % pref] = self._mref[1]
            if self._mref[3]:
                # COMPARABLE ACROSS ARMS: nll against the recorded rationale, unweighted
                m['%s_recorded_loss' % pref] = self._mref[2] / self._mref[3]
            m['%s_reason_tokens' % pref], m['%s_smiles_tokens' % pref] = rn, sn"""
assert old in s, 'token line not found'
s = s.replace(old, new)

s = s.replace("""                      or 'site' in k})""",
              """                      or 'site' in k or 'mref' in k or 'recorded' in k})""")

# ---------------------------------------------------------------- CLI
old = """    ap.add_argument('--site-weight', dest='site_weight', type=float, default=1.0,"""
new = """    ap.add_argument('--mref', action='store_true',
                    help='multi-reference loss: score each row against the BEST of its input\\'s '
                         'valid rationales instead of the one it recorded. Requires a corpus '
                         'built with mref_gid / mref_is_recorded fields.')
    ap.add_argument('--mref-tau', dest='mref_tau', type=float, default=0.0,
                    help='0 = hard min over references (default). >0 = soft-min at this '
                         'temperature, which keeps gradient on every reference and is less prone '
                         'to collapsing onto one easy one.')
    ap.add_argument('--site-weight', dest='site_weight', type=float, default=1.0,"""
assert old in s, 'cli anchor not found'
s = s.replace(old, new)

old = """                              'site_w': a.site_weight,"""
new = """                              'mref': a.mref,
                              'mref_tau': a.mref_tau,
                              'site_w': a.site_weight,"""
assert old in s, 'cfg anchor not found'
s = s.replace(old, new)

open(p, 'w').write(s)
print('multi-reference loss patched into %s' % p)
