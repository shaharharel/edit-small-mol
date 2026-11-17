#!/usr/bin/env python
"""CovRXN v3 — ONE shared encoder, TWO heads, and the fusion is ATTENTION, not concatenation.

WHAT v2 GOT WRONG, NAMED PRECISELY. Four separate defects, all of them structural rather than
statistical, and all four are fixed here.

 1. IT WAS NOT A SHARED TRUNK. v2's aux head called `self.encode(src, src_mask)` a SECOND time,
    building a SECOND graph over the same frozen encoder. Two paths, two graphs, one model. That
    is not multi-task learning, it is two models that happen to share a checkpoint. v3 runs the
    encoder ONCE per batch and hands the SAME `mem` tensor to both heads, so a gradient from the
    classification head and a gradient from the generative head meet in the same trunk.

 2. THE POCKET NEVER REACHED THE CLASSIFICATION HEAD. ChannelEncoder returns tanh(gate)*t with
    gate initialised to 0, so the pocket half of the aux input was EXACTLY ZERO at step 0 and
    reached tanh(gate)=+0.029 after eight epochs. Measured consequence: every gated aux arm lands
    at 75.6-77.3% nucleophile accuracy, which is where a HIT-ONLY probe lands (77.4%), while the
    same head with an UNGATED view of the pocket reaches 86.2% and a linear probe on the same
    tensor reaches 90.6%. The head was not weak; it was blind. v3 gives the classification head an
    ungated read and keeps the gate only where it is needed -- on the GENERATIVE residual, so the
    step-0 == prior sanity check still holds.

 3. FUSION BY CONCATENATION IS NOT FUSION. v2 appended 8 conditioning tokens to encoder memory.
    The decoder could cross-attend to them, but NOTHING in the model ever related a conditioning
    token to a PARTICULAR POSITION IN THE MOLECULE. The pocket could not say "this atom is the
    one near the wall"; it could only say something about the molecule as a whole. It also changed
    the memory LENGTH, which is a measurement hazard in its own right: 0.0055 nats of the 0.0343
    I once attributed to ordering was pure token count, because zeroed tokens still occupy
    attention slots. v3 fuses with CROSS-ATTENTION at UNCHANGED memory length:
        mem' = mem + g_gen * CrossAttn(query = SMILES positions, key/value = conditioning tokens)
    Every SMILES position now computes its OWN conditioning-weighted vector, and the attention map
    is a readable per-atom statement of which positions the reaction and the pocket acted on.
    That map is the explicit covalent-reasoning evidence the whole build is after -- but it is a
    DIAGNOSTIC, not a claim, and nothing here scores a covalent-fit.

 4. NO BALANCING. v2 optimised lg + lam*la with lam set by hand, and the lam sweep was a clean
    null at n=3. Fixed weighting is the weakest option in the literature; v3 implements three
    alternatives behind --balance (see BALANCE below).

BIDIRECTIONAL FUSION, AND WHY. The conditioning tokens also attend BACK to the molecule:
    cond' = cond + CrossAttn(query = conditioning tokens, key/value = SMILES positions)
The auxiliary task is "which residue attacks this ligand". That is a JOINT question -- the pocket
supplies the residue inventory and the hit supplies the electrophile -- so the head needs a
representation in which the two have already interacted. The measured gate_aux_post split says
exactly this: pocket adds +10.2 pt for the nucleophile and -1.5 pt for the electrophile.

WHAT THE AUX LABEL IS, AND THE TRAP IT AVOIDS (carried from v2, unchanged and still enforced).
The reaction vector is [pre(21), post(21), delta(21)] and the nucleophile one-hot sits at 6:15 and
27:36 -- INSIDE the input. A head that reads the reaction vector would be predicting its own
input. v3's classification head therefore reads POCKET + MOLECULE ONLY; `rxn` is used as the
label source and is never routed to the head.

  *** THAT PARAGRAPH WAS FALSE OF v3 FROM ITS FIRST COMMIT UNTIL 2026-09-22, and the sentence
  that used to close it -- "Asserted at runtime, not merely intended" -- asserted nothing. v3
  inherited the CLAIM from v2 without inheriting the PROPERTY: `trunk` concatenates the rxn
  tokens into `cond`, and the aux head read both `cond_f` (which contains them) and `mem_f`
  (which is fused with them). The label was an input by two paths.

  MEASURED, not argued, on the phase-A checkpoint with stage0/aux_leak_check.py:
      aux accuracy, true rxn      100.0%
      aux accuracy, deranged rxn   24.6%     <- BELOW the 37.9% majority-class floor
      max |delta logit|            1.93e+01
  So the head was not "partly inflated". With the label removed from its input it scores worse
  than always answering CYS: it had learned a lookup and nothing about the molecule. Every aux
  number ever reported for an arm with `use_rxn` is that lookup, including #229's 93.1%.

  THE REPAIR IS STRUCTURAL. `trunk` now returns `aux_ctx = (mem, pcond)`: the PRE-fusion encoder
  output, whose only input is the SMILES, and the POCKET tokens alone. `aux_logits` takes that
  and nothing else, so no rxn tensor exists on the aux path to leak. The generative head is
  unchanged and keeps the full reaction conditioning. aux_leak_check now requires
  max|delta logit| == 0 exactly -- an identity, not a threshold.

MEAN POOLING, ANSWERED. The encoder emits one vector PER SMILES TOKEN: mem is [B, L, d] with L
the tokenised length, so "mean pooled" meant mask-out-the-pads-then-average over L. That is a
poor summary for this task -- the nucleophile is determined by a FEW atoms (the electrophilic
carbon and its neighbours) and averaging over 40 tokens dilutes them ~40x. v3 uses ATTENTION
POOLING: a learned query attends over the positions and picks its own, which also makes the
pooled weights inspectable per atom.

BALANCE (--balance), with sources:
  fixed   lg + lam*la.                       The v2 behaviour, kept as the control arm.
  uw      Kendall, Gal & Cipolla, CVPR 2018. Learn log-variance s_t per task:
          sum_t [ exp(-s_t) * l_t + s_t/2 ]. Self-balancing, 2 extra scalars, no extra backward.
  pcgrad  Yu et al., NeurIPS 2020 ("Gradient Surgery"). If the two task gradients CONFLICT on the
          shared trunk (dot < 0), project each out of the other's direction. Costs one extra
          backward pass over the trunk and is the right tool when the question is specifically
          "is the aux task FIGHTING the generative task", which is exactly what a null lam sweep
          plus a rising valid loss looks like.
  alt     Alternate batches between tasks. The cheapest decoupling, and a real baseline: it tests
          whether the two objectives need to be in the same STEP at all.

EVERY CONTROL FROM v2 SURVIVES. --shuffle-train still deranges the pocket across rows; the aux
head that trains equally well on deranged pockets has learned the marginal nucleophile
distribution, not pocket-conditioned chemistry. The step-0 gate identity check still runs and is
still FATAL. Do not delete either.
"""
from __future__ import annotations
import os, sys, json, math, time, random, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_covrxn as T                                              # noqa: E402
from train_covrxn import CovRXN, ChannelEncoder                       # noqa: E402
from reinvent.models.transformer.core.vocabulary import Vocabulary, SMILESTokenizer   # noqa: E402

V3 = 'covrxn3-2026-09-21'
NUC = ['CYS', 'SER', 'THR', 'TYR', 'LYS', 'ASP', 'GLU', 'HIS', 'SEC']
FP_BITS = 2048


def nuc_label(rxn):
    """Nucleophile class from the PRE block (indices 6:15). TARGET ONLY -- never a head input."""
    b = rxn[6:15]
    return int(np.argmax(b)) if max(b) > 0 else -100        # -100 = ignore_index


class AttnPool(nn.Module):
    """Learned-query attention pooling over encoder positions.

    Replaces mask-mean. The nucleophile is decided by a handful of atoms; a mean over ~40 SMILES
    tokens dilutes them by that factor. The attention weights are returned so the positions the
    head actually used can be read off per molecule.
    """
    def __init__(self, d, heads=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, mem, key_pad):
        q = self.q.expand(mem.size(0), -1, -1)
        o, w = self.att(q, mem, mem, key_padding_mask=key_pad, need_weights=True)
        return o.squeeze(1), w.squeeze(1)


class FusionBlock(nn.Module):
    """Cross-attention fusion. SMILES positions attend to conditioning; conditioning attends back.

    The molecule-side update is GATED (zero-init) so the generative path is bit-identical to the
    frozen prior at step 0 and the gate-off ablation remains an EXACT channel removal. The
    conditioning-side update is UNGATED -- it feeds only the classification head, where a zero-init
    gate is precisely the defect that made v2's aux head blind to the pocket.
    """
    def __init__(self, d, heads=4, ff=2):
        super().__init__()
        self.m2c = nn.MultiheadAttention(d, heads, batch_first=True)   # molecule <- conditioning
        self.c2m = nn.MultiheadAttention(d, heads, batch_first=True)   # conditioning <- molecule
        self.ln_m, self.ln_c = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))
        self.ln_f = nn.LayerNorm(d)
        self.gate = nn.Parameter(torch.zeros(1))     # tanh(0)=0 -> generative path starts INERT

    def forward(self, mem, key_pad, cond):
        # molecule side: every SMILES position gets its own conditioning-weighted vector
        upd, attn = self.m2c(self.ln_m(mem), cond, cond, need_weights=True)
        g = torch.tanh(self.gate)
        mem_f = mem + g * upd
        mem_f = mem_f + g * self.ff(self.ln_f(mem_f))
        # conditioning side: UNGATED, so the classification head sees a molecule-aware pocket
        cond_f = cond + self.c2m(self.ln_c(cond), mem, mem, key_padding_mask=key_pad,
                                 need_weights=False)[0]
        return mem_f, cond_f, attn


class CovRXN3(CovRXN):
    """Shared encoder -> fusion -> {generative head, classification head}. One graph, two heads."""

    def __init__(self, *a, n_nuc=len(NUC), n_tok=4, heads=4, use_fp=False, **kw):
        super().__init__(*a, n_tok=n_tok, **kw)
        d = self.model_dimension
        self.use_fp = use_fp
        self.fuse = FusionBlock(d, heads)
        self.pool = AttnPool(d, heads)
        # ECFP4 arm. A logistic regression on ECFP4 ALONE reaches 81.4% nucleophile accuracy while
        # the pooled frozen encoder reaches 77.4% -- the fingerprint is the better molecule
        # representation on this task, which is unsurprising for an encoder that was trained to
        # generate SMILES rather than to represent molecules. --use-fp tests whether that 4-point
        # substrate gap transfers into the trained head.
        if use_fp:
            self.fp_proj = nn.Sequential(nn.Linear(FP_BITS, d), nn.GELU(), nn.Linear(d, d))
        in_dim = d * (3 if use_fp else 2)                 # [pooled molecule, pooled POCKET, (fp)]
        self.ln_m = nn.LayerNorm(d)
        self.ln_c = nn.LayerNorm(d)
        # AUX-ONLY FUSION, added after the leak below was MEASURED (not suspected).
        # `nuc_label` takes the target from rxn[6:15]. Until now the aux head read `cond_f` --
        # which concatenates the rxn tokens -- and `mem_f`, which is gated-fused with those same
        # tokens. So the label was an input by two separate paths. Measured on preA_best.pt with
        # stage0/aux_leak_check.py: aux is 100.0% with the true rxn and 24.6% once the rxn vector
        # is deranged, against a 37.9% majority floor. Not "partly inflated" -- BELOW ITS OWN
        # FLOOR without the label, i.e. the head was a lookup table and had learned nothing about
        # the molecule at all.
        # The repair is structural, not a penalty: the aux head now reads the PRE-fusion encoder
        # output (the encoder never receives rxn, so `mem` is rxn-free by construction) fused with
        # the POCKET tokens ALONE. The generative head keeps the full reaction conditioning. One
        # encoder pass still serves both heads, so this is still a shared trunk.
        self.aux_fuse = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_ma = nn.LayerNorm(d)
        self.aux = nn.Linear(in_dim, n_nuc)               # LINEAR: the probe's own form
        # Kendall/Gal log-variances. Initialised to 0 so step 0 is exactly lg + la.
        self.log_var = nn.Parameter(torch.zeros(2))

    def trunk(self, src, src_mask, rxn, pocket):
        """THE SINGLE SHARED FORWARD. Both heads read what this returns; the encoder runs ONCE."""
        mem = self.encode(src, src_mask)                  # [B, L, d] -- one vector PER SMILES TOKEN
        key_pad = ~src_mask.squeeze(1)                    # True = padding = ignore
        cond = []
        pcond = None                                      # POCKET tokens kept separately: the aux
        if self.use_rxn:                                  # head must never see the rxn tokens, and
            cond.append(self.rxn_enc.net(rxn)             # slicing cond_f after the fact would be
                        .view(rxn.size(0), self.rxn_enc.n_tok, -1))
        if self.use_pocket:                               # fragile to any reordering here.
            pcond = self.pocket_enc.net(pocket).view(pocket.size(0), self.pocket_enc.n_tok, -1)
            cond.append(pcond)
        if not cond:
            return mem, src_mask, key_pad, None, None, (mem, None)
        cond = torch.cat(cond, dim=1)                     # [B, n_tok*channels, d] -- UNGATED here
        mem_f, cond_f, attn = self.fuse(mem, key_pad, cond)
        # aux context is (PRE-fusion mem, pocket tokens) -- both provably free of rxn.
        return mem_f, src_mask, key_pad, cond_f, attn, (mem, pcond)

    def gen_logits(self, mem_f, src_mask, tgt, tgt_mask):
        """GENERATIVE HEAD. Memory LENGTH is unchanged -- no appended slots, no token-count term.

        The decoder returns HIDDEN STATES; `generator` is the projection to vocabulary logits.
        Omitting it silently computes cross-entropy over d_model=256 'classes' against token ids
        that run past it, which is an exception at best and a meaningless loss at worst.
        """
        return self.generator(self.decode(mem_f, src_mask, tgt, tgt_mask))

    def aux_logits(self, aux_ctx, key_pad, fp=None):
        """CLASSIFICATION HEAD. The reaction vector is NEVER read here -- now ENFORCED, not asserted.

        Takes `aux_ctx = (mem, pcond)` from the shared trunk: `mem` is the encoder output, and the
        encoder's only input is the SMILES, so no rxn tensor can reach it; `pcond` is the pocket
        channel alone. stage0/aux_leak_check.py deranges rxn and requires the logits to come back
        BIT-IDENTICAL, which is an exact test of that claim rather than a restatement of it.

        UNGATED, per the v2 post-mortem: a zero-init gate made the pocket EXACTLY invisible to this
        head at step 0 and it never recovered (77.1% gated vs 86.2% ungated).
        """
        mem, pcond = aux_ctx
        if pcond is not None:
            mem = mem + self.aux_fuse(self.ln_ma(mem), pcond, pcond, need_weights=False)[0]
        pm, wts = self.pool(mem, key_pad)
        pc = pcond.mean(1) if pcond is not None else torch.zeros_like(pm)
        parts = [self.ln_m(pm), self.ln_c(pc)]
        if self.use_fp:
            parts.append(self.fp_proj(fp))
        return self.aux(torch.cat(parts, dim=-1)), wts

    def gate_off(self):
        """EXACT removal of the conditioning from the GENERATIVE path (tanh(gate)*upd -> 0)."""
        g = self.fuse.gate.data.clone(); self.fuse.gate.data.zero_(); return g

    def gate_restore(self, g):
        self.fuse.gate.data.copy_(g)


# ----------------------------------------------------------------------------- data

def _ecfp4(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, DataStructs
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smi)
    v = np.zeros(FP_BITS, np.float32)
    if m is not None:
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(m, 2, FP_BITS), v)
    return v


class CovData3(torch.utils.data.Dataset):
    """v2's dataset plus the ECFP4 the v2 --aux-fp flag promised and never delivered.

    v2 declared --aux-fp and branched on it inside the head, but `fp` was never built by the
    dataset, never collated, and never passed at the call site -- so the flag selected a code path
    that would have crashed on a None. Fingerprints are computed ONCE per row at construction.
    """
    def __init__(self, path, vocab, tok, max_len=128, aug=1, seed=0, want_fp=False):
        self.rows = [json.loads(l) for l in open(path)]
        self.v, self.t, self.max_len = vocab, tok, max_len
        self.aug, self.rng = aug, random.Random(seed)
        self.fp = [_ecfp4(r['hit']) for r in self.rows] if want_fp else None

    def __len__(self):
        return len(self.rows) * self.aug

    def enc(self, s):
        return torch.tensor(np.asarray(self.v.encode(self.t.tokenize(s)))
                            .astype(np.int64)[:self.max_len], dtype=torch.long)

    def __getitem__(self, i):
        j = i % len(self.rows)
        r = self.rows[j]
        try:
            s, t = self.enc(r['hit']), self.enc(r['analogue'])
        except Exception:
            return None
        fp = torch.from_numpy(self.fp[j]) if self.fp is not None else torch.zeros(1)
        return (s, t, torch.tensor(r['rxn'], dtype=torch.float),
                torch.tensor(r['pocket'], dtype=torch.float), fp)


def collate3(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    ss, ts, rr, pp, ff = zip(*batch)
    B, Ks, Kt = len(ss), max(len(x) for x in ss), max(len(x) for x in ts)
    src = torch.zeros(B, Ks, dtype=torch.long); tgt = torch.zeros(B, Kt, dtype=torch.long)
    sm = torch.zeros(B, 1, Ks, dtype=torch.bool)
    for i, (a, b) in enumerate(zip(ss, ts)):
        src[i, :len(a)] = a; sm[i, 0, :len(a)] = True; tgt[i, :len(b)] = b
    return src, sm, tgt, torch.stack(rr), torch.stack(pp), torch.stack(ff)


# ----------------------------------------------------------------------------- losses

def derange(n, dev):
    """A TRUE derangement: zero fixed points, asserted.

    torch.randperm returns a PERMUTATION, and a random permutation has ONE fixed point in
    expectation for ANY n -- so at bs=32 about 1/32 = 3.1% of rows kept their OWN pocket while
    being scored as if deranged. Measured over 5,000 draws: 3.05%. That is the same class of
    defect as the generation-harness adjacency bug, in milder form, and its direction matters:
    a contaminated row shows zero apparent dependence, so it biases dep_aux TOWARD ZERO. Every
    dep_aux computed before this fix is a LOWER bound.

    Repair rather than reject: sample once, then swap each remaining fixed point with its
    neighbour. Rejection sampling would cost ~e draws on average but makes the eval's RNG
    consumption data-dependent, which silently desynchronises seeded comparisons between arms.
    """
    if n < 2:
        return torch.arange(n, device=dev)
    p = torch.randperm(n, device=dev)
    idx = torch.arange(n, device=dev)
    for i in (p == idx).nonzero(as_tuple=True)[0].tolist():
        j = (i + 1) % n
        p[i], p[j] = p[j].clone(), p[i].clone()
    assert int((p == idx).sum()) == 0, 'derangement still has fixed points'
    return p


def task_losses(model, crit, aux_crit, b, dev, shuffle_cond=False):
    """ONE trunk pass, TWO heads. Returns (lg, la, acc) sharing a single graph."""
    src, sm, tgt, rxn, pocket, fp = [x.to(dev) for x in b]
    y = torch.tensor([nuc_label(r.cpu().numpy()) for r in rxn], dtype=torch.long, device=dev)
    if shuffle_cond:
        pocket = pocket[derange(pocket.size(0), dev)]
    mem_f, m2, key_pad, cond_f, _, aux_ctx = model.trunk(src, sm, rxn, pocket)
    tm = (tgt[:, :-1] != 0).unsqueeze(-2) & T.subsequent_mask(tgt.size(1) - 1).to(dev)
    lo = model.gen_logits(mem_f, m2, tgt[:, :-1], tm)
    lg = crit(lo.reshape(-1, lo.size(-1)), tgt[:, 1:].reshape(-1))
    al, _ = model.aux_logits(aux_ctx, key_pad, fp)
    la = aux_crit(al, y)
    return lg, la, (al.argmax(-1) == y).float()[y != -100]


def pcgrad_step(model, opt, lg, la, shared):
    """Yu et al. 2020. Project each task gradient out of the other when they CONFLICT.

    Only the SHARED trunk parameters are surgered -- head-private gradients cannot conflict by
    construction. Reports the cosine so "did the tasks actually fight?" is measured, not assumed.
    """
    g1 = torch.autograd.grad(lg, shared, retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(la, shared, retain_graph=True, allow_unused=True)
    f1 = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten()
                    for x, p in zip(g1, shared)])
    f2 = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten()
                    for x, p in zip(g2, shared)])
    dot = float(torch.dot(f1, f2))
    n1, n2 = float(f1.norm()), float(f2.norm())
    cos = dot / max(n1 * n2, 1e-12)
    p1, p2 = f1, f2
    if dot < 0:
        p1 = f1 - (dot / max(float(f2.dot(f2)), 1e-12)) * f2
        p2 = f2 - (dot / max(float(f1.dot(f1)), 1e-12)) * f1
    comb = p1 + p2
    # write the surgered gradient back, then let the heads' own gradients flow normally
    (lg + la).backward()
    i = 0
    for p in shared:
        n = p.numel()
        if p.grad is not None:
            p.grad.copy_(comb[i:i + n].view_as(p))
        i += n
    return cos


def prior_gen_loss(model, dva, crit, dev):
    """Generative loss with the conditioning path STRUCTURALLY BYPASSED -- the frozen prior.

    Not "the model with its gate set to zero": this never calls trunk() or FusionBlock at all, so
    it cannot be fooled by a conditioning path that leaks around the gate. Row-weighted exactly as
    evaluate3 weights its modes (`* k` then `/ n`), because a reference averaged differently from
    the thing it is compared against is not a reference.
    """
    model.eval()
    tot = n = 0.0
    with torch.no_grad():
        for b in dva:
            if b is None:
                continue
            src, sm, tgt = b[0].to(dev), b[1].to(dev), b[2].to(dev)
            k = src.size(0)
            mem = model.encode(src, sm)
            tm = (tgt[:, :-1] != 0).unsqueeze(-2) & T.subsequent_mask(tgt.size(1) - 1).to(dev)
            lo = model.generator(model.decode(mem, sm, tgt[:, :-1], tm))
            tot += float(crit(lo.reshape(-1, lo.size(-1)), tgt[:, 1:].reshape(-1))) * k
            n += k
    model.train()
    return tot / max(n, 1)


def evaluate3(model, dva, crit, aux_crit, dev, draws=8, seed=12345):
    """dep_aux MUST be averaged over SEEDED derangement draws, not read off a single draw.

    MEASURED, and it corrected my own prediction. I expected the true-derangement fix to move
    dep_aux by ~0.15 pt (3% contamination x a ~5 pt effect). Re-scoring the four finished arms
    moved two of them by 1.5-2.0 pt (pcgrad +3.7 -> +5.7, alt +6.9 -> +8.4) and left two exactly
    unchanged. That spread is NOT the fixed-point fix -- it is the derangement being resampled.
    A single random derangement therefore carries ~2 pt of draw noise against effects of 3.7-8.4
    pt, i.e. 25-50% of the quantity being reported, which is easily enough to reorder the arms.

    So the derangement is now SEEDED (identical draws for every arm, making the contrast paired)
    and AVERAGED over `draws`. The per-draw spread is returned so the noise is reported beside
    the effect rather than assumed away.
    """
    """true / gate-off / deranged-at-eval, plus aux accuracy. lg and la reported SEPARATELY.

    v2 logged `lg + lam*la` as `valid`, with a DIFFERENT lam per arm, which made the arms
    non-comparable on their own recorded metric. Never again: the generative number reported here
    is lg and nothing else.
    """
    model.eval()
    out = {}
    with torch.no_grad():
        for mode in ('true', 'gateoff', 'shuffled'):
            g = model.gate_off() if mode == 'gateoff' else None
            # the deterministic modes need one pass; only `shuffled` is stochastic
            nd = draws if mode == 'shuffled' else 1
            per_draw = []
            for d in range(nd):
                if mode == 'shuffled':
                    torch.manual_seed(seed + d)      # SAME draws for every arm -> paired contrast
                tot = n = 0.0; accs = []
                for b in dva:
                    if b is None:
                        continue
                    k = b[0].size(0)
                    lg, la, acc = task_losses(model, crit, aux_crit, b, dev,
                                              shuffle_cond=(mode == 'shuffled'))
                    tot += float(lg) * k; n += k
                    if acc.numel():
                        accs.append(float(acc.sum()))
                per_draw.append((tot / max(n, 1), sum(accs) / max(n, 1)))
            out[mode] = sum(x[0] for x in per_draw) / len(per_draw)
            out[mode + '_aux'] = sum(x[1] for x in per_draw) / len(per_draw)
            if mode == 'shuffled' and nd > 1:
                a_ = [x[1] for x in per_draw]
                out['shuffled_aux_spread'] = max(a_) - min(a_)
            if g is not None:
                model.gate_restore(g)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    # MUST match v2's default. covrxn_clean has 407 valid rows and covrxn_clean2 has 406; every v2
    # arm on disk was trained and scored on the latter, so defaulting to the former would make
    # every v3-vs-v2 comparison cross an estimator boundary.
    ap.add_argument('--data', default='data/covrxn_clean2')
    # NOT required: --rescore writes to <ckpt>_rescore_<split>.json and never touches --out.
    # Demanding it made every rescore invocation fail argparse BEFORE running, and a driver that
    # sent stderr to /dev/null reported RESCORE_ALL_DONE over eight silent usage errors.
    ap.add_argument('--out', default='')
    ap.add_argument('--prior', default=T.PRIOR)
    ap.add_argument('--no-rxn', action='store_true')
    ap.add_argument('--no-pocket', action='store_true')
    ap.add_argument('--shuffle-train', action='store_true')
    ap.add_argument('--balance', default='uw', choices=('fixed', 'uw', 'pcgrad', 'alt'))
    ap.add_argument('--lam', type=float, default=1.0)     # --balance fixed only
    ap.add_argument('--use-fp', action='store_true')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--aug', type=int, default=20)
    ap.add_argument('--n-tok', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20260921)
    ap.add_argument('--device', default='cuda')
    # RE-SCORE, DO NOT RETRAIN. The derangement fix touches only the `shuffled` EVAL mode, so
    # valid lg, the gate and aux accuracy are untouched by it -- only dep_aux moves. Retraining
    # arms whose training was never affected would burn GPU and, worse, introduce run-to-run
    # variance into a contrast that is currently exact. --rescore loads a finished checkpoint and
    # re-runs evaluate3 under the CURRENT code, so every arm lands on ONE estimator.
    ap.add_argument('--rescore', default='', help='path to a *_best.pt to re-evaluate')
    # TWO-PHASE TRAINING. Every CovRXN arm so far learned covalent chemistry from 2,360 pairs
    # (581 distinct hits) with 1.75M trainable parameters -- the over-parameterised regime behind
    # #229, where a SCRAMBLED-pocket control beat every real-conditioning arm on four surfaces.
    # Phase A pretrains the SMILES path and the REACTION arm on 237,531 verified covalent
    # reactions (101x the complex set, pocket all-zero so the pocket arm is untouched); phase B
    # loads those weights with --init-from and fine-tunes on the real complexes where the pocket
    # finally carries signal. This is the missing pretraining stage, not a new architecture.
    ap.add_argument('--init-from', default='', help='phase-A *_best.pt to initialise from')
    ap.add_argument('--fresh-pocket', action='store_true',
                    help='do NOT carry pocket_enc from phase A (it saw only all-zero pockets)')
    ap.add_argument('--split', default='valid', help='valid | test | mpro -- Mpro is its own fold')
    a = ap.parse_args()
    if not a.rescore and not a.out:
        ap.error('--out is required for a training run (it is unused by --rescore)')
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = a.device

    if a.rescore:
        _peek = torch.load(a.rescore, map_location='cpu', weights_only=False)['network_state']
        _fp = any(k.startswith('fp_proj.') for k in _peek)
        if _fp != a.use_fp:
            print('  use_fp read from WEIGHTS: %s (command line said %s)' % (_fp, a.use_fp))
        a.use_fp = _fp
        del _peek

    ck = torch.load(a.prior, map_location='cpu', weights_only=False)
    _v = ck['vocabulary']
    vocab = _v if isinstance(_v, Vocabulary) else Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = SMILESTokenizer(); npm = dict(ck['network_parameter'])
    model = CovRXN3(use_rxn=not a.no_rxn, use_pocket=not a.no_pocket,
                    n_tok=a.n_tok, heads=a.heads, use_fp=a.use_fp, **npm)
    NEW = ('rxn_enc', 'pocket_enc', 'fuse', 'pool', 'aux', 'aux_fuse', 'ln_m', 'ln_c',
           'ln_ma', 'fp_proj', 'log_var')
    missing, _ = model.load_state_dict(ck['network_state'], strict=False)
    bad = [k for k in missing if k.split('.')[0] not in NEW]
    if bad:
        print('FATAL prior mismatch: %s' % bad[:5]); return 2
    if a.init_from:
        # Phase B: overwrite the prior with phase-A weights. strict=False because phase A may
        # lack fp_proj if this arm uses --use-fp; anything else unexpected is a real mismatch.
        pa = torch.load(a.init_from, map_location='cpu', weights_only=False)['network_state']
        if a.fresh_pocket:
            drop = [k for k in pa if k.startswith('pocket_enc.')]
            for k in drop:
                pa.pop(k)
            print('  --fresh-pocket: dropped %d pocket_enc tensors from phase A '
                  '(it only ever saw all-zero pockets)' % len(drop))
        m2, u2 = model.load_state_dict(pa, strict=False)
        assert not u2, 'phase-A checkpoint has unexpected keys: %s' % u2[:5]
        print('  PHASE B: initialised from %s (%d tensors, %d left at prior/random)'
              % (os.path.basename(a.init_from), len(pa), len(m2)))
    model.to(dev)

    ntr = nfz = 0
    for n_, p_ in model.named_parameters():
        if n_.split('.')[0] in NEW:
            ntr += p_.numel()
        else:
            p_.requires_grad_(False); nfz += p_.numel()
    print('  base FROZEN | trainable %d (%.2f%%)' % (ntr, 100.0 * ntr / max(ntr + nfz, 1)))

    tr = CovData3(os.path.join(a.data, 'train.jsonl'), vocab, tok, aug=a.aug, seed=a.seed,
                  want_fp=a.use_fp)
    va = CovData3(os.path.join(a.data, a.split + '.jsonl'), vocab, tok, aug=1, want_fp=a.use_fp)
    n_valid = len(va.rows)
    ys = [nuc_label(np.asarray(r['rxn'])) for r in va.rows]
    floor = max(ys.count(c) for c in set(ys) if c >= 0) / max(sum(1 for y in ys if y >= 0), 1)
    # EXPLICIT, SEEDED GENERATOR. Without it, shuffle=True draws its per-epoch permutation from
    # the GLOBAL torch RNG, and evaluate3 calls torch.manual_seed(12345 + d) for its derangement
    # draws -- including the step-0 gate check, which runs BEFORE the first epoch. So the global
    # state at the first __iter__ was manual_seed(12345 + draws - 1) for EVERY run, and the batch
    # order was identical no matter what --seed said.
    #
    # MEASURED, which is how this was caught: B_froma at --seed 20260921 and B_froma_s101 at
    # --seed 101 produced BIT-IDENTICAL epochs (ep0 lg 0.5918 la 0.0577 VALID 0.8450 gate -0.3147
    # aux 71.9% dep_aux +35.2). --init-from overwrites all 313 trainable tensors from phase A, so
    # init is seed-independent too, and with the batch order also fixed there was nothing left for
    # the seed to move. Every "seed replicate" of an --init-from arm would have been a duplicate
    # reported as an independent draw. Scratch arms DID vary, because their new modules are
    # randomly initialised -- which is exactly why the bug survived a casual look.
    #
    # Second reason this generator belongs here: it decouples TRAINING order from EVALUATION RNG
    # consumption, so changing evaluate3's `draws` can no longer silently change training.
    _gtr = torch.Generator(); _gtr.manual_seed(a.seed)
    dtr = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=True,
                                      collate_fn=collate3, drop_last=True, generator=_gtr)
    # The valid FILE is protein-ordered; without this seeded permutation the within-batch
    # derangement swaps pockets between rows of the SAME protein and is close to a no-op.
    va = torch.utils.data.Subset(
        va, torch.randperm(len(va), generator=torch.Generator().manual_seed(12345)).tolist())
    dva = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False, collate_fn=collate3)
    print('%s | balance %s | fp %s | train %d (x%d) valid %d | aux floor %.1f%%'
          % (V3, a.balance, a.use_fp, len(tr.rows), a.aug, n_valid, 100 * floor), flush=True)

    crit = nn.CrossEntropyLoss(ignore_index=0)
    aux_crit = nn.CrossEntropyLoss(ignore_index=-100)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr)
    shared = [p for n_, p in model.named_parameters()
              if p.requires_grad and n_.split('.')[0] in ('rxn_enc', 'pocket_enc', 'fuse')]

    if a.rescore:
        ck2 = torch.load(a.rescore, map_location=dev, weights_only=False)
        miss, unexp = model.load_state_dict(ck2['network_state'], strict=False)
        assert not unexp, unexp[:5]
        model.to(dev)
        ev = evaluate3(model, dva, crit, aux_crit, dev)
        rec = {'rescored_from': a.rescore, 'split': a.split,
               'derangement': 'v2 (true derangement, asserted)',
               'valid_lg': ev['true'], 'gateoff': ev['gateoff'],
               'aux': ev['true_aux'], 'aux_shuffled': ev['shuffled_aux'],
               'aux_floor': floor, 'dep_gen': ev['gateoff'] - ev['true'],
               'dep_aux': ev['true_aux'] - ev['shuffled_aux']}
        rec['shuffled_aux_spread'] = ev.get('shuffled_aux_spread')
        print('  RESCORE %s [%s] | lg %.4f | aux %.1f%% (floor %.1f%%) | dep_aux %+.1f pt '
              '(8 seeded draws, spread %.1f pt)'
              % (os.path.basename(a.rescore), a.split, rec['valid_lg'], 100 * rec['aux'],
                 100 * floor, 100 * rec['dep_aux'],
                 100 * (ev.get('shuffled_aux_spread') or 0.0)), flush=True)
        json.dump(rec, open(a.rescore.replace('_best.pt', '_rescore_%s.json' % a.split), 'w'),
                  indent=2)
        return 0

    # SANITY, FATAL: gate-off must be an EXACT removal of the conditioning, i.e. it must reproduce
    # the FROZEN PRIOR. That is the property the gate-off ablation depends on, and it is what the
    # comment here always claimed.
    #
    # WHAT THIS USED TO TEST, and why it was wrong. It asserted `true == gateoff`, which holds only
    # while the gate is still at its zero INIT -- it never touched the prior at all, so its own
    # failure message named a quantity it had not computed. For a scratch run the two coincide and
    # nothing was noticed. For a `--init-from` run they MUST differ: phase A leaves the gate at
    # tanh(g) = -0.2810, so the conditioning is genuinely live at step 0 and `true != gateoff` is
    # the CORRECT state. The old check FATALed the first phase-B arm for being set up properly.
    #
    # The replacement is strictly stronger: it compares gate-off against a reference computed with
    # the fusion structurally bypassed (encode -> decode -> generator, frozen weights only), so it
    # catches any path by which conditioning could survive a zeroed gate. On a scratch run it still
    # implies the old identity, so no coverage is lost.
    ref = prior_gen_loss(model, dva, crit, dev)
    e0 = evaluate3(model, dva, crit, aux_crit, dev)
    if abs(e0['gateoff'] - ref) > 1e-6:
        print('  FATAL: gate-off is NOT an exact removal -- gateoff %.6f vs frozen prior %.6f'
              % (e0['gateoff'], ref)); return 2
    print('  step0 gate check OK: gateoff == prior == %.6f | true %.6f (gate %+.4f)'
          % (ref, e0['true'], float(torch.tanh(model.fuse.gate))), flush=True)

    hist = []
    for ep in range(a.epochs):
        t0 = time.time(); sg = sa = nb = 0.0; coss = []
        for i, b in enumerate(dtr):
            if b is None:
                continue
            lg, la, _ = task_losses(model, crit, aux_crit, b, dev, shuffle_cond=a.shuffle_train)
            opt.zero_grad()
            if a.balance == 'fixed':
                (lg + a.lam * la).backward()
            elif a.balance == 'uw':
                s = model.log_var
                (torch.exp(-s[0]) * lg + s[0] / 2 + torch.exp(-s[1]) * la + s[1] / 2).backward()
            elif a.balance == 'alt':
                (lg if i % 2 == 0 else la).backward()
            else:
                coss.append(pcgrad_step(model, opt, lg, la, shared))
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sg += float(lg); sa += float(la); nb += 1
        ev = evaluate3(model, dva, crit, aux_crit, dev)
        rec = {'epoch': ep, 'train_lg': sg / max(nb, 1), 'train_la': sa / max(nb, 1),
               'secs': round(time.time() - t0, 1), 'gate': float(torch.tanh(model.fuse.gate)),
               'aux_floor': floor, **ev}
        if coss:
            rec['grad_cos'] = sum(coss) / len(coss)
        if a.balance == 'uw':
            rec['w_gen'] = float(torch.exp(-model.log_var[0]))
            rec['w_aux'] = float(torch.exp(-model.log_var[1]))
        # DEPENDENCE, not benefit: how much the model's own predictions rely on the channel.
        rec['dep_gen'] = ev['gateoff'] - ev['true']
        rec['dep_aux'] = ev['true_aux'] - ev['shuffled_aux']
        hist.append(rec)
        print('  ep%-2d lg %.4f la %.4f | VALID lg %.4f | gate %+.4f | aux %.1f%% '
              '(floor %.1f%%) | dep_aux %+.1f pt%s'
              % (ep, rec['train_lg'], rec['train_la'], ev['true'], rec['gate'],
                 100 * ev['true_aux'], 100 * floor, 100 * rec['dep_aux'],
                 (' | cos %+.3f' % rec['grad_cos']) if coss else ''), flush=True)
        if ev['true'] <= min(h['true'] for h in hist):
            torch.save({'network_state': model.state_dict(), 'network_parameter': npm,
                        'vocabulary': vocab, 'v3': vars(a)}, '%s_best.pt' % a.out)
    json.dump({'args': vars(a), 'aux_floor': floor, 'history': hist},
              open('%s_history.json' % a.out, 'w'), indent=2)
    print('DONE %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
