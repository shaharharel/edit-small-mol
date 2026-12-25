"""Does an LLM's molecular representation add anything to a fingerprint for a potency DELTA?

The architectures here all answer the same question in the frame this project validated: predict
F(before, edit) rather than F(after) - F(before). FiLMDelta won Phase 2 (MAE 0.616 vs Subtraction
0.668) and DualStreamFiLM won Phase 4 by gating a reaction fingerprint against the Morgan
difference (0.575). The open question is whether a frozen 14B chemistry LLM's hidden state is a
THIRD stream worth gating in, or whether it is -- as Phase 1's embedder ranking suggests, with every
pretrained transformer behind Morgan FP -- information a fingerprint already carries.

THE DESIGN CONSTRAINT THAT DOMINATES EVERYTHING ELSE. The LLM state is 5120-dimensional and ZAP70
offers ~1,400 training pairs. Feeding 5120 dimensions straight into an MLP on that many rows is
hopeless, and the first probe showed exactly the symptom: arms containing the raw LLM state swung
0.62-0.80 MAE across seeds while the Morgan arm sat inside its own noise band. So the LLM stream is
ALWAYS projected before it meets the predictor, and the projection is the architecture:

    LLMProjection       a learned low-rank bottleneck, trained with the head
    GatedLLMFusion      two streams (fingerprint, projected LLM), a learned scalar gate per
                        example, FiLM conditioning on the fused edit vector

WHAT THE GATE BUYS, AND WHY IT IS THE MEASUREMENT. A plain concatenation cannot tell us whether the
LLM helped: the head may ignore those dimensions and we would see only that nothing broke. A gate
produces a number per example -- how much LLM stream was admitted -- so "the LLM contributed" becomes
an observable rather than an inference from a 0.01 MAE difference. `gate_stats` returns it.

ANTISYMMETRY IS NOT ASSUMED. delta(A->B) = -delta(B->A) holds for the label but not for any of these
networks, and Phase 3's augmented variant exists because enforcing it helps. The edit vector here is
the plain difference in each space, so the same augmentation applies and is left to the caller.
"""
import torch
import torch.nn as nn


class LLMProjection(nn.Module):
    """Low-rank bottleneck for a frozen LLM state, trained jointly with the head.

    LayerNorm first, because hidden states from a decoder carry a large shared component -- the
    extracted vectors here had mean pairwise cosine 0.907 -- and an un-normalised projection spends
    its capacity on that constant instead of on what separates molecules.
    """

    def __init__(self, in_dim, out_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class FiLMBlock(nn.Module):
    """Scale-and-shift an input by a conditioning vector -- the Phase 2 winner's mechanism."""

    def __init__(self, feat_dim, cond_dim):
        super().__init__()
        self.to_gamma = nn.Linear(cond_dim, feat_dim)
        self.to_beta = nn.Linear(cond_dim, feat_dim)
        # gamma starts at 1 and beta at 0, so an untrained block is the identity and the model does
        # not begin by destroying its own input
        nn.init.zeros_(self.to_gamma.weight)
        nn.init.ones_(self.to_gamma.bias)
        nn.init.zeros_(self.to_beta.weight)
        nn.init.zeros_(self.to_beta.bias)

    def forward(self, x, cond):
        return x * self.to_gamma(cond) + self.to_beta(cond)


class GatedLLMFusionDelta(nn.Module):
    """Delta prediction from a fingerprint stream and a projected frozen-LLM stream.

    forward(fp_a, fp_b, llm_a, llm_b) -> (prediction, gate)

    The two streams are encoded separately, their EDIT vectors (b - a) are formed in each space,
    and a gate decides per example how much of the LLM edit to admit. The fused edit conditions a
    FiLM stack over the baseline molecule, which is the f(before | edit) form this project
    validated rather than a difference of two independent predictions.
    """

    def __init__(self, fp_dim, llm_dim, hidden=256, llm_proj=256, dropout=0.1,
                 use_llm=True, use_fp=True):
        super().__init__()
        assert use_llm or use_fp, 'a model with neither stream has no input'
        self.use_llm, self.use_fp = use_llm, use_fp
        if use_fp:
            self.fp_enc = nn.Sequential(nn.Linear(fp_dim, hidden), nn.GELU(),
                                        nn.Dropout(dropout))
        if use_llm:
            self.llm_proj = LLMProjection(llm_dim, llm_proj, dropout)
            self.llm_enc = nn.Sequential(nn.Linear(llm_proj, hidden), nn.GELU(),
                                         nn.Dropout(dropout))
        cond_dim = hidden * (int(use_fp) + int(use_llm))
        if use_fp and use_llm:
            # one scalar per example, from both edit vectors: how much LLM to let through
            self.gate = nn.Sequential(nn.Linear(cond_dim, hidden), nn.GELU(),
                                      nn.Linear(hidden, 1), nn.Sigmoid())
        self.base_enc = nn.Sequential(nn.Linear(cond_dim, hidden), nn.GELU(),
                                      nn.Dropout(dropout))
        self.film1 = FiLMBlock(hidden, cond_dim)
        self.film2 = FiLMBlock(hidden // 2, cond_dim)
        self.mid = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Linear(hidden // 2, 1)

    def _encode(self, fp, llm):
        parts = []
        if self.use_fp:
            parts.append(self.fp_enc(fp))
        if self.use_llm:
            parts.append(self.llm_enc(self.llm_proj(llm)))
        return parts

    def forward(self, fp_a, fp_b, llm_a, llm_b):
        a_parts = self._encode(fp_a, llm_a)
        b_parts = self._encode(fp_b, llm_b)
        edits = [b - a for a, b in zip(a_parts, b_parts)]
        gate = None
        if self.use_fp and self.use_llm:
            gate = self.gate(torch.cat(edits, dim=-1))
            # the fingerprint edit always passes; the LLM edit is admitted in proportion to the
            # gate, so gate -> 0 recovers the fingerprint-only model exactly
            edits = [edits[0], edits[1] * gate]
        cond = torch.cat(edits, dim=-1)
        h = self.base_enc(torch.cat(a_parts, dim=-1))
        h = self.film1(h, cond)
        h = self.mid(h)
        h = self.film2(h, cond)
        return self.out(h).squeeze(-1), gate


class SubtractionBaseline(nn.Module):
    """F(mol) trained on absolute values; the delta is the difference of two predictions.

    The control the whole edit-effect claim is measured against. It is given the SAME inputs as the
    fusion model, including the LLM stream, so a win cannot be attributed to the representation
    when it belongs to the architecture.
    """

    def __init__(self, fp_dim, llm_dim, hidden=256, llm_proj=256, dropout=0.1,
                 use_llm=True, use_fp=True):
        super().__init__()
        self.use_llm, self.use_fp = use_llm, use_fp
        in_dim = 0
        if use_fp:
            in_dim += fp_dim
        if use_llm:
            self.llm_proj = LLMProjection(llm_dim, llm_proj, dropout)
            in_dim += llm_proj
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1))

    def _one(self, fp, llm):
        parts = []
        if self.use_fp:
            parts.append(fp)
        if self.use_llm:
            parts.append(self.llm_proj(llm))
        return self.net(torch.cat(parts, dim=-1)).squeeze(-1)

    def forward(self, fp_a, fp_b, llm_a, llm_b):
        return self._one(fp_b, llm_b) - self._one(fp_a, llm_a), None


def gate_stats(gates):
    """Summarise the admitted-LLM fraction over a set of examples."""
    if gates is None or not len(gates):
        return None
    g = torch.cat([x.detach().flatten() for x in gates]).float()
    return {'mean': float(g.mean()), 'sd': float(g.std()), 'min': float(g.min()),
            'max': float(g.max()), 'frac_above_0.5': float((g > 0.5).float().mean())}
