#!/usr/bin/env python3
"""Adversarial audit of the SPECIFICITY GAP metric used to steer the R (rationale) arm.

The metric under attack:

    toks(s) = set(re.findall(r'[a-z]{4,}', s.lower()))
    own   = mean_i J(toks(gen_i), toks(ref_i))
    other = mean_i J(toks(gen_i), toks(ref_{(i+457) % n}))
    gap   = own - other                                    over n = 1176 held-out prompts

Five attacks:
  A1  null fairness      -- is row i+457 a fair "different row"?  (ordering, contamination,
                            random-permutation null, cross-doc null, same-doc/hard null)
  A2  error bars         -- paired bootstrap on the gap, and on arm-vs-arm differences
  A3  length confound    -- does the gap track generated length? length-matched filler probe
  A4  adversaries        -- generators that should score ~0: corpus mode, target-name padding,
                            nearest-train-prompt reference retrieval, boilerplate, ...
  A5  replacement metric -- within-document discrimination AUC on IDF-weighted content tokens

Usage:
  /opt/miniconda3/envs/quris/bin/python -I experiments/covalentformer/v6/r_metric_attack.py \
      --out data/r_iteration/metric_attack.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re

import numpy as np
import scipy.sparse as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
EVAL = os.path.join(ROOT, 'data/v6_eval/v6_heldout_eval.jsonl')
GENS = os.path.join(ROOT, 'data/v6_results')
CORPUS_CAP = os.path.join(ROOT, 'data/v6_corpus_all/sft_pocket_inputcap3.jsonl')
CORPUS_9K = os.path.join(ROOT, 'data/v6_corpus_all/sft_pocket_9k.jsonl')
STRIDE = 457
SEED = 20261203

ARMS = [
    ('v6Rcap_ck1200', 'gens_v6Rcap_ck1200.jsonl'),
    ('v6Rcap_ck600', 'gens_v6Rcap_ck600.jsonl'),
    ('v6Rbig_ck400', 'gens_v6Rbig_ck400.jsonl'),
    ('v6Rbig_ck1000', 'gens_v6Rbig_ck1000.jsonl'),
    ('v6R', 'gens_v6R.jsonl'),
    ('v6R_temp09', 'gens_v6R_temp09.jsonl'),
    ('v53ctrl', 'gens_v53ctrl_heldout.jsonl'),
    ('zeroshot', 'gens_zeroshot_heldout.jsonl'),
    # NOTE: gens_ladder_*.jsonl are M-arm (molecule-only) generations -- their completions
    # contain no rationale at all, so they score an exact 0 and are excluded. The
    # "shuffled-rationale null +0.009" quoted in the brief comes from a different eval.
]

TOKRE = re.compile(r'[a-z]{4,}')


def toks(s):
    return set(TOKRE.findall((s or '').lower()))


def rationale_of(c):
    return (c or '').split('SMILES:')[0].strip()


def readl(p):
    with open(p) as fh:
        return [json.loads(l) for l in fh if l.strip()]


# ---------------------------------------------------------------- sparse Jaccard machinery
class TokSpace:
    """Binary token-set matrices + exact pairwise Jaccard via sparse intersection counts."""

    def __init__(self):
        self.vocab = {}

    def mat(self, tokensets, fit=True):
        rows, cols = [], []
        for i, ts in enumerate(tokensets):
            for t in ts:
                j = self.vocab.get(t)
                if j is None:
                    if not fit:
                        continue
                    j = len(self.vocab)
                    self.vocab[t] = j
                rows.append(i)
                cols.append(j)
        m = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(tokensets), max(len(self.vocab), 1)),
        )
        return m


def jac_rowwise(A_sets, B_sets):
    """Elementwise Jaccard of aligned lists of token sets."""
    out = np.zeros(len(A_sets), dtype=np.float64)
    for i, (a, b) in enumerate(zip(A_sets, B_sets)):
        u = len(a | b)
        out[i] = (len(a & b) / u) if u else 0.0
    return out


def jac_block(A, B, sizeA, sizeB):
    """Full Jaccard matrix between sparse binary matrices A (nxV) and B (mxV)."""
    inter = (A @ B.T).toarray().astype(np.float64)
    union = sizeA[:, None] + sizeB[None, :] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        J = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    return J


# ---------------------------------------------------------------- bootstrap
def boot_ci(per_row, nboot=5000, seed=SEED, alpha=0.05):
    """Paired bootstrap over rows of a per-row statistic (mean reported)."""
    rng = np.random.default_rng(seed)
    n = len(per_row)
    idx = rng.integers(0, n, size=(nboot, n))
    draws = per_row[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(per_row.mean()), float(lo), float(hi), float(draws.std(ddof=1)), draws


def p_two_sided(draws, null=0.0):
    """Bootstrap two-sided p-value for mean != null (percentile method)."""
    frac = float((draws <= null).mean())
    frac = min(frac, 1.0 - frac)
    return max(2.0 * frac, 1.0 / (len(draws) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'data/r_iteration/metric_attack.json'))
    ap.add_argument('--nboot', type=int, default=5000)
    ap.add_argument('--nperm', type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    R = {}

    ev = readl(EVAL)
    n = len(ev)
    refs = [r['ref_reason'] for r in ev]
    ref_t = [toks(x) for x in refs]
    docs = np.array([r['doc_id'] for r in ev])
    tgts = np.array([r.get('target_chembl_id') or '?' for r in ev])
    tgt_names = [r.get('target') or '' for r in ev]
    prompts = [r['prompt'] for r in ev]

    # ============================================================ A1 null fairness: ordering
    blocks, cur, k = [], docs[0], 0
    for d in docs:
        if d == cur:
            k += 1
        else:
            blocks.append(int(k)); cur = d; k = 1
    blocks.append(int(k))
    same_doc_457 = float(np.mean([docs[i] == docs[(i + STRIDE) % n] for i in range(n)]))
    same_tgt_457 = float(np.mean([tgts[i] == tgts[(i + STRIDE) % n] for i in range(n)]))
    cnt_d = collections.Counter(docs.tolist())
    cnt_t = collections.Counter(tgts.tolist())
    exp_doc = sum(v * (v - 1) for v in cnt_d.values()) / (n * (n - 1))
    exp_tgt = sum(v * (v - 1) for v in cnt_t.values()) / (n * (n - 1))
    R['ordering'] = {
        'n': n, 'n_docs': len(cnt_d), 'n_targets': len(cnt_t),
        'n_contiguous_doc_runs': len(blocks), 'block_sizes': blocks,
        'perfectly_block_ordered': len(blocks) == len(cnt_d),
        'stride457_frac_same_doc': same_doc_457,
        'stride457_frac_same_target': same_tgt_457,
        'random_perm_expected_frac_same_doc': exp_doc,
        'random_perm_expected_frac_same_target': exp_tgt,
        'median_doc_size': float(np.median(blocks)),
        'frac_rows_in_docs_ge2': float(np.mean([cnt_d[d] >= 2 for d in docs])),
    }

    # partner index sets
    by_doc = collections.defaultdict(list)
    for i, d in enumerate(docs):
        by_doc[d].append(i)
    cross_doc_pool = {d: np.array([i for i in range(n) if docs[i] != d]) for d in by_doc}
    stride_idx = np.array([(i + STRIDE) % n for i in range(n)])

    # ============================================================ generated texts
    gens = {}
    for name, fn in ARMS:
        p = os.path.join(GENS, fn)
        if not os.path.exists(p):
            continue
        rows = readl(p)
        assert len(rows) == n, (name, len(rows))
        assert all(rows[i]['eval_id'] == ev[i]['eval_id'] for i in range(n)), name
        gens[name] = [rationale_of(r.get('completion')) for r in rows]

    # ============================================================ A4 adversarial generators
    corpus_all = readl(CORPUS_CAP) if os.path.exists(CORPUS_CAP) else []
    eval_docs = set(docs.tolist())
    eval_tgt = set(tgts.tolist())
    # STRICT: only split=='train' rows, and defensively drop any eval doc
    corpus = [c for c in corpus_all
              if c.get('split') == 'train' and c['doc_id'] not in eval_docs]
    corpus_val = [c for c in corpus_all if c.get('split') != 'train']
    corp_sent = [c.get('sentence') or rationale_of(c.get('completion')) for c in corpus]
    corp_tgt = set(c.get('target_chembl_id') for c in corpus)
    R['corpus'] = {
        'n_corpus_rows_total': len(corpus_all),
        'n_train_rows_used': len(corpus),
        'n_val_rows_excluded': len(corpus_val),
        'train_doc_overlap_with_eval': len(set(c['doc_id'] for c in corpus) & eval_docs),
        'val_rows_that_are_eval_tasks': sum(c['task_id'] in set(r['task_id'] for r in ev)
                                            for c in corpus_val),
        'target_overlap_train_eval': len(corp_tgt & eval_tgt),
        'n_eval_targets': len(eval_tgt),
        'note': 'target identity DOES cross the split; document identity does not',
    }

    # (a) most common training rationale
    mode_sent, mode_ct = collections.Counter(corp_sent).most_common(1)[0]
    # boilerplate: most common tokens of training rationales, as a bag
    tok_df = collections.Counter()
    for s in corp_sent:
        tok_df.update(toks(s))
    ref_len = np.array([len(t) for t in ref_t], dtype=float)
    med_len = int(round(float(np.median(ref_len))))
    top_toks = [t for t, _ in tok_df.most_common(80)]

    adv = {}
    adv['ADV_corpus_mode'] = [mode_sent] * n
    # (b) target name padded to each reference's own token count (oracle length!)
    adv['ADV_targetname_only'] = [tgt_names[i] for i in range(n)]
    pad = []
    for i in range(n):
        base = TOKRE.findall(tgt_names[i].lower())
        need = max(0, int(ref_len[i]) - len(set(base)))
        pad.append(' '.join(base + top_toks[:need]))
    adv['ADV_targetname_pad_oraclelen'] = pad
    # (b2) same, but with a FIXED filler length (no oracle length info)
    adv['ADV_targetname_pad_fixedlen'] = [
        ' '.join(TOKRE.findall(tgt_names[i].lower()) + top_toks[:med_len]) for i in range(n)]
    # (c) top-k boilerplate at median reference length, identical for every row
    adv['ADV_boilerplate_medlen'] = [' '.join(top_toks[:med_len])] * n
    # (c2) PURE LENGTH ORACLE: same boilerplate, truncated to each row's own reference token
    #      count. No content, no target name -- only the reference's length is used.
    adv['ADV_boilerplate_ORACLELEN'] = [' '.join(top_toks[:max(1, int(ref_len[i]))])
                                        for i in range(n)]
    # (d) the whole top-80 boilerplate bag (long, maximises recall)
    adv['ADV_boilerplate_top80'] = [' '.join(top_toks)] * n
    # (d2) best constant string: the single training rationale with max mean own-Jaccard is
    #      unavailable without eval access; use the highest-frequency training rationale tokens
    #      at the length that maximises own-Jaccard (found by the sweep below) -- see A3.

    # (e) nearest-train-prompt retrieval: emit that training row's rationale
    ts = TokSpace()
    corp_prompt_t = [toks(c['prompt']) for c in corpus]
    Mc = ts.mat(corp_prompt_t, fit=True)
    Me = ts.mat([toks(p) for p in prompts], fit=True)
    Mc = sp.csr_matrix((Mc.data, Mc.indices, Mc.indptr), shape=(Mc.shape[0], Me.shape[1]))
    sc = np.asarray(Mc.sum(axis=1)).ravel()
    se = np.asarray(Me.sum(axis=1)).ravel()
    best = np.zeros(n, dtype=int)
    bestv = np.zeros(n)
    CH = 2000
    for s in range(0, Mc.shape[0], CH):
        J = jac_block(Me, Mc[s:s + CH], se, sc[s:s + CH])
        bi = J.argmax(axis=1)
        bv = J[np.arange(n), bi]
        upd = bv > bestv
        best[upd] = bi[upd] + s
        bestv[upd] = bv[upd]
    adv['ADV_retrieve_nearest_train_prompt'] = [corp_sent[j] for j in best]
    R['retrieval'] = {'mean_prompt_jaccard_to_nearest_train': float(bestv.mean())}

    # (e2) LEAKAGE PROBE, not a fair baseline: retrieve over the val rows too (which ARE the
    #      eval references). Shows what the metric scores if corpus access is unrestricted.
    if corpus_val:
        cv_sent = [c.get('sentence') or rationale_of(c.get('completion')) for c in corpus_val]
        tsv = TokSpace()
        Mv = tsv.mat([toks(c['prompt']) for c in corpus_val], fit=True)
        Mev = tsv.mat([toks(p) for p in prompts], fit=True)
        Mv = sp.csr_matrix((Mv.data, Mv.indices, Mv.indptr), shape=(Mv.shape[0], Mev.shape[1]))
        Jv = jac_block(Mev, Mv, np.asarray(Mev.sum(1)).ravel(), np.asarray(Mv.sum(1)).ravel())
        bi = Jv.argmax(axis=1)
        adv['LEAK_retrieve_nearest_val_prompt'] = [cv_sent[j] for j in bi]
        R['retrieval']['mean_prompt_jaccard_to_nearest_val'] = float(Jv[np.arange(n), bi].mean())

    # (f) same, but padded with boilerplate to the reference length (stacking two exploits)
    adv['ADV_retrieve_plus_pad'] = [
        adv['ADV_retrieve_nearest_train_prompt'][i] + ' ' + ' '.join(top_toks[:max(0, int(ref_len[i]) - len(toks(adv['ADV_retrieve_nearest_train_prompt'][i])))])
        for i in range(n)
    ]
    # (g) the true reference: metric ceiling
    adv['CEIL_oracle_reference'] = list(refs)

    allgen = dict(gens)
    allgen.update(adv)
    adv_names = sorted(adv)

    # ------------------------------------------------- target-name token ablation
    # How much of the stride-457 gap survives when every token of the row's target name is
    # removed from BOTH the generation and the reference?
    tgt_tok = [set(TOKRE.findall(t.lower())) for t in tgt_names]
    abl = {}
    for name, texts in allgen.items():
        g_t = [toks(texts[i]) - tgt_tok[i] for i in range(n)]
        r_t = [ref_t[i] - tgt_tok[i] for i in range(n)]
        own = jac_rowwise(g_t, r_t)
        oth = jac_rowwise(g_t, [r_t[(i + STRIDE) % n] - tgt_tok[i] for i in range(n)])
        m, lo, hi, sd, draws = boot_ci(own - oth, nboot=args.nboot)
        abl[name] = {'own': float(own.mean()), 'other457': float(oth.mean()),
                     'gap': m, 'ci95': [lo, hi], 'p_vs_zero': p_two_sided(draws)}
    R['target_name_ablated_gap'] = abl

    # ============================================================ score every generator
    # precompute nulls shared across generators
    perm_sets = []
    for _ in range(args.nperm):
        pm = rng.permutation(n)
        fix = pm == np.arange(n)
        if fix.any():  # make it a derangement-ish: swap fixed points forward
            where = np.flatnonzero(fix)
            pm[where] = pm[(where + 1) % n]
        perm_sets.append(pm)
    perm_sets = np.array(perm_sets)

    crossdoc_partner = np.array([rng.choice(cross_doc_pool[docs[i]]) for i in range(n)])
    # hard null: a different row inside the SAME doc (only rows in docs with >=2 rows)
    hard_mask = np.array([len(by_doc[docs[i]]) >= 2 for i in range(n)])
    samedoc_partner = np.zeros(n, dtype=int)
    for i in range(n):
        pool = [j for j in by_doc[docs[i]] if j != i]
        samedoc_partner[i] = rng.choice(pool) if pool else i
    # repeat same-doc null over many draws for stability
    NSD = 200
    samedoc_draws = np.zeros((NSD, n), dtype=int)
    for k2 in range(NSD):
        for i in range(n):
            pool = [j for j in by_doc[docs[i]] if j != i]
            samedoc_draws[k2, i] = rng.choice(pool) if pool else i

    results = {}
    for name, texts in allgen.items():
        g_t = [toks(t) for t in texts]
        own = jac_rowwise(g_t, ref_t)
        # stride null
        oth457 = jac_rowwise(g_t, [ref_t[j] for j in stride_idx])
        # random-permutation null averaged over nperm permutations: compute full matrix once
        tsg = TokSpace()
        Mg = tsg.mat(g_t, fit=True)
        Mr = tsg.mat(ref_t, fit=True)
        Mg = sp.csr_matrix((Mg.data, Mg.indices, Mg.indptr), shape=(Mg.shape[0], Mr.shape[1]))
        sg = np.asarray(Mg.sum(axis=1)).ravel()
        sr = np.asarray(Mr.sum(axis=1)).ravel()
        Jfull = jac_block(Mg, Mr, sg, sr)          # n x n
        ar = np.arange(n)
        # mean over all j != i  == exact expectation of the random-row null
        rowsum = Jfull.sum(axis=1) - Jfull[ar, ar]
        oth_rand_exact = rowsum / (n - 1)
        # cross-doc exact expectation
        oth_crossdoc = np.zeros(n)
        for d, idxs in by_doc.items():
            m = docs == d
            sub = Jfull[np.ix_(m, ~m)]
            oth_crossdoc[m] = sub.mean(axis=1)
        # same-doc exact expectation (hard null)
        oth_samedoc = np.full(n, np.nan)
        for d, idxs in by_doc.items():
            if len(idxs) < 2:
                continue
            ii = np.array(idxs)
            sub = Jfull[np.ix_(ii, ii)]
            np.fill_diagonal(sub, np.nan)
            oth_samedoc[ii] = np.nanmean(sub, axis=1)
        # same-target (different doc not required) exact expectation
        oth_sametgt = np.full(n, np.nan)
        for t, in_t in collections.Counter(tgts.tolist()).items():
            ii = np.flatnonzero(tgts == t)
            if len(ii) < 2:
                continue
            sub = Jfull[np.ix_(ii, ii)]
            np.fill_diagonal(sub, np.nan)
            oth_sametgt[ii] = np.nanmean(sub, axis=1)

        glen = np.array([len(t) for t in g_t], dtype=float)
        ent = {
            'own_mean': float(own.mean()),
            'other_stride457_mean': float(oth457.mean()),
            'other_randomrow_mean': float(oth_rand_exact.mean()),
            'other_crossdoc_mean': float(oth_crossdoc.mean()),
            'other_samedoc_mean': float(np.nanmean(oth_samedoc)),
            'other_sametarget_mean': float(np.nanmean(oth_sametgt)),
            'gen_tokens_mean': float(glen.mean()),
            'gen_tokens_median': float(np.median(glen)),
            'frac_empty_tokens': float((glen == 0).mean()),
            'n_distinct_gens': len(set(texts)),
        }
        for tag, other, mask in [
            ('stride457', oth457, np.ones(n, bool)),
            ('randomrow', oth_rand_exact, np.ones(n, bool)),
            ('crossdoc', oth_crossdoc, np.ones(n, bool)),
            ('samedoc_HARD', oth_samedoc, hard_mask),
            ('sametarget', oth_sametgt, ~np.isnan(oth_sametgt)),
        ]:
            per = (own - other)[mask]
            m, lo, hi, sd, draws = boot_ci(per, nboot=args.nboot, seed=SEED)
            ent['gap_' + tag] = {
                'gap': m, 'ci95': [lo, hi], 'se': sd,
                'p_vs_zero': p_two_sided(draws), 'n_rows': int(mask.sum()),
            }
        # within-doc discrimination AUC on the raw Jaccard (ties count 0.5)
        auc_rows = []
        for d, idxs in by_doc.items():
            if len(idxs) < 2:
                continue
            ii = np.array(idxs)
            sub = Jfull[np.ix_(ii, ii)]
            for a in range(len(ii)):
                s_own = sub[a, a]
                oth = np.delete(sub[a], a)
                auc_rows.append(float((oth < s_own).mean() + 0.5 * (oth == s_own).mean()))
        ent['within_doc_auc_rawjaccard'] = boot_ci(np.array(auc_rows), nboot=args.nboot)[:3]
        ent['_per_row'] = {'own': own, 'oth457': oth457, 'glen': glen,
                           'oth_crossdoc': oth_crossdoc, 'oth_samedoc': oth_samedoc,
                           'hard_mask': hard_mask, 'Jfull': Jfull}
        results[name] = ent

    # ============================================================ A2 arm-vs-arm paired bootstrap
    pair_tests = {}
    base = 'v6Rcap_ck1200'
    if base in results:
        for other in [a for a in results if a != base and not a.startswith(('ADV_', 'CEIL_'))]:
            d_base = results[base]['_per_row']['own'] - results[base]['_per_row']['oth457']
            d_oth = results[other]['_per_row']['own'] - results[other]['_per_row']['oth457']
            diff = d_base - d_oth
            m, lo, hi, sd, draws = boot_ci(diff, nboot=args.nboot)
            pair_tests[f'{base}_minus_{other}'] = {
                'delta_gap': m, 'ci95': [lo, hi], 'se': sd, 'p': p_two_sided(draws)}
    R['arm_vs_arm_stride457'] = pair_tests

    # also arm-vs-arm on the hard null
    pair_hard = {}
    if base in results:
        hm = results[base]['_per_row']['hard_mask']
        for other in [a for a in results if a != base and not a.startswith(('ADV_', 'CEIL_'))]:
            db = (results[base]['_per_row']['own'] - results[base]['_per_row']['oth_samedoc'])[hm]
            do = (results[other]['_per_row']['own'] - results[other]['_per_row']['oth_samedoc'])[hm]
            m, lo, hi, sd, draws = boot_ci(db - do, nboot=args.nboot)
            pair_hard[f'{base}_minus_{other}'] = {
                'delta_gap': m, 'ci95': [lo, hi], 'se': sd, 'p': p_two_sided(draws)}
    R['arm_vs_arm_samedoc_hard'] = pair_hard

    # ============================================================ A3 length confound
    lenr = {}
    for name, ent in results.items():
        pr = ent['_per_row']
        gap = pr['own'] - pr['oth457']
        gl, rl = pr['glen'], ref_len
        def corr(a, b):
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
                return float('nan')
            return float(np.corrcoef(a[ok], b[ok])[0, 1])
        lenr[name] = {
            'gen_len_mean': float(gl.mean()), 'ref_len_mean': float(rl.mean()),
            'len_ratio': float(gl.mean() / rl.mean()),
            'r_gap_vs_genlen': corr(gap, gl),
            'r_own_vs_genlen': corr(pr['own'], gl),
            'r_gap_vs_absLenMismatch': corr(gap, np.abs(gl - rl)),
            'mean_abs_len_mismatch': float(np.nanmean(np.abs(gl - rl))),
        }
    R['length'] = lenr

    # length sweep: constant boilerplate string at increasing length -> gap vs length curve
    sweep = []
    for L in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 50, 80]:
        txt = ' '.join(top_toks[:L])
        g_t = [toks(txt)] * n
        own = jac_rowwise(g_t, ref_t)
        oth = jac_rowwise(g_t, [ref_t[j] for j in stride_idx])
        sweep.append({'n_tokens': L, 'own': float(own.mean()),
                      'other457': float(oth.mean()), 'gap': float((own - oth).mean())})
    R['length_sweep_constant_string'] = sweep

    # ============================================================ A5 proposed metric
    # IDF weights from the TRAINING corpus only (no eval leakage), boilerplate down-weighted
    N = max(len(corp_sent), 1)
    idf = {t: math.log((N + 1) / (df + 1)) for t, df in tok_df.items()}
    default_idf = math.log(N + 1)

    def wsim(a, b):
        """IDF-weighted Jaccard (weighted intersection / weighted union)."""
        if not a and not b:
            return 0.0
        inter = sum(idf.get(t, default_idf) for t in (a & b))
        uni = sum(idf.get(t, default_idf) for t in (a | b))
        return inter / uni if uni > 0 else 0.0

    prop = {}
    auc_store, wds_store, ls_store = {}, {}, {}
    for name, texts in allgen.items():
        g_t = [toks(t) for t in texts]
        auc_rows, mrr_rows, top1, wds_rows, lsauc = [], [], [], [], []
        for d, idxs in by_doc.items():
            if len(idxs) < 2:
                continue
            ii = np.array(idxs)
            S = np.array([[wsim(g_t[a], ref_t[b]) for b in ii] for a in ii])
            Ln = ref_len[ii]
            for a in range(len(ii)):
                s_own = S[a, a]
                oth = np.delete(S[a], a)
                auc_rows.append(float((oth < s_own).mean() + 0.5 * (oth == s_own).mean()))
                rank = 1 + int((oth > s_own).sum()) + 0.5 * int((oth == s_own).sum())
                mrr_rows.append(1.0 / rank)
                top1.append(1.0 if (oth < s_own).all() else 0.0)
                wds_rows.append(float(s_own - oth.mean()))   # IDF-weighted same-doc gap
                # LENGTH-STRATIFIED: only compare against same-doc refs of (near-)equal length,
                # so matching the reference's token count can confer no advantage.
                ok = np.abs(np.delete(Ln, a) - Ln[a]) <= 1
                if ok.any():
                    o2 = oth[ok]
                    lsauc.append(float((o2 < s_own).mean() + 0.5 * (o2 == s_own).mean()))
        auc_rows = np.array(auc_rows); wds_rows = np.array(wds_rows)
        lsauc = np.array(lsauc)
        auc_store[name] = auc_rows; wds_store[name] = wds_rows
        ls_store[name] = lsauc
        m, lo, hi, sd, draws = boot_ci(auc_rows, nboot=args.nboot)
        m2, lo2, hi2, sd2, dr2 = boot_ci(wds_rows, nboot=args.nboot)
        m3, lo3, hi3, sd3, dr3 = boot_ci(lsauc, nboot=args.nboot)
        prop[name] = {
            'LSA_auc': m3, 'LSA_ci95': [lo3, hi3],
            'LSA_p_vs_chance': p_two_sided(dr3 - 0.5), 'LSA_n': int(len(lsauc)),
            'WDA_auc': m, 'ci95': [lo, hi], 'se': sd,
            'p_vs_chance': p_two_sided(draws - 0.5),
            'mrr': float(np.mean(mrr_rows)), 'top1': float(np.mean(top1)),
            'n_rows': int(len(auc_rows)),
            'WDS_idf_gap': m2, 'WDS_ci95': [lo2, hi2], 'WDS_p': p_two_sided(dr2),
        }
    # oracle-normalised fraction-of-achievable + arm-vs-arm on both proposed metrics
    o_auc = prop['CEIL_oracle_reference']['WDA_auc']
    o_wds = prop['CEIL_oracle_reference']['WDS_idf_gap']
    o_lsa = prop['CEIL_oracle_reference']['LSA_auc']
    for name in prop:
        prop[name]['WDA_frac_of_oracle'] = (prop[name]['WDA_auc'] - 0.5) / (o_auc - 0.5)
        prop[name]['WDS_frac_of_oracle'] = prop[name]['WDS_idf_gap'] / o_wds
        prop[name]['LSA_frac_of_oracle'] = (prop[name]['LSA_auc'] - 0.5) / (o_lsa - 0.5)
    pr_tests = {}
    if base in prop:
        for other in [a for a in prop if a != base and not a.startswith(('ADV_', 'CEIL_', 'LEAK'))]:
            for tag, store in [('WDA', auc_store), ('WDS', wds_store), ('LSA', ls_store)]:
                m, lo, hi, sd, draws = boot_ci(store[base] - store[other], nboot=args.nboot)
                pr_tests[f'{tag}:{base}_minus_{other}'] = {
                    'delta': m, 'ci95': [lo, hi], 'p': p_two_sided(draws)}
    R['proposed_arm_vs_arm'] = pr_tests
    R['proposed_within_doc_auc_idf'] = prop

    # headline table
    R['arms'] = {k: {kk: vv for kk, vv in v.items() if kk != '_per_row'} for k, v in results.items()}
    R['meta'] = {'nboot': args.nboot, 'nperm_requested': args.nperm, 'seed': SEED,
                 'corpus_mode_sentence': mode_sent, 'corpus_mode_count': mode_ct,
                 'median_ref_tokens': med_len,
                 'top_boilerplate_tokens': top_toks[:25]}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(R, fh, indent=1, default=float)
    print('wrote', args.out)

    # terminal digest
    print('\n--- ordering ---')
    print(json.dumps(R['ordering'], indent=1, default=float))
    print('\n--- gaps (gap [ci95]) ---')
    hdr = (f"{'generator':34s} {'own':>7s} {'457':>7s} {'rand':>7s} {'sdoc':>7s} | "
           f"{'gap457':>22s} {'gapRANDPERM':>22s} {'gapHARD':>22s} {'WDA':>18s} {'LSA-lenctrl':>18s}")
    print(hdr)
    for name in list(gens) + adv_names:
        e = R['arms'][name]
        g1 = e['gap_stride457']; g3 = e['gap_randomrow']; g2 = e['gap_samedoc_HARD']; w = prop[name]
        print(f"{name:34s} {e['own_mean']:7.4f} {e['other_stride457_mean']:7.4f} "
              f"{e['other_randomrow_mean']:7.4f} {e['other_samedoc_mean']:7.4f} | "
              f"{g1['gap']:+.4f}[{g1['ci95'][0]:+.4f},{g1['ci95'][1]:+.4f}] "
              f"{g3['gap']:+.4f}[{g3['ci95'][0]:+.4f},{g3['ci95'][1]:+.4f}] "
              f"{g2['gap']:+.4f}[{g2['ci95'][0]:+.4f},{g2['ci95'][1]:+.4f}] "
              f"{w['WDA_auc']:.3f}[{w['ci95'][0]:.3f},{w['ci95'][1]:.3f}] "
              f"{w['LSA_auc']:.3f}[{w['LSA_ci95'][0]:.3f},{w['LSA_ci95'][1]:.3f}]")
    print('\n--- decomposition of gap457 = (own - samedoc) + (samedoc - other457) ---')
    for name in list(gens) + adv_names:
        e = R['arms'][name]
        within = e['own_mean'] - e['other_samedoc_mean']
        across = e['other_samedoc_mean'] - e['other_stride457_mean']
        tot = within + across
        print(f"{name:34s} total={tot:+.4f}  within-doc={within:+.4f} ({within/tot:6.1%})  "
              f"doc-ID={across:+.4f} ({across/tot:6.1%})" if abs(tot) > 1e-9 else
              f"{name:34s} total={tot:+.4f}")
    print('\n--- proposed metric arm-vs-arm ---')
    for k, v in R['proposed_arm_vs_arm'].items():
        print(f"{k:58s} {v['delta']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] p={v['p']:.3f}")
    print('\n--- fraction of oracle-achievable ---')
    for name in list(gens) + adv_names:
        w = prop[name]
        print(f"{name:34s} WDA={w['WDA_frac_of_oracle']:7.2%}  WDS={w['WDS_frac_of_oracle']:7.2%}  "
              f"LSA={w['LSA_frac_of_oracle']:7.2%}  "
              f"gap457/oracle={R['arms'][name]['gap_stride457']['gap']/0.9744:7.2%}")
    print('\n--- arm vs best (stride457 gap) ---')
    for k, v in R['arm_vs_arm_stride457'].items():
        print(f"{k:50s} {v['delta_gap']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] p={v['p']:.3f}")
    print('\n--- arm vs best (same-doc HARD gap) ---')
    for k, v in R['arm_vs_arm_samedoc_hard'].items():
        print(f"{k:50s} {v['delta_gap']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] p={v['p']:.3f}")
    print('\n--- length ---')
    for k, v in R['length'].items():
        print(f"{k:38s} genlen={v['gen_len_mean']:5.2f} reflen={v['ref_len_mean']:5.2f} "
              f"ratio={v['len_ratio']:4.2f} r(gap,genlen)={v['r_gap_vs_genlen']:+.3f} "
              f"r(own,genlen)={v['r_own_vs_genlen']:+.3f}")
    print('\n--- constant-string length sweep ---')
    for s in R['length_sweep_constant_string']:
        print(f"  L={s['n_tokens']:3d} own={s['own']:.4f} oth={s['other457']:.4f} gap={s['gap']:+.4f}")
    print('\n--- target-name-token ablation (gap457 with target tokens removed) ---')
    for name in list(gens) + adv_names:
        v = R['target_name_ablated_gap'][name]
        full = R['arms'][name]['gap_stride457']['gap']
        frac = (v['gap'] / full) if abs(full) > 1e-9 else float('nan')
        print(f"{name:38s} full={full:+.4f} ablated={v['gap']:+.4f} "
              f"[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] retained={frac:6.1%} p={v['p_vs_zero']:.3f}")
    print('\n--- retrieval ---', json.dumps(R['retrieval'], default=float))
    print('--- corpus ---', json.dumps(R['corpus'], default=float))


if __name__ == '__main__':
    main()
