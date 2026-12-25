#!/usr/bin/env python3
"""Quantitative characterisation of the R-arm (design-rationale) corpus + ceiling measurement.

The R arm trains ChemDFM-v1.5-8B (LoRA SFT) to emit a medicinal chemist's design rationale from
(target name, input SMILES, 5 A pocket contact table). The metric that governs every decision is

    SPECIFICITY GAP = mean tokenJaccard(gen_i, ref_i) - mean tokenJaccard(gen_i, ref_{(i+457) % N})

over the N=1176 held-out prompts. A fluent model with no prompt->rationale mapping scores ~0.

Nobody had measured what gap is ACHIEVABLE, so every reported number (+0.003 .. +0.020) floated
without a scale. This script measures:
  stage 1  the metric itself, re-derived, and reproduced against every generation file on disk
  stage 2  corpus structure: rationale length, duplication, inter-rationale overlap, how much of
           a rationale is predictable from the target name alone, prompt length, whether the
           contact table varies within a target
  stage 3  the ceilings: oracle (emit the true reference) and nearest-train-prompt retrieval
  stage 4  failure taxonomy of the best model (v6Rcap ck1200)

Usage:
  /opt/miniconda3/envs/quris/bin/python -I experiments/covalentformer/v6/r_corpus_analysis.py \
      --stage all --out data/r_iteration
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
CORPUS_CAP = os.path.join(ROOT, 'data/v6_corpus_all/sft_pocket_inputcap3.jsonl')
CORPUS_UNCAP = os.path.join(ROOT, 'data/v6_corpus_all/sft_pocket_9k.jsonl')
EVAL = os.path.join(ROOT, 'data/v6_eval/v6_heldout_eval.jsonl')
GENS_DIR = os.path.join(ROOT, 'data/v6_results')
STRIDE = 457

TOK = re.compile(r"[a-z0-9]+")
MIN_TOK_LEN = 4   # REVERSE-ENGINEERED, see below


def toks(s: str) -> set:
    """CANONICAL tokeniser for the specificity gap.

    The gap numbers already in the record (+0.014 / +0.010 / +0.017 / +0.003 / +0.020 / +0.007)
    were produced by a scorer that is not in this repo. A grid over 16 tokeniser definitions
    (min token length 1-4 x stopword-strip on/off x alnum vs alpha) identifies min-length-4
    alphanumeric runs, no stopword list, as the one that reproduces all six to a mean absolute
    error of 0.0003:
        v6R .0139 (.014)  big400 .0099 (.010)  big1000 .0173 (.017)
        cap600 .0032 (.003)  cap1200 .0193 (.020)  T=0.9 .0068 (.007)
    Length>=4 drops the function words, which is why it is more sensitive than a plain split.
    Every number in this file uses it, so the ceilings below are on the SAME scale as the table.
    """
    return set(w for w in TOK.findall((s or '').lower()) if len(w) >= MIN_TOK_LEN)


def toks_all(s: str) -> set:
    return set(TOK.findall((s or '').lower()))


def jac(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def rationale_of(completion: str) -> str:
    """The rationale is the text before the 'SMILES:' line."""
    return (completion or '').split('SMILES:')[0].strip()


def sparse_binary(list_of_sets, vocab=None):
    """-> (csr matrix of 0/1 rows, vocab dict). Lets jaccard be a matrix product."""
    import numpy as np
    from scipy.sparse import csr_matrix
    if vocab is None:
        vocab = {}
        for s in list_of_sets:
            for w in s:
                vocab.setdefault(w, len(vocab))
    indptr, indices = [0], []
    for s in list_of_sets:
        for w in s:
            j = vocab.get(w)
            if j is not None:
                indices.append(j)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    return csr_matrix((data, indices, indptr),
                      shape=(len(list_of_sets), len(vocab)), dtype=np.float32), vocab


def jaccard_matrix(A, B):
    """Dense |A| x |B| jaccard from two csr binary matrices."""
    import numpy as np
    inter = (A @ B.T).toarray()
    na = np.asarray(A.sum(axis=1)).ravel()[:, None]
    nb = np.asarray(B.sum(axis=1)).ravel()[None, :]
    union = na + nb - inter
    out = np.zeros_like(inter)
    np.divide(inter, union, out=out, where=union > 0)
    return out


def read_jsonl(p, tolerant=False):
    out = []
    with open(p) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                if tolerant:
                    continue
                raise
    return out


# ------------------------------------------------------------------ stage 1: the metric
def spec_gap(gens, refs, stride=STRIDE):
    """gens/refs are parallel lists of strings. Returns (gap, self_mean, off_mean)."""
    n = len(refs)
    gt = [toks(g) for g in gens]
    rt = [toks(r) for r in refs]
    self_s = [jac(gt[i], rt[i]) for i in range(n)]
    off_s = [jac(gt[i], rt[(i + stride) % n]) for i in range(n)]
    sm = sum(self_s) / n
    om = sum(off_s) / n
    return sm - om, sm, om, self_s, off_s


def boot_ci(self_s, off_s, iters=4000, seed=0):
    rng = random.Random(seed)
    n = len(self_s)
    d = [self_s[i] - off_s[i] for i in range(n)]
    means = []
    for _ in range(iters):
        means.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def stage1(out):
    rep = {}
    files = sorted(glob.glob(os.path.join(GENS_DIR, 'gens_*.jsonl')))
    for f in files:
        recs = read_jsonl(f, tolerant=True)
        if not recs or 'ref_reason' not in recs[0] or 'completion' not in recs[0]:
            continue
        if len(recs) != 1176:
            # only the 1176-row held-out eval is comparable
            rep[os.path.basename(f)] = {'n': len(recs), 'skipped': 'not the 1176-row heldout'}
            continue
        gens = [rationale_of(r['completion']) for r in recs]
        refs = [r.get('ref_reason') or '' for r in recs]
        gap, sm, om, ss, os_ = spec_gap(gens, refs)
        lo, hi = boot_ci(ss, os_)
        gl = [len(TOK.findall(g.lower())) for g in gens]
        rep[os.path.basename(f)] = {
            'n': len(recs), 'gap': round(gap, 4), 'self_jac': round(sm, 4),
            'off_jac': round(om, 4), 'gap_ci95': [round(lo, 4), round(hi, 4)],
            'distinct_gen_frac': round(len(set(gens)) / len(gens), 4),
            'mean_gen_words': round(sum(gl) / len(gl), 1),
            'empty_gens': sum(1 for g in gens if not g.strip()),
        }
    json.dump(rep, open(os.path.join(out, 'stage1_metric_reproduction.json'), 'w'), indent=2)
    return rep


# ------------------------------------------------------------------ stage 2: corpus structure
def stage2(out):
    rep = {}
    for name, path in (('capped', CORPUS_CAP), ('uncapped', CORPUS_UNCAP)):
        rows = read_jsonl(path)
        tr = [r for r in rows if r.get('split') == 'train']
        rep[name] = {'rows_total': len(rows),
                     'rows_train': len(tr),
                     'rows_val': sum(1 for r in rows if r.get('split') == 'val')}
        sents = [r['sentence'] for r in tr]
        rep[name]['distinct_rationales_train'] = len(set(sents))
        rep[name]['distinct_docs_train'] = len(set(r['doc_id'] for r in tr))
        rep[name]['distinct_targets_train'] = len(set(r['target'] for r in tr))
        rep[name]['distinct_input_smiles_train'] = len(set(r['input_smiles'] for r in tr))
        # inputs per rationale
        per = collections.Counter(sents)
        c = sorted(per.values())
        rep[name]['inputs_per_rationale'] = {
            'mean': round(sum(c) / len(c), 2), 'median': c[len(c) // 2],
            'p90': c[int(0.9 * len(c))], 'max': c[-1],
            'hist': dict(sorted(collections.Counter(c).items()))}
        # rationale length in words
        wl = sorted(len(TOK.findall(s.lower())) for s in set(sents))
        rep[name]['rationale_words_distinct'] = {
            'mean': round(sum(wl) / len(wl), 1), 'p10': wl[int(.1 * len(wl))],
            'median': wl[len(wl) // 2], 'p90': wl[int(.9 * len(wl))], 'max': wl[-1]}
        # prompt length in words (proxy; ~1.3 tokens/word for this text)
        pl = sorted(len(TOK.findall(r['prompt'].lower())) for r in tr)
        rep[name]['prompt_words'] = {
            'mean': round(sum(pl) / len(pl), 1), 'p10': pl[int(.1 * len(pl))],
            'median': pl[len(pl) // 2], 'p90': pl[int(.9 * len(pl))], 'max': pl[-1]}
        # completion/prompt token ratio -> what fraction of the sequence carries loss
        cl = [len(TOK.findall(r['completion'].lower())) for r in tr]
        rep[name]['completion_words_mean'] = round(sum(cl) / len(cl), 1)
        rep[name]['loss_word_fraction'] = round(sum(cl) / (sum(cl) + sum(pl)), 4)
    rows = read_jsonl(CORPUS_CAP)
    tr = [r for r in rows if r.get('split') == 'train']

    # ---- inter-rationale overlap: is the task ceiling-limited by near-duplicate rationales?
    uniq = sorted(set(r['sentence'] for r in tr))
    rng = random.Random(0)
    samp = uniq if len(uniq) <= 2500 else rng.sample(uniq, 2500)
    import numpy as np
    st = [toks(s) for s in samp]
    by_target = collections.defaultdict(list)
    for r in tr:
        by_target[r['target']].append(r['sentence'])
    S, _ = sparse_binary(st)
    J = jaccard_matrix(S, S)
    np.fill_diagonal(J, -1.0)
    iu = np.triu_indices(len(samp), k=1)
    pair_j = np.sort(J[iu]).tolist()
    best_j = np.sort(J.max(axis=1)).tolist()
    rep['inter_rationale_overlap'] = {
        'n_distinct_sampled': len(samp),
        'random_pair_jaccard_mean': round(sum(pair_j) / len(pair_j), 4),
        'random_pair_jaccard_p95': round(pair_j[int(.95 * len(pair_j))], 4),
        'random_pair_jaccard_p99': round(pair_j[int(.99 * len(pair_j))], 4),
        'nearest_other_jaccard_mean': round(sum(best_j) / len(best_j), 4),
        'nearest_other_jaccard_median': round(best_j[len(best_j) // 2], 4),
        'frac_with_near_dup_ge_0.6': round(sum(1 for v in best_j if v >= .6) / len(best_j), 4),
        'frac_with_near_dup_ge_0.8': round(sum(1 for v in best_j if v >= .8) / len(best_j), 4),
    }

    # ---- within-target vs across-target rationale overlap: how much is target-level boilerplate
    wt, at = [], []
    tgts = [t for t, v in by_target.items() if len(set(v)) >= 2]
    for t in tgts:
        u = sorted(set(by_target[t]))
        u = u if len(u) <= 40 else rng.sample(u, 40)
        ut = [toks(x) for x in u]
        for i in range(len(u)):
            for k in range(i + 1, len(u)):
                wt.append(jac(ut[i], ut[k]))
    for _ in range(20000):
        a, b = rng.sample(samp, 2)
        at.append(jac(toks(a), toks(b)))
    rep['within_vs_across_target_rationale_jaccard'] = {
        'n_targets_with_2plus': len(tgts),
        'within_target_mean': round(sum(wt) / len(wt), 4),
        'across_target_mean': round(sum(at) / len(at), 4),
    }

    # ---- how predictable is a rationale from the target name alone?
    # (a) mean jaccard(rationale, target name tokens)
    # (b) the "target centroid" baseline: for each held-out row, emit the most common TRAIN
    #     rationale of the same target -> what gap does that alone score?
    tn = [jac(toks(r['sentence']), toks(r['target'])) for r in tr]
    rep['rationale_vs_targetname_jaccard_mean'] = round(sum(tn) / len(tn), 4)

    # ---- does the pocket contact table distinguish rows within a target?
    def table_block(prompt):
        m = prompt.split('MEASURED POCKET CONTACTS')
        if len(m) < 2:
            return ''
        return m[1].split('### Response')[0]

    def resid_set(prompt):
        return set(re.findall(r"\b([A-Z]{3}\d+)\.", table_block(prompt)))

    by_t_rows = collections.defaultdict(list)
    for r in tr:
        by_t_rows[r['target']].append(r)
    wtab, wres, nrows = [], [], 0
    for t, rs in by_t_rows.items():
        u = {}
        for r in rs:
            u[r['input_smiles']] = r
        u = list(u.values())
        if len(u) < 2:
            continue
        u = u if len(u) <= 25 else rng.sample(u, 25)
        nrows += len(u)
        tb = [toks(table_block(r['prompt'])) for r in u]
        rsx = [resid_set(r['prompt']) for r in u]
        for i in range(len(u)):
            for k in range(i + 1, len(u)):
                wtab.append(jac(tb[i], tb[k]))
                wres.append(jac(rsx[i], rsx[k]))
    rep['pocket_table_variability'] = {
        'distinct_ligands_considered': nrows,
        'within_target_table_token_jaccard_mean': round(sum(wtab) / len(wtab), 4),
        'within_target_residue_set_jaccard_mean': round(sum(wres) / len(wres), 4),
        'note': '1.0 would mean the table is a constant per target and carries no row-level info',
    }
    nres = sorted(len(resid_set(r['prompt'])) for r in tr)
    rep['pocket_table_variability']['residues_per_table'] = {
        'mean': round(sum(nres) / len(nres), 1), 'median': nres[len(nres) // 2],
        'p10': nres[int(.1 * len(nres))], 'p90': nres[int(.9 * len(nres))]}

    # ---- does the rationale ever mention a residue / the pocket at all?
    nm = sum(1 for r in tr if re.search(r"\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|"
                                        r"MET|PHE|PRO|SER|THR|TRP|TYR|VAL)\d+", r['sentence'],
                                        re.I))
    pk = sum(1 for r in tr if re.search(r"pocket|binding site|hydrophob|h-bond|hydrogen bond|"
                                        r"subpocket|cleft|groove", r['sentence'], re.I))
    rep['rationale_grounding_in_pocket'] = {
        'train_rows': len(tr),
        'rationales_naming_a_residue': nm,
        'rationales_naming_a_residue_pct': round(100 * nm / len(tr), 2),
        'rationales_mentioning_pocket_language': pk,
        'rationales_mentioning_pocket_language_pct': round(100 * pk / len(tr), 2),
    }

    # ---- vocabulary: how much of a rationale is high-frequency filler
    df = collections.Counter()
    for s in uniq:
        for w in toks(s):
            df[w] += 1
    N = len(uniq)
    rep['vocab'] = {
        'distinct_rationales': N,
        'vocab_size': len(df),
        'top30_by_doc_freq': [[w, round(c / N, 3)] for w, c in df.most_common(30)],
        'mean_frac_of_rationale_tokens_with_df_gt_5pct': round(
            sum(sum(1 for w in toks(s) if df[w] / N > 0.05) / max(1, len(toks(s)))
                for s in uniq) / N, 4),
    }
    json.dump(rep, open(os.path.join(out, 'stage2_corpus.json'), 'w'), indent=2)
    return rep


# ------------------------------------------------------------------ stage 3: the ceilings
def stage3(out):
    ev = read_jsonl(EVAL)
    refs = [r.get('ref_reason') or '' for r in ev]
    rep = {'n_heldout': len(ev)}

    # --- oracle: emit the true reference
    gap, sm, om, ss, os_ = spec_gap(refs, refs)
    lo, hi = boot_ci(ss, os_)
    rep['oracle_true_reference'] = {'gap': round(gap, 4), 'self': round(sm, 4),
                                    'off': round(om, 4), 'ci95': [round(lo, 4), round(hi, 4)]}

    tr = [r for r in read_jsonl(CORPUS_CAP) if r.get('split') == 'train']
    # leakage check: do any held-out doc_ids appear in train?
    tr_docs = set(r['doc_id'] for r in tr)
    ev_docs = set(r['doc_id'] for r in ev)
    rep['doc_overlap_train_heldout'] = len(tr_docs & ev_docs)
    tr_sent = set(r['sentence'] for r in tr)
    rep['heldout_refs_verbatim_in_train'] = sum(1 for r in refs if r in tr_sent)

    # --- retrieval ceiling: nearest TRAIN prompt -> emit its rationale.
    # Three similarity notions, each a different claim about what the prompt offers.
    def prompt_fields(r):
        p = r['prompt']
        tb = p.split('MEASURED POCKET CONTACTS')
        table = tb[1].split('### Response')[0] if len(tb) > 1 else ''
        return {'target': r.get('target', ''),
                'smiles_toks': set(re.findall(r"[A-Za-z][a-z]?|\d|[=#()\[\]@+\-]",
                                              r.get('input_smiles', ''))),
                'smiles': r.get('input_smiles', ''),
                'table_toks': toks(table),
                'residues': set(re.findall(r"\b([A-Z]{3}\d+)\.", table)),
                'full': toks(p)}

    TR = [prompt_fields(r) for r in tr]
    TR_sent = [r['sentence'] for r in tr]
    EV = [prompt_fields(r) for r in ev]

    # char-3gram similarity on SMILES (cheap structural proxy)
    def ngr(s, n=3):
        return set(s[i:i + n] for i in range(max(0, len(s) - n + 1)))
    for d in TR:
        d['sng'] = ngr(d['smiles'])
    for d in EV:
        d['sng'] = ngr(d['smiles'])

    import numpy as np
    # Build the three similarity matrices once (1176 x 17716), vectorised.
    def sim_matrix(key):
        A, v = sparse_binary([e[key] for e in EV])
        B, _ = sparse_binary([t[key] for t in TR], vocab=v)
        return jaccard_matrix(A, B)

    same_tgt = np.array([[1.0 if e['target'] == t['target'] else 0.0 for t in TR] for e in EV],
                        dtype=np.float32)
    M_sng = sim_matrix('sng')
    sims = {
        'full_prompt_jaccard': sim_matrix('full'),
        'smiles_3gram_jaccard': M_sng,
        'same_target_then_smiles': same_tgt + M_sng,
        'residue_set_jaccard': sim_matrix('residues'),
    }
    for nm, M in sims.items():
        idx = M.argmax(axis=1)
        picked = [TR_sent[k] for k in idx]
        gap, sm, om, ss, os_ = spec_gap(picked, refs)
        lo, hi = boot_ci(ss, os_)
        rep['retrieval_' + nm] = {'gap': round(gap, 4), 'self': round(sm, 4),
                                  'off': round(om, 4), 'ci95': [round(lo, 4), round(hi, 4)],
                                  'distinct_frac': round(len(set(picked)) / len(picked), 4)}
        # top-k ORACLE over the retriever: of the k nearest train prompts, the best rationale.
        # This separates "the retriever picked badly" from "no train rationale fits".
        for k in (5, 20):
            top = np.argsort(-M, axis=1)[:, :k]
            pk = []
            for i in range(len(EV)):
                rt = toks(refs[i])
                pk.append(max((TR_sent[j] for j in top[i]), key=lambda s: jac(toks(s), rt)))
            g2, s2, o2, _, _ = spec_gap(pk, refs)
            rep[f'retrieval_{nm}_top{k}_oracle'] = {'gap': round(g2, 4), 'self': round(s2, 4)}

    # --- target-prior ceiling: emit the modal TRAIN rationale for the same target.
    # This is what a model that learned ONLY "target -> house style" can score.
    by_t = collections.defaultdict(collections.Counter)
    for r in tr:
        by_t[r['target']][r['sentence']] += 1
    glob_modal = collections.Counter(r['sentence'] for r in tr).most_common(1)[0][0]
    picked, hit = [], 0
    for r in ev:
        c = by_t.get(r.get('target'))
        if c:
            picked.append(c.most_common(1)[0][0]); hit += 1
        else:
            picked.append(glob_modal)
    gap, sm, om, ss, os_ = spec_gap(picked, refs)
    lo, hi = boot_ci(ss, os_)
    rep['target_prior_modal_rationale'] = {
        'gap': round(gap, 4), 'self': round(sm, 4), 'off': round(om, 4),
        'ci95': [round(lo, 4), round(hi, 4)],
        'heldout_rows_whose_target_is_in_train': hit,
        'heldout_rows_whose_target_is_in_train_pct': round(100 * hit / len(ev), 1)}

    # --- target-oracle ceiling: of the same target's TRAIN rationales, pick the one with the
    # highest jaccard to THIS row's reference. Upper bound for any model that cannot read the
    # structure but can style-match perfectly within the target.
    picked = []
    for r in ev:
        cand = list(by_t.get(r.get('target'), {}).keys()) or [glob_modal]
        rt = toks(r.get('ref_reason') or '')
        picked.append(max(cand, key=lambda s: jac(toks(s), rt)))
    gap, sm, om, ss, os_ = spec_gap(picked, refs)
    rep['target_oracle_best_train_rationale'] = {
        'gap': round(gap, 4), 'self': round(sm, 4), 'off': round(om, 4)}

    # --- global oracle: best single rationale from the whole train set per held-out row
    all_u = sorted(set(TR_sent))
    Au, v = sparse_binary([toks(r) for r in refs])
    Bu, _ = sparse_binary([toks(s) for s in all_u], vocab=v)
    Mu = jaccard_matrix(Au, Bu)
    picked = [all_u[k] for k in Mu.argmax(axis=1)]
    gap, sm, om, ss, os_ = spec_gap(picked, refs)
    rep['global_oracle_best_train_rationale'] = {
        'gap': round(gap, 4), 'self': round(sm, 4), 'off': round(om, 4),
        'note': 'achievable in principle by a perfect retriever over the train rationale set'}

    # --- length-matched fluent null: shuffle references (same length distribution, no mapping)
    rng = random.Random(1)
    sh = refs[:]
    rng.shuffle(sh)
    gap, sm, om, _, _ = spec_gap(sh, refs)
    rep['shuffled_reference_null'] = {'gap': round(gap, 4), 'self': round(sm, 4),
                                      'off': round(om, 4)}

    # --- truncation sensitivity: how does the gap move with generated length?
    rep['oracle_gap_vs_truncation'] = {}
    for k in (3, 5, 8, 12, 20):
        trunc = [' '.join(TOK.findall(r.lower())[:k]) for r in refs]
        gap, sm, om, _, _ = spec_gap(trunc, refs)
        rep['oracle_gap_vs_truncation'][f'first_{k}_words_of_own_ref'] = round(gap, 4)
    json.dump(rep, open(os.path.join(out, 'stage3_ceiling.json'), 'w'), indent=2)
    return rep


# ------------------------------------------------------------------ stage 4: error taxonomy
MOVE_PATS = {
    'replace/swap': r"\breplac|\bswap|\bexchang|instead of|\bin place of",
    'add/append': r"\badd\b|\bappend|\bintroduc|\binstall|\battach|\bincorporat",
    'remove/delete': r"\bremov|\bdelet|\bexcis|\btruncat|\bstrip",
    'vary/explore/probe': r"\bexplor|\bprob|\bvary|\bvariation|\bscan\b|\bsurvey|\bexamin|\btest\b|\bassess|\binvestigat",
    'extend/lengthen': r"\bexten|\blengthen|\bhomolog|\bone carbon|\bchain length",
    'rigidify/cyclise': r"\brigidif|\bcycli[sz]|\bconstrain|\bring clos|\bmacrocycl",
    'fluorinate/halogen': r"\bfluor|\bchlor|\bbrom|\biod|\bhalogen",
    'polarity/solubility': r"\bsolubilit|\bpolar|\blogp|\blipophil|\bhydrophil|\bpermeab",
    'metabolic/stability': r"\bmetabol|\bstabilit|\bmicrosom|\bclearance|\bhalf-?life|\bcyp",
    'selectivity': r"\bselectiv",
    'potency': r"\bpotenc|\bpotent|\baffinit|\bic50|\bki\b",
    'stereochem': r"\bstereo|\benantiom|\bepimer|\bdiastereo|\b\(r\)|\b\(s\)|\bchiral",
    'bioisostere': r"\bbioisoster|\bisoster|\bsurrogate",
    'sar/scan': r"\bsar\b|\bstructure-activity",
}


MOVE_PATS_TIGHT = {
    'replace': r"\breplac|\bswap|\bexchang|instead of",
    'add': r"\badd\b|\bappend|\bintroduc|\binstall|\battach|\bincorporat",
    'remove': r"\bremov|\bdelet|\bexcis|\btruncat",
    'explore': r"\bexplor|\bprob\b|\bvary\b|\bscan\b|\bsurvey|\bexamin|\bassess|\binvestigat",
    'extend': r"\bexten|\blengthen|\bhomolog|chain length",
    'halogen': r"\bfluor|\bchlor|\bbrom|\biod|\bhalogen",
    'polarity': r"\bsolubilit|\bpolar|\blogp|\blipophil|\bhydrophil|\bpermeab",
    'selectivity': r"\bselectiv", 'potency': r"\bpotenc|\bpotent|\baffinit",
    'stereo': r"\bstereo|\benantiom|\bdiastereo|\bchiral",
    'bioisostere': r"\bbioisoster|\bisoster",
}
MOVE_ORDER = ['halogen', 'stereo', 'bioisostere', 'polarity', 'selectivity', 'extend',
              'remove', 'replace', 'add', 'potency', 'explore']


def stage4(out):
    gens = read_jsonl(os.path.join(GENS_DIR, 'gens_v6Rcap_ck1200.jsonl'))
    g = [rationale_of(r['completion']) for r in gens]
    refs = [r.get('ref_reason') or '' for r in gens]
    n = len(g)
    gap, sm, om, ss, os_ = spec_gap(g, refs)
    rep = {'n': n, 'gap': round(gap, 4), 'self': round(sm, 4), 'off': round(om, 4)}

    # distribution of per-row self jaccard
    q = sorted(ss)
    rep['per_row_self_jaccard'] = {
        'mean': round(sm, 4), 'p10': round(q[int(.1 * n)], 4), 'median': round(q[n // 2], 4),
        'p90': round(q[int(.9 * n)], 4), 'max': round(q[-1], 4),
        'frac_zero_overlap': round(sum(1 for v in ss if v == 0) / n, 4),
        'frac_ge_0.5': round(sum(1 for v in ss if v >= .5) / n, 4),
        'frac_exact_match': round(sum(1 for i in range(n)
                                     if g[i].strip().lower() == refs[i].strip().lower()) / n, 4)}

    # where the gap comes from: decompose by per-row delta
    d = [ss[i] - os_[i] for i in range(n)]
    rep['per_row_delta'] = {
        'frac_positive': round(sum(1 for v in d if v > 0) / n, 4),
        'frac_zero': round(sum(1 for v in d if v == 0) / n, 4),
        'frac_negative': round(sum(1 for v in d if v < 0) / n, 4),
        'mean_of_positive_rows': round(sum(v for v in d if v > 0) / max(1, sum(1 for v in d if v > 0)), 4),
        'contribution_of_top_decile_rows_pct': round(
            100 * sum(sorted(d, reverse=True)[:n // 10]) / sum(d), 1)}

    # degeneracy
    cnt = collections.Counter(g)
    rep['degeneracy'] = {
        'distinct': len(cnt), 'distinct_frac': round(len(cnt) / n, 4),
        'top10_outputs': [[s[:90], c] for s, c in cnt.most_common(10)],
        'mass_in_top1_pct': round(100 * cnt.most_common(1)[0][1] / n, 1),
        'mass_in_top10_pct': round(100 * sum(c for _, c in cnt.most_common(10)) / n, 1)}
    op3 = collections.Counter(' '.join(TOK.findall(s.lower())[:3]) for s in g)
    rep['degeneracy']['top_3word_opening'] = [op3.most_common(1)[0][0],
                                              round(100 * op3.most_common(1)[0][1] / n, 1)]
    op3r = collections.Counter(' '.join(TOK.findall(s.lower())[:3]) for s in refs)
    rep['degeneracy']['ref_top_3word_opening'] = [op3r.most_common(1)[0][0],
                                                  round(100 * op3r.most_common(1)[0][1] / n, 1)]

    # length
    gl = [len(TOK.findall(s.lower())) for s in g]
    rl = [len(TOK.findall(s.lower())) for s in refs]
    rep['length'] = {'gen_mean': round(sum(gl) / n, 1), 'ref_mean': round(sum(rl) / n, 1),
                     'gen_median': sorted(gl)[n // 2], 'ref_median': sorted(rl)[n // 2],
                     'frac_gen_shorter_than_ref': round(sum(1 for i in range(n) if gl[i] < rl[i]) / n, 4)}

    # move-type confusion: does the model name the same KIND of change as the reference?
    def mv(s):
        return set(k for k, p in MOVE_PATS.items() if re.search(p, s, re.I))
    gm = [mv(s) for s in g]
    rm = [mv(s) for s in refs]
    both = sum(1 for i in range(n) if gm[i] and rm[i])
    agree = sum(1 for i in range(n) if gm[i] & rm[i])
    rep['move_type'] = {
        'rows_where_both_classified': both,
        'rows_with_any_shared_move_type': agree,
        'move_agreement_rate_of_classified': round(agree / max(1, both), 4),
        'gen_unclassified': sum(1 for s in gm if not s),
        'ref_unclassified': sum(1 for s in rm if not s),
        'gen_move_hist': dict(collections.Counter(k for s in gm for k in s).most_common()),
        'ref_move_hist': dict(collections.Counter(k for s in rm for k in s).most_common())}

    # residue grounding: does it name residues, and are they in the shown table?
    RES = re.compile(r"\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|"
                     r"THR|TRP|TYR|VAL)\s?(\d+)", re.I)
    named = ung = tot_named = 0
    for i, r in enumerate(gens):
        hits = [f"{a.upper()}{b}" for a, b in RES.findall(g[i])]
        if hits:
            named += 1
            tot_named += len(hits)
            table = set(r.get('table_residues') or [])
            if any(h not in table for h in hits):
                ung += 1
    rep['residue_grounding'] = {
        'gens_naming_a_residue': named, 'gens_naming_a_residue_pct': round(100 * named / n, 2),
        'gens_with_an_ungrounded_residue': ung,
        'refs_naming_a_residue_pct': round(100 * sum(1 for s in refs if RES.search(s)) / n, 2)}

    # FAILURE TAXONOMY -- mutually exclusive buckets, in priority order
    tax = collections.Counter()
    examples = collections.defaultdict(list)
    modal = cnt.most_common(1)[0][0]
    for i in range(n):
        gi, ri = g[i], refs[i]
        if not gi.strip():
            b = 'A_empty'
        elif ss[i] >= 0.5:
            b = 'OK_high_overlap_ge0.5'
        elif gi == modal:
            b = 'B_modal_collapse_output'
        elif ss[i] == 0.0:
            b = 'C_zero_token_overlap'
        elif gm[i] and rm[i] and not (gm[i] & rm[i]):
            b = 'D_wrong_move_type'
        elif not gm[i] and rm[i]:
            b = 'E_vague_no_move_named'
        elif gl[i] < 0.5 * rl[i]:
            b = 'F_too_short_underspecified'
        elif ss[i] < 0.2:
            b = 'G_right_move_wrong_substituent'
        else:
            b = 'H_partial_overlap_0.2_0.5'
        tax[b] += 1
        if len(examples[b]) < 4:
            examples[b].append({'eval_id': gens[i].get('eval_id'), 'gen': gi[:160],
                                'ref': ri[:160], 'self_jac': round(ss[i], 3)})
    rep['failure_taxonomy'] = {k: {'n': v, 'pct': round(100 * v / n, 1)}
                               for k, v in sorted(tax.items())}
    rep['failure_examples'] = {k: v for k, v in examples.items()}

    # does the gap depend on whether the target was seen in training?
    tr = [r for r in read_jsonl(CORPUS_CAP) if r.get('split') == 'train']
    seen_t = set(r['target'] for r in tr)
    seen_d = set(r['doc_id'] for r in tr)
    for lbl, pred in (('target_seen_in_train', lambda r: r.get('target') in seen_t),
                      ('doc_seen_in_train', lambda r: r.get('doc_id') in seen_d)):
        idx = [i for i in range(n) if pred(gens[i])]
        jdx = [i for i in range(n) if not pred(gens[i])]
        rep['gap_by_' + lbl] = {
            'seen_n': len(idx),
            'seen_gap': round(sum(ss[i] - os_[i] for i in idx) / max(1, len(idx)), 4),
            'unseen_n': len(jdx),
            'unseen_gap': round(sum(ss[i] - os_[i] for i in jdx) / max(1, len(jdx)), 4)}

    # gap by intent_class
    by_ic = collections.defaultdict(list)
    for i in range(n):
        by_ic[gens[i].get('intent_class')].append(ss[i] - os_[i])
    rep['gap_by_intent_class'] = {k: {'n': len(v), 'gap': round(sum(v) / len(v), 4)}
                                  for k, v in sorted(by_ic.items(), key=lambda x: -len(x[1]))}

    # gap by reference length tercile
    order = sorted(range(n), key=lambda i: rl[i])
    for name, sl in (('short', order[:n // 3]), ('mid', order[n // 3:2 * n // 3]),
                     ('long', order[2 * n // 3:])):
        rep.setdefault('gap_by_ref_length_tercile', {})[name] = {
            'n': len(sl), 'mean_ref_words': round(sum(rl[i] for i in sl) / len(sl), 1),
            'gap': round(sum(ss[i] - os_[i] for i in sl) / len(sl), 4)}
    json.dump(rep, open(os.path.join(out, 'stage4_errors.json'), 'w'), indent=2)
    return rep


# ------------------------------------------------------------------ stage 5: metric validity,
# learnability of the reference content, and the checkpoint-trajectory test
def stage5(out):
    import numpy as np
    ev = read_jsonl(EVAL)
    refs = [r.get('ref_reason') or '' for r in ev]
    n = len(ev)
    rep = {}

    # --- (A) is the stride-457 off-diagonal a FAIR negative? If row i+457 comes from the same
    # paper as row i, the "different row's reference" is not a stranger and the gap is deflated.
    same_doc = sum(1 for i in range(n) if ev[i]['doc_id'] == ev[(i + 457) % n]['doc_id'])
    same_tgt = sum(1 for i in range(n) if ev[i].get('target') == ev[(i + 457) % n].get('target'))
    same_ref = sum(1 for i in range(n) if refs[i] == refs[(i + 457) % n])
    rep['offdiagonal_fairness'] = {
        'stride': STRIDE, 'pairs_from_same_doc': same_doc, 'pairs_from_same_target': same_tgt,
        'pairs_with_identical_reference': same_ref,
        'note': 'all three should be ~0 for the negative to be a true stranger'}
    # stride sensitivity: is +0.0193 an artefact of 457?
    g = [rationale_of(r['completion'])
         for r in read_jsonl(os.path.join(GENS_DIR, 'gens_v6Rcap_ck1200.jsonl'))]
    rep['gap_vs_stride'] = {}
    for s in (1, 7, 101, 211, 457, 587, 733):
        gg, _, _, _, _ = spec_gap(g, refs, stride=s)
        rep['gap_vs_stride'][s] = round(gg, 4)
    # permutation null over 200 random pairings (the honest negative)
    rng = random.Random(7)
    gt = [toks(x) for x in g]
    rt = [toks(x) for x in refs]
    self_s = [jac(gt[i], rt[i]) for i in range(n)]
    perm = []
    for _ in range(200):
        p = list(range(n))
        rng.shuffle(p)
        perm.append(sum(jac(gt[i], rt[p[i]]) for i in range(n)) / n)
    perm.sort()
    rep['gap_vs_random_permutation_null'] = {
        'self_mean': round(sum(self_s) / n, 4),
        'perm_null_mean': round(sum(perm) / len(perm), 4),
        'perm_null_p95': round(perm[189], 4),
        'gap_vs_perm_mean': round(sum(self_s) / n - sum(perm) / len(perm), 4)}

    # --- (B) eval-set redundancy: how many shots at the same reference?
    rep['eval_redundancy'] = {
        'rows': n, 'distinct_docs': len(set(r['doc_id'] for r in ev)),
        'distinct_targets': len(set(r.get('target') for r in ev)),
        'distinct_references': len(set(refs)),
        'distinct_input_smiles': len(set(r.get('input_smiles') for r in ev)),
        'rows_per_distinct_reference_mean': round(n / len(set(refs)), 2),
        'max_rows_sharing_one_reference': collections.Counter(refs).most_common(1)[0][1]}

    # --- (C) LEARNABILITY: is the reference's content even present in the prompt?
    tr = [r for r in read_jsonl(CORPUS_CAP) if r.get('split') == 'train']
    train_vocab = set()
    for r in tr:
        train_vocab |= toks(r['sentence'])
    df = collections.Counter()
    uniq = set(r['sentence'] for r in tr)
    for s in uniq:
        for w in toks(s):
            df[w] += 1
    NU = len(uniq)
    generic = set(w for w, c in df.items() if c / NU > 0.02)   # ~127 "house style" words

    in_prompt, in_tvocab, tot, specific_tot, specific_in_prompt = 0, 0, 0, 0, 0
    per_row_cov = []
    for i, r in enumerate(ev):
        ptk = toks_all(r['prompt'])        # all prompt tokens, any length
        rtk = toks(refs[i])
        if not rtk:
            continue
        ip = sum(1 for w in rtk if w in ptk)
        in_prompt += ip
        in_tvocab += sum(1 for w in rtk if w in train_vocab)
        tot += len(rtk)
        sp = [w for w in rtk if w not in generic]
        specific_tot += len(sp)
        specific_in_prompt += sum(1 for w in sp if w in ptk)
        per_row_cov.append(ip / len(rtk))
    per_row_cov.sort()
    rep['reference_content_derivability'] = {
        'ref_content_tokens_total': tot,
        'frac_present_verbatim_in_prompt': round(in_prompt / tot, 4),
        'frac_in_train_rationale_vocab': round(in_tvocab / tot, 4),
        'specific_tokens_total_(df<=2pct)': specific_tot,
        'frac_of_SPECIFIC_tokens_present_in_prompt': round(specific_in_prompt / specific_tot, 4),
        'per_row_prompt_coverage_median': round(per_row_cov[len(per_row_cov) // 2], 4),
        'per_row_prompt_coverage_p90': round(per_row_cov[int(.9 * len(per_row_cov))], 4),
        'rows_with_zero_prompt_coverage_pct': round(
            100 * sum(1 for v in per_row_cov if v == 0) / len(per_row_cov), 1),
        'n_generic_house_style_words': len(generic),
        'note': 'the prompt holds TARGET + SMILES + contact table; a ref token not in it must be '
                'inferred (nomenclature from SMILES) or invented'}

    # which parts of the reference ARE recoverable: split by token category
    cat = {'generic_house_style': 0, 'in_prompt': 0, 'in_train_vocab_only': 0, 'novel': 0}
    for i in range(n):
        ptk = toks_all(ev[i]['prompt'])
        for w in toks(refs[i]):
            if w in generic:
                cat['generic_house_style'] += 1
            elif w in ptk:
                cat['in_prompt'] += 1
            elif w in train_vocab:
                cat['in_train_vocab_only'] += 1
            else:
                cat['novel'] += 1
    s = sum(cat.values())
    rep['reference_token_budget_pct'] = {k: round(100 * v / s, 1) for k, v in cat.items()}

    # --- (D) CONTENT-ONLY gap: drop the house-style words from both sides. If the model's gap
    # survives, it is learning content; if it vanishes, the gap is register-matching.
    for lbl, drop in (('full', set()), ('content_only_df_gt_2pct_dropped', generic)):
        gg = [set(w for w in toks(x) if w not in drop) for x in g]
        rr = [set(w for w in toks(x) if w not in drop) for x in refs]
        sm = sum(jac(gg[i], rr[i]) for i in range(n)) / n
        om = sum(jac(gg[i], rr[(i + STRIDE) % n]) for i in range(n)) / n
        rep.setdefault('gap_by_token_class', {})[lbl] = {
            'gap': round(sm - om, 4), 'self': round(sm, 4), 'off': round(om, 4)}
    # and the mirror: ONLY house-style words
    gg = [set(w for w in toks(x) if w in generic) for x in g]
    rr = [set(w for w in toks(x) if w in generic) for x in refs]
    sm = sum(jac(gg[i], rr[i]) for i in range(n)) / n
    om = sum(jac(gg[i], rr[(i + STRIDE) % n]) for i in range(n)) / n
    rep['gap_by_token_class']['house_style_words_only'] = {
        'gap': round(sm - om, 4), 'self': round(sm, 4), 'off': round(om, 4)}

    # --- (E) checkpoint trajectory: PAIRED bootstrap on the difference of gaps
    def gaps_of(fn):
        recs = read_jsonl(os.path.join(GENS_DIR, fn))
        gx = [toks(rationale_of(r['completion'])) for r in recs]
        rx = [toks(r.get('ref_reason') or '') for r in recs]
        m = len(recs)
        return [jac(gx[i], rx[i]) - jac(gx[i], rx[(i + STRIDE) % m]) for i in range(m)]

    def paired(a, b, iters=4000, seed=3):
        rr = random.Random(seed)
        d = [b[i] - a[i] for i in range(len(a))]
        ms = sorted(sum(d[rr.randrange(len(d))] for _ in range(len(d))) / len(d)
                    for _ in range(iters))
        pt = sum(1 for v in ms if v <= 0) / iters
        return {'delta': round(sum(d) / len(d), 4),
                'ci95': [round(ms[int(.025 * iters)], 4), round(ms[int(.975 * iters)], 4)],
                'p_one_sided_delta_le_0': round(pt, 4)}

    G = {k: gaps_of('gens_%s.jsonl' % k) for k in
         ('v6R', 'v6Rbig_ck400', 'v6Rbig_ck1000', 'v6Rcap_ck600', 'v6Rcap_ck1200',
          'v6mix', 'v6cap3', 'v6delta')}
    rep['paired_contrasts'] = {
        'cap_ck600_to_ck1200_(later ck, same run)': paired(G['v6Rcap_ck600'], G['v6Rcap_ck1200']),
        'big_ck400_to_ck1000_(later ck, same run)': paired(G['v6Rbig_ck400'], G['v6Rbig_ck1000']),
        'CAPPING_effect_bigck1000_vs_capck1200': paired(G['v6Rbig_ck1000'], G['v6Rcap_ck1200']),
        'MORE_DATA_v6R_vs_bigck1000': paired(G['v6R'], G['v6Rbig_ck1000']),
        'v6mix_vs_best_R_capck1200': paired(G['v6Rcap_ck1200'], G['v6mix']),
    }

    # --- (F) epoch arithmetic for the proposals
    rep['epoch_arithmetic'] = {
        'train_rows_capped': len(tr),
        'examples_per_step_implied_by_ck1200_eq_9600_examples': round(9600 / 1200, 2),
        'steps_per_epoch_at_bs8': round(len(tr) / 8, 1),
        'ck1200_epochs': round(9600 / len(tr), 3),
        'steps_for_3_epochs_at_bs8': round(3 * len(tr) / 8),
        'observed_sec_per_prompt_generation': 1.09,
        'gen_minutes_for_1176_prompts': round(1176 * 1.09 / 60, 1)}
    json.dump(rep, open(os.path.join(out, 'stage5_validity.json'), 'w'), indent=2)
    return rep


# ------------------------------------------------------------------ stage 6: the INFORMATION
# ceiling, and the two subtasks that decide whether more training can help
RING_SMI = {
    'phenyl': 'c1ccccc1', 'benzene': 'c1ccccc1', 'pyridine': 'c1ccncc1', 'pyridyl': 'c1ccncc1',
    'pyrimidine': 'c1cncnc1', 'pyrazine': 'c1cnccn1', 'pyridazine': 'c1ccnnc1',
    'imidazole': 'c1cnc[nH]1', 'pyrazole': 'c1cn[nH]c1', 'triazole': 'c1nn[nH]c1',
    'tetrazole': 'c1nnn[nH]1', 'thiazole': 'c1cscn1', 'oxazole': 'c1cocn1',
    'thiophene': 'c1ccsc1', 'furan': 'c1ccoc1', 'pyrrole': 'c1cc[nH]c1',
    'piperidine': 'C1CCNCC1', 'piperazine': 'C1CNCCN1', 'morpholine': 'C1COCCN1',
    'pyrrolidine': 'C1CCNC1', 'indole': 'c1ccc2[nH]ccc2c1', 'benzimidazole': 'c1ccc2nc[nH]c2c1',
    'quinoline': 'c1ccc2ncccc2c1', 'naphthalene': 'c1ccc2ccccc2c1', 'naphthyl': 'c1ccc2ccccc2c1',
    'cyclohexane': 'C1CCCCC1', 'cyclohexyl': 'C1CCCCC1', 'cyclopentane': 'C1CCCC1',
    'cyclopentyl': 'C1CCCC1', 'cyclopropyl': 'C1CC1', 'azetidine': 'C1CNC1',
    'benzothiazole': 'c1ccc2scnc2c1', 'indazole': 'c1ccc2[nH]ncc2c1',
    'quinazoline': 'c1ccc2ncncc2c1', 'benzofuran': 'c1ccc2occc2c1',
}
CHEMFRAG = ('phenyl', 'pyrid', 'pyrim', 'pyraz', 'imidaz', 'triaz', 'thiaz', 'oxaz', 'azol',
            'morphol', 'piperid', 'piperaz', 'naphth', 'quinol', 'quinaz', 'indol', 'benz',
            'amide', 'ester', 'methyl', 'ethyl', 'propyl', 'butyl', 'fluor', 'chlor', 'brom',
            'iod', 'hydroxy', 'methoxy', 'ethoxy', 'nitro', 'cyano', 'carboxyl', 'sulfon',
            'sulfam', 'urea', 'carbam', 'acetyl', 'alkyl', 'aryl', 'nitrile', 'ketone',
            'lactam', 'lacton', 'cyclohex', 'cyclopent', 'cyclopropyl', 'thioph', 'furan',
            'pyrrol', 'tetrazol')


def stage6(out):
    """Three measurements, each of which can kill a proposal.

    (a) THE INFORMATION CEILING. A model that reads the prompt perfectly can only emit reference
        tokens the prompt actually contains, plus a register it must guess. Scoring exactly that
        construction gives the gap no amount of training on THESE inputs can exceed.
    (b) IS THE DESIGN MOVE PREDICTABLE from (target, SMILES, residues)? If a tf-idf classifier
        cannot beat the majority class, the register half of the ceiling is unreachable and any
        proposal aimed at register diversity is aimed at noise.
    (c) IS THE EDIT SITE PREDICTABLE from the contact table? Ranking each nameable ring of the
        molecule against the ring the reference names. This is the one subtask where the table
        ought to earn its 400 prompt words.
    """
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    ev = read_jsonl(EVAL)
    tr = [r for r in read_jsonl(CORPUS_CAP) if r.get('split') == 'train']
    refs = [r.get('ref_reason') or '' for r in ev]
    n = len(ev)
    rep = {}

    uniq = set(r['sentence'] for r in tr)
    NU = len(uniq)
    df = collections.Counter()
    for s in uniq:
        for w in toks(s):
            df[w] += 1
    generic = set(w for w, c in df.items() if c / NU > 0.02)
    bag = collections.Counter()
    for s in uniq:
        for w in toks(s) & generic:
            bag[w] += 1
    fixed = set(w for w, _ in bag.most_common(8))
    chemvocab = set(w for w in df if any(f in w for f in CHEMFRAG))

    def sc(gen_sets):
        rt = [toks(x) for x in refs]
        sv = sum(jac(gen_sets[i], rt[i]) for i in range(n)) / n
        ov = sum(jac(gen_sets[i], rt[(i + STRIDE) % n]) for i in range(n)) / n
        return {'gap': round(sv - ov, 4), 'self': round(sv, 4), 'off': round(ov, 4)}

    P = [toks_all(r['prompt']) for r in ev]
    rep['ceilings'] = {
        'A_clairvoyant_register_only': sc([toks(refs[i]) & generic for i in range(n)]),
        'B_fixed_modal_register_bag_only': sc([fixed for _ in range(n)]),
        'C_realistic_register_plus_PROMPT_DERIVABLE__INFORMATION_CEILING':
            sc([fixed | (toks(refs[i]) & P[i]) for i in range(n)]),
        'D_C_plus_clairvoyant_substructure_nouns':
            sc([fixed | (toks(refs[i]) & P[i]) | (toks(refs[i]) & chemvocab) for i in range(n)]),
        'E_realistic_register_plus_clairvoyant_substructure_nouns_only':
            sc([fixed | (toks(refs[i]) & chemvocab) for i in range(n)]),
        'n_house_style_words': len(generic), 'n_chem_noun_vocab': len(chemvocab),
        'chem_nouns_pct_of_ref_content_tokens': round(
            100 * sum(len(toks(r) & chemvocab) for r in refs) /
            sum(len(toks(r)) for r in refs), 1),
    }

    # ---- (b) is the design MOVE predictable?
    def lab(s):
        for k in MOVE_ORDER:
            if re.search(MOVE_PATS_TIGHT[k], s, re.I):
                return k
        return 'other'

    def feat(r):
        tb = r['prompt'].split('MEASURED POCKET CONTACTS')[-1]
        res = ' '.join(sorted(set(re.findall(r"\b([A-Z]{3})\d+\.", tb))))
        return (r.get('input_smiles', '') or '') + ' || ' + r.get('target', '') + ' || ' + res

    Xt, yt = [feat(r) for r in tr], [lab(r['sentence']) for r in tr]
    Xe, ye = [feat(r) for r in ev], [lab(refs[i]) for i in range(n)]
    maj = collections.Counter(yt).most_common(1)[0][0]
    pipe = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,
                                         sublinear_tf=True),
                         LogisticRegression(max_iter=3000, C=2.0))
    pipe.fit(Xt, yt)
    pr = pipe.predict(Xe)
    bycls = collections.defaultdict(collections.Counter)
    for r in tr:
        bycls[lab(r['sentence'])][r['sentence']] += 1
    rep['move_predictability'] = {
        'train_label_dist': dict(collections.Counter(yt).most_common()),
        'eval_label_dist': dict(collections.Counter(ye).most_common()),
        'majority_class_acc': round(accuracy_score(ye, [maj] * n), 4),
        'tfidf_logreg_acc': round(accuracy_score(ye, pr), 4),
        'tfidf_logreg_macro_f1': round(f1_score(ye, pr, average='macro'), 4),
        'oracle_move_to_modal_rationale': sc(
            [toks(bycls[ye[i]].most_common(1)[0][0]) for i in range(n)]),
        'verdict': 'the design move is NOT predictable from the prompt if acc <= majority',
    }

    # chemistry nouns: AUC of predicting each frequent noun from the SMILES
    aucs = {}
    freq = [w for w, c in sorted(((w, sum(1 for r in tr if w in toks(r['sentence'])))
                                  for w in chemvocab), key=lambda x: -x[1])[:16]]
    Xs_t = [(r.get('input_smiles') or '') + ' || ' + r.get('target', '') for r in tr]
    Xs_e = [(r.get('input_smiles') or '') + ' || ' + r.get('target', '') for r in ev]
    for w in freq:
        y1 = [1 if w in toks(r['sentence']) else 0 for r in tr]
        y2 = [1 if w in toks(refs[i]) else 0 for i in range(n)]
        if sum(y2) < 5 or sum(y1) < 20:
            continue
        p2 = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,
                                           sublinear_tf=True),
                           LogisticRegression(max_iter=3000, C=2.0)).fit(Xs_t, y1)
        aucs[w] = round(roc_auc_score(y2, p2.predict_proba(Xs_e)[:, 1]), 3)
    rep['substructure_noun_auc_from_smiles'] = aucs

    # ---- (c) is the EDIT SITE predictable from the contact table?
    UNI = sorted(set(RING_SMI.values()))
    PATU = {}
    for s in UNI:
        m = Chem.MolFromSmiles(s)
        PATU[s] = Chem.MolFromSmarts(Chem.MolToSmarts(m)) if m else None
    nameRE = re.compile(r"\b(" + "|".join(sorted(RING_SMI, key=len, reverse=True)) + r")\b", re.I)

    def named_rings(t):
        return set(RING_SMI[x.lower()] for x in nameRE.findall(t or ''))

    def parse_table(prompt):
        blk = prompt.split('MEASURED POCKET CONTACTS')
        if len(blk) < 2:
            return {}
        o = {}
        for ln in blk[1].split('\n'):
            m = re.match(r"\s*([A-Z][a-z]?\d+)\s+(\w+)\s+(\S+)\s+(\S+)\s+([\d.]+)", ln)
            if m:
                o[m.group(1)] = (float(m.group(5)), ln.lower())
        return o

    def atom_labels(mol):
        c, lab_ = collections.Counter(), []
        for a in mol.GetAtoms():
            e = a.GetSymbol()
            c[e] += 1
            lab_.append('%s%d' % (e, c[e]))
        return lab_

    def groups(recs, key):
        X, Y = [], []
        for r in recs:
            mol = Chem.MolFromSmiles(r.get('input_smiles') or '')
            if mol is None:
                continue
            pos = named_rings(r[key])
            cand = [s for s in UNI if PATU[s] is not None and mol.HasSubstructMatch(PATU[s])]
            if len(cand) < 2 or not (pos & set(cand)):
                continue
            tab, lb = parse_table(r['prompt']), atom_labels(mol)
            F = []
            for s in cand:
                ats = set(i for m in mol.GetSubstructMatches(PATU[s]) for i in m)
                ds = [tab[lb[i]][0] for i in ats if lb[i] in tab]
                txt = ' '.join(tab[lb[i]][1] for i in ats if lb[i] in tab)
                F.append([len(ats), len(ds) / max(1, len(ats)),
                          min(ds) if ds else 9.0,
                          sum(ds) / len(ds) if ds else 9.0, max(ds) if ds else 9.0,
                          txt.count('hydrophobic') / max(1, len(ds)),
                          txt.count('polar') / max(1, len(ds)),
                          1.0 if s == 'c1ccccc1' else 0.0])
            X.append(np.array(F, dtype=float))
            Y.append([1 if s in pos else 0 for s in cand])
        return X, Y

    Xt2, Yt2 = groups(tr, 'sentence')
    Xe2, Ye2 = groups(ev, 'ref_reason')
    clf = LogisticRegression(max_iter=4000, C=1.0, class_weight='balanced').fit(
        np.vstack(Xt2), np.concatenate(Yt2))

    def top1(fn):
        return round(sum(Ye2[i][int(np.argmax(fn(Xe2[i])))] for i in range(len(Xe2))) / len(Xe2), 4)

    rng = np.random.default_rng(0)
    rep['edit_site_selection'] = {
        'train_groups': len(Xt2), 'eval_groups': len(Xe2),
        'random_pick': top1(lambda f: rng.random(len(f))),
        'largest_ring': top1(lambda f: f[:, 0]),
        'prefer_phenyl': top1(lambda f: f[:, 7]),
        'most_pocket_contacting': top1(lambda f: -f[:, 2]),
        'least_pocket_contacting': top1(lambda f: f[:, 2]),
        'most_solvent_exposed': top1(lambda f: -f[:, 1]),
        'logreg_on_8_table_features': top1(lambda f: clf.decision_function(f)),
    }

    # the best model's own site choice, and whether the rings it names really exist
    gens = read_jsonl(os.path.join(GENS_DIR, 'gens_v6Rcap_ck1200.jsonl'))
    byid = {r['eval_id']: r for r in gens}
    ok = tot = 0
    for r in ev:
        mol = Chem.MolFromSmiles(r.get('input_smiles') or '')
        if mol is None:
            continue
        pos = named_rings(r['ref_reason'])
        cand = set(s for s in UNI if PATU[s] is not None and mol.HasSubstructMatch(PATU[s]))
        if len(cand) < 2 or not (pos & cand):
            continue
        gr = named_rings(rationale_of(byid[r['eval_id']]['completion'])) & cand
        if not gr:
            continue
        tot += 1
        ok += 1 if (gr & pos) else 0
    rep['edit_site_selection']['v6Rcap_ck1200_own_choice'] = round(ok / max(1, tot), 4)
    rep['edit_site_selection']['v6Rcap_ck1200_n_scored'] = tot

    grounded = named = absent = 0
    for r in gens:
        mol = Chem.MolFromSmiles(r.get('input_smiles') or '')
        ns = named_rings(rationale_of(r['completion']))
        if not ns or mol is None:
            continue
        named += 1
        if all(PATU[s] is not None and mol.HasSubstructMatch(PATU[s]) for s in ns):
            grounded += 1
        else:
            absent += 1
    rep['ring_naming_grounding'] = {
        'gens_naming_a_ring': named, 'all_named_rings_really_present': grounded,
        'some_named_ring_absent': absent,
        'grounding_rate': round(grounded / max(1, named), 4),
        'verdict': 'the model DOES read the structure; the defect is WHICH site it picks'}
    json.dump(rep, open(os.path.join(out, 'stage6_information_ceiling.json'), 'w'), indent=2)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data/r_iteration'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    want = ['1', '2', '3', '4', '5', '6'] if a.stage == 'all' else a.stage.split(',')
    if '1' in want:
        print(json.dumps(stage1(a.out), indent=2))
    if '2' in want:
        print(json.dumps(stage2(a.out), indent=2))
    if '3' in want:
        print(json.dumps(stage3(a.out), indent=2))
    if '4' in want:
        print(json.dumps(stage4(a.out), indent=2))
    if '5' in want:
        print(json.dumps(stage5(a.out), indent=2))
    if '6' in want:
        print(json.dumps(stage6(a.out), indent=2))


if __name__ == '__main__':
    main()
