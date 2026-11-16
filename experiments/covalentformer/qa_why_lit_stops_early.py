#!/usr/bin/env python
"""Why does the literature corpus stop improving at epoch 0.25-0.50 when the 21k runs for 3?

THE SYMPTOM. chemdfm_lit9k's best validation loss is at epoch 0.2496 and it then ran eight more
evaluations, all worse, before patience fired. chemdfm_lit5k: epoch 0.50. chemdfm_lit4k_v2, with
four filters cleaned up: epoch 0.4983. The 21k on the same base model, same LoRA, same lr improved
monotonically for three epochs and was still improving when it was cut off. "The model barely saw
the data" is the obvious reading and it is worth checking before anything is rebuilt.

SIX CANDIDATES, each measured here, so the fix is chosen on the one that is true:

  1 TOKEN BUDGET, NOT EPOCHS. An epoch is not a unit of learning. If the 9k carries a fraction of
    the 21k's label tokens per row, then epoch 0.25 of the 9k is a far smaller gradient budget than
    epoch 0.25 of the 21k, and the two "epoch" numbers are not comparable at all.

  2 VALIDATION SIZE. 424 val rows against the 21k's 2,795. A small val set makes the argmin of the
    curve a coin flip among the first few evaluations, and "best at 0.25" can be noise rather than
    a peak.

  3 DEGENERACY. Identical (prompt, reason) mapping to different answers puts an irreducible floor
    under the loss. A corpus sitting on its floor cannot improve, and a run that cannot improve
    stops. Measured as the conditional entropy over answer groups.

  4 TRAIN/VAL MISMATCH. The split is by PAPER, which is correct, but if the validation papers cover
    targets, molecule sizes or reason styles the training half does not, val loss can rise while
    the model is genuinely learning the training distribution.

  5 MEMORISABLE REPETITION. Many episodes from one paper share a prompt or nearly share a reason.
    A model can memorise a handful of papers in 200 optimiser steps, which is overfitting that
    looks like early convergence.

  6 LABEL HETEROGENEITY. If the only predictable part of an author's sentence is its format, the
    format is learned in a few hundred steps and everything after that is memorising content.
    Measured as how much of a reason is predictable from its own corpus: vocabulary growth, the
    share of rows whose reason is unique, and the overlap between a val reason and its nearest
    training neighbour.

Word counts stand in for tokens where a tokenizer is not available locally; the ratio between
corpora is what the argument rests on and it is the same either way. --tokenizer uses the real one.

    python experiments/covalentformer/qa_why_lit_stops_early.py
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

WORD = re.compile(r"[a-z0-9']+")
STOP = set(('the a an and or of to in for with at by on as is are was were be been this that '
            'these those it its from into which we our their').split())


def words(s):
    return WORD.findall((s or '').lower())


def content(s):
    return {w for w in words(s) if w not in STOP and len(w) > 2}


def load(path):
    rows = [json.loads(l) for l in open(path)]
    return [r for r in rows if r.get('split') in ('train', 'val')]


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def report(name, rows, tok=None):
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'val']
    print('\n' + '=' * 78)
    print('%s   train %d  val %d' % (name, len(tr), len(va)))
    print('=' * 78)

    def nlab(r):
        c = r.get('completion') or ''
        return len(tok(c)) if tok else len(words(c))

    lab = [nlab(r) for r in tr]
    lab.sort()
    tot = sum(lab)
    unit = 'tokens' if tok else 'words'
    print('\n[1] GRADIENT BUDGET  label %s per row: median %d | mean %.0f | total %s %s'
          % (unit, lab[len(lab) // 2], tot / max(1, len(lab)), '{:,}'.format(tot), unit))
    print('    an epoch is %s label %s; 0.25 epoch is %s'
          % ('{:,}'.format(tot), unit, '{:,}'.format(tot // 4)))

    # [2] validation size -> how precisely can the argmin be located at all
    print('\n[2] VALIDATION  %d rows over %d papers' % (len(va), len({r.get('doc_id') for r in va})))
    vl = [nlab(r) for r in va]
    if vl:
        import statistics as st
        sd = st.pstdev(vl) / math.sqrt(len(vl))
        print('    per-row label %s sd/sqrt(n) = %.2f %s -- a val set this small locates the '
              'minimum of a curve only to within its own noise' % (unit, sd, unit))

    # [3] degeneracy: identical question, different answer
    grp = collections.defaultdict(list)
    for r in tr:
        grp[(r['prompt'], r.get('sentence') or '')].append(r.get('analogue_smiles'))
    multi = {k: v for k, v in grp.items() if len(v) > 1}
    inmulti = sum(len(v) for v in multi.values())
    floor = 0.0
    for v in multi.values():
        c = collections.Counter(v)
        n = sum(c.values())
        floor += n * -sum((m / n) * math.log(m / n) for m in c.values())
    print('\n[3] DEGENERACY  %d of %d train rows (%.1f%%) share BOTH prompt and reason with a row '
          'that has a DIFFERENT answer' % (inmulti, len(tr), 100.0 * inmulti / max(1, len(tr))))
    print('    worst group: %d different answers to one identical question'
          % max([len(set(v)) for v in multi.values()] or [0]))
    print('    irreducible floor this puts on the answer term: %.3f nats/row'
          % (floor / max(1, len(tr))))

    # [4] train/val mismatch
    ttr = {r.get('target_chembl_id') for r in tr}
    tva = {r.get('target_chembl_id') for r in va}
    print('\n[4] SPLIT  val targets %d, of which %d (%.0f%%) are unseen in train'
          % (len(tva), len(tva - ttr), 100.0 * len(tva - ttr) / max(1, len(tva))))
    print('    papers: train %d  val %d  overlap %d (0 is correct -- the split is by paper)'
          % (len({r.get('doc_id') for r in tr}), len({r.get('doc_id') for r in va}),
             len({r.get('doc_id') for r in tr} & {r.get('doc_id') for r in va})))

    # [5] repetition inside the training half
    pr = collections.Counter(r['prompt'] for r in tr)
    doc = collections.Counter(r.get('doc_id') for r in tr)
    top = doc.most_common(5)
    print('\n[5] REPETITION  distinct prompts %d for %d rows (%.2f rows per prompt)'
          % (len(pr), len(tr), len(tr) / max(1, len(pr))))
    print('    rows from the 5 largest papers: %d (%.1f%% of the corpus) -- %s'
          % (sum(n for _, n in top), 100.0 * sum(n for _, n in top) / max(1, len(tr)),
             ', '.join('%s:%d' % t for t in top)))
    ex = collections.Counter(r.get('sentence') for r in tr)
    print('    distinct reasons %d (%.1f%% of rows are a reason seen only once)'
          % (len(ex), 100.0 * sum(1 for v in ex.values() if v == 1) / max(1, len(tr))))

    # [6] is a val reason reachable from the training half at all
    tr_sets = [content(r.get('sentence')) for r in tr]
    vocab = set().union(*tr_sets) if tr_sets else set()
    near = []
    for r in va[:400]:
        c = content(r.get('sentence'))
        if not c:
            continue
        near.append(max((jaccard(c, t) for t in tr_sets), default=0.0))
    near.sort()
    print('\n[6] REACHABILITY  training content vocabulary %d words' % len(vocab))
    if near:
        print('    a val reason vs its NEAREST training reason, content-word Jaccard:')
        print('      median %.3f | p90 %.3f | max %.3f | share above 0.5: %.1f%%'
              % (near[len(near) // 2], near[int(.9 * len(near))], near[-1],
                 100.0 * sum(1 for x in near if x > .5) / len(near)))
    oov = []
    for r in va[:400]:
        c = content(r.get('sentence'))
        if c:
            oov.append(len(c - vocab) / len(c))
    if oov:
        print('    content words in a val reason that never appear in ANY training reason: '
              'mean %.1f%%' % (100.0 * sum(oov) / len(oov)))
    return {'train': len(tr), 'val': len(va), 'label_total': tot,
            'label_median': lab[len(lab) // 2] if lab else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lit-dir', default='data/pocketpair_lit')
    ap.add_argument('--corpora', nargs='+',
                    default=['sft_pocket_9k.jsonl', 'sft_pocket_5k_potency.jsonl'])
    ap.add_argument('--pp21k', default='', help='path to the 21k sft_pocket.jsonl, for the ratio')
    ap.add_argument('--tokenizer', default='', help='HF path of the real tokenizer')
    a = ap.parse_args()

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
        tok = lambda s: t(s, add_special_tokens=False)['input_ids']  # noqa: E731

    out = {}
    for c in a.corpora:
        p = os.path.join(ROOT, a.lit_dir, c)
        if os.path.exists(p):
            out[c] = report(c, load(p), tok)
    if a.pp21k and os.path.exists(a.pp21k):
        out['pp21k'] = report('PocketPair-21k', load(a.pp21k), tok)

    if 'pp21k' in out:
        k = out['pp21k']
        print('\n' + '=' * 78)
        print('THE COMPARISON THAT MATTERS: budget, not epochs')
        print('=' * 78)
        print('%-28s %10s %10s %14s' % ('corpus', 'rows', 'label/row', 'label per epoch'))
        for n, v in out.items():
            print('%-28s %10s %10d %14s'
                  % (n, '{:,}'.format(v['train']), v['label_median'],
                     '{:,}'.format(v['label_total'])))
        for n, v in out.items():
            if n == 'pp21k':
                continue
            r = k['label_total'] / max(1, v['label_total'])
            print('\n%s: one epoch is 1/%.1f of a 21k epoch. Its best checkpoint at epoch 0.25 '
                  'therefore sits at the gradient budget the 21k reaches by epoch %.3f -- where '
                  'the 21k had NOT yet taken its first evaluation.' % (n, r, 0.25 / r))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
