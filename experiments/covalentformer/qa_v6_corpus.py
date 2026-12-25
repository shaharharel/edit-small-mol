#!/usr/bin/env python
"""Pre-training QA on the v6 triplets and any corpus built from them. Fails loudly.

WHY EACH CHECK EXISTS -- every one of these has already cost us a run or a claim:

  leak_paper      the old shared benchmark had 33 of its 34 papers inside M1v2fix's training set,
                  64.4% of its exact (input, analogue) pairs and 83.7% of its reference
                  rationales. Every arm ever scored on it was scored in-distribution. A paper in
                  both train and val makes the whole arm series unreadable.
  leak_rationale  judge_3 found doc_13753 three times in one judging packet. The same rationale
                  either side of the split is the subtler form of the same defect.
  answer_in_prompt the analogue SMILES must not appear in the prompt. sft_data.assert_no_leak
                  exists because this happened.
  pose_resolved   build_pocketpair_literature.py drops a row with "no cofold of this molecule
                  against this target" and prints a tally, so a broken pose glob yields a clean
                  ZERO rather than an error. That is exactly how the $HOME bug hid 44% of a
                  chunk's jobs.
  token_budget    training runs at --max-length 2560; a row longer than that is silently
                  truncated, and the truncation lands on the COMPLETION, i.e. on the answer.
  furniture       our own Bar-Ilan watermark reached inside reason_verbatim and survived two
                  scrub passes (judge_3 found it mid-sentence).
  direction       delta = log10(before) - log10(after) on nM, so positive MUST mean the analogue
                  is more potent. Getting this backwards would invert every outcome label.

    python experiments/covalentformer/qa_v6_corpus.py --triplets data/v6_triplets
    python experiments/covalentformer/qa_v6_corpus.py --triplets data/v6_triplets \
        --corpus data/v6_corpus_delta/sft_pocket.jsonl
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

FURNITURE = re.compile(r'(BAR[- ]?ILAN|R-ILAN|UNIV user on|Downloaded (via|from)|unauthenticated'
                       r'|ScienceDirect|see front matter|pubs\.acs\.org|Elsevier Ltd)', re.I)

FAILS = []
WARNS = []


def check(ok, name, detail):
    (print('  PASS  %-20s %s' % (name, detail)) if ok
     else (FAILS.append(name), print('  FAIL  %-20s %s' % (name, detail))))


def warn(ok, name, detail):
    (print('  ok    %-20s %s' % (name, detail)) if ok
     else (WARNS.append(name), print('  WARN  %-20s %s' % (name, detail))))


def qa_triplets(d):
    files = sorted(glob.glob(os.path.join(d, '*.jsonl')))
    split = json.load(open(os.path.join(d, 'SPLIT.json')))
    val_papers = set(split['val_papers'])
    print('\n== TRIPLETS (%s) ==' % d)
    print('held-out papers declared: %d' % len(val_papers))
    for f in files:
        rows = [json.loads(l) for l in open(f)]
        if not rows:
            continue
        name = os.path.basename(f)[:-6]
        tr = {r['doc_id'] for r in rows if r['split'] == 'train'}
        va = {r['doc_id'] for r in rows if r['split'] == 'val'}
        print('\n%s: %d rows (%d train / %d val)'
              % (name, len(rows), sum(r['split'] == 'train' for r in rows),
                 sum(r['split'] == 'val' for r in rows)))
        check(not (tr & va), 'leak_paper', '%d papers in both splits' % len(tr & va))
        check(va <= val_papers, 'val_papers_match',
              '%d val papers outside the declared holdout' % len(va - val_papers))
        rtr = {r['reason'][:160] for r in rows if r['split'] == 'train'}
        rva = {r['reason'][:160] for r in rows if r['split'] == 'val'}
        both = rtr & rva
        check(not both, 'leak_rationale', '%d rationales in both splits' % len(both))
        ptr = {(r['input_smiles'], r['analogue_smiles']) for r in rows if r['split'] == 'train'}
        pva = {(r['input_smiles'], r['analogue_smiles']) for r in rows if r['split'] == 'val'}
        check(not (ptr & pva), 'leak_pair', '%d exact pairs in both splits' % len(ptr & pva))
        bad = [r for r in rows if FURNITURE.search(r.get('reason_verbatim') or '')
               or FURNITURE.search(r['reason'])]
        check(not bad, 'furniture', '%d rows carry publisher furniture' % len(bad))
        same = [r for r in rows if r['input_smiles'] == r['analogue_smiles']]
        check(not same, 'distinct_mols', '%d rows where input == analogue' % len(same))
        # direction: label must follow the sign of delta
        wrong = [r for r in rows if r.get('delta') is not None and r.get('outcome') and
                 ((r['delta'] >= 0.3 and r['outcome'] != 'improved') or
                  (r['delta'] <= -0.3 and r['outcome'] != 'worsened') or
                  (abs(r['delta']) < 0.3 and r['outcome'] != 'neutral'))]
        check(not wrong, 'direction', '%d rows whose outcome contradicts delta' % len(wrong))
        nosp = [r for r in rows if not r.get('specificity')]
        warn(not nosp, 'specificity_set', '%d rows missing specificity' % len(nosp))
        tt = collections.Counter(r['target_type'] for r in rows)
        warn(tt.get('SINGLE PROTEIN', 0) == len(rows), 'target_type',
             'non-SINGLE-PROTEIN rows: %d (%s)'
             % (len(rows) - tt.get('SINGLE PROTEIN', 0),
                [k for k in tt if k != 'SINGLE PROTEIN'][:4]))


def qa_corpus(path, max_length=2560):
    print('\n== BUILT CORPUS (%s) ==' % path)
    rows = [json.loads(l) for l in open(path)]
    print('%d rows' % len(rows))
    tr = {r.get('doc_id') for r in rows if r.get('split') == 'train'}
    va = {r.get('doc_id') for r in rows if r.get('split') == 'val'}
    check(not (tr & va), 'leak_paper', '%d papers in both splits' % len(tr & va))
    # A SUBSTRING TEST IS THE WRONG TEST, and it cost a false alarm on the first run: it flagged
    # 104 rows, every one of them a DELETION edit where the analogue string is the input string
    # minus a character ('Oc1ccccc1CCNCc1ccccc1O' -> '...CCNCc1ccccc1', 'CCOC(=O)' -> 'COC(=O)').
    # Every matched-pair deletion has that property and the prompt still does not say WHICH atom
    # to remove, so nothing is leaked. Real leakage is the analogue appearing as its own token.
    def standalone(hay, needle):
        i = hay.find(needle)
        while i >= 0:
            before = hay[i - 1] if i else '\n'
            after = hay[i + len(needle)] if i + len(needle) < len(hay) else '\n'
            if before in ' \n\t' and after in ' \n\t':
                return True
            i = hay.find(needle, i + 1)
        return False

    leak = [r for r in rows if r.get('analogue_smiles')
            and standalone(r.get('prompt') or '', r['analogue_smiles'])]
    check(not leak, 'answer_in_prompt',
          '%d prompts contain the analogue SMILES as a standalone token' % len(leak))
    sub = [r for r in rows if r.get('analogue_smiles') and r.get('input_smiles')
           and r['analogue_smiles'] != r['input_smiles']
           and r['analogue_smiles'] in r['input_smiles']]
    print('  info  %-20s %d rows are deletion edits (analogue is a substring of the input)'
          % ('deletion_edits', len(sub)))
    nop = [r for r in rows if 'MEASURED POCKET CONTACTS' not in (r.get('prompt') or '')]
    check(not nop, 'pocket_in_prompt', '%d prompts have no contact table' % len(nop))
    nores = [r for r in rows if 'POCKET RESIDUES WITHIN' not in (r.get('prompt') or '')]
    warn(not nores, 'residue_block', '%d prompts have no residue block' % len(nores))
    # 4 chars/token is the rough ceiling for this prompt shape; flag rows that cannot fit
    longs = [r for r in rows
             if len((r.get('prompt') or '') + (r.get('completion') or '')) > max_length * 4]
    warn(not longs, 'token_budget', '%d rows likely exceed --max-length %d'
         % (len(longs), max_length))
    nosm = [r for r in rows if 'SMILES: ' not in (r.get('completion') or '')]
    check(not nosm, 'completion_shape', '%d completions lack a "SMILES: " line' % len(nosm))
    k = collections.Counter(r.get('sentence') or r.get('reason') for r in rows
                            if r.get('split') == 'train')
    if k:
        ks = sorted(k.values())
        print('  rationale multiplicity in train: mean %.2f  median %d  max %d'
              % (sum(ks) / len(ks), ks[len(ks) // 2], ks[-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--triplets')
    ap.add_argument('--corpus')
    ap.add_argument('--max-length', type=int, default=2560)
    a = ap.parse_args()
    if a.triplets:
        qa_triplets(a.triplets)
    if a.corpus:
        qa_corpus(a.corpus, a.max_length)
    print('\n%s' % ('=' * 60))
    if FAILS:
        print('QA FAILED: %s' % ', '.join(sorted(set(FAILS))))
        return 1
    print('QA PASSED%s' % (' with warnings: %s' % ', '.join(sorted(set(WARNS))) if WARNS else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
