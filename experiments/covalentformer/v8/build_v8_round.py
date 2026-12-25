#!/usr/bin/env python
"""Build a v8 labelling round, and build it as a controlled A/B against v7.

WHY v8 EXISTS. The v7 3k round recovered reasoning well -- 22,773 rationales over 2,926 papers,
median 44 words, 49.6% carrying a real causal connective against v6's 41.1%. But 83.9% of those
rationales contain something a model CANNOT know at inference from a hit plus a pocket:

    attribution to the authors   73.2%     ("the authors found", "in this series")
    measured value               27.3%     (nM, fold, IC50)
    paper compound label         24.6%     ("compound 12", "R1")
    outcome rather than intent   24.9%     ("resulted in", "improved")

That is not a labelling slip. The v7 brief asks for it: "keep the authors' specifics -- they are
the reason, not decoration". The result is faithful extraction and an unusable training target,
and it is why v7-trained arms emit "the authors interpreted" and "analogue 10". An earlier attempt
to suppress it with a hedging instruction moved overreach 5.3% -> 5.1% while deleting half-lives
and SAR rankings, because the brief and the instruction were asking for opposite things.

v8 SPLITS THE TWO ASKS INTO TWO FIELDS instead of trying to balance them in one:

  rationale_prospective   the TRAINING TARGET. Written as a designer about to make the molecule.
                          No compound labels, no measured values, no attribution, no outcomes.
                          A mechanical checker rejects the row if any appear.
  evidence                the verbatim quote and the authors' specifics, kept for provenance and
                          QA. NEVER trained on.

Plus three fields v7 had no way to express, because it tells labellers the direction is already
verified and to take it as given:
  direction_wrong         the arrow points the wrong way (we measure ~84% correct where the prose
                          is explicit, so ~1 in 6 is wrong and v7 could not say so)
  not_a_design_pair       7a -> 7b parallel series members with no before/after at all (19% of
                          pairs), where any rationale is an invention
  no_reason_in_paper      already v7's empty rationale, kept explicit

THE A/B. Draw the test batch from papers the v7 3k round ALREADY answered, reusing v7's own task
files verbatim. Same paper text, same pairs, same compounds -- only the ask changes. That makes
v7 vs v8 a methodology comparison rather than two different datasets, which is the only way to
know whether the two-field split actually works.

EVAL PAPERS ARE EXCLUDED. 17 of the first_1k papers are in our held-out eval set; labelling them
would put the test set's reasoning into training data.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.expanduser('~/Downloads/covalentformer_labelling_task/lit_v7_3k_SEND')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docs', default='data/v8_candidate_docs.json',
                    help='doc ids available; only those with a v7 task file can be used for the A/B')
    ap.add_argument('--eval', default='data/v6_eval/v6_heldout_eval.jsonl')
    ap.add_argument('--n', type=int, default=60, help='papers in this test batch')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()

    evdocs = {str(json.loads(l)['doc_id']) for l in open(a.eval)}

    # every paper the v7 round has BOTH a task and an answer for: those are the A/B candidates
    have_task = {os.path.basename(p)[len('paper_'):-len('.json')]
                 for p in glob.glob(os.path.join(V7, 'tasks', 'paper_*.json'))}
    have_ans = {os.path.basename(p)[len('paper_'):-len('.jsonl')]
                for p in glob.glob(os.path.join(V7, 'answers', 'paper_*.jsonl'))}
    ab = sorted((have_task & have_ans) - evdocs)
    print('  v7 papers with task+answer, eval excluded: %d' % len(ab))

    # prefer ones that are also in first_1k, so the PDFs are on hand for a human to check
    # the candidate file holds TWO pools: 'ab' (in first_1k AND already v7-labelled, so the A/B
    # is possible) and 'new' (in first_1k but never labelled, which needs pair construction and
    # has no v7 answer to compare against). Only 'ab' can serve the A/B.
    _c = json.load(open(a.docs)) if os.path.exists(a.docs) else {}
    f1k = set(_c.get('ab') or []) if isinstance(_c, dict) else set(_c)
    pref = [d for d in ab if d in f1k]
    print('  of those, also in first_1k: %d' % len(pref))
    pool = pref if len(pref) >= a.n else ab
    rng = random.Random(a.seed)
    pick = sorted(rng.sample(pool, min(a.n, len(pool))))

    os.makedirs(os.path.join(a.out, 'tasks'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'answers'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'v7_reference'), exist_ok=True)
    npair = 0
    for d in pick:
        src = os.path.join(V7, 'tasks', 'paper_%s.json' % d)
        shutil.copy(src, os.path.join(a.out, 'tasks', 'paper_%s.json' % d))
        npair += len(json.load(open(src)).get('pairs') or [])
        # v7's own answers travel with the round but OUTSIDE tasks/, so a labeller cannot see
        # them: they are for our A/B scoring only.
        shutil.copy(os.path.join(V7, 'answers', 'paper_%s.jsonl' % d),
                    os.path.join(a.out, 'v7_reference', 'paper_%s.jsonl' % d))
    json.dump({'what': 'v8 two-field design-reason extraction, A/B against the v7 3k round',
               'brief_version': '8.0', 'papers': len(pick), 'pairs': npair,
               'tasks_copied_from': V7, 'eval_papers_excluded': len(evdocs),
               'ab_design': 'same task files as v7; v7 answers held in v7_reference/ for scoring '
                            'only and NOT visible to the labeller'},
              open(os.path.join(a.out, 'BUILD.json'), 'w'), indent=1)
    print('  wrote %d papers / %d pairs to %s' % (len(pick), npair, a.out))


if __name__ == '__main__':
    main()
