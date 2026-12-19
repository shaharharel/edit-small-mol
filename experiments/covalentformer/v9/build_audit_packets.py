#!/usr/bin/env python
"""Stratified packets for the merged fan-out audit + hierarchy-availability test.

TWO QUESTIONS, ONE SAMPLE. (a) Does an episode's stated reason genuinely belong to each pair filed
under it, and does that hold as the episode grows? (b) How much of the objective / hypothesis /
strategy / constraints hierarchy is actually recoverable from the source paper, versus lost to the
v6 contract's compression to ~13 words?

WHY STRATIFIED AND NOT OVERSAMPLED. Oversampling the 21+ episodes is right for the linkage
question -- that is where spray would live -- but it would bias the hierarchy estimate, because big
episodes plausibly sit in papers with richer discussion. So: equal cells across five fan-out
strata, each result reported per stratum AND reweighted to the corpus's real episode distribution.

WHY STAGE A IS BLIND, AND HOW. If a chemist reads the existing rationale first, what we measure is
their willingness to elaborate on someone else's interpretation. So Stage A ships the paper and
identifies the episode ONLY by its compound pairs ("the authors made 15 from 12") -- never by its
rationale. The previous extraction is revealed in Stage B, after Stage A is written and frozen.

WHY PAIRS FOR LINKAGE ARE DRAWN AT RANDOM. Picking the best-evidenced pairs would answer a question
nobody asked. Up to `--link-pairs` are drawn uniformly from the episode, independent of whether
their change_quote names them.

    python build_audit_packets.py --out data/v9_audit --per-stratum 10
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random

SUBS = os.path.expanduser('~/Downloads/covalentformer_labelling_task/lit_v6_3k/submissions')
TASKS = os.path.expanduser('~/Downloads/covalentformer_labelling_task/lit_v6_3k/tasks')
STRATA = [('1', 1, 1), ('2-3', 2, 3), ('4-8', 4, 8), ('9-20', 9, 20), ('21+', 21, 10 ** 6)]


def stratum_of(n):
    for name, lo, hi in STRATA:
        if lo <= n <= hi:
            return name
    return None


def paper_payload(task):
    """The source material a chemist needs, and nothing that reveals the old rationale."""
    return {
        'title': task.get('title'),
        'doi': task.get('doi'),
        'body_text': task.get('body_text') or '',
        'caption_text': task.get('caption_text') or '',
        'table_rows': task.get('table_rows') or [],
        'experimental_names': task.get('experimental_names') or [],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/v9_audit')
    ap.add_argument('--per-stratum', type=int, default=10)
    ap.add_argument('--link-pairs', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    pool = collections.defaultdict(list)
    corpus = collections.Counter()
    for f in sorted(glob.glob(SUBS + '/*.json')):
        try:
            sub = json.load(open(f))
        except Exception:                                        # noqa: BLE001
            continue
        tf = os.path.join(TASKS, os.path.basename(f))
        if not os.path.exists(tf):
            continue
        for i, e in enumerate(sub.get('episodes') or []):
            pcs = e.get('pair_changes') or []
            s = stratum_of(len(pcs))
            if not s:
                continue
            corpus[s] += 1
            if (e.get('design_rationale') or '').strip() and pcs:
                pool[s].append((f, tf, i, e))

    os.makedirs(a.out, exist_ok=True)
    picked = []
    for name, _, _ in STRATA:
        cand = pool.get(name) or []
        rng.shuffle(cand)
        picked.extend((name, c) for c in cand[:a.per_stratum])

    A, B = [], []
    for stratum, (sf, tf, idx, e) in picked:
        task = json.load(open(tf))
        doc = os.path.basename(sf).replace('.json', '')
        eid = '%s__ep%d' % (doc, idx)
        pcs = e.get('pair_changes') or []
        pairs = [{'before': p.get('before'), 'after': p.get('after')} for p in pcs]
        link = list(range(len(pcs)))
        rng.shuffle(link)
        link = sorted(link[:a.link_pairs])

        A.append({
            'episode_id': eid, 'stratum': stratum, 'doc': doc,
            'n_pairs_total': len(pcs),
            'paper': paper_payload(task),
            # the ONLY identification of the decision: which compounds it produced
            'the_decision': {
                'description': 'The authors prepared the compounds below from their parents. '
                               'Reconstruct, from the paper alone, the reasoning behind this '
                               'decision.',
                'pairs': pairs},
            'pairs_to_assess_for_linkage': [
                {'i': i, 'before': pcs[i].get('before'), 'after': pcs[i].get('after')}
                for i in link],
        })
        B.append({
            'episode_id': eid, 'stratum': stratum,
            'previous_extraction': {
                'design_rationale': e.get('design_rationale'),
                'reason_verbatim': e.get('reason_verbatim'),
                'evidence_section': e.get('evidence_section'),
                'intent_class': e.get('intent_class'),
                'basis': e.get('basis'),
                'outcome': e.get('outcome'),
                'n_pairs': len(pcs),
                'pairs': [{'i': i, 'before': p.get('before'), 'after': p.get('after'),
                           'change_quote': p.get('change_quote'),
                           'mechanism_quote': p.get('mechanism_quote'),
                           'pair_source': p.get('pair_source')}
                          for i, p in enumerate(pcs)]},
        })

    json.dump(A, open(os.path.join(a.out, 'stage_A_packets.json'), 'w'), indent=1)
    json.dump(B, open(os.path.join(a.out, 'stage_B_reveal.json'), 'w'), indent=1)
    json.dump({'corpus_episode_distribution': dict(corpus),
               'sampled': collections.Counter(s for s, _ in picked),
               'reweight_note': 'per-stratum results must be reweighted by '
                                'corpus_episode_distribution for a corpus-level estimate'},
              open(os.path.join(a.out, 'SAMPLING.json'), 'w'), indent=1)

    print('sampled %d episodes' % len(picked))
    for name, _, _ in STRATA:
        got = sum(1 for s, _ in picked if s == name)
        print('  %-6s %2d of %2d available | corpus episodes in stratum: %d'
              % (name, got, min(a.per_stratum, len(pool.get(name) or [])), corpus[name]))
    sz = [len(json.dumps(x['paper'])) for x in A]
    print('paper payload chars: median %d  max %d' % (sorted(sz)[len(sz) // 2], max(sz)))
    print('wrote %s/{stage_A_packets,stage_B_reveal,SAMPLING}.json' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
