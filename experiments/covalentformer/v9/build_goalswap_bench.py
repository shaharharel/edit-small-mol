#!/usr/bin/env python
"""The paired goal-swap benchmark: does a documented design goal predict WHICH analogue was made?

THE DESIGN. The corpus holds 1,762 parents carrying more than one distinct rationale. Where a parent
x has two goals g1, g2 with documented products x1', x2', score all four combinations under a model
s and take

    delta = s(x,g1,x1') + s(x,g2,x2') - s(x,g1,x2') - s(x,g2,x1')

Positive delta means the model prefers the DOCUMENTED assignment over the swapped one. The point of
the paired form is that any additive preference for a product -- because it is more drug-like, more
common, shorter, or simply more probable under the base model -- appears in both the documented and
the swapped term and CANCELS. A model cannot win here by liking one molecule more; it can only win
by using the goal. That is what makes this a sharper test than top-k recovery.

WHAT IS EXCLUDED, AND WHY. A cell where both products plausibly serve both goals is not evidence
either way, so pairs are dropped when the two rationales are near-duplicates (the swap would be
vacuous) or when the two products are identical. Everything else is kept and STRATIFIED rather than
filtered, because the interesting result is how performance moves across strata:

  * chemist-confirmed goal-only rationales (both goals rated design_intent by the panel)
  * mixed / structurally informative
  * product-revealing (either goal trips the rule-1 install grammar)

If the effect survives only in the product-revealing stratum, the model is reading structure out of
the rationale, not intent -- which is the single most important thing to learn before paying for
more extraction.

SCORING IS NOT DONE HERE. This writes the quadruples; a scorer computes log P(x' | x, g) under
whichever adapter is being tested, plus the two controls (generic endpoint label, shuffled goal).

    python build_goalswap_bench.py --out data/v9_goalswap
"""
from __future__ import annotations

import argparse
import collections
import difflib
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENDPOINT = re.compile(r'\b(potency|activity|affinity|selectivity|solubilit\w+|stabilit\w+|'
                      r'permeabilit\w+|clearance|bioavailab\w+|exposure|hERG|toxicit\w+)\b', re.I)


def norm(s):
    return re.sub(r'\s+', ' ', (s or '').strip().lower())


def near_duplicate(a, b, thresh=0.75):
    """Textual paraphrase guard. Crude on purpose -- the semantic audit is a separate agent pass;
    this only stops a swap that is vacuous on its face."""
    return difflib.SequenceMatcher(None, a, b).ratio() >= thresh


def panel_labels():
    """distinct-rationale -> majority chemist label, from the 4-rater panel of 625."""
    votes = collections.defaultdict(list)
    batches = {}
    # batch files are {id: rationale_string}; ids are per-batch, so key by (batch, id)
    for f in sorted(glob.glob(os.path.join('data/v9_designbench/label_batches', 'batch_*.json'))):
        b = os.path.basename(f).replace('.json', '')
        for rid, text in json.load(open(f)).items():
            batches['%s:%s' % (b, rid)] = norm(text if isinstance(text, str)
                                               else (text or {}).get('rationale') or '')
    for f in sorted(glob.glob('data/v9_designbench/labels_agent*.json')):
        for rid, rec in json.load(open(f)).items():
            # agent keys may be bare ids or 'batch_000:12'; try both
            s = batches.get(str(rid))
            if s is None:
                hits = [v for k, v in batches.items() if k.endswith(':%s' % rid)]
                s = hits[0] if len(hits) == 1 else None
            if s:
                votes[s].append((rec or {}).get('label'))
    out = {}
    for s, vs in votes.items():
        vs = [v for v in vs if v]
        if not vs:
            continue
        out[s] = collections.Counter(vs).most_common(1)[0][0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default='data/v8/leak_v6cap3.jsonl')
    ap.add_argument('--out', default='data/v9_goalswap')
    a = ap.parse_args()

    sys.path.insert(0, HERE)
    from check_my_submission import check_rationale

    rows = [json.loads(l) for l in open(a.rows) if l.strip()]
    panel = panel_labels()

    # parent -> goal -> set(products), kept within one paper so a "cell" is one decision
    tree = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows:
        tree[(r['input_smiles'], str(r['doc_id']))][norm(r['sentence'])].add(r['analogue_smiles'])

    quads, dropped = [], collections.Counter()
    for (parent, doc), goals in tree.items():
        gs = sorted(goals)
        if len(gs) < 2:
            continue
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                g1, g2 = gs[i], gs[j]
                if near_duplicate(g1, g2):
                    dropped['near_duplicate_goals'] += 1
                    continue
                p1, p2 = goals[g1] - goals[g2], goals[g2] - goals[g1]
                if not p1 or not p2:
                    dropped['no_product_unique_to_a_goal'] += 1
                    continue
                x1, x2 = sorted(p1)[0], sorted(p2)[0]
                leak = bool(check_rationale(g1)[0]) or bool(check_rationale(g2)[0])
                lab = {panel.get(g1), panel.get(g2)}
                if lab == {'design_intent'}:
                    stratum = 'chemist_goal_only'
                elif leak:
                    stratum = 'product_revealing'
                elif panel.get(g1) or panel.get(g2):
                    stratum = 'chemist_mixed'
                else:
                    stratum = 'unrated'
                quads.append({
                    'parent': parent, 'doc_id': doc,
                    'goal_1': g1, 'goal_2': g2,
                    'product_1': x1, 'product_2': x2,
                    'stratum': stratum,
                    'rule1_leak': leak,
                    'panel_1': panel.get(g1), 'panel_2': panel.get(g2),
                    # controls: same endpoint words, no reasoning; and the shuffled negative
                    'endpoint_1': ' '.join(sorted(set(m.group(0).lower()
                                                      for m in ENDPOINT.finditer(g1)))) or None,
                    'endpoint_2': ' '.join(sorted(set(m.group(0).lower()
                                                      for m in ENDPOINT.finditer(g2)))) or None,
                })

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'quadruples.jsonl'), 'w') as fh:
        for q in quads:
            fh.write(json.dumps(q) + '\n')

    print('goal-swap quadruples: %d' % len(quads))
    print('  distinct parents: %d | papers: %d'
          % (len({q['parent'] for q in quads}), len({q['doc_id'] for q in quads})))
    for k, v in collections.Counter(q['stratum'] for q in quads).most_common():
        print('  %-22s %5d' % (k, v))
    print('dropped:')
    for k, v in dropped.most_common():
        print('  %-32s %5d' % (k, v))
    same_ep = sum(1 for q in quads
                  if q['endpoint_1'] and q['endpoint_1'] == q['endpoint_2'])
    print('SAME endpoint, different reasoning: %d  <- the incremental-reasoning cell' % same_ep)
    print('wrote %s/quadruples.jsonl' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
