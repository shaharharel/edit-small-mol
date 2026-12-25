#!/usr/bin/env python
"""Blinded head-to-head: v6's rationale vs v7's, for the SAME compound pair.

WHY A/B ON ONE PAIR RATHER THAN SCORING EACH SEPARATELY. The v7 QA is mechanical -- quotes
verbatim (0 failures in 6,411 items), `covers` labels real, series statements identical across the
set they cover, purpose language present. All of that says v7 is well FORMED. None of it says v7 is
BETTER. The v5.3 arm is the standing warning: it passed every surface metric we had and the judges
found 24.2% of its structural claims contradicted by the contact table it was given.

Scoring two corpora separately on a rubric also wastes the strongest comparison available. We hold
BOTH rationales for the same 1,883 pairs, so the question can be asked directly -- which of these
two explanations is more use to a chemist -- which is far more sensitive than two absolute scores
read against each other.

WHAT IS HIDDEN, AND WHY EACH THING IS HIDDEN.

  Which rationale is which.      Order is randomised per item and the key is written outside the
                                 packet. v7 rationales average 58 words against v6's 13, so a judge
                                 who knew the provenance could rank by length alone.

  The evidence quotes.           v7 requires a verbatim quote and v6 never did, so showing quotes
                                 would hand the judge a provenance tell AND let "has evidence
                                 attached" stand in for "is better reasoning". The quote-backing is
                                 already measured separately and perfectly: 100% for v7, never
                                 checked for v6. This round asks only about the reasoning.

  The paper.                     A judge with the paper would grade recall of it. The question here
                                 is whether the rationale, as written, tells a chemist something
                                 worth acting on about the molecule in front of them.

PAIRS WITH NO v7 RATIONALE ARE INCLUDED DELIBERATELY. v7 returns an empty rationale for ~11.5% of
pairs where the paper gives no reason, and v6 invented one for every single pair. Those items are
the sharpest in the set: if judges prefer v6's invented reason to v7's silence, the whole
scope-none design is wrong and we need to know. They are marked in the key, not in the packet.

    python experiments/covalentformer/build_v6_v7_headtohead.py \
        --v7-verdicts 'data/v7_extraction/verdicts/*.jsonl' \
        --v7-tasks data/v7_extraction/tasks \
        --triplets data/v6_triplets/v6_all.jsonl \
        --n 150 --out data/v7_judge/headtohead --key-out data/v7_judge/headtohead_KEY.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random


INSTRUCTIONS = """# Which explanation is more useful?

Each item gives a compound pair from a medicinal-chemistry paper: a starting molecule, the analogue
the authors made, the protein target, and the measured potency change. Then two explanations,
**A** and **B**, of why the change was made.

The two explanations come from different sources. You are not told which is which, and they differ
in length and style in ways that do not track quality — judge the content.

You do not have the paper. That is deliberate: the question is not who remembered the paper better,
it is which explanation tells a working chemist something worth acting on about this molecule.

For each item, answer as JSON, one object per line:

- `item_id`
- `more_useful` — `A` | `B` | `equal` | `neither`. Which would you rather have in front of you when
  deciding what to make next in this series?
- `why` — one clause. What made the difference.
- `a_states_purpose` / `b_states_purpose` — `yes` | `no`. Does it say what the change was meant to
  achieve, as opposed to restating what changed or reporting that it worked?
- `a_overreaches` / `b_overreaches` — `yes` | `no`. Does it assert a mechanism, interaction or
  property effect more specific than a paper could reasonably support for this one pair? Judge the
  claim's strength, not whether you personally agree with it.
- `a_specific_to_pair` / `b_specific_to_pair` — `yes` | `no`. Could this sentence be about this
  particular transformation, or would it fit any analogue in the series equally well?

One of the two may be **empty**. An empty explanation means that source declined to give a reason.
Treat it on its merits: sometimes nothing is the honest answer and is more useful than a guess,
sometimes it is simply a gap. Say which with `more_useful` and `why`.

Answer every item.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v7-verdicts', required=True)
    ap.add_argument('--v7-tasks', required=True)
    ap.add_argument('--triplets', required=True)
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--seed', type=int, default=23)
    ap.add_argument('--out', required=True)
    ap.add_argument('--key-out', required=True)
    a = ap.parse_args()

    if os.path.abspath(a.key_out).startswith(os.path.abspath(a.out) + os.sep):
        ap.error('--key-out is inside --out; that ships the key with the packet')

    # v7 answers, by pair_id
    v7 = {}
    for f in glob.glob(a.v7_verdicts):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get('pair_id'):
                v7[r['pair_id']] = r

    # the pair context and v6's rationale both live in the task files
    ctx = {}
    for f in glob.glob(os.path.join(a.v7_tasks, 'paper_*.json')):
        d = json.load(open(f))
        for p in d['pairs']:
            ctx[p['pair_id']] = {'paper': d['doc_id'], 'pair': p,
                                 'v6': (p.get('v6_rationale_for_reference') or '').strip()}

    # tasks built with --ship carry no v6 rationale; fall back to the triplets
    if not any(c['v6'] for c in ctx.values()):
        by = collections.defaultdict(list)
        for line in open(a.triplets):
            r = json.loads(line)
            by[str(r['doc_id'])].append(r)
        for pid, c in ctx.items():
            doc, idx = pid.rsplit('-', 1)
            rows = by.get(doc, [])
            hit = [r for r in rows
                   if r.get('input_smiles') == c['pair'].get('smiles_before')
                   and r.get('analogue_smiles') == c['pair'].get('smiles_after')]
            if hit:
                c['v6'] = (hit[0].get('reason') or '').strip()

    usable = [pid for pid in v7 if pid in ctx and ctx[pid]['v6']]
    rng = random.Random(a.seed)
    rng.shuffle(usable)

    # keep the empty-v7 share near its natural rate rather than sampling it away or over-weighting
    empty = [p for p in usable if not (v7[p].get('rationale') or '').strip()]
    full = [p for p in usable if (v7[p].get('rationale') or '').strip()]
    n_empty = min(len(empty), max(1, round(a.n * 0.12)))
    picked = empty[:n_empty] + full[:a.n - n_empty]
    rng.shuffle(picked)

    os.makedirs(a.out, exist_ok=True)
    items, key = [], []
    for i, pid in enumerate(picked):
        c = ctx[pid]
        p = c['pair']
        v7r = (v7[pid].get('rationale') or '').strip()
        v6r = c['v6']
        flip = rng.random() < 0.5
        A, B = (v6r, v7r) if flip else (v7r, v6r)
        iid = 'H%03d' % i
        items.append({'item_id': iid,
                      'target': p.get('target'),
                      'starting_molecule': p.get('smiles_before'),
                      'analogue_made': p.get('smiles_after'),
                      'potency_change_log10': p.get('potency_change_log10'),
                      'explanation_A': A, 'explanation_B': B})
        key.append({'item_id': iid, 'pair_id': pid, 'paper': c['paper'],
                    'A_source': 'v6' if flip else 'v7',
                    'B_source': 'v7' if flip else 'v6',
                    'v7_empty': not v7r,
                    'v7_applies_to': v7[pid].get('applies_to')})

    with open(os.path.join(a.out, 'items.jsonl'), 'w') as fh:
        for it in items:
            fh.write(json.dumps(it) + '\n')
    open(os.path.join(a.out, 'INSTRUCTIONS.md'), 'w').write(INSTRUCTIONS)
    os.makedirs(os.path.dirname(a.key_out) or '.', exist_ok=True)
    json.dump(key, open(a.key_out, 'w'), indent=1)

    blob = open(os.path.join(a.out, 'items.jsonl')).read()
    for tell in ('v6', 'v7', 'applies_to', 'quote', 'covers'):
        assert tell not in blob, 'provenance tell %r leaked into the packet' % tell

    print('packet %s: %d items' % (a.out, len(items)))
    print('  v7 empty (v6 invented a reason): %d' % sum(1 for k in key if k['v7_empty']))
    print('  A is v6 in %d items, v7 in %d' % (sum(1 for k in key if k['A_source'] == 'v6'),
                                               sum(1 for k in key if k['A_source'] == 'v7')))
    print('  key (NOT in packet): %s' % a.key_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
