#!/usr/bin/env python3
"""Blind chemist panel over PocketPair-Potency-10k-b, stratified to test the one thing that changed.

    python build_t2_qa_panel.py \
        --task ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t2 \
        --out  ~/Downloads/covalentformer_labelling_task/t2_qa_panel \
        --per-stratum 30

WHAT THIS PANEL IS FOR, AND WHY THE SAMPLING IS THE EXPERIMENT
--------------------------------------------------------------
Between the two rounds one rule changed: T1 required a residue citation, T2 says "empty list if you
named none" and "do not cite a contact just to have cited one". The mechanical effect is already
measured and it cuts both ways:

                                            T1        T2
  edit touches the pocket, cited anyway    99.4%     77.6%
  edit touches NOTHING, cited anyway       24.8%     11.9%

The second line is the fix working -- forced citation halved. The first line is the cost, and it is
the larger population: the edit demonstrably sits on a contact row and the labeller now declines to
name it 22.4% of the time, against 0.6% before. Whether that is honesty or laziness is a chemistry
question, and no checker can answer it. Hence a panel.

So the sample is NOT random. It is four strata crossing "did the labeller cite a residue" with
"does the edit actually touch the pocket", because only the cross tells the two readings apart:

  A  cited     x  edit in contact      the ordinary case, the control
  B  no cite   x  edit IN contact      THE DECIDING CELL. 22.4% of T2. If reviewers find a pocket
                                       reason was available and unstated, the change over-corrected.
  C  no cite   x  edit NOT in contact  the abstention the change was FOR. Should score well.
  D  cited     x  edit NOT in contact  the forced citation that survives. Should score badly.

B against C is the whole result. A and D are there so a reviewer cannot infer the stratum from how
the questions land, and so the scale has an anchor at each end.

BLINDING
--------
Reviewers see the input, the pocket table, the edit, and the sentence. They do not see the stratum,
the potency gain, or whether `cited_residues` was empty by choice -- an empty list is simply absent
from the item, exactly as it would be if the labeller had nothing to say. The key mapping item ->
stratum is written OUTSIDE the handed-out directory, because a panel folder that contains its own
answer key is not a blind panel.

WHAT IS ASKED
-------------
Four questions, each answerable from the evidence in front of the reviewer:

  reason_sound        is the stated design reason chemically sensible for this edit?
  pocket_reason_available
                      IGNORING what the sentence says: does this pocket table support a specific
                      contact-level reason for this edit?  <- the B-vs-C discriminator
  citation_correct    if the sentence names residues, do those residues own the effect claimed?
                      (`n/a` when it names none)
  would_make          would you have made this analogue from this input?

`pocket_reason_available` is deliberately asked about the EVIDENCE rather than about the sentence,
and asked before the reviewer judges the sentence, so that a fluent sentence cannot talk them into
believing a contact story the table does not support. That failure mode is on record in this
project: an earlier cohort round scored would_make at 0.61 while explanation-sound came in at 0.08.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re

RES = re.compile(r'[A-Z]{3}\d+')


def residues(faces):
    m = RES.match(faces or '')
    return m.group(0) if m else None


def load_packets(task):
    """task_id -> the evidence a reviewer needs, plus the two facts that define the strata."""
    out = {}
    for p in glob.glob(os.path.join(task, 'packets', '*.json')):
        pk = json.load(open(p))
        pocket = [c for c in pk.get('pocket_contacts', [])]
        pocket_res = {residues(c.get('faces')) for c in pocket} - {None}
        for t in pk.get('tasks', []):
            soc = t.get('site_of_change') or {}
            if not isinstance(soc, dict):
                continue
            site_res = {residues(a.get('faces')) for a in (soc.get('atoms') or [])} - {None}
            out[t['task_id']] = {
                'packet_id': pk.get('packet_id'),
                'input_smiles': pk.get('input_smiles'),
                'target_name': pk.get('target_name'),
                'target_chembl_id': pk.get('target_chembl_id'),
                'pose_source': pk.get('pose_source'),
                'pocket_contacts': pocket,
                'analogue_smiles': t.get('analogue_smiles'),
                'site_of_change': soc,
                'n_edit_sites': t.get('n_edit_sites'),
                '_site_res': site_res,
                '_pocket_res': pocket_res,
                '_in_contact': bool(soc.get('edit_site_in_contact')),
            }
    return out


def load_labels(task):
    for p in sorted(glob.glob(os.path.join(task, 'submissions', '*.json'))):
        if 'example' in os.path.basename(p).lower():
            continue
        try:
            recs = json.load(open(p))
        except Exception:
            continue
        for r in (recs if isinstance(recs, list) else [recs]):
            if r.get('task_id'):
                yield os.path.basename(p), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-stratum', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    P = load_packets(a.task)
    if not P:
        raise SystemExit('no packets with site_of_change under %s' % a.task)

    # One label per task_id. 1,501 task_ids carry two independent passes; taking both would put the
    # same chemistry in front of a reviewer twice and let one item's judgement leak into the other.
    # The first pass by filename is taken so the choice does not depend on dict ordering.
    seen, strata = set(), collections.defaultdict(list)
    for fname, r in load_labels(a.task):
        tid = r['task_id']
        if tid in seen or tid not in P:
            continue
        seen.add(tid)
        pk = P[tid]
        cited = bool(r.get('cited_residues'))
        k = ('A' if cited else 'B') if pk['_in_contact'] else ('D' if cited else 'C')
        strata[k].append((fname, r))

    print('population by stratum (one label per task):')
    for k in 'ABCD':
        print('  %s  %6d' % (k, len(strata[k])))

    rng = random.Random(a.seed)
    items, key = [], []
    for k in 'ABCD':
        pool = sorted(strata[k], key=lambda fr: fr[1]['task_id'])
        pick = pool if len(pool) <= a.per_stratum else rng.sample(pool, a.per_stratum)
        for fname, r in pick:
            pk = P[r['task_id']]
            # item_id is a hash, not an index: a sequential id would leak the stratum order.
            iid = hashlib.sha256(('%s|%d' % (r['task_id'], a.seed)).encode()).hexdigest()[:12]
            items.append({
                'item_id': iid,
                'target_name': pk['target_name'],
                'target_chembl_id': pk['target_chembl_id'],
                'pose_source': pk['pose_source'],
                'input_smiles': pk['input_smiles'],
                'analogue_smiles': pk['analogue_smiles'],
                'n_edit_sites': pk['n_edit_sites'],
                'site_of_change': {kk: vv for kk, vv in pk['site_of_change'].items()
                                   if kk != 'edit_site_in_contact'},
                'pocket_contacts': pk['pocket_contacts'],
                'label_under_review': {
                    'reasoning': r.get('reasoning'),
                    # Absent, not empty: an empty list would announce "this one abstained".
                    **({'cited_residues': r['cited_residues']} if r.get('cited_residues') else {}),
                },
            })
            key.append({'item_id': iid, 'stratum': k, 'task_id': r['task_id'],
                        'source_file': fname,
                        'labeller_cited': bool(r.get('cited_residues')),
                        'edit_site_in_contact': pk['_in_contact'],
                        'labeller_confidence': r.get('confidence'),
                        'cited_at_edit_site': sorted(
                            {c['residue'] for c in (r.get('cited_residues') or [])}
                            & pk['_site_res']),
                        'cited_elsewhere_in_pocket': sorted(
                            ({c['residue'] for c in (r.get('cited_residues') or [])}
                             & pk['_pocket_res']) - pk['_site_res'])})

    rng.shuffle(items)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'panel_items.json'), 'w') as fh:
        json.dump(items, fh, indent=1)
    with open(os.path.join(a.out, 'REVIEW.md'), 'w') as fh:
        fh.write(REVIEW)
    with open(os.path.join(a.out, 'EXAMPLE_review.json'), 'w') as fh:
        json.dump([{'item_id': items[0]['item_id'], 'reason_sound': 'yes',
                    'pocket_reason_available': 'yes_specific', 'citation_correct': 'yes',
                    'would_make': 'yes', 'note': ''}], fh, indent=1)

    # The key lives OUTSIDE --out. A blind panel that ships its own answers is not blind.
    kp = os.path.abspath(os.path.join(a.out, os.pardir,
                                      os.path.basename(a.out.rstrip('/')) + '_KEY_DO_NOT_SEND.json'))
    with open(kp, 'w') as fh:
        json.dump(key, fh, indent=1)
    print('\nwrote %d items to %s' % (len(items), a.out))
    print('key (%d rows) -> %s' % (len(key), kp))
    print('\nthe decisive contrast is stratum B against stratum C on pocket_reason_available:')
    print('  B = labeller stayed silent where the edit DOES touch the pocket')
    print('  C = labeller stayed silent where it does not')
    print('  if B scores as high as C, the abstentions are honest; if B scores much higher,')
    print('  the "do not cite a contact just to have cited one" wording over-corrected.')
    return 0


REVIEW = """# Reviewer brief — are these design reasons any good?

You are shown one hit-to-lead step at a time: an INPUT molecule, the measured contacts it makes in
its target's binding site, an ANALOGUE of it, and a sentence someone wrote explaining why a
medicinal chemist would have made that analogue. Judge the sentence.

You are not checking spelling, format or word count — those are already machine-checked. You are
the only reader who can say whether the chemistry is sound.

## What you are given per item

| field | meaning |
|---|---|
| `input_smiles` | the starting compound |
| `analogue_smiles` | what was made from it |
| `pocket_contacts` | one row per heavy atom of the INPUT: nearest protein atom, distance, contact type |
| `site_of_change` | which input atoms the edit touches, and the contact row each sits on |
| `label_under_review.reasoning` | the sentence to judge |
| `label_under_review.cited_residues` | the residues it names — **may be absent** |

The pocket comes from a co-folded model for most targets, so read distances as approximate. Rows
below ~3 Å between atoms that should not be that close are usually the model straining, not the
molecule.

## The four questions

**1. `reason_sound`** — `yes` / `partly` / `no`
Is the stated reason a chemically sensible motivation for this specific edit? A sound reason can be
wrong about the outcome; it may not be wrong about the chemistry.

**2. `pocket_reason_available`** — `yes_specific` / `yes_vague` / `no`
**Ignore the sentence entirely and read the evidence.** Does `site_of_change` plus `pocket_contacts`
support a specific, contact-level reason for this edit — a named residue whose interaction with the
changed atoms would plausibly drive it? `yes_vague` means the edit is in the site but no particular
contact owns it. `no` means the pocket has nothing to say here.

Answer this one **before** reading the sentence closely. A well-written sentence can talk you into
believing a contact story the table does not actually support, and separating these two judgements
is the main thing this panel is for.

**3. `citation_correct`** — `yes` / `no` / `n_a`
If the sentence names residues, do those residues actually own the effect it claims? `n_a` if it
names none.

**4. `would_make`** — `yes` / `maybe` / `no`
Would you have made this analogue from this input?

Optional `note`: one line, and please add one whenever you answer `no` to anything.

## Submitting

One JSON array, one object per item, shape as in `EXAMPLE_review.json`. Every `item_id` from
`panel_items.json`, nothing else. A sentence that names no residues is not thereby wrong — some
edits have no pocket explanation, and saying nothing is sometimes the correct answer. Deciding when
it is correct is exactly what we are asking you.
"""


if __name__ == '__main__':
    raise SystemExit(main())
