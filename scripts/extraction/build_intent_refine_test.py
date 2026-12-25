#!/usr/bin/env python
"""Test whether a usable design intent can be recovered from the quotes we already have.

THE DEFECT THIS ADDRESSES. `BRIEF.md:46` specifies the purpose field as:

    "purpose": "what they were trying to achieve, in their words"

"in their words" is the bug. It directs the extractor to lift the authors' phrasing, so the
field comes back as a clipped fragment of a sentence -- "its potency", "limited activity",
"bulky or polar substituents", "Even better activity" -- rather than a statement of design
intent. Measured on the corpus: purposes are a median 3.8x shorter than their own quotes, and
**58.1% (4,041/6,961) contain no intent verb at all**, i.e. they are bare noun phrases.
Nothing can learn molecular design reasoning from that.

`BRIEF.md:117` compounds it by defining an intent as a single sentence carrying "either a
stated purpose or a stated change", so a design story that runs hypothesis -> change -> result
across a paragraph is never assembled, and records legitimately carry an empty purpose. That
is why 3,557 pairs with a real quote and a real potency delta contribute no triplet.

THE QUESTION. Was the reasoning never extracted, or extracted into `quote` and then discarded
by the field spec? The S2-pocket case says the latter:

    purpose (24 chars):   "study depth of S2 pocket"
    quote  (7,996 chars): "In order to study the depth of the S2 pocket in falcipain-2
                           and falcipain-3, compounds with different linear aliphatic
                           substituents were synthesized and evaluated... Our results
                           indicated that the S2 pocket of both enzymes accommodates well
                           linear groups with up to..."

If that generalises, better intents are recoverable from the existing 98 papers without
re-extraction, and the brief change is a schema change rather than a new crawl.

THE DESIGN. Two fields, which is the split the user asked for: `reason_verbatim` keeps the
authors' own stated reason, and `refined_intent` is the chemist's interpretation of it -- one
sentence, 15-40 words, naming the change, the property or interaction it targets, and the
hypothesis. Separating them keeps the audit trail (we can always check the refined sentence
against the verbatim one) while giving the model something it can actually learn from.

WHY NULL MUST STAY ATTRACTIVE. A refiner that cannot say "there is no design intent here"
will dress every potency observation up as a hypothesis and report 100% success, which would
both destroy the measurement and poison the corpus with invented reasoning. So null is stated
as correct and valuable, and the measured null rate is itself the headline result: it tells us
what fraction of the corpus carries real design reasoning rather than SAR bookkeeping.

Usage:
  python scripts/extraction/build_intent_refine_test.py \
      --subs ~/Downloads/covalentformer_labelling_task/lit_intent_100 \
      --out <scratch>/refine --n 48 --chunk 8
"""
import argparse
import collections
import glob
import json
import os
import random
from pathlib import Path

INSTR = """Each item is a passage from a medicinal-chemistry paper plus what an automated
extractor recorded about it. The extractor was told to give the purpose "in their words", and
the result is usually a clipped fragment -- "its potency", "limited activity", "bulky or polar
substituents" -- which is useless for training a model to reason about molecular design.

Your job, for each item, is to write the design intent properly, in TWO fields:

  reason_verbatim   the authors' own stated reason, quoted or closely paraphrased from the
                    passage. If the passage states no reason, write null. Never invent one.

  refined_intent    ONE sentence, 15-40 words, stating the design intent as a medicinal
                    chemist would brief it: what was changed, what property or interaction
                    the change was meant to affect, and the hypothesis behind it. Ground
                    every element in the passage. Write it so a chemist who had never read
                    the paper could act on it. If the passage genuinely contains no design
                    intent -- a bare potency observation, a programme goal with no change, a
                    screening report -- write null rather than dressing it up.

Also give has_design_intent: true only when refined_intent is non-null.

A null is a correct and valuable answer. We are measuring how much real design reasoning this
corpus contains. Inflating it with plausible-sounding sentences would destroy the measurement
and poison the training data with reasoning the authors never gave.

Return ONE json object, no prose, no code fence:
{"refined": {"<item_id>": {"reason_verbatim": "<text or null>", "refined_intent": "<one
sentence or null>", "has_design_intent": true, "note": "<=15 words"}, ...}}
Every item_id in this task must appear exactly once."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--chunk', type=int, default=8)
    ap.add_argument('--max-passage', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=3)
    a = ap.parse_args()

    subs = Path(os.path.expanduser(a.subs))
    recs = []
    for f in sorted(glob.glob(str(subs / 'submissions' / '*.json'))):
        doc = os.path.basename(f)[:-5].split('__')[1]
        for r in (json.loads(Path(f).read_text()).get('records') or []):
            # only records that could become a triplet: two compounds and a quote
            if len(r.get('compounds_named') or []) >= 2 and (r.get('quote') or '').strip():
                recs.append((doc, r))
    print(f'{len(recs):,} records name >=2 compounds and carry a quote')

    rnd = random.Random(a.seed)
    rnd.shuffle(recs)
    per, sel = collections.Counter(), []
    for doc, r in recs:
        if per[doc] >= 2:
            continue
        per[doc] += 1
        sel.append((doc, r))
        if len(sel) >= a.n:
            break

    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'returned').mkdir(exist_ok=True)

    items, old = [], {}
    for i, (doc, r) in enumerate(sel):
        t = r.get('transformation') or {}
        iid = f'rf{i:03d}'
        old[iid] = {'doc': doc, 'old_purpose': r.get('purpose'),
                    'quote_len': len(r.get('quote') or ''),
                    'pocket_related': bool(r.get('pocket_related'))}
        items.append({
            'item_id': iid,
            'paper': f'doc_{doc}',
            'passage': (r.get('quote') or '')[:a.max_passage],
            'extractor_recorded_purpose': r.get('purpose'),
            'extractor_recorded_change': f"{t.get('from')} -> {t.get('to')}",
            'compounds_named': r.get('compounds_named') or [],
            'pocket_related': r.get('pocket_related'),
            'residues_quoted': r.get('residues_verbatim') or [],
        })

    # what the old field held, kept out of the scoring tasks
    (out.parent / f'{out.name}__OLD.json').write_text(json.dumps(old, indent=1))
    n = 0
    for k in range(0, len(items), a.chunk):
        (out / f'rf__{k // a.chunk:02d}.json').write_text(json.dumps(
            {'instructions': INSTR, 'items': items[k:k + a.chunk]}, indent=1))
        n += 1
    nulls = sum(1 for v in old.values() if not (v['old_purpose'] or '').strip())
    print(f'{len(items)} items sampled across {len(per)} papers, {n} task files in {out}')
    print(f'  of the sample, {nulls} already have an EMPTY purpose '
          f'({nulls/len(items):.0%}) -- those contribute no triplet today')
    print('PREREGISTERED READING: if refined_intent is non-null and chemist-usable on '
          '>=50% of items, the reasoning is recoverable from the existing quotes and the fix '
          'is a schema change, not a re-extraction. If <=20%, the design stories are not in '
          'the quotes we captured and the extraction itself must change.')


if __name__ == '__main__':
    main()
