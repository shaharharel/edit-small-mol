#!/usr/bin/env python
"""Turn the chemist-panel items into self-contained review tasks for agent reviewers.

WHY A CONTEXT WINDOW AND NOT THE WHOLE PAPER. The judgement we need is whether the
extracted purpose is a rationale the AUTHORS state, which is decidable from the quote plus
the prose immediately around it -- that is where a stated reason lives. Handing a reviewer
101k characters of body text per item would mostly buy noise, and it would make a 150-item
panel impossible to run in one sitting. So each task carries the quote located inside the
real body text with +/- WINDOW characters either side, and the task states plainly that a
reason absent from the window is to be treated as absent.

WHY THE QUOTE IS LOCATED, NOT TRUSTED. The window is cut around the quote's ACTUAL offset
in body_text, found by the same normalisation the aggregate gate uses (header splices mean
the quote often is not a literal substring). If the quote cannot be located the task says
so, which is itself the answer to question 1 -- a reviewer should not have to guess.

BLINDING. Tasks carry no stratum, no extractor id and no match score. Those live in the
panel key file. Each reviewer gets the identical item set in the identical order.

Usage:
  python scripts/extraction/prep_lit_agent_review.py \
      --panel ~/Downloads/covalentformer_labelling_task/lit_chemist_panel \
      --packets ~/Downloads/covalentformer_labelling_task/lit_intent_100/packets \
      --out <scratch>/lit_agent_review --reviewers 3 --chunk 25
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

PRE_NFKC = {'¼': '=', '⁄': '/'}


def norm(s):
    s = s or ''
    for k, v in PRE_NFKC.items():
        s = s.replace(k, v)
    s = unicodedata.normalize('NFKC', s)
    s = re.sub(r'(?<=\d)e(?=\d)', '-', s)
    return s


def squash(s):
    """collapse to alnum, keeping a map back to original offsets"""
    out, idx = [], []
    for i, ch in enumerate(norm(s).lower()):
        if ch.isalnum():
            out.append(ch)
            idx.append(i)
    return ''.join(out), idx


def locate(quote, body):
    """-> (start, end) offsets in body, or None. Tolerates header splices."""
    bq, _ = squash(quote)
    bb, bidx = squash(body)
    if not bq or not bb:
        return None
    pos = bb.find(bq)
    if pos >= 0:
        return bidx[pos], bidx[min(pos + len(bq) - 1, len(bidx) - 1)]
    # spliced: anchor on the first and last 40 squashed chars and span between
    head, tail = bq[:40], bq[-40:]
    i = bb.find(head)
    if i < 0:
        return None
    j = bb.find(tail, i)
    if j < 0:
        return None
    return bidx[i], bidx[min(j + len(tail) - 1, len(bidx) - 1)]


TASK_HEADER = """You are reviewing records that an automated extractor pulled out of
medicinal-chemistry papers. Each record claims that a quoted sentence states a design
intent: a chemical change the authors made, and the reason they give for making it.

Your job is to judge each record against the paper text supplied with it. Decide ONLY from
that text. If the reason the record claims is not in the supplied text, it is absent --
do not supply it from your own knowledge of the chemistry, and do not credit a rationale
merely because it is chemically plausible. A plausible reason the paper never states is
precisely the failure this review exists to catch.

For each item answer four questions.

quote_real -- is the quote real text of this paper, and is it about the change the record
claims?
  yes         the quote is present and describes this change
  other_edit  the quote is present but concerns a DIFFERENT change
  not_found   the quote is not in the supplied text
  garbled     the quote is too corrupted to judge

purpose_genuine -- is the stated purpose a rationale the AUTHORS give?
  authors     the text says this
  overreach   the text implies something weaker; the record overstates it
  invented    the text says nothing like this
  na          the record claims no purpose

transformation_correct -- is the from -> to transformation read correctly off the text?
  correct     correct
  reversed    the direction is backwards
  wrong_chem  the chemistry is wrong or mis-assigned
  too_vague   too vague to be usable as a transformation

keep -- would you keep this record to train a model on medicinal-chemistry design intent?
  keep / drop

Return ONE json object, no prose, no markdown fence:
{"answers": {"<item_id>": {"quote_real": "...", "purpose_genuine": "...",
"transformation_correct": "...", "keep": "...", "note": "<= 25 words, optional"}, ...}}
Every item_id in this task must appear exactly once.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reviewers', type=int, default=3)
    ap.add_argument('--chunk', type=int, default=25)
    ap.add_argument('--window', type=int, default=1400)
    a = ap.parse_args()

    panel = Path(os.path.expanduser(a.panel))
    out = Path(os.path.expanduser(a.out))
    items = json.loads((panel / 'ITEMS.json').read_text())
    bodies = {}
    for f in Path(os.path.expanduser(a.packets)).glob('*.json'):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        bodies[f'doc_{d.get("doc_id")}'] = (d.get('body_text') or '') + \
            '\n\n[CAPTIONS]\n' + (d.get('caption_text') or '')

    out.mkdir(parents=True, exist_ok=True)
    (out / 'returned').mkdir(exist_ok=True)
    built, nloc = [], 0
    for it in items:
        body = bodies.get(it['doc'], '')
        q = it['record'].get('quote') or ''
        loc = locate(q, body) if body else None
        if loc:
            nloc += 1
            s = max(0, loc[0] - a.window)
            e = min(len(body), loc[1] + a.window)
            ctx = ('...' if s else '') + body[s:e] + ('...' if e < len(body) else '')
            found = 'located in the paper text'
        else:
            ctx = body[:2 * a.window] + ('...' if len(body) > 2 * a.window else '')
            found = ('NOT located in the paper text by exact or spliced match -- '
                     'the opening of the paper is shown instead')
        t = it['record'].get('transformation') or {}
        built.append({
            'item_id': it['item_id'],
            'paper': f"{it['doc']} | {it['paper_title'][:120]}",
            'quote_status': found,
            'record_quote': q,
            'record_purpose': it['record'].get('purpose'),
            'record_from': t.get('from'), 'record_to': t.get('to'),
            'record_position': t.get('position'),
            'record_flags': {k: it['record'].get(k) for k in
                             ('is_design_intent', 'reason_stated', 'matchable',
                              'intent_type', 'scope', 'pocket_related', 'confidence')},
            'paper_text_around_the_quote': ctx,
        })

    n = 0
    for r in range(a.reviewers):
        rv = f'agentchem{r + 1:02d}'
        for c in range(0, len(built), a.chunk):
            part = built[c:c + a.chunk]
            p = out / f'task__{rv}__{c // a.chunk:02d}.json'
            p.write_text(json.dumps({
                'reviewer': rv, 'instructions': TASK_HEADER, 'items': part}, indent=1))
            n += 1
    print(f'{len(items)} items, quote located in {nloc} ({nloc / len(items):.1%})')
    print(f'{n} task files in {out} ({a.reviewers} reviewers x '
          f'{(len(built) + a.chunk - 1) // a.chunk} chunks of <= {a.chunk})')
    for f in sorted(out.glob('task__*.json'))[:1]:
        d = json.loads(f.read_text())
        print(f'sample task {f.name}: {len(d["items"])} items, '
              f'{len(json.dumps(d)) // 1000}k chars')
    leak = [k for f in out.glob('task__*.json')
            for k in ('_stratum', 'only_e1', 'only_e2', 'lit_second')
            if k in f.read_text()]
    if leak:
        sys.exit(f'LEAK: tasks mention {sorted(set(leak))}')
    print('QA: no stratum or extractor id in any task file.')


if __name__ == '__main__':
    main()
