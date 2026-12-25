#!/usr/bin/env python
"""Test whether the records that failed review are UNDER-EXTRACTED or genuinely unusable.

THE QUESTION THIS SETTLES. Reviewer verdicts put the whole bottleneck in one field: records
whose `transformation.from` is null are kept 4.7% of the time and have transformation_ok
0.0%, against 51.2% / 70.9% when `from` is present. Two very different explanations fit
that, and they imply opposite decisions:

  UNDER-EXTRACTION  the paper does name a concrete parent group, and the extractor settled
                    for a class ("various linkers"). Fixable by changing the brief. Running
                    1,000 papers now would bake in a loss we know how to avoid.
  GENUINELY VAGUE   the sentence really is a series- or programme-level statement with no
                    single parent. Nothing to fix; the right move is to filter and ship.

So this builds a REPAIR task over exactly the failing records: same quote, same surrounding
paper text, and an explicit instruction to either supply a concrete from->to grounded in the
supplied text, or declare the record unrepairable. The repair rate is the measurement. A high
rate means iterate on the brief; a low rate means the extractor is already at its ceiling and
the filter is the answer.

WHY THE REPAIRER IS TOLD IT MAY REFUSE, PROMINENTLY. A repair pass that cannot say "no"
measures nothing -- it will invent a parent group for every item and report 100% success.
The refusal option is therefore stated as the expected answer for class-level sentences, and
the task asks for the verbatim span that names the parent, so a claimed repair can be checked
against the text mechanically rather than taken on trust.

SECOND TARGET: the outcome-as-purpose confusion. Records flagged `reason_stated: true` carry
15.4% fabrication against 3.1% for the rest, and reviewers named the mechanism -- the paper
reports that a change WORKED, and the extractor writes that down as the reason it was MADE.
So each repair item also re-asks that question with the distinction spelled out.

Usage:
  python scripts/extraction/build_lit_repair_pass.py \
      --panel ~/Downloads/covalentformer_labelling_task/lit_chemist_panel \
      --reviews <scratch>/lit_agent_review/returned \
      --tasks <scratch>/lit_agent_review \
      --out <scratch>/lit_repair --chunk 16
"""
import argparse
import collections
import glob
import json
import os
from pathlib import Path

INSTR = """You are re-examining records that an automated extractor pulled from
medicinal-chemistry papers. Each record is supposed to encode one chemical edit: a `from`
group that was replaced and a `to` group that replaced it. In every record below that field
came out incomplete or wrong.

For each item, decide which of these is true OF THE SUPPLIED PAPER TEXT.

A. The text DOES name a concrete parent group and a concrete replacement, and the record
   missed it or garbled it. Then supply them, plus the verbatim span that names the parent.

B. The text names a concrete edit only for SPECIFIC NAMED COMPOUNDS, and the record stated
   it at series level. Then supply the edit together with those compound labels.

C. The text genuinely states no single parent -- it is a series, programme or screening
   statement ("various substituents were explored", "the nature of the linker mattered"), or
   a binding-mode or QSAR observation rather than an edit. Then mark it unrepairable.

**C is the expected answer for a large share of these items and is a correct, valuable
answer.** Do not manufacture a parent group to avoid it. If the parent is only implied, or
you would have to supply it from your own chemistry knowledge, that is C. A repair you
cannot point at in the text is worse to us than an honest refusal, because we will train on
it.

Also re-answer, for each item, whether the paper gives a REASON the change was made, keeping
this distinction strictly:

  design_reason   the authors say WHY they made the change -- a hypothesis, a target
                  interaction, a property they were trying to fix.
  outcome_only    the authors report WHAT HAPPENED -- a potency, selectivity or PK result.
                  An achieved result is NOT a reason, even when it reads like one.
                  "Replacing X with Y improved potency 10-fold" is outcome_only.
  none            no reason and no outcome stated.

Return ONE json object, no prose, no fence:
{"repairs": {"<item_id>": {"verdict": "A"|"B"|"C",
  "from": "<concrete parent group, or null>",
  "to": "<concrete replacement group, or null>",
  "evidence_span": "<verbatim text naming the parent, or null>",
  "compounds": ["<labels, for verdict B>"],
  "reason_kind": "design_reason"|"outcome_only"|"none",
  "note": "<= 20 words"}, ...}}
Every item_id in this task must appear exactly once.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--reviews', required=True)
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunk', type=int, default=16)
    a = ap.parse_args()

    panel = Path(os.path.expanduser(a.panel))
    items = {i['item_id']: i for i in json.loads((panel / 'ITEMS.json').read_text())}

    # the reviewers' majority verdicts pick the failing set
    ans = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(os.path.expanduser(a.reviews), '*.json')):
        d = json.loads(Path(f).read_text())
        rv = d.get('reviewer') or os.path.basename(f).split('__')[0]
        for k, v in (d.get('answers') or {}).items():
            ans[k][rv] = v

    def maj(i, q):
        c = collections.Counter(ans[i][r].get(q) for r in ans[i])
        t, n = c.most_common(1)[0]
        return t if n > 1 else None

    # reuse the context windows already cut for the review tasks -- same text, no re-cutting
    ctx = {}
    for f in glob.glob(os.path.join(os.path.expanduser(a.tasks), 'task__agentchem01__*.json')):
        for it in json.loads(Path(f).read_text())['items']:
            ctx[it['item_id']] = it

    failing = []
    for i in items:
        if len(ans.get(i, {})) < 2:
            continue
        t = items[i]['record'].get('transformation') or {}
        bad_t = maj(i, 'transformation_correct') != 'correct'
        if bad_t and i in ctx:
            failing.append(i)
    print(f'{len(failing)} failing records selected '
          f'(transformation not "correct" by majority)')

    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'returned').mkdir(exist_ok=True)
    built = []
    for i in failing:
        c = ctx[i]
        built.append({
            'item_id': i,
            'paper': c['paper'],
            'record_quote': c['record_quote'],
            'record_purpose': c['record_purpose'],
            'record_from_as_extracted': c['record_from'],
            'record_to_as_extracted': c['record_to'],
            'record_position': c['record_position'],
            'paper_text_around_the_quote': c['paper_text_around_the_quote'],
        })
    n = 0
    for k in range(0, len(built), a.chunk):
        p = out / f'repair__{k // a.chunk:02d}.json'
        p.write_text(json.dumps(
            {'instructions': INSTR, 'items': built[k:k + a.chunk]}, indent=1))
        n += 1
    print(f'{n} repair task files in {out}')
    # the baseline the repair must beat, stated now so it cannot be chosen afterwards
    base = [i for i in failing]
    print(f'baseline on these {len(base)} records: transformation_ok 0 by construction, '
          f'keep {sum(1 for i in base if maj(i, "keep") == "keep")}/{len(base)}')
    print('PREREGISTERED READING: verdict C >= 70% means the extractor is at its ceiling on '
          'these and the filter is the answer; A+B >= 40% means the brief is leaving '
          'recoverable edits on the table and is worth another iteration.')


if __name__ == '__main__':
    main()
