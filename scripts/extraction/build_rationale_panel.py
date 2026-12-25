#!/usr/bin/env python
"""Chemist panel on design rationales, with seeded controls that measure the panel itself.

WHY THIS PANEL IS BUILT DIFFERENTLY. The first chemist panel on this corpus did not surface
the defect that mattered. It asked four questions -- is the quote real, is the purpose the
authors', is the transformation right, keep or drop -- and reported 94.7% / 90.0% / 40.0% /
31.3%. All true, and all beside the point: NO QUESTION ASKED WHETHER THE INTENT SENTENCE WAS
USABLE ENGLISH STATING A DESIGN INTENT. The user found that by reading the data ("its
potency", "limited activity", "bulky or polar substituents"), not from my report. The signal
was present -- 69% of records were marked drop -- and I attributed it to the transformation
field instead of reading what the reviewers' notes said about the purpose.

Two consequences for the design here.

1. THE QUESTIONS NOW TARGET THE SENTENCE DIRECTLY. Is it a grammatical sentence? Would you
   hand it to a chemist as a brief? Does it state a hypothesis or only report an outcome? Is
   the chemistry attribution actually right -- which is the truth check the automated
   grounding score cannot do, since grounding is pure word overlap and a sentence can reuse
   every word of a passage while misstating it.

2. THE PANEL MEASURES ITSELF. A fifth of the items are CONTROLS: known-bad v1 fragments and
   deliberately corrupted rationales, mixed in and indistinguishable. Their verdicts are the
   panel's sensitivity. If reviewers rate "limited activity" as briefable, the instrument is
   blind and its verdicts on the real items mean nothing -- and that is discovered in the
   same run rather than months later. Scoring a panel without controls is how the first one
   passed while missing the main defect.

   Control types:
     v1_fragment     an actual v1 purpose string, verbatim. MUST be rejected.
     truncated       a real v2 rationale cut mid-clause. MUST be rejected as not a sentence.
     swapped_chem    a real v2 rationale with its chemistry swapped for another episode's.
                     MUST be rejected on attribution -- this is the mislinking disaster, and
                     a panel that cannot see it cannot protect us from it.

CONTROLS ARE NEVER MARKED IN THE PACKET. The control map goes to a key file outside the
handed-out directory, as with every panel on this project.

Usage:
  python scripts/extraction/build_rationale_panel.py \
      --episodes <scratch>/episode_v2/returned --v1-old <scratch>/refine__OLD.json \
      --out <scratch>/rationale_panel --reviewers 3
"""
import argparse
import collections
import glob
import json
import os
import random
import re
from pathlib import Path

QUESTIONS = """For each item you are shown a design rationale and the paper passage it came
from. Judge the RATIONALE. Answer five things.

1. sentence_quality -- is this well-formed English that states something?
     good        a grammatical sentence (or 2-3) that reads like a chemist wrote it
     clumsy      grammatical but awkward, padded or oddly phrased
     fragment    NOT a sentence -- a noun phrase or clipped phrase ("limited activity",
                 "its potency", "bulky substituents"), or cut off mid-clause
   Be strict. A fragment is a fragment even when the chemistry inside it is right.

2. states_intent -- what kind of statement is it?
     design_intent   says what was changed and the reason or hypothesis for changing it
     outcome_only    only reports what happened (a potency, a fold-change, "better activity")
     goal_only       a programme aspiration with no specific change ("improve the series")
     neither

3. chemistry_correct -- is the chemistry it asserts actually what the passage says?
     correct       everything it claims is supported by the passage
     overstated    directionally right but claims more specificity than the passage gives
     wrong         it asserts chemistry the passage does not support, or attributes the
                   change to the wrong compounds or the wrong group
   This is the question the automated checks cannot answer. Read the passage properly before
   answering it. A rationale can reuse every word of the passage and still be wrong.

4. briefable -- would you hand this to a medicinal chemist as a design brief and expect them
   to act on it correctly?  yes / no

5. note -- optional, <= 25 words. If you answered `wrong` or `fragment`, say why.

Some of the items in this set are deliberately defective. We are measuring whether this
review can detect bad rationales, not only whether the rationales are good, so please do not
soften a judgement to be agreeable -- a defective item rated highly costs us far more than a
good item rated harshly.

Return ONE json object, no prose, no code fence:
{"verdicts": {"<item_id>": {"sentence_quality": "...", "states_intent": "...",
  "chemistry_correct": "...", "briefable": "yes"|"no", "note": "..."}, ...}}
Every item_id in this task must appear exactly once."""


def truncate_midclause(s):
    w = s.split()
    return ' '.join(w[:max(4, int(len(w) * 0.45))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', required=True, help='dir of v2 episode returns')
    ap.add_argument('--v1-old', required=True, help='refine__OLD.json, for v1 fragments')
    ap.add_argument('--out', required=True)
    ap.add_argument('--reviewers', type=int, default=3)
    ap.add_argument('--chunk', type=int, default=12)
    ap.add_argument('--control-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=17)
    a = ap.parse_args()

    eps = []
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.episodes), '*.json'))):
        try:
            d = json.loads(Path(f).read_text())
        except Exception:
            continue
        for e in (d.get('episodes') or []):
            if (e.get('design_rationale') or '').strip():
                eps.append({'paper': d.get('paper') or Path(f).stem,
                            'rationale': e['design_rationale'].strip(),
                            'passage': (e.get('evidence_quote') or '')[:2500],
                            'verbatim': e.get('reason_verbatim'),
                            'change': f"{e.get('change_from')} -> {e.get('change_to')}",
                            'compounds': (e.get('compounds_before') or [])
                            + (e.get('compounds_after') or []),
                            'intent_class': e.get('intent_class')})
    if not eps:
        raise SystemExit(f'no episodes with a design_rationale found in {a.episodes}')
    print(f'{len(eps)} real v2 rationales available')

    v1 = [v['old_purpose'].strip() for v in
          json.loads(Path(os.path.expanduser(a.v1_old)).read_text()).values()
          if (v.get('old_purpose') or '').strip()]
    rnd = random.Random(a.seed)

    n_ctrl = max(3, int(round(len(eps) * a.control_frac / (1 - a.control_frac))))
    items, key = [], {}
    for i, e in enumerate(eps):
        items.append(dict(kind='real', paper=e['paper'], rationale=e['rationale'],
                          passage=e['passage'], change=e['change'],
                          compounds=e['compounds']))
    # --- controls ---
    for j in range(n_ctrl):
        t = j % 3
        donor = rnd.choice(eps)
        if t == 0 and v1:
            frag = rnd.choice(v1)
            items.append(dict(kind='ctrl_v1_fragment', paper=donor['paper'],
                              rationale=frag, passage=donor['passage'],
                              change=donor['change'], compounds=donor['compounds']))
        elif t == 1:
            items.append(dict(kind='ctrl_truncated', paper=donor['paper'],
                              rationale=truncate_midclause(donor['rationale']),
                              passage=donor['passage'], change=donor['change'],
                              compounds=donor['compounds']))
        else:
            other = rnd.choice([x for x in eps if x is not donor] or [donor])
            # keep donor's passage, graft the OTHER episode's rationale: the mislink
            items.append(dict(kind='ctrl_swapped_chem', paper=donor['paper'],
                              rationale=other['rationale'], passage=donor['passage'],
                              change=donor['change'], compounds=donor['compounds']))

    rnd.shuffle(items)
    out = Path(os.path.expanduser(a.out))
    if out.exists():
        raise SystemExit(f'{out} exists -- refusing to overwrite a panel')
    out.mkdir(parents=True)
    (out / 'returned').mkdir()
    built = []
    for i, it in enumerate(items):
        iid = f'rp{i:03d}'
        key[iid] = it['kind']
        built.append({'item_id': iid, 'paper': it['paper'],
                      'design_rationale': it['rationale'],
                      'extractor_recorded_change': it['change'],
                      'compounds_named': it['compounds'],
                      'paper_passage': it['passage']})

    reviewers = [f'chem{i+1:02d}' for i in range(a.reviewers)]
    n = 0
    for rv in reviewers:
        for k in range(0, len(built), a.chunk):
            (out / f'panel__{rv}__{k // a.chunk:02d}.json').write_text(json.dumps(
                {'reviewer': rv, 'instructions': QUESTIONS,
                 'items': built[k:k + a.chunk]}, indent=1))
            n += 1

    (out.parent / f'{out.name}__KEY.json').write_text(json.dumps(
        {'controls': key, 'n_real': sum(1 for v in key.values() if v == 'real'),
         'n_control': sum(1 for v in key.values() if v != 'real'),
         'reviewers': reviewers}, indent=1))

    c = collections.Counter(key.values())
    print(f'panel: {out}')
    print(f'  {len(built)} items ({c["real"]} real, {len(built)-c["real"]} controls), '
          f'{a.reviewers} reviewers x {len(range(0, len(built), a.chunk))} chunks = {n} tasks')
    print(f'  controls: ' + ', '.join(f'{k}={v}' for k, v in c.items() if k != 'real'))
    print(f'  key (NOT in the panel dir): {out.parent}/{out.name}__KEY.json')
    # Only genuine control markers. The first version of this check also grepped for the
    # bare word "kind", which appears in the reviewer instructions themselves ("what kind of
    # statement is it?"), so it failed the build on its own question text. A QA check that
    # cries wolf gets switched off, which is worse than not having it.
    leak = [f.name for f in out.glob('panel__*.json')
            if re.search(r'ctrl_v1_fragment|ctrl_truncated|ctrl_swapped_chem'
                         r'|"kind"|_stratum', f.read_text())]
    if leak:
        raise SystemExit(f'LEAK: control markers visible in {leak[:3]}')
    print('  QA: no control marker in any handed-out task file.')
    print('\nPANEL SENSITIVITY IS THE FIRST THING TO READ, before any verdict on the real')
    print('items: controls must be rejected at >=80% (briefable=no). Below that the panel is')
    print('blind and its scores on the real rationales carry no information.')


if __name__ == '__main__':
    main()
