#!/usr/bin/env python
"""Can a pocket statement be linked to the compounds it is about? The programme's bottleneck.

THE FINDING THIS TESTS. Pocket-related records name compounds only 38.2% of the time against
54.6% for everything else, and carry two or more compounds only 19.5% against 36.8%. Across 98
papers that leaves 193 pocket records with two compounds and just 45 that also name a residue
-- the entire pocket-grounded harvest, and the reason only 1.2% of resolved pairs are
pocket-related while 10.7% of records are.

The cause looks structural rather than careless. A paper argues about the pocket in its
structure or docking section ("the 4-fluorophenyl fills the hydrophobic cleft lined by
Leu123") where it has no reason to cite compound numbers, and cites compound numbers in the
SAR discussion where it has no reason to mention the pocket. Each sentence is extracted
correctly and neither is joinable on its own.

If that is right, the compounds are usually recoverable from the surrounding text, and the fix
is a brief change: a pocket record must carry the compounds its paragraph is discussing. If it
is wrong -- if the paper really never says which molecule the pocket claim is about -- then the
pocket harvest is capped by how papers are written and no brief will move it.

WHY A WIDE WINDOW. The compound labels sit further from the pocket sentence than a rationale
does, often a paragraph or two away or in the table the passage refers to, so this pass gets
4x the context the review pass used. If a label cannot be found in 11k characters around the
sentence it is unlikely to be found at all.

THE REFUSAL MUST STAY ATTRACTIVE. A linker that cannot answer "the text does not say" will
attach the nearest compound number to every pocket sentence and report total success, which
would be the worst possible outcome: confidently mislabelled pocket data is exactly what
[[pocket_ablation_negative_at_cohort_scale]] warns about. So the task demands a verbatim span
tying the label to the pocket claim, and says plainly that a guess is worse than a refusal.

Usage:
  python scripts/extraction/build_pocket_link_pass.py \
      --subs ~/Downloads/covalentformer_labelling_task/lit_intent_100 \
      --out <scratch>/lit_pocket_link --window 5500 --chunk 12 --max-items 60
"""
import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_lit_chemist_panel import load, match_records          # noqa: E402
from prep_lit_agent_review import locate                          # noqa: E402

INSTR = """Each item below is a sentence from a medicinal-chemistry paper in which the authors
explain something about how a ligand sits in its target's binding site -- a pocket, a cleft, a
named residue, a hydrogen bond. The sentence was extracted correctly, but it does not say WHICH
compounds it is talking about, so we cannot attach it to any molecule.

Your job: from the surrounding paper text, determine which specific compounds the pocket claim
is about, using the paper's OWN compound labels (e.g. "12", "5a", "(R)-23", "compound 7").

Answer one of:

  LINKED      the text makes clear which compounds the claim concerns. Give those labels and
              the verbatim span that ties them to the claim.
  SERIES      the claim is about a whole named series or scaffold, not identifiable compounds.
  UNLINKED    the text does not say which compounds this is about.

**UNLINKED and SERIES are correct, expected answers.** Do not attach the nearest compound
number you can see. We will build pocket-conditioned training data from your LINKED answers,
so a label you guessed is far more damaging to us than one you declined to give. The test is
simple: if you cannot quote text that connects the label to the pocket claim, it is not LINKED.

Also say whether the claim is grounded on structure the authors HAVE (a crystal structure,
a cocrystal, an NMR structure) or on a MODEL (docking, homology, pharmacophore,
speculation) -- field `basis`: "experimental_structure" | "model" | "unclear".

Return ONE json object, no prose, no fence:
{"links": {"<item_id>": {"verdict": "LINKED"|"SERIES"|"UNLINKED",
  "compounds": ["<labels>"], "evidence_span": "<verbatim text, or null>",
  "basis": "experimental_structure"|"model"|"unclear",
  "note": "<= 20 words"}, ...}}
Every item_id in this task must appear exactly once.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--window', type=int, default=5500)
    ap.add_argument('--chunk', type=int, default=12)
    ap.add_argument('--max-items', type=int, default=60)
    ap.add_argument('--seed', type=int, default=5)
    a = ap.parse_args()

    subs = Path(os.path.expanduser(a.subs))
    papers = load(str(subs))
    bodies = {}
    for f in (subs / 'packets').glob('*.json'):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        bodies[f'doc_{d.get("doc_id")}'] = ((d.get('body_text') or '')
                                            + '\n\n[CAPTIONS]\n'
                                            + (d.get('caption_text') or ''))

    # the target population: pocket-related records with FEWER than two compounds, i.e.
    # exactly the ones that cannot currently become a pair
    pool = []
    for doc, d in sorted(papers.items()):
        recs = []
        if 'e1' in d and 'e2' in d:
            (_, r1, _), (_, r2, _) = d['e1'], d['e2']
            m, ua, ub = match_records(r1, r2)
            recs = [r1[i] for i, j, s in m]
            recs += [r for i, r in enumerate(r1) if i not in ua]
            recs += [r for j, r in enumerate(r2) if j not in ub]
        else:
            recs = d[[k for k in ('e1', 'e2') if k in d][0]][1]
        for r in recs:
            if r.get('pocket_related') and len(r.get('compounds_named') or []) < 2:
                pool.append((doc, r))
    print(f'{len(pool)} pocket-related records with <2 compounds named '
          f'(the unjoinable population)')

    rnd = random.Random(a.seed)
    rnd.shuffle(pool)
    per_doc = collections.Counter()
    sel = []
    for doc, r in pool:
        if per_doc[doc] >= 2:
            continue
        if not bodies.get(doc):
            continue
        per_doc[doc] += 1
        sel.append((doc, r))
        if len(sel) >= a.max_items:
            break

    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'returned').mkdir(exist_ok=True)
    built, nloc = [], 0
    for k, (doc, r) in enumerate(sel):
        body = bodies[doc]
        q = r.get('quote') or ''
        loc = locate(q, body)
        if loc:
            nloc += 1
            s = max(0, loc[0] - a.window)
            e = min(len(body), loc[1] + a.window)
        else:
            s, e = 0, min(len(body), 2 * a.window)
        built.append({
            'item_id': f'pk{k:03d}',
            'doc': doc,
            'pocket_sentence': q,
            'extractor_purpose': r.get('purpose'),
            'residues_quoted': r.get('residues_verbatim') or [],
            'compounds_the_record_has': r.get('compounds_named') or [],
            'paper_text_around_the_sentence': ('...' if s else '') + body[s:e]
            + ('...' if e < len(body) else ''),
        })
    n = 0
    for k in range(0, len(built), a.chunk):
        (out / f'link__{k // a.chunk:02d}.json').write_text(json.dumps(
            {'instructions': INSTR, 'items': built[k:k + a.chunk]}, indent=1))
        n += 1
    print(f'{len(built)} items sampled across {len(per_doc)} papers, '
          f'sentence located in {nloc}')
    print(f'{n} task files in {out}, window +/-{a.window} chars')
    print('PREREGISTERED READING: LINKED >= 40% means the pocket harvest is limited by the '
          'BRIEF (a pocket record must carry its paragraph\'s compounds) and is worth fixing '
          'before the 1,000; LINKED <= 15% means papers genuinely do not say, and the pocket '
          'yield is capped at roughly what we already have.')


if __name__ == '__main__':
    main()
