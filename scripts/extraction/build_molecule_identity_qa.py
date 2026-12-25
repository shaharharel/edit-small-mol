#!/usr/bin/env python
"""Is the molecule we resolved the molecule the paper calls by that label? The unchecked step.

WHY THIS IS THE GAP. Everything downstream rests on one unvalidated join: the extractor reports
that a sentence is about the paper's compound "12", and we look "12" up in ChEMBL's
`compound_records.compound_key` for that paper's document and take whatever structure comes
back. Reason quality has been measured (quotes 94.7% verbatim, rationale the authors' 90.0%).
Structure identity has not been measured AT ALL, and if it is wrong the reasons are attached to
the wrong molecules and every pair is poisoned -- silently, because a wrong structure still
parses, still has a potency value and still looks like a clean analogue pair.

The lookup is sound by construction: the index is built per DOCUMENT, so "12" can only match a
compound ChEMBL filed under this paper, `norm_label` does not conflate 12 with 12a, and
colliding labels are refused rather than guessed (63 ambiguous, 7,732 not_found out of 18,188
label resolutions). None of that is evidence. The failure modes that survive it are:

  - the EXTRACTOR invented or mis-read the label, so a real molecule is retrieved for a label
    the sentence never used;
  - ChEMBL's compound_key for this document uses a different convention from the printed
    paper ("1" meaning the first table row rather than the compound the text calls 1);
  - the paper reuses a label across series and ChEMBL kept only one.

All three produce a confident wrong structure, and all three are only visible by reading the
paper against the structure. Hence this pass.

WHAT THE REVIEWER IS ASKED. Not "is this SMILES correct" in the abstract -- they cannot redraw
a paper's compound from prose. They are asked whether the structure CONTRADICTS what the paper
says that labelled compound is: wrong scaffold, a substituent the text rules out, wrong
molecular class. Contradiction is detectable from prose and tables; exact confirmation usually
is not. So the scoring is deliberately asymmetric and `cannot_tell` is a first-class answer --
a reviewer forced to choose between confirm and reject would manufacture whichever is easier.

The context is every passage in the paper where that label appears, concatenated, because a
compound's structure is usually stated once (a table row, a scheme) far from where it is
discussed.

Usage:
  python scripts/extraction/build_molecule_identity_qa.py \
      --resolved <scratch>/lit100_resolved2.json \
      --packets ~/Downloads/covalentformer_labelling_task/lit_intent_100/packets \
      --out <scratch>/lit_molqa --n 60 --chunk 10
"""
import argparse
import collections
import csv
import json
import os
import random
import re
from pathlib import Path

INSTR = """Each item below is one compound as it appears in a medicinal-chemistry paper. We
looked the paper's own compound label up in a chemical database and got back a structure. We
need to know whether that structure can possibly be the compound the paper means by that label.

You are NOT being asked to redraw the compound from the text -- that is usually impossible.
You are being asked whether the structure CONTRADICTS the paper.

For each item answer `verdict`:

  consistent    nothing in the text contradicts this structure, and at least one specific
                detail in the text matches it (a named substituent, the scaffold, a
                molecular formula, a mass, a count of rings, a described functional group).
  cannot_tell   nothing in the supplied text pins the structure down either way.
  contradicted  the text says something this structure cannot satisfy -- the wrong scaffold,
                a substituent the text assigns to a different compound, the wrong compound
                class, a formula or mass that does not fit.

**`cannot_tell` is a correct and expected answer, and we need you to use it.** Papers often
define structures only in a figure we cannot give you. Guessing `consistent` to be helpful
would tell us our data is clean when we do not know that, which is the single most damaging
thing you could do here. Equally, do not mark `contradicted` on a hunch -- quote the text.

Where you answer `consistent` or `contradicted`, give `evidence_span`: the verbatim text you
relied on. A verdict without a span is treated as `cannot_tell`.

Also answer `label_used_in_text`: true if the paper actually uses this exact label for a
compound, false if the label appears nowhere as a compound label (that would mean the
extractor invented or mis-read it).

Return ONE json object, no prose, no fence:
{"checks": {"<item_id>": {"verdict": "consistent"|"cannot_tell"|"contradicted",
  "label_used_in_text": true|false, "evidence_span": "<verbatim, or null>",
  "note": "<= 20 words"}, ...}}
Every item_id in this task must appear exactly once.
"""


def mentions(body, label, window=900, max_spans=4):
    """Every passage where this label is used as a compound label."""
    lab = re.escape(label.strip())
    pat = re.compile(
        r'(?:compound|cpd|cmpd|analogu?e|derivative)s?\s+' + lab + r'\b'
        r'|\b' + lab + r'\s*[\(\[]'
        r'|(?:^|[\s,;])' + lab + r'(?=[\s,;.)])', re.I | re.M)
    out, used = [], 0
    for m in pat.finditer(body):
        s, e = max(0, m.start() - window // 3), min(len(body), m.end() + window)
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
            continue
        out.append((s, e))
        used += 1
        if used >= max_spans * 3:
            break
    out = out[:max_spans]
    return '\n[...]\n'.join(body[s:e] for s, e in out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resolved', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--chunk', type=int, default=10)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.expanduser(a.resolved))))
    bodies = {}
    for f in Path(os.path.expanduser(a.packets)).glob('*.json'):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        bodies[str(d.get('doc_id'))] = ((d.get('body_text') or '')
                                        + '\n\n[CAPTIONS]\n' + (d.get('caption_text') or ''))

    # one molecule per item, not one pair: identity is a per-molecule property, and sampling
    # pairs would double-count a label that appears in many intents.
    seen, cand = set(), []
    for r in rows:
        for lab, cid, smi in ((r['label_a'], r['mol_a_id'], r['mol_a']),
                              (r['label_b'], r['mol_b_id'], r['mol_b'])):
            k = (r['doc_id'], lab, cid)
            if k in seen or not bodies.get(r['doc_id']):
                continue
            seen.add(k)
            cand.append(dict(doc=r['doc_id'], label=lab, cid=cid, smiles=smi,
                             target=r['target_chembl_id'], std=r['std_type'],
                             val=(r['value_a'] if lab == r['label_a'] else r['value_b'])))
    rnd = random.Random(a.seed)
    rnd.shuffle(cand)
    per_doc = collections.Counter()
    sel = []
    for c in cand:
        if per_doc[c['doc']] >= 2:
            continue
        per_doc[c['doc']] += 1
        sel.append(c)
        if len(sel) >= a.n:
            break

    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'returned').mkdir(exist_ok=True)
    built, nospan = [], 0
    for i, c in enumerate(sel):
        ctx = mentions(bodies[c['doc']], c['label'])
        if not ctx.strip():
            nospan += 1
            ctx = bodies[c['doc']][:3000]
        built.append({
            'item_id': f'mq{i:03d}',
            'paper_doc': f"doc_{c['doc']}",
            'paper_compound_label': c['label'],
            'structure_we_retrieved_SMILES': c['smiles'],
            'potency_on_record': f"{c['std']} {c['val']} nM (target {c['target']})",
            'paper_passages_mentioning_this_label': ctx,
        })
    n = 0
    for k in range(0, len(built), a.chunk):
        (out / f'molqa__{k // a.chunk:02d}.json').write_text(json.dumps(
            {'instructions': INSTR, 'items': built[k:k + a.chunk]}, indent=1))
        n += 1
    # key: what the resolver believed, kept out of the task
    (out.parent / f'{out.name}__KEY.json').write_text(json.dumps(
        {b['item_id']: {'doc': s['doc'], 'label': s['label'], 'chembl_id': s['cid']}
         for b, s in zip(built, sel)}, indent=1))
    print(f'{len(seen)} distinct (paper,label,molecule) resolutions available; '
          f'sampled {len(built)} across {len(per_doc)} papers')
    print(f'{nospan} items had no locatable mention of the label (paper opening supplied)')
    print(f'{n} task files in {out}')
    print('PREREGISTERED READING: contradicted <= 5% and label_used_in_text >= 95% means the '
          'molecule join is sound and the 1,000 can run. contradicted >= 15% means the join is '
          'unsafe and nothing else about the extraction matters until it is fixed. '
          'cannot_tell is uninformative either way and is expected to be large.')


if __name__ == '__main__':
    main()
