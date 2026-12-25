#!/usr/bin/env python
"""Build v7 verifier tasks: re-read a paper, and for each EXISTING v6 pair say what the paper
actually gives as the reason for THAT pair.

WHY V7 IS A RE-READ AND NOT A RE-EXTRACTION. The v6 molecules are sound -- ChEMBL
`compound_key` identity resolution, same-assay deltas from `activities.standard_value`, ~93% of
named residues verifiable in the paper text. What v6 lost was the REASONING, and it lost it to our
own contract: on 398 papers shared with v5.3 and 1,644 identical (paper, pair) rows, v5.3 wrote
24.5 words and v6 wrote 13.2, dropping the mechanism clause. The one-brief-sentence rule cut
overstatement 44% -> 15% and cut the reasoning with it. So v7 keeps every v6 pair and asks only for
a better rationale, which also means v6 and v7 are directly comparable pair-for-pair.

FOUR DESIGN DECISIONS, each from something measured.

1. NOTHING IS DROPPED, EVER. The 100-paper QA found 60.7% of extracted reasons were retrospective
   ("compound 12 was more potent") rather than prospective intents. Those are still real
   structure-activity relationships, and often the intent as understood after the fact. So the
   verifier LABELS (`timing`) and never rejects, and where a pair has both a retrospective
   observation and a stated forward intent it records BOTH. Filtering stays a training-time choice,
   which is reversible; dropping at extraction time is not.

2. SCOPE IS DECLARED, NOT GUESSED. v6's worst structural defect is one paper-level intent stamped
   onto many pairs -- one rationale spans up to 50 distinct input molecules, which is how 82.4% of
   training rows came to share a rationale and, we think, how R collapsed onto 23.8% one opening.
   v7 asks which of three a reason is:
       pair    specific to this transformation
       series  legitimately covers a set -- the set is NAMED, the sentence is not duplicated
       none    the paper gives no reason for this pair
   `scope: none` is the important one. A pair with no stated reason is still a valid pair with a
   real potency delta: it trains the molecule head and contributes nothing to the rationale head.
   Today we either invent a reason for it or lose the pair. Separating "we have the pair" from "we
   have its reason" is what removes that false choice.

3. STRUCTURAL CLAIMS ARE FLAGGED IN TIERS, NOT FILTERED. Only ~2.5% of v6 rationales name a
   residue and only 7% of usable papers have any -- yet both extraction rounds are ~93% grounded,
   so what exists is real and we are simply not harvesting it. Filtering on table membership would
   lose the rest: paper numbering frames differ from the canonical sequence, and only 14 of 97
   paper-target groups fit an integer offset. So the verifier records the claim and its evidence
   quote; placing it against the pocket is a downstream, reversible step.

4. THE MECHANISM CLAUSE IS REQUIRED WHERE THE PAPER HAS ONE. This is the single change that
   addresses the measured regression. "Add an ortho methyl to restore a favourable orientation" is
   v6; "...to force the phenyl ring to rotate toward a more favourable receptor-binding
   conformation and regain potency lost through orbital overlap with nitrogen" is what the same
   paper supported one round earlier.

OVERSTATEMENT CONTROL WITHOUT BREVITY. Brevity was the wrong instrument -- it cut the content. v7
instead requires a verbatim `evidence_quote` for every rationale, so a claim the paper does not
make cannot be written down without an empty quote, which is checkable mechanically.

    python experiments/covalentformer/build_v7_verifier_tasks.py \
        --papers data/v7_verifier_pilot/papers.tsv \
        --packets ~/Downloads/covalentformer_labelling_task/lit_v6_3k/tasks \
        --triplets data/v6_triplets/v6_all.jsonl \
        --out data/v7_verifier_pilot/tasks --max-pairs 12
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sqlite3


def norm_doi(s):
    return re.sub(r'[^a-z0-9]', '', (s or '').lower())


INSTRUCTIONS = """# v7 rationale re-read

You are given a medicinal-chemistry paper's text and a list of compound PAIRS taken from it. Each
pair is a real transformation the authors made: a starting molecule and an analogue, with the
measured potency change. The molecules and the numbers are already verified -- do not re-derive or
question them.

Your job is ONLY to say what the paper gives as the reason for each pair.

For every pair, return one JSON object:

- `pair_id`                 copy it exactly
- `scope`                   `pair` | `series` | `none`
    - `pair`   the paper gives a reason specific to this transformation
    - `series` the reason covers a group of analogues including this one. Put the group in
               `series_members` (the paper's own compound labels) and write the reason once.
    - `none`   the paper gives NO reason for this pair. This is a normal, expected answer. Use it
               rather than reaching for a nearby sentence or a general statement about the series.
- `rationale`               the reason, in the authors' terms. INCLUDE THE MECHANISM: not "add a
                            methyl to improve potency" but what the methyl was meant to DO (block
                            a metabolic site, fill a lipophilic pocket, force a conformation,
                            raise selectivity over a named off-target, and so on). Empty string
                            when `scope` is `none`.
- `evidence_quote`          a VERBATIM span from the paper that supports the rationale. Must be
                            copied exactly, not paraphrased. Empty when `scope` is `none`. If you
                            cannot find a verbatim span, the rationale is not in the paper -- use
                            `scope: none`.
- `timing`                  `prospective` (a design intent stated before/independently of the
                            result) | `retrospective` (an explanation of a result already
                            obtained) | `` when scope is none. Both are wanted; this only labels
                            which it is.
- `also_retrospective`      OPTIONAL. When `timing` is `prospective` AND the paper separately
                            explains the observed outcome, put that explanation here. Do not
                            duplicate the rationale.
- `structural_claim`        OPTIONAL object, only when the authors make a protein-structure claim:
                            {"residues": ["Asp478", ...], "claim": "<what it does>",
                             "quote": "<verbatim>"}. Record it as the authors state it, including
                            their residue numbering, even if the numbers look unusual. Do not
                            invent one; most pairs will not have this.
- `series_members`          OPTIONAL list, only when `scope` is `series`.

Rules:
- Never write a rationale you cannot support with a verbatim quote.
- `scope: none` is a correct and useful answer. Papers frequently report analogues without saying
  why. Guessing is worse than saying nothing.
- Use the authors' chemistry vocabulary. Do not translate into generic phrasing like
  "explore the substituent to improve potency" -- if that is genuinely all the paper says, it is a
  `series` reason at best, and often `none`.
- Answer every pair.
"""



def select_body(body, tail, labels, max_chars, head_frac=0.30, win=1400):
    """Fit a paper into max_chars WITHOUT losing the compounds we ask about.

    Plain truncation keeps the first max_chars of the body, so for a long paper every compound
    discussed after the cut vanishes -- measured on a 60-paper round, 19 of 60 papers hit the cap
    and 12 pairs (1.7%) asked about a label that was nowhere in the text supplied. An extractor
    cannot answer those, and the honest ones correctly returned empty, so the pair was wasted.

    Instead: keep the opening, where the series strategy and design intent are usually set out,
    then spend the rest of the budget on windows around the labels we actually ask about -- one
    window each, round-robin, before any label gets a second. Elisions are marked so a reader
    knows text was dropped rather than silently reading across a join.
    """
    body = body or ''
    budget = max(1000, max_chars - len(tail) - 2)
    if len(body) <= budget:
        return (body + '\n\n' + tail).strip() if tail else body

    head_n = int(budget * head_frac)
    spans = [(0, head_n)]
    spent = head_n

    # candidate windows per label, nearest-first, skipping anything already inside the head
    cands = {}
    for lab in sorted({str(l) for l in labels if l}):
        hits = [m.start() for m in re.finditer(r'(?<![\w-])%s(?![\w-])' % re.escape(lab), body)
                if m.start() >= head_n]
        if hits:
            cands[lab] = hits

    # round-robin so every label gets one window before any gets two
    rnd = 0
    while cands and spent < budget:
        progressed = False
        for lab in list(cands):
            if rnd >= len(cands[lab]):
                continue
            pos = cands[lab][rnd]
            lo, hi = max(head_n, pos - win // 2), min(len(body), pos + win // 2)
            # Skip only if THE MENTION ITSELF is already kept. Testing window overlap instead
            # loses labels: a window can graze a neighbouring span while the mention at its
            # centre falls outside it, and the label is then dropped as "covered" though its
            # text was never selected. That cost 2 of 60 papers their compound.
            if any(a_ <= pos < b for a_, b in spans):
                progressed = True
                continue
            if spent + (hi - lo) > budget:
                cands.clear()
                break
            spans.append((lo, hi)); spent += hi - lo; progressed = True
        rnd += 1
        if not progressed:
            break

    spans.sort()
    merged = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    out = []
    for i, (lo, hi) in enumerate(merged):
        if i and lo > merged[i - 1][1]:
            out.append('\n\n[... text omitted ...]\n\n')
        out.append(body[lo:hi])
    sel = ''.join(out)
    return (sel + '\n\n' + tail).strip() if tail else sel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--papers', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--triplets', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-pairs', type=int, default=12,
                    help='pairs shown per paper. The point is rationale QUALITY per pair, so a '
                         'readable number of pairs beats all 321 of them.')
    ap.add_argument('--max-chars', type=int, default=120000)
    ap.add_argument('--ship', action='store_true',
                    help='build the HANDED-OUT package: drop `v6_rationale_for_reference` from the '
                         'task files and write it to a separate key file instead. That field is our '
                         'previous answer for the same pair, so leaving it in the package both '
                         'anchors the reader and ships a comparison key with the task. It was right '
                         'to include for our own validation runs, where v6-vs-v7 on identical pairs '
                         'was the point, and wrong to include for anyone else.')
    ap.add_argument('--key-out', help='where the v6 rationales go under --ship. Must NOT be inside '
                                      '--out.')
    a = ap.parse_args()
    if a.ship and not a.key_out:
        ap.error('--ship requires --key-out (the reference rationales have to go somewhere outside '
                 'the package)')
    if a.ship and os.path.abspath(a.key_out).startswith(os.path.abspath(a.out) + os.sep):
        ap.error('--key-out is inside --out; that ships the key with the task')

    want = [l.split('\t') for l in open(a.papers).read().splitlines()[1:]]
    want_ids = {r[0] for r in want}

    cx = sqlite3.connect(a.chembl_db)
    d2doc = {}
    for doc, doi in cx.execute('SELECT doc_id,doi FROM docs WHERE doi IS NOT NULL'):
        d2doc.setdefault(norm_doi(doi), doc)

    # labels first: select_body needs to know which compounds we will ask about, so that a long
    # paper is cut around them rather than at an arbitrary character offset.
    doclabels = collections.defaultdict(set)
    for line in open(a.triplets):
        r = json.loads(line)
        if str(r['doc_id']) in want_ids:
            for k in ('label_a', 'label_b'):
                if r.get(k):
                    doclabels[str(r['doc_id'])].add(str(r[k]))

    text = {}
    for f in glob.glob(os.path.expanduser(a.packets) + '/*.json'):
        try:
            t = json.load(open(f))
        except Exception:
            continue
        doc = d2doc.get(norm_doi(t.get('doi')))
        if doc and str(doc) in want_ids:
            # TABLES AND CAPTIONS ARE KEPT WHOLE, BODY TAKES THE TRUNCATION. Naively joining
            # body + captions + tables and slicing at max_chars puts the tables last, so they are
            # the first thing cut -- and 42% of papers hit the cap, meaning nearly half the set
            # shipped with its SAR tables removed. Tables are small (mean 1.6k chars against a
            # 77k body) and are where the compound labels and potencies live, so they cost almost
            # nothing to protect and are the part a reader needs to locate a pair.
            tail = ' '.join([t.get('caption_text') or '', t.get('table_text') or '']).strip()
            labs = doclabels.get(str(doc), set())
            text[str(doc)] = {'doi': t.get('doi'), 'title': t.get('title'),
                              'body': select_body(t.get('body_text') or '', tail, labs, a.max_chars)}

    bydoc = collections.defaultdict(list)
    for line in open(a.triplets):
        r = json.loads(line)
        d = str(r['doc_id'])
        if d in want_ids:
            bydoc[d].append(r)

    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, 'INSTRUCTIONS.md'), 'w').write(INSTRUCTIONS)
    n_written = n_pairs = 0
    keyrows = {}
    for doc in sorted(want_ids):
        if doc not in text or doc not in bydoc:
            continue
        rows = bydoc[doc]
        # DEDUPLICATE ON THE TRANSFORMATION. The triplet set can carry the same (before, after)
        # molecule pair more than once -- different assay rows, or the same edit reached from two
        # source records. Offering it twice to a reader wastes the slot and invites two different
        # answers for one transformation: a reviewer of doc 103859 answered the duplicated 6h->6q
        # against two different isoform stories, which is contradictory labelling rather than
        # agreement. One paper had 6 duplicates among 9 pairs, so this is not a rounding error.
        seen_tx = set()
        deduped = []
        for r in rows:
            k = (r.get('input_smiles'), r.get('analogue_smiles'))
            if k in seen_tx:
                continue
            seen_tx.add(k)
            deduped.append(r)
        rows = deduped
        # prefer pairs that ALREADY have a v6 rationale, so v6 and v7 are comparable on the same
        # pairs; fill the rest with pairs v6 left bare, which is where `scope: none` gets tested
        rows.sort(key=lambda r: (not (r.get('reason') or '').strip(), -abs(r.get('delta') or 0)))
        sel = rows[:a.max_pairs]
        # HOW OFTEN IS EACH COMPOUND ACTUALLY DISCUSSED? A label that appears once or twice is in a
        # table or a Registry-No. list and is never written about; one discussed in Results appears
        # several times. 19.2% of labels in the 100-paper validation run were that thin, and in 10
        # of 100 papers more than half were -- paper 9513's labels appear ONLY in its registry list
        # because its tables are OCR-fragmented. Telling the reader means they stop hunting, and it
        # makes the empty-rationale rate interpretable: an unexplained pair whose compound is never
        # discussed is our pair-selection reaching too far, not the authors failing to explain.
        flat = re.sub(r'\s+', ' ', text[doc]['body'])

        def mentions(lab):
            if not lab:
                return 0
            return len(re.findall(r'(?<![A-Za-z0-9])' + re.escape(str(lab)) + r'(?![A-Za-z0-9])',
                                  flat))

        pairs = []
        for i, r in enumerate(sel):
            mb, ma = mentions(r.get('label_a')), mentions(r.get('label_b'))
            pid = '%s-%02d' % (doc, i)
            p = {'pair_id': pid,
                 'label_before': r.get('label_a'), 'label_after': r.get('label_b'),
                 'smiles_before': r.get('input_smiles'),
                 'smiles_after': r.get('analogue_smiles'),
                 # the triplets call it target_name; `target` is empty and shipped 30,110 pairs
                 # with no protein at all in the first build of the package
                 'target': r.get('target_name') or r.get('target'),
                 'target_chembl_id': r.get('target_chembl_id'),
                 'assay_type': r.get('std_type'),
                 'potency_change_log10': r.get('delta'),
                 'label_mentions': {'before': mb, 'after': ma},
                 'barely_discussed': (mb <= 2 or ma <= 2),
                 # ZERO mentions is not the same as "barely discussed": the compound's label is
                 # nowhere in the text at all, usually because it is a ChEMBL compound_key the
                 # paper never prints. The pair is unanswerable, so say so rather than letting an
                 # extractor hunt and then reach for a neighbouring compound's reasoning.
                 'label_absent': (mb == 0 or ma == 0)}
            if a.ship:
                keyrows[pid] = (r.get('reason') or '').strip()
            else:
                p['v6_rationale_for_reference'] = (r.get('reason') or '').strip()
            pairs.append(p)
        json.dump({'doc_id': doc, 'doi': text[doc]['doi'], 'title': text[doc]['title'],
                   'paper_text': text[doc]['body'], 'pairs': pairs},
                  open(os.path.join(a.out, 'paper_%s.json' % doc), 'w'), indent=1)
        n_written += 1
        n_pairs += len(pairs)
    print('wrote %d paper tasks to %s (%d pairs total, <=%d per paper)'
          % (n_written, a.out, n_pairs, a.max_pairs))
    print('instructions: %s/INSTRUCTIONS.md' % a.out)

    if a.ship:
        os.makedirs(os.path.dirname(a.key_out) or '.', exist_ok=True)
        json.dump(keyrows, open(a.key_out, 'w'), indent=0)
        print('v6 reference rationales -> %s (%d pairs) -- NOT in the package'
              % (a.key_out, len(keyrows)))
        # a package that still mentions v6 anywhere is a failed build, not a warning
        leaked = []
        for f in glob.glob(os.path.join(a.out, 'paper_*.json')):
            blob = open(f).read()
            if 'v6_rationale' in blob or 'for_reference' in blob:
                leaked.append(os.path.basename(f))
        assert not leaked, 'reference rationale leaked into %d task files: %s' % (
            len(leaked), leaked[:3])
        print('leak check: 0 of %d task files mention the reference rationale' % n_written)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
