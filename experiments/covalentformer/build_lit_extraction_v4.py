#!/usr/bin/env python
"""Build the v4 (change-quote) extraction package: four roles, pair-specific, verbatim-gated.

WHAT v3 GOT AND WHAT IT MISSED. v3 asked for a design episode -- hypothesis, structural change,
outcome -- and it worked: 11,939 of 12,201 episodes carry `change_from`/`change_to`, and 98.3% of
our training pairs attach to one. But audited against the chemistry, the named change matches the
fragment RDKit finds in only 40.9% of scorable pairs, and only 13.3% of the change text is quoted
from the paper. Both numbers follow from the v3 spec rather than from the extractors: it asked for
a PARAPHRASE at EPISODE level, and one episode covers a series -- "7-amino and 7-dialkylamino
benzoxazinones" is a true description of eight compounds and a false description of any one pair.
A training target built from it would state a change that is not the change in three rows out of
five, which is worse than the terse computed sentence that is right by construction.

WHAT v4 CHANGES, and only this:

  1. THE CHANGE IS PER PAIR, NOT PER EPISODE. An episode keeps its intent; it now carries
     `pair_changes`, one entry per (before, after) compound pair the argument produced, each with
     its own change quote. This is the single change that can move the 40.9%.

  2. THE CHANGE QUOTE IS VERBATIM. A span copied from the paper, so it can be checked by substring
     against the packet and cannot drift into the extractor's own words.

  3. MECHANISM IS ITS OWN ROLE. The clause giving the structural reason -- "consistent with the
     lipophilic shelf near Phe435" -- is where chemists name residues, and residue grounding is
     the one axis where our models still lose to the machine-labelled arm (4.2% fabricated
     citations against 0.0%). v3 had nowhere to put it.

  4. OUTCOME IS QUARANTINED. It stays in its own field and the checker REFUSES a change quote
     containing outcome language. At inference the model cannot know the result; a target that
     asserts one teaches overstatement, which the v3 round already had to correct once, and 60.7%
     of extracted reasons in the 100-paper QA were outcomes rather than intent.

TEXT PREPARATION. Body text is read with PyMuPDF block geometry, never `pdftotext -layout`, which
interleaves the two columns of a typical med-chem paper and makes verbatim checking meaningless.
Publisher furniture is stripped at prepare time and the script REFUSES to write a package while
recognisable furniture survives, because 90% of a previous round's packets shipped with watermarks
and a labeller cannot be asked to ignore them.

    python experiments/covalentformer/build_lit_extraction_v4.py \
        --pdfs ~/Downloads/temp2 --out ~/Downloads/covalentformer_labelling_task/lit_changequote_v4 \
        --extractors ex1 ex2
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil

FURNITURE = [
    r'Downloaded\s+(?:from|by)[^\n]{0,80}',
    r'This\s+article\s+is\s+protected\s+by\s+copyright[^\n]*',
    r'All\s+rights\s+reserved\.?',
    r'ACS\s+Paragon\s+Plus\s+Environment',
    r'(?:see|See)\s+https?://pubs\.acs\.org/sharingguidelines[^\n]*',
    r'https?://\S*(?:doi|sciencedirect|pubs\.acs|onlinelibrary|springer)\S*',
    r'Unauthenticated\s*\|?\s*Downloaded[^\n]*',
    r'For\s+personal\s+use\s+only\.?',
    r'©\s*\d{4}[^\n]{0,80}',
    r'\bPage\s+\d+\s+of\s+\d+\b',
    r'Journal\s+Pre-?proof',
]
FURN_RE = [re.compile(p, re.I) for p in FURNITURE]

CONTRACT = """# Extraction v4 -- the change-quote round

This is the specification the checker enforces. Read it once, then work from it.

You are extracting MEDICINAL-CHEMISTRY DESIGN EPISODES from one paper, and for each episode, the
specific COMPOUND PAIRS it produced.

A design episode is the unit a chemist would recognise as one piece of design thinking:

    an INTENT the authors held
      -> for each pair of compounds, the CHANGE they made
        -> where they say so, the MECHANISM they expected
          -> separately, the OUTCOME they measured

## The four roles, and why they are separate

**INTENT** (`design_rationale`) -- why the series needed this, in your own words, one sentence,
prospective. "Vary the aryl substitution at the 2-position to address NK2 and NK3 activity."

**CHANGE** (`pair_changes[].change_quote`) -- what was actually done, **quoted from the paper**,
for **one named pair of compounds**. This is the role v3 did not have, and it is the point of this
round. Quote the clause; do not summarise it, and do not write a change that covers a whole series.

> If the paper says "replacement of the 4-methoxy of 12 with trifluoromethyl afforded 15", then
> for the pair 12 -> 15 the change quote is `replacement of the 4-methoxy of 12 with
> trifluoromethyl`. Not "introduce electron-withdrawing groups". Not "modify the aryl ring".

**MECHANISM** (`pair_changes[].mechanism_quote`, optional) -- the clause giving the structural
reason, quoted. "consistent with the lipophilic shelf near Phe435", "to pick up a hydrogen bond
with Asp189". Leave it out when the paper gives none. Do not invent one, and do not promote the
outcome into it.

**OUTCOME** (`outcome`) -- what was measured. One per episode, as the paper states it. It is kept
for checking, never for training, so it must not appear inside a change or mechanism quote.

## Rules the checker enforces

1. **Quotes are verbatim.** `change_quote` and `mechanism_quote` must appear in the packet text.
   Normalised whitespace and case are fine; rewording is not.
2. **A change quote names one pair.** Each entry gives `before` and `after` as the paper's own
   compound labels, one label each.
3. **No outcome language in a change or mechanism quote** -- no "-fold", no "improved", no IC50 or
   nM figure. If the paper's sentence fuses change and result, quote only the change clause.
4. **Compound labels are the paper's.** "12", "5a", "(R)-23". Never invent or renumber.
5. **Refusing is a valid answer.** If the paper never names the change for a pair, omit the pair.
   If an episode has no citable change at all, set `pair_changes` to an empty list and say why in
   `no_change_reason`. An honest empty list is worth more than a guess, and a round where some
   episodes come back without pairs is a normal round.
6. **One episode, one argument.** If a passage carries two separate arguments, make two episodes.

## What a submission looks like

```json
{"paper": "doc_12345",
 "episodes": [
   {"design_rationale": "...one sentence, your words, prospective...",
    "reason_verbatim": "...the passage the intent came from, quoted...",
    "evidence_section": "introduction|design|results|discussion|conclusion|unclear",
    "intent_class": "design_reason|post_hoc_explanation",
    "basis": "experimental_structure|model|sar_only|unclear",
    "outcome": "...as the paper states it, or empty...",
    "pair_changes": [
      {"before": "12", "after": "15",
       "change_quote": "...verbatim clause naming this pair's change...",
       "mechanism_quote": "...verbatim clause, or omitted..."}
    ],
    "no_change_reason": "...only when pair_changes is empty..."}
 ]}
```

Run `python check_my_submission.py <your file>` before sending. It checks every rule above and
prints the exact line to fix.
"""

CHECKER = r'''#!/usr/bin/env python
"""Self-check a v4 submission. Run: python check_my_submission.py <file>"""
import json, os, re, sys, unicodedata

SECT = {'introduction', 'design', 'results', 'discussion', 'conclusion', 'unclear'}
BASIS = {'experimental_structure', 'model', 'sar_only', 'unclear'}
CLASS = {'design_reason', 'post_hoc_explanation'}
OUTCOME = re.compile(r'\b\d+(\.\d+)?\s*[-\s]?fold|improv|increas\w*\s+potenc|decreas\w*\s+potenc|'
                     r'\bIC50\b|\bEC50\b|\bKi\b|\bKd\b|\d+\s*(nM|uM|µM|mM|pM)|'
                     r'more potent|less potent|loss of activity', re.I)
# A compound label is ONE label: "12", "5a", "(R)-23". The first version of this pattern
# allowed spaces, words and ranges, so it accepted before="5a-5f" and after="the 7-amino
# series" -- exactly the series-level reference that makes one change quote describe eight
# compounds and none of them, and the reason v3's named changes match the computed edit for
# only 40.9% of pairs. A range or a plural is now a hard failure.
LABEL = re.compile(r"^\(?(?:[RSrs]|[+-])?\)?-?\d{1,3}[a-z]{0,2}['\u2032]?$")
RANGE = re.compile(r'\d\s*[-\u2013\u2212,/]\s*\d|\b(?:series|analogues?|analogs?|'
                   r'compounds|derivatives|and)\b', re.I)


def norm(s):
    s = unicodedata.normalize('NFKC', s or '').lower()
    s = s.replace('–', '-').replace('—', '-').replace('−', '-')
    s = s.replace('‘', "'").replace('’', "'").replace('“', '"').replace('”', '"')
    return re.sub(r'\s+', ' ', s).strip()


def main():
    if len(sys.argv) != 2:
        print('usage: python check_my_submission.py <submission.json>'); return 2
    path = sys.argv[1]
    try:
        sub = json.load(open(path))
    except Exception as e:
        print('FAIL: not valid JSON -- %s' % e); return 1

    stem = os.path.basename(path).rsplit('.', 1)[0]
    here = os.path.dirname(os.path.abspath(path))
    task = None
    for cand in (os.path.join(here, '..', 'tasks', stem + '.json'),
                 os.path.join(here, 'tasks', stem + '.json')):
        if os.path.exists(cand):
            task = json.load(open(cand)); break
    if task is None:
        print('FAIL: cannot find the matching task packet for %s' % stem); return 1
    hay = norm((task.get('body_text') or '') + ' ' + (task.get('caption_text') or ''))

    eps = sub.get('episodes')
    if not isinstance(eps, list):
        print('FAIL: top level needs {"paper": ..., "episodes": [...]}'); return 1
    bad = 0
    for i, e in enumerate(eps):
        tag = 'episode %d' % i
        if not isinstance(e, dict):
            print('FAIL %s: not an object' % tag); bad += 1; continue
        for f in ('design_rationale', 'reason_verbatim', 'evidence_section', 'intent_class',
                  'basis'):
            if not str(e.get(f) or '').strip():
                print('FAIL %s: %s is empty' % (tag, f)); bad += 1
        if e.get('evidence_section') not in SECT:
            print('FAIL %s: evidence_section must be one of %s' % (tag, sorted(SECT))); bad += 1
        if e.get('basis') not in BASIS:
            print('FAIL %s: basis must be one of %s' % (tag, sorted(BASIS))); bad += 1
        if e.get('intent_class') not in CLASS:
            print('FAIL %s: intent_class must be one of %s' % (tag, sorted(CLASS))); bad += 1
        rv = norm(e.get('reason_verbatim'))
        if rv and rv not in hay:
            print('FAIL %s: reason_verbatim is not in the packet text' % tag); bad += 1

        pcs = e.get('pair_changes')
        if not isinstance(pcs, list):
            print('FAIL %s: pair_changes must be a list (use [] with no_change_reason)' % tag)
            bad += 1; continue
        if not pcs and not str(e.get('no_change_reason') or '').strip():
            print('FAIL %s: pair_changes is empty, so no_change_reason must say why' % tag)
            bad += 1
        for j, pc in enumerate(pcs):
            pt = '%s pair %d' % (tag, j)
            if not isinstance(pc, dict):
                print('FAIL %s: not an object' % pt); bad += 1; continue
            for f in ('before', 'after', 'change_quote'):
                if not str(pc.get(f) or '').strip():
                    print('FAIL %s: %s is empty' % (pt, f)); bad += 1
            for f in ('before', 'after'):
                v = str(pc.get(f) or '').strip()
                if v and (RANGE.search(v) or not LABEL.match(v)):
                    print('FAIL %s: %s=%r is not ONE compound label -- a range or a series '
                          'cannot have a single change quote' % (pt, f, v)); bad += 1
            cq = norm(pc.get('change_quote'))
            if cq and cq not in hay:
                print('FAIL %s: change_quote is not verbatim in the packet text' % pt); bad += 1
            if cq and len(cq.split()) < 3:
                print('FAIL %s: change_quote is too short to name a change' % pt); bad += 1
            if cq and OUTCOME.search(pc.get('change_quote') or ''):
                print('FAIL %s: change_quote contains OUTCOME language -- quote only the change '
                      'clause' % pt); bad += 1
            mq = norm(pc.get('mechanism_quote'))
            if mq:
                if mq not in hay:
                    print('FAIL %s: mechanism_quote is not verbatim in the packet text' % pt)
                    bad += 1
                if OUTCOME.search(pc.get('mechanism_quote') or ''):
                    print('FAIL %s: mechanism_quote contains OUTCOME language' % pt); bad += 1
    if bad:
        print('\n%d problem(s). Fix them and run this again.' % bad); return 1
    npairs = sum(len(e.get('pair_changes') or []) for e in eps)
    print('OK: %d episode(s), %d pair change(s), all quotes verbatim, no outcome language.'
          % (len(eps), npairs))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
'''


def read_pdf(path):
    """-> (body, captions). Block geometry, column aware; `pdftotext -layout` shreds two columns."""
    import fitz
    doc = fitz.open(path)
    body, caps = [], []
    for page in doc:
        blocks = [b for b in page.get_text('blocks') if (b[4] or '').strip()]
        mid = page.rect.width / 2.0
        left = sorted([b for b in blocks if (b[0] + b[2]) / 2 < mid], key=lambda b: b[1])
        right = sorted([b for b in blocks if (b[0] + b[2]) / 2 >= mid], key=lambda b: b[1])
        for b in left + right:
            txt = re.sub(r'-\n', '', b[4])
            txt = re.sub(r'\s*\n\s*', ' ', txt).strip()
            if not txt:
                continue
            if re.match(r'^(table|figure|fig\.|scheme|chart)\s*\d', txt, re.I):
                caps.append(txt)
            else:
                body.append(txt)
    doc.close()
    return '\n'.join(body), '\n'.join(caps)


def strip_furniture(text):
    n = 0
    for rx in FURN_RE:
        text, k = rx.subn(' ', text)
        n += k
    return re.sub(r'[ \t]{2,}', ' ', text), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdfs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--extractors', nargs='+', default=['ex1'])
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    pdfs = sorted(glob.glob(os.path.join(os.path.expanduser(a.pdfs), '*.pdf')))
    if not pdfs:
        raise SystemExit('no PDFs under %s' % a.pdfs)
    out = os.path.expanduser(a.out)
    if os.path.exists(out):
        if not a.force:
            raise SystemExit('%s exists -- pass --force to rebuild it' % out)
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'tasks'))
    os.makedirs(os.path.join(out, 'submissions'))

    rows, left_over, built = [], 0, 0
    for p in pdfs:
        base = os.path.basename(p)[:-4]
        doi = base.split('__')[0].replace('_', '/', 1)
        title = base.split('__', 1)[1].replace('_', ' ') if '__' in base else base
        doc = 'doc_' + hashlib.sha1(doi.encode()).hexdigest()[:8]
        try:
            body, caps = read_pdf(p)
        except Exception as e:
            print('  SKIP %s: %s' % (base[:50], e))
            continue
        body, n1 = strip_furniture(body)
        caps, n2 = strip_furniture(caps)
        for rx in FURN_RE:                      # nothing recognisable may survive
            if rx.search(body) or rx.search(caps):
                left_over += 1
                break
        task = {'paper': doc, 'doi': doi, 'title': title, 'body_text': body,
                'caption_text': caps, 'contract_version': 4,
                'instructions': 'Read CONTRACT.md. Submit to submissions/<this file name>.'}
        for ex in a.extractors:
            task['extractor'] = ex
            with open(os.path.join(out, 'tasks', '%s__%s.json' % (doc, ex)), 'w') as fh:
                json.dump(task, fh, indent=1)
            rows.append((doc, ex, doi, len(body.split()), title[:70]))
        built += 1

    if left_over and not a.force:
        raise SystemExit('REFUSING to write the package: recognisable publisher furniture survived '
                         'in %d paper(s). A labeller should not be asked to read around it; fix '
                         'the strip list.' % left_over)

    open(os.path.join(out, 'CONTRACT.md'), 'w').write(CONTRACT)
    open(os.path.join(out, 'check_my_submission.py'), 'w').write(CHECKER)
    with open(os.path.join(out, 'ASSIGNMENTS.tsv'), 'w') as fh:
        fh.write('task\textractor\tdoi\tbody_words\ttitle\n')
        for doc, ex, doi, w, t in rows:
            fh.write('%s__%s\t%s\t%s\t%d\t%s\n' % (doc, ex, ex, doi, w, t))
    json.dump({'what': 'v4 change-quote extraction: per-pair verbatim change, mechanism role, '
                       'outcome quarantined', 'contract_version': 4, 'papers': built,
               'tasks': len(rows), 'extractors': a.extractors,
               'pdfs_from': os.path.expanduser(a.pdfs),
               'why': 'v3 coverage is 98.3% of training pairs but its episode-level paraphrase '
                      'matches the computed edit for only 40.9% of scorable pairs, and only 13.3% '
                      'of it is quoted from the paper',
               'furniture_left': left_over},
              open(os.path.join(out, 'BUILD.json'), 'w'), indent=1)

    for f in ('CONTRACT.md', 'check_my_submission.py', 'ASSIGNMENTS.tsv', 'BUILD.json'):
        if not os.path.exists(os.path.join(out, f)):
            raise SystemExit('REFUSING to report success: %s is missing' % f)
    print('wrote %s' % out)
    print('  papers %d | tasks %d | extractors %s' % (built, len(rows), ','.join(a.extractors)))
    print('  median body words: %d' % sorted(r[3] for r in rows)[len(rows) // 2])
    print('  furniture survivors: %d' % left_over)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
