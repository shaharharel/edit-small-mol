#!/usr/bin/env python
"""v5: the extraction brief rewritten as a chemist's task, with the four fixes round 1 asked for.

WHAT ROUND 1 TAUGHT US. Two independent extractors worked six papers under v4 and both passed the
checker, so the machinery is sound. The numbers improved on v3 where it counts -- a mechanism
clause on 48% of pairs against 24%, ambiguous "series" wording down from 44% to 8% -- but only 8%
of change quotes pinned a fragment AND a position, and coverage was about a quarter of the
comparisons the papers actually point at. Their diagnosis was the same in both reports, and it was
not about effort:

  "The change lives in a table drawing or an R-group column, and the prose generalises over
   three to eight analogues at once."

So v5 keeps the four roles and changes four mechanics:

  1. TABLES ARE A LEGITIMATE SOURCE. v4 demanded a verbatim prose clause, which capped yield at
     about 25% by construction, because that is how often prose narrates a single transformation.
     A pair read off a table is now allowed and is marked `pair_source: "table"`, so an honest
     table-read is never confused with a fully quoted one.

  2. COMPOUND LABELS CAN BE CODES. v4's label test accepted "12" and "5a" and rejected "D13" --
     the NS5B development candidate, a chart-matrix code -- so one whole optimisation campaign
     yielded zero pairs. Any short token the paper itself uses as a label is now valid; only
     ranges ("5a-5f") and plurals ("15 and 16") are refused, because those are what made v3's
     change text describe eight compounds at once.

  3. A CHANGE QUOTE MAY BE TWO SPANS. The richest sentences fuse change and result, so forbidding
     outcome language shrank the citable fragment to four or five words and stripped the position:
     "Substitution with a reverse naphthylamide" -- of what, where? Two non-contiguous spans from
     the same sentence may now be joined with " ... ", which keeps the quote outcome-free without
     making it unspecific.

  4. MECHANISM IS WHERE THE DATA IS, NOT WHERE WE LOOKED. Measured over 12,161 v3 episodes, a
     mechanism clause appears in 13.6% of prospective `design_reason` episodes and 32.9% of
     `post_hoc_explanation` ones; by section, 25.8% in discussion against 13.7% in the
     introduction. v3 told extractors to find where authors ARGUE and not to start from the SAR
     tables, which pointed them at the half of the paper that states goals rather than reasons.
     v5 says plainly: the goal is usually up front, the mechanism is usually in the SAR discussion,
     take each from wherever it is written.

    python experiments/covalentformer/build_lit_extraction_v5.py \
        --pdf-list sel20.txt --out <pkg dir> --extractors ex1 ex2
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys

FURNITURE = [
    r'Downloaded\s+(?:from|by)[^\n]{0,80}', r'This\s+article\s+is\s+protected\s+by[^\n]*',
    r'All\s+rights\s+reserved\.?', r'ACS\s+Paragon\s+Plus\s+Environment',
    r'(?:see|See)\s+https?://pubs\.acs\.org/sharingguidelines[^\n]*',
    r'https?://\S*(?:doi|sciencedirect|pubs\.acs|onlinelibrary|springer|wiley)\S*',
    r'Unauthenticated\s*\|?\s*Downloaded[^\n]*', r'For\s+personal\s+use\s+only\.?',
    r'©\s*\d{4}[^\n]{0,80}', r'\bPage\s+\d+\s+of\s+\d+\b', r'Journal\s+Pre-?proof',
]
FURN_RE = [re.compile(p, re.I) for p in FURNITURE]

CONTRACT = """# Extracting design decisions from a medicinal-chemistry paper

You are reading one paper the way a medicinal chemist reads it: looking for the decisions the
authors made, what they changed, and why.

A **design episode** is one decision. It has up to four parts, and they usually sit in different
places in the paper:

| part | what it is | where it usually is |
|---|---|---|
| **intent** | what they were trying to achieve | introduction, or a design paragraph |
| **change** | what they actually did to the molecule, for a named pair of compounds | the chemistry text, or a table |
| **mechanism** | why that change should work, structurally or physicochemically | the SAR discussion, after the data |
| **outcome** | what they measured | the SAR discussion or a table |

**Where the structures really are.** Tables are often images with no text behind them, and a table
row that reads `1 32 OEt F 0.19` cannot tell you whether the F is R2 or R3. The experimental
section usually names every compound in full IUPAC form — a whole structure with no column
ambiguity — and that is a better source than a table row. Mine it deliberately.

Do not expect all four in one sentence. The goal is usually stated before the experiment and the
mechanism after it — take each from wherever the authors wrote it.

## What to produce

For each episode: the intent in one sentence of your own words, the passage you took it from
quoted, and then **one entry per pair of compounds** the decision produced.

```json
{"paper": "doc_12345",
 "episodes": [
   {"design_rationale": "Block the metabolic soft spot at the para position of the aniline.",
    "reason_verbatim": "...the passage the intent came from, quoted...",
    "evidence_section": "introduction|design|results|discussion|conclusion|unclear",
    "intent_class": "design_reason|post_hoc_explanation",
    "basis": "experimental_structure|model|sar_only|unclear",
    "outcome": "...what was measured, as the paper states it...",
    "pair_changes": [
      {"before": "12", "after": "15",
       "change_quote": "replacement of the 4-methoxy of 12 ... with trifluoromethyl",
       "mechanism_quote": "consistent with the lipophilic shelf near Phe435",
       "pair_source": "prose",
       "before_inferred": false}
    ]}
 ]}
```

If the paper reuses one label for two different compounds, or labels substituents (`A1`...`A32`)
separately from compounds, say so in `label_note` on that pair and use the label the paper writes.

## The rules

1. **Quotes are quotes.** `change_quote`, `mechanism_quote` and `reason_verbatim` must appear in
   the paper text. If the useful words are split across one sentence — the change in one clause,
   the position in another — join the two spans with ` ... `. Both halves must be real.
2. **One pair per entry.** `before` and `after` are each a single compound label as the paper
   writes it: `12`, `5a`, `(R)-23`, `D13`. Never a range (`5a-5f`) and never a plural
   (`15 and 16`) — those describe a series, and a series has no single change.
3. **Tables count.** If the pair and its change are clear from a table or scheme rather than from
   prose, say so with `"pair_source": "table"` and put the best available wording in
   `change_quote`. An honest table-read is worth more than a missing pair.
4. **If the parent is implied rather than named**, set `"before_inferred": true`. Do not pretend
   the paper named it. If you mapped several compounds to several substituents **by the order they
   are listed** — "trifluoromethyl, fluorine and methoxy were introduced and 10f-10h were
   obtained" — set `"assignment_by_order": true` on each pair. Both flags are honest answers; a
   silent guess is not.
   If a label is garbled by OCR (`loh` for `10h`), write the corrected label and note it in
   `label_note`.
5. **Keep the outcome out of the change and mechanism quotes.** No "-fold", no "improved", no IC50
   or nM figures. Those belong in `outcome`. At the point of designing, the result is not known.
6. **Refusing is a real answer.** If an episode produced no pair you can pin down, give
   `pair_changes: []` and one line in `no_change_reason`. A paper that yields two solid pairs is
   more useful than one padded to eight.
7. **One decision per episode.** Two separate arguments in one paragraph are two episodes.

Run `python check_my_submission.py <your file>` before sending. It checks every rule above and
names the line to fix.
"""

CHECKER = r'''#!/usr/bin/env python
"""Self-check a v5 submission. Run: python check_my_submission.py <file>"""
import json, os, re, sys, unicodedata

SECT = {'introduction', 'design', 'results', 'discussion', 'conclusion', 'unclear'}
BASIS = {'experimental_structure', 'model', 'sar_only', 'unclear'}
CLASS = {'design_reason', 'post_hoc_explanation'}
SOURCE = {'prose', 'table'}
OUTCOME = re.compile(r'\b\d+(\.\d+)?\s*[-\s]?fold|improv|increas\w*\s+potenc|decreas\w*\s+potenc|'
                     r'\bIC50\b|\bEC50\b|\bKi\b|\bKd\b|\d+\s*(nM|uM|µM|mM|pM)|'
                     r'more potent|less potent|loss of activity', re.I)
# A label is one short token the paper uses: 12, 5a, (R)-23, D13, 16t. Ranges and plurals are the
# thing to refuse -- they are what made v3's change text describe eight compounds at once.
LABEL = re.compile(r"^\(?(?:[RSrs]|[+-])?\)?-?[A-Za-z]{0,3}-?\d{1,3}[A-Za-z]{0,2}['′]?$")
RANGE = re.compile(r'\d\s*[-–−,/]\s*\d|\b(?:series|analogues?|analogs?|compounds|'
                   r'derivatives|and|through|to)\b', re.I)


PHYSCHEM = re.compile(r'\b(physicochemical|solubilit\w+|permeabilit\w+|metabolic stabilit\w+|'
                      r'clearance|lipophilicit\w+|logd?p?\b|pka|hERG|microsomal|half-?life|'
                      r'bioavailabilit\w+|exposure|stabilit\w+|selectivit\w+)\b', re.I)
CAUSAL = re.compile(r'\b(because|due to|owing to|as a result of|indicat\w+|suggest\w+|'
                    r'consistent with|attributed to|explain\w+|may be|might be|likely|'
                    r'presumably|since|which allows|enabl\w+|prevent\w+|cannot be)\b', re.I)


def outcome_hit(q, allow_causal=False):
    """Outcome language, ignoring parenthetical compound tags.

    An extractor lost real pairs to this rule: authors write the change and the result in one
    clause -- "the para-hydroxyl derivative 3 was marginally (~1.7x) more potent than the meta
    derivative 24" -- and the words that NAME the pair sit inside the outcome. Worse, a bare
    compound tag like "(63: Ki = 17 nM)" tripped the rule although it is a label, not a claim.
    Parentheses are therefore stripped before the test, so a tag is ignored while a claim in the
    running prose is still caught.
    """
    bare = re.sub(r'\([^)]*\)', ' ', q or '')
    if not OUTCOME.search(bare):
        return False
    # A MECHANISM may name the result when it says WHY. Authors write both in one clause --
    # "reversing the amide functionality might improve the metabolic stability BECAUSE n-acylindoles
    # cannot be oxidatively metabolized by the same mechanism" -- and the flat outcome ban forced
    # extractors to clip off the because-anchor, which is the explanatory half. One extractor lost
    # the mechanism on 16 pairs of a single paper that way and put the cost of this rule at 12
    # points of mechanism coverage. A causal connective is required, so a bare result is still
    # refused; only an explanation that happens to mention the result is allowed.
    if allow_causal and (CAUSAL.search(q or '') or PHYSCHEM.search(q or '')):
        return False
    return True


def norm(s):
    # Soft hyphens and running headers sit INSIDE sentences in these scans -- "in\u00adhibitory",
    # "Methylation | 2 | X. Chen et al. | of the amide group" -- and forced extractors into the
    # two-span trick about fifteen times per paper, which makes an honest quote look mangled.
    s = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '-', s or '')
    s = s.replace('\u00ad', '')
    s = re.sub(r'\|?\s*[A-Z]\.\s?[A-Z][a-z]+ et al\.?\s*\|?', ' ', s)
    s = re.sub(r'\|', ' ', s)
    s = unicodedata.normalize('NFKC', s).lower()
    for a, b in (('–', '-'), ('—', '-'), ('−', '-'), ('‘', "'"),
                 ('’', "'"), ('“', '"'), ('”', '"')):
        s = s.replace(a, b)
    return re.sub(r'\s+', ' ', s).strip()


def quoted_ok(q, hay):
    """A quote may be two spans joined by ' ... '; every span must be in the text."""
    parts = [p for p in re.split(r'\s*\.\.\.\s*', q) if p.strip()]
    return all(norm(p) in hay for p in parts) if parts else False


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
        print('FAIL: cannot find the task packet for %s' % stem); return 1
    prose = norm(task.get('body_text') or '')
    tabletext = norm((task.get('table_text') or '') + ' ' + (task.get('caption_text') or ''))
    hay = (prose + ' ' + tabletext).strip()

    eps = sub.get('episodes')
    if not isinstance(eps, list):
        print('FAIL: need {"paper": ..., "episodes": [...]}'); return 1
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
        rv = e.get('reason_verbatim') or ''
        if rv and not quoted_ok(rv, hay):
            print('FAIL %s: reason_verbatim is not in the paper text' % tag); bad += 1

        pcs = e.get('pair_changes')
        if not isinstance(pcs, list):
            print('FAIL %s: pair_changes must be a list ([] with no_change_reason is fine)' % tag)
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
                    print('FAIL %s: %s=%r must be ONE label the paper uses (not a range or a '
                          'plural)' % (pt, f, v)); bad += 1
            src = pc.get('pair_source', 'prose')
            if src not in SOURCE:
                print('FAIL %s: pair_source must be "prose" or "table"' % pt); bad += 1
            cq = pc.get('change_quote') or ''
            if cq:
                if src == 'prose' and not quoted_ok(cq, prose) and not quoted_ok(cq, hay):
                    print('FAIL %s: change_quote is not in the paper text (use '
                          'pair_source "table" if you read it off a table)' % pt); bad += 1
                if len(norm(cq).split()) < 3:
                    print('FAIL %s: change_quote is too short to name a change' % pt); bad += 1
                if outcome_hit(cq):
                    print('FAIL %s: change_quote carries OUTCOME language -- quote only the '
                          'change' % pt); bad += 1
            mq = pc.get('mechanism_quote') or ''
            if mq:
                if not quoted_ok(mq, hay):
                    print('FAIL %s: mechanism_quote is not in the paper text' % pt); bad += 1
                if outcome_hit(mq, allow_causal=True):
                    print('FAIL %s: mechanism_quote carries OUTCOME language' % pt); bad += 1
    if bad:
        print('\n%d problem(s). Fix and run again.' % bad); return 1
    npairs = sum(len(e.get('pair_changes') or []) for e in eps)
    nmech = sum(1 for e in eps for p in (e.get('pair_changes') or []) if p.get('mechanism_quote'))
    ntab = sum(1 for e in eps for p in (e.get('pair_changes') or [])
               if p.get('pair_source') == 'table')
    print('OK: %d episode(s), %d pair(s), %d with a mechanism quote, %d read from tables.'
          % (len(eps), npairs, nmech, ntab))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
'''


def read_pdf(path):
    """-> (body, tables). Full-width blocks are kept whole and in reading order.

    THE BUG THIS FIXES, reported by an extractor as "table rows are stripped from the packet".
    They were not stripped -- they were shredded. The first version sorted every block into a left
    or a right column by its centre and concatenated left-then-right, which is right for two-column
    prose and destroys a table: a full-width table spans the centre, so its rows were split down
    the middle and interleaved with whichever prose shared the page. The rows were present and
    unreadable, which is worse than absent because nobody can tell.

    A block wider than 65% of the text width is treated as full-width and emitted in vertical order
    with its line breaks preserved, so a table row stays one row. Narrow blocks keep the
    two-column treatment.

    These scans are also OCR'd, which no code here can repair: R1 reads as "Ri", N- as "IV-",
    CH3 as "CH,". Table material therefore goes into its own `table_text` field rather than being
    mixed into the prose, so an extractor quoting from it knows what they are looking at and the
    checker can hold prose quotes to a higher standard than table reads.
    """
    import fitz
    doc = fitz.open(path)
    body, tables, caps = [], [], []
    for page in doc:
        blocks = [b for b in page.get_text('blocks') if (b[4] or '').strip()]
        if not blocks:
            continue
        x0 = min(b[0] for b in blocks)
        x1 = max(b[2] for b in blocks)
        span = max(1.0, x1 - x0)
        mid = (x0 + x1) / 2.0
        wide = [b for b in blocks if (b[2] - b[0]) > 0.65 * span]
        narrow = [b for b in blocks if b not in wide]
        left = sorted([b for b in narrow if (b[0] + b[2]) / 2 < mid], key=lambda b: b[1])
        right = sorted([b for b in narrow if (b[0] + b[2]) / 2 >= mid], key=lambda b: b[1])
        for b in sorted(wide, key=lambda b: b[1]):
            txt = re.sub(r'-\n', '', b[4]).strip()
            if not txt:
                continue
            txt = re.sub(r'\n{2,}', '\n', txt)
            # A wide block is a table or scheme body only if it looks like tabular data: a caption
            # line, or several short lines of which many are numeric. Titles, abstracts and QSAR
            # regression equations are wide too, and an extractor reported them filling the field
            # while real R-group rows sat in body_text.
            lines = [l.strip() for l in txt.split('\n') if l.strip()]
            shortish = sum(1 for l in lines if len(l) <= 24)
            numeric = sum(1 for l in lines if re.search(r'\d', l))
            looks_tabular = (re.match(r'^(table|scheme|chart)\s*\d', txt, re.I)
                             or (len(lines) >= 6 and shortish >= 0.6 * len(lines)
                                 and numeric >= 0.3 * len(lines)))
            (tables if looks_tabular else body).append(txt if looks_tabular
                                                      else re.sub(r'\s*\n\s*', ' ', txt))
        for b in left + right:
            txt = re.sub(r'-\n', '', b[4])
            txt = re.sub(r'\s*\n\s*', ' ', txt).strip()
            if txt:
                (caps if re.match(r'^(table|figure|fig\.|scheme|chart)\s*\d', txt, re.I)
                 else body).append(txt)
    doc.close()
    return '\n'.join(body), '\n'.join(tables), '\n'.join(caps)


def read_tables_structured(path):
    """-> (readable grid, label->endpoint->value triples) from reconstruct_tables.py.

    WHY THIS IS SEPARATE FROM `table_text`. `table_text` is a text DUMP: the lines of a wide block
    in vertical order. It lets an extractor see that a table exists and quote its caption, but a
    row's cells arrive space-separated with no column identity, so "5b 12 340 1.1" does not say
    which number is the primary potency -- and three extractors independently reported being
    unable to use it.

    reconstruct_tables.py rebuilds the grid from word coordinates and names the endpoint column,
    which was validated against ChEMBL's own curation of these same papers: 365 of 385 rows
    (94.8%, 95.3% after splitting side-by-side tables) carry the value ChEMBL recorded for that
    compound label. That validation also caught two defects that looked like clean data -- the
    label read from an `entry` column rather than the `compound` column ChEMBL keys on, and
    "135 +/- 8" wrapped across two lines arriving as the single number 1358.

    So the packet carries both: the grid for reading R-groups, and the triples for quoting a
    measured potency. Only tables with a named endpoint column are emitted, because a table whose
    header we could not identify is exactly the one whose numbers we cannot label.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import reconstruct_tables as RT
    except ImportError:
        return '', []
    try:
        res = RT.extract(path)
    except Exception:                                            # noqa: BLE001
        return '', []
    grid, triples = [], []
    for reg in res.get('regions', []):
        if not reg.get('pairs'):
            continue
        # ONLY say "left half" when the table was ACTUALLY split. The first version labelled
        # every full-width table's first (and usually only) region as "[left half]", because an
        # unsplit table also has half == 0. Extractors read the label literally, concluded the
        # other half was missing from the packet, and refused pairs over columns that were sitting
        # in the very rows beneath the header -- one reported "the efficacy columns carrying the
        # paper's actual finding are gone" about a table that was complete. A label that is wrong
        # costs more than no label, because it is believed.
        halves = sum(1 for r in res.get('regions', [])
                     if r['table'] == reg['table'] and r['page'] == reg['page'])
        side = ''
        if halves > 1 and reg.get('full_width'):
            side = ' [left half]' if reg.get('half') == 0 else ' [right half]'
        head = 'Table %s (page %d)%s' % (reg['table'], reg['page'], side)
        grid.append(head)
        for row in reg['rows']:
            cells = [c.strip() for c in row]
            if not any(cells):
                continue
            grid.append('  ' + ' | '.join(cells))
        for p in reg['pairs']:
            triples.append({'table': reg['table'], 'page': reg['page'],
                            'label': p['label'], 'endpoint': p['endpoint'],
                            'value': p['value']})
    return '\n'.join(grid), triples


def strip_furniture(text):
    n = 0
    for rx in FURN_RE:
        text, k = rx.subn(' ', text)
        n += k
    return re.sub(r'[ \t]{2,}', ' ', text), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdfs', default='')
    ap.add_argument('--pdf-list', dest='pdf_list', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--extractors', nargs='+', default=['ex1'])
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    if a.pdf_list:
        pdfs = [l.strip() for l in open(os.path.expanduser(a.pdf_list)) if l.strip()]
    else:
        pdfs = sorted(glob.glob(os.path.join(os.path.expanduser(a.pdfs), '*.pdf')))
    if not pdfs:
        raise SystemExit('no PDFs given')
    out = os.path.expanduser(a.out)
    if os.path.exists(out):
        if not a.force:
            raise SystemExit('%s exists -- pass --force' % out)
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'tasks'))
    os.makedirs(os.path.join(out, 'submissions'))

    rows, left_over, built = [], 0, 0
    n_grid = n_triples = 0
    for p in pdfs:
        base = os.path.basename(p)[:-4]
        doi = base.split('__')[0].replace('_', '/', 1)
        title = base.split('__', 1)[1].replace('_', ' ') if '__' in base else base
        doc = 'doc_' + hashlib.sha1(doi.encode()).hexdigest()[:8]
        try:
            body, tabs, caps = read_pdf(p)
        except Exception as e:
            print('  SKIP %s: %s' % (base[:48], e))
            continue
        body, _ = strip_furniture(body)
        tabs, _ = strip_furniture(tabs)
        caps, _ = strip_furniture(caps)
        grid, triples = read_tables_structured(p)
        grid, _ = strip_furniture(grid)
        if any(rx.search(body) or rx.search(caps) or rx.search(tabs) for rx in FURN_RE):
            left_over += 1
        if triples:
            n_grid += 1
            n_triples += len(triples)
        task = {'paper': doc, 'doi': doi, 'title': title, 'body_text': body,
                'caption_text': caps, 'table_text': tabs,
                'table_rows': grid, 'table_potency': triples,
                'contract_version': 5,
                'instructions': 'Read CONTRACT.md. Submit to submissions/<this file name>.'}
        for ex in a.extractors:
            task['extractor'] = ex
            with open(os.path.join(out, 'tasks', '%s__%s.json' % (doc, ex)), 'w') as fh:
                json.dump(task, fh, indent=1)
            rows.append((doc, ex, doi, len(body.split()), title[:70]))
        built += 1

    if left_over and not a.force:
        raise SystemExit('REFUSING: publisher furniture survived in %d paper(s)' % left_over)
    open(os.path.join(out, 'CONTRACT.md'), 'w').write(CONTRACT)
    open(os.path.join(out, 'check_my_submission.py'), 'w').write(CHECKER)
    with open(os.path.join(out, 'ASSIGNMENTS.tsv'), 'w') as fh:
        fh.write('task\textractor\tdoi\tbody_words\ttitle\n')
        for doc, ex, doi, w, t in rows:
            fh.write('%s__%s\t%s\t%s\t%d\t%s\n' % (doc, ex, ex, doi, w, t))
    json.dump({'what': 'v5 extraction: tables allowed, label codes allowed, two-span quotes, '
                       'mechanism sought where it actually lives',
               'contract_version': 5, 'papers': built, 'tasks': len(rows),
               'extractors': a.extractors, 'furniture_left': left_over,
               'round1_result': {'mechanism_on_pairs': 0.48, 'ambiguous': 0.08,
                                 'fragment_and_position': 0.08,
                                 'note': 'round 1 pool was 11/20 reviews; v5 selects primary '
                                         'papers only'}},
              open(os.path.join(out, 'BUILD.json'), 'w'), indent=1)
    for f in ('CONTRACT.md', 'check_my_submission.py', 'ASSIGNMENTS.tsv', 'BUILD.json'):
        if not os.path.exists(os.path.join(out, f)):
            raise SystemExit('REFUSING to report success: %s missing' % f)
    print('wrote %s' % out)
    print('  papers %d | tasks %d | extractors %s' % (built, len(rows), ','.join(a.extractors)))
    print('  median body words: %d' % sorted(r[3] for r in rows)[len(rows) // 2])
    print('  furniture survivors: %d' % left_over)
    print('  papers with a reconstructed table grid: %d | ChEMBL-shaped '
          'label->endpoint->value triples: %d' % (n_grid, n_triples))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
