#!/usr/bin/env python
"""Build v9 extraction tasks: the paper, plus the labels ChEMBL curated from it, STRUCTURES WITHHELD.

WHY v9 EXISTS. v6 and v8 differ in one thing that turned out to decide the whole corpus: whether
the labeller can see the molecules.

  v6  the labeller hunts the pair in the paper and names it by the author's compound label.
      They never see a SMILES. Measured outcome: the rationale names the edited group 35.6% of
      the time, 13-14 words. But the pair must be resolved AFTER the round, and whatever fails
      to resolve is lost silently.

  v8  the task ships smiles_before, smiles_after, Tanimoto and the potency delta. Nothing needs
      resolving. Measured outcome: the rationale names the edited group 79.4% of the time, 26
      words -- 2.2x v6, with no difference in the instructions. You cannot put `before` and
      `after` in front of a chemist and ask for the intent; the delta is what they describe.

v9 keeps v6's blindness and takes v8's certainty, which are separable: PRE-RESOLVE the paper's
label -> molecule table for ourselves, and ship the labeller the LABEL LIST ONLY. They can then
only name pairs that are guaranteed to join, we hold the structures throughout, and nothing is
discovered to be unresolvable after the round.

WHAT THE NUMBERS SAID BEFORE THIS WAS BUILT (ChEMBL 36, over the 3,210 v6-contract papers):
  * 172,766 curated compound labels, median 40 per paper (p10 19, p90 103)
  * only 422 labels (0.2%), across 65 papers, map to more than one molecule
  * 98.0% of papers have NO ambiguous label at all
So the label-collision problem that v6's resolver documents is real but rare, and because v9
pre-resolves, the few that exist are flagged IN THE TASK and the labeller is asked for a figure
scope -- instead of the pair being dropped after the round, as in v6.

THE ONE RULE NEITHER v6 NOR v8 HAD. Four independent chemist raters labelled 625 v6-lineage
`design_reason` rationales: only 34.9% withhold the product structure; 65% name a drawable
product. Neither contract ever forbade it -- I grepped both. v9's contract forbids it in
`design_rationale` and check_my_submission.py tests for it, which is the highest-value change in
the package.

TEXT EXTRACTION IS GEOMETRY-AWARE ON PURPOSE. `pdftotext -layout` interleaves the two columns of
a typical med-chem PDF, which shredded an earlier round's quotes and made `change_quote`
verification fail on text that was really in the paper. PyMuPDF blocks, sorted by column then by
y, keep a sentence contiguous.

PUBLISHER WATERMARKS ARE SCRUBBED AT PREPARE TIME. An earlier external package shipped with a
watermark reaching INSIDE the quoted passages ("...UNIV user on 11 November 2026" mid-sentence),
which survived two post-hoc scrub passes. Removing them here, before the task is written, is the
only place the fix holds.

    python build_v9_tasks.py --pdfs ~/Documents/first_100 --out data/v9_extraction/tasks \
        --limit 50 --chembl-db data/chembl_db/chembl/36/chembl_36.db
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# A label list is evidence, not furniture: a paper with a handful of curated compounds cannot
# support an episode with a pinned pair, and one with thousands is a review or a screening-set
# dump whose "labels" are registry ids rather than the author's numbering.
MIN_LABELS = 8
MAX_LABELS = 600

WATERMARK = re.compile(
    r'(downloaded\s+(via|by|from)[^\n]{0,120}'
    r'|https?://pubs\.acs\.org/sharingguidelines[^\n]*'
    r'|see\s+https?://[^\n]{0,80}for\s+options[^\n]*'
    r'|[A-Z][A-Za-z\.\- ]{2,40}\s+user\s+on\s+\d{1,2}\s+\w+\s+\d{4}'
    r'|this\s+article\s+is\s+licensed\s+under[^\n]*'
    r'|unless\s+otherwise\s+noted[^\n]*)', re.I)


def page_text(page):
    """Blocks sorted by column then by y, so a sentence stays contiguous in two-column layouts."""
    blocks = [b for b in page.get_text('blocks') if (b[6] if len(b) > 6 else 0) == 0]
    if not blocks:
        return page.get_text()
    mid = page.rect.width / 2.0
    left = sorted([b for b in blocks if (b[0] + b[2]) / 2 < mid], key=lambda b: b[1])
    right = sorted([b for b in blocks if (b[0] + b[2]) / 2 >= mid], key=lambda b: b[1])
    return '\n'.join(b[4] for b in left + right)


def extract(path):
    import fitz
    doc = fitz.open(path)
    try:
        txt = '\n'.join(page_text(p) for p in doc)
    finally:
        doc.close()
    txt = WATERMARK.sub(' ', txt)
    return re.sub(r'\n{3,}', '\n\n', txt).strip()


def paper_tables(path):
    """Reconstructed SAR tables, as rows of cells.

    THIS IS NOT OPTIONAL FURNITURE. Much of a paper's SAR -- and a fair share of its design
    reasoning -- is in the tables, and PyMuPDF's find_tables() returns ZERO on these PDFs because
    journal SAR tables have a top/header/bottom rule and no vertical rules, so a ruling-line
    finder has nothing to key on. reconstruct_tables.py rebuilds them from word coordinates, which
    is what v6 shipped as its table grid (1,000 papers) and what the first draft of this builder
    dropped on the floor.

    POTENCY IS DELIBERATELY NOT PARSED. v6 withdrew its table_potency grid before issue because a
    reconstructed grid cannot tell which numeric column is the assay the paper argues about, and
    guessing shipped a cytotoxicity column as potency. The rows go to the labeller as rows; if
    they read a number off one, the contract asks them to say which column it came from.
    """
    sys.path.insert(0, os.path.join(HERE, '..'))
    try:
        from reconstruct_tables import extract as table_extract
    except Exception:                                            # noqa: BLE001
        return []
    try:
        r = table_extract(path)
    except Exception:                                            # noqa: BLE001
        return []
    out = []
    for t in (r.get('regions') or []):
        rows = [[(c or '').strip() for c in row] for row in (t.get('rows') or [])]
        rows = [row for row in rows if any(row)]
        if not rows:
            continue
        out.append({'table': t.get('table'), 'page': t.get('page'),
                    'full_width': t.get('full_width'),
                    'n_rows': len(rows), 'n_cols': t.get('n_cols'),
                    'rows': rows})
    return out


def doi_from_name(fn):
    stem = fn[:-4] if fn.lower().endswith('.pdf') else fn
    stem = stem.split('__')[0]
    return stem.replace('_', '/', 1).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdfs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--key-out', default=None,
                    help='where to write the label->molecule table we KEEP (never shipped)')
    a = ap.parse_args()

    pdfs = sorted(f for f in os.listdir(os.path.expanduser(a.pdfs)) if f.lower().endswith('.pdf'))
    cx = sqlite3.connect(a.chembl_db)
    os.makedirs(a.out, exist_ok=True)
    key = {}
    made = skipped = 0
    reasons = {}

    for fn in pdfs:
        if a.limit and made >= a.limit:
            break
        doi = doi_from_name(fn)
        row = cx.execute('select doc_id from docs where lower(doi)=?', (doi,)).fetchone()
        if not row:
            skipped += 1
            reasons[fn] = 'doi not in chembl'
            continue
        doc_id = row[0]
        labs = cx.execute(
            '''select cr.compound_key, count(distinct cr.molregno)
               from compound_records cr
               where cr.doc_id=? and cr.compound_key is not null
               group by cr.compound_key order by cr.compound_key''', (doc_id,)).fetchall()
        if not (MIN_LABELS <= len(labs) <= MAX_LABELS):
            skipped += 1
            reasons[fn] = 'label count %d outside [%d,%d]' % (len(labs), MIN_LABELS, MAX_LABELS)
            continue

        # What we KEEP: label -> molecules, with structures. Never written into the task.
        key[str(doc_id)] = {}
        for k, n in labs:
            mols = cx.execute(
                '''select cs.canonical_smiles, cr.molregno
                   from compound_records cr
                   left join compound_structures cs on cs.molregno=cr.molregno
                   where cr.doc_id=? and cr.compound_key=?''', (doc_id, k)).fetchall()
            key[str(doc_id)][k] = [{'smiles': s, 'molregno': mr} for s, mr in mols]

        pdf_path = os.path.join(os.path.expanduser(a.pdfs), fn)
        txt = extract(pdf_path)
        tabs = paper_tables(pdf_path)
        if len(txt) < 4000:
            skipped += 1
            reasons[fn] = 'extracted text too short (%d chars)' % len(txt)
            continue

        task = {
            'task_id': 'doc_%s' % doc_id,
            'doc_id': doc_id,
            'doi': doi,
            'source_pdf': fn,
            # STRUCTURES WITHHELD. This is the whole point of v9: the labeller sees the paper and
            # the author's own labels, never a SMILES, never a potency delta, never a Tanimoto.
            'compound_labels': [k for k, _ in labs],
            'ambiguous_labels': [k for k, n in labs if n > 1],
            'n_compound_labels': len(labs),
            'paper_text': txt,
            # Tables are a first-class source, not an appendix: find_tables() returns zero on
            # these PDFs, so without this the labeller sees SAR tables only as the shredded text
            # the body extractor leaves behind.
            'tables': tabs,
            'n_tables': len(tabs),
        }
        with open(os.path.join(a.out, 'doc_%s.json' % doc_id), 'w') as fh:
            json.dump(task, fh, indent=1)
        made += 1

    if a.key_out:
        json.dump(key, open(a.key_out, 'w'))
    print('tasks written : %d -> %s' % (made, a.out))
    print('skipped       : %d' % skipped)
    for fn, why in list(reasons.items())[:8]:
        print('   %-58s %s' % (fn[:58], why))
    if a.key_out:
        print('answer key    : %s  (%d papers, NEVER ship this)' % (a.key_out, len(key)))
    amb = sum(1 for f in os.listdir(a.out)
              if json.load(open(os.path.join(a.out, f))).get('ambiguous_labels'))
    print('tasks carrying an ambiguous label (figure scope requested): %d' % amb)


if __name__ == '__main__':
    main()
