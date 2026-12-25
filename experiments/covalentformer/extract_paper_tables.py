#!/usr/bin/env python
"""Pull SAR tables out of a medicinal-chemistry PDF as STRUCTURED ROWS, and say what was lost.

WHY THIS EXISTS. The v5 extraction packages carried a `table_text` field built by sorting text
blocks and joining them, which is not table extraction: a full-width table sorted by position
interleaves its columns, so "compound 5b, IC50 12 nM" can arrive as "5b 5c 5d 12 nM 340 nM 1.1 uM"
and the label-to-value pairing -- the only thing a SAR pair needs -- is destroyed. Three extractors
independently reported the symptom ("77 compounds in six tables and the text carries only the
footnotes").

My first attempt at the missing half was page-level OCR, which was the wrong instrument: on a
med-chem table page most of the ink is DRAWN STRUCTURES, and tesseract renders a benzene ring as
"H Ov UN EN. ~~ nly ve)". That measurement stands, but it was never evidence that the tables are
unreachable -- only that whole-page OCR cannot reach them.

WHAT ACTUALLY WORKS, IN ORDER OF PREFERENCE.
  1. `page.find_tables()` -- PyMuPDF's ruling-line and whitespace table finder. Returns real
     row/column structure, so a label keeps its own row. This is the right tool for the ~80% of
     publisher PDFs whose tables are a text layer, and it is what the earlier builder should have
     called instead of sorting blocks by hand.
  2. OCR of the table's BOUNDING BOX ONLY, at 300 dpi with --psm 6 (assume a uniform block of
     text), for a table that find_tables() locates but whose cells hold no text, i.e. a rasterised
     table. Cropping is what makes OCR usable here: the structure drawings sit outside the box.
  3. Nothing. A table that is one flat image with the R-groups drawn inside it needs optical
     CHEMICAL structure recognition, not OCR, and this script reports it as unrecovered rather
     than emitting letter soup that looks like data.

THE METRIC IS PAIRABLE ROWS, NOT WORDS. A table is useful here only if a compound label can be
read off the same row as a potency number, so `rows_pairable` counts exactly that and is the
number to judge a change by. Word counts rise when OCR hallucinates and are therefore worthless
as a quality signal -- this is the mistake the first OCR pass made.

    python experiments/covalentformer/extract_paper_tables.py --pdf <file> [--json out.json]
    python experiments/covalentformer/extract_paper_tables.py --list papers.txt --report
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

# A compound label as papers write it: "5", "5b", "12a", "VII", sometimes parenthesised.
LABEL = re.compile(r'^\(?\s*([0-9]{1,3}[a-z]{0,2}|[IVX]{1,5})\s*\)?$', re.I)
# A potency figure: 12, 0.45, 1.2e-3, >10, 12 +/- 3, 12.5 nM. Units optional, often in the header.
VALUE = re.compile(r'(?:[<>~]\s*)?\d+(?:\.\d+)?(?:\s*[eE][-+]?\d+)?'
                   r'(?:\s*(?:±|\+/-)\s*\d+(?:\.\d+)?)?\s*'
                   r'(?:[nupmµ]M|nM|%|kcal|min|h)?$')
POTENCY_HDR = re.compile(r'\b(IC\s?50|EC\s?50|KD?\s?[id]?|Ki|Kd|pIC50|pEC50|GI\s?50|MIC|'
                         r'%\s*inhib|inhibition|activity|potency|selectivity|k\s?inact|'
                         r'CC\s?50|EC\s?90|Emax|Tm)\b', re.I)


def looks_like_label(s):
    return bool(LABEL.match((s or '').strip()))


def looks_like_value(s):
    s = (s or '').strip()
    return bool(s) and bool(VALUE.match(s))


def grade_table(rows):
    """How many rows carry a compound label AND at least one potency-shaped value?"""
    if not rows:
        return 0, 0, []
    # the header is the first row holding a potency word; columns after it are candidate values
    hdr_i = None
    for i, r in enumerate(rows[:3]):
        if any(POTENCY_HDR.search(c or '') for c in r):
            hdr_i = i
            break
    body = rows[(hdr_i + 1):] if hdr_i is not None else rows
    pairable, labelled = 0, 0
    examples = []
    for r in body:
        cells = [(c or '').strip() for c in r]
        if not cells:
            continue
        lab = next((c for c in cells[:2] if looks_like_label(c)), None)
        if lab:
            labelled += 1
            vals = [c for c in cells[1:] if looks_like_value(c)]
            if vals:
                pairable += 1
                if len(examples) < 2:
                    examples.append('%s -> %s' % (lab, ' | '.join(vals[:3])))
    return pairable, labelled, examples


def ocr_clip(page, bbox, dpi=300):
    """OCR just this rectangle. Cropping is the point: drawn structures sit outside it."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    import io
    try:
        pix = page.get_pixmap(clip=bbox, dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes('png')))
        # --psm 6: a single uniform block of text, which is what a cropped table is.
        return pytesseract.image_to_string(img, config='--psm 6')
    except Exception:
        return None


def ocr_rows(txt):
    """Split OCR text into rows of cells on runs of 2+ spaces, which psm 6 preserves."""
    out = []
    for line in (txt or '').splitlines():
        if not line.strip():
            continue
        cells = [c.strip() for c in re.split(r'\s{2,}|\t|\s\|\s', line) if c.strip()]
        if len(cells) >= 2:
            out.append(cells)
    return out


def extract(path, want_ocr=True, verbose=False):
    import fitz
    doc = fitz.open(path)
    tables, notes = [], []
    for pno, page in enumerate(doc):
        try:
            found = page.find_tables()
        except Exception as e:                                   # noqa: BLE001
            notes.append('page %d: find_tables failed (%s)' % (pno + 1, e))
            continue
        for t in (found.tables if hasattr(found, 'tables') else list(found)):
            try:
                rows = t.extract()
            except Exception:                                    # noqa: BLE001
                rows = []
            rows = [[(c or '') for c in r] for r in (rows or [])]
            filled = sum(1 for r in rows for c in r if (c or '').strip())
            source = 'text'
            # A located table whose cells are empty is a RASTER table: OCR its box only.
            if want_ocr and filled < max(4, 0.15 * sum(len(r) for r in rows) or 4):
                txt = ocr_clip(page, t.bbox)
                orows = ocr_rows(txt)
                if orows and sum(1 for r in orows for c in r if c.strip()) > filled:
                    rows, source, filled = orows, 'ocr', sum(1 for r in orows for c in r)
            pairable, labelled, ex = grade_table(rows)
            tables.append({'page': pno + 1, 'source': source, 'n_rows': len(rows),
                           'cells_filled': filled, 'rows_pairable': pairable,
                           'rows_labelled': labelled, 'examples': ex, 'rows': rows})
            if verbose:
                print('  p%-3d %-4s rows %3d | pairable %3d | %s'
                      % (pno + 1, source, len(rows), pairable, '; '.join(ex) or '-'))
    # Tables the paper announces in its captions but that find_tables() never located.
    caption_n = set()
    for page in doc:
        for m in re.finditer(r'\bTable\s+(\d{1,2})\b', page.get_text()):
            caption_n.add(int(m.group(1)))
    return {'path': os.path.basename(path), 'tables': tables,
            'tables_found': len(tables),
            'tables_announced': len(caption_n),
            'rows_pairable': sum(t['rows_pairable'] for t in tables),
            'rows_labelled': sum(t['rows_labelled'] for t in tables),
            'by_source': {s: sum(1 for t in tables if t['source'] == s)
                          for s in ('text', 'ocr')},
            'notes': notes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf')
    ap.add_argument('--list', dest='lst', help='file of PDF paths, one per line')
    ap.add_argument('--no-ocr', action='store_true', help='text layer only, for the A/B')
    ap.add_argument('--json', dest='out')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()

    paths = []
    if a.pdf:
        paths = [a.pdf]
    elif a.lst:
        paths = [x.strip() for x in open(os.path.expanduser(a.lst)) if x.strip()]
    else:
        ap.error('need --pdf or --list')

    res = []
    for p in paths:
        p = os.path.expanduser(p)
        if not os.path.exists(p):
            print('MISSING %s' % p, file=sys.stderr)
            continue
        try:
            r = extract(p, want_ocr=not a.no_ocr, verbose=bool(a.pdf))
        except Exception as e:                                   # noqa: BLE001
            print('FAILED %s: %s' % (os.path.basename(p), e), file=sys.stderr)
            continue
        res.append(r)
        if a.report:
            print('%-58s tables %2d/%-2d  pairable rows %4d  (text %d, ocr %d)'
                  % (r['path'][:58], r['tables_found'], r['tables_announced'],
                     r['rows_pairable'], r['by_source']['text'], r['by_source']['ocr']))

    if res:
        tp = sum(r['rows_pairable'] for r in res)
        print('\n%d papers | %d tables located | %d PAIRABLE rows (label + potency on one row)'
              % (len(res), sum(r['tables_found'] for r in res), tp))
        print('papers with at least one pairable row: %d of %d'
              % (sum(1 for r in res if r['rows_pairable']), len(res)))
        print('tables by source: text %d | ocr %d'
              % (sum(r['by_source']['text'] for r in res),
                 sum(r['by_source']['ocr'] for r in res)))
    if a.out:
        with open(os.path.expanduser(a.out), 'w') as fh:
            json.dump(res, fh, indent=1)
        print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
