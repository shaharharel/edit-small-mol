#!/usr/bin/env python
"""Rebuild a paper's SAR tables from WORD POSITIONS, for the tables PyMuPDF cannot find.

WHY NOT find_tables(). Measured on 20 med-chem papers: the `lines` strategy locates 79 "tables"
of which the overwhelming majority are page furniture -- an ACS article's header rule and its
pubs.acs.org watermark are ruled boxes, so they look more like tables than the SAR tables do.
The `text` strategy instead shreds two-column body prose into fake cells. Journal SAR tables
typically have a top rule, a header rule and a bottom rule and NO vertical rules, so a
ruling-line finder has nothing to key on, and three of the 20 papers announce 10, 6 and 5 tables
while containing no page-sized image at all: those tables are a text layer we were failing to
reconstruct, not a picture we could not read.

HOW THIS WORKS. For each "Table N" caption, take the region from the caption down to whatever
ends it (next caption, Figure, Scheme, or the column's end), pull the WORDS with their
coordinates, group them into rows by baseline, then infer column boundaries from the vertical
gutters that are empty across the whole region. A gutter is a column boundary only if nearly
every row agrees it is blank, which is what keeps a two-column page's body text from being
chopped into cells the way the `text` strategy does.

ONE-COLUMN VS TWO-COLUMN PAGES. A table may be set across the full page width or inside one
column, and a full-width table on a two-column page is exactly the case the earlier builder got
wrong: it sorted blocks left-then-right and interleaved the table's own columns, so "5b 12 nM"
arrived as "5b 5c 12 nM 340 nM". Here the region's own word span decides its width, so a
full-width table is read full-width and a column-bound one is clipped to its column.

THE METRIC. `rows_pairable` counts rows carrying a compound label AND a potency-shaped value,
because that is the only row a SAR pair can be built from. Word counts are not reported: OCR and
bad segmentation both inflate them.

    python experiments/covalentformer/reconstruct_tables.py --pdf <file> --verbose
    python experiments/covalentformer/reconstruct_tables.py --list papers.txt --report
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

CAPTION = re.compile(r'\bTable\s+(\d{1,2})\b')
ENDER = re.compile(r'\b(Table\s+\d|Figure\s+\d|Fig\.\s*\d|Scheme\s+\d|Chart\s+\d)\b')
LABEL = re.compile(r'^\(?\s*([0-9]{1,3}[a-z]{0,2}|[IVX]{1,5})\s*\)?[.,]?$', re.I)
VALUE = re.compile(r'^(?:[<>~≥≤]\s*)?\d+(?:[.,]\d+)?(?:\s*[eE×x]\s*10?[-+]?\d+)?'
                   r'(?:\s*(?:±|\+/-)\s*\d+(?:[.,]\d+)?)?'
                   r'(?:\s*(?:[nmupμ]M|nM|mM|%|nm))?$')
POTENCY_HDR = re.compile(r'(IC\s?50|EC\s?50|K\s?[id]\b|Ki\b|Kd\b|pIC\s?50|pEC\s?50|GI\s?50|'
                         r'MIC\b|%\s*inhib|inhibition|activity|potency|selectivity|k\s?inact|'
                         r'CC\s?50|Emax|Tm\b|affinity|binding)', re.I)


def rows_from_words(words, ytol=3.0):
    """Group (x0,y0,x1,y1,w) words into rows by baseline proximity."""
    rows = []
    for w in sorted(words, key=lambda t: (round(t[1], 1), t[0])):
        if rows and abs(w[1] - rows[-1][0]) <= ytol:
            rows[-1][1].append(w)
        else:
            rows.append((w[1], [w]))
            rows[-1] = [w[1], [w]]
    return [sorted(r[1], key=lambda t: t[0]) for r in rows]


# A journal sets "135 ± 8" with the error term wrapped onto its own line often enough to matter:
# validation against ChEMBL caught `135 ± 8` arriving as the single number 1358, which is a
# hundredfold error in a potency and silently plausible. A line that is only an uncertainty
# belongs to the line above it.
CONT = re.compile(r'^[±\s]*(?:\+/-)?[\s]*\d*(?:[.,]\d+)?[\s]*$')


def merge_continuations(rws):
    """Fold a row that carries nothing but an uncertainty into its predecessor."""
    out = []
    for r in rws:
        txt = ' '.join(w[4] for w in r).strip()
        if out and txt and ('±' in txt or '+/-' in txt) and CONT.match(txt):
            out[-1] = sorted(out[-1] + r, key=lambda t: t[0])
        else:
            out.append(list(r))
    return out


# Which column holds the label ChEMBL keys on. A table reading
# "entry | compound | R1 | R2 | IC50" has TWO integer columns, and the authors' compound number --
# the one ChEMBL stores in compound_records.compound_key -- is the second. Taking the first cost
# 121 rows on one paper in validation, every one of them looking perfectly well-formed.
LABEL_HDR = re.compile(r'^(compd|compound|cpd|cmpd|cmp|example|ex)\b', re.I)
WEAK_LABEL_HDR = re.compile(r'^(entry|no\.?|num|#|sr\.?|s\.?\s*no)\b', re.I)


def label_column(rows):
    """Index of the column whose header names a compound, else None."""
    for r in rows[:6]:
        strong = [i for i, c in enumerate(r) if LABEL_HDR.match((c or '').strip())]
        if strong:
            return strong[0]
    for r in rows[:6]:
        weak = [i for i, c in enumerate(r) if WEAK_LABEL_HDR.match((c or '').strip())]
        if weak:
            # a weak header is only trustworthy when no compound column sits beside it
            return weak[0]
    return None


def gutters(rows, x0, x1, step=3.0, min_blank=0.90):
    """x positions blank in >= min_blank of rows -> column boundaries."""
    if not rows:
        return []
    import math
    n = int(math.ceil((x1 - x0) / step))
    blank = [0] * max(1, n)
    for r in rows:
        occ = [False] * max(1, n)
        for w in r:
            a = max(0, int((w[0] - x0) / step))
            b = min(n - 1, int((w[2] - x0) / step))
            for i in range(a, b + 1):
                occ[i] = True
        for i in range(n):
            if not occ[i]:
                blank[i] += 1
    need = min_blank * len(rows)
    runs, cur = [], None
    for i in range(n):
        if blank[i] >= need:
            cur = [i, i] if cur is None else [cur[0], i]
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    # a boundary is the MIDDLE of a blank run at least 2 steps wide (~6pt of white)
    return [x0 + (a + b) / 2.0 * step for a, b in runs if (b - a) >= 1]


def cells(row, bounds):
    if not bounds:
        return [' '.join(w[4] for w in row)]
    out = [[] for _ in range(len(bounds) + 1)]
    for w in row:
        mid = (w[0] + w[2]) / 2.0
        k = 0
        while k < len(bounds) and mid > bounds[k]:
            k += 1
        out[k].append(w[4])
    return [' '.join(c).strip() for c in out]


def row_label(cells, lab_col):
    """The compound label for this row: the header's column when we found one, else the first
    label-shaped cell. Positional lookup is what makes an `entry`/`compound` pair unambiguous."""
    if lab_col is not None and lab_col < len(cells):
        c = (cells[lab_col] or '').strip()
        if LABEL.match(c):
            return c
    return next((c.strip() for c in list(cells)[:2] if c and LABEL.match(c.strip())), None)


def split_side_by_side(tab):
    """A wide table that is really TWO tables printed beside each other -> split it.

    ChEMBL validation left a residue of disagreements concentrated in a single paper, whose
    Table 4 is set as two half-tables side by side under one full-width caption. Read as one
    table it has 23 columns and its header row repeats ("compd series A B C ... compd series
    A B C ..."), so every right-hand compound was pairing with a left-hand potency. The repeat
    in the header is the signal, and the split point is where it recurs.
    """
    hdr_i = None
    for i, r in enumerate(tab[:6]):
        if sum(1 for c in r if LABEL_HDR.match((c or '').strip())) >= 2:
            hdr_i = i
            break
    if hdr_i is None:
        return [tab]
    pos = [j for j, c in enumerate(tab[hdr_i]) if LABEL_HDR.match((c or '').strip())]
    cut = pos[1]
    left = [r[:cut] for r in tab]
    right = [r[cut:] for r in tab]
    return [left, right]


def header_block(rows):
    """(index of the row holding the potency word, index of the last header row).

    A journal SAR table's header is usually two or three rows: a spanning endpoint line
    ("Ki (nM)        or % at 1 uM") over a line of per-target labels ("hA1 hA2A hA2B hA3").
    Both are needed -- the first says what was measured, the second says against what.
    """
    pot_i = None
    for i, r in enumerate(rows[:6]):
        if any(POTENCY_HDR.search(c or '') for c in r):
            pot_i = i
            break
    if pot_i is None:
        return None, None
    # the last header row is the final row before the body, i.e. before the first row whose
    # label cell is compound-shaped
    last = pot_i
    for j in range(pot_i + 1, min(pot_i + 4, len(rows))):
        if any(LABEL.match((c or '').strip()) for c in rows[j][:3]):
            break
        last = j
    return pot_i, last


def value_columns(rows):
    """-> {column index: endpoint label}, for every column that holds measurements.

    WHY THIS REPLACED HEADER-MATCHING. The first version called a column a potency column when
    its own header cell contained a potency word, which is wrong whenever the endpoint is a
    SPANNING header. On an adenosine-receptor table reading

        |      |     |    |    |   Ki (nM)   | or % at 1 uM |
        | Cpd  | R4  | R6 | R2 | hA1  | hA2A | hA2B | hA3   |
        | 19a  | Ph  | Ph | Me | 9.14 | 711  | 14%  | 2%    |

    the cell holding "Ki (nM)" lands over hA2A, so the extractor emitted 711 -- the off-target
    value -- as 19a's potency and dropped the 9.14 that the paper's whole selectivity argument
    rests on. An extractor caught it; ChEMBL validation could not, because ChEMBL holds hA1, hA2A,
    hA2B and hA3 activities for 19a and the comparison accepted a match against any of them.

    So columns are identified by their CONTENT -- a column whose body cells are mostly numeric is
    a measurement column -- and the endpoint label is composed from every header row above it, so
    "Ki (nM) / hA1" and "Ki (nM) / hA2A" stay distinct. Every such column is emitted; choosing one
    is the consumer's job and it cannot choose what it never received.
    """
    pot_i, last_i = header_block(rows)
    if pot_i is None:
        return {}
    body = rows[last_i + 1:]
    if not body:
        return {}
    ncol = max((len(r) for r in rows), default=0)
    out = {}
    for j in range(ncol):
        vals = [(r[j] or '').strip() for r in body if j < len(r)]
        nonempty = [v for v in vals if v]
        if len(nonempty) < 2:
            continue
        numeric = sum(1 for v in nonempty if VALUE.match(v.replace(' ', '')))
        if numeric < 0.6 * len(nonempty):
            continue
        # a column of compound labels is numeric too -- exclude the label column itself
        if all(LABEL.match(v) for v in nonempty[:4]):
            continue
        parts = []
        for i in range(pot_i, last_i + 1):
            c = (rows[i][j] or '').strip() if j < len(rows[i]) else ''
            if c:
                parts.append(c)
        # inherit the spanning endpoint from the nearest non-empty cell to the LEFT on the
        # potency row, which is how a spanning header is laid out
        if not any(POTENCY_HDR.search(p) for p in parts):
            for k in range(j, -1, -1):
                c = (rows[pot_i][k] or '').strip() if k < len(rows[pot_i]) else ''
                if c and POTENCY_HDR.search(c):
                    parts.insert(0, c)
                    break
        lab = ' / '.join(parts) if parts else ''
        out[j] = lab or 'unlabelled column %d' % j
    return out


def potency_columns(rows):
    """Column indices whose header names a potency endpoint.

    Accepting ANY numeric cell as the value makes validation lenient and the output unusable: a
    row reading "28 | 2 | 5500" agrees with ChEMBL's 5500 only by luck, and the `2` it offered
    first was a ring-size column. ChEMBL comparison showed this is the dominant residual error, so
    the endpoint column is named explicitly and the value is read from there.

    A header may wrap across two lines ("PfPK6 IC50" over "(nM)"), so the header text of a column
    is every header-row cell in it, joined.
    """
    hdr_rows = []
    for i, r in enumerate(rows[:6]):
        if any(POTENCY_HDR.search(c or '') for c in r):
            hdr_rows = rows[max(0, i - 1):i + 2]
            break
    if not hdr_rows:
        return []
    ncol = max(len(r) for r in hdr_rows)
    cols = []
    for j in range(ncol):
        txt = ' '.join((r[j] or '') for r in hdr_rows if j < len(r))
        if POTENCY_HDR.search(txt):
            cols.append(j)
    return cols


# "9.14 ± 2.21" is one measurement; "3 5.4" is two cells that lost their gutter. An extractor
# reported the second case, and a merged pair of numbers is indistinguishable from a real value
# once it is a string, so it is flagged rather than guessed at.
MERGED = re.compile(r'^\s*\d+(?:[.,]\d+)?\s+\d+(?:[.,]\d+)?\s*$')


def row_pairs(rows, lab_col, val_cols):
    """One record per (compound, measurement column), carrying the composed endpoint label.

    EVERY measurement column is emitted, not one. A multi-target table holds the primary potency
    and several off-target columns, and nothing in the table says which the reader wants: the
    paper's text does. Emitting one column forced that choice at extraction time and got it wrong
    -- see value_columns() -- so the choice is handed to the consumer with the target named.
    """
    _pot_i, last_i = header_block(rows)
    out = []
    for r in (rows[last_i + 1:] if last_i is not None else rows):
        lab = row_label(r, lab_col)
        if not lab:
            continue
        for j, endpoint in sorted(val_cols.items()):
            if j >= len(r):
                continue
            v = (r[j] or '').strip()
            if not v or not VALUE.match(v.replace(' ', '')):
                continue
            rec = {'label': lab, 'endpoint': endpoint, 'value': v, 'col': j}
            if MERGED.match(v):
                rec['suspect'] = 'two numbers in one cell: a column gutter was missed'
            out.append(rec)
    return out


def grade(rows, lab_col=None):
    hdr = None
    for i, r in enumerate(rows[:5]):
        if any(POTENCY_HDR.search(c or '') for c in r):
            hdr = i
            break
    body = rows[hdr + 1:] if hdr is not None else rows
    pairable, ex = 0, []
    for r in body:
        lab = row_label(r, lab_col)
        if not lab:
            continue
        cs = [c.strip() for c in r if c and c.strip() and c.strip() != lab]
        vals = [c for c in cs if VALUE.match(c.replace(' ', ''))]
        if vals:
            pairable += 1
            if len(ex) < 2:
                ex.append('%s -> %s' % (lab, ' | '.join(vals[:3])))
    return pairable, (hdr is not None), ex


def extract(path, verbose=False):
    import fitz
    doc = fitz.open(path)
    out = []
    for pno, page in enumerate(doc):
        txt = page.get_text()
        if not CAPTION.search(txt):
            continue
        words = page.get_text('words')
        if not words:
            continue
        R = page.rect
        # every caption on the page, in reading order
        caps = []
        for b in page.get_text('blocks'):
            m = CAPTION.search(b[4] or '')
            if m:
                caps.append((b[1], b[3], int(m.group(1)), b[0], b[2]))
        caps.sort()
        for i, (cy0, cy1, num, cx0, cx1) in enumerate(caps):
            # the region runs from just under the caption to the next structural element
            ylim = R.y1
            for b in page.get_text('blocks'):
                if b[1] > cy1 + 2 and ENDER.search(b[4] or ''):
                    ylim = min(ylim, b[1])
            # width: does the caption itself span the page? then read full width
            full = (cx1 - cx0) > 0.55 * (R.x1 - R.x0)
            if full:
                xa, xb = R.x0, R.x1
            else:
                mid = (R.x0 + R.x1) / 2.0
                xa, xb = (R.x0, mid) if cx0 < mid else (mid, R.x1)
            reg = [w for w in words if cy1 - 1 <= w[1] and w[3] <= ylim and
                   w[0] >= xa - 2 and w[2] <= xb + 2]
            if len(reg) < 12:
                continue
            rws = merge_continuations(rows_from_words(reg))
            bounds = gutters(rws, xa, xb)
            tab = [cells(r, bounds) for r in rws]
            for half_i, half in enumerate(split_side_by_side(tab)):
                lab_col = label_column(half)
                val_cols = value_columns(half)
                pairs = row_pairs(half, lab_col, val_cols)
                pairable, has_hdr, ex = grade(half, lab_col)
                out.append({'page': pno + 1, 'table': num, 'full_width': full,
                            'half': half_i,
                            'n_rows': len(half),
                            'n_cols': max((len(r) for r in half), default=0),
                            'label_col': lab_col, 'value_cols': val_cols,
                            'pairs': pairs, 'n_pairs': len(pairs),
                            'rows_pairable': pairable, 'has_potency_header': has_hdr,
                            'examples': ex, 'rows': half})
            if verbose:
                print('  p%-3d Table %-3s %-5s rows %3d cols %2d | pairable %3d | %s'
                      % (pno + 1, num, 'full' if full else 'col', len(tab),
                         len(bounds) + 1, pairable, '; '.join(ex) or '-'))
    announced = set()
    for page in doc:
        announced |= {int(m.group(1)) for m in CAPTION.finditer(page.get_text())}
    return {'path': os.path.basename(path), 'regions': out,
            'tables_announced': len(announced),
            'regions_built': len(out),
            'rows_pairable': sum(r['rows_pairable'] for r in out),
            'n_pairs': sum(r['n_pairs'] for r in out),
            'with_header': sum(1 for r in out if r['has_potency_header'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf')
    ap.add_argument('--list', dest='lst')
    ap.add_argument('--json', dest='out')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    paths = [a.pdf] if a.pdf else [x.strip() for x in open(os.path.expanduser(a.lst)) if x.strip()]

    res = []
    for p in paths:
        p = os.path.expanduser(p)
        if not os.path.exists(p):
            print('MISSING %s' % p, file=sys.stderr)
            continue
        try:
            r = extract(p, verbose=a.verbose or bool(a.pdf))
        except Exception as e:                                   # noqa: BLE001
            print('FAILED %s: %s' % (os.path.basename(p), e), file=sys.stderr)
            continue
        res.append(r)
        if a.report:
            print('%-44s regions %3d/%-2d  hdr %2d  pairable %4d  ENDPOINT PAIRS %4d'
                  % (r['path'].split('__')[0][:44], r['regions_built'],
                     r['tables_announced'], r['with_header'], r['rows_pairable'],
                     r['n_pairs']))
    if res:
        print('\n%d papers | %d pairable rows | %d label->endpoint->value triples | '
              'papers with >=1 triple: %d of %d'
              % (len(res), sum(r['rows_pairable'] for r in res),
                 sum(r['n_pairs'] for r in res),
                 sum(1 for r in res if r['n_pairs']), len(res)))
    if a.out:
        with open(os.path.expanduser(a.out), 'w') as fh:
            json.dump(res, fh, indent=1)
        print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
