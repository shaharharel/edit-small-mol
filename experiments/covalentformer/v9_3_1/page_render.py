#!/usr/bin/env python3
"""On-demand rendered-page access for v9 packets, plus a detector for the two table-loss classes.

WHY THIS EXISTS. The blinded 200-pair audit produced one finding every one of ten independent
auditors reached on its own: the key activity table of a large minority of papers never reaches
the extraction packet at all. The packet ships the caption and the footnote and nothing else, and
the extractor -- having no numbers -- takes `observed_direction` from the authors' prose. **15 of
the 200 audited records carry a wrong direction, two of them outright reversals, and every one of
them sits on a paper where an auditor recovered the table by rendering the page.** So this is not
a yield defect, it is a correctness defect: the lost tables cause wrong science.

WHAT THIS IS NOT. It is not an OCR reconstruction pipeline and must not become one. Nothing here
parses pixels into cells or writes a number into a packet. It does three things:

  1. PROFILES a page the way a09 instrumented doc_13917 p.6 -- embedded-image count, vector
     drawing-object count, text-character count -- and classifies the loss.
  2. RENDERS a named page at a chosen dpi and caches the PNG, so the original publication is
     preserved as visual evidence and a reader can check the printed table.
  3. ANNOTATES the packet with a render directive, so a packet says "Table 3 is image-only,
     render page 3" rather than shipping a caption with no rows.

THE TWO LOSS MECHANISMS, both confirmed with instrumentation during the audit:

  RASTER. The table body is an embedded image. `pdftotext`, PyMuPDF's text layer and any
  downstream repair see nothing. Six auditors recovered these at 170-400 dpi.

  VECTOR. The table body is drawn as vector paths with the glyphs as drawing objects. a06 found
  apcin's (doc_121876) Table 1 is a pure vector table with ZERO embedded images; a09 instrumented
  doc_13917 p.6 and measured **0 embedded images, 1,073 vector drawing objects, 1,102 text
  characters**, with a text search for "1.4" returning nothing. This module reproduces both
  measurements exactly (see tests/test_v9_3_1_render.py). No text extractor and no OCR reaches
  vector glyphs -- there is no raster to OCR. Rendering works because it flattens them to pixels.

THE DETECTOR IS A CONJUNCTION, and that is deliberate. Neither geometric signal is sufficient on
its own, measured over the 100-packet cohort:
  - image fraction alone false-positives: doc_97455 T4 (0.299), doc_113700 T4 (0.395) and
    doc_126343 T7 (0.49) are figure-rich pages whose tables DID come through as text;
  - drawing count alone false-positives: doc_126343 T3 (251 objects, 51 usable rows),
    doc_13344 T5 (308) and doc_122084 T1 (373) likewise came through.
So a table is reported lost only when its BODY IS ABSENT FROM THE PACKET, and the geometry is then
used to say WHICH mechanism lost it and therefore what to do about it. A caption with a usable
grid behind it is never flagged however much ink is on the page.

"BODY ABSENT" is not `classification != usable` either. doc_121876's Table 1 ships a 15-row object
the classifier calls `usable` whose cells are the ACS download watermark set vertically in the
margin ("pubs.acs.org/...", "by", "BAR-ILAN", "14", "November") plus the footnote. So the test is
on content: a data table has value cells and label cells, and a caption-plus-footnote stub has
neither.

    # profile a page the way the audit did
    python page_render.py --profile <paper.pdf> --pages 6

    # render page 6 at 200 dpi into the cache, print the path
    python page_render.py --render <paper.pdf> --page 6 --dpi 200

    # diagnose one packet: which announced tables are lost, and by which mechanism
    python page_render.py --diagnose data/v9_3_run_tasks/doc_13917.json

    # scan a whole cohort, write the report, and pre-render every lost table's page
    python page_render.py --scan data/v9_3_run_tasks \
        --out data/v9_3_1/render/table_loss_report.json --render-lost
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import packet_repair as pr                                             # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
PDF_ROOTS = ('~/Documents/github/paper_extract',
             os.path.join(REPO, 'data', 'v9_3_run', 'pdfs_fresh'))
CACHE_DIR = os.path.join(REPO, 'data', 'v9_3_1', 'render')

# --- thresholds. Every one is a measurement over the 100-packet v9.3 run cohort, not a guess. ---
# The raster floor: the lost raster tables measured 0.38-0.93 image fraction over their region and
# the lowest was doc_72701 T1 at 0.38. 0.20 sits well below that and still above every
# text-present region's incidental figure overlap that matters, because the conjunction with
# body-absence carries the decision.
IMG_FRAC_RASTER = 0.20
# The vector floor: the lost vector tables measured 136-1,692 drawing objects in-region
# (doc_124288 T3 136, T2 476, T5 563, T6 660; doc_129493 T2 277, T1 333; doc_126343 T1 288;
# doc_13917 T2 1,073; doc_124288 T4 1,638; doc_121876 T1 1,692). 60 is below the lowest and a
# text-only table region carries single digits (doc_13917 T1: 3, doc_57816 T18: 1).
N_DRAWINGS_VECTOR = 60
# A data table's body is DATA ROWS: rows that pair a compound label with numbers. That is what an
# extractor reads an activity table for, and it is the statistic that separates the two classes
# cleanly. Measured over 33 tables the audit named as lost and 49 it read successfully: the lost
# tables carry 0 data rows in 32 of 33 cases (the 33rd carries 2), while a table whose grid came
# through carries up to 70. Bare token counts do NOT separate them -- doc_121876's "usable"
# 15-row object scores 34 numeric tokens because the ACS download watermark, set vertically in
# the margin, reaches the grid as cells and its URL ("article-pdf/13/2/188/3904506/...") is all
# digits. Watermark cells are therefore dropped before anything is counted.
MIN_DATA_ROWS = 2
DEFAULT_DPI = 200          # inside the 170-400 dpi band in which six auditors read every value

# A FIGURE caption. A-13/A-29: doc_128818's Fig. 3 ("Design strategy for compound AK-1 to
# AK-14") holds AV-2's structure AND its hAChE/hBChE/hBACE-1 values, and the packet dropped it --
# the record states "the structure of AV-2 appears nowhere", which is true of the text and false
# of the paper. One rendered figure turned an unverifiable identity into a verified one with a
# complete two-endpoint outcome. So figure regions are inventoried too, as EVIDENCE POINTERS and
# never as loss claims: a figure is a picture by construction, and calling every figure "lost"
# would say nothing.
FIG_CAPTION_LINE = re.compile(r'^[ \t]*(?:Figure|Fig\.)[ \t]*(\d{1,2})\b')

# A numeric cell as it is printed in an activity table. Deliberately looser than packet_repair's
# VALUE_CELL (which also gates units) because here it only has to separate data from prose.
NUM_CELL = re.compile(r'^[<>~≥≤(]?\s*\d+(?:[.,]\d+)?\s*\)?$')
# A numeric token wherever it sits inside a cell. Requires a digit run that is not glued to a
# letter, so "IC50" and "C29H27N5O6" do not count as data while "4.6", ".083" and "1200" do.
NUM_TOKEN = re.compile(r'(?<![A-Za-z0-9.])\d+(?:[.,]\d+)?(?![A-Za-z0-9])')
# A row whose gutters collapsed still opens with its compound label: "12b 4.6 230 >1000".
ROW_LABEL = re.compile(r'^\s*\(?\s*(\d{1,3}[a-zA-Z]{0,2}|[IVX]{1,5})\s*\)?[.,:]?\s')


# ---------------------------------------------------------------------------------------------
# PDF location
# ---------------------------------------------------------------------------------------------

_INDEX = None


def pdf_index(roots=PDF_ROOTS, refresh=False):
    """basename -> path over the PDF roots. Thin wrapper on packet_repair.index_pdfs; cached."""
    global _INDEX
    if _INDEX is None or refresh:
        idx = {}
        for r in roots:
            idx.update(pr.index_pdfs(r))
        _INDEX = idx
    return _INDEX


def resolve_pdf(task, roots=PDF_ROOTS):
    """A packet stores `source_pdf` as a bare basename. -> absolute path, or None."""
    name = task.get('source_pdf')
    if not name:
        return None
    if os.path.isabs(name) and os.path.exists(name):
        return name
    return pdf_index(roots).get(os.path.basename(name))


# ---------------------------------------------------------------------------------------------
# 1. PAGE PROFILE  -- exactly the three counts a09 used to characterise doc_13917 p.6
# ---------------------------------------------------------------------------------------------

def page_profile(page):
    """-> {page, n_images, image_area_frac, n_drawings, n_chars, n_words, loss_class}.

    `loss_class` describes the PAGE, not any one table: it is the cheap triage signal, and the
    per-table decision is made by diagnose() which also knows what reached the packet.
    """
    txt = page.get_text()
    try:
        drawings = page.get_drawings()
    except Exception:                                                  # noqa: BLE001
        drawings = []
    boxes = pr.image_boxes(page)
    R = page.rect
    area = max(1.0, R.width * R.height)
    img_area = sum(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) for b in boxes)
    n_chars = len(txt)
    frac = min(1.0, img_area / area)
    if n_chars >= 2000:
        cls = 'text'
    elif frac >= IMG_FRAC_RASTER and len(boxes):
        cls = 'raster_heavy'
    elif len(drawings) >= N_DRAWINGS_VECTOR:
        cls = 'vector_heavy'
    elif n_chars == 0:
        cls = 'empty'
    else:
        cls = 'sparse'
    return {'page': page.number + 1, 'n_images': len(boxes),
            'image_area_frac': round(frac, 4), 'n_drawings': len(drawings),
            'n_chars': n_chars, 'n_words': len(txt.split()), 'loss_class': cls}


def profile_pdf(path, pages=None):
    """-> [page_profile]. `pages` is a 1-based iterable; None means every page."""
    import fitz
    want = set(pages) if pages else None
    doc = fitz.open(path)
    try:
        return [page_profile(pg) for pg in doc
                if want is None or (pg.number + 1) in want]
    finally:
        doc.close()


# ---------------------------------------------------------------------------------------------
# 2. TABLE REGIONS  -- caption geometry, reusing packet_repair's caption/column machinery
# ---------------------------------------------------------------------------------------------

def _region_bounds(page, cap, blocks):
    """The band a caption's table occupies: its own column (or the full width), down to the next
    float caption below it in that band. Same shape as recover_tables', kept separate because
    this one must not depend on a grid being buildable."""
    cy0, cy1, num, cx0, cx1, cont = cap
    R = page.rect
    mid = (R.x0 + R.x1) / 2.0
    cap_full = (cx1 - cx0) > 0.55 * (R.x1 - R.x0)
    if cap_full:
        xa, xb = R.x0, R.x1
    elif (cx0 + cx1) / 2 < mid:
        xa, xb = R.x0, mid
    else:
        xa, xb = mid, R.x1
    ylim = R.y1 - 36
    for (by0, bx0, bx1, _by1, btxt) in blocks:
        if by0 <= cy1 + 2:
            continue
        if not (xa - 2 <= (bx0 + bx1) / 2 <= xb + 2):
            continue
        first = [ln for ln in btxt.split('\n') if ln.strip()]
        if first and pr.ENDER_LINE.match(first[0]):
            ylim = min(ylim, by0)
            break
    return xa, xb, cy1, ylim, cap_full


#: A figure CAPTION that announces measured data. The page-level test alone produced a false
#: negative on doc_49806, whose Figure 2 -- "Structure and biological profile of initial discovery
#: lead 4" -- holds four IC50 values that appear NOWHERE else in the paper, on a page classified
#: `text` because it also carries 4,905 characters of prose. A figure does not have to sit on a
#: raster-heavy page to hide the only copy of a number; it only has to BE raster. Matching the
#: caption catches that, and it is the caption the authors wrote to say what the figure contains.
_FIG_CAPTION_CARRIES_DATA = re.compile(
    r'\b(biological|pharmacological|activity|potency|selectivity|inhibition|efficacy|'
    r'dose[- ]response|concentration[- ]response|time[- ]cours|pharmacokinetic|exposure|'
    r'biomarker|SAR|structure[-\s]activity)\b|\b(IC\s?50|EC\s?50|GI\s?50|K\s?[id]|'
    r'Ki|Kd|pIC|MIC|%\s*inhibition)\b',
    re.I)


def figure_regions(path):
    """Figure captions with the profile of the page they sit on. -> [{figure, page, title, ...}].

    Not a loss claim. `carries_values_risk` marks the pages where a figure could be hiding
    printed data -- raster- or vector-heavy pages with little text -- so that a packet with no
    value for a compound can point a reader at them instead of leaving the extractor to conclude
    the data does not exist.
    """
    import fitz
    doc = fitz.open(path)
    out = []
    try:
        for page in doc:
            prof = page_profile(page)
            for b in page.get_text('blocks'):
                if (b[6] if len(b) > 6 else 0) != 0:
                    continue
                lines = [ln for ln in (b[4] or '').split('\n') if ln.strip()]
                for ln in lines[:2]:
                    m = FIG_CAPTION_LINE.match(ln)
                    if not m:
                        continue
                    out.append({
                        'figure': m.group(1), 'page': page.number + 1,
                        'title': re.sub(r'\s+', ' ', ln).strip()[:160],
                        'page_profile': {k: prof[k] for k in
                                         ('n_images', 'image_area_frac', 'n_drawings',
                                          'n_chars', 'loss_class')},
                        # Two independent routes to the same warning, deliberately OR-ed.
                        # page_risk: the whole page is raster/vector, so anything on it is at
                        #   risk -- the original rule, unchanged.
                        # caption_risk: this figure's own caption announces measured data AND
                        #   the page carries image or drawing content for it to be printed in.
                        #   Requiring the image/drawing keeps a purely textual caption from
                        #   firing; dropping the page-level text test is the actual fix.
                        'carries_values_risk': bool(
                            prof['loss_class'] in ('raster_heavy', 'vector_heavy')
                            or (_FIG_CAPTION_CARRIES_DATA.search(ln or '')
                                and (prof['n_images'] or prof['n_drawings']))),
                        'values_risk_basis': (
                            'page_%s' % prof['loss_class']
                            if prof['loss_class'] in ('raster_heavy', 'vector_heavy')
                            else ('figure_caption_announces_data'
                                  if (_FIG_CAPTION_CARRIES_DATA.search(ln or '')
                                      and (prof['n_images'] or prof['n_drawings']))
                                  else 'none')),
                    })
                    break
    finally:
        doc.close()
    return out


def table_regions(path):
    """Every table caption in the PDF with the geometry of the region under it.

    -> [{table, table_number, page, full_width, continuation, n_words, n_value_words,
         n_drawings, image_area_frac, region_height}]
    """
    import fitz
    doc = fitz.open(path)
    out = []
    try:
        for page in doc:
            caps = pr.caption_blocks(page)
            if not caps:
                continue
            words = page.get_text('words')
            try:
                drawings = page.get_drawings()
            except Exception:                                          # noqa: BLE001
                drawings = []
            boxes = pr.image_boxes(page)
            blocks = [(b[1], b[0], b[2], b[3], (b[4] or '')) for b in page.get_text('blocks')]
            for cap in caps:
                xa, xb, y0, y1, cap_full = _region_bounds(page, cap, blocks)

                def inside(bx0, by0, bx1, by1, xa=xa, xb=xb, y0=y0, y1=y1):
                    return by0 > y0 - 1 and by1 < y1 + 1 and xa - 2 <= (bx0 + bx1) / 2 <= xb + 2

                reg = [w for w in words if inside(*w[:4])]
                nvals = sum(1 for w in reg if NUM_CELL.match((w[4] or '').strip()))
                ndraw = sum(1 for d in drawings if inside(*d['rect']))
                iarea = sum(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
                            for b in boxes if inside(*b))
                area = max(1.0, (xb - xa) * max(1.0, y1 - y0))
                num = cap[2]
                out.append({'table': num,
                            'table_number': int(num) if num.isdigit() else pr.roman_to_int(num),
                            'page': page.number + 1,
                            'full_width': cap_full,
                            'continuation': bool(cap[5]),
                            'n_words': len(reg),
                            'n_value_words': nvals,
                            'n_drawings': ndraw,
                            'image_area_frac': round(min(1.0, iarea / area), 4),
                            'region_height': round(y1 - y0, 1)})
    finally:
        doc.close()
    return out


# ---------------------------------------------------------------------------------------------
# 3. WHAT REACHED THE PACKET
# ---------------------------------------------------------------------------------------------

def _body_stats(rows):
    """-> (n_value_tokens, n_label_cells, n_data_rows) over a shipped table's rows.

    Counting whole CELLS as numeric was a measured regression: a real activity cell is
    "4.6 +- 0.3", "1.2 (0.8-1.9)" or "0.083 (n = 3)", so a whole-cell numeric match scored
    doc_10058's 31-row Table I at ZERO value cells and the detector called a table that is
    plainly present lost. Numeric TOKENS inside the cells are what count.

    `n_data_rows` is the decisive statistic and the reason the other two are reported but not
    gated on: a DATA ROW pairs a compound label with numbers, either as separate cells (an intact
    grid) or glued into one cell (a grid whose gutters collapsed, which is a different defect and
    still readable). A caption-plus-footnote stub has none, however many digits its footnote and
    the download watermark contribute.
    """
    nv = nl = nd = 0
    for row in rows or []:
        cells = [(c or '').strip() for c in row]
        cells = [c for c in cells if c and not pr.WATERMARK_CELL.match(c)]
        if not cells:
            continue
        rl = sum(1 for c in cells if pr.LABEL_CELL.match(c))
        rv = sum(len(NUM_TOKEN.findall(c)) for c in cells if not pr.LABEL_CELL.match(c))
        nl += rl
        nv += rv
        if (rl and rv) or (ROW_LABEL.match(' '.join(cells)) and rv >= 2):
            nd += 1
    return nv, nl, nd


def packet_table_inventory(task):
    """-> {table_number_text: {objects, n_value_tokens, n_label_cells, n_data_rows, body_present}}

    A packet may ship several objects under one number (continuation halves, side-by-side splits),
    so the body test is on their union.
    """
    inv = {}
    for tb in (task.get('tables') or []):
        key = str(tb.get('table'))
        e = inv.setdefault(key, {'objects': [], 'n_value_tokens': 0, 'n_label_cells': 0,
                                 'n_data_rows': 0})
        nv, nl, nd = _body_stats(tb.get('rows'))
        e['objects'].append({'classification': tb.get('classification'),
                             'n_rows': tb.get('n_rows'), 'half': tb.get('half'),
                             'source': tb.get('source'),
                             'n_value_tokens': nv, 'n_label_cells': nl, 'n_data_rows': nd})
        e['n_value_tokens'] += nv
        e['n_label_cells'] += nl
        e['n_data_rows'] += nd
    for e in inv.values():
        e['body_present'] = e['n_data_rows'] >= MIN_DATA_ROWS
    return inv


# ---------------------------------------------------------------------------------------------
# 4. THE DETECTOR
# ---------------------------------------------------------------------------------------------

def classify_region_loss(region):
    """Which mechanism lost a table whose body is absent from the packet. -> (class, why).

    `inconclusive` is NOT a loss claim and deliberately raises no render directive. Measured on
    the 100-packet cohort, that bucket is dominated by TRANSPOSED property tables -- one row per
    endpoint and one column per compound, "ERK1 IC50 (nM) | 2.75 +- 0.35" -- whose data did reach
    the packet but whose rows do not open with a compound label, so the data-row test cannot see
    them. Calling those lost would put a render directive on a table an extractor can already
    read, so the detector claims a loss only where the PDF's own geometry explains it. The
    residual is reported, counted and left as a recorded, deferred defect of the body test.
    """
    if region['region_height'] < 20:
        return 'inconclusive', ('the caption sits at the foot of its column with no region below '
                                'it: the body is printed on the next page or column and this '
                                'caption is not the place to judge it')
    if region['image_area_frac'] >= IMG_FRAC_RASTER:
        return 'raster', ('table body is an embedded image covering %.0f%% of the region; no text '
                          'extractor reaches it' % (100 * region['image_area_frac']))
    if region['n_drawings'] >= N_DRAWINGS_VECTOR:
        return 'vector', ('table body is drawn as %d vector objects with %d text words in the '
                          'region; neither pdftotext nor OCR reaches vector glyphs'
                          % (region['n_drawings'], region['n_words']))
    return 'inconclusive', ('no raster and no vector signature (%d drawings, %.2f image '
                            'fraction); the body-row test found no labelled data row, which on '
                            'this cohort usually means a TRANSPOSED property table whose data is '
                            'present -- not a lost table'
                            % (region['n_drawings'], region['image_area_frac']))


def diagnose(task, pdf_path=None, roots=PDF_ROOTS):
    """Per announced table: did its body reach the packet, and if not, which mechanism lost it.

    -> {'task_id', 'source_pdf', 'tables': [...], 'render_directives': [...], 'summary': {...}}
    """
    pdf_path = pdf_path or resolve_pdf(task, roots)
    if not pdf_path:
        return {'task_id': task.get('task_id'), 'error': 'source PDF not found',
                'source_pdf': task.get('source_pdf'), 'tables': [], 'render_directives': [],
                'summary': {'n_announced': 0, 'n_lost': 0, 'n_raster': 0, 'n_vector': 0,
                            'n_unexplained': 0}}
    inv = packet_table_inventory(task)
    regions = table_regions(pdf_path)
    # A continuation caption shares its number with the table it continues: judge the number once,
    # on the region that is not a continuation, so "Table 2 (continued)" does not double-count.
    by_num = collections.OrderedDict()
    for r in regions:
        by_num.setdefault(r['table'], []).append(r)
    tables, directives = [], []
    for num, regs in by_num.items():
        primary = min(regs, key=lambda r: (r['continuation'], -r['region_height']))
        e = inv.get(num)
        present = bool(e and e['body_present'])
        rec = {'table': num, 'page': primary['page'],
               'pages': sorted({r['page'] for r in regs}),
               'in_packet': bool(e),
               'body_present': present,
               'n_data_rows_in_packet': (e or {}).get('n_data_rows', 0),
               'n_value_tokens_in_packet': (e or {}).get('n_value_tokens', 0),
               'n_label_cells_in_packet': (e or {}).get('n_label_cells', 0),
               'packet_objects': (e or {}).get('objects', []),
               'region': {k: primary[k] for k in
                          ('n_words', 'n_value_words', 'n_drawings', 'image_area_frac',
                           'region_height', 'full_width')}}
        if present:
            rec['loss_class'] = 'none'
            rec['why'] = ''
            rec['lost'] = False
        else:
            rec['loss_class'], rec['why'] = classify_region_loss(primary)
            rec['lost'] = rec['loss_class'] in ('raster', 'vector')
        if rec['lost']:
            directives.append({
                'table': num, 'page': primary['page'], 'loss_class': rec['loss_class'],
                'dpi': DEFAULT_DPI,
                'directive': ('Table %s did not reach this packet as data (%s-only in the source '
                              'PDF). Render page %d of the source PDF and read the printed table; '
                              'do NOT infer the outcome direction from prose -- if you cannot '
                              'render it, record the outcome as unverifiable.'
                              % (num, rec['loss_class'], primary['page']))})
        tables.append(rec)
    summary = {'n_announced': len(tables),
               'n_body_present': sum(1 for t in tables if t['body_present']),
               'n_lost': sum(1 for t in tables if t['lost']),
               'n_raster': sum(1 for t in tables if t['loss_class'] == 'raster'),
               'n_vector': sum(1 for t in tables if t['loss_class'] == 'vector'),
               'n_inconclusive': sum(1 for t in tables if t['loss_class'] == 'inconclusive')}
    figs = figure_regions(pdf_path)
    risky = [f for f in figs if f['carries_values_risk']]
    summary['n_figures'] = len(figs)
    summary['n_figure_pages_that_could_hide_values'] = len({f['page'] for f in risky})
    return {'task_id': task.get('task_id'), 'doc_id': task.get('doc_id'),
            'source_pdf': task.get('source_pdf'), 'pdf_path': pdf_path,
            'tables': tables, 'figures': figs, 'render_directives': directives,
            'summary': summary}


# ---------------------------------------------------------------------------------------------
# 5. RENDERING, CACHED
# ---------------------------------------------------------------------------------------------

def _doc_key(pdf_path, task=None):
    if task and task.get('task_id'):
        return str(task['task_id'])
    h = hashlib.sha256(os.path.basename(pdf_path).encode('utf-8', 'replace')).hexdigest()[:12]
    return 'pdf_' + h


def render_page(pdf_path, page, dpi=DEFAULT_DPI, cache_dir=CACHE_DIR, key=None, force=False):
    """Render ONE 1-based page to a cached PNG. -> {'path','page','dpi','cached','ms','bytes'}.

    The cache key is (document, page, dpi) and a hit costs a stat() -- this is what makes the
    render path affordable to call from a packet.
    """
    import fitz
    key = key or _doc_key(pdf_path)
    out_dir = os.path.join(cache_dir, key)
    out = os.path.join(out_dir, 'p%03d_%ddpi.png' % (page, dpi))
    if os.path.exists(out) and not force:
        return {'path': out, 'page': page, 'dpi': dpi, 'cached': True, 'ms': 0.0,
                'bytes': os.path.getsize(out)}
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    doc = fitz.open(pdf_path)
    try:
        if not (1 <= page <= doc.page_count):
            raise ValueError('page %d out of range 1..%d for %s'
                             % (page, doc.page_count, os.path.basename(pdf_path)))
        pm = doc[page - 1].get_pixmap(dpi=dpi)
        pm.save(out)
    finally:
        doc.close()
    return {'path': out, 'page': page, 'dpi': dpi, 'cached': False,
            'ms': round(1000 * (time.time() - t0), 1), 'bytes': os.path.getsize(out)}


def render_for_diagnosis(diag, dpi=DEFAULT_DPI, cache_dir=CACHE_DIR, key=None):
    """Render every page a diagnosis asks for, once each. -> (directives_with_paths, total_ms)."""
    key = key or diag.get('task_id') or _doc_key(diag['pdf_path'])
    seen, total = {}, 0.0
    for d in diag.get('render_directives', []):
        pg = d['page']
        if pg not in seen:
            r = render_page(diag['pdf_path'], pg, dpi=dpi, cache_dir=cache_dir, key=key)
            seen[pg] = r
            total += r['ms']
        d['render'] = {'path': os.path.relpath(seen[pg]['path'], REPO),
                       'dpi': seen[pg]['dpi'], 'cached': seen[pg]['cached']}
    return diag.get('render_directives', []), round(total, 1)


# ---------------------------------------------------------------------------------------------
# 6. PACKET ANNOTATION
# ---------------------------------------------------------------------------------------------

def annotate(task, diag):
    """Attach `page_evidence` to a packet, and mark each shipped stub table in place.

    The packet-level block is what lets a packet say "this table is image-only, render page N"
    instead of shipping a caption with no rows. Nothing is removed and no value is invented.
    """
    lost = [t for t in diag['tables'] if t['lost']]
    task['page_evidence'] = {
        'version': 'v9.3.1-page_render',
        'source_pdf': diag.get('source_pdf'),
        'render_dpi_default': DEFAULT_DPI,
        'summary': diag['summary'],
        'lost_tables': [{'table': t['table'], 'page': t['page'],
                         'loss_class': t['loss_class'], 'why': t['why']} for t in lost],
        'render_directives': diag.get('render_directives', []),
        'figure_pages_that_could_hide_values': [
            {'figure': f['figure'], 'page': f['page'], 'title': f['title']}
            for f in diag.get('figures', []) if f['carries_values_risk']],
        'note': ('Tables listed under lost_tables are announced by a caption in the source PDF '
                 'but their body is not in its text layer, so no extractor and no repair can '
                 'reach them. Render the named page and read the printed table. If you cannot, '
                 'record the outcome as unverifiable -- never infer a direction from prose. '
                 'figure_pages_that_could_hide_values is NOT a loss claim: it lists the figure '
                 #: The worked example used to name an internal paper id here. That id ships in
                 #: EVERY packet, and the paper it names is itself in the confirmation cohort --
                 #: so it both exposed an internal identifier and told an external extractor that
                 #: another of their assigned papers was one of ours. The example loses nothing by
                 #: being anonymous: what teaches is the SHAPE of the loss, not whose paper it was.
                 'pages whose geometry could be hiding printed values. In one paper a design '
                 'figure carried a lead compound\'s structure and three IC50 values that the '
                 'packet lost entirely. Check them before concluding a value does not exist.'),
    }
    flag = {t['table']: t['loss_class'] for t in lost}
    for tb in (task.get('tables') or []):
        cls = flag.get(str(tb.get('table')))
        if cls:
            tb['body_in_text_layer'] = False
            tb['loss_class'] = cls
            tb['render_page'] = next(t['page'] for t in lost if t['table'] == str(tb['table']))
    return task



# ---------------------------------------------------------------------------------------------
# 7. VALIDATION AGAINST THE 15 KNOWN WRONG DIRECTIONS
# ---------------------------------------------------------------------------------------------
# The 15 records the consolidated audit table marks `numeric_direction = bad`
# (data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv), each with the table its auditor named as the
# source of the correct numbers, read from `numeric_check.paper_prints` in that auditor's
# verdicts. This is the detector's acceptance test: would it have told the extractor to render
# the table that the wrong direction was taken in the absence of?
WRONG_DIRECTIONS = [
    # (pair_uid, paper, source tables named by the auditor, auditor)
    ('doc_121876/e2/p0', 'doc_121876', ['1'],      'a09'),
    ('doc_122084/e3/p3', 'doc_122084', ['3', '2'], 'a03'),
    ('doc_124288/e3/p1', 'doc_124288', ['6'],      'a02'),
    ('doc_129493/e3/p4', 'doc_129493', ['1'],      'a02'),
    ('doc_129493/e3/p5', 'doc_129493', ['1'],      'a04'),
    ('doc_13344/e0/p0',  'doc_13344',  ['1'],      'a08'),
    ('doc_13344/e0/p4',  'doc_13344',  ['1'],      'a03'),
    ('doc_13917/e3/p3',  'doc_13917',  ['2'],      'a08'),
    ('doc_13917/e5/p1',  'doc_13917',  ['2'],      'a09'),
    ('doc_16342/e3/p15', 'doc_16342',  ['3', '2'], 'a03'),
    ('doc_45103/e1/p0',  'doc_45103',  ['2'],      'a08'),
    ('doc_57816/e15/p0', 'doc_57816',  ['1', '15'], 'a07'),
    ('doc_60171/e4/p6',  'doc_60171',  ['2'],      'a05'),
    ('doc_72701/e2/p9',  'doc_72701',  ['1'],      'a07'),
    ('doc_97455/e3/p0',  'doc_97455',  ['3'],      'a02'),
]


def validate_directions(tasks_dir, roots=PDF_ROOTS):
    """-> report. For each known wrong direction, was its source table flagged for rendering?"""
    rows = []
    cache = {}
    for uid, paper, tabs, auditor in WRONG_DIRECTIONS:
        if paper not in cache:
            p = os.path.join(tasks_dir, '%s.json' % paper)
            cache[paper] = (diagnose(json.load(open(p)), roots=roots)
                            if os.path.exists(p) else None)
        d = cache[paper]
        if d is None or d.get('error'):
            rows.append({'pair_uid': uid, 'paper': paper, 'flagged': None,
                         'why': 'packet or PDF unavailable'})
            continue
        by = {t['table']: t for t in d['tables']}
        detail = [{'table': tn, 'loss_class': by.get(tn, {}).get('loss_class', 'no_caption'),
                   'page': by.get(tn, {}).get('page'),
                   'lost': bool(by.get(tn, {}).get('lost'))} for tn in tabs]
        rows.append({'pair_uid': uid, 'paper': paper, 'auditor': auditor,
                     'source_tables': tabs, 'per_table': detail,
                     'flagged': any(x['lost'] for x in detail)})
    flagged = [r for r in rows if r['flagged']]
    return {'n_wrong_directions': len(rows), 'n_flagged': len(flagged),
            'n_not_flagged': len([r for r in rows if r['flagged'] is False]),
            'flagged': [r['pair_uid'] for r in flagged],
            'not_flagged': [r['pair_uid'] for r in rows if r['flagged'] is False],
            'per_record': rows}


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def _parse_pages(spec):
    if not spec:
        return None
    out = []
    for part in str(spec).split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profile', help='PDF to profile page by page')
    ap.add_argument('--pages', help='1-based page list/range for --profile, e.g. 6 or 3-8')
    ap.add_argument('--render', help='PDF to render a page from')
    ap.add_argument('--page', type=int, help='1-based page for --render')
    ap.add_argument('--dpi', type=int, default=DEFAULT_DPI)
    ap.add_argument('--diagnose', help='one packet json')
    ap.add_argument('--scan', help='a directory of packet jsons')
    ap.add_argument('--out', help='report path for --scan')
    ap.add_argument('--render-lost', action='store_true',
                    help='with --scan/--diagnose: render each lost table\'s page into the cache')
    ap.add_argument('--annotate-out', help='with --scan: write annotated packets into this dir')
    ap.add_argument('--cache-dir', default=CACHE_DIR)
    ap.add_argument('--validate-directions', metavar='TASKS_DIR',
                    help='measure how many of the 15 audited wrong directions the detector '
                         'would have flagged the source table for')
    a = ap.parse_args()

    if a.profile:
        for p in profile_pdf(a.profile, _parse_pages(a.pages)):
            print('p%-4d images=%-3d img_frac=%-7s drawings=%-6d chars=%-7d %s'
                  % (p['page'], p['n_images'], p['image_area_frac'], p['n_drawings'],
                     p['n_chars'], p['loss_class']))
        return 0

    if a.render:
        if not a.page:
            print('--render needs --page')
            return 2
        r = render_page(a.render, a.page, dpi=a.dpi, cache_dir=a.cache_dir)
        print(json.dumps(r, indent=2))
        return 0

    if a.diagnose:
        task = json.load(open(a.diagnose))
        d = diagnose(task)
        if a.render_lost and d.get('pdf_path'):
            _, ms = render_for_diagnosis(d, dpi=a.dpi, cache_dir=a.cache_dir)
            d['render_ms'] = ms
        print(json.dumps(d, indent=2))
        return 0

    if a.validate_directions:
        rep = validate_directions(a.validate_directions)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, 'w') as fh:
                json.dump(rep, fh, indent=1)
        print('%d of %d wrong directions: the detector flags their source table for rendering'
              % (rep['n_flagged'], rep['n_wrong_directions']))
        for r in rep['per_record']:
            print('  %-20s %-6s %s' % (
                r['pair_uid'], 'FLAG' if r['flagged'] else 'no',
                ' '.join('T%s=%s(p%s)' % (x['table'], x['loss_class'], x['page'])
                         for x in r.get('per_table', []))))
        return 0

    if a.scan:
        per, t0 = [], time.time()
        files = sorted(f for f in os.listdir(a.scan) if f.endswith('.json'))
        for fn in files:
            task = json.load(open(os.path.join(a.scan, fn)))
            t1 = time.time()
            d = diagnose(task)
            d['diagnose_ms'] = round(1000 * (time.time() - t1), 1)
            if a.render_lost and d.get('pdf_path'):
                _, ms = render_for_diagnosis(d, dpi=a.dpi, cache_dir=a.cache_dir)
                d['render_ms'] = ms
            if a.annotate_out and d.get('pdf_path'):
                os.makedirs(a.annotate_out, exist_ok=True)
                with open(os.path.join(a.annotate_out, fn), 'w') as fh:
                    json.dump(annotate(task, d), fh, indent=1)
            per.append(d)
        ok = [d for d in per if not d.get('error')]
        tot = {'n_packets': len(per), 'n_unresolved_pdf': len(per) - len(ok),
               'n_tables_announced': sum(d['summary']['n_announced'] for d in ok),
               'n_tables_lost': sum(d['summary']['n_lost'] for d in ok),
               'n_raster': sum(d['summary']['n_raster'] for d in ok),
               'n_vector': sum(d['summary']['n_vector'] for d in ok),
               'n_inconclusive': sum(d['summary']['n_inconclusive'] for d in ok),
               'n_papers_with_a_lost_table': sum(1 for d in ok if d['summary']['n_lost']),
               'wall_s': round(time.time() - t0, 1),
               'diagnose_ms_per_paper_mean': round(
                   sum(d.get('diagnose_ms', 0) for d in ok) / max(1, len(ok)), 1),
               'render_ms_per_paper_mean': round(
                   sum(d.get('render_ms', 0) for d in ok) / max(1, len(ok)), 1)}
        rep = {'totals': tot, 'per_paper': per}
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, 'w') as fh:
                json.dump(rep, fh, indent=1)
        print(json.dumps(tot, indent=2))
        return 0

    ap.print_help()
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
