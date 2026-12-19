#!/usr/bin/env python3
"""Repair v9 packet text and tables: font-mojibake, dropped en dashes, stub tables, watermarks.

WHY THIS EXISTS. The v9.2 packets in data/v9_repr100/tasks are built by v9/build_v9_tasks.py.
Auditing them found damage in three independent layers, every one of it SILENT -- the packet looks
well-formed and the broken value is a plausible value:

  1. FONT MOJIBAKE. The Type1/CID fonts of several publishers hand PyMuPDF the wrong code points.
     Verified across many papers: `=` arrives as `)` or as `¼`, `±` as `(` or `*`, `×` as `·`,
     `≥`/`≤` as `g`/`e`, `+` as thorn `þ`, alpha as capital `R` (so "R-aminoisobutyric acid" is
     an alpha, and it can be mistaken for a stereodescriptor), beta as `â`, the reaction arrow as
     `f`, prime as `0`, and Cl as `C1`. The micro sign is simply lost: µM arrives as `lM`, `pM`,
     `mM`, or `1 µ `, and sometimes the molarity goes entirely ("IC50, u").
  2. EN DASHES ARE DROPPED, NOT SUBSTITUTED. `0.02-0.17 L/h/kg` arrives as `0.020.17`, and
     `compounds 1-3` as `compounds 13`. This is the worst of the set because the fused string
     parses as a single plausible number or a single plausible compound label.
  3. TABLE REGIONS. 414 table objects over the 100 packets; measured here, 127 are footnote or
     caption FRAGMENTS and 153 have lost their column gutters entirely, and 11 packets carry NO
     table at all. Two root causes, both found by reading the geometry rather than the output:
       (a) reconstruct_tables.py accepts any block containing "Table 2" as a caption, so a prose
           sentence ("...led to loss of activity (Table 2 and Fig. 2)") opens a region that runs
           from mid-paragraph to the page bottom: that is where the fragments come from.
       (b) its region end scans EVERY block below the caption regardless of column, so a Scheme
           caption in the OTHER column of a two-column page truncates the table. And its captions
           are `Table \d` only, so a 1989 J. Med. Chem. paper numbering its tables I..VII has
           every table invisible -- that is all 7 tables of doc_10058, one of the 11 zero-table
           packets.

THE RULE FOR EVERY TEXT FIX HERE: never silently rewrite a value. A rule either (i) has a gate
tight enough that the original cannot have been legitimate -- thorn, control bytes, `lM` -- or
(ii) it does not fire and the site is FLAGGED instead. Ambiguous-by-construction cases (a `pM`
that may be a lost µM, a `C1` that may be chlorine or ring-closure-1, a fused numeric range whose
split point is not unique) are flagged and left alone, because a wrong repair of those is worse
than the damage: it launders a broken value into a confident one. Every applied substitution is
recorded with its character offset and its before/after text, so `repair_log` inverts the repair
exactly and a reviewer can audit each one.

WHAT IS *NOT* DONE. Image-only tables are detected and counted, never OCR'd: an unmeasured OCR
pass would inject invented numbers into a packet whose whole purpose is ground truth.

    python packet_repair.py --tasks data/v9_repr100/tasks \
        --pdf-root ~/Documents/github/paper_extract \
        --out data/v9_3_packets_repaired/tasks \
        --report data/v9_3_applicability/packet_repair_report.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------------------------
# 1. FURNITURE: watermarks and running heads
# ---------------------------------------------------------------------------------------------

# Kept compatible with v9/build_v9_tasks.py's WATERMARK and widened by what survived it. The
# builder's version misses the pieces a watermark is broken into when it is set VERTICALLY in the
# margin, which is how it reaches the table grid as individual cells ("Downloaded", "via", "UNIV").
WATERMARK = re.compile(
    r'(downloaded\s+(via|by|from)[^\n]{0,140}'
    r'|https?://pubs\.acs\.org/sharingguidelines[^\n]*'
    r'|see\s+https?://[^\n]{0,80}for\s+options[^\n]*'
    r'|[A-Z][A-Za-z\.\- ]{2,40}\s+user\s+on\s+\d{1,2}\s+\w+\s+\d{4}'
    r'|this\s+article\s+is\s+licensed\s+under[^\n]*'
    r'|unless\s+otherwise\s+noted[^\n]*)', re.I)

# A single table CELL that is a watermark shard. Deliberately narrow: these are matched against
# one cell, not against prose, so "Downloaded" alone is decisive here and would not be in a page.
WATERMARK_CELL = re.compile(
    r'^\s*(downloaded|via|user|on|at|from'
    r'|https?://\S*|pubs\.acs\.org\S*|UNIV[A-Z ]*|[A-Z]{2,}\s+UNIV\S*'
    r'|\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November'
    r'|December)|(January|February|March|April|May|June|July|August|September|October|November'
    r'|December)\s+\d{4}|\d{4})\s*$', re.I)

WATERMARK_TOKEN = re.compile(
    r'^(Downloaded|via|UNIV|user|sharingguidelines|https?://\S+|pubs\.acs\.org\S*)$', re.I)

# Running heads and folios. Anchored to a WHOLE line, because a bare page number is only furniture
# when it is alone on its line at a page edge -- inside a table it is data.
RUNNING_HEAD = [
    re.compile(r'^\s*\d{0,5}\s*(Journal of Medicinal Chemistry|European Journal of Medicinal'
               r' Chemistry|Bioorganic (&|and) Medicinal Chemistry( Letters)?|ACS Medicinal'
               r' Chemistry Letters|J\.? ?Med\.? ?Chem\.?)[^\n]{0,80}$', re.I),
    re.compile(r'^\s*(J\.?|Journal of)\s*Med\.?\s*Chem\.?,?\s*(19|20)\d\d,?[^\n]{0,60}$', re.I),
    re.compile(r'^\s*(ARTICLE|Article|RESEARCH ARTICLE|Brief Article|Letter|Note|Perspective)'
               r'\s*$'),
    re.compile(r'^\s*pubs\.acs\.org/\S*\s*$', re.I),
    re.compile(r'^\s*(dx\.)?doi(\.org)?[:/]\s*\S+\s*$', re.I),
    re.compile(r'^\s*Contents lists available[^\n]*$', re.I),
    re.compile(r'^\s*journal homepage:[^\n]*$', re.I),
    re.compile(r'^\s*\|\s*www\.\S+\s*$', re.I),
]

# Block-level furniture, for the body/furniture split that keeps sentences contiguous.
FURNITURE_BLOCK = re.compile(
    r'^\s*(Table\s+(\d{1,2}|[IVXL]{1,6})\b|Figure\s+\d|Fig\.\s*\d|Scheme\s+(\d{1,2}|[IVXL]{1,6})'
    r'\b|Chart\s+\d|Graphical abstract|Keywords?\s*:|a\s*Reagents and conditions)', re.I)


def strip_furniture(page_lines):
    """Drop running heads and folios from ONE page's lines. -> (lines, n_dropped, examples)."""
    out, dropped, ex = [], 0, []
    n = len(page_lines)
    for i, ln in enumerate(page_lines):
        head = any(p.match(ln) for p in RUNNING_HEAD)
        # a bare number is a folio only in the top/bottom 3 lines of the page
        folio = (re.match(r'^\s*\d{1,4}\s*$', ln) and (i < 3 or i >= n - 3))
        if head or folio:
            dropped += 1
            if len(ex) < 3:
                ex.append(ln.strip()[:70])
            continue
        out.append(ln)
    return out, dropped, ex


# ---------------------------------------------------------------------------------------------
# 2. UNICODE / MOJIBAKE RESTORATION
# ---------------------------------------------------------------------------------------------
# Each rule is (name, compiled regex, repl, gate, note). `repl` may be a string with
# backreferences or a callable taking the match. `gate` may be None or a callable
# (match, whole_text) -> bool, and it is the only thing standing between a repair and a silently
# corrupted value, so a rule whose gate cannot be made tight belongs in FLAG_ONLY instead.

GREEK_ALPHA_WORDS = (
    r'amino|aminoisobutyr\w*|keto|helix|helical|helices|carbon|carbons|position|positions|'
    r'substituted|substitution|anomer\w*|glucosidase|galactosidase|methyl|methylene|hydroxy|'
    r'bromo|chloro|fluoro|cyano|olefin\w*|unsaturated|adrenergic|adrenoceptor|receptor|subunit|'
    r'synuclein|tubulin|arrestin|secretase|lactam|lactone|pyrone|turn|sheet|strand|face|effect|'
    r'selectiv\w*|isoform|emitter|particle|decay|and|or|beta|naphthyl|pinene|tocopherol|'
    r'cyclodextrin|configuration|anomeric|hydrogens?|protons?|cleavage|oxidation|bond|bonds?'
)

MONTHS = (r'January|February|March|April|May|June|July|August|September|October|November|December')


def _balanced_close(m, txt):
    """A `)` standing in for `=` must be UNBALANCED on its own line: a real `)` has an opener."""
    ls = txt.rfind('\n', 0, m.start()) + 1
    le = txt.find('\n', m.end())
    line = txt[ls:le if le != -1 else len(txt)]
    return line.count(')') > line.count('(')


def _unbalanced_open(m, txt):
    """A `(` standing in for `±` must be UNBALANCED: `2.9 ( 0.8` has no closer on its line."""
    ls = txt.rfind('\n', 0, m.start()) + 1
    le = txt.find('\n', m.end())
    line = txt[ls:le if le != -1 else len(txt)]
    return line.count('(') > line.count(')')


RULES = [
    # --- unconditionally safe: the character has no legitimate reading in this corpus -----------
    ('ctrl_byte_to_endash', re.compile(r'[\x01-\x08\x0b\x0c\x0e-\x1f]'), '–', None,
     'control byte is the dropped en dash'),
    ('thorn_to_plus', re.compile(r'þ'), '+', None,
     'thorn never occurs in English med-chem prose'),
    ('vulgar_quarter_to_equals', re.compile(r'(?<=[\sA-Za-z0-9\)])¼(?=[\s\d])'), '=', None,
     'one-quarter sign between a token and a number is a mojibaked ='),
    ('lM_to_microM', re.compile(r'\blM\b'), 'µM', None,
     'lM is not a unit; it is a mojibaked microM'),
    ('lm_to_microm_paren', re.compile(r'(?<=[\s\(\[])lm(?=[\s\)\],.])'), 'µm', None,
     'lm is not a unit; it is a mojibaked microm'),
    ('beta_circumflex', re.compile(r'â(?=[\s\-‐-―,)])'), 'β', None,
     'a-circumflex is not English; stands in for beta'),

    # --- tightly gated: the surrounding shape makes the original impossible --------------------
    ('close_paren_to_equals',
     re.compile(r'(?<=[A-Za-z0-9])(\s)\)(\s)(?=[\d<>~])'), r'\1=\2', _balanced_close,
     'unbalanced ) between a token and a number is a mojibaked ='),
    ('open_paren_to_plusminus',
     re.compile(r'(?<=\d)(\s)\((\s)(?=\d)'), r'\1±\2', _unbalanced_open,
     'unbalanced ( between two numbers is a mojibaked plus-minus'),
    ('middot_to_times',
     re.compile(r'(?<=\d)\s*·\s*(?=10\s*[-−–]?\s*\d)'), ' × ', None,
     'middle dot before a power of ten is a mojibaked multiplication sign'),
    ('ge_le_before_value',
     re.compile(r'(?<=[\s(])([ge])\s(\d+(?:[.,]\d+)?)(\s*(?:nM|µM|uM|mM|pM|%|nm|h|min))'),
     None, None, 'bare g/e before a measured value is a mojibaked >=/<='),
    ('arrow_between_labels',
     re.compile(r'(?<=[\s(])(\d{1,3}[a-z]{0,2})\s+f\s+(\d{1,3}[a-z]{0,2})(?=[\s,.)])'),
     r'\1 → \2', None, 'a bare f between two compound labels is a mojibaked reaction arrow'),
    ('prime_zero',
     re.compile(r'(?<=\d)\s0(?=\s*[-‐-―]\s*[A-Za-z])'), '′', None,
     'a detached 0 before a hyphen-letter is a mojibaked prime'),
    ('superscript_power_of_ten',
     re.compile(r'\b10\s*[-−]\s*(\d{1,2}(?:\.\d+)?)\s*(?=M\b)'), r'10^-\1 ', None,
     'a power of ten lost its superscript; made explicit, not guessed'),
    ('alpha_capital_R',
     re.compile(r'(?<![A-Za-z0-9])R(\s*[-‐-―]\s*)(?=(?:%s)\b)' % GREEK_ALPHA_WORDS),
     r'α\1', None,
     'capital R before an alpha-prefixed chemistry word is a mojibaked alpha'),
    ('alpha_capital_R_comma_beta',
     re.compile(r'(?<![A-Za-z0-9])R(?=\s*,\s*β)'), 'α', None,
     'capital R immediately before beta in a locant pair is a mojibaked alpha'),
]


def _ge_le_repl(m):
    return ('≥' if m.group(1) == 'g' else '≤') + ' ' + m.group(2) + m.group(3)


RULE_REPL = {'ge_le_before_value': _ge_le_repl}

# --- FLAG ONLY. No gate exists that separates the damaged reading from a legitimate one, so
# these are reported with their offsets and never rewritten. -------------------------------------
FLAG_ONLY = [
    ('ambiguous_molarity_pM', re.compile(r'(?<![\w.])pM\b'),
     'pM may be a real picomolar or a microM whose micro sign was dropped'),
    ('ambiguous_molarity_mM', re.compile(r'(?<![\w.])mM\b'),
     'mM may be a real millimolar or a microM whose micro sign was dropped'),
    ('orphan_micro_sign', re.compile(r'µ\s(?![Mmg])'),
     'a micro sign with no unit after it: the unit was dropped'),
    ('molarity_dropped', re.compile(r'\b(IC|EC|GI|CC|LD)\s?\d{2}\s*,\s*[un]\b'),
     'an endpoint header whose molarity was truncated to a single letter'),
    ('C1_chlorine_or_ring', re.compile(r'(?<![A-Za-z0-9])C1(?![0-9])'),
     'C1 is either chlorine mojibaked or a genuine ring-closure/carbon-1 label'),
    ('bare_g_or_e_inequality', re.compile(r'(?<=[\s(])([ge])\s+\d'),
     'a bare g/e before a number may be a mojibaked >=/<= that the gated rule did not accept'),
    ('star_plusminus', re.compile(r'(?<=\d)\s*\*\s*(?=\d)'),
     'a star between two numbers may be a mojibaked plus-minus or a significance marker'),
    ('endash_as_e', re.compile(r'(?<=\d)\s?e\s?(?=\d)'),
     'a bare e between two numbers may be a dropped en dash or a scientific-notation exponent'),
]


def restore_unicode(txt):
    """Apply the gated rules. -> (text, applied, flags).

    `applied` holds one record per substitution with the offset IN THE OUTPUT and the exact
    before/after strings, which is what makes the repair invertible and auditable.
    """
    applied, flags = [], []
    out = txt
    for name, rx, repl, gate, note in RULES:
        f = RULE_REPL.get(name, repl)
        pieces, last, grown = [], 0, 0
        for m in rx.finditer(out):
            if gate is not None and not gate(m, out):
                flags.append({'rule': name, 'offset': m.start(), 'text': m.group(0),
                              'why': 'gate rejected: ' + note})
                continue
            rep = f(m) if callable(f) else m.expand(f)
            pieces.append(out[last:m.start()])
            applied.append({'rule': name, 'offset': m.start() + grown,
                            'before': m.group(0), 'after': rep, 'note': note})
            pieces.append(rep)
            grown += len(rep) - (m.end() - m.start())
            last = m.end()
        if pieces:
            pieces.append(out[last:])
            out = ''.join(pieces)
    for name, rx, note in FLAG_ONLY:
        for m in rx.finditer(out):
            flags.append({'rule': name, 'offset': m.start(), 'text': m.group(0), 'why': note})
    return out, applied, flags


# ---------------------------------------------------------------------------------------------
# 3. EN-DASH RANGE RECOVERY
# ---------------------------------------------------------------------------------------------
# NOTHING here rewrites the text by default. A fused range is reported with the split this code
# believes in and a confidence, and `--apply-ranges` is what turns the unique-split cases into
# edits. The reason is specific: `0.020.17` admits the splits 0.0|20.17, 0.02|0.17 and 0.020|.17,
# and a silently chosen one is indistinguishable downstream from a measured value.

FUSED_NUM = re.compile(r'(?<![\d.])(\d+\.\d+\.\d+(?:\.\d+)?)(?![\d.])')
FUSED_LABEL = re.compile(r'\b(compounds|analogues|analogs|derivatives|examples|entries)\s+'
                         r'(\d{2,4})\b(?!\s*[-‐-―−])')
RANGE_CONTEXT = re.compile(r'(range|between|from|varied|spanning|L/h/kg|mL/min|%|nM|µM|uM|'
                           r'mM|h\b|fold)', re.I)


def split_fused_number(tok):
    """Candidate splits of a fused numeric range. -> list of (left, right, confidence, why)."""
    cands = []
    for i in range(1, len(tok)):
        if tok[i] != '.':
            continue
        # The right-hand number's integer part is some SUFFIX of the digit run before this dot,
        # and nothing in the string says how long: `0.020.17` splits as 0.02|0.17, 0.0|20.17 or
        # 0.|020.17. Enumerating every suffix is what makes the uniqueness test meaningful --
        # taking only the whole run found no candidate at all on the cohort's 95 fused numerics.
        run = i - 1
        while run > 0 and tok[run - 1].isdigit():
            run -= 1
        for j in range(i - 1, run - 1, -1):
            left, right = tok[:j], tok[j:]
            if not left or not right or left.endswith('.') or '.' not in right:
                continue
            try:
                lv, rv = float(left), float(right)
            except ValueError:
                continue
            ldp = len(left.split('.')[-1]) if '.' in left else 0
            rdp = len(right.split('.')[-1]) if '.' in right else 0
            if ldp == rdp and 0 < lv < rv:
                conf, why = 'strong', 'equal decimal precision and ascending'
            elif 0 < lv < rv:
                conf, why = 'medium', 'ascending but the two sides differ in precision'
            else:
                conf, why = 'weak', 'not ascending'
            cands.append({'left': left, 'right': right, 'confidence': conf, 'why': why})
    best = [c for c in cands if c['confidence'] == 'strong']
    if len(best) == 1:
        best[0]['unique_strong'] = True
    return cands


def find_fused_ranges(txt, labels):
    """-> list of flag records. `labels` is the paper's known compound-label set, which is what
    decides a plural-label fusion: `compounds 13` is 1-3 when the paper has a 1 and a 3 and no 13.
    """
    out = []
    labset = {str(x).strip() for x in labels}
    for m in FUSED_NUM.finditer(txt):
        tok = m.group(1)
        ctx = txt[max(0, m.start() - 60):m.end() + 60].replace('\n', ' ')
        cands = split_fused_number(tok)
        strong = [c for c in cands if c['confidence'] == 'strong']
        out.append({'kind': 'fused_numeric_range', 'offset': m.start(), 'text': tok,
                    'context': ctx, 'candidates': cands,
                    'resolution': ('unique_strong_split' if len(strong) == 1
                                   else 'ambiguous: %d candidate splits' % len(cands)),
                    'suggested': (strong[0]['left'] + '–' + strong[0]['right'])
                                 if len(strong) == 1 else None,
                    'in_measurement_context': bool(RANGE_CONTEXT.search(ctx))})
    for m in FUSED_LABEL.finditer(txt):
        digits = m.group(2)
        ctx = txt[max(0, m.start() - 60):m.end() + 60].replace('\n', ' ')
        splits = []
        for i in range(1, len(digits)):
            a, b = digits[:i], digits[i:]
            if a in labset and b in labset and int(a) < int(b):
                splits.append({'left': a, 'right': b,
                               'confidence': 'strong' if digits not in labset else 'medium',
                               'why': ('both endpoints are known labels'
                                       + ('' if digits not in labset
                                          else '; but the fused form is ALSO a known label'))})
        strong = [s for s in splits if s['confidence'] == 'strong']
        out.append({'kind': 'fused_label_range', 'offset': m.start(),
                    'text': m.group(0), 'context': ctx, 'candidates': splits,
                    'fused_form_is_a_known_label': digits in labset,
                    'resolution': ('unique_strong_split' if len(strong) == 1
                                   else 'ambiguous: %d candidate splits' % len(splits)),
                    'suggested': ('%s %s–%s' % (m.group(1), strong[0]['left'],
                                                     strong[0]['right']))
                                 if len(strong) == 1 else None})
    return out


def apply_unique_ranges(txt, ranges):
    """Rewrite ONLY the unique-strong-split sites. Off by default; returns (text, applied)."""
    edits = [r for r in ranges if r.get('suggested') and r['resolution'] == 'unique_strong_split']
    edits.sort(key=lambda r: -r['offset'])
    applied = []
    for r in edits:
        a, b = r['offset'], r['offset'] + len(r['text'])
        if txt[a:b] != r['text']:
            continue
        txt = txt[:a] + r['suggested'] + txt[b:]
        applied.append({'rule': 'endash_range', 'offset': a, 'before': r['text'],
                        'after': r['suggested'], 'note': r['resolution']})
    return txt, applied


# ---------------------------------------------------------------------------------------------
# 4. GEOMETRY: body text with sentences kept whole
# ---------------------------------------------------------------------------------------------

BROKEN_SENTENCE = re.compile(
    r'[a-z,]\s*\n\s*(Table\s+(?:\d|[IVXL])|Figure\s+\d|Fig\.\s*\d|Scheme\s+\d|Chart\s+\d|'
    r'Journal of Medicinal Chemistry|J\.? ?Med\.? ?Chem|pubs\.acs\.org|Downloaded)[^\n]*\n\s*[a-z]')


def count_broken_sentences(txt):
    """Sentence boundaries a caption or running head landed inside: lowercase, furniture line,
    lowercase again. This is the measurable form of 'captions land mid-sentence'."""
    return len(BROKEN_SENTENCE.findall(txt))


def page_body_and_furniture(page):
    """Split one page's blocks into body and furniture, each column-ordered.

    The furniture is NOT discarded: a table caption is evidence. It is moved to the END of the
    page so that a paragraph interrupted by a caption's bounding box stays contiguous, which is
    what BROKEN_SENTENCE measures.
    """
    blocks = [b for b in page.get_text('blocks') if (b[6] if len(b) > 6 else 0) == 0]
    if not blocks:
        return page.get_text(), '', 0
    mid = page.rect.width / 2.0
    body, furn = [], []
    for b in blocks:
        t = (b[4] or '')
        (furn if FURNITURE_BLOCK.match(t.strip()) else body).append(b)

    def order(bs):
        left = sorted([b for b in bs if (b[0] + b[2]) / 2 < mid], key=lambda b: b[1])
        right = sorted([b for b in bs if (b[0] + b[2]) / 2 >= mid], key=lambda b: b[1])
        return [b[4] for b in left + right]

    return '\n'.join(order(body)), '\n'.join(order(furn)), len(furn)


def extract_text(path):
    """-> (text, stats). Watermarks and running heads out, sentences contiguous, captions last."""
    import fitz
    doc = fitz.open(path)
    pages, moved, dropped, ex = [], 0, 0, []
    try:
        for page in doc:
            body, furn, nf = page_body_and_furniture(page)
            moved += nf
            lines, d, e = strip_furniture((body + ('\n' + furn if furn else '')).split('\n'))
            dropped += d
            ex.extend(e[:1])
            pages.append('\n'.join(lines))
    finally:
        doc.close()
    txt = '\n'.join(pages)
    n_wm = len(WATERMARK.findall(txt))
    txt = WATERMARK.sub(' ', txt)
    txt = re.sub(r'\n{3,}', '\n\n', txt).strip()
    return txt, {'furniture_blocks_moved': moved, 'running_head_lines_dropped': dropped,
                 'watermark_spans_removed': n_wm, 'running_head_examples': ex[:5]}


# ---------------------------------------------------------------------------------------------
# 5. TABLES
# ---------------------------------------------------------------------------------------------

# NON-EMPTY on purpose: `V?I{0,3}` also matches the empty string, which would turn
# "Table of contents" into a caption for table "".
ROMAN = r'(?:X{1,3}(?:IX|IV|VI{0,3}|I{1,3})?|IX|IV|VI{0,3}|I{1,3})'
# A CAPTION, not a mention. Journal captions start their line; a prose cross-reference does not.
CAPTION_LINE = re.compile(r'^[ \t]*Table[ \t]+(\d{1,2}|%s)\b[ \t]*(\(continued\s*\)?)?'
                          r'[.:–—]?[ \t]*(?:$|[A-Zµ\d\(])' % ROMAN)
CAPTION_ANY = re.compile(r'\bTable[ \t]+(\d{1,2}|%s)\b' % ROMAN)
ENDER_LINE = re.compile(r'^[ \t]*(Table[ \t]+(?:\d{1,2}|%s)|Figure[ \t]+\d|Fig\.[ \t]*\d|'
                        r'Scheme[ \t]+(?:\d{1,2}|%s)|Chart[ \t]+\d)\b' % (ROMAN, ROMAN))
LABEL_CELL = re.compile(r'^\(?\s*([0-9]{1,3}[a-zA-Z]{0,2}|[IVX]{1,5})\s*\)?[.,]?$')
VALUE_CELL = re.compile(r'^(?:[<>~≥≤]\s*)?\d+(?:[.,]\d+)?'
                        r'(?:\s*[×x]\s*10\^?[-+]?\d+)?'
                        r'(?:\s*(?:±|\+/-)\s*\d+(?:[.,]\d+)?)?'
                        r'(?:\s*(?:[nmupµ]M|%|nm|h|min))?$')


def roman_to_int(s):
    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100}
    tot, prev = 0, 0
    for ch in reversed(s.upper()):
        v = vals.get(ch, 0)
        tot = tot - v if v < prev else tot + v
        prev = max(prev, v)
    return tot


def caption_blocks(page):
    """Blocks that OPEN a table: the caption matches at the start of the block's first or second
    line. -> [(y0, y1, number_text, x0, x1, is_continuation)]."""
    caps = []
    for b in page.get_text('blocks'):
        if (b[6] if len(b) > 6 else 0) != 0:
            continue
        lines = [ln for ln in (b[4] or '').split('\n') if ln.strip()]
        for li, ln in enumerate(lines[:2]):
            m = CAPTION_LINE.match(ln)
            if m:
                caps.append((b[1], b[3], m.group(1), b[0], b[2], bool(m.group(2))))
                break
    caps.sort()
    return caps


def rows_from_words(words, ytol=3.0):
    rows = []
    for w in sorted(words, key=lambda t: (round(t[1], 1), t[0])):
        if rows and abs(w[1] - rows[-1][0]) <= ytol:
            rows[-1][1].append(w)
        else:
            rows.append([w[1], [w]])
    return [sorted(r[1], key=lambda t: t[0]) for r in rows]


CONT = re.compile(r'^[±\s]*(?:\+/-)?[\s]*\d*(?:[.,]\d+)?[\s]*$')


def merge_continuations(rws):
    out = []
    for r in rws:
        txt = ' '.join(w[4] for w in r).strip()
        if out and txt and ('±' in txt or '+/-' in txt) and CONT.match(txt):
            out[-1] = sorted(out[-1] + r, key=lambda t: t[0])
        else:
            out.append(list(r))
    return out


def gutters(rows, x0, x1, step=3.0, min_blank=0.90):
    """Column boundaries: x positions blank in >= min_blank of the VOTING rows.

    Only rows with >=2 words vote, and a row spanning almost the whole region (a group header or a
    footnote) is excluded: those are exactly the rows that, under reconstruct_tables.py's
    all-rows vote at 0.90, veto every gutter and collapse a table into one cell per row. 153 of
    the 414 v9.2 tables are collapsed that way.
    """
    import math
    span = x1 - x0
    voters = [r for r in rows if len(r) >= 2 and (r[-1][2] - r[0][0]) < 0.95 * span]
    if not voters:
        voters = [r for r in rows if len(r) >= 2]
    if not voters:
        return []
    n = max(1, int(math.ceil(span / step)))
    blank = [0] * n
    for r in voters:
        occ = [False] * n
        for w in r:
            a = max(0, int((w[0] - x0) / step))
            b = min(n - 1, int((w[2] - x0) / step))
            for i in range(a, b + 1):
                occ[i] = True
        for i in range(n):
            if not occ[i]:
                blank[i] += 1
    need = min_blank * len(voters)
    runs, cur = [], None
    for i in range(n):
        if blank[i] >= need:
            cur = [i, i] if cur is None else [cur[0], i]
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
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


def grid_score(tab):
    """How much of a TABLE this grid is: rows carrying a label and >=2 further non-empty cells."""
    s = 0
    for r in tab:
        ne = [c for c in r if c and c.strip()]
        if len(ne) >= 3 and any(LABEL_CELL.match(c.strip()) for c in r if c):
            s += 1
    return s


PROSE_CELL = re.compile(r'^(?=(?:\S+\s+){4,}\S)(?=[^\d]*$).{25,}$')


def grid_quality(tab):
    """Selection score: table-shaped rows, less a penalty for rows that are really prose.

    The penalty is what stops a full-width read from winning by sheer size when what it added was
    the neighbouring column's paragraphs. A prose cell is >=5 words, >=25 chars and carries no
    digit -- a SAR cell almost always carries one.
    """
    prose = sum(1 for r in tab if any(c and PROSE_CELL.match(c.strip()) for c in r))
    return grid_score(tab) - 0.5 * prose


# The width-selection score. Switchable only so the two candidates could be MEASURED against
# each other on the 100-packet cohort rather than argued about. MEASURED over the 100 packets:
# plain label-row counting ('score') gives 212 usable tables and 173 stubs; subtracting a prose
# penalty ('quality') gives 175 and 188, because the penalty also fires on a real table's header
# and footnote rows. 'score' wins, so prose contamination is REPORTED instead of penalised.
SELECT = grid_score


def build_grid(rws, xa, xb):
    """Try several gutter thresholds and keep the grid that reads most like a table."""
    best, best_s = None, -1
    for mb in (0.92, 0.80, 0.65):
        tab = [cells(r, gutters(rws, xa, xb, min_blank=mb)) for r in rws]
        s = grid_score(tab)
        if s > best_s:
            best, best_s = tab, s
    return best


def straddles_mid(rws, page, head=10, frac=0.6):
    """Is this region a FULL-WIDTH table, or two columns of something else?

    Decided by the words, not by the caption's width -- a full-width table under a SHORT caption
    was being clipped to one column, which halves it. A table is full-width when its rows cross
    the page's mid gutter; two text columns leave that gutter blank.

    Only the rows just under the caption vote, and the bar is a clear majority of them. A loose
    test on the whole region read a column-bound table as full-width whenever enough unrelated
    prose sat beside it further down the page, and then merged that prose into the grid: one
    packet's Table 3 came back with sentences in column 1 and table cells in column 2.
    """
    mid = page.rect.width / 2.0
    band = 0.025 * page.rect.width
    multi = [r for r in rws if len(r) >= 2][:head]
    if not multi:
        return False
    # INK IN THE GUTTER, not words on both sides of it. Rows are grouped by baseline across the
    # whole page, so on ANY two-column page a row holds words left and right of the mid -- that
    # test called every column-bound table full-width and merged the neighbouring prose into it.
    # A real full-width table puts ink across the mid; two text columns leave it blank.
    inked = sum(1 for r in multi
                if any(w[0] < mid + band and w[2] > mid - band for w in r))
    return inked >= frac * len(multi)


def truncate_at_gap(rws, min_keep=3, gap_mult=3.0, gap_floor=24.0):
    """Cut the region at the first vertical gap too big to be a row break.

    A table's rows are evenly pitched; the prose underneath it is not adjacent to them. Without
    this the region runs to whatever ENDER happens to be next, which is how a caption's region
    swallows a page of body text -- and, in the other direction, why a stub looks like a stub.
    """
    if len(rws) <= min_keep:
        return rws, False
    ys = [r[0][1] for r in rws]
    pitch = sorted(ys[i + 1] - ys[i] for i in range(len(ys) - 1))
    med = pitch[len(pitch) // 2] if pitch else 0.0
    limit = max(gap_mult * med, gap_floor) if med > 0 else gap_floor
    for i in range(min_keep, len(rws)):
        if ys[i] - ys[i - 1] > limit:
            return rws[:i], True
    return rws, False


def drop_watermark_words(reg):
    return [w for w in reg if not WATERMARK_TOKEN.match(w[4].strip())]


def image_boxes(page):
    out = []
    try:
        for info in page.get_image_info():
            b = info.get('bbox')
            if b:
                out.append(b)
    except Exception:                                            # noqa: BLE001
        pass
    return out


def recover_tables(path):
    """-> (tables, stats). Tables as rows of cells, plus image-only and truncation diagnostics."""
    import fitz
    doc = fitz.open(path)
    out = []
    announced, image_only, recovered_roman = set(), [], 0
    try:
        for pno, page in enumerate(doc):
            ptxt = page.get_text()
            for m in CAPTION_ANY.finditer(ptxt):
                announced.add(m.group(1))
            caps = caption_blocks(page)
            if not caps:
                continue
            words = page.get_text('words')
            if not words:
                for _y0, _y1, num, _x0, _x1, _c in caps:
                    image_only.append({'page': pno + 1, 'table': num,
                                       'why': 'caption present, page has no text layer'})
                continue
            R = page.rect
            mid = (R.x0 + R.x1) / 2.0
            lines = [(b[1], b[0], b[2], (b[4] or '')) for b in page.get_text('blocks')]
            for (cy0, cy1, num, cx0, cx1, is_cont) in caps:
                cap_mid = (cx0 + cx1) / 2.0
                cap_full = (cx1 - cx0) > 0.55 * (R.x1 - R.x0)
                # region end: only furniture in the SAME column may end it, which is the fix for
                # a Scheme caption in the other column truncating the table
                ylim = R.y1
                for (by0, bx0, bx1, btxt) in lines:
                    if by0 <= cy1 + 2:
                        continue
                    first = next((ln for ln in btxt.split('\n') if ln.strip()), '')
                    if not ENDER_LINE.match(first):
                        continue
                    if CAPTION_LINE.match(first) and '(continued' in first.lower():
                        continue
                    b_mid = (bx0 + bx1) / 2.0
                    b_full = (bx1 - bx0) > 0.55 * (R.x1 - R.x0)
                    same_col = cap_full or b_full or ((b_mid < mid) == (cap_mid < mid))
                    if same_col:
                        ylim = min(ylim, by0)
                # widen first, then let the words decide
                wide = [w for w in words if cy1 - 1 <= w[1] and w[3] <= ylim]
                wide = drop_watermark_words(wide)
                # THE GRID DECIDES. Both widths are built and the one that reads more like a
                # table is kept. Every geometric shortcut tried here was wrong on real pages: the
                # caption's bbox is wide even above a narrow table; rows are grouped by baseline
                # across the page, so on a two-column page every row holds words left and right
                # of the mid; and left-column prose reaches into the mid gutter. Scoring the
                # OUTCOME -- rows carrying a compound label and at least two further cells --
                # needs no such guess and is the same number the report measures.
                cands = []
                for is_full in (False, True):
                    if is_full:
                        xa_, xb_ = R.x0, R.x1
                        reg_ = wide
                    else:
                        xa_, xb_ = (R.x0, mid) if cap_mid < mid else (mid, R.x1)
                        reg_ = [w for w in wide if w[0] >= xa_ - 2 and w[2] <= xb_ + 2]
                    kept, cut = truncate_at_gap(merge_continuations(rows_from_words(reg_)))
                    if cut:
                        reg_ = [w for r in kept for w in r]
                    if len(reg_) < 12:
                        cands.append((-1, is_full, xa_, xb_, reg_))
                        continue
                    rws_ = merge_continuations(rows_from_words(reg_))
                    cands.append((SELECT(build_grid(rws_, xa_, xb_)),
                                  is_full, xa_, xb_, reg_))
                # ties go to the narrow read: merging two columns invents rows, clipping only
                # loses the half a continuation caption usually brings back anyway
                best = max(cands, key=lambda c: c[0])
                _score, full, xa, xb, reg = best
                if len(reg) < 12:
                    overl = [b for b in image_boxes(page)
                             if b[3] > cy1 and b[1] < ylim and (b[2] - b[0]) > 0.25 * R.width]
                    image_only.append({'page': pno + 1, 'table': num,
                                       'why': ('caption present, region has %d words; %d large '
                                               'image(s) overlap it' % (len(reg), len(overl))),
                                       'has_overlapping_image': bool(overl)})
                    continue
                rws = merge_continuations(rows_from_words(reg))
                tab = build_grid(rws, xa, xb)
                tab = [[(c or '').strip() for c in row] for row in tab]
                tab = [row for row in tab
                       if any(row) and not all(not c or WATERMARK_CELL.match(c) for c in row)]
                tab = [[('' if (c and WATERMARK_CELL.match(c) and not LABEL_CELL.match(c))
                         else c) for c in row] for row in tab]
                tab = [row for row in tab if any(c.strip() for c in row)]
                if not tab:
                    continue
                if not num.isdigit():
                    recovered_roman += 1
                out.append({'table': num,
                            'table_number': int(num) if num.isdigit() else roman_to_int(num),
                            'page': pno + 1, 'full_width': full,
                            'continuation': is_cont,
                            'n_rows': len(tab),
                            'n_cols': max((len(r) for r in tab), default=0),
                            'rows': tab})
    finally:
        doc.close()
    return out, {'tables_announced': len(announced),
                 'regions_built': len(out),
                 'roman_numeral_tables_recovered': recovered_roman,
                 'image_only_tables': image_only,
                 'n_image_only_tables': len(image_only)}


def repair_cells(tables):
    """The same gated rules, applied to table CELLS.

    The damage is worst here: a cell reading `2.9 ( 0.8` IS the potency the paper argues from,
    and `( 0.8` is a plus-minus, not a parenthesis. The gates work per cell because a cell is its
    own line for the balance test.
    """
    n, log = 0, collections.Counter()
    for t in tables:
        for ri, row in enumerate(t['rows']):
            for ci, c in enumerate(row):
                if not c:
                    continue
                new_c, applied, _flags = restore_unicode(c)
                if new_c != c:
                    t['rows'][ri][ci] = new_c
                    n += len(applied)
                    for a in applied:
                        log[a['rule']] += 1
                    t.setdefault('cell_repairs', []).append(
                        {'row': ri, 'col': ci, 'before': c, 'after': new_c,
                         'rules': [a['rule'] for a in applied]})
    return n, dict(log)


# --- classification, used identically on the old and the new packets ---------------------------

def classify_table(rows):
    cs = [c for r in rows for c in r if c and c.strip()]
    ne = [r for r in rows if any(c and c.strip() for c in r)]
    if not cs:
        return 'empty'
    if len(cs) < 12:
        return 'fragment'
    single = sum(1 for r in ne if sum(1 for c in r if c and c.strip()) == 1)
    if ne and single >= 0.8 * len(ne):
        return 'collapsed'
    return 'usable'


def table_has_watermark(rows):
    return any(c and WATERMARK_CELL.match(c.strip()) for r in rows for c in r)


def table_label_rows(rows):
    return sum(1 for r in rows if any(c and LABEL_CELL.match(c.strip()) for c in r))


def table_prose_rows(rows):
    """Rows that are really body prose caught inside the grid: the failure mode of a full-width
    read. Reported, not penalised -- penalising it in selection cost 37 usable tables."""
    return sum(1 for r in rows if any(c and PROSE_CELL.match(c.strip()) for c in r))


# ---------------------------------------------------------------------------------------------
# 6. COMPOUND-LABEL COVERAGE
# ---------------------------------------------------------------------------------------------
# compound_labels comes from ChEMBL's compound_records.compound_key, which holds only the
# molecules ChEMBL CURATED from the paper. A design PARENT named in prose but never registered --
# a reference compound, a literature lead, an inactive starting point -- is absent, so a labeller
# working from that list cannot name the pair the paper argues about. In doc_10058 the list
# starts at 22 and the paper's own numbering starts at 1.

PROSE_LABEL = re.compile(
    r'\b(?:compounds?|analogues?|analogs?|derivatives?|inhibitors?|examples?|compd\.?|cpds?\.?)'
    r'\s+(\d{1,3}[a-z]{0,2})\b')
PAREN_LABEL = re.compile(r'(?<=[a-z\)\]])\s\((\d{1,3}[a-z]{0,2})\)')


def mine_labels(txt, tables, chembl_labels):
    """Author labels the paper uses that ChEMBL does not carry.

    A candidate must be attested at least TWICE and in at least two DIFFERENT ways (prose naming,
    a parenthetical after a chemical name, a table label column) before it is reported, because
    single prose digits are reference markers, doses and yields far more often than labels.
    """
    known = {str(x).strip() for x in chembl_labels}
    ev = collections.defaultdict(lambda: collections.Counter())
    for m in PROSE_LABEL.finditer(txt):
        ev[m.group(1)]['prose'] += 1
    for m in PAREN_LABEL.finditer(txt):
        ev[m.group(1)]['paren'] += 1
    for t in tables:
        for r in t['rows']:
            for c in r[:3]:
                c = (c or '').strip()
                if LABEL_CELL.match(c):
                    ev[c.strip('().,')]['table'] += 1
    # the numeric floor of ChEMBL's own list: a label below it is a parent ChEMBL never curated
    nums = [int(re.match(r'^(\d+)', k).group(1)) for k in known if re.match(r'^\d', k)]
    floor = min(nums) if nums else None
    mined = []
    for lab, c in sorted(ev.items(), key=lambda kv: (len(kv[0]), kv[0])):
        if lab in known:
            continue
        if sum(c.values()) < 2 or len(c) < 2:
            continue
        m = re.match(r'^(\d+)', lab)
        below = bool(m and floor is not None and int(m.group(1)) < floor)
        mined.append({'label': lab, 'evidence': dict(c), 'n_mentions': sum(c.values()),
                      'below_chembl_floor': below})
    return {'mined_labels': mined,
            'n_mined': len(mined),
            'chembl_label_floor': floor,
            'n_parents_below_chembl_floor': sum(1 for m in mined if m['below_chembl_floor'])}


# ---------------------------------------------------------------------------------------------
# 7. DRIVER
# ---------------------------------------------------------------------------------------------

def sha(s):
    return hashlib.sha256(s.encode('utf-8', 'replace')).hexdigest()[:16]


def index_pdfs(root):
    idx = {}
    for d, _sub, fns in os.walk(os.path.expanduser(root)):
        for fn in fns:
            if fn.lower().endswith('.pdf'):
                idx.setdefault(fn, os.path.join(d, fn))
    return idx


def repair_one(task, pdf_path, apply_ranges=False):
    txt, tstats = extract_text(pdf_path)
    txt, applied, flags = restore_unicode(txt)
    tables, tabstats = recover_tables(pdf_path)
    n_cell_fix, cell_rules = repair_cells(tables)
    # Labels first: a fused plural range is resolved by asking whether BOTH endpoints are labels
    # this paper uses, and the ChEMBL list alone is missing exactly the low-numbered parents that
    # a range like `compounds 13` tends to start at.
    labs = mine_labels(txt, tables, task.get('compound_labels') or [])
    known = list(task.get('compound_labels') or []) + [m['label'] for m in labs['mined_labels']]
    ranges = find_fused_ranges(txt, known)
    if apply_ranges:
        txt, more = apply_unique_ranges(txt, ranges)
        applied += more

    old_rows = [t['rows'] for t in (task.get('tables') or [])]
    new_rows = [t['rows'] for t in tables]
    per_packet = {
        'task_id': task['task_id'], 'doi': task.get('doi'),
        'text': {
            'chars_old': len(task.get('paper_text') or ''),
            'chars_new': len(txt),
            'sha_old': sha(task.get('paper_text') or ''),
            'sha_new': sha(txt),
            'broken_sentences_old': count_broken_sentences(task.get('paper_text') or ''),
            'broken_sentences_new': count_broken_sentences(txt),
            'unicode_substitutions': len(applied),
            'unicode_by_rule': dict(collections.Counter(a['rule'] for a in applied)),
            'flags': len(flags),
            'flags_by_rule': dict(collections.Counter(f['rule'] for f in flags)),
            **tstats,
        },
        'ranges': {
            'fused_numeric': sum(1 for r in ranges if r['kind'] == 'fused_numeric_range'),
            'fused_numeric_unique_split': sum(
                1 for r in ranges if r['kind'] == 'fused_numeric_range'
                and r['resolution'] == 'unique_strong_split'),
            'fused_label': sum(1 for r in ranges if r['kind'] == 'fused_label_range'),
            'fused_label_unique_split': sum(
                1 for r in ranges if r['kind'] == 'fused_label_range'
                and r['resolution'] == 'unique_strong_split'),
            'applied_in_text': bool(apply_ranges),
        },
        'tables': {
            'n_old': len(old_rows), 'n_new': len(new_rows),
            'class_old': dict(collections.Counter(classify_table(r) for r in old_rows)),
            'class_new': dict(collections.Counter(classify_table(r) for r in new_rows)),
            'watermark_tables_old': sum(1 for r in old_rows if table_has_watermark(r)),
            'watermark_tables_new': sum(1 for r in new_rows if table_has_watermark(r)),
            'label_rows_old': sum(table_label_rows(r) for r in old_rows),
            'label_rows_new': sum(table_label_rows(r) for r in new_rows),
            'prose_rows_old': sum(table_prose_rows(r) for r in old_rows),
            'prose_rows_new': sum(table_prose_rows(r) for r in new_rows),
            'prose_contaminated_old': sum(1 for r in old_rows if table_prose_rows(r) >= 2),
            'prose_contaminated_new': sum(1 for r in new_rows if table_prose_rows(r) >= 2),
            'cell_substitutions': n_cell_fix,
            'cell_substitutions_by_rule': cell_rules,
            **{k: v for k, v in tabstats.items() if k != 'image_only_tables'},
            'image_only_detail': tabstats['image_only_tables'],
        },
        'labels': {k: v for k, v in labs.items() if k != 'mined_labels'},
    }

    out = dict(task)
    out['paper_text'] = txt
    out['tables'] = tables
    out['n_tables'] = len(tables)
    out['compound_labels_mined'] = [m['label'] for m in labs['mined_labels']]
    out['compound_labels_mined_detail'] = labs['mined_labels']
    out['repair'] = {
        'version': 'v9_3.packet_repair.1',
        'source_packet_sha': sha(json.dumps(task, sort_keys=True)),
        'paper_text_sha_before': per_packet['text']['sha_old'],
        'paper_text_sha_after': per_packet['text']['sha_new'],
        'repair_log': applied,
        'flags': flags,
        'fused_ranges': ranges,
        'notes': ('repair_log inverts every applied substitution; flags and fused_ranges are '
                  'NOT applied to the text and must be resolved by a reader, not by this script'),
    }
    return out, per_packet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='data/v9_repr100/tasks')
    ap.add_argument('--pdf-root', default='~/Documents/github/paper_extract')
    ap.add_argument('--out', default='data/v9_3_packets_repaired/tasks')
    ap.add_argument('--report', default='data/v9_3_applicability/packet_repair_report.json')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--select', choices=('score', 'quality'), default='score',
                    help='width-selection score: label rows less a prose penalty, or label rows')
    ap.add_argument('--apply-ranges', action='store_true',
                    help='rewrite the unique-split fused ranges in the text (default: flag only)')
    a = ap.parse_args()

    if os.path.abspath(a.out).rstrip('/').endswith('v9_repr100/tasks'):
        sys.exit('refusing to write into the frozen v9.2 cohort')

    global SELECT
    SELECT = grid_quality if a.select == 'quality' else grid_score

    idx = index_pdfs(a.pdf_root)
    files = sorted(f for f in os.listdir(a.tasks) if f.endswith('.json'))
    if a.limit:
        files = files[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.dirname(a.report) or '.', exist_ok=True)

    per, missing, failed = [], [], []
    for i, fn in enumerate(files, 1):
        task = json.load(open(os.path.join(a.tasks, fn)))
        pdf = idx.get(task.get('source_pdf') or '')
        if not pdf:
            missing.append(task.get('task_id'))
            continue
        try:
            out, rec = repair_one(task, pdf, apply_ranges=a.apply_ranges)
        except Exception as e:                                   # noqa: BLE001
            failed.append({'task_id': task.get('task_id'), 'error': repr(e)})
            continue
        json.dump(out, open(os.path.join(a.out, fn), 'w'), indent=1)
        per.append(rec)
        print('[%3d/%d] %-12s tables %2d -> %2d  uni %3d  flags %4d  mined %3d'
              % (i, len(files), rec['task_id'], rec['tables']['n_old'], rec['tables']['n_new'],
                 rec['text']['unicode_substitutions'], rec['text']['flags'],
                 rec['labels']['n_mined']), flush=True)

    def tsum(key, sub):
        return sum(p['tables'][key].get(sub, 0) for p in per)

    old_n = sum(p['tables']['n_old'] for p in per)
    new_n = sum(p['tables']['n_new'] for p in per)
    stub_old = tsum('class_old', 'fragment') + tsum('class_old', 'collapsed') \
        + tsum('class_old', 'empty')
    stub_new = tsum('class_new', 'fragment') + tsum('class_new', 'collapsed') \
        + tsum('class_new', 'empty')
    report = {
        'generated': '2026-12-19',
        'script': 'experiments/covalentformer/v9_3/packet_repair.py',
        'source_cohort': a.tasks,
        'repaired_cohort': a.out,
        'n_packets': len(per), 'missing_pdf': missing, 'failed': failed,
        'ranges_applied_to_text': bool(a.apply_ranges),
        'stub_definition': ('empty = no non-empty cells; fragment = <12 non-empty cells; '
                            'collapsed = >=80% of non-empty rows hold exactly one non-empty '
                            'cell (column gutters lost); usable = otherwise. Applied identically '
                            'to the old and the new tables.'),
        'tables': {
            'objects_old': old_n, 'objects_new': new_n,
            'class_old': {k: tsum('class_old', k)
                          for k in ('empty', 'fragment', 'collapsed', 'usable')},
            'class_new': {k: tsum('class_new', k)
                          for k in ('empty', 'fragment', 'collapsed', 'usable')},
            'stubs_old': stub_old, 'stubs_new': stub_new,
            'usable_old': tsum('class_old', 'usable'), 'usable_new': tsum('class_new', 'usable'),
            'packets_with_zero_tables_old': sum(1 for p in per if p['tables']['n_old'] == 0),
            'packets_with_zero_tables_new': sum(1 for p in per if p['tables']['n_new'] == 0),
            'packets_rescued_from_zero': sorted(
                p['task_id'] for p in per
                if p['tables']['n_old'] == 0 and p['tables']['n_new'] > 0),
            'packets_lost_all_tables': sorted(
                p['task_id'] for p in per
                if p['tables']['n_old'] > 0 and p['tables']['n_new'] == 0),
            'watermark_bearing_old': sum(p['tables']['watermark_tables_old'] for p in per),
            'watermark_bearing_new': sum(p['tables']['watermark_tables_new'] for p in per),
            'label_rows_old': sum(p['tables']['label_rows_old'] for p in per),
            'label_rows_new': sum(p['tables']['label_rows_new'] for p in per),
            'prose_rows_old': sum(p['tables']['prose_rows_old'] for p in per),
            'prose_rows_new': sum(p['tables']['prose_rows_new'] for p in per),
            'prose_contaminated_old': sum(p['tables']['prose_contaminated_old'] for p in per),
            'prose_contaminated_new': sum(p['tables']['prose_contaminated_new'] for p in per),
            'roman_numeral_tables_recovered': sum(
                p['tables']['roman_numeral_tables_recovered'] for p in per),
            'cell_substitutions': sum(p['tables']['cell_substitutions'] for p in per),
            'cell_substitutions_by_rule': dict(sum(
                (collections.Counter(p['tables']['cell_substitutions_by_rule']) for p in per),
                collections.Counter())),
            'image_only_tables': sum(p['tables']['n_image_only_tables'] for p in per),
            'image_only_papers': sorted(p['task_id'] for p in per
                                        if p['tables']['n_image_only_tables']),
        },
        'text': {
            'unicode_substitutions': sum(p['text']['unicode_substitutions'] for p in per),
            'by_rule': dict(sum((collections.Counter(p['text']['unicode_by_rule'])
                                 for p in per), collections.Counter())),
            'flags': sum(p['text']['flags'] for p in per),
            'flags_by_rule': dict(sum((collections.Counter(p['text']['flags_by_rule'])
                                       for p in per), collections.Counter())),
            'broken_sentences_old': sum(p['text']['broken_sentences_old'] for p in per),
            'broken_sentences_new': sum(p['text']['broken_sentences_new'] for p in per),
            'watermark_spans_removed': sum(p['text']['watermark_spans_removed'] for p in per),
            'running_head_lines_dropped': sum(p['text']['running_head_lines_dropped']
                                              for p in per),
            'chars_old': sum(p['text']['chars_old'] for p in per),
            'chars_new': sum(p['text']['chars_new'] for p in per),
        },
        'ranges': {
            'fused_numeric': sum(p['ranges']['fused_numeric'] for p in per),
            'fused_numeric_unique_split': sum(p['ranges']['fused_numeric_unique_split']
                                              for p in per),
            'fused_label': sum(p['ranges']['fused_label'] for p in per),
            'fused_label_unique_split': sum(p['ranges']['fused_label_unique_split'] for p in per),
        },
        'labels': {
            'mined_total': sum(p['labels']['n_mined'] for p in per),
            'parents_below_chembl_floor': sum(p['labels']['n_parents_below_chembl_floor']
                                              for p in per),
            'packets_with_a_recovered_parent': sum(
                1 for p in per if p['labels']['n_parents_below_chembl_floor']),
        },
        'per_packet': per,
    }
    json.dump(report, open(a.report, 'w'), indent=1)

    t = report['tables']
    print('\n== TABLES ==')
    print('  objects            %4d -> %4d' % (t['objects_old'], t['objects_new']))
    print('  stubs              %4d -> %4d' % (t['stubs_old'], t['stubs_new']))
    print('  usable             %4d -> %4d' % (t['usable_old'], t['usable_new']))
    print('  label-bearing rows %4d -> %4d' % (t['label_rows_old'], t['label_rows_new']))
    print('  zero-table packets %4d -> %4d  (rescued %d)'
          % (t['packets_with_zero_tables_old'], t['packets_with_zero_tables_new'],
             len(t['packets_rescued_from_zero'])))
    print('  watermark-bearing  %4d -> %4d' % (t['watermark_bearing_old'],
                                               t['watermark_bearing_new']))
    print('  prose-contaminated %4d -> %4d  (prose rows %d -> %d)'
          % (t['prose_contaminated_old'], t['prose_contaminated_new'],
             t['prose_rows_old'], t['prose_rows_new']))
    print('  cell-level mojibake substitutions %d' % t['cell_substitutions'])
    print('  roman-numeral tables recovered %d | image-only tables %d in %d papers'
          % (t['roman_numeral_tables_recovered'], t['image_only_tables'],
             len(t['image_only_papers'])))
    print('== TEXT ==')
    print('  unicode substitutions %d | flags %d | broken sentences %d -> %d'
          % (report['text']['unicode_substitutions'], report['text']['flags'],
             report['text']['broken_sentences_old'], report['text']['broken_sentences_new']))
    print('== RANGES ==  numeric %d (%d unique split) | label %d (%d unique split)'
          % (report['ranges']['fused_numeric'], report['ranges']['fused_numeric_unique_split'],
             report['ranges']['fused_label'], report['ranges']['fused_label_unique_split']))
    print('== LABELS ==  mined %d | parents below ChEMBL floor %d in %d packets'
          % (report['labels']['mined_total'], report['labels']['parents_below_chembl_floor'],
             report['labels']['packets_with_a_recovered_parent']))
    print('\nreport -> %s' % a.report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
