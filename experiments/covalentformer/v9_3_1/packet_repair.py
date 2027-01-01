#!/usr/bin/env python3
r"""Repair v9 packet text and tables: font-mojibake, dropped en dashes, stub tables, watermarks.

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
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))

if HERE not in sys.path:                     # importable as a module as well as runnable
    sys.path.insert(0, HERE)
import table_merge                                                   # noqa: E402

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
    # MEASURED, and why this is not one rule: the control bytes are a PER-PAPER font symbol map,
    # not one lost character. Over the 100 packets they stand for the degree sign (350 of 805,
    # always before a C), and ALSO for an accented e (Politecnico), a minus sign, a
    # multiplication sign, alpha, beta and phi -- in the same cohort. The first version rewrote
    # every one as an en dash, turning "90 degrees C" into "90 -C" and beta-cyclodextrin into
    # "--cyclodextrin". Only the degree reading has a tight enough gate; the rest are flagged.
    ('ctrl_byte_degree',
     re.compile(r'(?<=\d)([ \t]*)[\x01-\x08\x0b\x0c\x0e-\x1f][ \t]*(?=C\b)'),
     r'\1°', None,
     'a control byte before C after a number is the lost degree sign'),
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
    # REMOVED after auditing its own output. All 4 firings on the cohort were WRONG: in "lead
    # tetraacetate (4.85 g, 95%, 10.4 mmol)" the g is GRAMS, and the rule turned a reagent mass
    # and a yield into "4.85 >= 95%". A mass followed by a percentage yield has exactly the
    # shape the gate looked for, so no tightening is available: >= and <= are reported by the
    # bare_g_or_e_inequality flag and never rewritten.
    ('arrow_between_labels',
     re.compile(r'(?<=[\s(])(\d{1,3}[a-z]{0,2})\s+f\s+(\d{1,3}[a-z]{0,2})(?=[\s,.)])'),
     r'\1 → \2', None, 'a bare f between two compound labels is a mojibaked reaction arrow'),
    ('prime_zero',
     re.compile(r'(?<=\d)[ \t]0(?=[ \t]*[-‐-―][ \t]*[A-Za-z])'), '′', None,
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


RULE_REPL = {}

# --- FLAG ONLY. No gate exists that separates the damaged reading from a legitimate one, so
# these are reported with their offsets and never rewritten. -------------------------------------
FLAG_ONLY = [
    ('ctrl_byte_unresolved', re.compile(r'[\x01-\x08\x0b\x0c\x0e-\x1f]'),
     #: "MEASURED across this cohort" is internal framing that ships to the extractor inside the
     #: packet. It tells them they are part of a measured cohort, which is not theirs to know and
     #: changes nothing they do. The glyph list is the useful half and it is kept verbatim.
     'a control byte whose glyph this paper\'s font map does not pin down: in papers of this kind '
     'it has stood for the degree sign, a minus sign, a multiplication sign, an '
     'accented e, alpha, beta and phi, so it is left in place rather than guessed'),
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

# A dotted numeral is far more often a version, an EC number, a grant, a date, a beamline or a
# software/PDB identifier than a range whose en dash was dropped. MEASURED on the 100 packets:
# of 95 raw FUSED_NUM hits these account for the large majority, so the raw count is NOT a
# damage estimate and is reported separately from the in-context one.
NOT_A_RANGE = re.compile(
    r'(version|v\.?\s*\d|\bEC\s|\bMIM|grant|beamline|Prism|SYBYL|Schr\u00f6dinger|DIALS|'
    r'HKL\d|PyMOL|Glide|Maestro|AMBER|GROMACS|PDB|CCDC|ISBN|doi|agreement|\bno\.\s*\d)', re.I)
VERSIONY = re.compile(r'^\d{1,2}(\.\d{1,3}){2,}$')      # 1.7.6.4, 9.0.2, 3.2.1.45

# A fused decimal inside an NMR shift list is a LOST SEPARATOR, not a lost en dash:
# "126.4, 125.3, 113.2106.1, 93.5" is 113.2 and 106.1 with the comma gone. Every fused
# decimal this cohort actually contains is of this kind, so it gets its own label rather
# than being counted as range damage it is not.
NMR_CONTEXT = re.compile(r'(NMR|\u03b4\s|ppm|CDCl3|DMSO|MHz)', re.I)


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
        nmr = bool(NMR_CONTEXT.search(ctx))
        excluded = bool(NOT_A_RANGE.search(ctx)) or bool(VERSIONY.match(tok))
        cands = [] if excluded else split_fused_number(tok)
        strong = [c for c in cands if c['confidence'] == 'strong']
        out.append({'kind': ('fused_nmr_shift_list' if (nmr and not excluded)
                             else 'fused_numeric_range'),
                    'offset': m.start(), 'text': tok,
                    'context': ctx, 'candidates': cands,
                    'excluded_as_identifier': excluded,
                    'separator_lost': ('comma, inside an NMR shift list' if nmr else None),
                    'resolution': ('excluded: reads as a version or identifier, not a range'
                                   if excluded else
                                   'unique_strong_split' if len(strong) == 1
                                   else 'ambiguous: %d candidate splits' % len(cands)),
                    'suggested': (strong[0]['left'] + '\u2013' + strong[0]['right'])
                                 if (len(strong) == 1 and not excluded) else None,
                    'in_measurement_context': (bool(RANGE_CONTEXT.search(ctx))
                                               and not excluded)})
    for m in FUSED_LABEL.finditer(txt):
        digits = m.group(2)
        # THE DECISIVE TEST, and why the first version of this detector was useless: `compounds
        # 37` in "compounds 37 and 38" is no fusion at all -- 37 is a label the paper uses. A
        # dropped en dash leaves a number the paper does NOT use as a label whose two halves it
        # does. Ungated, this reported 204 hits of which essentially none were fusions.
        if digits in labset:
            continue
        ctx = txt[max(0, m.start() - 60):m.end() + 60].replace('\n', ' ')
        splits = []
        for i in range(1, len(digits)):
            a, b = digits[:i], digits[i:]
            if a in labset and b in labset and int(a) < int(b):
                splits.append({'left': a, 'right': b, 'confidence': 'strong',
                               'why': 'the fused form is not a label of this paper; both '
                                      'halves are'})
        strong = [x for x in splits if x['confidence'] == 'strong']
        out.append({'kind': 'fused_label_range', 'offset': m.start(),
                    'text': m.group(0), 'context': ctx, 'candidates': splits,
                    'fused_form_is_a_known_label': False,
                    'resolution': ('unique_strong_split' if len(strong) == 1
                                   else 'ambiguous: %d candidate splits' % len(splits)),
                    'suggested': ('%s %s\u2013%s' % (m.group(1), strong[0]['left'],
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
# The line start is what separates a caption from a prose cross-reference; the title's own first
# character must NOT be constrained. Requiring an uppercase letter there threw away real
# captions whose title begins lowercase -- "Table 1. pIC50 Data for All Compounds" cost
# doc_107281 its only table, and the shape recurs with cis-, trans-, n- and alpha- titles.
CAPTION_LINE = re.compile(r'^[ \t]*Table[ \t]+(\d{1,2}|%s)\b[ \t]*(\(continued\s*\)?)?'
                          r'[.:–—]?[ \t]*' % ROMAN)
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

# Which uncovered v9.2 tables are carried alongside the rebuild. See table_merge.keep_policy.
KEEP_POLICY = 'usable'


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
    n_side_by_side = 0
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
                # TWO TABLES UNDER ONE CAPTION. v9/reconstruct_tables.py split a grid whose
                # header repeats a compound-label word; this rebuild did not, so three of
                # doc_126152's regions arrived as one object where the v9.2 packet had two, and
                # every right-hand compound was pairing with a left-hand potency. Reinstated.
                halves = table_merge.split_side_by_side(tab, score=grid_score)
                if len(halves) > 1:
                    n_side_by_side += 1
                for hi, half in enumerate(halves):
                    half = [r for r in half if any(c.strip() for c in r)]
                    if not half:
                        continue
                    out.append({'table': num,
                                'table_number': int(num) if num.isdigit()
                                else roman_to_int(num),
                                'page': pno + 1, 'full_width': full,
                                'continuation': is_cont,
                                'half': hi if len(halves) > 1 else None,
                                'n_rows': len(half),
                                'n_cols': max((len(r) for r in half), default=0),
                                'rows': half})
    finally:
        doc.close()
    return out, {'tables_announced': len(announced),
                 'regions_built': len(out),
                 'side_by_side_regions_split': n_side_by_side,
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

def drop_prose_rows(tables):
    """Remove rows that are PURELY body prose, keeping them on the table for audit.

    A row every one of whose non-empty cells is a prose cell, and which carries no compound
    label, is the neighbouring paragraph bleeding into the grid. It is removed from `rows` and
    kept verbatim in `rows_dropped_as_prose`, so nothing is destroyed and the decision is
    reviewable. A mixed row -- prose in one cell, a label or a value in another -- is KEPT,
    because a footnote attached to a data row is part of the table.
    """
    n = 0
    for t in tables:
        keep, dropped = [], []
        for r in t['rows']:
            ne = [c for c in r if c and c.strip()]
            if (ne and all(PROSE_CELL.match(c.strip()) for c in ne)
                    and not any(LABEL_CELL.match(c.strip()) for c in ne)):
                dropped.append(r)
                continue
            keep.append(r)
        if dropped and keep:
            t['rows'] = keep
            t['n_rows'] = len(keep)
            t['rows_dropped_as_prose'] = dropped
            n += len(dropped)
    return n


def clean_original_table(rows):
    """Apply the repair's own cleanups to a table kept from the v9.2 packet.

    An original table is only kept when the rebuild did not cover it, so it arrives carrying the
    damage the rebuild exists to remove: watermark shards in its cells, `(` for plus-minus, `)`
    for `=`. Re-running the SAME gated rules on it is what keeps the cohort's watermark-bearing
    count at 0 and its mojibake fixes uniform -- a kept original must not be a second, dirtier
    schema inside the same packet.

    Rows removed here (pure-prose rows, all-watermark rows) stay reachable verbatim in the
    packet's `tables_original`, so nothing is destroyed. Reverting the cleanup when it would
    demote the table out of `usable` is the caller's job (table_merge._adopt).
    """
    rows = [[(c or '').strip() for c in r] for r in rows]
    rows = [r for r in rows
            if any(r) and not all(not c or WATERMARK_CELL.match(c) for c in r)]
    rows = [[('' if (c and WATERMARK_CELL.match(c) and not LABEL_CELL.match(c)) else c)
             for c in r] for r in rows]
    rows = [r for r in rows if any(c.strip() for c in r)]
    holder = [{'rows': rows}]
    repair_cells(holder)
    drop_prose_rows(holder)
    return holder[0]['rows']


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


def per_packet_usable(rows_list):
    return sum(1 for r in rows_list if classify_table(r) == 'usable')


def repair_one(task, pdf_path, apply_ranges=False):
    txt, tstats = extract_text(pdf_path)
    txt, applied, flags = restore_unicode(txt)
    tables, tabstats = recover_tables(pdf_path)
    n_prose_dropped = drop_prose_rows(tables)
    n_cell_fix, cell_rules = repair_cells(tables)

    # PER-TABLE SELECTION against the v9.2 packet. The rebuild is a large net gain but it is not
    # uniformly a gain: measured over the cohort, 12 packets came out with fewer usable tables
    # than they went in with. The regression is at TABLE granularity -- doc_126152 gains three
    # and loses two in the same packet -- so the choice is made per table, never per packet, and
    # the pre-repair list is preserved whatever the choice (see table_merge).
    old_tables = task.get('tables') or []
    merged, selection = table_merge.merge_tables(
        old_tables, tables, classify_table,
        is_label=lambda c: bool(LABEL_CELL.match(c)),
        is_watermark=lambda c: bool(WATERMARK_CELL.match(c)),
        is_prose=lambda c: bool(PROSE_CELL.match(c)),
        clean=clean_original_table, keep=table_merge.keep_policy(KEEP_POLICY))
    # Labels first: a fused plural range is resolved by asking whether BOTH endpoints are labels
    # this paper uses, and the ChEMBL list alone is missing exactly the low-numbered parents that
    # a range like `compounds 13` tends to start at.
    labs = mine_labels(txt, merged, task.get('compound_labels') or [])
    known = list(task.get('compound_labels') or []) + [m['label'] for m in labs['mined_labels']]
    ranges = find_fused_ranges(txt, known)
    if apply_ranges:
        txt, more = apply_unique_ranges(txt, ranges)
        applied += more

    old_rows = [t['rows'] for t in old_tables]
    new_rows = [t['rows'] for t in tables]
    mrg_rows = [t['rows'] for t in merged]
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
            'fused_numeric_raw_hits': sum(1 for r in ranges
                                          if r['kind'] == 'fused_numeric_range'),
            'fused_numeric_excluded_as_identifier': sum(
                1 for r in ranges if r['kind'] == 'fused_numeric_range'
                and r['excluded_as_identifier']),
            'fused_numeric': sum(1 for r in ranges if r['kind'] == 'fused_numeric_range'
                                 and not r['excluded_as_identifier']),
            'fused_numeric_in_measurement_context': sum(
                1 for r in ranges if r['kind'] == 'fused_numeric_range'
                and r['in_measurement_context']),
            'fused_nmr_shift_list': sum(1 for r in ranges
                                        if r['kind'] == 'fused_nmr_shift_list'),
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
            # _old = the frozen v9.2 packet; _new = this rebuild alone; _merged = WHAT SHIPS,
            # i.e. the rebuild plus every original table the rebuild did not cover. The guard is
            # merged-vs-old; _new is reported so the rebuild's own gains stay visible.
            'n_old': len(old_rows), 'n_new': len(new_rows), 'n_merged': len(mrg_rows),
            'class_old': dict(collections.Counter(classify_table(r) for r in old_rows)),
            'class_new': dict(collections.Counter(classify_table(r) for r in new_rows)),
            'class_merged': dict(collections.Counter(classify_table(r) for r in mrg_rows)),
            'usable_old': sum(1 for r in old_rows if classify_table(r) == 'usable'),
            'usable_new': sum(1 for r in new_rows if classify_table(r) == 'usable'),
            'usable_merged': sum(1 for r in mrg_rows if classify_table(r) == 'usable'),
            'kept_from_original': sum(1 for t in merged if t['source'] == 'original'),
            'kept_unique_content': sum(1 for t in merged
                                       if t.get('selection_reason') == 'original_unique_content'),
            'kept_for_count_parity': sum(1 for t in merged
                                         if t.get('selection_reason') == 'original_count_parity'),
            'cleaning_reverted': sum(1 for t in merged if t.get('cleaning_reverted')),
            'selection': selection,
            'watermark_tables_old': sum(1 for r in old_rows if table_has_watermark(r)),
            'watermark_tables_new': sum(1 for r in new_rows if table_has_watermark(r)),
            'watermark_tables_merged': sum(1 for r in mrg_rows if table_has_watermark(r)),
            'label_rows_old': sum(table_label_rows(r) for r in old_rows),
            'label_rows_new': sum(table_label_rows(r) for r in new_rows),
            'label_rows_merged': sum(table_label_rows(r) for r in mrg_rows),
            'prose_rows_old': sum(table_prose_rows(r) for r in old_rows),
            'prose_rows_new': sum(table_prose_rows(r) for r in new_rows),
            'prose_rows_merged': sum(table_prose_rows(r) for r in mrg_rows),
            'prose_contaminated_old': sum(1 for r in old_rows if table_prose_rows(r) >= 2),
            'prose_contaminated_new': sum(1 for r in new_rows if table_prose_rows(r) >= 2),
            'prose_contaminated_merged': sum(1 for r in mrg_rows if table_prose_rows(r) >= 2),
            'prose_rows_dropped': n_prose_dropped,
            'cell_substitutions': n_cell_fix,
            'cell_substitutions_by_rule': cell_rules,
            **{k: v for k, v in tabstats.items() if k != 'image_only_tables'},
            'image_only_detail': tabstats['image_only_tables'],
        },
        'labels': {k: v for k, v in labs.items() if k != 'mined_labels'},
    }

    out = dict(task)
    out['paper_text'] = txt
    out['tables'] = merged
    out['n_tables'] = len(merged)
    # THE PRE-REPAIR TABLES, VERBATIM. Kept on every packet whatever the selection decided, so
    # no table that was once usable is ever unreachable to a reviewer -- including the ones the
    # selection judged superseded, and including the rows the cleanup removed from a kept table.
    out['tables_original'] = old_tables
    out['n_tables_original'] = len(old_tables)
    out['tables_rebuilt_only'] = len(tables)
    out['table_selection'] = {
        'rule': ('tables = every rebuilt table, plus every v9.2 table whose data cells the '
                 'rebuild does not cover (coverage < %.2f of the original\'s non-furniture '
                 'cells), plus any further v9.2 usable table needed to keep the packet from '
                 'ending with fewer usable tables than it started with. Each table carries '
                 'source / selection_reason / content_coverage_by_repair / classification.'
                 % table_merge.COVER_T),
        'usable_original': per_packet_usable(old_rows),
        'usable_rebuilt': per_packet_usable(new_rows),
        'usable_shipped': per_packet_usable(mrg_rows),
        'decisions': selection,
    }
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
        # A-20/A-24: the 1000x error on doc_98319 reached a consumer unflagged for one reason --
        # the extractor diagnosed it correctly and there was nowhere downstream to put the
        # warning. This block is that place. It is additive and classifies the flags already
        # above it; it never changes a value and never suppresses a flag.
        'unit_suspect': unit_suspect(flags, applied),
        'notes': ('repair_log inverts every applied substitution; flags and fused_ranges are '
                  'NOT applied to the text and must be resolved by a reader, not by this script. '
                  'unit_suspect classifies those flags into damage that yields a DIFFERENT REAL '
                  'unit or number (dangerous: it parses cleanly and is wrong by a factor) and '
                  'damage that yields a non-unit (benign: it fails loudly). An exporter must '
                  'carry unit_suspect.unit_suspect and its per-site offsets to the consumer.'),
    }
    return out, per_packet


# =============================================================================================
# v9.3.1 ADDITIONS (workstream C: PDF evidence / rendered-page access)
#
# Three things the 200-pair audit proved were missing, all of them downstream of a packet that
# is otherwise well-formed:
#
#   7.  UNIT-DAMAGE SEVERITY. `restore_unicode` already separates repairs from flags, but every
#       flag lands in one undifferentiated list, so the flag that means "this number may be
#       1000x wrong" is stored beside the flag that means "a superscript lost its formatting".
#       A-20 traced a real 1000x error end to end on doc_98319 and found the chain ends here:
#       the extractor diagnosed the lost micro sign correctly, and the consumer still inherited
#       `mM` with no warning because there was nowhere for the warning to live.
#   8.  NUMERIC-CELL PRESERVATION. The repair rewrites characters inside table cells. Nothing
#       checked that it never changes a NUMBER. This is the guard that makes the claim testable.
#   9.  QUOTE CONTAMINATION. Packet linearisation splices page furniture and whole table dumps
#       into the middle of quoted sentences (doc_16893 three times, doc_13344's ~2.5k-character
#       strategy_quote). The spans are verbatim-present and therefore pass a containment check
#       while being unusable as quotes, so a checker that only tests containment accepts them.
# =============================================================================================

# ---------------------------------------------------------------------------------------------
# 7. UNIT-DAMAGE SEVERITY
# ---------------------------------------------------------------------------------------------
# THE DISTINCTION THAT MATTERS, and the one the audit says must never be conflated:
#
#   DANGEROUS -- the damage produces a DIFFERENT REAL UNIT or a different real number. Nothing
#   downstream errors; a consumer reads a well-formed value that is wrong by a factor. `mM`
#   standing in for a lost micro sign is the canonical case and it is a 1000x error (doc_98319,
#   doc_73823). These must reach the consumer as a flag.
#
#   BENIGN -- the damage produces a NON-unit or a non-number. `10-8` for 10^-8 is not a unit and
#   not a number any parser accepts, so it fails loudly rather than silently. Reported for
#   completeness and never escalated.
#
# `factor` is the magnitude a dangerous misreading would introduce, where one is defined. It is
# documentation of the stake, not a correction: nothing here rewrites a unit.
DANGEROUS, BENIGN, REPAIRED = 'dangerous', 'benign', 'repaired'

FLAG_TAXONOMY = {
    # --- dangerous, unit channel -------------------------------------------------------------
    'ambiguous_molarity_mM': (DANGEROUS, 'unit', 1000,
        #: The internal finding id and the two internal paper ids are dropped from the SHIPPED
        #: text. They are provenance for us and noise to an extractor, and both named papers are
        #: in the confirmation cohort -- so citing them told an external reader that another of
        #: their own assignments was one of our examples. The warning itself is unchanged.
        'mM may be a real millimolar or a microM whose micro sign the PDF font dropped. Both '
        'parse as a valid unit, so a consumer reading the structured field inherits a 1000x '
        'error with nothing to warn it. This has happened in real papers; treat it as live.'),
    'ambiguous_molarity_pM': (DANGEROUS, 'unit', 1000000,
        'pM may be a real picomolar or a microM whose micro sign was dropped: a 1e6 error that '
        'parses cleanly either way.'),
    'molarity_dropped': (DANGEROUS, 'unit', None,
        'an endpoint header whose molarity was truncated to a single letter ("IC50, u"): the '
        'unit is unrecoverable from the text layer and any default a consumer applies is a guess.'),
    'orphan_micro_sign': (DANGEROUS, 'unit', None,
        'a micro sign with no unit after it: the unit was dropped, so the magnitude is '
        'unanchored.'),
    # --- dangerous, numeric channel ----------------------------------------------------------
    'endash_as_e': (DANGEROUS, 'numeric', None,
        'a bare e between two digits is either a dropped en dash (a RANGE) or an exponent. '
        '"4.6e9" parses as a single valid number under both readings and they differ by orders '
        'of magnitude.'),
    'ctrl_byte_unresolved': (DANGEROUS, 'numeric', None,
        'a control byte whose glyph this font map does not pin down. Between two digits it is a '
        'dropped en dash and the range fuses into one plausible number (a real case read as '
        '"75\x0180", i.e. 75-80); elsewhere it has stood for degree, minus, times, an accented '
        'e, alpha, beta and phi.'),
    # --- dangerous, structure channel --------------------------------------------------------
    'C1_chlorine_or_ring': (DANGEROUS, 'structure', None,
        'C1 is either a mojibaked Cl or a genuine ring-closure/carbon-1 label. Both are valid '
        'SMILES tokens, so the wrong reading yields a well-formed but different molecule.'),
    # --- benign ------------------------------------------------------------------------------
    'bare_g_or_e_inequality': (BENIGN, 'typography', None,
        'a bare g/e before a number may be a mojibaked >=/<=, but "g 95" is not a number and not '
        'a unit: a parser rejects it rather than misreading it.'),
    'star_plusminus': (BENIGN, 'typography', None,
        'a star between two numbers may be a plus-minus or a significance marker; neither '
        'reading changes the central value.'),
}

# Repairs that CHANGE A UNIT. Applied ones are gated tightly enough to be safe, but a unit that
# the pipeline rewrote is a fact the consumer is entitled to see, so they are surfaced too.
UNIT_REPAIRS = {
    'lM_to_microM': (REPAIRED, 'unit', 1000,
        'lM restored to microM: lM is not a unit in this corpus, and left alone it would be read '
        'as millimolar-adjacent noise or dropped.'),
    'lm_to_microm_paren': (REPAIRED, 'unit', 1000, 'lm restored to microm.'),
    'superscript_power_of_ten': (BENIGN, 'numeric', None,
        '10-8 made explicit as 10^-8. The damaged form is not a unit and not a parseable number, '
        'so this is the BENIGN class: it fails loudly, it does not mislead. Named here only so '
        'that it is never counted with the micro-sign faults.'),
}


def classify_flag(name):
    """-> (severity, channel, factor, why) for a flag or applied-rule name. Unknown -> benign."""
    if name in FLAG_TAXONOMY:
        return FLAG_TAXONOMY[name]
    if name in UNIT_REPAIRS:
        return UNIT_REPAIRS[name]
    return (BENIGN, 'typography', None, 'not in the damage taxonomy; reported, not escalated')


def classify_flags(flags, applied=()):
    """Annotate `restore_unicode`'s output in place-ish. -> (annotated_flags, annotated_applied)."""
    out = []
    for f in flags or []:
        sev, chan, factor, why = classify_flag(f.get('rule'))
        g = dict(f)
        g.update({'severity': sev, 'channel': chan, 'magnitude_factor': factor,
                  'severity_why': why})
        out.append(g)
    ap = []
    for a in applied or []:
        sev, chan, factor, why = classify_flag(a.get('rule'))
        b = dict(a)
        b.update({'severity': sev, 'channel': chan, 'magnitude_factor': factor})
        ap.append(b)
    return out, ap


def unit_suspect(flags, applied=()):
    """The packet-level block A-20 and A-24 say must exist and must survive to the consumer.

    -> {'unit_suspect': bool, 'worst_factor', 'by_channel', 'dangerous': [...],
        'n_benign', 'note'}

    `unit_suspect` is True when ANY dangerous unit-channel or numeric-channel damage was found,
    because those are the two channels in which a wrong reading is still a well-formed value.
    Structure-channel damage is reported but does not raise the unit flag: it is a different
    defect with a different consumer.
    """
    fl, ap = classify_flags(flags, applied)
    danger = [f for f in fl if f['severity'] == DANGEROUS]
    by_chan = collections.Counter(f['channel'] for f in danger)
    factors = [f['magnitude_factor'] for f in danger if f['magnitude_factor']]
    rolled = collections.OrderedDict()
    for f in danger:
        e = rolled.setdefault(f['rule'], {'rule': f['rule'], 'severity': f['severity'],
                                          'channel': f['channel'],
                                          'magnitude_factor': f['magnitude_factor'],
                                          'why': f['severity_why'], 'n': 0, 'examples': []})
        e['n'] += 1
        if len(e['examples']) < 5:
            e['examples'].append({'offset': f.get('offset'), 'text': f.get('text')})
    return {
        # Separated, not summed. The brief's instruction -- "do not conflate" the damage that
        # yields a different real UNIT with the damage that yields a non-unit -- applies one
        # level deeper too: unit-channel and numeric-channel damage are both dangerous, but they
        # are different defects with different remedies, and the numeric channel is an order of
        # magnitude more common (measured: 79/100 packets carry dangerous damage of some channel;
        # the numeric channel alone accounts for 503 sites on doc_98319). Summing them makes the
        # unit flag useless.
        'unit_suspect': bool(by_chan['unit']),
        'numeric_suspect': bool(by_chan['numeric']),
        'structure_suspect': bool(by_chan['structure']),
        'n_dangerous': len(danger),
        'n_benign': sum(1 for f in fl if f['severity'] == BENIGN),
        'worst_factor': max(factors) if factors else None,
        'by_channel': dict(by_chan),
        'dangerous': list(rolled.values()),
        'unit_repairs_applied': [a for a in ap if a['channel'] == 'unit'],
        'note': ('unit_suspect is True when UNIT-channel damage was found: a reading that parses '
                 'cleanly as a real unit and is wrong by a factor. It must '
                 'be carried into any export of this packet\'s records: a real 1000x '
                 'error has been traced to the single fact that there was nowhere for this flag '
                 'to live. Damage '
                 'that produces a NON-unit (10-8 for 10^-8) is counted under n_benign and is '
                 'never escalated: it fails loudly instead of misleading.'),
    }


# ---------------------------------------------------------------------------------------------
# 8. NUMERIC-CELL PRESERVATION GUARD
# ---------------------------------------------------------------------------------------------
# What a repair must never do to a table that DID come through as text: change a number. The
# gated rules touch characters next to digits (the degree sign, plus-minus, the multiplication
# sign, powers of ten), so "it is obviously safe" is not good enough -- this measures it.
NUM_IN_CELL = re.compile(r'(?<![A-Za-z0-9.])\d+(?:[.,]\d+)?(?![A-Za-z0-9])')
UNIT_IN_CELL = re.compile(r'(?<![A-Za-z])(?:[numpµμ]M|nmol|µmol|mol|mg|kg|%|nm|min|h|s)\b')


def numeric_fingerprint(tables):
    """-> {(table, half, row, col): (numeric_tokens, unit_tokens)} over a packet's tables.

    Keyed by position so a repair that MOVES a value is caught as well as one that edits it.
    """
    fp = {}
    for t in tables or []:
        key0 = (str(t.get('table')), t.get('half'))
        for ri, row in enumerate(t.get('rows') or []):
            for ci, cell in enumerate(row):
                cell = cell or ''
                nums = tuple(NUM_IN_CELL.findall(cell))
                units = tuple(UNIT_IN_CELL.findall(cell))
                if nums or units:
                    fp[key0 + (ri, ci)] = (nums, units)
    return fp


def check_cell_preservation(before_tables, after_tables, allow_unit_repair=True):
    """Did the repair preserve every numeric cell and its unit? -> a report, never a mutation.

    A unit token is allowed to CHANGE only in the direction the unit repairs run (mM/lM -> µM),
    and only when `allow_unit_repair`; a NUMERIC token may never change at all.
    """
    b, a = numeric_fingerprint(before_tables), numeric_fingerprint(after_tables)
    lost, num_changed, unit_changed = [], [], []
    for k, (bn, bu) in b.items():
        if k not in a:
            lost.append({'cell': list(k), 'numbers': list(bn), 'units': list(bu)})
            continue
        an, au = a[k]
        if an != bn:
            num_changed.append({'cell': list(k), 'before': list(bn), 'after': list(an)})
        if au != bu:
            rec = {'cell': list(k), 'before': list(bu), 'after': list(au)}
            benign = allow_unit_repair and all(
                x in ('µM', 'μM', 'µm') or y in ('lM', 'mM', 'pM')
                for x, y in zip(au + ('',) * len(bu), bu + ('',) * len(au)) if x != y)
            rec['accepted_as_unit_repair'] = bool(benign)
            unit_changed.append(rec)
    return {'n_cells_before': len(b), 'n_cells_after': len(a),
            'n_numeric_tokens_before': sum(len(v[0]) for v in b.values()),
            'n_numeric_tokens_after': sum(len(v[0]) for v in a.values()),
            'cells_lost': lost, 'numbers_changed': num_changed, 'units_changed': unit_changed,
            'ok': not lost and not num_changed
            and all(u['accepted_as_unit_repair'] for u in unit_changed)}


# ---------------------------------------------------------------------------------------------
# 9. QUOTE CONTAMINATION AND SENTENCE-WISE VERIFICATION
# ---------------------------------------------------------------------------------------------
# A-17 and A-7: `objective_quote` on doc_16893 carries a page header and two whole tables inside
# one span; doc_13344's ~2,470-character strategy_quote wraps the masthead, the copyright line
# and a scheme caption around two genuine sentences. Measured here over the 747 quote spans of
# the 200 audited records: 110 (14.7%) carry page furniture spliced into the MIDDLE of the span.
#
# A MEASURED CORRECTION to the brief that commissioned this. The brief's stated worry was that
# whole-span quote checking would produce FALSE FABRICATION CALLS on these spans. It does not,
# on this cohort: 718 of 747 spans (96.1%) are verbatim-present as whole spans, splitting them
# into sentences recovers ZERO further spans, and not one of the 29 failures has all its
# sentences present (they are a06's CONSTRUCTED table-derived quotes, which a containment check
# is right to reject). The real defect runs the other way: a 2,500-character span that is mostly
# table dump PASSES containment and is accepted, so a checker that only tests containment
# accepts an unusable quote. Hence `quote_contamination`, which is a usability test, and
# `verify_quote`, which reports both readings so a caller can tell the two apart.

SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z(“"‘\d])')
QUOTE_GAP = ' ... '

# Furniture that is only furniture when it is spliced INTO a span; a leading or trailing
# cross-reference ("...(Table 2)") is how authors write and is not contamination.
SPAN_FURNITURE = [
    ('running_head', re.compile(
        r'(Journal of Medicinal Chemistry|J\.\s?Med\.\s?Chem\.|Bioorganic (&|and) Medicinal'
        r' Chemistry( Letters)?|European Journal of Medicinal Chemistry|ACS Medicinal Chemistry'
        r' Letters)', re.I)),
    ('issn_or_doi', re.compile(r'(\b\d{4}-\d{3}[\dX]\b|\bdoi[:/]|\b10\.\d{4}/)', re.I)),
    ('copyright', re.compile(
        r'(©|\(c\)\s*(19|20)\d\d|Copyright|All rights reserved|'
        r'Abstract published in Advance)', re.I)),
    ('watermark', re.compile(
        r'(Downloaded\s+(via|by|from)|pubs\.acs\.org/sharingguidelines|user on \d)', re.I)),
]
# A table DUMP is not a cross-reference, and telling them apart is the whole difficulty: "the
# data of Table 1 show that..." is how authors write, while "...when these reactions were per
# Table 2. Solubility, Chloroform-Buffer Partition Coefficients, and in Vitro Corneal
# Permeability of Some Sulfonamide CA Inhibitors... Table 3. IOP Lowering in Normotensive
# Rabbits..." is four captions and two table bodies spliced into one sentence (doc_16893/e2).
#
# The discriminator is TYPESETTING, not prose: a journal CAPTION is "Table N." or "Table N:"
# followed by a capital, or "Table N (Continued)". A cross-reference is followed by lowercase, a
# bracket or a conjunction. Measured over the 756 audited quote spans this scores 9 spans and
# every one is a genuine splice, while a content-density gate missed doc_16893/e2 entirely
# (its captions are followed by more caption, and the cells come later in the span).
TABLE_CAPTION_IN_SPAN = re.compile(
    r'Table\s+(\d{1,2}|%s)\b\s*(?:\(\s*[Cc]ontinued\s*\)|[.:]\s+[A-Z(])' % ROMAN)


def norm_quote(s):
    """Fold a span and the paper text onto the same string for containment.

    Deliberately mirrors check_my_submission.py's own normaliser -- NFKC, soft hyphen, dash and
    curly-quote folding, control bytes to space, every hyphen deleted, whitespace removed -- so
    that a verdict reached here and a verdict reached by the checker cannot disagree for
    normalisation reasons. It is duplicated rather than imported because the checker builds its
    normaliser as a closure inside main(); if that ever becomes importable, import it.
    """
    s = unicodedata.normalize('NFKC', s).replace('­', '')
    for a, b in (('–', '-'), ('—', '-'), ('−', '-'), ('‘', "'"),
                 ('’', "'"), ('“', '"'), ('”', '"')):
        s = s.replace(a, b)
    s = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', ' ', s)
    s = s.replace('-', '')
    s = re.sub(r'([/(\[])\s+', r'\1', s)
    s = re.sub(r'\s+([)\]/])', r'\1', s)
    return re.sub(r'\s+', '', s).lower()


def split_sentences(span):
    """-> [sentence] across the ' ... ' elision joints as well as sentence ends."""
    out = []
    for seg in span.split(QUOTE_GAP):
        for s in SENT_SPLIT.split(seg):
            if s.strip():
                out.append(s.strip())
    return out


def _is_table_dump(chunk):
    """A run of text that is table CELLS rather than prose."""
    toks = chunk.split()
    if len(toks) < 8:
        return False
    nums = sum(1 for t in toks if NUM_IN_CELL.fullmatch(t.strip('(),;')))
    # cell content is dense in bare numbers and carries almost no sentence punctuation
    return nums >= 4 and nums / len(toks) >= 0.18 and chunk.count('. ') <= 1


def span_furniture(span, edge=10):
    """Page furniture and table dumps spliced INTO a span. -> [{kind, offset, text}].

    `edge` leaves the first and last few characters alone, because a span that merely BEGINS or
    ENDS on a cross-reference is normal authorial prose.
    """
    hits = []
    n = len(span)
    for kind, rx in SPAN_FURNITURE:
        for m in rx.finditer(span):
            if edge < m.start() < n - edge:
                hits.append({'kind': kind, 'offset': m.start(), 'text': m.group(0)[:80]})
    for m in TABLE_CAPTION_IN_SPAN.finditer(span):
        if not (edge < m.start() < n - edge):
            continue
        kind = ('table_dump' if _is_table_dump(span[m.end():m.end() + 400])
                else 'table_caption')
        hits.append({'kind': kind, 'offset': m.start(),
                     'text': span[m.start():m.start() + 120]})
    hits.sort(key=lambda h: h['offset'])
    return hits


def quote_contamination(span):
    """Is this span usable AS A QUOTE, independently of whether it is verbatim-present?

    -> {n_chars, n_sentences, furniture, n_furniture, furniture_kinds, verdict}

    `verdict` is 'clean', 'cross_reference_only' or 'spliced'. A span is only 'spliced' when real
    page furniture or table cell content sits INSIDE it, which is the state that makes a
    verbatim-present span unusable.
    """
    f = span_furniture(span)
    sents = split_sentences(span)
    kinds = sorted({h['kind'] for h in f})
    verdict = 'spliced' if f else 'clean'
    return {'n_chars': len(span), 'n_sentences': len(sents), 'furniture': f,
            'n_furniture': len(f), 'furniture_kinds': kinds, 'verdict': verdict}


def verify_quote(span, paper_text=None, norm_text=None):
    """Verify a quote BOTH ways and report both, so a caller never conflates them.

    -> {whole_span_found, sentences: [{text, found}], n_sentences_found, all_sentences_found,
        false_fabrication_risk, contamination}

    `false_fabrication_risk` is True only in the state that would make a whole-span checker wrong:
    the span fails containment while every one of its sentences passes. Measured over the 747
    audited quote spans, that state does not occur -- so a checker reporting it should be
    believed, and the span should be read as a constructed quote (A-26), not as a splice.
    """
    nt = norm_text if norm_text is not None else (norm_quote(paper_text or ''))
    segs = [s for s in span.split(QUOTE_GAP) if s.strip()]
    whole = bool(nt) and all(norm_quote(s) in nt for s in segs)
    sents = []
    for s in split_sentences(span):
        ns = norm_quote(s)
        if len(ns) < 15:                       # too short to be evidence either way
            continue
        sents.append({'text': s[:160], 'found': bool(nt) and ns in nt})
    nfound = sum(1 for s in sents if s['found'])
    allf = bool(sents) and nfound == len(sents)
    return {'whole_span_found': whole, 'sentences': sents,
            'n_sentences': len(sents), 'n_sentences_found': nfound,
            'all_sentences_found': allf,
            'false_fabrication_risk': bool(not whole and allf),
            'contamination': quote_contamination(span)}


QUOTE_FIELDS = ('change_quote', 'objective_quote', 'hypothesis_quote', 'strategy_quote',
                'constraints_quote', 'mechanism_quote', 'intent_pair_link_quote',
                'hypothesis_role_quote')


def audit_record_quotes(record, norm_text):
    """Every quote field of one flattened record. -> [{field, ...verify_quote()}]."""
    out = []
    for f in QUOTE_FIELDS:
        span = (record.get(f) or '').strip()
        if not span:
            continue
        v = verify_quote(span, norm_text=norm_text)
        v['field'] = f
        v['pair_uid'] = record.get('pair_uid')
        out.append(v)
    return out


# ---------------------------------------------------------------------------------------------
# v9.3.1 AUDIT MODES -- measurement only; none of these writes a packet
# ---------------------------------------------------------------------------------------------

def _tasks_in(d):
    for fn in sorted(f for f in os.listdir(d) if f.endswith('.json')):
        yield fn, json.load(open(os.path.join(d, fn)))


def _write(path, obj):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as fh:
            json.dump(obj, fh, indent=1)


def _unit_audit(a):
    per, chan = [], collections.Counter()
    for fn, task in _tasks_in(a.tasks):
        rep = task.get('repair') or {}
        u = unit_suspect(rep.get('flags') or [], rep.get('repair_log') or [])
        u['task_id'] = task.get('task_id')
        per.append(u)
        for k in ('unit', 'numeric', 'structure'):
            chan[k] += u['by_channel'].get(k, 0)
    tot = {'n_packets': len(per),
           'n_unit_suspect': sum(1 for u in per if u['unit_suspect']),
           'n_numeric_suspect': sum(1 for u in per if u['numeric_suspect']),
           'n_structure_suspect': sum(1 for u in per if u['structure_suspect']),
           'n_dangerous_sites_by_channel': dict(chan),
           'n_benign_sites': sum(u['n_benign'] for u in per),
           'worst_factor_seen': max([u['worst_factor'] or 0 for u in per] or [0])}
    _write(a.audit_out, {'totals': tot, 'per_packet': per})
    print(json.dumps(tot, indent=2))
    return 0


def _quote_audit(a):
    import glob as _glob
    files = _glob.glob(a.quote_audit) or [a.quote_audit]
    recs = {}
    for f in files:
        v = json.load(open(f))
        for r in (v if isinstance(v, list) else v.get('records') or []):
            if isinstance(r, dict) and r.get('pair_uid'):
                recs[r['pair_uid']] = r
    texts = {}

    def ntext(pid):
        if pid not in texts:
            p = os.path.join(a.tasks, '%s.json' % pid)
            texts[pid] = (norm_quote(json.load(open(p)).get('paper_text') or '')
                          if os.path.exists(p) else None)
        return texts[pid]

    rows, kinds = [], collections.Counter()
    for uid, r in sorted(recs.items()):
        nt = ntext(r.get('paper_id') or uid.split('/')[0])
        if nt is None:
            continue
        for v in audit_record_quotes(r, nt):
            c = v['contamination']
            for k in c['furniture_kinds']:
                kinds[k] += 1
            rows.append({'pair_uid': uid, 'field': v['field'], 'n_chars': c['n_chars'],
                         'n_sentences': v['n_sentences'],
                         'whole_span_found': v['whole_span_found'],
                         'n_sentences_found': v['n_sentences_found'],
                         'all_sentences_found': v['all_sentences_found'],
                         'false_fabrication_risk': v['false_fabrication_risk'],
                         'verdict': c['verdict'], 'furniture_kinds': c['furniture_kinds']})
    tot = {'n_records': len(recs), 'n_spans': len(rows),
           'n_whole_span_found': sum(1 for x in rows if x['whole_span_found']),
           'n_whole_span_failed': sum(1 for x in rows if not x['whole_span_found']),
           'n_false_fabrication_risk': sum(1 for x in rows if x['false_fabrication_risk']),
           'n_spliced': sum(1 for x in rows if x['verdict'] == 'spliced'),
           'splice_kinds': dict(kinds),
           'worst_spliced': sorted(
               ({'pair_uid': x['pair_uid'], 'field': x['field'], 'n_chars': x['n_chars'],
                 'kinds': x['furniture_kinds']} for x in rows if x['verdict'] == 'spliced'),
               key=lambda x: -x['n_chars'])[:15]}
    _write(a.audit_out, {'totals': tot, 'per_span': rows})
    print(json.dumps(tot, indent=2))
    return 0


def _cell_guard(a):
    raw_dir, rep_dir = a.cell_guard
    per, bad = [], 0
    for fn, rep_task in _tasks_in(rep_dir):
        rp = os.path.join(raw_dir, fn)
        if not os.path.exists(rp):
            continue
        raw_task = json.load(open(rp))
        # The repair REBUILDS tables from the PDF, so the shipped objects are not a one-to-one
        # rewrite of the raw ones; the guard is run on the channel where a one-to-one claim is
        # meaningful, which is the v9.2 objects the repair carried through (`tables_original`).
        r = check_cell_preservation(raw_task.get('tables_original') or raw_task.get('tables'),
                                    rep_task.get('tables_original') or [])
        r['task_id'] = rep_task.get('task_id')
        per.append(r)
        bad += (not r['ok'])
    tot = {'n_packets': len(per), 'n_failing': bad,
           'n_cells': sum(p['n_cells_before'] for p in per),
           'n_numeric_tokens': sum(p['n_numeric_tokens_before'] for p in per),
           'n_numbers_changed': sum(len(p['numbers_changed']) for p in per),
           'n_cells_lost': sum(len(p['cells_lost']) for p in per),
           'n_units_changed': sum(len(p['units_changed']) for p in per),
           'failing': [p['task_id'] for p in per if not p['ok']]}
    _write(a.audit_out, {'totals': tot, 'per_packet': per})
    print(json.dumps(tot, indent=2))
    return 0 if not bad else 1



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='data/v9_repr100/tasks')
    ap.add_argument('--pdf-root', default='~/Documents/github/paper_extract')
    ap.add_argument('--out', default='data/v9_3_packets_repaired/tasks')
    ap.add_argument('--report', default='data/v9_3_applicability/packet_repair_report.json')
    ap.add_argument('--guard-report',
                    default='data/v9_3_applicability/packet_regression_guard.json')
    ap.add_argument('--keep-original', choices=('usable', 'usable+lost', 'any', 'none'),
                    default='usable',
                    help='which UNCOVERED v9.2 tables are carried into `tables` (see '
                         'table_merge.keep_policy); measured, not guessed')
    ap.add_argument('--no-benchmark', action='store_true',
                    help='skip scoring the shipped cohort against packet_benchmark.py')
    ap.add_argument('--allow-table-regression', action='store_true',
                    help='do not use: suppresses the non-zero exit on a packet that lost usable '
                         'tables. Present only so the regression can be MEASURED on demand.')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--select', choices=('score', 'quality'), default='score',
                    help='width-selection score: label rows less a prose penalty, or label rows')
    ap.add_argument('--apply-ranges', action='store_true',
                    help='rewrite the unique-split fused ranges in the text (default: flag only)')
    # --- v9.3.1 audit modes. Each short-circuits the repair pipeline and only MEASURES. -------
    ap.add_argument('--unit-audit', action='store_true',
                    help='report the unit/numeric damage taxonomy over --tasks and exit')
    ap.add_argument('--quote-audit',
                    help='a flattened records json (or a glob): verify every quote field both '
                         'whole-span and sentence-wise against --tasks, and report splices')
    ap.add_argument('--cell-guard', nargs=2, metavar=('RAW_DIR', 'REPAIRED_DIR'),
                    help='assert the repair preserved every numeric cell and unit between two '
                         'packet directories')
    ap.add_argument('--audit-out', help='where to write an audit mode\'s json report')
    a = ap.parse_args()

    if a.unit_audit:
        return _unit_audit(a)
    if a.quote_audit:
        return _quote_audit(a)
    if a.cell_guard:
        return _cell_guard(a)

    if os.path.abspath(a.out).rstrip('/').endswith('v9_repr100/tasks'):
        sys.exit('refusing to write into the frozen v9.2 cohort')

    global SELECT, KEEP_POLICY
    KEEP_POLICY = a.keep_original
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
            'prose_rows_dropped': sum(p['tables']['prose_rows_dropped'] for p in per),
            'cell_substitutions': sum(p['tables']['cell_substitutions'] for p in per),
            'cell_substitutions_by_rule': dict(sum(
                (collections.Counter(p['tables']['cell_substitutions_by_rule']) for p in per),
                collections.Counter())),
            'image_only_tables': sum(p['tables']['n_image_only_tables'] for p in per),
            'image_only_papers': sorted(p['task_id'] for p in per
                                        if p['tables']['n_image_only_tables']),
            'objects_merged': sum(p['tables']['n_merged'] for p in per),
            'class_merged': {k: tsum('class_merged', k)
                             for k in ('empty', 'fragment', 'collapsed', 'usable')},
            'usable_merged': tsum('class_merged', 'usable'),
            'watermark_bearing_merged': sum(p['tables']['watermark_tables_merged'] for p in per),
            'label_rows_merged': sum(p['tables']['label_rows_merged'] for p in per),
            'prose_contaminated_merged': sum(p['tables']['prose_contaminated_merged']
                                             for p in per),
            'kept_from_original': sum(p['tables']['kept_from_original'] for p in per),
            'kept_unique_content': sum(p['tables']['kept_unique_content'] for p in per),
            'kept_for_count_parity': sum(p['tables']['kept_for_count_parity'] for p in per),
            'side_by_side_regions_split': sum(
                p['tables'].get('side_by_side_regions_split', 0) for p in per),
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
            'fused_numeric_raw_hits': sum(p['ranges']['fused_numeric_raw_hits'] for p in per),
            'fused_numeric_excluded_as_identifier': sum(
                p['ranges']['fused_numeric_excluded_as_identifier'] for p in per),
            'fused_numeric': sum(p['ranges']['fused_numeric'] for p in per),
            'fused_numeric_in_measurement_context': sum(
                p['ranges']['fused_numeric_in_measurement_context'] for p in per),
            'fused_nmr_shift_list': sum(p['ranges']['fused_nmr_shift_list'] for p in per),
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

    # --- THE HARD GUARD -----------------------------------------------------------------------
    # A packet is evidence handed to an extractor who cannot see the PDF behind it, so a packet
    # that ends with fewer usable tables than it started with is not an acceptable trade for a
    # cohort-level gain: the extractor cannot know a table is missing. This exits non-zero and
    # names the papers, so a regression cannot ship by being merely reported.
    regressions = [
        {'task_id': p['task_id'],
         'usable_original': p['tables']['usable_old'],
         'usable_rebuilt': p['tables']['usable_new'],
         'usable_shipped': p['tables']['usable_merged']}
        for p in per if p['tables']['usable_merged'] < p['tables']['usable_old']]
    rebuild_only = [
        {'task_id': p['task_id'], 'usable_original': p['tables']['usable_old'],
         'usable_rebuilt': p['tables']['usable_new'],
         'usable_shipped': p['tables']['usable_merged']}
        for p in per if p['tables']['usable_new'] < p['tables']['usable_old']]
    # every v9.2 usable table that was NOT carried into `tables`: how much of it the rebuild
    # covers is the only thing standing behind calling it superseded
    dropped = []
    for p in per:
        for d in p['tables']['selection']:
            if (d['classification_original'] == 'usable'
                    and d['decision'] == 'superseded_by_repair'):
                dropped.append({'task_id': p['task_id'], 'table': d['table'],
                                'page': d['page'], 'coverage_by_repair': d['coverage_by_repair'],
                                'n_data_cells': d['n_data_cells']})
    guard = {
        'generated': '2026-12-19',
        'script': 'experiments/covalentformer/v9_3/packet_repair.py',
        'module': 'experiments/covalentformer/v9_3/table_merge.py',
        'source_cohort': a.tasks, 'shipped_cohort': a.out, 'n_packets': len(per),
        'usable_definition': report['stub_definition'],
        'keep_policy': a.keep_original,
        'coverage_threshold': table_merge.COVER_T,
        'guard': {
            'rule': ('no packet may ship with fewer usable tables than the frozen v9.2 packet '
                     'held; violation = non-zero exit, papers named'),
            'n_packets_losing_usable_tables': len(regressions),
            'packets_losing_usable_tables': regressions,
            'passed': not regressions,
        },
        'rebuild_without_selection': {
            'note': ('what the rebuild alone would have shipped -- the regression this guard '
                     'exists to remove'),
            'n_packets_losing_usable_tables': len(rebuild_only),
            'packets_losing_usable_tables': rebuild_only,
        },
        'totals': {
            'objects_original': old_n, 'objects_rebuilt': new_n,
            'objects_shipped': report['tables']['objects_merged'],
            'usable_original': report['tables']['usable_old'],
            'usable_rebuilt': report['tables']['usable_new'],
            'usable_shipped': report['tables']['usable_merged'],
            'watermark_bearing_original': report['tables']['watermark_bearing_old'],
            'watermark_bearing_rebuilt': report['tables']['watermark_bearing_new'],
            'watermark_bearing_shipped': report['tables']['watermark_bearing_merged'],
            'label_rows_original': report['tables']['label_rows_old'],
            'label_rows_shipped': report['tables']['label_rows_merged'],
            'packets_with_zero_tables_original':
                report['tables']['packets_with_zero_tables_old'],
            'packets_with_zero_tables_shipped':
                sum(1 for p in per if p['tables']['n_merged'] == 0),
            'packets_rescued_from_zero': report['tables']['packets_rescued_from_zero'],
            'kept_from_original': report['tables']['kept_from_original'],
            'kept_unique_content': report['tables']['kept_unique_content'],
            'kept_for_count_parity': report['tables']['kept_for_count_parity'],
            'side_by_side_regions_split': report['tables']['side_by_side_regions_split'],
        },
        'superseded_v92_usable_tables': {
            'note': ('v9.2 usable tables not carried into `tables`, with the fraction of their '
                     'data cells the rebuild holds; all are reachable in `tables_original`'),
            'n': len(dropped),
            'min_coverage': min([d['coverage_by_repair'] for d in dropped], default=None),
            'detail': sorted(dropped, key=lambda d: d['coverage_by_repair']),
        },
        # WHAT THE GUARD COST. The rebuild alone leaves 0 watermark-bearing tables; a kept
        # original whose watermark cleanup would demote it out of `usable` is kept dirty rather
        # than lost, so that count is not 0 any more. Named, counted, and not rounded away.
        'traded_away': {
            'watermark_bearing_shipped': report['tables']['watermark_bearing_merged'],
            'watermark_bearing_rebuilt_alone': report['tables']['watermark_bearing_new'],
            'packets': [{'task_id': p['task_id'],
                         'n_watermark_bearing': p['tables']['watermark_tables_merged'],
                         'n_cleaning_reverted': p['tables']['cleaning_reverted']}
                        for p in per if p['tables']['watermark_tables_merged']],
            'note': ('a watermark-bearing table kept usable is better evidence than a stub with '
                     'the banner removed; both are reachable, the v9.2 form in tables_original'),
        },
        # MEASURED, 2026-12-19, over all 100 packets, scored with packet_benchmark.py. Recorded
        # so the choice of keep policy is auditable and so re-deciding it does not need the runs
        # again. Reproduce with:
        #   python experiments/covalentformer/v9_3/packet_repair.py --keep-original <policy> \
        #       --out <dir> --report <f> --guard-report <f>
        'policy_comparison': {
            'none (rebuild alone)': {'usable_shipped': 219, 'packets_losing_usable': 5,
                                     'note': 'guard FAILS, exit 2; 5 not 12 because reinstating '
                                             'split_side_by_side already fixed 7 of the 12'},
            'usable (shipped)': {'usable_shipped': 297, 'packets_losing_usable': 0,
                                 'existence_recall': 0.14, 'table_recall': '14/27',
                                 'row_recall': '122/222', 'value_column_recall': '14/14',
                                 'object_precision': 0.3922, 'objects': 102,
                                 'watermark_objects': 1},
            'usable+lost': {'usable_shipped': 298, 'packets_losing_usable': 0,
                            'existence_recall': 0.14, 'table_recall': '14/27',
                            'row_recall': '122/222', 'value_column_recall': '14/14',
                            'object_precision': 0.3846, 'objects': 104,
                            'watermark_objects': 2},
            'any': {'usable_shipped': 298, 'packets_losing_usable': 0,
                    'existence_recall': 0.14, 'table_recall': '14/27',
                    'row_recall': '122/222', 'value_column_recall': '14/14',
                    'object_precision': 0.3846, 'objects': 104, 'watermark_objects': 2},
            'verdict': ('usable wins: the two wider policies buy no extra recall at all and cost '
                        'object precision (0.3922 -> 0.3846) and one more watermark-bearing '
                        'object, because what they add are stubs the cohort definition already '
                        'calls unreadable. They stay reachable in tables_original.'),
            'also_measured': ('coverage over CELLS instead of labelled rows kept 104 of the 134 '
                              'v9.2 usable tables as unique content against 76 for rows -- about '
                              'one redundant copy per packet, nearly all of them artefacts of '
                              'the rebuild re-cutting column gutters. Rows are the unit used.'),
        },
        'per_packet': [
            {'task_id': p['task_id'],
             'usable_original': p['tables']['usable_old'],
             'usable_rebuilt': p['tables']['usable_new'],
             'usable_shipped': p['tables']['usable_merged'],
             'objects_original': p['tables']['n_old'],
             'objects_rebuilt': p['tables']['n_new'],
             'objects_shipped': p['tables']['n_merged'],
             'kept_from_original': p['tables']['kept_from_original'],
             'kept_unique_content': p['tables']['kept_unique_content'],
             'kept_for_count_parity': p['tables']['kept_for_count_parity'],
             'watermark_bearing_shipped': p['tables']['watermark_tables_merged'],
             'cleaning_reverted': p['tables']['cleaning_reverted']}
            for p in sorted(per, key=lambda q: q['task_id'])],
    }
    # The independent benchmark, scored read-only on what actually ships. packet_benchmark.py
    # is owned elsewhere and is neither edited nor re-generated here: its in-module ground truth
    # is used as-is, so this cannot move the bar it is measured against.
    if not a.no_benchmark:
        try:
            import packet_benchmark as pb
            b = pb.score_against_ground_truth(a.out, verbose=False)['tables']
            guard['benchmark'] = {
                'scorer': 'experiments/covalentformer/v9_3/packet_benchmark.py (not modified)',
                'ground_truth': 'the scorer\'s own in-module GROUND_TRUTH_*, not rebuilt here',
                'v92_floor': {'existence_recall': 0.04, 'table_recall': '4/27',
                              'row_recall': '39/222', 'value_column_recall': '3/4',
                              'object_precision': '6/48'},
                'prior_repaired_build': {'note': ('the repair before this guard: 12 packets '
                                                  'below their starting usable-table count'),
                                         'existence_recall': 0.13, 'table_recall': '13/27',
                                         'row_recall': '104/222',
                                         'value_column_recall': '13/13',
                                         'object_precision': 0.3838, 'objects': 99},
                'shipped': {
                    'existence_recall': b['existence_recall'],
                    'table_recall': '%d/%d' % (round(b['table_recall']
                                                     * b['n_tables_with_gt_row_labels']),
                                               b['n_tables_with_gt_row_labels']),
                    'row_recall': '%d/%d' % (round(b['row_recall'] * b['n_rows_verified']),
                                             b['n_rows_verified']),
                    'value_column_recall': b['value_column_recall'],
                    'object_precision': b['object_precision'],
                    'n_packet_table_objects': b['n_packet_table_objects'],
                    'object_kinds': b['object_kinds'],
                },
            }
        except Exception as e:                                   # noqa: BLE001
            guard['benchmark'] = {'error': repr(e)}
    os.makedirs(os.path.dirname(a.guard_report) or '.', exist_ok=True)
    json.dump(guard, open(a.guard_report, 'w'), indent=1)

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
    print('  prose-contaminated %4d -> %4d  (prose rows %d -> %d; %d pure-prose rows moved '
          'to rows_dropped_as_prose)'
          % (t['prose_contaminated_old'], t['prose_contaminated_new'],
             t['prose_rows_old'], t['prose_rows_new'], t['prose_rows_dropped']))
    print('  cell-level mojibake substitutions %d' % t['cell_substitutions'])
    print('  roman-numeral tables recovered %d | image-only tables %d in %d papers'
          % (t['roman_numeral_tables_recovered'], t['image_only_tables'],
             len(t['image_only_papers'])))
    print('== TEXT ==')
    print('  unicode substitutions %d | flags %d | broken sentences %d -> %d'
          % (report['text']['unicode_substitutions'], report['text']['flags'],
             report['text']['broken_sentences_old'], report['text']['broken_sentences_new']))
    print('== RANGES ==')
    print('  numeric: %d raw hits, %d excluded as version/identifier, %d kept '
          '(%d in a measurement context), %d uniquely splittable'
          % (report['ranges']['fused_numeric_raw_hits'],
             report['ranges']['fused_numeric_excluded_as_identifier'],
             report['ranges']['fused_numeric'],
             report['ranges']['fused_numeric_in_measurement_context'],
             report['ranges']['fused_numeric_unique_split']))
    print('  nmr shift lists with a lost separator: %d' % report['ranges']['fused_nmr_shift_list'])
    print('  label:   %d (the fused form is not a label this paper uses), %d uniquely splittable'
          % (report['ranges']['fused_label'], report['ranges']['fused_label_unique_split']))
    print('== LABELS ==  mined %d | parents below ChEMBL floor %d in %d packets'
          % (report['labels']['mined_total'], report['labels']['parents_below_chembl_floor'],
             report['labels']['packets_with_a_recovered_parent']))
    print('== TABLE REGRESSION GUARD ==')
    print('  usable tables   original %4d | rebuild alone %4d | SHIPPED %4d'
          % (t['usable_old'], t['usable_new'], t['usable_merged']))
    print('  v9.2 tables kept alongside the rebuild: %d (%d unique content, %d for count parity)'
          % (t['kept_from_original'], t['kept_unique_content'], t['kept_for_count_parity']))
    print('  side-by-side regions split back into halves: %d'
          % t['side_by_side_regions_split'])
    print('  packets that would lose usable tables, rebuild alone: %d' % len(rebuild_only))
    print('  packets that lose usable tables AS SHIPPED          : %d' % len(regressions))
    print('\nreport -> %s\nguard  -> %s' % (a.report, a.guard_report))
    if regressions:
        for r in regressions:
            print('  REGRESSION %-12s usable %d -> %d'
                  % (r['task_id'], r['usable_original'], r['usable_shipped']), file=sys.stderr)
        msg = ('%d packet(s) ship with fewer usable tables than the frozen v9.2 packet held: %s'
               % (len(regressions), ', '.join(r['task_id'] for r in regressions)))
        if a.allow_table_regression:
            print('WARNING (suppressed by --allow-table-regression): ' + msg, file=sys.stderr)
        else:
            print('FAIL: ' + msg, file=sys.stderr)
            return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
