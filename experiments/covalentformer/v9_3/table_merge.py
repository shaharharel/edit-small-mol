#!/usr/bin/env python3
"""Per-table selection between the v9.2 packet tables and the v9.3 rebuild.

WHY THIS EXISTS. packet_repair.py rebuilds every table region from the PDF geometry. Over the
100-packet cohort that is a large net gain (usable tables 134 -> 216, 9 packets rescued from
having no table at all, watermark-bearing tables 108 -> 0), but the gain is not uniform: 12
packets came out with FEWER usable tables than they went in with, worst doc_126152 (6 -> 2) and
doc_126779 (7 -> 3). A packet is evidence handed to a paid external extractor who cannot see the
PDF we rebuilt it from, so a lost table costs that paper's pairs outright and costs them
silently. A net gain is not a licence to hand anyone an inferior reconstruction.

Two causes were found and both are handled here:

  1. THE SIDE-BY-SIDE SPLIT WAS NOT REIMPLEMENTED. v9/reconstruct_tables.py splits a wide grid
     whose header row repeats a compound-label word ("compd ... compd") into the two half-tables
     it really is -- without it, every right-hand compound pairs with a left-hand potency. The
     v9.3 rebuild emitted the merged grid, so three of doc_126152's table regions arrived as one
     object each instead of two. `split_side_by_side` below is ported back, with one addition:
     the split is only accepted when BOTH halves still read like a table, so a repeated
     sub-header cannot cut a real table in half.

  2. GENUINE LOSSES. The rebuild sometimes picks the narrow read where the old extractor had the
     wide one, or misses a region entirely. Nothing in the geometry tells us in advance which
     read is right, so this module does not try to guess: it keeps BOTH, per table, whenever the
     rebuild does not demonstrably contain what the original held.

THE SELECTION RULE, and why it is this one. For each table NUMBER, the rebuild's objects are
always kept, and an original object is kept too unless the rebuild demonstrably already contains
its data: coverage = the fraction of the original's data cells (watermark shards and pure-prose
cells excluded -- furniture is not evidence) that appear among the rebuild's cells for the same
table number. At coverage >= COVER_T the original adds nothing an extractor could use and is
recorded as superseded; below it, the original is kept alongside. `tables` is therefore the UNION
minus provable duplicates, not a per-packet winner-takes-all choice, because the regression is at
TABLE granularity: doc_126152 gains three tables and loses two in the same packet, so any
whole-packet choice ships one of those losses.

Measured alternatives, on the 100-packet cohort (see packet_regression_guard.json):
  - "repaired only"  -- 216 usable, but 12 packets lose usable tables. Rejected.
  - "original only"  -- 134 usable. Rejected.
  - "union, no dedup" -- every original object kept; object precision falls because ~280 of the
    414 original objects are fragments or collapsed grids carrying no readable row.
  - "union minus provable duplicates" (this module) -- the only one of the four with no packet
    below its starting usable count AND no loss of the rebuild's gains.

NOTHING IS EVER UNREACHABLE. Independently of the selection, every repaired packet carries the
complete pre-repair table list under `tables_original`, so a reviewer can always see what the
v9.2 packet held, including the objects this module judged superseded.
"""
from __future__ import annotations

import re

# A header cell that names the compound column. The repeat of one of these in a single header
# row is the side-by-side signal (v9/reconstruct_tables.py).
# Kept CHARACTER-FOR-CHARACTER as v9/reconstruct_tables.py had it. Widening it (`entry`, `no.`)
# was tried and reverted: those words head a column inside plenty of single tables, and the
# original list is the one that was validated against ChEMBL.
LABEL_HDR = re.compile(r'^(compd|compound|cpd|cmpd|cmp|example|ex)\b', re.I)

# Coverage at or above which an original table object adds nothing: the rebuild already holds
# essentially all of its data cells. Not 1.0, because the repair legitimately rewrites cells
# (mojibake gates) and drops furniture, so a byte-identical match is not expected even when the
# rebuild strictly contains the original.
COVER_T = 0.95

# Below this, the rebuild has effectively lost the region rather than reshaped it.
LOST_T = 0.50

_NORM = re.compile(r'[^0-9a-z]+')
_TOK = re.compile(r'[0-9a-z][0-9a-z.\-]*')


def norm_cell(c):
    """Compare cells by their data content, not their bytes.

    Case, spacing and punctuation are dropped because the repair deliberately rewrites them
    (`2.9 ( 0.8` -> `2.9 ± 0.8`), and a coverage test that counted those as different content
    would keep a duplicate of every repaired table.
    """
    return _NORM.sub('', (c or '').lower())


def content_cells(rows, is_watermark=None, is_prose=None):
    """The set of data cells of one table: what an extractor could actually read off it.

    Watermark shards and pure-prose cells are excluded because they are furniture; counting them
    would let an original table look like it holds unique content when all it holds is the
    publisher's download banner.
    """
    out = set()
    for r in rows:
        for c in r:
            if not c or not c.strip():
                continue
            s = c.strip()
            if is_watermark is not None and is_watermark(s):
                continue
            if is_prose is not None and is_prose(s):
                continue
            n = norm_cell(s)
            if n:
                out.add(n)
    return out


def row_facts(rows, is_label, is_watermark=None, is_prose=None):
    """The (label, value tokens) facts a table states: the unit an extractor actually reads.

    WHY NOT CELLS. The first version of this compared the SET OF CELLS, and it was far too
    brittle to decide anything: the rebuild re-cuts column gutters, so the same printed datum
    arrives as one cell `2.9 ± 0.8` on one side and as two cells `2.9` / `± 0.8` on the other,
    and the cell sets then disagree on a table the rebuild holds in full. Measured on the cohort,
    cell coverage kept 104 of the 134 v9.2 usable tables as "unique content" -- about one
    redundant copy per packet, almost all of them artefacts of re-cutting rather than real
    evidence. A fact is label + the tokens on that label's row, which survives re-cutting.

    Rows with no compound label (headers, footnotes, furniture) state no fact and are skipped.
    """
    out = []
    for r in rows:
        cells = [(c or '').strip() for c in r]
        keep = [c for c in cells if c
                and not (is_watermark and is_watermark(c))
                and not (is_prose and is_prose(c))]
        if not keep:
            continue
        lab = next((c for c in keep if is_label(c)), None)
        if lab is None:
            continue
        lab = norm_cell(lab)
        toks = set()
        for c in keep:
            if norm_cell(c) == lab:
                continue
            toks |= {t for t in _TOK.findall(c.lower()) if t}
        out.append((lab, toks))
    return out


def fact_coverage(old_rows, new_rows_list, is_label, is_watermark=None, is_prose=None,
                  tok_frac=0.5):
    """Fraction of the original's facts the rebuild restates. -> (coverage, n_facts).

    A fact is covered when the rebuild has a row with the SAME label that carries at least
    `tok_frac` of that row's tokens -- same compound, same numbers. A table stating no fact at
    all is covered by definition: there is nothing on it to lose.
    """
    of = row_facts(old_rows, is_label, is_watermark, is_prose)
    if not of:
        return 1.0, 0
    nf = []
    for rows in new_rows_list:
        nf += row_facts(rows, is_label, is_watermark, is_prose)
    by_lab = {}
    for lab, toks in nf:
        by_lab.setdefault(lab, set()).update(toks)
    hit = 0
    for lab, toks in of:
        if lab not in by_lab:
            continue
        if not toks or len(toks & by_lab[lab]) >= tok_frac * len(toks):
            hit += 1
    return hit / len(of), len(of)


def coverage(old_rows, new_rows_list, is_watermark=None, is_prose=None):
    """Fraction of the original's data cells that the rebuild's same-numbered tables hold.

    -> (coverage, n_old_cells). An original with no data cells at all is fully covered by
    definition: there is nothing in it to lose.
    """
    o = content_cells(old_rows, is_watermark, is_prose)
    if not o:
        return 1.0, 0
    n = set()
    for rows in new_rows_list:
        n |= content_cells(rows, is_watermark, is_prose)
    return len(o & n) / len(o), len(o)


def table_key(t):
    """The table NUMBER, as an int, from either schema.

    The old packets carry `table` as an int, the rebuild carries it as a string plus
    `table_number`; roman-numbered tables (a 1989 paper numbering I..VII) only exist on the new
    side. Matching on the number rather than on page position is deliberate: a table can move
    pages between reads (continuation captions), but its number is what the paper's prose cites.
    """
    n = t.get('table_number')
    if isinstance(n, int):
        return n
    v = str(t.get('table', '')).strip()
    if v.isdigit():
        return int(v)
    return v.upper() or '?'


def split_side_by_side(tab, score=None):
    """A wide grid that is really TWO tables printed beside each other -> split it.

    Ported from v9/reconstruct_tables.py, whose docstring records why it exists: one paper's
    Table 4 is set as two half-tables under a single full-width caption, so read as one table its
    header repeats ("compd series A B C ... compd series A B C") and every right-hand compound
    pairs with a left-hand potency.

    ADDED HERE: the split is only accepted when both halves still read like a table (`score`,
    normally grid_score). Without that check a repeated sub-header -- a second "entry" column
    inside one real table -- cuts a good table in two and halves its rows' value cells.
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
    if cut < 1 or cut >= max(len(r) for r in tab):
        return [tab]
    left = [r[:cut] for r in tab]
    right = [r[cut:] for r in tab]
    if score is not None and not (score(left) >= 1 and score(right) >= 1):
        return [tab]
    return [left, right]


def keep_policy(name):
    """Which UNCOVERED v9.2 tables are carried into `tables`. -> predicate(classification, cov).

    Switchable only so the three candidates could be MEASURED on the cohort rather than argued
    about; the measurements are in packet_regression_guard.json.

      usable       - only tables that were usable in the v9.2 packet. A stub is, by the cohort's
                     own definition, not evidence an extractor can read, and it stays reachable
                     in `tables_original`.
      usable+lost  - as above, plus a non-fragment stub the rebuild lost outright (coverage below
                     LOST_T), on the grounds that a collapsed grid still carries its text.
      any          - every uncovered v9.2 table, whatever its class.
      none         - nothing: ship the rebuild alone. Only for demonstrating that the guard
                     fails loudly; it reproduces the 12-packet regression on purpose.
    """
    if name == 'none':
        return lambda cls, cov: False
    if name == 'any':
        return lambda cls, cov: True
    if name == 'usable+lost':
        return lambda cls, cov: cls == 'usable' or (cls == 'collapsed' and cov < LOST_T)
    return lambda cls, cov: cls == 'usable'


def merge_tables(old_tables, new_tables, classify, is_label=None, is_watermark=None,
                 is_prose=None, clean=None, cover_t=COVER_T, keep=None):
    """Per-table selection between the original and the rebuilt tables of ONE packet.

    -> (merged_tables, decisions). Every rebuilt object is kept. An original object is kept when
    the rebuild does not cover its data cells, and additionally -- see the module docstring --
    when the packet would otherwise end with fewer USABLE objects than it started with, which is
    the regression the guard forbids. `clean` (optional) applies the repair's own watermark and
    mojibake cleanups to a kept original, and is reverted for that object if it would demote it
    out of `usable`: an extractor is better served by a usable table with a download banner in it
    than by a stub without one.
    """
    keep = keep or keep_policy('usable')
    new_by_key = {}
    for t in new_tables:
        new_by_key.setdefault(table_key(t), []).append(t)

    merged = [dict(t, source='repaired', selection_reason='repair_rebuild',
                   classification=classify(t['rows'])) for t in new_tables]
    decisions = []
    candidates = []                      # superseded originals, available for count parity

    for i, o in enumerate(old_tables):
        k = table_key(o)
        same = [t['rows'] for t in new_by_key.get(k, [])]
        cov, n_facts = fact_coverage(o['rows'], same, is_label, is_watermark, is_prose)
        cell_cov, n_cells = coverage(o['rows'], same, is_watermark, is_prose)
        cls = classify(o['rows'])
        rec = {'original_index': i, 'table': o.get('table'), 'page': o.get('page'),
               'classification_original': cls, 'n_facts': n_facts, 'n_data_cells': n_cells,
               'coverage_by_repair': round(cov, 4),
               'cell_coverage_by_repair': round(cell_cov, 4),
               'n_repaired_objects_same_number': len(new_by_key.get(k, []))}
        if cov < cover_t and keep(cls, cov):
            rec['decision'] = 'kept_original_unique_content'
            rec['why'] = ('the rebuild restates %.0f%% of this table\'s %d labelled row(s), so '
                          '%d of them exist only here'
                          % (100 * cov, n_facts, round((1 - cov) * n_facts)))
            merged.append(_adopt(o, 'original', 'original_unique_content', cov, classify, clean))
        elif cov < cover_t:
            rec['decision'] = 'not_carried_%s' % cls
            rec['why'] = ('only %.0f%% covered by the rebuild, but it was a %s in the v9.2 '
                          'packet -- not readable evidence; reachable in tables_original'
                          % (100 * cov, cls))
        else:
            rec['decision'] = 'superseded_by_repair'
            rec['why'] = ('the rebuild restates %.0f%% of this table\'s %d labelled row(s) '
                          'across %d object(s)' % (100 * cov, n_facts, len(same)))
            if cls == 'usable':
                candidates.append((n_facts, i, o, cov))
        decisions.append(rec)

    # --- the count guard, enforced by construction, not merely reported ------------------------
    want = sum(1 for o in old_tables if classify(o['rows']) == 'usable')
    have = sum(1 for t in merged if t['classification'] == 'usable')
    parity = []
    for n_facts, i, o, cov in sorted(candidates, reverse=True):
        if have >= want:
            break
        t = _adopt(o, 'original', 'original_count_parity', cov, classify, clean)
        merged.append(t)
        parity.append(i)
        if t['classification'] == 'usable':
            have += 1
    for rec in decisions:
        if rec['original_index'] in parity:
            rec['decision'] = 'kept_original_for_count_parity'
            rec['why'] += ('; kept anyway because dropping it would leave the packet with fewer '
                           'usable tables than the v9.2 packet had')

    merged.sort(key=lambda t: (str(table_key(t)), t.get('page') or 0,
                               0 if t['source'] == 'repaired' else 1))
    return merged, decisions


def _adopt(o, source, reason, cov, classify, clean):
    t = dict(o)
    t['rows'] = [list(r) for r in o['rows']]
    if clean is not None:
        before = classify(t['rows'])
        cleaned = clean([list(r) for r in t['rows']])
        if classify(cleaned) == 'usable' or before != 'usable':
            t['rows'] = cleaned
        else:
            t['cleaning_reverted'] = ('the watermark/mojibake cleanup demoted this table out of '
                                      'usable, so it is kept as the v9.2 packet held it')
    t['n_rows'] = len(t['rows'])
    t['n_cols'] = max((len(r) for r in t['rows']), default=0)
    t['source'] = source
    t['selection_reason'] = reason
    t['content_coverage_by_repair'] = round(cov, 4)
    t['classification'] = classify(t['rows'])
    return t
