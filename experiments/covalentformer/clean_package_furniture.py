#!/usr/bin/env python
"""Strip publisher furniture out of a built extraction package, and drop unusable tasks.

WHY A SECOND PASS EXISTS. build_lit_extraction_v5.py already strips furniture and refuses to
finish if any survives -- but it checks its own pattern list, and that list did not include the
proxy stamp this corpus actually carries. On the 3,283-paper build it reported zero survivors
while 1,213 tasks still contained "BAR-ILAN", 781 "ScienceDirect" and 491 an Elsevier notice. A
refusal is only as good as its patterns, so the check that matters is the one run against the
finished package rather than against the builder's own expectations.

WHY IT MATTERS MORE THAN TIDINESS. The proxy stamp is injected as a rotated overlay, which means
PyMuPDF reports its words at coordinates INSIDE the page body -- so the words land in the middle
of reconstructed table rows, where they corrupt the cell they fall in. One paper's Table 4 came
back with "by BAR-ILAN UNIV user" occupying a data column. Stripping the strings is therefore a
correctness fix for the tables, not only a provenance scrub.

An empty body_text is dropped outright: handing an extractor a paper with no text wastes their
pass and teaches them to distrust the package.

    python experiments/covalentformer/clean_package_furniture.py --pkg <package dir>
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

# Each pattern is anchored on wording a publisher inserts, never on chemistry. A pattern that
# could match a sentence an author wrote would delete evidence, so these stay narrow.
FURNITURE = [
    r'(?:Downloaded\s+(?:by|from|via)[^\n]{0,80})',
    r'(?:\bby\s+)?BAR-?ILAN\s+UNIV(?:ERSITY)?(?:\s+user)?',
    r'at\s+BAR-?ILAN[^\n]{0,60}',
    r'Downloaded\s+via\s+[A-Z][^\n]{0,70}',
    r'See\s+https?://pubs\.acs\.org/sharingguidelines[^\n]{0,80}',
    r'ACS\s+Publications[^\n]{0,40}',
    r'pubs\.acs\.org/jmc',
    r'Available\s+online\s+at\s+www\.sciencedirect\.com',
    r'(?:journal\s+homepage|www)\s*:?\s*www\.elsevier\.com[^\n]{0,40}',
    r'ScienceDirect',
    r'Contents\s+lists\s+available\s+at[^\n]{0,50}',
    r'(?:©|\(c\))\s*\d{4}\s+Elsevier\s+(?:B\.?V\.?|Ltd|Inc)[^\n]{0,40}',
    r'(?:©|\(c\))\s*\d{4}\s+American\s+Chemical\s+Society',
    r'All\s+rights\s+reserved\.?',
    r'This\s+article\s+is\s+licensed\s+under[^\n]{0,80}',
    r'Terms\s+of\s+Use\s+CC-?BY[^\n]{0,30}',
    r'\bUnauthenticated\b',
    r'Download\s+Date\s*\|?[^\n]{0,40}',
    r'Subscriber\s+access\s+provided\s+by[^\n]{0,50}',
]
FURN_RE = [re.compile(p, re.I) for p in FURNITURE]
FIELDS = ('body_text', 'caption_text', 'table_text', 'table_rows')

# The ISSN front-matter line, whose copyright glyph the first scrub pass removes -- leaving
# "0960-894X/$ - see front matter 2013 Elsevier Ltd." behind and unmatched by a (c)-anchored
# pattern. Matching the ISSN form instead is robust to that ordering.
FRONT_MATTER = re.compile(
    r'\d{4}-\d{3}[\dXx]/\$?[^\n]{0,30}see\s+front\s+matter[^\n]{0,90}', re.I)

# A rotated proxy overlay is reported by PyMuPDF at coordinates inside the page body, so the
# table rebuild assigns each of its words to whatever cell it falls in: a row comes back as
# "| 3.49 | 2% | by | BAR-ILAN | ZM241385 | 683 |". No contiguous-string pattern can match that,
# because the words are in different cells. They are removed cell by cell instead -- only when a
# cell is EXACTLY one of these tokens, so a compound named in prose is never touched.
STAMP_TOKENS = {'bar-ilan', 'bar-ilan univ', 'barilan', 'univ', 'user', 'downloaded',
                'unauthenticated', 'sciencedirect', 'elsevier', 'acs', 'publications'}
# "by" and "on" are ordinary English, so they are dropped only when adjacent to a stamp token.
STAMP_GLUE = {'by', 'on', 'at', 'via', 'from'}


def scrub_grid(txt):
    """Remove stamp words that landed in table cells, keeping the row structure intact."""
    out, removed = [], 0
    for line in txt.split('\n'):
        if '|' not in line:
            out.append(line)
            continue
        cells = line.split('|')
        low = [c.strip().lower() for c in cells]
        hit = any(c in STAMP_TOKENS for c in low)
        if not hit:
            out.append(line)
            continue
        kept = []
        for i, c in enumerate(cells):
            lc = low[i]
            if lc in STAMP_TOKENS:
                removed += 1
                kept.append('')
                continue
            if lc in STAMP_GLUE:
                near = [low[j] for j in range(max(0, i - 3), min(len(low), i + 4))]
                if any(x in STAMP_TOKENS for x in near):
                    removed += 1
                    kept.append('')
                    continue
            kept.append(c)
        out.append('|'.join(kept))
    return '\n'.join(out), removed


def scrub(txt, grid=False):
    n = 0
    for rx in FURN_RE:
        txt, k = rx.subn(' ', txt)
        n += k
    txt, k = FRONT_MATTER.subn(' ', txt)
    n += k
    if grid:
        txt, k = scrub_grid(txt)
        n += k
    # collapse the whitespace a removal leaves behind, without touching line structure in the
    # table grid, where a line IS a row
    txt = re.sub(r'[ \t]{2,}', ' ', txt)
    return txt, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    pkg = os.path.expanduser(a.pkg)

    tasks = sorted(glob.glob(os.path.join(pkg, 'tasks', '*.json')))
    hits = collections.Counter()
    removed, touched, total_sub = [], 0, 0
    for f in tasks:
        try:
            d = json.load(open(f))
        except ValueError:
            removed.append((f, 'unparseable'))
            continue
        if not (d.get('body_text') or '').strip():
            removed.append((f, 'empty body_text'))
            continue
        changed = 0
        for k in FIELDS:
            v = d.get(k)
            if not v:
                continue
            new, n = scrub(v, grid=(k == 'table_rows'))
            if n:
                d[k] = new
                changed += n
                hits[k] += n
        if changed:
            touched += 1
            total_sub += changed
            if not a.dry_run:
                with open(f, 'w') as fh:
                    json.dump(d, fh, indent=1)

    if not a.dry_run:
        for f, _why in removed:
            os.remove(f)

    print('tasks scanned      : %d' % len(tasks))
    print('tasks scrubbed     : %d  (%d string removals)' % (touched, total_sub))
    for k, v in hits.most_common():
        print('    %-14s %d' % (k, v))
    print('tasks removed      : %d' % len(removed))
    for f, why in removed:
        print('    %-34s %s' % (os.path.basename(f), why))

    # ---- rebuild ASSIGNMENTS.tsv so it matches what is actually in the package
    left = sorted(glob.glob(os.path.join(pkg, 'tasks', '*.json')))
    if not a.dry_run:
        step = 10
        rows = ['task\tdoi\tassigned_to\tsecond_pass']
        n_dbl = 0
        for k, t in enumerate(left):
            try:
                d = json.load(open(t))
            except ValueError:
                continue
            dbl = (k % step == 0)
            n_dbl += dbl
            rows.append('%s\t%s\t%s\t%s' % (os.path.basename(t), d.get('doi', ''),
                                            d.get('extractor', ''), 'yes' if dbl else ''))
        with open(os.path.join(pkg, 'ASSIGNMENTS.tsv'), 'w') as fh:
            fh.write('\n'.join(rows) + '\n')
        print('ASSIGNMENTS.tsv rebuilt: %d tasks, %d marked for a second pass'
              % (len(left), n_dbl))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
