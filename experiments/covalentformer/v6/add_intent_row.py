#!/usr/bin/env python3
"""Add the intent arm to the section-3 table, and the two intent columns it exists to fill.

    python add_intent_row.py --dry-run
    python add_intent_row.py

WHY A SCRIPT. The table is one 12,000-character line holding 16 rows, and the two new columns have
to appear in the header AND in all 16 existing rows or the table silently skews -- every cell after
the insertion point shifts one column left, which renders as a plausible table of wrong numbers.
Hand-editing that line is how that happens. This inserts at a computed index in every row, asserts
the column count afterwards, and is idempotent.

WHY THE OLDER ROWS GET AN EM DASH AND NOT A ZERO. `intent stated` is computable from any arm's
generations, but the generations of every arm above were in scratch directories that no longer
exist -- the adapters too, for all but the arms still on the GPU. So the column is UNMEASURED for
them, which is not the same as measured-and-zero, and a 0.0 would read as "this arm never states
an intent" when the truth is "nobody has looked". The one number that anchors the scale is in the
legend: the human g2-era reference labels, scored by the same detector on the same 262 benchmark
rows, state an intent on 22.5% of them.

WHY THE CHEMIST CELLS SAY TBD. `sensible`, `reasoning` and `intent useful` need a panel, and a
panel needs its control scored in the same sitting -- the arm's own anchor, g3+g4, is being
retrained for exactly that purpose. Filling those cells from the published g3+g4 panel would be
the comparison the status notes already flag as invalid: different reviewer pool, different panel
design, and an undecidable-ownership rule that moved attribution from ~46% to 68.8%.
"""
import argparse
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(os.path.dirname(HERE), 'covalentformer_report.html')

MARK = '&#8214;'          # ‖ -- this arm's own panel marker, unused elsewhere in the report
NEWCOLS = ('<th>intent stated<br><span style="font-weight:400;opacity:.7">purpose clause</span>'
           '</th>', '<th>intent useful</th>')
DASH = '<td><span class="num" style="opacity:.45">&mdash;</span></td>'

# The intent arm. Programmatic cells are measured; chemist cells wait for the paired panel.
ROW = ('<tr style="background:var(--accent-bg)"><td><b>ChemDFM-14B</b></td>'
       '<td><b>g3+g4+intent</b></td>'
       '<td><span class="num">0.969</span></td>'          # validity
       '<td><span class="num">0.760</span></td>'          # uniqueness
       '<td><span class="num">0.004</span></td>'          # echo mol
       '<td><span class="num">0.647</span></td>'          # TC -> input
       '<td><span class="num">0.636</span></td>'          # warhead kept
       '<td><span class="num">0.472</span></td>'          # scaffold retention
       '<td><span class="tbd">TBD</span>' + MARK + '</td>'    # sensible
       '<td><span class="tbd">TBD</span>' + MARK + '</td>'    # reasoning
       '<td><span class="tbd">TBD</span>' + MARK + '</td>'    # sensible_codex
       '<td><span class="tbd">TBD</span>' + MARK + '</td>'    # reasoning_codex
       '<td><b><span class="num">73.3%</span></b></td>'       # intent stated  <- the new column
       '<td><span class="tbd">TBD</span>' + MARK + '</td>'    # intent useful
       '<td><span class="tbd">TBD</span>' + MARK + '</td>'    # invented chem
       '</tr>')

LEGEND = (
    '<div class="note"><b>The two intent columns, and why only one row carries them.</b> '
    'Every axis in the columns to the left asks about the chemistry a sentence <i>names</i> &mdash; '
    'which group moved, which residue it sat near, whether that distance is real. None of them asks '
    'whether the sentence says <i>why</i>. So an arm trained to state a design intent and an arm '
    'trained not to score identically on all of them, which is precisely the difference this row '
    'exists to show. <b>intent stated</b> is the fraction of generations carrying an explicit '
    'purpose clause, detected lexically by <code>intent_axes.py</code> (self-test: 10/10, three '
    'negatives and a planted wrong residue among them). On this arm 73.3% of 262 generations state '
    'one, of which 98.4% are specific enough to act on and 97.1% name a residue that is a real row '
    'of that pair&rsquo;s own contact table. The scale&rsquo;s anchor: the <b>human g2-era '
    'reference labels, scored by the same detector on the same 262 rows, state an intent on 22.5%'
    '</b>. Rows above show &mdash; rather than 0: their generations were not retained, so the '
    'column is unmeasured for them, not measured as absent. <b>intent useful</b> is a chemist '
    'question &mdash; a purpose clause can be specific, grounded and still worthless &mdash; and '
    'is asked as one in the panel. '
    '<b>' + MARK + '</b> marks cells awaiting that panel, which scores this arm against a freshly '
    'retrained g3+g4 control in one sitting, both arms blind and slot-randomised per case. '
    'Borrowing the published g3+g4 panel instead would repeat a comparison already known to be '
    'invalid: a different reviewer pool, a single-slot design, and an undecidable-ownership rule '
    'that put attribution at 68.8% where the strict reading gives ~46%.</div>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    html = open(REPORT).read()
    lines = html.split('\n')
    idx = next(i for i, l in enumerate(lines) if '<table class="nums">' in l)
    line = lines[idx]

    if 'intent stated' in line:
        print('already applied; nothing to do')
        return

    ths = re.findall(r'<th>.*?</th>', line)
    assert len(ths) == 13, 'expected 13 header cells, found %d' % len(ths)
    at = len(ths) - 1                      # insert before the last column (invented chem)

    # header
    line = line.replace(ths[at], NEWCOLS[0] + NEWCOLS[1] + ths[at], 1)

    # every existing row, at the same index
    def pad(m):
        body = m.group(0)
        tds = re.findall(r'<td[^>]*>.*?</td>', body)
        if len(tds) != 13:
            return body
        return body.replace(tds[at], DASH + DASH + tds[at], 1)

    line = re.sub(r'<tr[^>]*>.*?</tr>', pad, line)

    # the new row, directly after ChemDFM g3+g4
    rows = re.findall(r'<tr[^>]*>.*?</tr>', line)
    anchor = next(r for r in rows if '<b>g3+g4</b>' in r and 'ChemDFM' in r)
    line = line.replace(anchor, anchor + ROW, 1)

    # the table must now be rectangular, or it is worse than not having been touched
    ths2 = re.findall(r'<th>.*?</th>', line)
    assert len(ths2) == 15, 'header now has %d cells' % len(ths2)
    for r in re.findall(r'<tr[^>]*>.*?</tr>', line):
        tds = re.findall(r'<td[^>]*>.*?</td>', r)
        assert len(tds) in (0, 15), 'a row has %d cells, not 15: %s' % (
            len(tds), re.sub(r'<[^>]+>', '', r)[:60])
    print('header 13 -> 15 cells; %d data rows, all rectangular' % (len(ths2) and len(
        [r for r in re.findall(r'<tr[^>]*>.*?</tr>', line)
         if re.findall(r'<td[^>]*>.*?</td>', r)])))

    lines[idx] = line + '\n' + LEGEND
    out = '\n'.join(lines)

    if a.dry_run:
        print('--dry-run: not written. new row would sit after the ChemDFM g3+g4 row.')
        return
    shutil.copy2(REPORT, REPORT + '.bak')
    open(REPORT, 'w').write(out)
    print('wrote %s (backup at %s.bak)' % (REPORT, os.path.basename(REPORT)))


if __name__ == '__main__':
    main()
