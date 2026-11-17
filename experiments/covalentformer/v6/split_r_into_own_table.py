#!/usr/bin/env python3
"""Move the R arm out of the section-3 table and into its own, and relabel the combined row.

    python split_r_into_own_table.py --dry-run
    python split_r_into_own_table.py

WHY R DOES NOT BELONG IN THE BIG TABLE. Every other row in section 3 is scored on a proposed
analogue: validity, uniqueness, echo, TC-to-input, warhead retention, scaffold retention, and
the two chemist columns all ask about a molecule. R emits a rationale and NO molecule -- 0 of
262 rows carry a SMILES, by design -- so six of those columns are structurally empty for it
and `sensible`/`reasoning` would mean something different if filled: a judgement about an
intent written for one input, not about an analogue. Leaving R in the table forces a reader
into exactly the comparison that is invalid.

So R gets a table of its own, carrying the axes it IS accountable to, which currently live
only in a footnote: how often it names a residue, how many it names, whether those residues
are real rows of that pair's contact table, and how its sentence compares against the several
reference sentences chemists wrote for the same pair.

WHAT THE COMBINED ROW IS. `pipeline` IS the R-then-M row -- R proposes, M builds, nothing
forced. It is the honest end-to-end number and the one directly comparable to the joint arms,
so it is relabelled to say so rather than reading as a third M variant.
"""
import argparse
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(os.path.dirname(HERE), 'covalentformer_report.html')

R_TABLE = (
    '<h3>3b&nbsp; The R arm, scored on the rationale alone</h3>'
    '<div class="tw"><table class="nums"><thead><tr>'
    '<th>arm</th><th>data</th><th>rows</th>'
    '<th>names a residue</th>'
    '<th>residues<br><span style="font-weight:400;opacity:.7">per sentence</span></th>'
    '<th>groundedness<br><span style="font-weight:400;opacity:.7">micro</span></th>'
    '<th>fully grounded</th>'
    '<th>selectivity<br><span style="font-weight:400;opacity:.7">multi-ref</span></th>'
    '<th>token F1<br><span style="font-weight:400;opacity:.7">multi-ref</span></th>'
    '<th>invented chem &darr;</th>'
    '<th>intent sensible</th><th>intent reasoning</th>'
    '</tr></thead><tbody>'
    '<tr style="background:var(--accent-bg)">'
    '<td><b>Covalentformer R</b></td>'
    '<td>PocketPair-14k R-split</td>'
    '<td><span class="num">262</span></td>'
    '<td><span class="num">100%</span></td>'
    '<td><span class="num">2.24</span></td>'
    '<td><span class="num">0.869</span></td>'
    '<td><span class="num">0.729</span></td>'
    '<td><span class="num">0.421</span></td>'
    '<td><span class="num">0.274</span></td>'
    '<td><span class="num">13.1%</span></td>'
    '<td><span class="tbd">panel</span>&#8225;</td>'
    '<td><span class="tbd">panel</span>&#8225;</td>'
    '</tr>'
    '<tr><td>chemists&rsquo; reference sentences</td><td>&mdash;</td>'
    '<td><span class="num">262</span></td>'
    '<td><span class="num">100%</span></td>'
    '<td><span class="num">2.42</span></td>'
    '<td><span class="num">1.000</span></td>'
    '<td><span class="num">1.000</span></td>'
    '<td><span class="num" style="opacity:.45">&mdash;</span></td>'
    '<td><span class="num" style="opacity:.45">&mdash;</span></td>'
    '<td><span class="num">0.0%</span></td>'
    '<td><span class="num" style="opacity:.45">&mdash;</span></td>'
    '<td><span class="num" style="opacity:.45">&mdash;</span></td>'
    '</tr></tbody></table></div>'
    '<div class="note"><b>Why this is a separate table.</b> Every column in section 3 asks '
    'about a proposed analogue, and R proposes none &mdash; 0 of 262 rows emit a SMILES, by '
    'design. Scoring it there would have meant six structurally empty columns and two chemist '
    'columns that mean a different thing: for R, <b>sensible</b> and <b>reasoning</b> are '
    'judgements about an intent written for one input molecule, not about an analogue, so they '
    'are not comparable to the same columns above and are labelled <b>intent sensible</b> / '
    '<b>intent reasoning</b> here. '
    '<b>The ceiling row is the chemists&rsquo; own sentences</b> scored by the same '
    'instrument on the same 262 pairs, which is what makes the R row readable: R names a '
    'residue in every sentence and names 2.24 of them against the chemists&rsquo; 2.42, so it '
    'is not under-citing. '
    '<b>And groundedness is the trap.</b> 0.869 looks close to the ceiling because it is pure '
    'set membership &mdash; it asks only whether a named residue appears somewhere in that '
    'pair&rsquo;s contact table. It cannot see wrong-atom attribution. The R-intent panel put '
    'automated groundedness at 0.897 against <b>47.5% reviewer-confirmed atom ownership</b>, '
    'a 42-point gap, and that gap is the whole case for GRPO rewarding atom ownership rather '
    'than residue existence. '
    '<b>Multi-reference selectivity 0.421 and token F1 0.274</b> are measured against the '
    '1.73 reference sentences per prompt that chemists wrote, so they are scored against a '
    'set rather than a single gold string &mdash; R is a sampler, not a function, and must '
    'never be decoded greedily (its own greedy sentence drives downstream recovery to 0.016 '
    'against 0.703 for a chemist&rsquo;s). The split eval ran at k=8, temperature 0.9. '
    'All figures carry the same caveat as section 3: '
    '<code>val_is_model_selection_not_held_out</code>.</div>'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    s = open(REPORT).read()

    if '3b&nbsp; The R arm' in s:
        print('already split; nothing to do')
        return

    start = s.index('<span class="sn">3</span>')
    end = s.index('<span class="sn">4</span>')
    blk = s[start:end]

    # 1. pull the R row out of the big table
    rows = re.findall(r'<tr[^>]*>.*?</tr>', blk, re.S)
    r_rows = [r for r in rows if 'Covalentformer R</b>' in r]
    if len(r_rows) != 1:
        raise SystemExit(f'expected exactly 1 R row, found {len(r_rows)}')
    blk2 = blk.replace(r_rows[0], '')

    # 2. relabel the pipeline row so it reads as the combined arm, not a third M variant
    old = ('<td><b>Covalentformer M</b> <span style="opacity:.7">| R pipeline</span></td>')
    new = ('<td><b>Covalentformer R&rarr;M</b> '
           '<span style="opacity:.7">combined, end to end</span></td>')
    if old not in blk2:
        raise SystemExit('could not find the pipeline row label to relabel')
    blk2 = blk2.replace(old, new)

    # 3. the two M-only rows say what they are scored on
    blk2 = blk2.replace(
        '<td><b>Covalentformer M</b> <span style="opacity:.7">| oracle sentence</span></td>',
        '<td><b>Covalentformer M</b> <span style="opacity:.7">alone, oracle sentence</span></td>')
    blk2 = blk2.replace(
        '<td><b>Covalentformer M</b> <span style="opacity:.7">| mismatched sentence</span></td>',
        '<td><b>Covalentformer M</b> <span style="opacity:.7">alone, mismatched sentence</span></td>')

    # every surviving row must still be 17 cells
    counts = {len(re.findall(r'<t[dh][^>]*>', r))
              for r in re.findall(r'<tr[^>]*>.*?</tr>', blk2, re.S)}
    if counts != {17}:
        raise SystemExit(f'cell counts after removing the R row: {counts}')

    # 4. append R's own table after the section-3 block
    blk2 = blk2 + R_TABLE

    out = s[:start] + blk2 + s[end:]
    n = len(re.findall(r'<tr[^>]*>', blk2)) - 1
    print(f'section 3: {n} rows after removing R (all 17 cells); R table appended')
    if a.dry_run:
        return
    shutil.copy(REPORT, REPORT + '.bak_rsplit')
    open(REPORT, 'w').write(out)
    print(f'wrote {REPORT} (backup .bak_rsplit)')


if __name__ == '__main__':
    main()
