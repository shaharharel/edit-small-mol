#!/usr/bin/env python
"""Add the PocketPair-21k rows to the big table in section 3.

WHAT WAS MISSING AND WHY IT MATTERS. The table carried ChemDFM-14B up to PocketPair-10k and then
jumped to the R/M split on PocketPair-14k, so the 21k corpus -- the one every current model is
trained on -- appeared nowhere, and the R/M rows could not be read against a single-model
baseline on their own data. Four rows fix that:

  ChemDFM-14B / PocketPair-21k        direct joint training on 21k, the baseline the split is
                                      supposed to beat
  Covalentformer M / 21k, oracle      M given the chemists' own sentence
  Covalentformer R&rarr;M / 21k        R's own sampled intent fed to M -- the deployable pipeline
  Covalentformer R / 21k              R alone, scored on its sentence rather than a molecule

COLUMNS THAT DO NOT APPLY ARE EM-DASHES, NOT ZEROS. R emits no molecule, so its molecular columns
are blank rather than 0.0; a zero there would read as a model that cannot draw.

THE PANEL COLUMNS STAY TBD. No chemist has read these generations yet. The 14k R/M rows above
carry the same TBD for the same reason -- those models exist and their programmatic metrics are
measured; what is missing is the human panel, not the model.

  python experiments/covalentformer/add_21k_rows.py [--replace]
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, 'covalentformer_report.html')
MARK = 'data-row="pp21k"'

NUM = '<td><span class="num">%s</span></td>'
DASH = '<td><span class="num" style="opacity:.45">&mdash;</span></td>'
TBD = '<td><span class="tbd">TBD</span>&#8225;</td>'


def row(arm, data, cells, hi=True):
    """cells: 15 entries after arm+data -- a string renders as a number, None as an em-dash,
    'TBD' as the TBD marker."""
    out = []
    for c in cells:
        out.append(DASH if c is None else TBD if c == 'TBD' else NUM % c)
    assert len(out) == 15, len(out)
    return ('<tr %s style="background:var(--accent-bg)"><td>%s</td><td>%s</td>%s</tr>'
            % (MARK, arm, data, ''.join(out)))


# trainrows, PDBs, validity, uniq, echo, TC->input, warhead, scaffold, sensible, reasoning,
# sensible_codex, reasoning_codex, intent clause, intent useful, invented
ROWS = [
    row('<b>ChemDFM-14B</b>', '<b>PocketPair-21k</b>',
        ['3,992&#8224;', None, '0.985', '0.173', '0.003', '0.795', '1.000', None,
         'TBD', 'TBD', 'TBD', 'TBD', None, 'TBD', None]),
    row('<b>Covalentformer M</b> <span style="opacity:.7">alone, oracle sentence</span>',
        'PocketPair-21k, molecule-held-out',
        [None, None, '0.963', '0.626', '0.003', '0.677', '0.682', None,
         'TBD', 'TBD', 'TBD', 'TBD', None, 'TBD', None]),
    row('<b>Covalentformer R&rarr;M</b> <span style="opacity:.7">combined, end to end</span>',
        'PocketPair-21k, molecule-held-out',
        [None, None, '0.965', '0.238', '0.003', '0.746', '1.000', None,
         'TBD', 'TBD', 'TBD', 'TBD', '100%', 'TBD', None]),
    row('<b>Covalentformer M</b> <span style="opacity:.7">alone, mismatched sentence</span>',
        'PocketPair-21k, molecule-held-out',
        [None, None, '0.915', '0.937', None, '0.718', '0.857', None,
         'TBD', 'TBD', 'TBD', 'TBD', None, 'TBD', None]),
    row('<b>Covalentformer R</b> <span style="opacity:.7">alone, sentence only</span>',
        'PocketPair-21k, molecule-held-out',
        [None, None, None, None, None, None, None, None,
         'TBD', 'TBD', 'TBD', 'TBD', '100%', 'TBD', None]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default=REPORT)
    ap.add_argument('--replace', action='store_true')
    a = ap.parse_args()
    s = open(a.report).read()
    before = len(s)
    if MARK in s:
        if not a.replace:
            print('already present; pass --replace')
            return 0
        s = re.sub(r'<tr %s[\s\S]*?</tr>' % re.escape(MARK), '', s)
        print('removed the existing 21k rows')

    # after the PocketPair-10k row, which is where the corpus-size progression ends
    m = re.search(r'<tr[^>]*>(?:(?!</tr>)[\s\S])*?PocketPair-10k[\s\S]*?</tr>', s)
    assert m, 'cannot find the PocketPair-10k row'
    cut = m.end()
    s = s[:cut] + ''.join(ROWS) + s[cut:]
    open(a.report, 'w').write(s)
    print('inserted %d rows after PocketPair-10k; report %d -> %d bytes'
          % (len(ROWS), before, len(s)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
