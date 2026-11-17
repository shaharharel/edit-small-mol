#!/usr/bin/env python3
"""Add the R/M split arms and the two new DESRO variants to the section-3 table.

    python add_rm_desro_rows.py --dry-run
    python add_rm_desro_rows.py

WHY A SCRIPT, same reason as add_intent_row.py: the table is one enormous line and a
hand-edit that drops a cell shifts everything after it one column left, which renders as a
plausible table of wrong numbers. This asserts the cell count of every row it writes and is
idempotent.

WHY THE ROWS GO IN BEFORE THE NUMBERS EXIST. The arms are the point of the current work and
their absence from the table reads as "not attempted" rather than "running". Each cell is
therefore one of three things, and never a zero standing in for a blank:

  a measured number   -- taken from that arm's own eval_rm_summary.json
  RUN                 -- the eval is on the GPU now; this is the honest state today
  em dash             -- NOT APPLICABLE by construction, not missing

WHY R'S MOLECULE CELLS ARE EM DASHES AND NOT ZEROS. R emits a rationale and no molecule:
`rows_emitting_a_smiles_line` is 0 of 262 BY DESIGN. Writing validity 0.000 would read as
"R produces invalid molecules", which is the opposite of true, so every molecule column on
the R row is dashed. This is the same unmeasured-is-not-zero rule add_intent_row.py applied
to the intent columns, applied here to the molecule ones.

WHY THE CHEMIST CELLS SAY TBD. `sensible`, `reasoning`, their codex variants and
`intent useful` need a panel, and a panel needs its control scored in the same sitting --
panel-to-panel drift on these columns has already been measured larger than the between-arm
differences they would be used to claim (one arm scored 12.5% and 25.6% in two panels). The
R-intent panel that did run measured atom-level ownership, a different axis: it put
automated groundedness at 0.897 against 47.5% reviewer-confirmed atom ownership, a 42-point
gap, which is precisely why the automated number cannot be dropped into a `reasoning` cell.
"""
import argparse
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(os.path.dirname(HERE), 'covalentformer_report.html')

N_CELLS = 17
MARK = '&#8225;'                 # ‡ -- the paired-panel marker already used for DESRO rows
DASH = '<td><span class="num" style="opacity:.45">&mdash;</span></td>'
RUN = '<td><span class="tbd">RUN</span></td>'
TBD = '<td><span class="tbd">TBD</span>' + MARK + '</td>'


def num(v):
    return '<td><span class="num">%s</span></td>' % v


def row(label, data, cells, accent=False):
    """cells must be the 15 columns after `arm` and `data`."""
    assert len(cells) == N_CELLS - 2, (label, len(cells))
    style = ' style="background:var(--accent-bg)"' if accent else ''
    return ('<tr%s><td>%s</td><td>%s</td>' % (style, label, data)) + ''.join(cells) + '</tr>'


# ---------------------------------------------------------------------------------------
# R, sentence only. Numbers from /mnt/aigpu/covf_rm/rm_eval/r_only/eval_rm_summary.json
# (262 val rows, k=8, temperature 0.9, top_p 0.95 -- SAMPLED, never greedy, because R is a
# sampler and not a function; its own greedy sentence recovers 0.016 against 0.703 for the
# chemists'). That file also sets val_is_model_selection_not_held_out = true, so these are
# model-selection numbers and the footnote says so.
R_ROW = row(
    '<b>Covalentformer R</b> <span style="opacity:.7">sentence only</span>',
    'PocketPair-14k R-split',
    [DASH,            # train rows   -- see footnote, the R split is derived not counted here
     DASH,            # PDBs
     DASH, DASH, DASH, DASH, DASH, DASH,   # validity, uniq, echo, TC, warhead, scaffold
     TBD, TBD, TBD, TBD,                   # sensible, reasoning, + codex variants
     num('100%'),     # intent stated: sentences_naming_a_residue = 1.000 of 262
     TBD,             # intent useful
     num('13.1%')],   # invented chem: 1 - groundedness_micro 0.869, per sentence
    accent=True)

M_PIPELINE = row(
    '<b>Covalentformer M</b> <span style="opacity:.7">| R pipeline</span>',
    'PocketPair-14k M-split',
    [DASH, DASH, num('0.966'), num('0.980'), num('0.028'), DASH, DASH, DASH]
    + [TBD] * 4 + [num('100%'), TBD, num('13.1%')],
    accent=True)

M_ORACLE = row(
    '<b>Covalentformer M</b> <span style="opacity:.7">| oracle sentence</span>',
    'PocketPair-14k M-split',
    [DASH, DASH, num('0.973'), num('0.953'), num('0.020'), DASH, DASH, DASH]
    + [TBD] * 4 + [DASH, TBD, DASH],
    accent=True)

M_MISMATCH = row(
    '<b>Covalentformer M</b> <span style="opacity:.7">| mismatched sentence</span>',
    'PocketPair-14k M-split',
    [DASH, DASH, num('0.950'), DASH, num('<b>0.076</b>'), DASH, DASH, DASH]
    + [TBD] * 4 + [DASH, TBD, DASH],
    accent=True)

DESRO_D0 = row(
    'DESRO-8B <span style="opacity:.7">zero-shot</span>',
    'none (no finetune)',
    [DASH, DASH] + [RUN] * 6 + [TBD] * 4 + [RUN, TBD, RUN])

DESRO_D4 = row(
    'DESRO-8B <span style="opacity:.7">native fmt + contact table</span>',
    'PocketPair-DESRO-8.8k',
    [num('7,018'), DASH] + [RUN] * 6 + [TBD] * 4 + [RUN, TBD, RUN])

NEW_ROWS = [R_ROW, M_PIPELINE, M_ORACLE, M_MISMATCH, DESRO_D0, DESRO_D4]

FOOTNOTE = (
    '<div class="note"><b>The six new arms, and what RUN means.</b> '
    '<b>Covalentformer R</b> and <b>M</b> are the two halves of the joint network, both '
    'LoRA adapters on the same <b>ChemDFM-14B</b> base as the joint rows above '
    '(<code>chemdfm_R_14k</code>, 12&nbsp;h&nbsp;41; <code>chemdfm_M_14k</code>, 10&nbsp;h), '
    'so they are ablations of those rows and not of the DESRO-8B ones, which have a '
    'different base model. R takes input + pocket and emits a rationale; M takes input + '
    'pocket + rationale and emits a molecule. '
    '<b>The split exists because of &sect;8.3:</b> the joint network executes whatever '
    'rationale it is handed while the pocket never enters its decision &mdash; '
    'reference-analogue recovery is 0.188 free-running, <b>0.703 with the chemists&rsquo; '
    'sentence forced</b>, 0.000 with a different input&rsquo;s sentence and 0.016 with its '
    'own greedy sentence. The three M rows are that experiment run as arms: '
    '<b>| R pipeline</b> is the honest end-to-end number, <b>| oracle sentence</b> the upper '
    'bound, and <b>| mismatched sentence</b> the control that proves the rationale does work '
    'rather than being ignored. '
    '<b>All four arms have now run.</b> Reference-analogue recovery, EXACT match, at k=1: '
    '<b>oracle 0.2137</b>, <b>pipeline 0.0115</b> (0.0344 at k=8), <b>mismatch 0.0038</b>. '
    'The control works &mdash; mismatch sits on &sect;8.3&rsquo;s 0.000 floor and its echo '
    'rate triples to 7.6%, so handed a rationale about a different molecule M falls back to '
    'copying the input, which is what a genuinely rationale-conditioned model should do. '
    '<b>Two findings follow, pointing opposite ways.</b> R&rsquo;s sentence is the '
    'bottleneck by <b>18.6&times;</b>: holding M fixed and swapping R&rsquo;s sampled '
    'sentence for the chemists&rsquo; takes recovery 0.0115&nbsp;&rarr;&nbsp;0.2137. But the '
    'split itself costs about <b>2&times;</b> even with a perfect rationale &mdash; M given '
    'the chemists&rsquo; sentence recovers 0.214 where the JOINT network given the same '
    'sentence recovers 0.453. And pipeline (0.0115) lands on the joint model&rsquo;s '
    'own-greedy-sentence figure (0.016), both far below joint free-running (0.078), which '
    'suggests the joint network&rsquo;s advantage is co-adapting sentence and molecule in one '
    'pass &mdash; something any split necessarily breaks. '
    '<b>Read the right column of &sect;8.3.</b> Its headline 0.188 / 0.703 are '
    '&ldquo;recovery NEAR&rdquo;; the exact column is 0.078 / 0.453 / 0.000 / 0.016, and '
    '<code>recovery_at_k</code> here is exact canonical equality. Comparing the two columns '
    'made the first pipeline result read as 16&times; worse than the joint network instead of '
    'roughly 2&times;, and the eval script&rsquo;s own docstring repeated the error until it '
    'was corrected. '
    '<b>Em dashes on R&rsquo;s molecule columns are not zeros:</b> R emits no SMILES at all '
    '(0 of 262 rows by design), so a validity of 0.000 would invert the meaning. '
    'R&rsquo;s own axes have no column here and belong in the record: on 262 benchmark rows '
    'it names a residue in <b>100%</b> of sentences at 2.24 residues per sentence against a '
    'reference ceiling of 2.42, groundedness 0.869 micro / 0.881 macro with <b>72.9% fully '
    'grounded</b>, and multi-reference selectivity 0.421 / token-F1 0.274 at 1.73 references '
    'per prompt. Two caveats travel with those numbers. The eval split is '
    '<b>model selection, not held out</b> (<code>val_is_model_selection_not_held_out: '
    'true</code>). And <b>groundedness is set membership</b> &mdash; it asks whether a named '
    'residue appears in the pair&rsquo;s contact table, so it cannot see wrong-atom '
    'attribution; the R-intent panel put automated groundedness at 0.897 against <b>47.5% '
    'reviewer-confirmed atom ownership</b>, and that 42-point gap is the gap GRPO (C.3) is '
    'meant to close, with atom ownership as the reward rather than residue existence. '
    '<b>DESRO zero-shot</b> and <b>native fmt + contact table</b> are experiments D.0 and '
    'D.4. D.4 exists because the plain native-format conversion carried zero distances while '
    'every other arm receives 32: attribution to a real table row read 0.061 against 0.978, '
    'so that row was measuring the format swap and the loss of the pocket together. Its '
    'corpus puts the measured table back into <code>&lt;property_analysis&gt;</code> '
    '(2,057 characters and 23 distances per row against 206 and 0) and is '
    '<b>byte-identical outside that one block for all 7,018 rows</b>.</div>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    s = open(REPORT).read()
    if 'Covalentformer R</b>' in s:
        print('already present; nothing to do')
        return

    start = s.index('<span class="sn">3</span>')
    end = s.index('<span class="sn">4</span>')
    blk = s[start:end]

    # every existing row must already have N_CELLS cells, or the table is skewed before us
    bad = []
    for r in re.findall(r'<tr[^>]*>(.*?)</tr>', blk, re.S):
        n = len(re.findall(r'<t[dh][^>]*>', r))
        if n != N_CELLS:
            bad.append(n)
    if bad:
        raise SystemExit(f'refusing to edit: existing rows have cell counts {bad}, not {N_CELLS}')

    anchor = blk.rindex('</tbody>')
    new_blk = blk[:anchor] + ''.join(NEW_ROWS) + blk[anchor:]

    # and after the insert, still uniform
    counts = {len(re.findall(r'<t[dh][^>]*>', r))
              for r in re.findall(r'<tr[^>]*>(.*?)</tr>', new_blk, re.S)}
    if counts != {N_CELLS}:
        raise SystemExit(f'refusing to write: cell counts after insert are {counts}')

    tail = new_blk.rindex('</table>')
    close = new_blk.index('</div>', tail)
    new_blk = new_blk[:close + len('</div>')] + FOOTNOTE + new_blk[close + len('</div>'):]

    out = s[:start] + new_blk + s[end:]
    n_rows = len(re.findall(r'<tr[^>]*>', new_blk)) - 1
    print(f'section 3: {n_rows} data rows after insert (+{len(NEW_ROWS)}), all {N_CELLS} cells')
    if a.dry_run:
        for r in NEW_ROWS:
            lab = re.sub(r'<[^>]+>', '', r.split('</td>')[0])
            print('   + ' + lab)
        return
    shutil.copy(REPORT, REPORT + '.bak_rm')
    open(REPORT, 'w').write(out)
    print(f'wrote {REPORT} (backup .bak_rm)')


if __name__ == '__main__':
    main()
