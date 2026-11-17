#!/usr/bin/env python
"""Fill section 3's double-bar cells from the paired intent panel, and show its control row.

THE PROBLEM THIS SOLVES, AND THE TRAP IN SOLVING IT. Section 3's `sensible`/`reasoning` columns were
scored by an in-house round under an earlier ownership rule; the g3+g4 row reads 92.4%/46.5% there.
The paired panel that scores the intent arm uses the strict rule and a freshly retrained g3+g4
CONTROL in the same sitting, and that control reads 95.0%/6.9%. Same model family, 40 points apart
on reasoning, because the ruler changed -- so dropping 10.6% into a column whose neighbours read
46.5% would manufacture a catastrophic-looking regression out of nothing.

The fix: every filled cell carries its OWN control beside it ("10.6% vs 6.9% ctrl"), so the cell is
self-contained and cannot be read against the column. The full panel, all three arms and all eight
axes, goes in its own table below with the McNemar tests and the multiplicity correction.

Idempotent: re-running finds the row already patched and leaves it alone.
Backup: covalentformer_report.html.bak_intent_panel
"""
from __future__ import annotations

import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, 'covalentformer_report.html')

OLD_ROW = ('<tr style="background:var(--accent-bg)"><td><b>ChemDFM-14B</b></td>'
           '<td><b>g3+g4+intent</b></td><td><span class="num">0.969</span></td>'
           '<td><span class="num">0.760</span></td><td><span class="num">0.004</span></td>'
           '<td><span class="num">0.647</span></td><td><span class="num">0.636</span></td>'
           '<td><span class="num">0.472</span></td>'
           '<td><span class="tbd">TBD</span>&#8214;</td>'
           '<td><span class="tbd">TBD</span>&#8214;</td>'
           '<td><span class="tbd">TBD</span>&#8214;</td>'
           '<td><span class="tbd">TBD</span>&#8214;</td>'
           '<td><b><span class="num">73.3%</span></b></td>'
           '<td><span class="tbd">TBD</span>&#8214;</td>'
           '<td><span class="tbd">TBD</span>&#8214;</td></tr>')


def cell(arm, ctrl, bold=False):
    """A value that can only be read against its own control, never against the column."""
    v = '<span class="num">%s</span>' % arm
    if bold:
        v = '<b>%s</b>' % v
    return ('<td>%s<span class="vs">vs %s ctrl</span>&Dagger;&Dagger;</td>' % (v, ctrl))


NEW_ROW = ('<tr style="background:var(--accent-bg)"><td><b>ChemDFM-14B</b></td>'
           '<td><b>g3+g4+intent</b></td><td><span class="num">0.969</span></td>'
           '<td><span class="num">0.760</span></td><td><span class="num">0.004</span></td>'
           '<td><span class="num">0.647</span></td><td><span class="num">0.636</span></td>'
           '<td><span class="num">0.472</span></td>'
           + cell('93.8%', '95.0%')                      # sensible
           + cell('10.6%', '6.9%')                       # reasoning
           + '<td><span class="num" style="opacity:.45">&mdash;</span></td>'   # sensible_codex
           + '<td><span class="num" style="opacity:.45">&mdash;</span></td>'   # reasoning_codex
           + '<td><b><span class="num">73.3%</span></b></td>'                  # intent stated
           + cell('8.5%', '2.9%', bold=True)             # intent useful
           + cell('53.7%', '59.4%')                      # invented chem
           + '</tr>')

CSS = """
<style id="intent-panel-css">
.vs{display:block;font-size:.72em;opacity:.6;font-weight:400;letter-spacing:.01em}
table.panel3{border-collapse:collapse;margin:.6em 0 .2em}
table.panel3 th,table.panel3 td{padding:.3em .55em;border-bottom:1px solid var(--rule,#ddd);
  text-align:right;font-variant-numeric:tabular-nums}
table.panel3 th:first-child,table.panel3 td:first-child{text-align:left}
table.panel3 tr.ctrl{background:rgba(128,128,128,.09)}
table.panel3 td.sig{font-weight:600}
table.panel3 .deg{opacity:.45}
</style>
"""

PANEL = """
<h3 id="intent-panel">The paired intent panel &mdash; and why it does not support the arm</h3>
<p class="tnote">The cells above marked <b>&Dagger;&Dagger;</b> come from this panel, not from the
round that scored the columns they sit in. <b>160 cases, 3 reviewers, 3 blind slots per case,
11,176 judgements.</b> Each case carries all three arms, so every comparison below is paired, and
the <b>g3+g4 control was retrained and scored in the same sitting under the same strict ownership
rule</b> &mdash; which is the only reason the arm numbers mean anything. Verdicts are
majority-of-3; <code>any</code>, <code>all</code> and per-label aggregations move <i>reasoning</i>
by about four points and are in
<code>experiments/covalentformer/v6/score_intent_panel.py</code>, which also wrote these
numbers.</p>
<table class="panel3"><thead><tr><th>arm</th><th>sensible</th><th>reasoning<br>
<span style="font-weight:400;opacity:.7">would show a chemist</span></th><th>edit identified</th>
<th>atom attribution</th><th>invented chem &darr;</th><th>intent stated</th>
<th>intent specific</th><th>intent useful</th></tr></thead><tbody>
<tr class="ctrl"><td><b>g3+g4 control</b><br><span style="font-size:.8em;opacity:.65">retrained,
same sitting</span></td><td>95.0%</td><td>6.9%</td><td>50.6%</td><td>16.9%</td><td>59.4%</td>
<td>83.1%</td><td class="deg">100%</td><td>2.9%</td></tr>
<tr><td>g3+g4+<b>intent</b></td><td>93.8%</td><td>10.6%</td><td>51.9%</td><td>21.9%</td>
<td>53.7%</td><td>86.9%</td><td class="deg">100%</td><td>8.5%</td></tr>
<tr><td>g3+g4+<b>intent (ext)</b></td><td>94.4%</td><td>11.9%</td><td>57.5%</td><td>23.1%</td>
<td>57.5%</td><td>96.3%</td><td class="deg">100%</td><td class="sig">10.4%</td></tr>
</tbody></table>
<p class="tnote"><b>Paired McNemar against the control</b>, written as +arm/&minus;control on discordant
cases. <i>reasoning</i>: intent +16/&minus;10 (p=0.33), intent_ext +16/&minus;8 (p=0.15).
<i>intent useful</i>: intent +10/&minus;4 (p=0.18), intent_ext <b>+14/&minus;3 (p=0.013)</b>.
<i>atom attribution</i>: +17/&minus;9 (p=0.17), +19/&minus;9 (p=0.087). <i>sensible</i> is a wash
both ways (p=0.77, p=1.00) and <i>invented chemistry</i> does not move.</p>
<p class="tnote"><b>The honest reading: nothing here survives the twelve tests it took to find it.</b>
Holm-corrected across the twelve pre-specified arm-vs-control comparisons, the one raw-significant
cell &mdash; intent useful, external variant &mdash; goes from p=0.013 to <b>p=0.153</b>, and every
other test lands at 1.000. What the panel does show is a <i>consistent direction</i>: the external
intent arm is ahead of its own control on reasoning, usefulness and atom attribution
simultaneously, roughly tripling intent-usefulness off a 2.9% floor. At 160 cases that is a signal
worth powering properly, not a result. The arm is not established.</p>
<p class="tnote"><b>intent specific reads 100% on all three arms, control included</b>, which is
the clearest statement available that the column measures the sentence template rather than the
chemistry &mdash; it cannot separate an arm trained to state intent from one that was not. It is
greyed for that reason, and <b>intent stated</b> should be read the same way: it counts a clause,
not a good one. The <code>_codex</code> columns stay <span style="opacity:.6">&mdash;</span>: that
external panel was never run for this arm, so the cells are unmeasured rather than pending.</p>
"""


def main():
    t = open(REPORT).read()
    if 'id="intent-panel"' in t:
        print('already patched; nothing to do')
        return 0
    if OLD_ROW not in t:
        print('ERROR: the g3+g4+intent row does not match byte-for-byte. The report changed under '
              'this patch; re-extract the row before running.', file=sys.stderr)
        return 1
    shutil.copy2(REPORT, REPORT + '.bak_intent_panel')

    t = t.replace(OLD_ROW, NEW_ROW, 1)

    # The standing note says the panel is still awaited. It has been run; rewrite that sentence
    # and hang the panel off the end of the note.
    old_wait = ('<b>&#8214;</b> marks cells awaiting that panel, which scores this arm against a '
                'freshly retrained g3+g4 control in one sitting, both arms blind and '
                'slot-randomised per case.')
    new_wait = ('<b>That panel has since been run</b> &mdash; 160 cases, 3 reviewers, 3 blind '
                'slots, against a freshly retrained g3+g4 control scored in the same sitting '
                '&mdash; and it is reported in full directly below, because its control row sits '
                '40 points away from the published g3+g4 column on reasoning and the two rulers '
                'must not be mixed.')
    if old_wait in t:
        t = t.replace(old_wait, new_wait, 1)
    else:
        print('WARNING: the "awaiting that panel" sentence was not found; note left as-is',
              file=sys.stderr)

    # CSS into <head>, panel after the section-3 note div.
    t = t.replace('</head>', CSS + '</head>', 1)
    anchor = '<h2><span class="sn">4</span>Generation sample</h2>'
    if anchor not in t:
        print('ERROR: section 4 heading not found; cannot place the panel', file=sys.stderr)
        return 1
    t = t.replace(anchor, PANEL + '\n' + anchor, 1)

    open(REPORT, 'w').write(t)
    print('patched %s (backup .bak_intent_panel)' % os.path.basename(REPORT))
    for probe, want in [('id="intent-panel"', 1), ('&Dagger;&Dagger;', 5),
                        ('class="tbd">TBD', 3), ('intent-panel-css', 1)]:
        print('  %-24s %d (expected %s)' % (probe, t.count(probe), want))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
