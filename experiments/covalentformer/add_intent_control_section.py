#!/usr/bin/env python
"""Add the intent-control section: does the stated reason decide the molecule?

WHY THIS SECTION EXISTS SEPARATELY FROM SECTION 3. Section 3 asks how good a proposal is. This
asks a different question -- whether the model is STEERABLE -- and it needs its own controls to
be readable at all:

    oracle    M given the chemists' own reason for that pair
    R -> M    M given R's generated reason (the real pipeline)
    mismatch  M given a reason belonging to a DIFFERENT pair
    none      M given no reason

`none` turned out not to be a neutral baseline: M echoes the input 100% of the time when given
no reason, so its property deltas are all exactly zero and its Tanimoto-to-reference is just the
input's own similarity. It is reported because that refusal is itself a finding, not because it
is a comparator. `mismatch` is the honest control.

The property table is the part that goes beyond Tanimoto. Every row is classified by what its
reason TARGETS, read from the reason text rather than the assay, and the signed property change
(generated - input) is compared across arms on exactly those rows, paired by input.

  python experiments/covalentformer/add_intent_control_section.py [--replace]
"""
import argparse
import html
import json
import os

from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog('rdApp.*')
HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, 'covalentformer_report.html')
MARK = 'id="sec-intent-control"'


def esc(x):
    return html.escape(str(x if x is not None else ''), quote=False)


def svg(smi, w=250, h=185):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return '<div style="font:11px monospace;opacity:.6">unparseable</div>'
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    return d.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>\n", '')


def props_cell(p, ref=None, key=None):
    if not p:
        return ''
    out = []
    for k in ('MW', 'cLogP', 'TPSA'):
        v = p.get(k)
        s = '%s %s' % (k, v)
        if ref and k == key:
            d = v - ref[k]
            col = '#157f3b' if d < 0 else '#b42318'
            s += ' <b style="color:%s">(%+.1f)</b>' % (col, d)
        out.append(s)
    return '<div style="font:11px ui-monospace,monospace;opacity:.85">' + ' · '.join(out) + '</div>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default=REPORT)
    ap.add_argument('--arms', default=os.path.join(HERE, 'intent_control_arms.json'))
    ap.add_argument('--props', default=os.path.join(HERE, 'intent_control_props.json'))
    ap.add_argument('--examples', default=os.path.join(HERE, 'intent_control_examples.json'))
    ap.add_argument('--replace', action='store_true')
    a = ap.parse_args()

    arms = json.load(open(a.arms))
    props = json.load(open(a.props))
    ex = json.load(open(a.examples))

    # ---- the arm table ----
    rows = ''
    for r in arms:
        hi = ' style="background:var(--accent-bg)"' if r['arm'] == 'oracle' else ''
        rows += ('<tr%s><td><b>%s</b></td><td>%s</td><td><span class="num">%d</span></td>'
                 '<td><span class="num">%s</span></td><td><span class="num">%s</span></td>'
                 '<td><span class="num">%s</span></td><td><span class="num">%s</span></td>'
                 '<td>%s</td></tr>'
                 % (hi, esc(r['arm']), esc(r['reason_given']), r['n'],
                    '%.3f' % r['tc_to_ref'], '%.3f' % r['tc_median'],
                    '%.1f%%' % (100 * r['validity']), '%.1f%%' % (100 * r['echo']),
                    esc(r.get('vs_mismatch', ''))))
    arm_tbl = ('<div class="tw"><table class="nums"><thead><tr><th>arm</th><th>reason given to M'
               '</th><th>n</th><th>mean TC&rarr;reference</th><th>median</th><th>validity</th>'
               '<th>echo input &darr;</th><th>paired &Delta; vs mismatch</th></tr></thead>'
               '<tbody>%s</tbody></table></div>' % rows)

    # ---- the property table ----
    prow = ''
    for p in props:
        cells = ''.join('<td><span class="num">%+.2f</span></td>' % p['arms'][k]
                        for k in p['arm_order'])
        # "moves as asked" needs a MAGNITUDE, not just a sign: basicity at -0.03 basic nitrogens
        # is flat, and calling it a success on the sign alone is how a null result gets a tick.
        FLAT = {'TPSA': 1.0, 'cLogP': 0.10, 'MW': 2.0, 'RotB': 0.20, 'basicN': 0.10}
        v = p['arms'][p['arm_order'][0]]
        flat = abs(v) < FLAT.get(p['prop'], 0.0)
        ok = (not flat) and v * p['want'] > 0
        prow += ('<tr><td>%s %s</td><td><code>%s</code></td><td><span class="num">%d</span></td>'
                 '%s<td>%s</td></tr>'
                 % (esc(p['targets']), '&darr;' if p['want'] < 0 else '&uarr;',
                    esc(p['prop']), p['n'], cells,
                    '<span style="color:#157f3b">moves as asked</span>' if ok
                    else '<span style="opacity:.6">flat</span>' if flat
                    else '<span style="color:#b42318">wrong direction</span>'))
    head = ''.join('<th>%s</th>' % esc(k) for k in props[0]['arm_order'])
    prop_tbl = ('<div class="tw"><table class="nums"><thead><tr><th>the reason targets</th>'
                '<th>property</th><th>rows</th>%s<th></th></tr></thead><tbody>%s</tbody>'
                '</table></div>' % (head, prow))

    # ---- worked examples ----
    cards = ''
    for x in ex:
        cards += (
            '<tr><td class="mol">%s%s</td>'
            '<td style="width:300px"><div class="lbl-hd">the reason it was given</div>'
            '<div class="lbl-rsn">%s</div>'
            '<div class="lbl-meta" style="margin-top:8px">target %s &middot; targets '
            '<code>%s</code></div></td>'
            '<td class="mol">%s%s</td>'
            '<td style="width:300px"><div class="lbl-hd" style="opacity:.75">a reason for a '
            'DIFFERENT pair</div><div class="lbl-rsn" style="opacity:.8">%s</div></td>'
            '<td class="mol">%s%s</td></tr>'
            % (svg(x['input_smiles']), props_cell(x['input_props']),
               esc(x['oracle_reason']), esc((x['target'] or '')[:46]), esc(x['prop']),
               svg(x['oracle_smiles']), props_cell(x['oracle_props'], x['input_props'], x['prop']),
               esc(x['other_reason']),
               svg(x['other_smiles']), props_cell(x['other_props'], x['input_props'], x['prop'])))
    ex_tbl = ('<div class="tw"><table class="lbl-t"><thead><tr><th>input</th>'
              '<th>its own reason</th><th>molecule under that reason</th>'
              '<th>control reason (another pair)</th><th>molecule under the control</th></tr>'
              '</thead><tbody>%s</tbody></table></div>' % cards)

    pocket_tbl = (
        '<div class="tw"><table class="nums"><thead><tr><th>what the model was trained on</th>'
        '<th>rows</th><th>groundedness</th><th>selectivity</th><th>validity</th>'
        '<th>TC&rarr;reference</th></tr></thead><tbody>'
        '<tr style="background:var(--accent-bg)"><td><b>contact table shown</b> (pocket-21k)</td>'
        '<td><span class="num">200</span></td><td><span class="num">1.000</span></td>'
        '<td><span class="num">0.388</span></td><td><span class="num">0.985</span></td>'
        '<td><span class="num">0.679</span></td></tr>'
        '<tr><td>contact table withheld (blind-21k)</td><td><span class="num">200</span></td>'
        '<td><span class="num">0.432</span></td><td><span class="num">0.121</span></td>'
        '<td><span class="num">1.000</span></td><td><span class="num">0.680</span></td></tr>'
        '</tbody></table></div>')

    block = (
        '<div %s><h2>Does the stated reason decide the molecule?</h2>'
        '<p class="lede">All four arms answer the SAME 349 prompts, held out at the <b>molecule</b> '
        'level: neither the input nor the reference analogue appears anywhere in training. Target '
        'space repeats across papers, so demanding unseen targets leaves 21 of them; demanding '
        'unseen molecules leaves 1,469 rows. The only thing that differs between arms is the '
        'sentence handed to M, and every comparison below is paired on the prompt.</p>'
        '%s'
        '<p class="lede"><b>Given the chemists&rsquo; own sentence M reproduces the analogue they '
        'made:</b> mean TC&rarr;reference 0.918, <b>median 1.000</b>, +0.379 paired over the '
        'mismatch control (p = 5&times;10<sup>&minus;50</sup>, Wilcoxon). <b>R&rsquo;s own intents '
        'carry only a fraction of that signal</b> &mdash; 0.570, just +0.033 over a sentence '
        'written for a different pair (p = 0.014) &mdash; so the gap between the pipeline and the '
        'oracle, not the gap to the control, is what the next round has to close. <b>`none` is not '
        'a baseline:</b> with no sentence M echoes the input in 100%% of rows, so its 0.684 is the '
        'input&rsquo;s own similarity to the reference and all of its property deltas are exactly '
        'zero. The honest control is mismatch.</p>'
        '<h3>Beyond Tanimoto: does a property-directed reason move that property?</h3>'
        '<p class="lede">Each row is classified by what its reason TARGETS, read from the reason '
        'text rather than from the assay, and the signed change (generated &minus; input) is '
        'compared across arms on exactly those rows.</p>'
        '%s'
        '<p class="lede">Three of the six buckets move as asked and are flat or reversed under a '
        'mismatched reason: polarity (+3.62 TPSA on 259 rows), lipophilicity (&minus;0.63 cLogP on '
        '146) and size-down (&minus;31.2 Da on 75). <b>Size-up is flat (&minus;2.0 Da) and rigidity '
        'moves the wrong way</b> (+0.72 rotatable bonds), and basicity does not budge, so '
        'steerability is real but uneven &mdash; strongest for the '
        'properties a single functional-group swap can move.</p>'
        '<h3>The same input, two different reasons</h3>'
        '<p class="lede">Real rows from the held-out set. Left to right: the input, its own reason '
        'and what M proposed, then a reason belonging to a different pair and what M proposed '
        'instead. The bracketed number is the change in the property that reason targets.</p>'
        '%s'
        '<h3>And what does the pocket decide?</h3>'
        '<p class="lede">Same corpus, same 200 held-out prompts, one difference: whether the '
        'per-atom contact table was in the prompt during training and generation.</p>'
        '%s'
        '<p class="lede">The pocket decides <b>what the sentence may cite</b> &mdash; groundedness '
        '1.000 against 0.432, selectivity 0.388 against 0.121 &mdash; and it does <b>not</b> decide '
        'the molecule: TC&rarr;reference is 0.679 with the table and 0.680 without it. A '
        'deliberately wrong pocket costs 0.013 Tanimoto at cohort scale. The structural signal is '
        'reaching the prose and not yet the structure, and that is the result, not a presentation '
        'problem.</p>'
        '</div><!--/sec-intent-control-->' % (MARK, arm_tbl, prop_tbl, ex_tbl, pocket_tbl))

    s = open(a.report).read()
    if MARK in s:
        if not a.replace:
            print('already present; pass --replace')
            return 0
        END = '<!--/sec-intent-control-->'
        k = s.find('<div ' + MARK)
        e = s.find(END, k)
        assert k > 0 and e > k, 'no end sentinel: refusing to guess where the block stops'
        e += len(END)
        s = s[:k] + s[e:]
        print('removed the existing block')
    # Directly BELOW the big table in section 3: these arms are read against those rows, and
    # the user asked for them there rather than as a separate section further down.
    h3 = s.find('<span class="sn">3</span>')
    h4 = s.find('<span class="sn">4</span>')
    assert h3 > 0 and h4 > h3, 'cannot locate section 3'
    cut = s.rfind('</tbody></table></div>', h3, h4) + len('</tbody></table></div>')
    s = s[:cut] + block + s[cut:]
    open(a.report, 'w').write(s)
    print('inserted the intent-control section (%d examples)' % len(ex))


if __name__ == '__main__':
    main()
