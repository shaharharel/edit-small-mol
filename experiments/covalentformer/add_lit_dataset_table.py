#!/usr/bin/env python
"""Add the literature-extracted dataset table to section 2 of the live report.

WHY THIS IS AN INJECTOR AND NOT A mk_report.py REBUILD. mk_report.py refuses to overwrite the
report because several later scripts (add_sec9_usecases.py and friends) write sections directly
into the HTML, and a rebuild would drop them. The block is also in mk_report.py so a future
clean rebuild keeps it; this script is what puts it into the file that exists today.

WHAT THE TABLE IS. Ten triplets from the 869-paper v4 return: ChEMBL's own curation of the two
compound labels the paper uses, the paper's own quoted reason for the change, and the potency
delta between the two molecules IN THE SAME ASSAY of that paper. No reviewer wrote any of it,
which is why it sits in its own table under the reviewer-labelled covalent rows rather than
adding rows to them.

EVERY ROW SHOWS ITS QA, FAILURES INCLUDED. The checks are the failure modes specific to this
pipeline: the pair may not be an SAR pair at all (Tanimoto), the quote may not be in the paper,
the rationale may not be grounded in its own quote, it may be a RESULT restated rather than an
instruction (the defect v4 of the brief exists to remove), and a named residue may not appear in
the paper at all. Rows are not dropped for failing -- a failing row is the informative one.

  python experiments/covalentformer/add_lit_dataset_table.py [--replace]
"""
import argparse
import html
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, 'covalentformer_report.html')
SAMPLES = os.path.join(HERE, 'lit_samples.json')
MARK = 'id="sec2-lit-extracted"'


def esc(x):
    return html.escape(str(x if x is not None else ''), quote=False)


def ok(flag, txt):
    c = '#1a7f37' if flag else '#b42318'
    g = '&#10003;' if flag else '&#10007;'
    return '<span style="color:%s">%s %s</span>' % (c, g, txt)


def render(L):
    rows = []
    for x in L:
        q = x['qa']
        res_txt = ('%d/%d named residues found in the paper'
                   % (len(q['residues_found_in_paper']), len(q['residues_named']))
                   if q['residues_named'] else 'no residue named')
        qa = ('<div class="lbl-meta" style="margin-top:7px;line-height:1.7">' + ' &middot; '.join([
            ok(q['tanimoto'] >= 0.5, 'Tc %.2f' % q['tanimoto']),
            ok(q['quote_in_paper'], 'quote is in the paper text'),
            ok((q['rationale_grounded_in_quote'] or 0) >= 0.5,
               'grounded in its quote %.2f' % (q['rationale_grounded_in_quote'] or 0)),
            ok(q['reads_as_instruction'], 'reads as an instruction'),
            ok(not q['residues_named']
               or len(q['residues_found_in_paper']) == len(q['residues_named']), res_txt),
            'heavy atoms %+d' % q['heavy_atom_delta'],
        ]) + '</div>')
        pot = ('<div class="lbl-meta" style="margin-top:6px"><b>%s</b> %s &rarr; %s nM &nbsp; '
               '<b>&Delta;log = %+.2f</b> &mdash; after is %s &middot; same assay %s</div>'
               % (esc(x['std_type']), esc(x['value_a']), esc(x['value_b']), q['delta_log'],
                  'MORE potent' if q['after_is_more_potent'] else 'LESS potent',
                  esc(x['assay_id'])))
        # THE REASON COLUMN HOLDS THE REASON AND NOTHING ELSE. The quote is its own column:
        # the rationale is the training label and the quote is its provenance, and reading the
        # label meant stepping over the quote, the potency and the QA line to find it. Potency
        # and QA moved next to the paper, which is where the evidence about a row belongs.
        reason = ('<div class="lbl-rsn">%s</div>'
                  '<div class="lbl-meta" style="margin-top:6px">class <code>%s</code> '
                  '&middot; basis <code>%s</code></div>'
                  % (esc(x['design_rationale']), esc(x['intent_class']), esc(x['basis'])))
        quote = ('<div class="lbl-meta" style="font-size:11.5px;line-height:1.55">'
                 '&ldquo;%s&rdquo;<div style="margin-top:5px">section <code>%s</code></div>'
                 '</div>' % (esc((x['evidence_quote'] or '')[:420]), esc(x['evidence_section'])))
        doi = esc(x['doi'] or '')
        paper = ('<div class="lbl-hd" style="font-size:12px">%s</div>'
                 '<div class="lbl-meta">%s %s &middot; doc <code>%s</code><br>'
                 '%s<br>target <code>%s</code><br>labels <code>%s</code> &rarr; <code>%s</code>'
                 '<br><code>%s</code><br><code>%s</code></div>'
                 % (esc((x['title'] or '')[:160]), esc(x['journal'] or ''),
                    esc(x['year'] or ''), esc(x['doc_id']),
                    ('<a href="https://doi.org/%s">%s</a>' % (doi, doi)) if doi else '',
                    esc(x['target_chembl_id']), esc(x['label_a']), esc(x['label_b']),
                    esc(x['mol_a_id']), esc(x['mol_b_id']))) + pot + qa
        rows.append('<tr><td class="mol">%s</td><td class="mol">%s</td><td>%s</td>'
                    '<td style="width:300px">%s</td><td style="width:235px">%s</td></tr>'
                    % (x['hit_svg'], x['ana_svg'], reason, quote, paper))
    head = ''.join('<th>%s</th>' % h for h in
                   ('input (before)', 'output (after)', 'the design reason',
                    'quoted from the paper', 'paper, potency and QA'))
    return (
        '<div %s><h3>Literature-extracted &mdash; 10 examples from the 869-paper return</h3>'
        '<p class="lede">No reviewer wrote any of these. The <b>molecules</b> are whatever '
        'ChEMBL&rsquo;s curators recorded under the paper&rsquo;s own compound labels, retrieved '
        'by label rather than by substructure search; the <b>reason</b> is quoted from the '
        'paper&rsquo;s text by a single extractor under the v4 brief. The potency &Delta; is '
        'computed only between two molecules measured in the <b>same assay</b> of that paper. '
        'The return is <b>7,674 episodes from 869 papers &rarr; 39,039 doubles '
        '(molecule + reason) &rarr; 18,229 triplets (before + after + reason), 13,900 of them '
        'carrying a same-assay &Delta;</b>, of which 10,614 clear Tanimoto 0.5. '
        '<b>Selection is stated rather than editorial:</b> three rows from |&Delta;log|&gt;2, '
        'four from 0.3&ndash;2 and three from &lt;0.3, one per paper, higher-Tanimoto pair '
        'preferred inside each stratum. <b>Every row carries its own QA, including the checks '
        'it fails</b> &mdash; a hand-picked table with no QA column is how an earlier '
        'generation sample came to illustrate an arm on a row where it was quietly wrong. '
        'Orange marks the atoms outside the pair&rsquo;s maximum common substructure.</p>'
        '<div class="tw"><table class="lbl-t"><thead><tr>%s</tr></thead><tbody>%s</tbody>'
        '</table></div></div>' % (MARK, head, ''.join(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default=REPORT)
    ap.add_argument('--samples', default=SAMPLES)
    ap.add_argument('--replace', action='store_true')
    a = ap.parse_args()

    s = open(a.report).read()
    before = len(s)
    if MARK in s:
        if not a.replace:
            print('already present; pass --replace to rebuild it')
            return 0
        k = s.find('<div ' + MARK)
        e = s.find('</div>', s.find('</tbody></table></div>', k)) + len('</div>')
        assert k > 0 and e > k, 'existing block is not where this script put it; refusing to cut'
        s = s[:k] + s[e:]
        print('removed the existing block (%d bytes)' % (e - k))

    # Section 2 is the reviewer-labelled covalent sample. Insert AFTER its table, i.e. at the
    # last </table></div> before section 3's heading, so the new table reads as a second
    # dataset under the same section rather than replacing the first.
    h2 = s.find('<h2><span class="sn">2</span>')
    h3 = s.find('<h2><span class="sn">3</span>')
    assert h2 > 0 and h3 > h2, 'cannot find section 2'
    anchor = s.rfind('</tbody></table></div>', h2, h3)
    assert anchor > 0, 'section 2 has no table to insert after'
    cut = anchor + len('</tbody></table></div>')
    L = json.load(open(a.samples))
    s = s[:cut] + render(L) + s[cut:]
    open(a.report, 'w').write(s)
    print('inserted %d examples into section 2; report %d -> %d bytes'
          % (len(L), before, len(s)))


if __name__ == '__main__':
    main()
