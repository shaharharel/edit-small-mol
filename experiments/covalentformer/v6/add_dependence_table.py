#!/usr/bin/env python3
"""Add the intent-to-molecule dependence table to section 3, below the main one.

    python add_dependence_table.py --dry-run
    python add_dependence_table.py

WHY THIS TABLE EXISTS. Section 3 asks what each arm PRODUCES. It cannot ask whether the
rationale DECIDES what gets produced, because every row is scored independently and recovery
is a pass/fail against one crystallised analogue -- a pair where two arms both miss the
analogue but propose completely different molecules scores 0 in both, and that is exactly the
case that carries the information.

The three M arms share their inputs and their pocket and differ in ONE thing: the rationale M
is handed. So joining them on `pair` and comparing the molecules measures the claim directly.

WHAT IT SHOWS, AND THE CLAIM IT RETIRES. A chemist's rationale moves the molecule
substantially closer to the real analogue (+0.180 median paired Tanimoto over R's own
sentence, +0.203 over a mismatched one, both p < 1e-26 on 262 paired pairs). R's own sentence
does NOT: +0.007 against a deliberately mismatched sentence, p = 0.21. So the architecture
works and the rationale generator does not.

An earlier reading of these same arms claimed "the rationale is not decorative" from the fact
that the molecule changes 98-99% of the time when the sentence changes. That statistic shows
only that M is SENSITIVE to the sentence, which a model reacting chaotically to any input
would also show. It is kept below as a sensitivity row, clearly separated from the
directional result, because it was used to support a conclusion it does not support.
"""
import argparse
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(os.path.dirname(HERE), 'covalentformer_report.html')

TABLE = (
    '<h3>3c&nbsp; Does the rationale decide the molecule?</h3>'
    '<div class="tw"><table class="nums"><thead><tr>'
    '<th>what M was given</th><th>pairs</th>'
    '<th>median Tc to the<br><span style="font-weight:400;opacity:.7">crystallised analogue'
    '</span></th>'
    '<th>vs R&rsquo;s own sentence<br><span style="font-weight:400;opacity:.7">paired &Delta;, '
    'Wilcoxon</span></th>'
    '<th>sentences inventing<br><span style="font-weight:400;opacity:.7">a residue &darr;</span>'
    '</th>'
    '<th>invented per<br><span style="font-weight:400;opacity:.7">sentence &darr;</span></th>'
    '</tr></thead><tbody>'
    '<tr style="background:var(--accent-bg)"><td><b>the chemists&rsquo; sentence</b> (oracle)</td>'
    '<td><span class="num">262</span></td><td><span class="num"><b>0.698</b></span></td>'
    '<td><span class="num"><b>+0.180</b></span><br>'
    '<span style="font-size:.8em;opacity:.7">p = 3&times;10<sup>&minus;27</sup></span></td>'
    '<td><span class="num"><b>0.0%</b></span></td><td><span class="num">0.000</span></td></tr>'
    '<tr><td>R&rsquo;s own sampled sentence (the R&rarr;M pipeline)</td>'
    '<td><span class="num">262</span></td><td><span class="num">0.518</span></td>'
    '<td><span class="num" style="opacity:.45">&mdash;</span></td>'
    '<td><span class="num">27.1%</span></td><td><span class="num">0.294</span></td></tr>'
    '<tr><td>a sentence written for a <b>different pair</b> (mismatch)</td>'
    '<td><span class="num">262</span></td><td><span class="num">0.503</span></td>'
    '<td><span class="num">&minus;0.007</span><br>'
    '<span style="font-size:.8em;opacity:.7"><b>p = 0.21, not significant</b></span></td>'
    '<td><span class="num">55.7%</span></td><td><span class="num">1.145</span></td></tr>'
    '</tbody></table></div>'
    '<div class="tw"><table class="nums"><thead><tr>'
    '<th colspan="5">sensitivity: how far the cohort moves when only the sentence changes</th>'
    '</tr><tr><th>arm A</th><th>arm B</th><th>pairs</th><th>identical molecule</th>'
    '<th>median Tc between the two arms</th></tr></thead><tbody>'
    '<tr><td>mismatch</td><td>R&rarr;M pipeline</td><td><span class="num">262</span></td>'
    '<td><span class="num">0.8%</span></td><td><span class="num">0.482</span></td></tr>'
    '<tr><td>mismatch</td><td>oracle</td><td><span class="num">262</span></td>'
    '<td><span class="num">1.9%</span></td><td><span class="num">0.494</span></td></tr>'
    '<tr><td>oracle</td><td>R&rarr;M pipeline</td><td><span class="num">262</span></td>'
    '<td><span class="num">1.5%</span></td><td><span class="num">0.520</span></td></tr>'
    '</tbody></table></div>'
    '<div class="note"><b>Read the top table, not the bottom one.</b> '
    'The top table is the claim: handing M the chemists&rsquo; sentence instead of R&rsquo;s '
    'moves the proposed molecule <b>+0.180 median paired Tanimoto</b> closer to the analogue '
    'that was actually crystallised (p&nbsp;=&nbsp;3&times;10<sup>&minus;27</sup>, 262 paired '
    'pairs, Wilcoxon). So the pocket CAN decide what gets built, which is what the R/M split '
    'was for. '
    '<b>And R&rsquo;s sentence does not do it.</b> Against a rationale deliberately written '
    'for a different pair, R&rsquo;s own sentence buys <b>+0.007, p&nbsp;=&nbsp;0.21</b> &mdash; '
    'statistically indistinguishable. Alongside that, 27.1% of R&rsquo;s sentences name a '
    'residue that is not a row of its own contact table, against 0.0% for the chemists. '
    '<b>Why the bottom table must not be read as the result.</b> It shows that changing the '
    'sentence changes the molecule 98&ndash;99% of the time. That is SENSITIVITY, not useful '
    'conditioning: a model reacting chaotically to any sentence would score the same. An '
    'earlier draft of this section used those numbers to argue the rationale is '
    '&ldquo;not decorative&rdquo;, which they do not establish; the paired test above does, '
    'and it does so only for the chemists&rsquo; sentence. '
    '<b>What this specifies for GRPO.</b> R already names a residue in 100% of sentences and '
    'scores 0.869 groundedness by set membership, so neither is a usable training signal. The '
    'axes with headroom are the ones measured here and in 3b: its cited residue set matches '
    'the chemists&rsquo; exactly <b>5.4%</b> of the time at a mean Jaccard of <b>0.275</b>, '
    'and it invents a residue in <b>27.1%</b> of sentences. The invented rate is computable '
    'from the prompt alone and is therefore label-free; the set-match is not, so a reward '
    'using it would have to run on labelled pairs rather than on any pocket+ligand prompt. '
    'Scored on 262 val pairs, k=8, temperature 0.9; '
    '<code>val_is_model_selection_not_held_out</code> applies here as everywhere.</div>'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    s = open(REPORT).read()
    if '3c&nbsp; Does the rationale decide' in s:
        print('already present; nothing to do')
        return
    # place it after table 3b if that exists, else at the end of section 3
    anchor = s.find('3b&nbsp; The R arm')
    if anchor < 0:
        raise SystemExit('table 3b not found -- run split_r_into_own_table.py first')
    end = s.index('<span class="sn">4</span>')
    seg = s[anchor:end]
    close = seg.rindex('</div>') + len('</div>')
    out = s[:anchor + close] + TABLE + s[anchor + close:]
    # the numbers quoted in prose must match the tables
    for n in ('0.698', '0.518', '0.503', '+0.180', '0.21', '27.1%', '55.7%', '5.4%', '0.275'):
        if n not in TABLE:
            raise SystemExit(f'{n} missing from the table block')
    print(f'inserting table 3c ({len(TABLE):,} chars) after table 3b')
    if a.dry_run:
        return
    shutil.copy(REPORT, REPORT + '.bak_dep')
    open(REPORT, 'w').write(out)
    print(f'wrote {REPORT} (backup .bak_dep)')


if __name__ == '__main__':
    main()
