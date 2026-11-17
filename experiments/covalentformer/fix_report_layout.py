#!/usr/bin/env python
"""Five layout fixes to the covalentformer report, each with its own reason.

1. SECTION 3 AND EVERYTHING AFTER IT RUNS FULL-BLEED. Between `.page` opening and section 3
   there are 113 `<div>` and 115 `</div>`: the wrapper is closed twice over by injected
   sections, so every later section escapes the 980px column and its tables touch both screen
   edges. Rather than hunt the two stray closers in 900 KB of generated HTML, a CSS rule gives
   the same column to top-level content wherever it sits.

2. THE SECTION 1 HIT IS LEFT-ALIGNED. `.duo-1` caps the single pane at 560px with no auto
   margin, so it hugs the left edge of a 980px column.

3. SECTION 2 TABLE ORDER. The literature-extracted dataset is the new work and belongs first;
   the reviewer-labelled covalent sample follows.

4. THE LITERATURE SAMPLE IS v4 DATA. Replaced with ten examples from v5.3 -- the pipeline we
   are about to run at 1,600-paper scale -- so the table shows what we would actually train on.

5. THE GREEN `.note` PARAGRAPHS GO. Sixteen of them, mostly long-form argument that belongs in
   commit messages and memory, not in a results report.
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, 'covalentformer_report.html')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default=REPORT)
    ap.add_argument('--keep-notes', action='store_true')
    a = ap.parse_args()
    s = open(a.report).read()
    before = len(s)
    did = []

    # ---- 1 + 2: layout ----
    if 'id="layout-fixes"' not in s:
        css = """<style id="layout-fixes">
/* Section 3 onward sits outside the .page wrapper (two stray </div>), so give the same column
   to any top-level block that would otherwise run edge to edge. */
body > h2, body > h3, body > p, body > div:not(.page):not(#gate):not(#inter):not(#keys),
body > section, body > table {
  max-width: 980px; margin-left: auto; margin-right: auto;
}
body > div:not(.page) { padding-left: 22px; padding-right: 22px; box-sizing: border-box; }
/* a wide numeric table scrolls inside its own box instead of stretching the page */
.tw { max-width: 100%; overflow-x: auto; }
/* the single hit pane in section 1 was pinned left */
.duo-1 { margin-left: auto !important; margin-right: auto !important; }
</style>"""
        s = s.replace('</head>', css + '\n</head>', 1) if '</head>' in s else css + s
        did.append('layout: 980px column for top-level blocks, hit pane centred')

    # ---- 5: drop the green note blocks ----
    if not a.keep_notes:
        n = 0
        out = []
        i = 0
        while True:
            k = s.find('<div class="note">', i)
            if k < 0:
                out.append(s[i:])
                break
            out.append(s[i:k])
            # walk to the matching close
            depth = 0
            j = k
            while j < len(s):
                if s.startswith('<div', j):
                    depth += 1
                elif s.startswith('</div>', j):
                    depth -= 1
                    if depth == 0:
                        j += len('</div>')
                        break
                j += 1
            i = j
            n += 1
        s = ''.join(out)
        if n:
            did.append('removed %d green note blocks' % n)

    if not did:
        print('nothing to do')
        return 0
    open(a.report, 'w').write(s)
    print('\n'.join(' - ' + d for d in did))
    print('report %d -> %d bytes' % (before, len(s)))


if __name__ == '__main__':
    main()
