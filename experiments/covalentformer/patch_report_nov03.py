#!/usr/bin/env python3
"""Two report edits, both idempotent, both re-runnable.

    python patch_report_nov03.py --dry-run
    python patch_report_nov03.py

EDIT 1 -- SECTION 1 KEEPS ONE 3D VIEWER. The motivating panel shipped two 3Dmol viewers side by
side, "The hit" and "Proposed lead", and the page was slow to load. The cost is not the markup, it
is that EACH viewer computes a solvent-accessible surface; mk_report.py's own comment says so
("SAS is the expensive call here. Recomputing it for BOTH viewers on every dropdown change made the
page feel hung"). Removing the lead pane halves the SAS work and drops a WebGL context. The lead's
2D depiction goes with it, as asked.

THE JS IS PATCHED, NOT DELETED. `init()` opened with `if(!a || !b) return;` -- with the lead pane
gone that guard would abort before creating the HIT viewer too, so the page would render no 3D at
all. Every lead-side DOM touch is made null-safe instead, which keeps the diff small and keeps the
file working if the pane is ever restored.

EDIT 2 -- SECTION 7 BECOMES THE FULL ZAP70 COHORT. It showed 8 hand-picked rows. It now shows
every generated analogue the labellers found interesting, with the model's own sentence and both
verdicts, because the interesting claim about this cohort is a DISSOCIATION that a sample cannot
show: the labellers approve the molecules and reject the explanations.

THREE THINGS THE REQUEST ASSUMED THAT THE DATA DOES NOT SUPPORT, ALL RESOLVED HERE:
  * "292 generated molecules" is 292 LABELS, not molecules. 153 items x 2 labellers = 306 labels,
    292 of them marked interesting. At the item level it is 144 interesting to BOTH labellers and
    148 to either. This table uses the 144.
  * "only with the same warhead as mol1" removes nothing. All 153 generations retain the acrylamide
    IN THE LARGEST FRAGMENT -- checked on the largest fragment, never an anywhere-SMARTS, which is
    the retention trap this project has already hit once -- and none is multi-fragment.
  * every ZAP70 item is already cohort `zap70_mol1`, so the section was mol1-only to begin with.
"""
import argparse
import collections
import html
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, 'covalentformer_report.html')
V6 = os.path.join(HERE, 'v6')
MOL1 = 'C=CC(=O)N1Cc2cccc(C(=O)Nc3cn(C(C)C)cn3)c2C1'

JS_FIXES = [
    ("  if(!a || !b) return;",
     "  if(!a) return;                      // lead pane removed: b may be absent"),
    ("    a.innerHTML = b.innerHTML = '<div class=\"mot-err\">The 3D viewers need the 3Dmol CDN. ",
     "    a.innerHTML = '<div class=\"mot-err\">The 3D viewers need the 3Dmol CDN. "),
    ("  VL = $3Dmol.createViewer(b, {backgroundColor:'white'});",
     "  VL = b ? $3Dmol.createViewer(b, {backgroundColor:'white'}) : null;"),
    ("  document.getElementById('lead-svg').innerHTML = L.svg;",
     "  const ls = document.getElementById('lead-svg'); if(ls) ls.innerHTML = L.svg;"),
    ("  document.getElementById('mv-core').textContent =",
     "  const mc = document.getElementById('mv-core'); if(mc) mc.textContent ="),
    ("  VL.zoomTo({chain:'A', resi:COVR}); VL.zoom(0.42); VL.render();",
     "  if(VL){ VL.zoomTo({chain:'A', resi:COVR}); VL.zoom(0.42); VL.render(); }"),
]


def cut_lead_pane(s):
    """Remove the Proposed-lead pane (2D + 3D), the match-camera button and the lead-only counter."""
    n = 0
    i = s.find('Proposed lead')
    if i != -1:
        a = s.rfind('<div class="pane">', 0, i)
        j = s.find('<div class="vw" id="v-lead"></div>', i)
        k = s.find('</div>', j + len('<div class="vw" id="v-lead"></div>'))
        if a != -1 and j != -1 and k != -1:
            s = s[:a].rstrip() + '\n  ' + s[k + len('</div>'):].lstrip()
            n += 1
    for frag in ('<button id="mv-match">match camera &rarr;</button>\n    ',
                 '<span class="mot-now" id="mv-core"></span>\n    ',
                 '<span class="mot-now" id="mv-core"></span>'):
        if frag in s:
            s = s.replace(frag, '', 1)
            n += 1
    # the legend entry for modelled atoms describes the removed pane only
    s = s.replace('<span><i class="sw" style="background:#f58c2e"></i>atoms the edit adds '
                  '&mdash; modelled</span>\n    ', '', 1)
    for old, new in JS_FIXES:
        if old in s:
            s = s.replace(old, new, 1)
            n += 1
    # single pane should not sit in a two-column grid
    s = s.replace('<div class="duo">', '<div class="duo duo-1">', 1)
    if '.duo-1{grid-template-columns:1fr !important;max-width:560px}' not in s:
        s = s.replace('</style>', '.duo-1{grid-template-columns:1fr !important;max-width:560px}\n'
                      'svg .bk,svg .br,svg .bb,svg .bg,svg .by,svg .bo,svg .bp{fill:none;'
                      'stroke-width:1.1px;stroke-linecap:butt;stroke-linejoin:miter}\n'
                      'svg .bk{stroke:#000}svg .br{stroke:#f00}svg .bb{stroke:#00f}\n'
                      'svg .bg{stroke:#0c0}svg .by{stroke:#cc0}svg .bo{stroke:#ff7f00}\n'
                      'svg .bp{stroke:#7f007f}\n</style>', 1)
    return s, n


# --------------------------------------------------------------------------- section 7

def load_zap70():
    sys.path.insert(0, V6)
    import error_analysis_cohort_judgement as E
    items = json.load(open(E.KEY))['items']
    lab = E.load_labels(E.TASK)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    acryl = Chem.MolFromSmarts('[CX3]=[CX3][CX3](=O)[NX3]')

    def keeps_warhead(smi):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return False
        frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
        return max(frags, key=lambda f: f.GetNumHeavyAtoms()).HasSubstructMatch(acryl)

    cats = lambda nt: [nm for nm, rx in E.CATEGORIES if rx.search(nt or '')]
    rows, n_items, n_lost = [], 0, 0
    for i, r in items.items():
        if r.get('target') != 'P43403':
            continue
        n_items += 1
        L = {rv: lab[rv][i] for rv in lab if i in lab[rv]}
        if not keeps_warhead(r['smiles']):
            n_lost += 1
            continue
        if not (L and all(x['interesting_analogue'] for x in L.values())):
            continue
        rows.append(dict(item=i, smiles=r['smiles'], sentence=r['sentence'],
                         reward=r.get('reward'), flags=r.get('sentence_flags') or [],
                         decode=r.get('decode'),
                         verdict={rv: x['would_make_it'] for rv, x in L.items()},
                         sound={rv: x['explanation_is_sound'] for rv, x in L.items()},
                         notes={rv: (x.get('note') or '') for rv, x in L.items()},
                         faults=sorted({c for x in L.values() for c in cats(x.get('note', ''))})))
    return rows, n_items, n_lost


ALIGN_STATS = collections.Counter()


def align_to_reference(m, ref):
    """Put every analogue in mol1's orientation, with the WARHEAD as the guaranteed anchor.

    The old call was GenerateDepictionMatching2DStructure(m, ref, acceptFailure=True), which needs
    mol1 to be a full substructure of the analogue. Only 25 of the 144 are; for the rest the match
    failed and `acceptFailure` quietly fell back to a free layout, which is why the analogue beside
    the origin could appear flipped and rotated.

    Cascade, widest anchor first, and every step keeps the acrylamide on the same axis:
      1. the whole of mol1, when the analogue really does contain it (25/144);
      2. the pairwise MCS with mol1 -- median 21 of mol1's 24 heavy atoms -- but ONLY if that MCS
         actually contains the warhead, so the anchor can never drift off it;
      3. the acrylamide itself, which matches 144/144, so there is always an anchor.
    A global MCS over all 145 is NOT usable: it collapses to a bare benzene ring, 6 atoms.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdFMCS
    acryl = Chem.MolFromSmarts('C=CC(=O)N')
    try:
        AllChem.GenerateDepictionMatching2DStructure(m, ref, acceptFailure=False)
        ALIGN_STATS['whole mol1'] += 1
        return
    except Exception:
        pass
    try:
        r = rdFMCS.FindMCS([ref, m], timeout=5, ringMatchesRingOnly=True, completeRingsOnly=True)
        if not r.canceled and r.numAtoms >= 5:
            q = Chem.MolFromSmarts(r.smartsString)
            hit, war = m.GetSubstructMatch(q), m.GetSubstructMatch(acryl)
            if q is not None and hit and war and set(hit) & set(war):
                AllChem.GenerateDepictionMatching2DStructure(m, ref, refPatt=q, acceptFailure=False)
                ALIGN_STATS['MCS %d atoms' % r.numAtoms] += 1
                return
    except Exception:
        pass
    try:
        AllChem.GenerateDepictionMatching2DStructure(m, ref, refPatt=acryl, acceptFailure=False)
        ALIGN_STATS['warhead only'] += 1
        return
    except Exception:
        ALIGN_STATS['UNALIGNED'] += 1


def svg_of(smi, ref=None, classes=True):
    from rdkit import Chem
    from rdkit.Chem import Draw, AllChem
    from rdkit.Chem.Draw import rdMolDraw2D
    m = Chem.MolFromSmiles(smi)
    AllChem.Compute2DCoords(m)
    if ref is not None:
        align_to_reference(m, ref)
    d = rdMolDraw2D.MolDraw2DSVG(165, 125)
    d.drawOptions().clearBackground = False
    d.drawOptions().bondLineWidth = 1.1
    rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    return minify_svg(d.GetDrawingText(), classes=classes)


def minify_svg(t, classes=True):
    """144 depictions at RDKit's default verbosity added 2.3 MB to a report already called slow.

    The bulk is not geometry, it is that every <path> repeats the same 120-character inline style.
    Those are hoisted to two classes defined once in the report stylesheet (`.bk` black bond,
    `.bw` wide), coordinates are rounded to one decimal -- 0.1 px on a 165 px canvas, invisible --
    and the XML preamble, the unused namespaces and RDKit's header comment go. Roughly 4x smaller
    with no visible change. Anything with a non-black stroke keeps its own style attribute.
    """
    t = re.sub(r"<\?xml.*?\?>\s*", '', t, flags=re.S)
    t = re.sub(r"<!--\s*END OF HEADER\s*-->\s*", '', t)
    t = re.sub(r"\s*xmlns:(rdkit|xlink)='[^']*'", '', t)
    t = re.sub(r"\s*xml:space='preserve'", '', t)
    t = re.sub(r"(-?\d+\.\d{2,})", lambda m: ('%.1f' % float(m.group(1))).rstrip('0').rstrip('.'), t)
    # RDKit tags every path with `class='bond-7 atom-3 atom-4'`; nothing here reads those, and they
    # cost ~30 chars x ~90 paths per molecule. They must go BEFORE a class is added, or the element
    # ends up with two class attributes and the browser silently honours only the first -- which
    # renders the bonds with no stroke at all.
    t = re.sub(r"\s*class='(?:bond|atom)-[^']*'", '', t)
    # `classes=False` KEEPS RDKit's inline stroke styles. Required for anything that ends up inside
    # an SVG <symbol>: the document's `svg .bk{stroke:#000}` rules do not reach a <use> shadow
    # clone, so class-styled bond paths resolve to no stroke and a default fill -- and a two-point
    # path with a fill and no stroke has zero area, so the molecule renders as atom labels and
    # nothing else. That shipped once; the labels were visible and every bond was gone.
    if classes:
        COLOURS = {'#000000': 'bk', '#FF0000': 'br', '#0000FF': 'bb', '#00CC00': 'bg',
                   '#CCCC00': 'by', '#FF7F00': 'bo', '#7F007F': 'bp'}
        def one(m):
            cls = COLOURS.get(m.group(1).upper())
            return ("class='%s'" % cls) if cls else m.group(0)
        t = re.sub(r"style='fill:none;fill-rule:evenodd;stroke:(#[0-9A-Fa-f]{6});stroke-width:[\d.]+px;"
                   r"stroke-linecap:butt;stroke-linejoin:miter;stroke-opacity:1'", one, t)
    t = re.sub(r"\s+", ' ', t)
    return t.strip()


def build_section7(rows, n_items, n_lost):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    ref = Chem.MolFromSmiles(MOL1)
    AllChem.Compute2DCoords(ref)
    both = sum(1 for r in rows if all(r['verdict'].values()))
    either = sum(1 for r in rows if any(r['verdict'].values()))
    snd = sum(1 for r in rows if any(r['sound'].values()))
    order = sorted(rows, key=lambda r: (-sum(r['verdict'].values()),
                                        -sum(r['sound'].values()), r['item']))
    fc = collections.Counter(f for r in rows for f in r['faults'])

    # THREE COLUMNS, NO PROSE. The table carries the origin depiction, the analogue depiction and
    # the model's sentence verbatim -- nothing else. The verdict/sound columns and the grey meta
    # line were removed deliberately: the labeller verdicts live in section 4 and in the scored
    # JSON, and repeating them here made the row about the labellers rather than the molecule.
    # `data-item` and `data-smiles` are carried on the analogue cell so the planned click-to-pose
    # card is a lookup into the Boltz cofold batch keyed by the same ids
    # (experiments/boltz_inputs/sec7_zap70_144).
    # The origin is the same molecule in all 144 rows. Inlining its depiction per row cost 750 KB
    # on a report already complained about for load time, so it ships ONCE as an SVG <symbol> and
    # each row carries a 60-byte <use>. Browsers render a <use> of an off-screen symbol identically.
    osvg = svg_of(MOL1, ref, classes=False)
    vb = re.search(r"viewBox='([^']*)'", osvg)
    inner = re.sub(r'^<svg[^>]*>', '', osvg)
    inner = re.sub(r'</svg>\s*$', '', inner)
    sym = ("<svg width='0' height='0' style='position:absolute' aria-hidden='true'><symbol "
           "id='sec7-origin'%s>%s</symbol></svg>"
           % ((" viewBox='%s'" % vb.group(1)) if vb else '', inner))
    # The wrapper MUST carry the viewBox, not just width/height. `.lbl-t td.mol svg` sets
    # max-width:300px;height:auto, and an <svg> with no viewBox has no aspect ratio to scale by:
    # the box widens to 300px while the content stays 165x125 pinned to the top-left, so the origin
    # rendered at ~55% of the analogue beside it in every row.
    use = ("<svg width='165px' height='125px' viewBox='0 0 165 125'>"
           "<use href='#sec7-origin'/></svg>")

    out = ['<h2><span class="sn">7</span>Generation sample, ZAP70, mol1</h2>', '', sym]
    out.append('<div class="tw"><table class="lbl-t"><thead><tr>'
               '<th>origin</th><th>analogue</th>'
               '<th>the model&rsquo;s own sentence</th></tr></thead><tbody>')
    for n, r in enumerate(order, 1):
        out.append(
            '<tr><td class="mol">%s</td>'
            '<td class="mol" data-item="%s" data-smiles="%s">%s</td>'
            '<td><div class="lbl-rsn">%s</div></td></tr>'
            % (use, html.escape(str(r['item'])), html.escape(r['smiles']),
               svg_of(r['smiles'], ref), html.escape(r['sentence'])))
    out.append('</tbody></table></div>')
    tot = sum(ALIGN_STATS.values())
    print('[sec7] analogue alignment anchor: %s'
          % ', '.join('%s=%d' % kv for kv in ALIGN_STATS.most_common()))
    print('[sec7] unaligned: %d/%d' % (ALIGN_STATS.get('UNALIGNED', 0), tot))
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--only', choices=['3d', 'sec7'], default=None)
    a = ap.parse_args()
    s0 = open(REPORT).read()
    s = s0

    if a.only in (None, '3d'):
        s, n = cut_lead_pane(s)
        print('[3d] %d edits applied (0 = already patched)' % n)
        print('[3d] v-lead present after patch: %s | v-hit present: %s'
              % ('id="v-lead"' in s, 'id="v-hit"' in s))

    if a.only in (None, 'sec7'):
        rows, n_items, n_lost = load_zap70()
        print('[sec7] %d ZAP70 items, %d lost the warhead, %d interesting to BOTH labellers'
              % (n_items, n_lost, len(rows)))
        new = build_section7(rows, n_items, n_lost)
        i = s.find('<h2><span class="sn">7</span>')
        if i == -1:
            print('[sec7] ABORT: section 7 heading not found')
            return 1
        j = s.find('<h2><span class="sn">8</span>', i)
        tail = ''
        if j == -1:                       # section 7 runs to the end of the document
            for close in ('</div>\n</body>', '</body>'):
                k = s.rfind(close)
                if k != -1:
                    j, tail = k, s[k:]
                    break
        else:
            tail = s[j:]
        print('[sec7] replacing %d chars of old section 7 with %d chars'
              % (len(s[i:j]), len(new)))
        s = s[:i] + new + tail

    if s == s0:
        print('nothing to do')
        return 0
    print('report %d -> %d chars' % (len(s0), len(s)))
    if a.dry_run:
        print('DRY RUN, not written')
        return 0
    shutil.copy2(REPORT, REPORT + '.bak_nov03')
    open(REPORT, 'w').write(s)
    print('wrote %s (backup at %s.bak_nov03)' % (REPORT, REPORT))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
