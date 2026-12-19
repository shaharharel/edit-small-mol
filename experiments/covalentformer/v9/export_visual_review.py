#!/usr/bin/env python3
"""50 depicted examples for independent human review, with NO validation verdicts.

Verdicts are deliberately withheld so a reviewer forms a judgement before seeing ours. The
stratum label IS printed, because a reviewer needs to know a "failed design" was sampled as one.

Highlighting: the modified atoms are found by maximum common substructure between parent and
product; whatever is NOT in the MCS is highlighted on each side. Where the MCS is degenerate or
times out, nothing is highlighted and the caption says so, rather than highlighting something
misleading.
"""
import argparse, json, csv, os, random, sys, collections
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdFMCS, AllChem
from rdkit.Chem.Draw import rdMolDraw2D
RDLogger.DisableLog('rdApp.*')
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak)
from reportlab.lib import colors


def mcs_highlight(pa, pb, timeout=5):
    try:
        res = rdFMCS.FindMCS([pa, pb], timeout=timeout, completeRingsOnly=False,
                             ringMatchesRingOnly=True,
                             atomCompare=rdFMCS.AtomCompare.CompareElements,
                             bondCompare=rdFMCS.BondCompare.CompareAny)
        if res.canceled or not res.smartsString:
            return None, None, 'MCS timed out; no highlight'
        q = Chem.MolFromSmarts(res.smartsString)
        if q is None: return None, None, 'MCS unparseable; no highlight'
        ma, mb = pa.GetSubstructMatch(q), pb.GetSubstructMatch(q)
        if not ma or not mb: return None, None, 'MCS did not map; no highlight'
        ha = [i for i in range(pa.GetNumAtoms()) if i not in set(ma)]
        hb = [i for i in range(pb.GetNumAtoms()) if i not in set(mb)]
        return ha, hb, ('%d common atoms' % len(ma))
    except Exception as ex:
        return None, None, 'MCS failed (%s); no highlight' % type(ex).__name__


def draw(mol, highlight, path, w=430, h=330, color=(0.95, 0.42, 0.24)):
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions(); o.addStereoAnnotation = True
    try: AllChem.Compute2DCoords(mol)
    except Exception: pass
    hl = {i: [color] for i in (highlight or [])}
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, highlightAtoms=list(highlight or []),
        highlightAtomColors={i: color for i in (highlight or [])})
    d.FinishDrawing()
    open(path, 'wb').write(d.GetDrawingText())
    return path


def pick(rows, seed):
    """Five strata, distinct examples, documented seed. A stratum that cannot be filled is
    reported short rather than topped up from another stratum."""
    rng = random.Random(seed)
    used, out = set(), []
    has_mol = [r for r in rows if r['parent_smiles'] and r['product_smiles']]

    def take(cand, n, label):
        cand = [r for r in cand if r['pair_uid'] not in used]
        rng.shuffle(cand)
        sel = cand[:n]
        for r in sel:
            used.add(r['pair_uid']); out.append((label, r))
        if len(sel) < n:
            print('  stratum %-28s SHORT: %d of %d available' % (label, len(sel), n),
                  file=sys.stderr)
        return sel

    reasoning = [r for r in has_mol if r['objective_text'] or r['hypothesis_text']
                 or r['strategy_text']]
    take(reasoning, 20, 'random reasoning-bearing')
    gold = [r for r in reasoning
            if r['enumeration_class'] == 'explicitly_discussed'
            and (r['change_quote'] or '').strip()
            and r['n_outcomes'] not in ('', '0')
            and str(r['episode_ambiguous']).lower() not in ('true',)]
    take(gold, 10, 'high-confidence gold')
    mech = [r for r in has_mol if (r['mechanism_quote'] or '').strip()
            and (r['hypothesis_text'] or '').strip()]
    take(mech, 10, 'mechanistic hypothesis')
    failed = [r for r in has_mol
              if 'false' in str(r['objective_met']).lower()
              or (r['synthesis_status'] or '') == 'proposed']
    take(failed, 5, 'failed design attempt')
    quest = [r for r in has_mol
             if str(r['pair_ambiguous']).lower() == 'true'
             or str(r['episode_ambiguous']).lower() == 'true'
             or str(r['value_suspect']).lower() == 'true'
             or str(r['before_inferred']).lower() == 'true']
    take(quest, 5, 'questionable / contradictory')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs-csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=424242)
    ap.add_argument('--imgdir', default=None)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.pairs_csv)))
    print('  read %d pairs' % len(rows))
    sel = pick(rows, a.seed)
    print('  selected %d examples over %d strata' % (len(sel),
          len({s for s, _ in sel})))
    imgdir = a.imgdir or os.path.join(os.path.dirname(a.out), '_imgs')
    os.makedirs(imgdir, exist_ok=True)

    ss = getSampleStyleSheet()
    H = ParagraphStyle('H', parent=ss['Heading2'], fontSize=12, spaceAfter=2,
                       textColor=colors.HexColor('#1a1a1a'))
    lab = ParagraphStyle('lab', parent=ss['Normal'], fontSize=7.4, textColor=colors.HexColor('#6b6b6b'),
                         spaceAfter=1, fontName='Helvetica-Bold')
    body = ParagraphStyle('body', parent=ss['Normal'], fontSize=8.4, leading=10.6, spaceAfter=3)
    quote = ParagraphStyle('q', parent=body, fontName='Helvetica-Oblique',
                           textColor=colors.HexColor('#444'), leftIndent=7, spaceAfter=4)
    doc = SimpleDocTemplate(a.out, pagesize=A4, topMargin=13*mm, bottomMargin=13*mm,
                            leftMargin=13*mm, rightMargin=13*mm,
                            title='v9.2 visual review - 50 examples')
    F = []
    F.append(Paragraph('v9.2 representative-100 pilot &mdash; visual review of 50 examples', ss['Title']))
    F.append(Paragraph(
        'Sampling seed <b>%d</b>. Examples are distinct across strata. '
        '<b>Validation verdicts are deliberately omitted</b> so the examples can be judged before '
        'the validators\' conclusions. Structures are the ChEMBL records mapped to the compound '
        'labels the paper prints; where highlighting is absent the caption says why. Text is '
        'exactly as extracted &mdash; packet damage (Greek letters, dropped en dashes, lost micro '
        'signs) is NOT repaired here.' % a.seed, body))
    F.append(Spacer(1, 4))
    counts = collections.Counter(s for s, _ in sel)
    F.append(Table([['stratum', 'n']] + [[k, str(v)] for k, v in counts.items()],
                   colWidths=[120*mm, 15*mm],
                   style=TableStyle([('FONTSIZE', (0, 0), (-1, -1), 8),
                                     ('GRID', (0, 0), (-1, -1), 0.3, colors.HexColor('#cccccc')),
                                     ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f0f0'))])))
    F.append(PageBreak())

    def esc(s, n=1400):
        s = (s or '').strip()
        if not s: return None
        s = s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        return s[:n] + ('...' if len(s) > n else '')

    for idx, (stratum, r) in enumerate(sel, 1):
        pa = Chem.MolFromSmiles(r['parent_smiles'] or '')
        pb = Chem.MolFromSmiles(r['product_smiles'] or '')
        F.append(Paragraph('%d. %s &nbsp;&rarr;&nbsp; %s <font size=8 color="#777">[%s]</font>'
                           % (idx, esc(r['parent_label'], 40) or '?',
                              esc(r['product_label'], 40) or '?', stratum), H))
        F.append(Paragraph('%s &nbsp;|&nbsp; %s %s &nbsp;|&nbsp; DOI %s'
                           % (esc(r['paper_id']), esc(r['journal']) or '', r['year'] or '',
                              esc(r['doi']) or 'n/a'), lab))
        note = 'structure not resolved'
        if pa and pb:
            ha, hb, note = mcs_highlight(pa, pb)
            fa = draw(pa, ha, os.path.join(imgdir, 'p%03d_a.png' % idx))
            fb = draw(pb, hb, os.path.join(imgdir, 'p%03d_b.png' % idx))
            F.append(Table([[Image(fa, 86*mm, 66*mm), Image(fb, 86*mm, 66*mm)],
                            [Paragraph('parent &mdash; %s' % esc(r['parent_label'], 40), lab),
                             Paragraph('product &mdash; %s' % esc(r['product_label'], 40), lab)]],
                           colWidths=[90*mm, 90*mm],
                           style=TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                             ('TOPPADDING', (0, 1), (-1, 1), 0)])))
        F.append(Paragraph('<font color="#888">highlight: %s</font>' % note, lab))

        for key, title in (('objective_text', 'OBJECTIVE'), ('hypothesis_text', 'HYPOTHESIS'),
                           ('strategy_text', 'STRATEGY'), ('constraints_text', 'CONSTRAINTS')):
            t = esc(r.get(key))
            if t:
                F.append(Paragraph(title, lab)); F.append(Paragraph(t, body))
                q = esc(r.get(key.replace('_text', '_quote')), 900)
                if q: F.append(Paragraph('&ldquo;%s&rdquo;' % q, quote))
        for key, title in (('change_quote', 'CHANGE (verbatim)'),
                           ('mechanism_quote', 'MECHANISM (verbatim)')):
            t = esc(r.get(key), 900)
            if t:
                F.append(Paragraph(title, lab)); F.append(Paragraph('&ldquo;%s&rdquo;' % t, quote))
        if r.get('endpoints'):
            res = []
            eps = (r['endpoints'] or '').split(' || ')
            vb = (r['values_before'] or '').split(' || ')
            va = (r['values_after'] or '').split(' || ')
            un = (r['units'] or '').split(' || ')
            od = (r['observed_direction'] or '').split(' || ')
            for k in range(len(eps)):
                g = lambda L: L[k] if k < len(L) else ''
                res.append('%s: %s &rarr; %s %s (%s)' % (eps[k] or '?', g(vb) or '-', g(va) or '-',
                                                         g(un), g(od) or '?'))
            F.append(Paragraph('EXPERIMENTAL OUTCOME', lab))
            F.append(Paragraph(esc(' <br/>'.join(res), 900) or '', body))
        meta = 'enumeration: %s | pair_source: %s | intent_pair_link: %s | synthesis: %s' % (
            r['enumeration_class'], r['pair_source'] or '-', r['intent_pair_link'] or '-',
            r['synthesis_status'] or '-')
        F.append(Paragraph('<font color="#999">%s</font>' % esc(meta), lab))
        F.append(Spacer(1, 7))
        if idx % 2 == 0: F.append(PageBreak())
    doc.build(F)
    print('  wrote %s' % a.out)
    json.dump({'seed': a.seed, 'n': len(sel),
               'strata': dict(counts),
               'pair_uids': {s: [r['pair_uid'] for st, r in sel if st == s] for s in counts}},
              open(os.path.join(os.path.dirname(a.out), 'visual_review_sampling.json'), 'w'),
              indent=1)


if __name__ == '__main__':
    main()
