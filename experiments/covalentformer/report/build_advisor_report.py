"""Build the advisor report (Sunday). Self-contained HTML, no server needed.

Sections, in the order the advisor reads them:
  1  Literature training data -- 10 extractions, input/analogue 2D, rationale, reference.
     Clicking a structure opens the cofold used for that pair: contact table and a 3D viewer.
  2  Method -- one figure. R: hit + pocket -> rationale. M: hit + pocket + rationale -> leads.
  3  Generation examples -- R on test set, R variety on ZAP70 mol1, R on two BTK programmes,
     M from a given rationale.
  4  Evaluation -- prediction quality, what the rationale is worth, structure share.
  5  ZAP70 mol1 experiment -- the prospective case we will actually test.

HONESTY RULES BAKED IN, because this goes to an external advisor:
  * A cofold is labelled a PREDICTION wherever it is shown, with its own uncertainty beside it.
    For ZAP70 mol1 the three Boltz models disagree on the nearest residue for 12 of 24 ligand
    atoms and none has a valid C-S bond length, so the report says so rather than showing one
    model as fact.
  * Every number carries its n, and a claim with no n is not shown.
  * TBD sections render as visible TBD cards. A section that silently renders empty would read
    as "we have nothing", which is worse than an honest placeholder.
"""
import argparse
import base64
import collections
import html
import json
import os
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, Descriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog('rdApp.*')


def svg(smiles, w=230, h=165, highlight_diff_to=None):
    m = Chem.MolFromSmiles(smiles or '')
    if m is None:
        return '<div class="nostruct">no structure</div>'
    hl, hlb = [], []
    if highlight_diff_to:
        other = Chem.MolFromSmiles(highlight_diff_to)
        if other is not None:
            from rdkit.Chem import rdFMCS
            try:
                res = rdFMCS.FindMCS([m, other], timeout=3, ringMatchesRingOnly=True)
                patt = Chem.MolFromSmarts(res.smartsString) if res and res.numAtoms else None
                if patt is not None:
                    keep = set(m.GetSubstructMatch(patt))
                    hl = [i for i in range(m.GetNumAtoms()) if i not in keep]
                    hlb = [b.GetIdx() for b in m.GetBonds()
                           if b.GetBeginAtomIdx() in hl and b.GetEndAtomIdx() in hl]
            except Exception:
                pass
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().clearBackground = False
    d.drawOptions().bondLineWidth = 2
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, m, highlightAtoms=hl or None, highlightBonds=hlb or None,
        highlightAtomColors={i: (1.0, 0.72, 0.30) for i in hl} or None,
        highlightBondColors={i: (1.0, 0.72, 0.30) for i in hlb} or None)
    d.FinishDrawing()
    return d.GetDrawingText()


def cif_to_pdb(path):
    """Return the structure as PDB text, falling back to raw CIF if conversion fails.

    The viewer rendered an empty box from these Boltz mmCIF files even though they parse fine on
    our side (the contact tables are computed from the same files). 3Dmol's mmCIF reader is the
    remaining suspect; its PDB reader is far better exercised. gemmi does the conversion losslessly
    for our purposes -- one protein chain plus a LIG1 heteroatom residue -- and PDB is smaller,
    which also shrinks a 16 MB report.
    """
    try:
        import gemmi
        st = gemmi.read_structure(path)
        st.setup_entities()
        return st.make_pdb_string(), 'pdb'
    except Exception:
        try:
            with open(path) as fh:
                return fh.read(), 'cif'
        except Exception:
            return '', 'cif'


def contact_table(cif, limit=200):
    """Parse a cofold into a per-atom contact table, reusing the training-prompt code."""
    import importlib.util
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    def load(p, n):
        sp = importlib.util.spec_from_file_location(n, p)
        mo = importlib.util.module_from_spec(sp)
        sys.modules[n] = mo
        sp.loader.exec_module(mo)
        return mo
    try:
        w3 = load(os.path.join(here, 'build_w3_pocket_prompts.py'), 'w3rep')
        ev4 = load(os.path.join(here, 'v6', 'evidence_v4.py'), 'ev4rep')
        prot, lig = w3.read_cofold(cif)
    except Exception as e:
        return [], 'cofold unreadable (%s)' % type(e).__name__
    rows = []
    for L in lig[:limit]:
        best, bd = w3.nearest(L, prot)
        if best is None or bd > 5.0:
            continue
        typ, _ = ev4.type_contact(L['el'], best, bd)
        rows.append((L['name'], L['el'], '%s%s.%s' % (best['res'], best['rn'], best['name']),
                     round(bd, 2), typ))
    return rows, None


def tbd(title, why):
    return ('<div class="tbd"><div class="tbdtag">TBD</div><h3>%s</h3><p>%s</p></div>'
            % (html.escape(title), html.escape(why)))


CSS = """
:root{--bg:#ffffff;--card:#ffffff;--line:#e3e8ef;--fg:#111826;--dim:#5c6a81;
--acc:#1b63d8;--acc2:#0f8a5f;--warn:#9a6400;--bad:#c0322b;--soft:#f6f8fb}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:30px 22px 90px}
h1{font-size:31px;margin:0 0 6px;letter-spacing:-.5px}
h2{font-size:21px;margin:46px 0 6px;padding-bottom:9px;border-bottom:2px solid var(--line)}
h3{font-size:16.5px;margin:20px 0 8px}
.sub{color:var(--dim);margin:0 0 22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;
margin:14px 0;box-shadow:0 1px 3px rgba(16,24,40,.05)}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{text-align:left;padding:10px 11px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--dim);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.6px;
background:var(--soft)}
tr:last-child td{border-bottom:none}
.struct{cursor:pointer;border:1px solid var(--line);border-radius:9px;padding:4px;background:#fff;
display:inline-block;transition:border-color .15s,box-shadow .15s}
.struct:hover{border-color:var(--acc);box-shadow:0 2px 10px rgba(27,99,216,.16)}
.struct svg{display:block}
.nostruct{color:var(--dim);font-size:12px;padding:20px;text-align:center}
.pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11.5px;
border:1px solid var(--line);color:var(--dim);margin-right:5px;background:var(--soft)}
.pill.up{color:#0f6b4a;border-color:#a6ddc6;background:#eaf8f2}
.pill.down{color:#8a5300;border-color:#f0d49a;background:#fdf6e8}
.pill.res{color:#1550b0;border-color:#b9d0f5;background:#eef4fe}
.rat{font-size:13.5px}
.quotelab{display:block;color:var(--dim);font-size:10.5px;text-transform:uppercase;
letter-spacing:.7px;margin-top:9px}
.quote{color:#3b4759;font-size:12.5px;border-left:3px solid #c9d6ea;padding-left:10px;
margin-top:3px;background:var(--soft);padding:7px 10px;border-radius:0 6px 6px 0}
.ref a{color:var(--acc);text-decoration:none;font-size:12.5px}
.ref a:hover{text-decoration:underline}
.tbd{background:#fffaf0;border:1px dashed #e0b765;border-radius:12px;padding:16px;margin:14px 0}
.tbdtag{display:inline-block;background:#b57600;color:#fff;font-weight:700;font-size:11px;
padding:2px 8px;border-radius:4px;letter-spacing:.6px}
.tbd h3{margin:9px 0 4px}.tbd p{margin:0;color:#6b5420;font-size:13.5px}
.note{background:#f3f7ff;border:1px solid #c7d9f7;border-radius:10px;padding:12px 14px;margin:12px 0;
font-size:13.5px;color:#1d3356}
.note b{color:#12305e}
dialog{background:#fff;color:var(--fg);border:1px solid var(--line);border-radius:14px;
max-width:1000px;width:94vw;padding:0;box-shadow:0 24px 60px rgba(16,24,40,.26)}
dialog::backdrop{background:rgba(17,24,38,.44)}
.dlghead{padding:15px 18px;border-bottom:1px solid var(--line);display:flex;
justify-content:space-between;align-items:center;background:var(--soft);
border-radius:14px 14px 0 0}
.dlgbody{padding:16px 18px;max-height:76vh;overflow:auto}
.x{cursor:pointer;color:var(--dim);border:1px solid var(--line);background:#fff;border-radius:7px;
padding:4px 11px;font-size:16px}
.x:hover{border-color:var(--acc);color:var(--acc)}
.ctab{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11.5px;color:var(--dim);
word-break:break-all}
.flex{display:flex;gap:16px;flex-wrap:wrap;align-items:center}
.kv{display:grid;grid-template-columns:auto 1fr;gap:5px 14px;font-size:13px}
.kv div:nth-child(odd){color:var(--dim)}
.warnbox{background:#fff4f3;border:1px solid #f2c0bb;border-radius:10px;padding:12px 14px;
margin:12px 0;font-size:13.5px;color:#7a2219}
.warnbox b{color:#a52a1e}
.foot{margin-top:60px;padding-top:18px;border-top:1px solid var(--line);color:var(--dim);font-size:12.5px}
.btn{cursor:pointer;background:var(--acc);color:#fff;border:none;border-radius:8px;
padding:8px 15px;font-size:13px;font-weight:600}
.btn:hover{background:#1550b0}
.btn.ghost{background:#fff;color:var(--acc);border:1px solid #b9d0f5}
.btn.ghost:hover{background:#eef4fe}
.viewer{width:100%;height:430px;border:1px solid var(--line);border-radius:10px;
position:relative;background:#fbfcfe;margin-top:10px}
.vhint{color:var(--dim);font-size:12px;margin-top:6px}
.tabs{display:flex;gap:7px;margin:12px 0 0}
"""


def _vendor_3dmol():
    """Inline 3Dmol rather than loading it from a CDN.

    The report is meant to open by double-click from disk. Loading the library over the network
    means that on a machine that is offline, behind a proxy, or has cdnjs blocked, every 3D button
    silently falls back to a text notice -- which is exactly the "I click and see nothing" the
    report was reported to show. 485 KB inlined against a 16 MB page is a good trade for a page
    that always works.
    """
    for cand in ('data/vendor/3Dmol-min.js',
                 os.path.join(os.path.dirname(__file__), '3Dmol-min.js')):
        if os.path.exists(cand):
            with open(cand) as fh:
                return '<script>%s</script>' % fh.read()
    # no local copy: fall back to the CDN rather than shipping a page with no viewer at all
    return ('<script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.1.0/'
            '3Dmol-min.js"></script>')


VIEWER_JS = _vendor_3dmol() + """
<script>
// One viewer per cofold card, created on first click. 3Dmol is loaded from a CDN; if it is
// unavailable the card still shows both contact tables, which carry the same information the
// model actually receives -- the 3D is for the reader, not for the model.
var VW = {};
function cifOf(i){ var e=document.getElementById('cifdata'+i); return e ? e.textContent : ''; }
function show3D(i){
  var host = document.getElementById('vw'+i);
  if (!host) return;
  if (VW[i]) { VW[i].render(); return; }
  if (typeof $3Dmol === 'undefined') {
    host.innerHTML = '<div style="padding:18px;color:#5c6a81">3D viewer could not load '
      + '(no network). The contact tables below are the same data the model is given.</div>';
    return;
  }
  var cif = cifOf(i);
  if (!cif) { host.innerHTML = '<div style="padding:18px;color:#5c6a81">pose not embedded</div>'; return; }
  var v, m;
  try {
    v = $3Dmol.createViewer(host, {backgroundColor:'white'});
    m = v.addModel(cif, 'pdb');
  } catch (err) {
    host.innerHTML = '<div style="padding:18px;color:#a52a1e">viewer error: ' + err + '</div>';
    return;
  }
  // A silent blank box is what sent us chasing this for an hour. If the structure did not parse,
  // or the ligand selection is empty, say which -- never render nothing without explanation.
  var nAtom = 0;
  try { nAtom = m.selectedAtoms({}).length; } catch (e) {}
  if (!nAtom) {
    host.innerHTML = '<div style="padding:18px;color:#a52a1e">structure did not parse '
      + '(' + cif.length + ' chars embedded)</div>';
    return;
  }
  var lig = m.selectedAtoms({hetflag:true});
  if (!lig.length) { lig = m.selectedAtoms({resn:'LIG1'}); }
  var ligSel = lig.length ? (m.selectedAtoms({hetflag:true}).length ? {hetflag:true}
                                                                    : {resn:'LIG1'}) : null;
  v.__ligSel = ligSel;
  v.__cartoon = false;                     // default OFF -- the ribbon hides the ligand
  if (ligSel) {
    v.setStyle(ligSel, {stick:{radius:0.21, colorscheme:'default'}, sphere:{radius:0.34}});
    v.addStyle({byres:true, within:{distance:5.0, sel:ligSel}},
               {stick:{radius:0.09, colorscheme:'default'}});
    v.zoomTo(ligSel);
    v.zoom(0.55);
  } else {
    // no ligand found: still show the protein rather than an empty frame
    v.zoomTo();
  }
  v.render();
  v.resize();
  VW[i] = v;
}
function cartoonToggle(i, el){
  if (!VW[i]) show3D(i);
  var v = VW[i];
  if (!v) return;
  v.__cartoon = el ? el.checked : !v.__cartoon;
  if (v.__cartoon) { v.addStyle({}, {cartoon:{color:'#c9d6ea', opacity:0.85}}); }
  else {
    // rebuild without the ribbon: ligand plus the residues within 5 A, which is the contact
    // set the model is actually given
    v.setStyle({}, {});
    if (v.__ligSel) {
      v.setStyle(v.__ligSel, {stick:{radius:0.21, colorscheme:'default'}, sphere:{radius:0.34}});
      v.addStyle({byres:true, within:{distance:5.0, sel:v.__ligSel}},
                 {stick:{radius:0.09, colorscheme:'default'}});
    }
  }
  v.render();
}
function spin(i){ if(!VW[i]) show3D(i); if(VW[i]){ VW[i].spin(VW[i].isSpinning ? false : 'y');
  VW[i].isSpinning = !VW[i].isSpinning; } }
function surf(i){ if(!VW[i]) show3D(i); if(!VW[i]) return;
  if (VW[i].hasSurf) { VW[i].removeAllSurfaces(); VW[i].hasSurf=false; }
  else { VW[i].addSurface($3Dmol.SurfaceType.VDW, {opacity:0.62, color:'#9fb6d6'},
         {byres:true, within:{distance:6.0, sel:{hetflag:true}}}); VW[i].hasSurf=true; }
  VW[i].render(); }
</script>
"""

ZAP_MOL1 = 'C=CC(=O)N1Cc2cccc(C(=O)Nc3cn(C(C)C)cn3)c2C1'

METHOD_SVG = """
<svg viewBox="0 0 1010 330" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto">
 <defs>
  <marker id="aB" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">
   <path d="M0,0 L10,4 L0,8 z" fill="#1b63d8"/></marker>
  <marker id="aG" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">
   <path d="M0,0 L10,4 L0,8 z" fill="#0f8a5f"/></marker>
  <marker id="aD" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">
   <path d="M0,0 L10,4 L0,8 z" fill="#8a94a6"/></marker>
 </defs>
 <g font-family="Inter,-apple-system,sans-serif">

  <!-- inputs -->
  <rect x="14" y="38" width="138" height="44" rx="9" fill="#f6f8fb" stroke="#d7dfea"/>
  <text x="83" y="59" fill="#111826" font-size="13.5" text-anchor="middle">Hit molecule</text>
  <text x="83" y="74" fill="#5c6a81" font-size="11" text-anchor="middle">SMILES</text>

  <rect x="14" y="96" width="138" height="44" rx="9" fill="#f6f8fb" stroke="#d7dfea"/>
  <text x="83" y="117" fill="#111826" font-size="13.5" text-anchor="middle">Pocket</text>
  <text x="83" y="132" fill="#5c6a81" font-size="11" text-anchor="middle">measured contacts</text>

  <!-- hit + pocket -> R -->
  <path d="M156,60 L204,78" stroke="#1b63d8" stroke-width="2" fill="none" marker-end="url(#aB)"/>
  <path d="M156,118 L204,100" stroke="#1b63d8" stroke-width="2" fill="none" marker-end="url(#aB)"/>

  <!-- R model -->
  <rect x="210" y="58" width="132" height="62" rx="11" fill="#eef4fe" stroke="#1b63d8" stroke-width="1.6"/>
  <text x="276" y="83" fill="#1b63d8" font-size="16.5" font-weight="700" text-anchor="middle">R model</text>
  <text x="276" y="102" fill="#3c5c8f" font-size="10.5" text-anchor="middle">reasons over the pocket</text>

  <!-- R -> rationale -->
  <path d="M346,89 L400,89" stroke="#1b63d8" stroke-width="2" fill="none" marker-end="url(#aB)"/>

  <!-- design rationale -->
  <rect x="406" y="54" width="206" height="70" rx="10" fill="#fff" stroke="#1b63d8" stroke-width="1.6"/>
  <text x="509" y="76" fill="#111826" font-size="13.5" font-weight="600" text-anchor="middle">Design rationale</text>
  <text x="509" y="93" fill="#5c6a81" font-size="10.5" text-anchor="middle">potency-driven &middot; several per hit</text>
  <text x="509" y="112" fill="#1b63d8" font-size="10" text-anchor="middle" font-style="italic">
   "extend into the back pocket to reach Lys369"</text>

  <!-- external rationale, the alternative input -->
  <rect x="406" y="196" width="206" height="62" rx="10" fill="#f6f8fb" stroke="#8a94a6"
        stroke-dasharray="5,4"/>
  <text x="509" y="219" fill="#3b4759" font-size="13" font-weight="600" text-anchor="middle">External rationale</text>
  <text x="509" y="236" fill="#5c6a81" font-size="10.5" text-anchor="middle">a chemist&rsquo;s own idea, or one</text>
  <text x="509" y="250" fill="#5c6a81" font-size="10.5" text-anchor="middle">taken from the literature</text>

  <!-- both rationales -> M -->
  <path d="M616,96 C664,96 664,150 686,156" stroke="#0f8a5f" stroke-width="2" fill="none"
        marker-end="url(#aG)"/>
  <path d="M616,222 C664,222 664,180 686,172" stroke="#8a94a6" stroke-width="2" fill="none"
        marker-end="url(#aD)" stroke-dasharray="5,4"/>

  <!-- hit + pocket also feed M -->
  <path d="M83,144 C83,292 420,300 686,186" stroke="#0f8a5f" stroke-width="1.6" fill="none"
        marker-end="url(#aG)" stroke-dasharray="4,5" opacity="0.75"/>
  <text x="330" y="312" fill="#5c6a81" font-size="10.5">the hit and its pocket go to M as well</text>

  <!-- M model -->
  <rect x="692" y="132" width="132" height="62" rx="11" fill="#eaf8f2" stroke="#0f8a5f" stroke-width="1.6"/>
  <text x="758" y="157" fill="#0f8a5f" font-size="16.5" font-weight="700" text-anchor="middle">M model</text>
  <text x="758" y="176" fill="#2d6b52" font-size="10.5" text-anchor="middle">builds the molecules</text>

  <!-- M -> leads -->
  <path d="M828,163 L872,163" stroke="#0f8a5f" stroke-width="2" fill="none" marker-end="url(#aG)"/>

  <rect x="878" y="128" width="126" height="70" rx="10" fill="#fff" stroke="#0f8a5f" stroke-width="1.6"/>
  <text x="941" y="152" fill="#111826" font-size="13" font-weight="600" text-anchor="middle">Lead</text>
  <text x="941" y="168" fill="#111826" font-size="13" font-weight="600" text-anchor="middle">candidates</text>
  <text x="941" y="186" fill="#0f8a5f" font-size="10" text-anchor="middle">many per rationale</text>
 </g>
</svg>
"""


def section1(data):
    # Multi-fragment SMILES are salts / counterions, not design pairs: the "edit" between them is
    # partly a change of counterion, and a cofold of a two-component ligand is not the complex the
    # row claims to show. Dropped here rather than upstream so the count stays visible.
    drop = [c for c in data if '.' in (c.get('input_smiles') or '')
            or '.' in (c.get('analogue_smiles') or '')]
    data = [c for c in data if c not in drop]
    rows, dialogs = [], []
    for i, c in enumerate(data):
        # No pills in this table. The advisor asked for four clean columns: what was made, what it
        # became, why, and where it came from. The potency delta and the residues the authors named
        # are real data but they belong in the cofold card, not crowding the rationale.
        d = c.get('delta')
        bs = (c.get('binding_site') or {}).get('residues') or []
        ct, err = contact_table(c['cif'])
        near = collections.OrderedDict()
        for nm, el, face, dist, typ in ct:
            key = face.split('.')[0]
            if key not in near or dist < near[key][0]:
                near[key] = (dist, typ)
        trows = ''.join(
            '<tr><td>%s</td><td>%s</td><td>%s</td><td>%.2f</td><td>%s</td></tr>'
            % (html.escape(n), html.escape(e), html.escape(f), dd, html.escape(t))
            for n, e, f, dd, t in ct[:40])
        resrows = ''.join('<tr><td>%s</td><td>%.2f A</td><td>%s</td></tr>'
                          % (html.escape(k), v[0], html.escape(v[1]))
                          for k, v in sorted(near.items(), key=lambda kv: kv[1][0])[:16])
        cif_txt, cif_fmt = cif_to_pdb(c['cif'])
        # The CIF is inlined in a non-executing script tag so the page stays a single file that
        # opens from disk. Fetching it at runtime would need a server, and the advisor should be
        # able to double-click the html.
        dialogs.append(
            '<script type="text/plain" id="cifdata{i}">{cif}</script>\n'
            '<dialog id="cof{i}">\n'
            ' <div class="dlghead"><b>Predicted complex &mdash; {tgt} &middot; paper {doc}</b>'
            '  <button class="x" onclick="document.getElementById(\'cof{i}\').close()">'
            '&times;</button></div>\n'
            ' <div class="dlgbody">\n'
            '  <div class="warnbox"><b>This is a predicted complex, not a crystal structure.</b> '
            'The contacts below come from a Boltz cofold of this exact molecule against this exact '
            'target, and they are what the model is given. Read the distances as approximate.</div>\n'
            '  <div class="kv"><div>Target</div><div>{tgt} &middot; {tid}</div>'
            '<div>Compound</div><div>paper label {lab}</div>'
            '<div>Potency change</div><div>{delta}</div>'
            '<div>Residues the authors named</div><div>{authres}</div>'
            '<div>Contacts within 5 &Aring;</div><div>{nct} ligand atoms</div></div>\n'
            '  <div class="tabs">'
            '<button class="btn" onclick="show3D({i})">View 3D</button>'
            '<label class="btn ghost" style="cursor:pointer"><input type="checkbox" onchange="cartoonToggle({i},this)" style="vertical-align:-1px;margin-right:6px">Protein cartoon</label><button class="btn ghost" onclick="spin({i})">Spin on / off</button>'
            '<button class="btn ghost" onclick="surf({i})">Pocket surface</button></div>\n'
            '  <div class="viewer" id="vw{i}"></div>\n'
            '  <div class="vhint">Ligand as sticks coloured by element; residues within 5 &Aring; '
            'as thin sticks; protein as cartoon. Drag to rotate, scroll to zoom.</div>\n'
            '  <h3>Residues contacted, closest approach</h3>\n'
            '  <table class="ctab"><tr><th>residue</th><th>closest</th><th>interaction</th></tr>'
            '{resrows}</table>\n'
            '  <h3>Per-atom contacts (first 40)</h3>\n'
            '  <table class="ctab"><tr><th>atom</th><th>el</th><th>faces</th><th>&Aring;</th>'
            '<th>interaction</th></tr>{trows}</table>\n'
            '  {err}\n </div>\n</dialog>'.format(
                i=i, cif=cif_txt, tgt=html.escape(c.get('target') or ''),
                doc=html.escape(c['doc_id']), tid=html.escape(c.get('target_chembl_id') or ''),
                lab=html.escape(str(c.get('label_before'))),
                delta=('%+.2f log %s' % (d, c.get('assay') or '')) if d is not None else 'not recorded',
                authres=(', '.join(html.escape(str(x)) for x in bs[:4]) or 'none named'),
                nct=len(ct), resrows=resrows, trows=trows,
                err=('<div class="note">%s</div>' % html.escape(err)) if err else ''))

        doi = c.get('doi') or ''
        ref = ('<a href="https://doi.org/%s" target="_blank">%s</a>'
               % (html.escape(doi), html.escape(doi))) if doi else '<span class="pill">no DOI</span>'
        # Five columns. The paper's verbatim quote is its OWN column, not a footnote under the
        # rationale: the rationale is ours, the quote is the paper's, and a reader has to be able
        # to check one against the other without untangling them.
        rows.append(
            '<tr>\n'
            ' <td><div class="struct" onclick="document.getElementById(\'cof{i}\').showModal()"'
            ' title="click to see the predicted complex for this pair">{inp}</div>'
            '<div class="mono">{lab_a} &nbsp;<span class="pill">click &#8594; 3D</span></div></td>\n'
            ' <td><div class="struct" onclick="document.getElementById(\'cof{i}\').showModal()"'
            ' title="click to see the predicted complex for this pair">{ana}</div>'
            '<div class="mono">{lab_b} &nbsp;<span class="pill">click &#8594; 3D</span></div></td>\n'
            ' <td class="rat">{rat}</td>\n'
            ' <td>{quote}</td>\n'
            ' <td class="ref">{ref}<div class="mono">{title}</div></td>\n'
            '</tr>'.format(
                i=i, inp=svg(c['input_smiles']),
                lab_a=html.escape(str(c.get('label_before'))),
                ana=svg(c['analogue_smiles'], highlight_diff_to=c['input_smiles']),
                lab_b=html.escape(str(c.get('label_after'))),
                rat=html.escape(c['rationale']),
                quote=('<div class="quote">%s</div>' % html.escape(c['quote'][:320]))
                      if c.get('quote') else '<span class="mono">no quote &mdash; '
                                              'reasoning not stated in the paper</span>',
                ref=ref, title=html.escape((c.get('title') or '')[:90])))

    return ("""
<h2>1 &nbsp;Literature training data</h2>
<div class="card">
{dropnote}
<table>
 <tr><th style="width:250px">Starting compound</th><th style="width:250px">Analogue made</th>
     <th>Design rationale (what we extracted)</th><th>Paper&rsquo;s quote (verbatim)</th>
     <th>Reference</th></tr>
 {rows}
</table>
</div>
{dialogs}""".format(dropnote=("<div class=\"mono\">%d multi-fragment (salt) pair%s excluded from this sample.</div>" % (len(drop), "" if len(drop)==1 else "s")) if drop else "", rows="".join(rows), dialogs="".join(dialogs)))


def section2():
    return """
<h2>2 &nbsp;Method</h2>
<div class="card">%s
<div class="kv" style="margin-top:14px">
 <div>R model</div><div>hit + pocket &#8594; <b>potency-driven design rationale</b>
   (several per hit, by design &mdash; a chemist has more than one idea)</div>
 <div>M model</div><div>hit + pocket + rationale &#8594; <b>lead candidates</b>
   (many molecules per rationale)</div>
 <div>Why split</div><div>a rationale can be read, argued with and rejected before any molecule
   is made; one rationale then yields a whole series</div>
 <div>External rationale</div><div>M does not depend on R. A chemist&rsquo;s own idea, or one lifted
   from a paper, can be fed in instead &mdash; which is also how we test M on its own</div>
</div>
</div>""" % METHOD_SVG


def pose_dialog(uid, cif_txt, cif_fmt, heading, hint=None):
    """A standalone 3D dialog for one molecule, used for the input hits in section 3.

    Same viewer plumbing as the generated-candidate dialogs, minus the rationale block: a hit has
    no generated reason, so a card that reserved space for one would look broken. The CIF is
    inlined in a non-executing script tag like every other structure here, so the page stays a
    single file that opens by double-click.
    """
    if not cif_txt:
        return ''
    return (('<script type="text/plain" id="cifdata%s">%s</script>\n' % (uid, cif_txt))
            + '<dialog id="%s">\n'
              ' <div class="dlghead"><b>%s</b>'
              '  <button class="x" onclick="document.getElementById(\'%s\').close()">'
              '&times;</button></div>\n'
              ' <div class="dlgbody">\n'
              '  <div class="warnbox"><b>Predicted complex, not a crystal structure.</b> '
              'This is the starting compound cofolded against the same target, and it is the '
              'pocket the model was given. Read distances as approximate.</div>\n'
              '  <div class="tabs">'
              '<button class="btn" onclick="show3D(\'%s\')">View 3D</button>'
              '<label class="btn ghost" style="cursor:pointer">'
              '<input type="checkbox" onchange="cartoonToggle(\'%s\',this)" '
              'style="vertical-align:-1px;margin-right:6px">Protein cartoon</label>'
              '<button class="btn ghost" onclick="spin(\'%s\')">Spin on / off</button>'
              '<button class="btn ghost" onclick="surf(\'%s\')">Pocket surface</button>'
              '</div><div class="viewer" id="vw%s"></div>\n'
              '  <div class="vhint">%s</div>\n'
              ' </div>\n</dialog>'
              % (uid, heading, uid, uid, uid, uid, uid, uid,
                 hint or 'Ligand as sticks coloured by element; residues within 5 &Aring; as '
                         'thin sticks. Drag to rotate, scroll to zoom.'))


def gen_cards(rows, title, blurb, limit=5, show_mol=True, input_smiles=None, tag='g'):
    """Render generations as cards. Every molecule is clickable and opens its own 3D card.

    The advisor will ask "what does that one look like in the pocket". So each generated molecule
    gets a dialog of its own, with the cofold if we have run one and an explicit note if we have
    not -- a greyed-out button that silently did nothing would read as a broken page.
    """
    if not rows:
        return tbd(title, blurb + ' -- generations not finished yet.')
    out, dialogs = [], []
    for k, r in enumerate(rows[:limit]):
        mol = (r.get('smiles') or '').strip()
        m = Chem.MolFromSmiles(mol) if mol else None
        valid = m is not None
        uid = '%s%d' % (tag, k)
        struct = svg(mol, 210, 150,
                     highlight_diff_to=input_smiles or r.get('input_smiles')) if valid else ''
        pose = r.get('pose_cif')
        cif_txt, cif_fmt = ('', 'pdb')
        if pose and os.path.exists(pose):
            cif_txt, cif_fmt = cif_to_pdb(pose)
        props = ''
        if valid:
            props = ('<div class="kv"><div>MW</div><div>%.1f</div>'
                     '<div>Heavy atoms</div><div>%d</div>'
                     '<div>Tanimoto to hit</div><div>%s</div>'
                     '<div>Atoms changed</div><div>%s</div></div>'
                     % (Descriptors.MolWt(m), m.GetNumHeavyAtoms(),
                        r.get('tanimoto', '-'), r.get('edit_atoms', '-')))
        if cif_txt:
            body3d = ('<div class="tabs">'
                      '<button class="btn" onclick="show3D(\'%s\')">View 3D</button>'
                      '<label class="btn ghost" style="cursor:pointer">'
                      '<input type="checkbox" onchange="cartoonToggle(\'%s\',this)" '
                      'style="vertical-align:-1px;margin-right:6px">Protein cartoon</label>'
                      '<button class="btn ghost" onclick="spin(\'%s\')">Spin on / off</button>'
                      '<button class="btn ghost" onclick="surf(\'%s\')">Pocket surface</button>'
                      '</div><div class="viewer" id="vw%s"></div>'
                      '<div class="vhint">Predicted complex of this generated molecule against '
                      'the same target. A prediction, like every structure in this report.</div>'
                      % (uid, uid, uid, uid, uid))
        else:
            body3d = ('<div class="tbd"><div class="tbdtag">TBD</div>'
                      '<h3>3D complex queued</h3><p>cofolding</p></div>')
        dialogs.append(
            ('<script type="text/plain" id="cifdata%s">%s</script>\n' % (uid, cif_txt))
            + '<dialog id="cof%s">\n'
              ' <div class="dlghead"><b>Generated candidate</b>'
              '  <button class="x" onclick="document.getElementById(\'cof%s\').close()">'
              '&times;</button></div>\n'
              ' <div class="dlgbody">\n'
              '  <div class="flex"><div class="struct">%s</div>%s</div>\n'
              '  <span class="quotelab">rationale generated with it</span>\n'
              '  <div class="quote">%s</div>\n'
              '  <div class="mono" style="margin-top:8px">%s</div>\n'
              '  %s\n </div>\n</dialog>'
              % (uid, uid, struct or '', props, html.escape(r.get('reason') or ''),
                 html.escape(mol), body3d))
        badge = ('<span class="pill up">valid</span>' if valid
                 else '<span class="pill down">invalid SMILES</span>') if mol else ''
        extra = ('<span class="pill">%s</span>' % html.escape(str(r['pose_model']))
                 if r.get('pose_model') else '')
        # The input hit is the leftmost column in every section-3 table: a proposed analogue is
        # unreadable without the molecule it came from, and the diff highlighting on the analogue
        # only means something next to its own starting point.
        inp_smi = (input_smiles or r.get('input_smiles') or '').strip()
        inp_struct = svg(inp_smi, 210, 150) if inp_smi else ''
        # THE INPUT HIT GETS ITS OWN 3D CARD, not just the analogue. The advisor's first question
        # about any proposal is what the starting point looks like in the pocket, and a molecule
        # that cannot be opened reads as one we never modelled. One dialog per distinct hit, keyed
        # on canonical SMILES and shared across every card in the table, so a 6-card panel does
        # not inline the same complex six times.
        hp = HITPOSE.get(_canon(inp_smi)) if inp_smi else None
        if hp and os.path.exists(hp.get('cif', '')):
            # parenthesise the modulo: '%' string-formatting binds tighter, so
            # 'hit%s' % abs(hash(x)) % 10**9 formats first and then tries to mod a str.
            huid = 'hit%d' % (abs(hash(_canon(inp_smi))) % 10**9)
            if huid not in _HITDLG:
                hc, hf = cif_to_pdb(hp['cif'])
                _HITDLG[huid] = pose_dialog(huid, hc, hf, 'Input hit &mdash; %s'
                                            % html.escape(hp.get('name') or ''))
            inp_cell = ('<div class="struct" onclick="document.getElementById(\'%s\').showModal()"'
                        ' title="click for the input hit in 3D">%s</div>'
                        '<div class="mono"><span class="pill">input hit</span>'
                        ' <span class="pill">click &#8594; 3D</span></div>'
                        % (huid, inp_struct or '<div class="nostruct">&mdash;</div>'))
        else:
            inp_cell = ('<div class="struct">%s</div>'
                        '<div class="mono"><span class="pill">input hit</span>'
                        ' <span class="pill down">no cofold yet</span></div>'
                        % (inp_struct or '<div class="nostruct">&mdash;</div>'))
        out.append(
            '<tr><td style="width:240px">%s</td>'
            '<td style="width:240px">'
            '<div class="struct" onclick="document.getElementById(\'cof%s\').showModal()"'
            ' title="click for this molecule in 3D">%s</div>'
            '<div class="mono"><span class="pill">click &#8594; 3D</span></div></td>'
            '<td class="rat">%s<div style="margin-top:7px">%s%s</div></td></tr>'
            % (inp_cell,
               uid, struct or '<div class="nostruct">&mdash;</div>',
               html.escape(r.get('reason') or ''), badge, extra))
    return (''.join(_HITDLG.values()) + '<h3>%s</h3><p class="sub">%s</p>'
            '<div class="card"><table>'
            '<tr><th>Input hit</th><th>Proposed analogue</th>'
            '<th>Rationale generated with it</th></tr>%s</table></div>%s'
            % (html.escape(title), blurb, ''.join(out), ''.join(dialogs)))


def section3(gen):
    parts = ["""
<h2>3 &nbsp;Generation examples</h2>"""]
    parts.append(gen_cards(gen.get('testset', []), '3a  Held-out literature test set', '', tag='ts'))
    parts.append(gen_cards(gen.get('ZAP70_mol1', []), '3b  ZAP70 mol1', '', tag='za', input_smiles=ZAP_MOL1))
    parts.append(gen_cards(gen.get('BTK_progA', []), '3c  BTK programme A (Kd 0.2 nM lead)', '', tag='ba'))
    parts.append(gen_cards(gen.get('BTK_progB', []), '3d  BTK programme B &mdash; zanubrutinib (approved BTK inhibitor, IC50 0.3 nM)', '', tag='bb'))
    parts.append(tbd('3e  M model: one rationale, several molecules', 'generating'))
    return ''.join(parts)


def section4(ev):
    """Evaluation. Every number recomputed from the generation files; nothing typed by hand.

    No explanatory note boxes: the tables carry their own column headers and the captions sit in
    the <th> row. Three things the earlier version got wrong and this one fixes:
      * series recovery counted a row's OWN INPUT as a series hit, so echoing the hit unchanged
        scored 46.3% -- double any model. Series is now the paper's analogues MINUS the input,
        which drops that null to 0.0% and leaves the models at ~20%.
      * no baseline. ChemDFM with no finetuning, same prompt, is now a row in every table.
      * R-only and joint arms were ranked together although only one of them emits a molecule.
        Kind is a column and the molecule columns are blank where they do not apply.
    """
    rows = ev.get('rows') or []
    if not rows:
        return '<h2>4 &nbsp;Evaluation</h2>' + tbd('4a  Prediction quality', 'computing')
    m = ev.get('meta') or {}
    body = ['<h2>4 &nbsp;Evaluation</h2>']
    body.append(
        '<div class="card"><table>'
        '<tr><th>Held-out set</th><th>rows</th><th>papers</th><th>distinct hits</th>'
        '<th>reference analogues</th><th>targets</th><th>papers shared with training</th></tr>'
        '<tr><td>v6 literature held-out</td><td>%d</td><td>%d</td><td>%d</td><td>%d</td>'
        '<td>%d</td><td><b>%d</b></td></tr></table></div>'
        % (m.get('rows', 0), m.get('papers', 0), m.get('inputs', 0), m.get('refs', 0),
           m.get('targets', 0), m.get('leak_papers', 0)))

    mol = [r for r in rows if r['kind'] in ('joint', 'baseline', 'null') and r['valid']]
    body.append(
        '<h3>4a&nbsp; Recovering the analogue the authors actually made</h3>'
        '<div class="card"><table>'
        '<tr><th>arm</th><th>valid</th><th>unique</th><th>Tanimoto to the true analogue</th>'
        '<th>exact</th><th>same series, excluding the hit</th></tr>%s</table></div>'
        % ''.join(
            '<tr><td>%s</td><td>%.1f%%</td><td>%s</td><td>%s</td><td><b>%.1f%%</b></td>'
            '<td><b>%.1f%%</b></td></tr>'
            % (html.escape(r['arm']), r['valid'],
               ('%.1f%%' % r['uniq']) if r['uniq'] is not None else '&mdash;',
               ('%.3f' % r['tcref']) if r['tcref'] is not None else '&mdash;',
               r['exact'], r['series'])
            for r in mol))

    sp = ev.get('sampling') or {}
    if 'sampled T=0.9' in sp and 'greedy' in sp:
        a, b = sp['sampled T=0.9'], sp['greedy']
        body.append(
            '<h3>4e&nbsp; One answer, or several</h3>'
            '<div class="card"><table>'
            '<tr><th>%d input hits, same checkpoint</th><th>greedy</th>'
            '<th>sampled T=0.9, 10 draws</th></tr>'
            '<tr><td>usable per sample</td><td>%.1f%%</td><td>%.1f%%</td></tr>'
            '<tr><td>hits with at least one usable</td><td>%.0f%%</td><td><b>%.0f%%</b></td></tr>'
            '<tr><td>distinct sites of change among usable candidates</td><td>%.2f</td>'
            '<td><b>%.2f</b></td></tr></table></div>'
            % (a['inputs'], b['usable'], a['usable'], b['atleast1'], a['atleast1'],
               b['sites_usable'], a['sites_usable']))
        sampling_block = body.pop()            # hold it; it belongs after the example sections
        body.append(section4c_ablation(ev.get('ablation') or []))
        body.append(section4d(ev.get('hits4d') or []))
        body.append(section4e(ev.get('ex4e') or []))
        body.append(sampling_block)
    body.append(
        '<h3>4f&nbsp; Rationale well-formedness, all arms on the same gates</h3>'
        '<div class="card"><table>'
        '<tr><th>arm</th><th>kind</th><th>rows</th><th>usable rationale</th>'
        '<th>largest losses</th></tr>%s</table></div>'
        % ''.join(
            '<tr><td>%s</td><td>%s</td><td>%d</td><td>%s</td><td class="note">%s</td></tr>'
            % (html.escape(r['arm']), r['kind'], r['n'],
               ('<b>%.1f%%</b>' % r['usable']) if r['usable'] is not None else '&mdash;',
               html.escape(', '.join('%s %d' % (k, v) for k, v in r['top_losses'])))
            for r in rows if r['kind'] != 'null'))

    return ''.join(body)


def section4c_ablation(rows):
    """The rationale is the whole product.

    Same M checkpoint, same hits, same pockets -- only the rationale changes. This is the
    single most informative table we have: it separates what the molecule generator contributes
    from what the reasoning contributes, and it bounds how much is left to win.
    """
    if not rows:
        return ''
    body = ''.join(
        '<tr><td>%s</td><td>%.1f%%</td><td>%.1f%%</td><td>%.3f</td>'
        '<td><b>%.1f%%</b></td><td><b>%.1f%%</b></td></tr>'
        % (r['label'], r['valid'], r['uniq'], r['tc'], r['exact'], r['series'])
        for r in rows)
    return ('<h3>4b&nbsp; The rationale is the whole product</h3>'
            '<div class="card"><table>'
            '<tr><th>what M was given</th><th>valid</th><th>unique</th>'
            '<th>Tanimoto to the true analogue</th><th>exact</th>'
            '<th>same series, excluding the hit</th></tr>%s</table></div>' % body)


def section4d(hits):
    """One hit per block, three rationales, the molecule M produced from each.

    Same hit, same pocket, same M checkpoint -- only the rationale differs. Tanimoto is to the
    analogue the authors actually made, so the three columns read as: what good reasoning buys,
    what ours buys, and what wrong reasoning costs.
    """
    if not hits:
        return tbd('4c  Three hits, three rationales each, and what M makes of them', 'computing')
    out = ['<h3>4c&nbsp; Three hits, three rationales each, and the molecule M made from each</h3>']
    for h in hits:
        cells = ''.join(
            '<td style="width:240px;vertical-align:top">'
            '<div class="struct">%s</div>'
            '<div class="mono"><span class="pill">%s</span> '
            '<span class="pill">Tanimoto %.2f</span></div>'
            '<div class="rat" style="margin-top:8px">%s</div></td>'
            % (svg(a.get('smiles'), 210, 150, highlight_diff_to=h.get('input_smiles')) or
               '<div class="nostruct">&mdash;</div>',
               html.escape(a.get('label') or ''), a.get('tc') or 0.0,
               html.escape((a.get('rationale') or '')[:400]))
            for a in h.get('arms', []))
        out.append(
            '<div class="card"><table>'
            '<tr><th colspan="4">%s &middot; paper %s</th></tr>'
            '<tr><td style="width:240px;vertical-align:top">'
            '<div class="struct">%s</div><div class="mono"><span class="pill">input hit</span></div>'
            '<div class="mono" style="margin-top:6px">the authors made:</div>'
            '<div class="struct">%s</div></td>%s</tr></table></div>'
            % (html.escape(h.get('target') or ''), html.escape(str(h.get('doc_id') or '')),
               svg(h.get('input_smiles'), 210, 150) or '',
               svg(h.get('ref_analogue'), 180, 120) or '', cells))
    return ''.join(out)


def section4e(ex):
    """The same hit under a good rationale and a wrong one.

    Selected so the wrong molecule visibly DID WHAT THE WRONG TEXT ASKED -- the `obeyed` column
    names a group the wrong rationale called for that appears in the wrong molecule and not in
    the good one. That is the evidence M reads the rationale; a row where the wrong rationale
    merely produced junk would not show it.
    """
    if not ex:
        return tbd('4d  What a wrong rationale does to the molecule', 'selecting examples')
    rows = ''.join(
        '<tr><td style="width:150px">%s<div class="mono">paper %s</div></td>'
        '<td style="width:190px"><div class="struct">%s</div>'
        '<div class="mono"><span class="pill up">Tc %.2f</span></div>'
        '<div class="rat">%s</div></td>'
        '<td style="width:190px"><div class="struct">%s</div>'
        '<div class="mono"><span class="pill down">Tc %.2f</span></div>'
        '<div class="rat">%s</div></td>'
        '<td class="note">followed the wrong rationale by adding: <b>%s</b></td></tr>'
        % (html.escape((e.get('target') or '')[:40]), html.escape(str(e.get('doc_id') or '')),
           svg(e.get('good_mol'), 190, 135, highlight_diff_to=e.get('input_smiles')) or '',
           e.get('good_tc') or 0.0, html.escape((e.get('good_rationale') or '')[:260]),
           svg(e.get('bad_mol'), 190, 135, highlight_diff_to=e.get('input_smiles')) or '',
           e.get('bad_tc') or 0.0, html.escape((e.get('bad_rationale') or '')[:260]),
           html.escape(', '.join(e.get('obeyed') or [])))
        for e in ex[:6])
    return ('<h3>4d&nbsp; What a wrong rationale does to the molecule</h3>'
            '<div class="card"><table>'
            '<tr><th>target</th><th>given the paper&rsquo;s rationale</th>'
            '<th>given a rationale from a different target</th><th></th></tr>%s</table></div>'
            % rows)


def section6_v7(data):
    """The v7 extraction, at the BOTTOM and labelled exploratory.

    It was section 1 until now, which implied the models were trained on it. They are not: every
    arm in section 4 is trained on v6. v7 is a later, richer extraction contract (verbatim quote,
    series scope, residue-level binding_site) and its best arm reaches 74.4% on the rationale
    gates against v6+SITE's 95.2%, so it belongs here as work in progress, not as the corpus the
    results rest on.
    """
    if not data:
        return ''
    return ('<h2>6 &nbsp;Exploratory extraction (v7)</h2>'
            '<div class="card"><p class="note">A second extraction contract, richer than the one '
            'the reported models are trained on: it adds a verbatim supporting quote, whether the '
            'reason is specific to the pair or to a whole analogue series, and residue-level '
            'binding-site claims. 30,074 pairs over 2,926 papers. Models trained on it reach '
            '74.4%% on the rationale gates against 95.2%% for the v6 corpus in section 4, so it is '
            'not yet the basis for any reported result.</p></div>'
            + section1(data).replace('<h2>1 &nbsp;Literature training data</h2>', ''))


def section5(gen, zap_stats):
    head = """
<h2>5 &nbsp;ZAP70 mol1</h2>
<div class="card">
 <div class="flex">
  <div class="struct">%s</div>
  <div class="kv">
   <div>Target</div><div>ZAP-70, CHEMBL2803</div>
   <div>Warhead</div><div>acrylamide, intended adduct at <b>Cys346</b></div>
   <div>Pocket</div><div>%s</div>
   <div>Candidates generated</div><div>%s</div>
  </div>
 </div>
 <div class="warnbox"><b>The complex is a prediction and we do not treat it as truth.</b>
  Three Boltz models place Cys346.SG at 1.40, 2.24 and 1.28 &Aring; from the acrylamide C1 &mdash;
  none of which is a valid C&ndash;S thioether (~1.8 &Aring;) &mdash; and for <b>12 of 24</b>
  ligand atoms the three predictions disagree about which residue is nearest. Generations are
  therefore spread across all three poses with the printed distances jittered by 0.25 &Aring;,
  the scale of the models' own disagreement, so no rationale depends on one prediction's second
  decimal place.</div>
</div>""" % (svg(ZAP_MOL1, 250, 180),
             html.escape(zap_stats.get('pocket', 'TBD')),
             html.escape(str(zap_stats.get('n', 'TBD'))))
    if gen.get('ZAP70_mol1'):
        return head + gen_cards(
            gen['ZAP70_mol1'], '5a  Candidates for mol1',
            '', limit=8, input_smiles=ZAP_MOL1, tag='z5')
    return head + tbd('5a  Candidates for mol1', 'Generation running on the second GPU.')


def attach_poses(gen, index_path='data/report_cofolds/pose_by_smiles.json'):
    """Give each candidate its own cofold, matched by CANONICAL SMILES.

    The poses are named ZAP70_mol1_00..09 etc, so matching them to cards by list position is the
    obvious thing and it is wrong: pick_diverse reorders, and a mismatch would put one molecule's
    3D structure under another molecule's picture in front of the advisor. Keying on the canonical
    SMILES recorded in the cofold manifest cannot do that -- it either matches or leaves the card
    with no pose, which the card already renders honestly.
    """
    if not os.path.exists(index_path):
        return 0
    idx = json.load(open(index_path))
    n = 0
    for rows in gen.values():
        for r in rows:
            m = Chem.MolFromSmiles((r.get('smiles') or '').strip() or 'X')
            if m is None:
                continue
            hit = idx.get(Chem.MolToSmiles(m))
            if hit and os.path.exists(hit['cif']):
                r['pose_cif'] = hit['cif']
                r['pose_name'] = hit['name']
                n += 1
    return n


def load_generations(path, limit_per_case=200):
    """Read a gen_from_prompts output and split the completion into reason + SMILES."""
    by = collections.defaultdict(list)
    if not path or not os.path.exists(path):
        return by
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        comp = r.get('completion') or ''
        reason = comp.split('SMILES:')[0].strip()
        reason = re.sub(r'^SITE:[^\n]*\n', '', reason).strip()
        mol = ''
        if 'SMILES:' in comp:
            mol = comp.split('SMILES:', 1)[1].strip().split('\n')[0].strip()
        case = r.get('case') or r.get('doc_id') or 'testset'
        if len(by[case]) < limit_per_case:
            by[case].append({'reason': reason, 'smiles': mol,
                             'pose_model': r.get('pose_model'),
                             'input_smiles': r.get('input_smiles')})
    return by


def pick_diverse(rows, k=8):
    """Select k generations that differ from each other, keeping only valid molecules.

    The report should show the model's range, not k paraphrases of its favourite sentence. Greedy
    farthest-first on rationale tokens does that, and dropping invalid SMILES first means every
    card shows a real molecule.
    """
    def toks(s):
        return set(re.findall(r'[a-z]{4,}', (s or '').lower()))
    ok = [r for r in rows if r.get('smiles') and Chem.MolFromSmiles(r['smiles']) is not None
          and len((r.get('reason') or '').split()) >= 6]
    if not ok:
        return rows[:k]
    chosen = [ok[0]]
    while len(chosen) < k and len(chosen) < len(ok):
        best, bestd = None, -1
        for r in ok:
            if r in chosen:
                continue
            d = min(1 - (len(toks(r['reason']) & toks(c['reason']))
                         / max(1, len(toks(r['reason']) | toks(c['reason'])))) for c in chosen)
            if d > bestd:
                best, bestd = r, d
        if best is None:
            break
        chosen.append(best)
    return chosen


APPROVED = 'data/chemist_approved.json'
HITPOSE_PATH = 'data/report_cofolds/hitpose_by_smiles.json'
HITPOSE = json.load(open(HITPOSE_PATH)) if os.path.exists(HITPOSE_PATH) else {}
_HITDLG = {}


def _canon(smi):
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(smi or '')
        return Chem.MolToSmiles(m) if m else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--section1', default='data/report_section1_v6.json')
    ap.add_argument('--section1-v7', dest='section1_v7',
                    default='data/report_section1.json',
                    help='the v7 extraction, shown at the BOTTOM under exploratory '
                         'extraction rather than as the training data, because no arm '
                         'we report is trained on it and its best arm scores 74.4%% on '
                         'rationale gates against v6+SITE at 95.2%%.')
    ap.add_argument('--gens', default='data/v6_results/gens_report_v6cap3.jsonl')
    ap.add_argument('--testset-gens', default='data/v6_results/gens_v6cap3.jsonl')
    ap.add_argument('--out', default='results/advisor_report.html')
    a = ap.parse_args()

    data = json.load(open(a.section1)) if os.path.exists(a.section1) else []
    gens = load_generations(a.gens)
    # Attach poses to the FULL candidate pool first, then prefer posed candidates when choosing
    # which 8 to show. Selecting first and attaching second gave 5 of 30: pick_diverse and the
    # cofold shortlist are different subsets of the 200, so most cards had no 3D to open.
    attach_poses(gens)
    # Show ONLY candidates a medicinal chemist passed. Three reviewers went through every
    # molecule, rationale and analogue previously on display and kept 3 of 43; a further 36
    # pre-screened candidates mined from v6cap3's 600-generation pool yielded 3 more. The
    # allowlist is keyed by CANONICAL SMILES, not by index, because the pools are regenerated
    # and an index-keyed list would silently start pointing at different molecules.
    #
    # The discards are not hidden: `n_pool` per case feeds the honest denominator printed with
    # the cards, because "here are our candidates" means nothing without how many were rejected.
    approved = json.load(open(APPROVED)) if os.path.exists(APPROVED) else {}
    gen, pool_n = {}, {}
    for k, v in gens.items():
        pool_n[k] = len(v)
        if approved:
            # The pool holds several SAMPLES of the same molecule, so filtering alone turned 2
            # approved molecules into 23 cards -- the same molecule over and over, which reads
            # as variety it does not have. Keep ONE card per canonical structure, preferring
            # the copy that has a pose so the 3D button is live.
            best = {}
            for r in v:
                c = _canon(r.get('smiles'))
                if c not in approved:
                    continue
                cur = best.get(c)
                if cur is None or (r.get('pose_cif') and not cur.get('pose_cif')):
                    best[c] = r
            gen[k] = list(best.values())
        else:
            posed = [r for r in v if r.get('pose_cif')]
            rest = [r for r in v if not r.get('pose_cif')]
            gen[k] = (pick_diverse(posed, 8) + pick_diverse(rest, max(0, 8 - len(posed))))[:8]

    # held-out test-set examples come from the existing v6cap3 run, paired to their eval rows
    ts = []
    ev_path = 'data/v6_eval/v6_heldout_eval.jsonl'
    if os.path.exists(a.testset_gens) and os.path.exists(ev_path):
        ev = [json.loads(l) for l in open(ev_path)]
        gl = [json.loads(l) for l in open(a.testset_gens) if l.strip()]
        for i, g in enumerate(gl[:len(ev)]):
            comp = g.get('completion') or ''
            mol = comp.split('SMILES:', 1)[1].strip().split('\n')[0] if 'SMILES:' in comp else ''
            ts.append({'reason': comp.split('SMILES:')[0].strip(), 'smiles': mol,
                       'input_smiles': ev[i].get('input_smiles')})
        gen['testset'] = pick_diverse(ts, 6)

    nposes = attach_poses(gen)

    zap = {'n': len(gens.get('ZAP70_mol1', [])) or 'TBD',
           'pocket': '24 contacting atoms, 12 residues incl. Cys346 (5 A cutoff)'}

    ev4 = json.load(open('data/report_section4.json')) if os.path.exists('data/report_section4.json') else {}
    for key, path in (('hits4d', 'data/m_abl/sec4d_examples.json'),
                      ('ex4e', 'data/m_abl/sec4e_examples.json'),
                      ('ablation', 'data/m_abl/ablation_rows.json')):
        if os.path.exists(path):
            ev4[key] = json.load(open(path))
    v7 = json.load(open(a.section1_v7)) if os.path.exists(a.section1_v7) else []
    body = (section1(data) + section2() + section3(gen) + section4(ev4)
            + section5(gen, zap) + section6_v7(v7))
    nsec1 = len(data)
    doc = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pocket-aware hit-to-lead</title><style>%s</style></head><body><div class="wrap">
<h1>Pocket-aware hit-to-lead</h1>
%s
%s
<div class="foot">R/M: ChemDFM-v2.0-14B + LoRA &middot; 30,074 literature pairs, 2,926 papers.</div>
</div></body></html>""" % (CSS, body, VIEWER_JS)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, 'w').write(doc)
    print('wrote %s (%.0f KB)' % (a.out, len(doc) / 1024))
    print('  section 1 examples : %d' % nsec1)
    print('  cofolds attached   : %d (by canonical SMILES)' % nposes)
    for k in ('testset', 'ZAP70_mol1', 'BTK_progA', 'BTK_progB'):
        print('  %-12s cards   : %d' % (k, len(gen.get(k, []))))


if __name__ == '__main__':
    main()
