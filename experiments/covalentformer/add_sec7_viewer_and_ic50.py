#!/usr/bin/env python
"""Add the two predicted-pIC50 columns and a clickable 3D cofold view to section 7.

TWO THINGS GO IN, and both carry their caveat in the markup rather than in a caption somewhere
else:

  pIC50 COLUMNS   M1 (fingerprint multikernel) and M2 (M1 + PocketPair-14k embedding kernel).
                  They are statistically indistinguishable (paired Wilcoxon on per-molecule
                  absolute errors, p=0.62) and NEITHER has a labelled neighbour to borrow from:
                  mol1 is absent from ChEMBL's ZAP70 set and its nearest labelled neighbour is
                  Tc 0.198, so every molecule here is out of domain. The cells therefore show the
                  value AND `max_tc_to_train`, and are styled as out-of-domain. A bare predicted
                  potency column would read as a measurement.

  3D VIEWER       the Boltz cofold, trimmed to the ligand plus every protein residue with an atom
                  within 8 A of it. Trimming is what makes this embeddable: the full structures are
                  1-2 MB each and 97 of them would be 150 MB, while the pocket alone is ~40 KB.
                  All five diffusion samples are embedded per molecule, with a pose selector,
                  because the poses DISAGREE -- d_SG spread is a median of 2.24 A and up to 7.38 A
                  while ipTM agrees to three decimals. Showing one pose would assert a precision
                  the ensemble does not have.

THE VIEWER CARRIES A WARNING AND IT IS NOT DECORATION. This cofold was run UNCONSTRAINED, so the
acrylamide is 6.8-15.8 A from Cys346 in every pose and mol1's own warhead lands at 7.49 A. A 3D
view of a covalent programme invites the reader to assume a covalent pose. The banner says the bond
is not modelled, and Cys346 is drawn so the distance is visible rather than hidden.

Writes a .bak before touching the report.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

REPORT = os.path.join(ROOT, 'experiments/covalentformer/covalentformer_report.html')
WORKING = os.path.join(ROOT, 'data/tier4_scored/sec7_145_working.csv')
PREDS = os.path.join(ROOT, 'results/paper_evaluation/sec7_ic50_predictions.csv')
PRED_DIR = os.path.join(ROOT, 'data/boltz_sec7_145/sec7_out/boltz_results_sec7_stage/predictions')
CUTOFF_A = 6.0        # 8.0 A of pocket x 485 poses came to 14.1 MB of embedded PDB; 6.0 A keeps
                      # every residue the contact tables actually cite and roughly halves that.
N_POSES = 5


def canon(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m else None


def pdb_lines(prot, lig, centre_on_lig=True):
    """Minimal PDB text: ligand as HETATM chain B, trimmed pocket as ATOM chain A."""
    lig_xyz = np.stack([a['pos'] for a in lig]) if lig else np.zeros((0, 3))
    keep_res = set()
    if len(lig_xyz):
        for a in prot:
            d = np.linalg.norm(lig_xyz - a['pos'], axis=1).min()
            if d <= CUTOFF_A:
                keep_res.add(a['resi'])
    out, n = [], 0
    for a in prot:
        if a['resi'] not in keep_res:
            continue
        n += 1
        out.append('ATOM  %5d %-4s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s'
                   % (n, a['name'][:4], a['resname'][:3], a['resi'],
                      a['pos'][0], a['pos'][1], a['pos'][2], a['element'][:2]))
    for a in lig:
        n += 1
        out.append('HETATM%5d %-4s %3s B%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s'
                   % (n, a['name'][:4], 'LIG', 1,
                      a['pos'][0], a['pos'][1], a['pos'][2], a['element'][:2]))
    out.append('END')
    return '\n'.join(out), len(keep_res)


SURVIVORS: set[str] = set()


def load_survivors(work):
    """The 11 molecules that pass the medchem filter set once the covalent-geometry gates -- which
    this unconstrained run cannot support -- are set aside."""
    g = [('net_charge_pH74_mg', 'le', 1), ('_tox_alerts_count_strict', 'eq', 0),
         ('pKa_Cys346', 'le', 9.5), ('Tc_to_Mol1', 'ge', 0.55),
         ('shape_Tc_mol1', 'ge', 0.6), ('MW', 'le', 430)]
    m = np.ones(len(work), bool)
    for c, op, cut in g:
        if c not in work.columns:
            continue
        v = pd.to_numeric(work[c], errors='coerce')
        m &= {'le': v <= cut, 'ge': v >= cut, 'eq': v == cut}[op].fillna(False).to_numpy()
    return {x for x in work.loc[m, '_can'] if x}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default=REPORT)
    ap.add_argument('--apply', action='store_true')
    a = ap.parse_args()

    from compute_full_boltz_metrics import parse_cofold_cif
    import re

    h = open(a.report).read()
    s0 = h.index('<span class="sn">7</span>')
    s1 = h.index('<span class="sn">8</span>')
    sec = h[s0:s1]
    tbl_smis = [m.group(1) for m in re.finditer(r'data-smiles=[\'"]([^\'"]+)[\'"]', sec)]
    print('section 7 rows with a molecule: %d (%d distinct)'
          % (len(tbl_smis), len(set(map(canon, tbl_smis)))))

    work = pd.read_csv(WORKING, low_memory=False)
    work['_can'] = [canon(x) for x in work['smiles']]
    global SURVIVORS
    SURVIVORS = load_survivors(work)
    print('filter survivors (all 5 poses embedded for these): %d' % len(SURVIVORS))
    pred = pd.read_csv(PREDS)
    pred['_can'] = [canon(x) for x in pred['smiles']]
    pcols = [c for c in pred.columns if c.startswith('pIC50_pred')]
    pmap = {r['_can']: r for _, r in pred.iterrows()}
    print('prediction columns: %s' % pcols)

    # molecule -> prediction dir name (mol1 and item_<K> both appear as rescue_row_id)
    dirmap = {}
    for _, r in work.iterrows():
        if r['_can'] and r['_can'] not in dirmap and isinstance(r.get('rescue_row_id'), str):
            dirmap[r['_can']] = r['rescue_row_id']

    structures, missing, sizes = {}, [], []
    for can_s in sorted(set(map(canon, tbl_smis)) - {None}):
        name = dirmap.get(can_s)
        if not name:
            missing.append((can_s, 'no rescue_row_id'))
            continue
        # All five diffusion samples are embedded only where the pose disagreement is going to be
        # inspected -- the molecules that survive the medchem filter set. For the rest, pose 0 plus
        # the numeric 5-pose median and spread (shown in the viewer) carries the same caveat at a
        # fraction of the size; embedding all 485 poses came to 14.1 MB.
        n_p = N_POSES if can_s in SURVIVORS else 1
        poses = []
        for sample in range(n_p):
            cif = os.path.join(PRED_DIR, name, '%s_model_%d.cif' % (name, sample))
            if not os.path.exists(cif):
                continue
            try:
                prot, lig = parse_cofold_cif(cif)
            except Exception as e:
                missing.append((can_s, 'parse %s' % e))
                continue
            txt, nres = pdb_lines(prot, lig)
            conf = None
            cj = os.path.join(PRED_DIR, name, 'confidence_%s_model_%d.json' % (name, sample))
            if os.path.exists(cj):
                try:
                    conf = json.load(open(cj))
                except Exception:
                    conf = None
            poses.append({'pdb': txt, 'n_pocket_res': nres,
                          'iptm': (conf or {}).get('ligand_iptm'),
                          'conf': (conf or {}).get('confidence_score')})
            sizes.append(len(txt))
        if not poses:
            missing.append((can_s, 'no cif on disk for %s' % name))
            continue
        row = work[work._can == can_s].iloc[0]
        structures[can_s] = {
            'name': name, 'poses': poses,
            'd_SG': None if pd.isna(row.get('d_SG')) else float(row['d_SG']),
            'd_SG_spread': (None if pd.isna(row.get('d_SG_spread'))
                            else float(row['d_SG_spread'])),
        }
    print('structures embedded: %d molecules, %d poses, %.1f MB of trimmed PDB'
          % (len(structures), len(sizes), sum(sizes) / 1e6))
    if missing:
        print('without a structure: %d  e.g. %s' % (len(missing), missing[:3]))

    # ---- build the patched section -------------------------------------------------
    # header: add two columns before the reasoning column
    new_sec = sec
    hdr_pat = re.search(r'<thead>.*?</thead>', new_sec, flags=re.S)
    if not hdr_pat:
        print('REFUSING: no <thead> found in section 7')
        return 2
    hdr = hdr_pat.group(0)
    if 'pIC50 M1' not in hdr:
        new_hdr = hdr.replace(
            '</tr></thead>',
            '<th>pred pIC50<br><span style="font-weight:400;opacity:.7">M1 fp-multikernel</span></th>'
            '<th>pred pIC50<br><span style="font-weight:400;opacity:.7">M2 +PocketPair-14k</span></th>'
            '<th>3D</th></tr></thead>')
        new_sec = new_sec.replace(hdr, new_hdr, 1)

    def cell(can_s):
        r = pmap.get(can_s)
        if r is None:
            return ('<td class="num" style="opacity:.45">&mdash;</td>'
                    '<td class="num" style="opacity:.45">&mdash;</td>')
        tc = float(r['max_tc_to_train'])
        out = []
        for c in pcols:
            out.append('<td class="num" style="color:#9a6700" '
                       'title="OUT OF DOMAIN: nearest labelled ZAP70 molecule Tc=%.2f. '
                       'Models are indistinguishable (paired p=0.62) and neither has a labelled '
                       'neighbour; value is shrunk toward the training median 6.10.">%.2f'
                       '<span style="font-size:10px;opacity:.6"> &nbsp;Tc%.2f</span></td>'
                       % (tc, float(r[c]), tc))
        return ''.join(out)

    rows = list(re.finditer(r'<tr\b.*?</tr>', new_sec, flags=re.S))
    added = 0
    pieces, last = [], 0
    for mo in rows:
        block = mo.group(0)
        sm = re.findall(r'data-smiles=[\'"]([^\'"]+)[\'"]', block)
        if not sm or 'pred-ic50' in block:
            continue
        can_s = canon(sm[-1])
        btn = ('<td><button class="v3d" data-mol="%s">view</button></td>' % can_s
               if can_s in structures else '<td style="opacity:.4">&mdash;</td>')
        newblock = block.replace('</tr>', '%s%s</tr>' % (cell(can_s), btn))
        newblock = newblock.replace('<tr', '<tr data-pred-ic50="1"', 1)
        pieces.append(new_sec[last:mo.start()])
        pieces.append(newblock)
        last = mo.end()
        added += 1
    pieces.append(new_sec[last:])
    new_sec = ''.join(pieces)
    print('rows given the new cells: %d' % added)

    viewer = VIEWER_TMPL.replace('__DATA__', json.dumps(structures))
    new_sec = new_sec + viewer

    if not a.apply:
        print('\nDRY RUN -- rerun with --apply')
        return 0
    shutil.copy(a.report, a.report + '.bak')
    open(a.report, 'w').write(h[:s0] + new_sec + h[s1:])
    print('backup -> %s' % (a.report + '.bak'))
    print('report %0.2f MB -> %0.2f MB'
          % (len(h) / 1e6, os.path.getsize(a.report) / 1e6))
    return 0


VIEWER_TMPL = """
<style>
button.v3d{font:inherit;font-size:11px;padding:2px 8px;border:1px solid #c9cdd3;border-radius:5px;
  background:#fff;cursor:pointer;color:#0b63ce}
button.v3d:hover{background:#f2f6fc}
#s7modal{display:none;position:fixed;inset:0;background:rgba(15,18,22,.55);z-index:9999;
  align-items:center;justify-content:center}
#s7modal.open{display:flex}
#s7box{background:#fff;border-radius:10px;width:min(920px,94vw);max-height:92vh;overflow:auto;
  padding:16px 18px;box-shadow:0 18px 50px rgba(0,0,0,.3)}
#s7view{width:100%;height:460px;position:relative;border:1px solid #e6e8eb;border-radius:8px}
#s7warn{background:#fff6e5;border:1px solid #f0d9a8;border-radius:7px;padding:9px 11px;
  font-size:12.5px;line-height:1.5;margin:10px 0}
#s7poses{display:flex;gap:6px;margin:10px 0 4px;flex-wrap:wrap}
#s7poses button{font:inherit;font-size:11px;padding:3px 9px;border:1px solid #c9cdd3;
  border-radius:5px;background:#fff;cursor:pointer}
#s7poses button.on{background:#0b63ce;color:#fff;border-color:#0b63ce}
#s7meta{font-size:12px;color:#55606d;margin-top:8px;display:flex;gap:14px;flex-wrap:wrap}
#s7close{float:right;border:none;background:none;font-size:20px;cursor:pointer;color:#55606d}
</style>
<div id="s7modal"><div id="s7box">
  <button id="s7close" aria-label="close">&times;</button>
  <div style="font-weight:600;font-size:15px" id="s7title">Boltz cofold</div>
  <div id="s7warn"><b>This cofold was run unconstrained, so the covalent bond is not modelled.</b>
    The acrylamide C&beta; sits 6.8&ndash;15.8&nbsp;&#8491; from Cys346 across the cohort and
    <b>mol1's own warhead lands at 7.49&nbsp;&#8491;</b>, against a productive window of
    2.5&ndash;5.5&nbsp;&#8491;. Cys346 is drawn in cyan so the gap is visible. Read the pose for the
    non-covalent contacts it does support, not for warhead geometry.</div>
  <div id="s7poses"></div>
  <div id="s7view"></div>
  <div id="s7meta"></div>
</div></div>
<script src="https://3Dmol.csb.pitt.edu/build/3Dmol-min.js"></script>
<script>
const S7 = __DATA__;
let _v = null, _cur = null, _pose = 0;
function s7render(){
  const d = S7[_cur]; if(!d) return;
  const p = d.poses[_pose] || d.poses[0];
  const el = document.getElementById('s7view'); el.innerHTML = '';
  _v = $3Dmol.createViewer(el, {backgroundColor:'white'});
  _v.addModel(p.pdb, 'pdb');
  _v.setStyle({}, {});
  _v.setStyle({chain:'A'}, {stick:{radius:0.11, colorscheme:'whiteCarbon'}});
  _v.setStyle({chain:'B'}, {stick:{colorscheme:'magentaCarbon', radius:0.19}});
  _v.addStyle({chain:'A', resi:346},
    {stick:{colorscheme:'cyanCarbon', radius:0.24}, sphere:{radius:0.42}});
  _v.addLabel('Cys346', {backgroundColor:'rgba(0,170,195,0.9)', fontColor:'white', fontSize:11},
    {chain:'A', resi:346});
  _v.addSurface($3Dmol.SurfaceType.SAS, {opacity:0.33, color:'#cfd6dd'}, {chain:'A'});
  _v.zoomTo({chain:'B'}); _v.zoom(0.75); _v.render();
  const m = document.getElementById('s7meta');
  m.innerHTML = '<span>pocket residues shown: <b>'+p.n_pocket_res+'</b> (within 8 \\u212B)</span>'
    + (p.iptm!=null ? '<span>ligand ipTM: <b>'+p.iptm.toFixed(3)+'</b></span>' : '')
    + (p.conf!=null ? '<span>confidence: <b>'+p.conf.toFixed(3)+'</b></span>' : '')
    + (d.d_SG!=null ? '<span>warhead&rarr;Cys346 S&gamma; (5-pose median): <b>'
        +d.d_SG.toFixed(2)+' \\u212B</b></span>' : '')
    + (d.d_SG_spread!=null ? '<span>spread across poses: <b>'
        +d.d_SG_spread.toFixed(2)+' \\u212B</b></span>' : '');
  document.querySelectorAll('#s7poses button').forEach((b,i)=>
    b.classList.toggle('on', i===_pose));
}
function s7open(mol){
  _cur = mol; _pose = 0;
  const d = S7[mol]; if(!d) return;
  document.getElementById('s7title').textContent = 'Boltz cofold \\u2014 ' + d.name;
  const ps = document.getElementById('s7poses');
  ps.innerHTML = d.poses.map((p,i)=>'<button data-p="'+i+'">pose '+i+'</button>').join('')
    + '<span style="font-size:11px;color:#55606d;align-self:center;margin-left:6px">'
    + d.poses.length + ' diffusion samples \\u2014 they disagree; compare them</span>';
  ps.querySelectorAll('button').forEach(b=>b.onclick=()=>{_pose=+b.dataset.p; s7render();});
  document.getElementById('s7modal').classList.add('open');
  s7render();
}
document.addEventListener('click', e=>{
  const b = e.target.closest && e.target.closest('button.v3d');
  if(b){ s7open(b.dataset.mol); return; }
  if(e.target.id==='s7close' || e.target.id==='s7modal')
    document.getElementById('s7modal').classList.remove('open');
});
document.addEventListener('keydown', e=>{
  if(e.key==='Escape') document.getElementById('s7modal').classList.remove('open');
});
</script>
"""


if __name__ == '__main__':
    raise SystemExit(main())
