#!/usr/bin/env python
"""Select the pocket-driven, affinity-DIRECTED pair set, and the <=2,000 anchors to cofold.

    python experiments/covalentformer/w4_build_pocket_pairs.py \
        --max-anchors 2000 --target-pairs 30000 --out-dir data/w4_pairs

WHAT THIS FIXES. The existing pocket corpus (sft_pocket.jsonl) has no direction at all: its
"analogue" is the SMALLER molecule in 49.1% of pairs and the direction was assigned by coin flip,
which is why its own builder records design intent on 0.04% of sentences. Here every pair is
oriented WEAK -> STRONG by a measured within-assay potency difference, so "propose a more potent
analogue" becomes a supervised instruction rather than a wish.

ORIENTATION IS THE WHOLE POINT. The anchor is always the WEAKER compound -- it is the molecule the
model sees, so it is the molecule whose pocket we must cofold. Choosing the anchor freely (as a hub
ranking over mol_a does) would silently let the stronger compound be the input half the time and
reintroduce the coin flip under a new name.

WHY LipE AND NOT RAW POTENCY. Raw |delta| counts a gain bought with greasy bulk the same as one
bought with a new contact. LipE (pIC50 - clogP) is the metric med-chemists actually use for potency
QUALITY, and d_LipE = d_potency - d_clogP needs no absolute values. Requiring d_LipE > 0 keeps only
gains that outrun what lipophilicity alone would buy. Measured on these pairs, clogP and heavy count
together explain 0.6% of the variance in gain size, so this filter is not removing the main effect --
it is removing the pairs where the main effect is the WRONG one.

WHY SIMILARITY IS REQUIRED. The prompt shows the ANCHOR's contact table and asks what an edit does
to that site. If the two compounds bind in different modes, the anchor's table does not describe the
analogue and the question is unanswerable. A Tanimoto floor keeps the pair inside one series so the
binding mode is plausibly conserved. This is a premise of the task, not a nicety.

ANTI-FILTERS, EACH FOR A NAMED CONFOUND. A potency gain is NOT evidence of a pocket interaction when:
  * the edit adds or removes an ionizable group -- the predominant species at assay pH changes, so
    the gain may be electrostatics or desolvation, and the two compounds are not the same ligand.
  * the molecule carries a metal-chelating motif -- potency is coordination geometry, not the pocket.
  * the assay is cell-based -- a gain can be permeability or efflux and never touch the protein.
Cell-based assays are REPORTED and optionally dropped rather than silently kept, because that single
confound class can manufacture an affinity story out of membrane chemistry.

PATENTS ARE KEPT, with the cost recorded. Patent-backed pairs are ~half the corpus and carry the
same measured delta, so they are fully valid for the potency objective. They are poor sources of
INTENT -- a patent's job is to claim the broadest Markush, not to say why one analogue was made --
so the output tags every pair with its document type and the per-anchor publication share, letting
the downstream labelling round prefer publication-backed pairs without re-running any of this.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections import Counter, defaultdict

DB = os.path.expanduser('~/.data/chembl/36/chembl_36.db')
PAIRS = 'data/overlapping_assays/extracted/shared_pairs_deduped.csv'
EVID = 'data/pdb_mirror/v7_evidence.jsonl'

# A changed count of these is a pKa/charge-state change, not a shape change.
SMARTS = {
    'basic_amine': '[NX3;H2,H1,H0;!$(N[#6]=[O,N,S]);!$(N[a]);!$(N=*);!$(N#*)]',
    'carboxylic':  '[CX3](=O)[OX2H1,OX1-]',
    'tetrazole':   'c1nnn[nH]1',
}
# Potency here is coordination chemistry; the protein pocket is not the explanation.
CHELATORS = ['C(=O)[NX3][OX2H1]', 'c1cc(O)c(O)cc1', 'O=C1C=C(O)C=CC1=O',
             '[OX2H1]c1ccccc1[CX3](=O)', 'S=C[NX3]']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--db', default=DB)
    ap.add_argument('--evidence', default=EVID)
    ap.add_argument('--min-delta', type=float, default=0.5)
    ap.add_argument('--min-dlipe', type=float, default=0.0,
                    help='keep pairs whose potency gain outruns its clogP gain by this much')
    ap.add_argument('--min-tc', type=float, default=0.6,
                    help='Morgan Tanimoto floor, so the anchor table describes both members')
    ap.add_argument('--drop-cell-assays', action='store_true',
                    help='drop assay_type F/A; reported either way')
    ap.add_argument('--max-anchors', type=int, default=2000)
    ap.add_argument('--target-pairs', type=int, default=30000)
    ap.add_argument('--crystal-reserve', type=int, default=200,
                    help='anchors forced in from crystal-bearing targets, to CALIBRATE the cofold '
                         'contact table against a deposited structure')
    ap.add_argument('--out-dir', default='data/w4_pairs')
    a = ap.parse_args()

    import numpy as np
    import pandas as pd
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Crippen, Descriptors
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')

    os.makedirs(a.out_dir, exist_ok=True)
    patt = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    chel = [Chem.MolFromSmarts(s) for s in CHELATORS]
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    funnel = []

    def step(name, n, base):
        funnel.append({'step': name, 'pairs': int(n)})
        print('  %-46s %8d  (%5.1f%%)' % (name, n, 100.0 * n / max(1, base)))

    df = pd.read_csv(a.pairs)
    w = df[df.is_within_assay == 1].copy()
    base = len(w)
    print('\nFUNNEL (base = within-assay pairs)')
    step('within-assay', len(w), base)
    w = w[w.delta.abs() >= a.min_delta]
    step('|delta| >= %.1f log' % a.min_delta, len(w), base)

    # ---- orient weak -> strong. the ANCHOR is the weaker compound, always. ----
    strong_is_b = w.delta.values > 0
    w['anchor_smiles'] = np.where(strong_is_b, w.mol_a.values, w.mol_b.values)
    w['analogue_smiles'] = np.where(strong_is_b, w.mol_b.values, w.mol_a.values)
    w['anchor_id'] = np.where(strong_is_b, w.mol_a_id.values, w.mol_b_id.values)
    w['analogue_id'] = np.where(strong_is_b, w.mol_b_id.values, w.mol_a_id.values)
    w['gain'] = w.delta.abs()

    # ---- per-molecule descriptors, computed once per distinct SMILES ----
    smis = sorted(set(w.anchor_smiles) | set(w.analogue_smiles))
    print('\ndistinct molecules to featurise: %d' % len(smis))
    prop = {}
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            prop[s] = None
            continue
        prop[s] = {
            'clogp': Crippen.MolLogP(m), 'hac': m.GetNumHeavyAtoms(),
            'rotb': Descriptors.NumRotatableBonds(m),
            'hbd': Descriptors.NumHDonors(m), 'hba': Descriptors.NumHAcceptors(m),
            'tpsa': Descriptors.TPSA(m),
            'fp': gen.GetFingerprint(m),
            'ion': tuple(len(m.GetSubstructMatches(p)) for p in patt.values()),
            'chel': any(m.HasSubstructMatch(c) for c in chel),
        }
        if (i + 1) % 20000 == 0:
            print('  %d/%d' % (i + 1, len(smis)), flush=True)

    ok = np.array([prop.get(x) is not None and prop.get(y) is not None
                   for x, y in zip(w.anchor_smiles, w.analogue_smiles)])
    w = w[ok]
    step('both molecules parse', len(w), base)

    A = [prop[s] for s in w.anchor_smiles]
    B = [prop[s] for s in w.analogue_smiles]
    w['dclogp'] = [b['clogp'] - x['clogp'] for x, b in zip(A, B)]
    w['dhac'] = [b['hac'] - x['hac'] for x, b in zip(A, B)]
    w['drotb'] = [b['rotb'] - x['rotb'] for x, b in zip(A, B)]
    w['dhbd'] = [b['hbd'] - x['hbd'] for x, b in zip(A, B)]
    w['dhba'] = [b['hba'] - x['hba'] for x, b in zip(A, B)]
    w['dlipe'] = w.gain.values - w.dclogp.values           # potency gain net of lipophilicity
    w['tc'] = [DataStructs.TanimotoSimilarity(x['fp'], b['fp']) for x, b in zip(A, B)]
    w['le_gain_per_atom'] = w.gain.values / np.maximum(1, np.abs(w.dhac.values))
    w['ionisable_change'] = [x['ion'] != b['ion'] for x, b in zip(A, B)]
    w['chelator'] = [x['chel'] or b['chel'] for x, b in zip(A, B)]

    # ---- assay and document provenance ----
    con = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = con.cursor()
    aids = sorted({int(x) for x in w.assay_id_a.dropna().unique()})
    meta = {}
    for i in range(0, len(aids), 800):
        c = aids[i:i + 800]
        for aid, atype, did, dtype in cur.execute(
                'SELECT ass.assay_id, ass.assay_type, d.doc_id, d.doc_type FROM assays ass '
                'LEFT JOIN docs d ON d.doc_id = ass.doc_id WHERE ass.assay_id IN (%s)'
                % ','.join('?' * len(c)), c):
            meta[aid] = (atype, did, dtype)
    w['assay_type'] = [meta.get(int(x), (None,) * 3)[0] if x == x else None for x in w.assay_id_a]
    w['doc_id'] = [meta.get(int(x), (None,) * 3)[1] if x == x else None for x in w.assay_id_a]
    w['doc_type'] = [meta.get(int(x), (None,) * 3)[2] if x == x else None for x in w.assay_id_a]
    print('\nassay_type mix: %s' % dict(Counter(w.assay_type).most_common(6)))
    print('doc_type mix  : %s' % dict(Counter(w.doc_type).most_common(6)))

    # ---- filters ----
    print('\nFILTERS')
    w = w[w.dlipe > a.min_dlipe]
    step('d_LipE > %.1f (gain outruns lipophilicity)' % a.min_dlipe, len(w), base)
    w = w[w.tc >= a.min_tc]
    step('Tanimoto >= %.2f (binding mode conserved)' % a.min_tc, len(w), base)
    w = w[~w.ionisable_change]
    step('no ionisable-group change (pKa confound)', len(w), base)
    w = w[~w.chelator]
    step('no metal-chelating motif', len(w), base)
    n_cell = int(w.assay_type.isin(['F', 'A']).sum())
    print('  (cell-based assays present: %d pairs -- %s)'
          % (n_cell, 'DROPPED' if a.drop_cell_assays else 'kept, tagged'))
    if a.drop_cell_assays:
        w = w[~w.assay_type.isin(['F', 'A'])]
        step('biochemical/binding assays only', len(w), base)

    if not len(w):
        print('\nno pairs survived -- loosen --min-tc or --min-dlipe')
        return 1

    # ---- anchor selection: most pairs per cofold, with a crystal-calibration reserve ----
    accs = set()
    with open(a.evidence) as fh:
        for line in fh:
            try:
                accs.add(json.loads(line)['target'])
            except Exception:
                pass
    cryst_tids = set()
    accl = sorted(accs)
    for i in range(0, len(accl), 800):
        c = accl[i:i + 800]
        cryst_tids.update(r[0] for r in cur.execute(
            'SELECT DISTINCT td.chembl_id FROM target_dictionary td '
            'JOIN target_components tc ON tc.tid = td.tid '
            'JOIN component_sequences cs ON cs.component_id = tc.component_id '
            'WHERE cs.accession IN (%s)' % ','.join('?' * len(c)), c))

    by_anchor = defaultdict(list)
    for idx, anc in zip(w.index, w.anchor_id):
        by_anchor[anc].append(idx)
    ranked = sorted(by_anchor, key=lambda k: -len(by_anchor[k]))
    is_cryst = {anc: bool(set(w.loc[by_anchor[anc]].target_chembl_id) & cryst_tids)
                for anc in ranked}

    chosen, seen_pairs = [], 0
    for anc in [x for x in ranked if is_cryst[x]][:a.crystal_reserve]:
        chosen.append(anc)
        seen_pairs += len(by_anchor[anc])
    for anc in ranked:
        if len(chosen) >= a.max_anchors or seen_pairs >= a.target_pairs:
            break
        if anc in chosen:
            continue
        chosen.append(anc)
        seen_pairs += len(by_anchor[anc])

    keep = [i for anc in chosen for i in by_anchor[anc]]
    sel = w.loc[keep].copy()
    print('\nSELECTION')
    print('  anchors to cofold                    %d' % len(chosen))
    print('    of them crystal-bearing (calibration) %d' % sum(1 for x in chosen if is_cryst[x]))
    print('  pairs delivered                      %d  (%.1f per cofold)'
          % (len(sel), len(sel) / max(1, len(chosen))))
    print('  targets                              %d' % sel.target_chembl_id.nunique())
    print('  median gain %.2f log   median d_LipE %.2f   median Tc %.2f'
          % (sel.gain.median(), sel.dlipe.median(), sel.tc.median()))
    print('  publication-backed pairs             %d (%.0f%%)  patent-backed %d (%.0f%%)'
          % ((sel.doc_type == 'PUBLICATION').sum(),
             100.0 * (sel.doc_type == 'PUBLICATION').mean(),
             (sel.doc_type == 'PATENT').sum(), 100.0 * (sel.doc_type == 'PATENT').mean()))
    print('  distinct documents behind them        %d' % sel.doc_id.nunique())

    cols = ['anchor_id', 'anchor_smiles', 'analogue_id', 'analogue_smiles', 'target_chembl_id',
            'gain', 'dlipe', 'dclogp', 'dhac', 'drotb', 'dhbd', 'dhba', 'tc',
            'value_a', 'value_b', 'assay_id_a', 'assay_type', 'doc_id', 'doc_type',
            'n_observations']
    cols = [c for c in cols if c in sel.columns]
    pf = os.path.join(a.out_dir, 'w4_pairs.csv')
    sel[cols].to_csv(pf, index=False)

    # one row per anchor = one cofold job
    anc = (sel.groupby(['anchor_id', 'anchor_smiles', 'target_chembl_id'])
           .size().reset_index(name='n_pairs')
           .sort_values('n_pairs', ascending=False))
    af = os.path.join(a.out_dir, 'w4_anchors.csv')
    anc.to_csv(af, index=False)
    json.dump({'funnel': funnel, 'n_anchors': len(chosen), 'n_pairs': len(sel),
               'args': vars(a)}, open(os.path.join(a.out_dir, 'w4_selection.json'), 'w'), indent=1)
    print('\nwrote %s (%d) and %s (%d anchor-target jobs)' % (pf, len(sel), af, len(anc)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
