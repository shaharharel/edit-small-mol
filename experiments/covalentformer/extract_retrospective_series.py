#!/usr/bin/env python
"""W3 stage 1: carve ChEMBL into SAR series that can be split by publication year.

The question this sets up: given an EARLY member of a real medicinal-chemistry
series, does the model propose an analogue the series actually went on to make?

Why a year cutoff per SERIES rather than one global date. We do not know the
exact composition date of the SFT corpus, so a single global cutoff cannot be
defended. But `docs.year` gives a publication year per activity, so each series
can be split at its own internal cutoff. The claim then becomes "the late
members were published after the early ones", which is a property of the
literature and is true whatever our corpus contains. The corpus-leakage check
(stage 2) is what handles our side of it, and it runs BEFORE any scoring.

SERIES DEFINITION
    (target_chembl_id, Bemis-Murcko scaffold) with
      - >= MIN_MEMBERS distinct molecules carrying IC50/Ki on that target
      - assay confidence_score >= 8 (single protein, assigned)
      - a year span >= MIN_SPAN, and both sides of the cutoff non-empty

Scaffold, not doc_id, is the grouping key on purpose. A doc is a paper, and one
paper can contain several chemotypes while one chemotype runs across a decade of
papers; grouping by doc would both split series and merge unrelated ones.

STRATA
    covalent   >= COV_FRAC of members carry an electrophilic warhead. This is
               the stratum the covalentformer claim actually needs.
    kinase     everything else on a protein-kinase target: the control that says
               whether any retrospective hit rate is specific to covalents.

Nothing here scores or generates. It only emits the series and their splits, so
the generation step can be re-run without re-querying 30 GB.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB = os.path.join(ROOT, 'data/chembl_db/chembl/36/chembl_36.db')

# Electrophilic warheads. Deliberately broader than the acrylamide-only SMARTS
# the xTB module uses: here we are classifying a literature series, not locating
# a beta carbon to compute a Fukui index on.
WARHEADS = {
    'acrylamide':      '[CH2]=[CH]-[C](=O)-[N]',
    'chloroacetamide': '[Cl]-[CH2]-[C](=O)-[N]',
    'cyanoacrylamide': '[N]#[C]-[C]=[C]-[C](=O)-[N]',
    'vinylsulfonamide': '[CH2]=[CH]-[S](=O)(=O)-[N]',
    'propiolamide':    '[CH]#[C]-[C](=O)-[N]',
    'fluorosulfate':   '[F][S](=O)(=O)[O]',
    'epoxide_ketone':  '[C](=O)[CH1]1[O][CH2]1',
}


def _rd():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    return Chem, MurckoScaffold


def fetch_rows(db, min_conf=8):
    """One pass: every potency measurement on a single-protein assay, with its year.

    MIN(year) per (molecule, target) is taken in Python rather than SQL because a
    molecule's FIRST appearance is what dates it; a later paper re-measuring an
    old compound must not make it look late.
    """
    con = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
    con.execute('PRAGMA temp_store=MEMORY')
    q = """
    SELECT td.chembl_id              AS target_chembl_id,
           td.pref_name              AS target_name,
           md.chembl_id              AS mol_chembl_id,
           cs.canonical_smiles       AS smiles,
           d.year                    AS year,
           a.standard_type           AS stype,
           a.standard_value          AS sval
      FROM activities a
      JOIN assays s            ON a.assay_id = s.assay_id
      JOIN target_dictionary td ON s.tid = td.tid
      JOIN molecule_dictionary md ON a.molregno = md.molregno
      JOIN compound_structures cs ON md.molregno = cs.molregno
      JOIN docs d              ON a.doc_id = d.doc_id
     WHERE a.standard_type IN ('IC50','Ki')
       AND a.standard_units = 'nM'
       AND a.standard_value > 0
       AND a.standard_relation = '='
       AND s.confidence_score >= ?
       AND td.target_type = 'SINGLE PROTEIN'
       AND d.year IS NOT NULL
    """
    cur = con.execute(q, (min_conf,))
    while True:
        batch = cur.fetchmany(200_000)
        if not batch:
            break
        for r in batch:
            yield r
    con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-members', type=int, default=12)
    ap.add_argument('--min-span', type=int, default=4, help='years between first and last')
    ap.add_argument('--min-early', type=int, default=4)
    ap.add_argument('--min-late', type=int, default=4)
    ap.add_argument('--cov-frac', type=float, default=0.5)
    # A scaffold must be substantial enough to define a series. Without this, benzene
    # qualifies: the first run produced a 32-member "transglutaminase series" whose only
    # shared feature was a phenyl ring. Two rings and 10 heavy atoms is the smallest
    # thing that is recognisably a chemotype rather than a functional group.
    ap.add_argument('--min-scaffold-atoms', type=int, default=10)
    ap.add_argument('--min-scaffold-rings', type=int, default=2)
    # Very broad scaffolds (2-anilinopyrimidine, 114 EGFR members) are chemotype
    # CLASSES, not single campaigns, and a series with 87 late members makes
    # "a generation matched a late member" almost free. Cap and record it.
    ap.add_argument('--max-members', type=int, default=60)
    ap.add_argument('--max-series-per-stratum', type=int, default=40)
    ap.add_argument('--out', default=os.path.join(
        ROOT, 'data/tier4_scored/sec7_retrospective_series.json'))
    a = ap.parse_args()

    Chem, Murcko = _rd()
    qw = {k: Chem.MolFromSmarts(v) for k, v in WARHEADS.items()}
    assert all(v is not None for v in qw.values()), 'bad warhead SMARTS'

    # (target, mol) -> [first_year, smiles, best_pval]
    print('querying chembl ...', flush=True)
    seen = {}
    n = 0
    for tgt, tname, mol, smi, year, stype, sval in fetch_rows(DB):
        n += 1
        if n % 500_000 == 0:
            print('  %d rows, %d (target,mol) pairs' % (n, len(seen)), flush=True)
        k = (tgt, mol)
        p = (9.0 - math.log10(sval)) if sval and sval > 0 else None   # nM -> pIC50/pKi
        cur = seen.get(k)
        if cur is None:
            seen[k] = [year, smi, tname, p]
        else:
            if year < cur[0]:
                cur[0] = year
            if p is not None and (cur[3] is None or p > cur[3]):
                cur[3] = p
    print('  total %d rows -> %d (target,mol) pairs' % (n, len(seen)), flush=True)

    # scaffold + warhead per unique molecule, computed once
    uniq = {}
    for (tgt, mol), (year, smi, tname, p) in seen.items():
        uniq.setdefault(smi, None)
    print('computing scaffolds for %d unique molecules ...' % len(uniq), flush=True)
    for i, smi in enumerate(list(uniq)):
        if i % 50_000 == 0 and i:
            print('  %d' % i, flush=True)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            uniq[smi] = (None, None)
            continue
        try:
            sc = Chem.MolToSmiles(Murcko.GetScaffoldForMol(m))
        except Exception:
            sc = None
        wh = [k for k, q in qw.items() if m.HasSubstructMatch(q)]
        uniq[smi] = (sc or None, wh)

    # group into series
    groups = collections.defaultdict(list)
    for (tgt, mol), (year, smi, tname, p) in seen.items():
        sc, wh = uniq.get(smi, (None, None))
        if not sc:
            continue
        groups[(tgt, sc)].append(dict(mol=mol, smiles=smi, year=year, pact=p,
                                      warheads=wh, target_name=tname))

    # drop degenerate scaffolds before anything else is computed on them
    scaf_ok = {}
    for (tgt, sc) in list(groups):
        if sc not in scaf_ok:
            m = Chem.MolFromSmiles(sc)
            scaf_ok[sc] = bool(m and m.GetNumHeavyAtoms() >= a.min_scaffold_atoms
                               and m.GetRingInfo().NumRings() >= a.min_scaffold_rings)
    n_before = len(groups)
    groups = {k: v for k, v in groups.items() if scaf_ok.get(k[1])}
    print('scaffold guard: %d -> %d groups (dropped %d degenerate)'
          % (n_before, len(groups), n_before - len(groups)), flush=True)

    series = []
    for (tgt, sc), members in groups.items():
        if len(members) < a.min_members:
            continue
        if len(members) > a.max_members:
            continue
        years = [m['year'] for m in members]
        span = max(years) - min(years)
        if span < a.min_span:
            continue
        # cutoff = the split that most evenly divides the series by year
        best = None
        for cut in sorted(set(years))[:-1]:
            e = [m for m in members if m['year'] <= cut]
            l = [m for m in members if m['year'] > cut]
            if len(e) < a.min_early or len(l) < a.min_late:
                continue
            bal = abs(len(e) - len(l))
            if best is None or bal < best[0]:
                best = (bal, cut, len(e), len(l))
        if best is None:
            continue
        _, cut, n_e, n_l = best
        cov = sum(1 for m in members if m['warheads']) / len(members)
        series.append(dict(
            target_chembl_id=tgt, target_name=members[0]['target_name'], scaffold=sc,
            n_members=len(members), year_min=min(years), year_max=max(years),
            cutoff_year=cut, n_early=n_e, n_late=n_l, covalent_frac=round(cov, 3),
            stratum='covalent' if cov >= a.cov_frac else 'kinase',
            members=sorted(members, key=lambda m: (m['year'], m['mol']))))

    series.sort(key=lambda s: (-s['covalent_frac'], -s['n_members']))
    by = collections.Counter(s['stratum'] for s in series)
    print('\nseries passing filters: %d  (%s)' % (len(series), dict(by)))

    keep = []
    for strat in ('covalent', 'kinase'):
        sel = [s for s in series if s['stratum'] == strat][:a.max_series_per_stratum]
        keep.extend(sel)
        print('  %-9s kept %d' % (strat, len(sel)))

    print('\n%-14s %-34s %5s %5s %5s %5s %6s  %s' %
          ('target', 'scaffold', 'n', 'cut', 'early', 'late', 'cov%', 'name'))
    for s in keep[:25]:
        print('%-14s %-34s %5d %5d %5d %5d %5.0f%%  %s' %
              (s['target_chembl_id'], s['scaffold'][:34], s['n_members'], s['cutoff_year'],
               s['n_early'], s['n_late'], 100 * s['covalent_frac'],
               (s['target_name'] or '')[:40]))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'series': keep, 'params': vars(a)}, open(a.out, 'w'), indent=1)
    print('\nwrote %s  (%d series)' % (a.out, len(keep)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
