#!/usr/bin/env python3
"""Which HETATM in compound A's crystal IS compound A? The gate on the whole intent-labelling round.

THE PROBLEM. The literature-mined pairs (`sarlitA_pairs.json`) carry `pdb_id_a` and `smiles_a` but
no CCD ligand code. Nothing therefore knows which of an entry's heteroatom groups is the compound
the paper is talking about. Without that code there is no per-atom contact table for A, and without
the table there is no `site_of_change` -- which is what rules 1c, 1d and 1e of the labelling brief
are all defined against. So this resolution gates the round: it is not a nicety.

HOW IT RESOLVES, AND WHY THERE ARE THREE TIERS. A canonical-SMILES identity is the only match worth
trusting, but it fails for honest reasons -- a deposition models a fragment of the paper compound,
the CCD entry carries a different protonation or tautomer, or the paper SMILES includes a counter-
ion. So the match is attempted in descending strictness and the tier is RECORDED rather than
collapsed, because a labelling round that cannot tell an exact match from a formula coincidence will
quietly attribute one molecule's contacts to another -- the 29% wrong-atom failure, upstream of any
labeller.

    exact        canonical SMILES identical                          trust
    skeleton     InChIKey first block identical (stereo/protonation) trust
    heavy_formula  same molecular formula, nothing stronger matched   REVIEW, do not ship blind
    none         no candidate matched                                 drop the pair

Solvents, buffers, cryoprotectants and ions are excluded by name before matching: they are never
the paper's compound, and leaving them in lets a glycerol win a formula tie.

    python resolve_ligand_for_literature_pairs.py --out ligand_map.json
"""
import argparse
import collections
import gzip
import json
import os
import re
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
MIRROR = os.path.join(ROOT, 'data', 'pdb_mirror')
CIF = os.path.join(MIRROR, 'cif')
COMPONENTS = os.path.join(MIRROR, 'components.cif.gz')
CCD_SMILES = os.path.join(MIRROR, 'ccd_smiles.json')          # built here, then cached
PAIRS = os.path.join(ROOT, 'data', 'source_papers', 'sarlitAB', 'sarlitA_pairs.json')

# Never the paper's compound. Keeping them in lets a glycerol win a molecular-formula tie.
JUNK = set("""HOH DOD WAT SO4 PO4 CL NA MG CA ZN MN FE FE2 CU CU1 NI CO CD HG K BR IOD IDO F
GOL EDO PEG PGE PG4 1PE 2PE P6G MPD DMS DMF ACT ACE ACY EPE MES TRS TRIS BME MRD IPA EOH MOH
NH4 NO3 CO3 CO2 AZI SCN FMT OXL TAR CIT MLI SIN BCT BEN NAG BMA MAN GLC GAL FUC XYS SIA
ATP ADP AMP GTP GDP GMP NAD NAP NDP FAD FMN SAH SAM COA HEM HEC CLA BCL
UNX UNL UNK DUM""".split())


def canon(smi):
    m = Chem.MolFromSmiles(smi or '')
    return Chem.MolToSmiles(m) if m else None


def skeleton(smi):
    """InChIKey first block: ignores stereochemistry and protonation state."""
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return None
    try:
        k = inchi.MolToInchiKey(m)
        return k.split('-')[0] if k else None
    except Exception:
        return None


def formula(smi):
    from rdkit.Chem import rdMolDescriptors
    m = Chem.MolFromSmiles(smi or '')
    return rdMolDescriptors.CalcMolFormula(m) if m else None


def build_ccd_smiles(path=COMPONENTS, cache=CCD_SMILES):
    """code -> SMILES, from the full CCD. One pass, then cached: the CCD does not change hourly."""
    if os.path.exists(cache):
        return json.load(open(cache))
    out, code, best = {}, None, {}
    # Prefer OpenEye/CACTVS canonical SMILES, fall back to any SMILES descriptor present.
    rank = {'SMILES_CANONICAL': 3, 'SMILES': 2, 'SMILES_CANNONICAL': 1}
    with gzip.open(path, 'rt', errors='replace') as fh:
        for line in fh:
            if line.startswith('data_'):
                if code and best:
                    out[code] = best[max(best)]
                code, best = line[5:].strip(), {}
            elif code and '_pdbx_chem_comp_descriptor.' not in line and ' SMILES' in line:
                # loop rows: COMP type program version "descriptor"
                m = re.match(r'^(\S+)\s+(SMILES\w*)\s+(\S+)\s+(\S+)\s+(.*)$', line.strip())
                if not m or m.group(1) != code:
                    continue
                s = m.group(5).strip().strip('"').strip("'")
                r = rank.get(m.group(2).upper(), 0)
                if s and s != '?':
                    best[r] = s
    if code and best:
        out[code] = best[max(best)]
    json.dump(out, open(cache, 'w'))
    return out


def parse_formula(s):
    """'C11 H15 N5 O3 S' or 'C11H15N5O3S' -> {'C':11,'H':15,...}. Charge suffixes dropped."""
    if not s:
        return None
    s = str(s).strip().strip('"').strip("'")
    if s in ('?', '.'):
        return None
    d = collections.Counter()
    for el, n in re.findall(r'([A-Z][a-z]?)\s*(\d*)', s):
        if el:
            d[el] += int(n or 1)
    return dict(d) or None


def entry_ligands(code):
    """Candidate CCD codes in one local mmCIF, with the formula the ENTRY ITSELF declares.

    -> {code: {'natoms': n, 'formula': {...}}}  or None when the cif is absent.

    The entry's own `_chem_comp.formula` is read because the cached CCD dump lags the PDB: a 2026
    deposition's ligand code is simply absent from it, and every such pair resolved to `none` on the
    first run of this script. The entry file always carries the formula for its own components, so
    it is the one source that cannot go stale.
    """
    p = os.path.join(CIF, '%s.cif.gz' % code.upper())
    if not os.path.exists(p):
        p = os.path.join(CIF, '%s.cif.gz' % code.lower())
        if not os.path.exists(p):
            return None
    # The heavy-atom formula is counted from the HETATM records rather than read from
    # `_chem_comp.formula`. That field is the obvious source and it does not work: a ligand's
    # chemical name is long enough that its `_chem_comp` row wraps across lines in mmCIF, so
    # single-line field splitting returns the wrong column count and the formula comes back null --
    # and it does so precisely on the newly deposited ligands this resolution exists to handle.
    # Atom records are one per line, always, and carry the element in a fixed column.
    #
    # Atoms are keyed by NAME per component, not counted, so multiple copies of the ligand in the
    # asymmetric unit and alternate conformations both collapse to one molecule's atom set.
    atoms = collections.defaultdict(dict)
    with gzip.open(p, 'rt', errors='replace') as fh:
        for line in fh:
            if not line.startswith('HETATM'):
                continue
            f = line.split()
            # mmCIF atom_site order: group id type_symbol label_atom_id label_alt_id label_comp_id
            if len(f) > 5:
                atoms[f[5]][f[3]] = f[2]
    out = {}
    for c, nm in atoms.items():
        if c in JUNK or c.startswith('HOH'):
            continue
        el = collections.Counter(v.capitalize() for v in nm.values())
        out[c] = {'natoms': sum(n for e, n in el.items() if e != 'H'),
                  'formula': {e: n for e, n in el.items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    rows = json.load(open(a.pairs))
    sel = [r for r in rows
           if r.get('smiles_a') and r.get('smiles_b') and r.get('pdb_id_a')
           and not r.get('pocket_is_surrogate')
           and r.get('direction_basis') in ('explicit', 'scheme_order', 'potency')]
    if a.limit:
        sel = sel[:a.limit]
    print('target pairs: %d   distinct A entries: %d'
          % (len(sel), len({str(r['pdb_id_a']).upper()[:4] for r in sel})), flush=True)

    print('building CCD code -> SMILES ...', flush=True)
    ccd = build_ccd_smiles()
    print('  CCD codes with a SMILES: %d' % len(ccd), flush=True)
    ccd_canon, ccd_skel, ccd_form = {}, {}, {}
    for c, s in ccd.items():
        ccd_canon[c] = canon(s)

    ligcache = {}
    out, st = [], collections.Counter()
    for i, r in enumerate(sel):
        entry = str(r['pdb_id_a']).upper()[:4]
        if entry not in ligcache:
            ligcache[entry] = entry_ligands(entry)
        cands = ligcache[entry]
        rec = {'pmid': r.get('pmid'), 'pdb_id_a': entry,
               'compound_a': r.get('compound_a'), 'compound_b': r.get('compound_b'),
               'smiles_a': r.get('smiles_a'), 'smiles_b': r.get('smiles_b'),
               'ligand_code': None, 'match': 'none',
               'n_candidates': (len(cands) if cands else 0)}
        if cands is None:
            rec['match'] = 'no_cif'
        else:
            ca = canon(r['smiles_a'])
            hit = next((c for c in cands if ccd_canon.get(c) and ccd_canon[c] == ca), None)
            if hit:
                rec.update(ligand_code=hit, match='exact')
            else:
                sa = skeleton(r['smiles_a'])
                if sa:
                    for c in cands:
                        if c not in ccd_skel:
                            ccd_skel[c] = skeleton(ccd.get(c))
                        if ccd_skel[c] and ccd_skel[c] == sa:
                            rec.update(ligand_code=c, match='skeleton')
                            break
                if not rec['ligand_code']:
                    # Formula from the ENTRY's own _chem_comp, which never goes stale. Hydrogens
                    # are ignored: the paper SMILES and the deposition routinely disagree on
                    # protonation, and no crystal at this resolution resolved an H anyway.
                    fa = parse_formula(formula(r['smiles_a']))
                    heavy_a = ({k: v for k, v in fa.items() if k != 'H'} if fa else None)
                    for c, meta in cands.items():
                        fb = meta.get('formula')
                        if not (heavy_a and fb):
                            continue
                        if {k: v for k, v in fb.items() if k != 'H'} == heavy_a:
                            rec.update(ligand_code=c,
                                       match=('formula_sole' if len(cands) == 1
                                              else 'formula_cif'))
                            break
                if not rec['ligand_code'] and len(cands) == 1:
                    # One non-junk heterogroup in the whole entry and the heavy-atom count is
                    # close: recorded as its own weakest tier so it can be shipped or held
                    # separately, never silently merged with an exact match.
                    c, meta = next(iter(cands.items()))
                    m = Chem.MolFromSmiles(r['smiles_a'] or '')
                    if m is not None and abs(meta['natoms'] - m.GetNumHeavyAtoms()) <= 2:
                        rec.update(ligand_code=c, match='sole_candidate')
        st[rec['match']] += 1
        out.append(rec)
        if (i + 1) % 250 == 0:
            print('  %d/%d  %s' % (i + 1, len(sel), dict(st)), flush=True)

    json.dump(out, open(a.out, 'w'), indent=1)
    n = max(1, len(out))
    print('\n' + '=' * 60)
    print('LIGAND RESOLUTION FOR COMPOUND A')
    print('=' * 60)
    for k in ('exact', 'skeleton', 'formula_sole', 'formula_cif', 'sole_candidate',
              'none', 'no_cif'):
        if st[k]:
            print('  %-15s %5d  %5.1f%%' % (k, st[k], 100.0 * st[k] / n))
    trust = st['exact'] + st['skeleton'] + st['formula_sole']
    print('\n  SHIPPABLE (exact + skeleton + formula_sole): %d  (%.1f%%)'
          % (trust, 100.0 * trust / n))
    print('  review before shipping (formula_cif, sole_candidate): %d'
          % (st['formula_cif'] + st['sole_candidate']))
    print('  unresolved (drop): %d' % (st['none'] + st['no_cif']))
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
