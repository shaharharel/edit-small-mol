"""CHEMOTYPE SCOPE LIMIT, extended. Read-only.

Q1 reproduce: isoindoline core share in the 17,409 parent pool vs real crystal covalent ligands.
Q2 extend:    does the same concentration survive into the VARIANTS CReM generates?
Q3 extend:    what OTHER substructures are similarly over-represented? (ring-system decomposition)
Q4 extend:    does exact-Murcko counting HIDE it, as it did for the isoindoline?
"""
import os, sys, glob, json, argparse, collections
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdmolops
RDLogger.DisableLog('rdApp.*')

ROOT = '/Users/shaharharel/Documents/github/edit-small-mol'
ISO = Chem.MolFromSmarts('c1cccc2c1CNC2')


def load_pool():
    df = pd.concat([pd.read_csv(f) for f in
                    glob.glob(os.path.join(ROOT, 'paper/reproducibility/metrics/planar_2d/*.csv'))])
    df = df[(df.acryl_match == True) & df.smi.notna()].drop_duplicates('smi')
    return df.smi.tolist()


def load_real():
    d = pd.read_csv(os.path.join(ROOT, 'experiments/covalentformer/data/phaseB/phaseB.csv'))
    return sorted(set(d.parent.dropna().tolist()))


def ring_systems(smi):
    """Every distinct FUSED RING SYSTEM in the molecule, as a canonical SMILES (bonds kept)."""
    m = Chem.MolFromSmiles(smi)
    if m is None: return set()
    ri = m.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]
    # merge fused/spiro-sharing rings
    merged = []
    for r in rings:
        hit = [g for g in merged if g & r]
        for g in hit: merged.remove(g)
        new = set(r)
        for g in hit: new |= g
        merged.append(new)
    out = set()
    for g in merged:
        try:
            sm = Chem.MolFragmentToSmiles(m, atomsToUse=sorted(g), canonical=True)
            mm = Chem.MolFromSmiles(sm)
            out.add(Chem.MolToSmiles(mm) if mm else sm)
        except Exception:
            pass
    return out


def murcko(smi, generic=False):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None: return None
        s = MurckoScaffold.GetScaffoldForMol(m)
        if generic:
            s = MurckoScaffold.MakeScaffoldGeneric(s)
        return Chem.MolToSmiles(s)
    except Exception:
        return None


def has_iso(smi):
    m = Chem.MolFromSmiles(smi)
    return bool(m is not None and m.HasSubstructMatch(ISO))


def frac_iso(smis, label):
    ok = [has_iso(s) for s in smis]
    n = len(ok); k = sum(ok)
    print('  %-34s %6d/%-6d = %7.2f%%' % (label, k, n, 100.0 * k / max(n, 1)))
    return k, n


def top_share(smis, fn, label, topk=1):
    vals = [fn(s) for s in smis]
    vals = [v for v in vals if v]
    c = collections.Counter(vals)
    tot = len(vals)
    top = c.most_common(topk)
    sh = sum(v for _, v in top) / max(tot, 1)
    print('  %-34s top-%d share %6.2f%%  (n_unique %d)  most common: %s'
          % (label, topk, 100 * sh, len(c), (top[0][0][:60] if top else '-')))
    return sh, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='*', default=[])
    a = ap.parse_args()

    pool = load_pool()
    real = load_real()
    print('PARENT POOL n=%d   REAL CRYSTAL COVALENT LIGANDS n=%d' % (len(pool), len(real)))

    print('\n--- Q1  ISOINDOLINE CORE c1cccc2c1CNC2 ---')
    kp, np_ = frac_iso(pool, 'parent pool (17409 expected)')
    kr, nr = frac_iso(real, 'real crystal covalent ligands')
    enr = (kp / np_) / max(kr / nr, 1e-12)
    print('  ENRICHMENT pool vs real: %.1fx' % enr)

    print('\n--- Q2  DOES IT SURVIVE INTO THE VARIANTS? ---')
    var_sets = {}
    for p in a.variants:
        if not os.path.exists(p):
            print('  MISSING %s' % p); continue
        d = pd.read_csv(p)
        tag = os.path.basename(os.path.dirname(p)) + '/' + os.path.basename(p)
        vs = sorted(set(d.variant.dropna()))
        ps = sorted(set(d.parent.dropna()))
        var_sets[tag] = (ps, vs)
        print('  [%s]  %d rows, %d uniq parents, %d uniq variants' % (tag, len(d), len(ps), len(vs)))
        frac_iso(ps, '    parents used')
        frac_iso(vs, '    VARIANTS generated')

    print('\n--- Q3  WHAT ELSE IS OVER-REPRESENTED? (ring systems, molecule-level presence) ---')
    def rs_presence(smis):
        c = collections.Counter()
        for s in smis:
            for r in ring_systems(s):
                c[r] += 1
        return c
    cp, cr = rs_presence(pool), rs_presence(real)
    rows = []
    for r, k in cp.most_common(40):
        pshare = k / len(pool)
        rshare = cr.get(r, 0) / len(real)
        rows.append((pshare, rshare, (pshare + 1e-9) / (rshare + 1.0 / len(real)), r, k, cr.get(r, 0)))
    rows.sort(key=lambda x: -x[0])
    print('  %-30s %8s %8s %8s  %s' % ('ring system', 'pool%', 'real%', 'enrich', 'counts'))
    for pshare, rshare, e, r, k, kr2 in rows[:20]:
        print('  %-30s %7.2f%% %7.2f%% %7.1fx  %d / %d' % (r[:30], 100*pshare, 100*rshare, e, k, kr2))

    print('\n--- Q4  DOES EXACT-MURCKO COUNTING HIDE IT? ---')
    top_share(pool, lambda s: murcko(s, False), 'pool EXACT Murcko', 1)
    top_share(pool, lambda s: murcko(s, False), 'pool EXACT Murcko', 5)
    top_share(pool, lambda s: murcko(s, True), 'pool GENERIC Murcko', 1)
    top_share(pool, lambda s: murcko(s, True), 'pool GENERIC Murcko', 5)
    _, crs = top_share(pool, lambda s: (sorted(ring_systems(s)) or [None])[0],
                       'pool LARGEST-alphabetical ring sys', 1)
    print('  -- for contrast, isoindoline PRESENCE (substructure, any position): %.2f%%'
          % (100.0 * kp / np_))
    for tag, (ps, vs) in var_sets.items():
        print('  [%s]' % tag)
        top_share(vs, lambda s: murcko(s, False), '    variants EXACT Murcko', 1)
        top_share(vs, lambda s: murcko(s, True), '    variants GENERIC Murcko', 1)


if __name__ == '__main__':
    main()
