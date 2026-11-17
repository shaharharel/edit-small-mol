#!/usr/bin/env python
"""THE COVALENT-PROGRAM BENCHMARK: real hit-to-lead series, pulled from ChEMBL by target.

WHY THIS EXISTS. Every retrieval number in this build rests on two evaluations, and both are
compromised as measures of covalent analogue design:
  * the de-leaked test fold (n=373) is a mixture of proteins with no series structure, so
    "find the true analogue" is a needle in an unrelated haystack;
  * ZAP70 is ONE congeneric series with median within-set Tanimoto 0.803, which is precisely the
    Mol2Mol prior's own training distribution (ChEMBL 28 pairs, same Murcko scaffold, T >= 0.5) --
    so its 36-37% exact is very plausibly memorised training pairs, not analogue design.
A program benchmark fixes the second problem the honest way: MANY series, each internally
congeneric, spanning targets the prior cannot all have memorised, with the series identity
recorded so results are reported PER PROGRAM and never pooled.

WHY NOT THE FULL ChEMBL DUMP. The plan said "count derivable ChEMBL data BEFORE building", and
the count is the argument: the SQLite dump is ~25 GB unpacked against 29 GB free on the only
available host, while the programs below total a few thousand molecules. The dump was never
necessary -- it was the default assumption, and it is the reason this stream sat blocked for
hours. Targeted pulls fit in minutes.

THE TWO FRAMINGS, built separately and NEVER merged (the user asked for both, reported apart):
  LOO          leave-one-out within a program: each member is a query whose target is the rest of
               its own series. This is the "here is a hit, give me the next analogue" task.
  MATCHED_PAIR ordered (weaker -> stronger) pairs inside a program, which is the actual
               hit-to-lead step and is the only framing where "improvement" is defined.

WHAT IS NOT CLAIMED. ChEMBL activity is assay-heterogeneous; IC50 from two papers are not
commensurable. Pairs are therefore built WITHIN a single assay_chembl_id only, and the potency
ordering is used for nothing except pair direction. No affinity prediction is implied.
"""
from __future__ import annotations
import os, sys, json, time, argparse, urllib.request, urllib.parse, collections

API = 'https://www.ebi.ac.uk/chembl/api/data'

# Famous covalent hit-to-lead programs. Each is a TARGET whose clinical covalent inhibitors are
# well known; the warhead filter below is what makes the pull covalent, not the target alone.
PROGRAMS = [
    ('BTK',        'CHEMBL5251',    'ibrutinib / acalabrutinib series'),
    ('EGFR',       'CHEMBL203',     'afatinib / osimertinib series'),
    ('MPRO',       'CHEMBL3927',    'SARS-CoV-2 3CLpro, nirmatrelvir series'),
    ('JAK3',       'CHEMBL2148',    'ritlecitinib series'),
    ('FGFR4',      'CHEMBL4198',    'roblitinib / FGF401 series'),
    ('ITK',        'CHEMBL2073',    'covalent ITK inhibitors'),
    ('CATHEPSIN_K','CHEMBL268',     'odanacatib / nitrile warheads'),
    ('KRAS_G12C',  'CHEMBL2189121', 'sotorasib / adagrasib series'),
    ('EGFR_T790M', 'CHEMBL3608',    'mutant EGFR covalent series'),
    ('BMX',        'CHEMBL5028',    'covalent TEC-family'),
]

# Warhead SMARTS. Deliberately the SAME families the build already uses elsewhere, so a molecule
# called covalent here is covalent by the same rule as in the training corpus.
WARHEADS = {
    'acrylamide':      'C=CC(=O)N',
    'chloroacetamide': 'ClCC(=O)N',
    'vinyl_sulfone':   'C=CS(=O)(=O)',
    'nitrile':         'C#N',
    'epoxide':         'C1OC1',
    'aldehyde':        '[CX3H1](=O)',
    'boronic':         'B(O)O',
    'propiolamide':    'C#CC(=O)N',
}


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            if i == tries - 1:
                print('    GET FAILED after %d tries: %s %s' % (tries, type(e).__name__, e))
                return None
            time.sleep(3 * (i + 1))
    return None


def pull_target(tid, max_rows, stype):
    """Page through activities for one target. Returns rows with SMILES and potency."""
    rows, offset, limit = [], 0, 1000
    while len(rows) < max_rows:
        u = ('%s/activity.json?target_chembl_id=%s&standard_type=%s&limit=%d&offset=%d'
             % (API, tid, stype, limit, offset))
        d = get(u)
        if not d:
            break
        acts = d.get('activities', [])
        if not acts:
            break
        for a in acts:
            smi = a.get('canonical_smiles')
            val = a.get('standard_value')
            if not smi or val is None:
                continue
            try:
                val = float(val)
            except (TypeError, ValueError):
                continue
            rows.append({'mol': a.get('molecule_chembl_id'), 'smiles': smi,
                         'value_nM': val, 'units': a.get('standard_units'),
                         'assay': a.get('assay_chembl_id'), 'type': a.get('standard_type')})
        offset += limit
        if not d.get('page_meta', {}).get('next'):
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/covprog')
    ap.add_argument('--max-rows', type=int, default=8000, help='per target, before filtering')
    ap.add_argument('--stype', default='IC50')
    ap.add_argument('--min-members', type=int, default=8,
                    help='a program with fewer covalent members is reported but NOT used as a fold')
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    pats = {k: Chem.MolFromSmarts(v) for k, v in WARHEADS.items()}
    bad = [k for k, v in pats.items() if v is None]
    if bad:
        sys.exit('FATAL: unparseable warhead SMARTS %s -- a silent None here would silently '
                 'classify every molecule as non-covalent.' % bad)

    os.makedirs(a.out, exist_ok=True)
    summary = []
    for name, tid, note in PROGRAMS:
        print('=== %-12s %-16s %s' % (name, tid, note), flush=True)
        raw = pull_target(tid, a.max_rows, a.stype)
        print('    raw activities with SMILES+value: %d' % len(raw), flush=True)
        keep, seen = [], {}
        wh_count = collections.Counter()
        for r in raw:
            m = Chem.MolFromSmiles(r['smiles'])
            if m is None:
                continue
            hit = [k for k, p in pats.items() if m.HasSubstructMatch(p)]
            if not hit:
                continue
            can = Chem.MolToSmiles(m)
            wh_count[hit[0]] += 1
            # Keep the MOST POTENT measurement per molecule, and remember how many there were --
            # a molecule measured 12 times in 12 assays is not 12 data points.
            prev = seen.get(can)
            if prev is None or r['value_nM'] < prev['value_nM']:
                seen[can] = {**r, 'canon': can, 'warheads': hit, 'n_meas': 1}
            if prev is not None:
                seen[can]['n_meas'] = prev.get('n_meas', 1) + 1
        keep = list(seen.values())
        print('    covalent, deduplicated molecules: %d  | warheads: %s'
              % (len(keep), dict(wh_count.most_common(4))), flush=True)
        usable = len(keep) >= a.min_members
        if keep:
            with open(os.path.join(a.out, '%s.jsonl' % name), 'w') as fo:
                for r in keep:
                    fo.write(json.dumps({**r, 'program': name, 'target': tid}) + '\n')
        summary.append({'program': name, 'target': tid, 'note': note,
                        'n_raw': len(raw), 'n_covalent': len(keep),
                        'warheads': dict(wh_count), 'usable_as_fold': usable})
        if not usable:
            print('    NOT USABLE AS A FOLD (< %d members) -- recorded, not silently dropped'
                  % a.min_members, flush=True)

    json.dump({'programs': summary, 'min_members': a.min_members,
               'standard_type': a.stype,
               'NOTE': 'per-program only; NEVER pool these folds, and Mpro is always its own fold'},
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    ok = [s for s in summary if s['usable_as_fold']]
    print('\n%d/%d programs usable as folds; %d covalent molecules total'
          % (len(ok), len(summary), sum(s['n_covalent'] for s in summary)))
    print('wrote %s/manifest.json' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
