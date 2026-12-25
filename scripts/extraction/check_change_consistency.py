#!/usr/bin/env python
"""Does the claimed chemical change match the molecules we linked it to? Chemistry vs text.

THE RISK THIS EXISTS TO CONTAIN. v1 extracted the rationale from a sentence that already named
the compounds, so rationale and molecules could not come apart. v2 deliberately separates them
-- it mines the introduction and design sections for the argument, then links that argument to
compound labels elsewhere in the paper. That buys far better intents (briefable 0% -> 69%) and
it introduces the one failure that would be worse than no data at all: a correctly resolved,
chemically plausible analogue pair carrying somebody else's reasoning. The network cannot tell
that apart from truth, and we would be teaching it wrong chemistry at scale.

Label -> molecule is already measured and sound: 89.9% of labels appear in the paper text,
400/400 sampled absent labels are real ChEMBL labels for that paper, and reviewers found 2/60
structures contradicted. What was NOT measured is rationale -> label.

THE CHECK. The extractor states a change (`from` -> `to`) as well as the compounds. Those are
two independent claims about the same pair, so they can be cross-examined: if the text says
"ester replaced by amide" but the two molecules differ at a pyridine nitrogen, the link is
wrong -- and no human judgement is needed to see it. Chemistry audits text.

HOW IT WORKS. A small SMARTS lexicon maps the group names chemists actually write
("amide", "sulfonamide", "tetrazole", "nitrile", ...) onto substructures. For a pair where the
claimed `from` and `to` both hit the lexicon:

    consistent    mol_a carries `from` and mol_b carries `to`, and the from/to counts move in
                  the right direction (from decreases, to increases)
    reversed      the orientation is backwards -- recoverable, and worth knowing because
                  direction was 36% wrong in v1 when taken from word order
    inconsistent  neither orientation fits -> the rationale is probably attached to the wrong
                  molecules. QUARANTINE.
    unmappable    the claimed change is not a nameable group ("various substituents") so this
                  check has no opinion. Silence, not a pass.

WHAT IT IS NOT. The lexicon is small, so `unmappable` will dominate and that is expected; this
is a high-precision trap for the specific disaster of a mislinked pair, not a coverage metric.
A `consistent` verdict means the claimed groups are present on the right sides -- it does not
prove the authors' reason belongs to this pair. Only the same-span requirement and independent
double-linking address that, and all three should be used together.

Usage:
  python scripts/extraction/check_change_consistency.py \
      --resolved <resolved.csv> --intents <submissions dir>
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

# group name -> SMARTS. Deliberately conservative: a name must be unambiguous to be here.
LEX = {
    'amide': 'C(=O)N', 'carboxamide': 'C(=O)N', 'secondary amide': 'C(=O)[NX3;H1]',
    'ester': 'C(=O)O[#6]', 'carbamate': 'OC(=O)N', 'urea': 'NC(=O)N',
    'carboxylic acid': 'C(=O)[OX2H1]', 'acid': 'C(=O)[OX2H1]',
    'sulfonamide': 'S(=O)(=O)N', 'sulfone': 'S(=O)(=O)[#6]', 'sulfoxide': '[#6]S(=O)[#6]',
    'nitrile': 'C#N', 'cyano': 'C#N',
    'nitro': '[N+](=O)[O-]', 'azide': 'N=[N+]=[N-]',
    'tetrazole': 'c1nnn[nH]1', 'triazole': 'c1cnnn1', 'imidazole': 'c1cnc[nH]1',
    'pyridine': 'n1ccccc1', 'pyrimidine': 'n1cnccc1', 'pyrazole': 'c1cn[nH]c1',
    'thiazole': 'c1cscn1', 'oxazole': 'c1cocn1', 'furan': 'c1ccoc1',
    'thiophene': 'c1ccsc1', 'pyrrole': 'c1cc[nH]c1', 'indole': 'c1ccc2[nH]ccc2c1',
    'phenyl': 'c1ccccc1', 'benzene': 'c1ccccc1', 'naphthyl': 'c1ccc2ccccc2c1',
    'piperidine': 'C1CCNCC1', 'piperazine': 'C1CNCCN1', 'morpholine': 'C1COCCN1',
    'pyrrolidine': 'C1CCNC1', 'azetidine': 'C1CNC1', 'cyclopropyl': 'C1CC1',
    'methoxy': '[#6]O[CH3]', 'hydroxyl': '[OX2H]', 'hydroxy': '[OX2H]',
    'amine': '[NX3;H2,H1;!$(NC=O)]', 'amino': '[NX3;H2;!$(NC=O)]',
    'fluorine': '[F]', 'fluoro': '[F]', 'chlorine': '[Cl]', 'chloro': '[Cl]',
    'bromine': '[Br]', 'bromo': '[Br]', 'iodo': '[I]',
    'trifluoromethyl': 'C(F)(F)F', 'cf3': 'C(F)(F)F',
    'methyl': '[CH3]', 'ethyl': '[CH2][CH3]', 'phosphonate': 'P(=O)(O)O',
    'ketone': '[#6]C(=O)[#6]', 'aldehyde': '[CX3H1](=O)', 'alcohol': '[OX2H]',
    'thiol': '[SX2H]', 'ether': '[#6]O[#6]', 'acrylamide': 'C=CC(=O)N',
}
PAT = {k: Chem.MolFromSmarts(v) for k, v in LEX.items()}
PAT = {k: v for k, v in PAT.items() if v is not None}


def groups_named(text):
    """Which lexicon groups does this free-text change name? Longest names win."""
    t = (text or '').lower()
    hits = set()
    for name in sorted(PAT, key=len, reverse=True):
        if re.search(r'(?<![a-z])' + re.escape(name) + r'(?![a-z])', t):
            # skip a shorter name wholly contained in one we already matched
            if not any(name in h and name != h for h in hits):
                hits.add(name)
    return hits


def count(mol, name):
    return len(mol.GetSubstructMatches(PAT[name])) if mol is not None else 0


def verdict(fa, fb, ma, mb):
    gf, gt = groups_named(fa), groups_named(fb)
    # a group named on BOTH sides carries no directional information
    gf, gt = gf - gt, gt - gf
    if not gf or not gt:
        return 'unmappable', None
    fwd = (sum(count(ma, g) for g in gf) > sum(count(mb, g) for g in gf)
           and sum(count(mb, g) for g in gt) > sum(count(ma, g) for g in gt))
    rev = (sum(count(mb, g) for g in gf) > sum(count(ma, g) for g in gf)
           and sum(count(ma, g) for g in gt) > sum(count(mb, g) for g in gt))
    if fwd and not rev:
        return 'consistent', (sorted(gf), sorted(gt))
    if rev and not fwd:
        return 'reversed', (sorted(gf), sorted(gt))
    return 'inconsistent', (sorted(gf), sorted(gt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resolved', required=True)
    ap.add_argument('--intents', required=True)
    ap.add_argument('--quarantine-to')
    a = ap.parse_args()

    claim = {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.intents), '*.json'))):
        doc = os.path.basename(f)[:-5].split('__')[1].replace('doc_', '')
        for r in (json.loads(Path(f).read_text()).get('records') or []):
            t = r.get('transformation') or {}
            rid = r.get('record_id') or r.get('intent_id')
            if t.get('from') and t.get('to') and rid:
                claim[(doc, rid)] = (t['from'], t['to'])

    rows = list(csv.DictReader(open(os.path.expanduser(a.resolved))))
    print(f'{len(claim):,} records claim a from->to; {len(rows):,} resolved pair rows')

    V = collections.Counter()
    bad, cache = [], {}

    def mol(s):
        if s not in cache:
            cache[s] = Chem.MolFromSmiles(s)
        return cache[s]

    joined = 0
    for r in rows:
        k = (r['doc_id'], r['intent_id'])
        if k not in claim:
            continue
        joined += 1
        fa, fb = claim[k]
        v, g = verdict(fa, fb, mol(r['mol_a']), mol(r['mol_b']))
        V[v] += 1
        if v == 'inconsistent' and len(bad) < 8:
            bad.append((r['doc_id'], r['label_a'], r['label_b'], fa, fb, g))

    print(f'{joined:,} rows joined to a claimed change '
          f'({joined/max(len(rows),1):.1%} of pairs)')
    if not joined:
        print('NO ROWS JOINED -- check that the resolver populates intent_id')
        return
    mapped = joined - V['unmappable']
    print(f'{mapped:,} have a change this lexicon can test '
          f'({mapped/joined:.1%}); the rest are unmappable and get no verdict\n')
    for k in ('consistent', 'reversed', 'inconsistent', 'unmappable'):
        base = mapped if k != 'unmappable' else joined
        print(f'  {k:14} {V[k]:6}  {V[k]/max(base,1):6.1%}'
              + ('   <-- QUARANTINE' if k == 'inconsistent' else ''))

    if bad:
        print('\ninconsistent examples (claimed change absent from both orientations):')
        for d in bad:
            print(f'  doc_{d[0]:<8} {d[1]}/{d[2]:<8} claimed {d[3]!r} -> {d[4]!r}'
                  f'  tested {d[5]}')

    if a.quarantine_to and rows:
        keep = []
        for r in rows:
            k = (r['doc_id'], r['intent_id'])
            if k in claim:
                v, _ = verdict(*claim[k], mol(r['mol_a']), mol(r['mol_b']))
                if v == 'inconsistent':
                    continue
            keep.append(r)
        with open(a.quarantine_to, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(keep)
        print(f'\nwrote {a.quarantine_to}: {len(keep):,} of {len(rows):,} rows '
              f'({len(rows)-len(keep)} quarantined)')


if __name__ == '__main__':
    main()
