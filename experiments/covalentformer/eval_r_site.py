"""Does R point at the RIGHT PLACE on the molecule? A within-group discrimination test.

WHY THE FIRST ATTEMPT FAILED. Asking "does the rationale contain a word naming the changed site"
is dominated by ubiquitous chemistry: phenyl, amide, halogen and methoxy appear in most molecules
AND most rationales, so the hit rate measures vocabulary, not aim. Shuffling rationales onto the
wrong molecules scored HIGHER than the truth for 3 of 4 arms, which is the proof.

THE FIX, two parts.

1. DISCRIMINATIVE DESCRIPTORS ONLY. A group counts as naming the site only if it sits at the
   changed atoms AND does not also occur elsewhere in the same molecule. Naming "phenyl" on a
   molecule with four phenyls says nothing about where.

2. A WITHIN-GROUP NULL, not a global shuffle. 80% of eval rows share a byte-identical prompt with
   another row, and those siblings usually have DIFFERENT true sites. So for each row ask: does
   this generation name THIS row's site more often than it names a SIBLING's site? Both candidates
   come from the same molecule under the same prompt, so vocabulary, length and diversity cancel
   exactly -- which the global shuffle did not do.

   discrimination = P(names own site) - P(names a sibling's site)

   A model that aims scores positive. A model emitting plausible chemistry with no idea where to
   put it scores zero, however fluent. This is the one number that answers "is the reasoning about
   THIS molecule".
"""
import argparse
import collections
import json
import random
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog('rdApp.*')

# Ring systems and distinctive groups only. Deliberately EXCLUDES phenyl, amide, ester, halogen,
# hydroxyl, methoxy and methyl: each is common enough that naming it localises nothing.
MOT = {'benzimidazole': 'c1nc2ccccc2[nH]1', 'piperazine': 'C1CNCCN1', 'piperidine': 'C1CCNCC1',
       'morpholine': 'C1COCCN1', 'pyridine': 'c1ccncc1', 'pyrimidine': 'c1cncnc1',
       'pyrazine': 'c1cnccn1', 'indole': 'c1ccc2[nH]ccc2c1', 'quinoline': 'c1ccc2ncccc2c1',
       'thiophene': 'c1ccsc1', 'furan': 'c1ccoc1', 'imidazole': 'c1cnc[nH]1',
       'triazole': 'c1nnc[nH]1', 'pyrazole': 'c1cn[nH]c1', 'tetrazole': 'c1nnn[nH]1',
       'thiazole': 'c1cscn1', 'oxazole': 'c1cocn1', 'sulfonamide': 'S(=O)(=O)N',
       'sulfone': 'S(=O)(=O)[C,c]', 'urea': 'NC(=O)N', 'carbamate': 'NC(=O)O',
       'nitrile': 'C#N', 'nitro': '[N+](=O)[O-]', 'trifluoromethyl': 'C(F)(F)F',
       'guanidine': 'NC(=N)N', 'naphthalene': 'c1ccc2ccccc2c1', 'cyclopropyl': 'C1CC1',
       'cyclohexyl': 'C1CCCCC1', 'azetidine': 'C1CNC1', 'pyrrolidine': 'C1CCNC1',
       'carboxylic acid': 'C(=O)[OX2H1]', 'phosphate': 'P(=O)(O)O', 'boronic': 'B(O)O'}
PAT = {k: Chem.MolFromSmarts(v) for k, v in MOT.items()}


def changed_atoms(a, b):
    ma, mb = Chem.MolFromSmiles(a or ''), Chem.MolFromSmiles(b or '')
    if ma is None or mb is None:
        return None, None
    res = rdFMCS.FindMCS([ma, mb], timeout=5, ringMatchesRingOnly=True)
    if not res or res.numAtoms == 0:
        return None, None
    patt = Chem.MolFromSmarts(res.smartsString)
    if patt is None:
        return None, None
    m = ma.GetSubstructMatch(patt)
    if not m:
        return None, None
    return ma, set(range(ma.GetNumAtoms())) - set(m)


def discriminative_site(mol, changed):
    """Groups at the changed atoms that occur EXACTLY ONCE in the molecule."""
    if mol is None or not changed:
        return set()
    near = set(changed)
    for i in list(changed):
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            near.add(nb.GetIdx())
    out = set()
    for name, p in PAT.items():
        if p is None:
            continue
        ms = mol.GetSubstructMatches(p)
        if len(ms) != 1:          # must be unique in this molecule to localise anything
            continue
        if set(ms[0]) & near:
            out.add(name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='data/v6_eval/v6_heldout_eval.jsonl')
    ap.add_argument('--arms', nargs='+', required=True)
    a = ap.parse_args()
    ev = [json.loads(l) for l in open(a.eval)]

    groups = collections.defaultdict(list)
    for i, r in enumerate(ev):
        groups[(r.get('prompt') or '')].append(i)

    site = {}
    for i, r in enumerate(ev):
        mol, ch = changed_atoms(r.get('input_smiles'), r.get('ref_analogue_smiles'))
        d = discriminative_site(mol, ch) if ch else set()
        if d:
            site[i] = d

    # usable rows: a determined discriminative site, plus a sibling whose site DIFFERS
    pairs = []
    for g in groups.values():
        have = [i for i in g if i in site]
        for i in have:
            alt = [j for j in have if j != i and site[j] - site[i]]
            if alt:
                pairs.append((i, alt))
    print('%d rows | discriminative site for %d | %d rows have a sibling with a DIFFERENT site'
          % (len(ev), len(site), len(pairs)))
    print('(these %d rows are the only ones where "did it aim at the right place" is answerable)\n'
          % len(pairs))
    if not pairs:
        return

    print('%-28s %10s %10s %12s' % ('arm', 'own site', 'sibling', 'DISCRIM'))
    print('-' * 64)

    def score(label, gens):
        rng = random.Random(3)
        own = sib = n = 0
        for i, alt in pairs:
            if i >= len(gens):
                continue
            low = gens[i].lower()
            n += 1
            own += any(s in low for s in site[i])
            j = rng.choice(alt)
            sib += any(s in low for s in (site[j] - site[i]))
        if not n:
            return
        o, s = 100 * own / n, 100 * sib / n
        print('%-28s %9.1f%% %9.1f%% %+11.1f%%' % (label, o, s, o - s))

    score('REFERENCE (the papers)', [(r.get('ref_reason') or '').strip() for r in ev])
    print('-' * 64)
    for spec in a.arms:
        label, path = spec.split('=', 1)
        try:
            gens = [(json.loads(l).get('completion') or '').split('SMILES:')[0].strip()
                    for l in open(path) if l.strip()]
        except FileNotFoundError:
            print('%-28s (missing)' % label)
            continue
        score(label, gens)


if __name__ == '__main__':
    main()
