"""Score an arm the way the advisor judges it: how many generations are usable candidates?

This replaces the specificity gap, which was 85% paper-identification and could not separate arms
at 56 effective documents. The question that matters for a design tool is simpler and checkable
per row: is the molecule one a chemist could make, and is the rationale correct about THAT
molecule?

Eight gates, each a failure no taste is required to see. Per row, against that row's own input --
unlike the report filter, which scores many candidates for one hit.

  parses / single fragment      a string RDKit cannot read, or a salt, is not a candidate
  changed                       identical to the input is not an analogue
  analogue-like                 Tanimoto 0.35-0.98: below is a different molecule, 1.0 is a rewrite
  not absurd                    MW <= 750, <= 55 heavy atoms
  every named group exists      the single biggest real failure: 47% of v6cap3's generations named
                                a group absent from the molecule (an imidazole called a pyrazole)
  names the edited group        the sentence must be about the part that changed, not another part
  no paper-only references      "compound 19", "R3", "racemate 88" cannot be acted on prospectively
  rationale non-trivial         at least six words and a purpose clause

SURVIVAL RATE is the headline. Every rejection is reported, because "we show the good ones" is
only honest when the discards are counted.
"""
import argparse
import collections
import json
import os
import re

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdFMCS

RDLogger.DisableLog('rdApp.*')
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

MOT = {'benzimidazole': 'c1nc2ccccc2[nH]1', 'piperazine': 'C1CNCCN1', 'piperidine': 'C1CCNCC1',
       'morpholine': 'C1COCCN1', 'pyridine': 'c1ccncc1', 'pyrimidine': 'c1cncnc1',
       'pyrazine': 'c1cnccn1', 'indole': 'c1ccc2[nH]ccc2c1', 'quinoline': 'c1ccc2ncccc2c1',
       'thiophene': 'c1ccsc1', 'furan': 'c1ccoc1', 'imidazole': 'c1cnc[nH]1',
       'pyrrole': 'c1cc[nH]c1', 'triazole': 'c1nnc[nH]1', 'pyrazole': 'c1cn[nH]c1',
       'tetrazole': 'c1nnn[nH]1', 'thiazole': 'c1cscn1', 'oxazole': 'c1cocn1',
       'sulfonamide': 'S(=O)(=O)N', 'urea': 'NC(=O)N', 'nitrile': 'C#N',
       'nitro': '[N+](=O)[O-]', 'trifluoromethyl': 'C(F)(F)F', 'guanidine': 'NC(=N)N',
       'naphthalene': 'c1ccc2ccccc2c1', 'cyclopropyl': 'C1CC1', 'cyclobutyl': 'C1CCC1',
       'cyclopentyl': 'C1CCCC1', 'cyclohexyl': 'C1CCCCC1', 'pyrrolidine': 'C1CCNC1',
       'azetidine': 'C1CNC1', 'phenol': 'c1ccccc1[OX2H]', 'aniline': 'c1ccccc1[NX3]'}
PAT = {k: Chem.MolFromSmarts(v) for k, v in MOT.items()}
PURPOSE = re.compile(r'\b(to |in order to|aim|designed|intended|improve|increase|reduce|block|'
                     r'avoid|enhance|exploit|fill|pick up|gain|explore|establish|probe|optimi|'
                     r'mimic|restrict|rigidif|lower|raise|prevent|retain|maintain|confer|'
                     r'selectivit|potenc|solubilit|clearance|permeabilit|stabilit|because|since|'
                     r'so that|thereby|would|should)', re.I)
# word-boundary matching: 'nitro' inside 'nitrogen' mislabelled 1,008 rows as hallucinated
WORD = {k: re.compile(r'\b' + re.escape(k) + r's?\b') for k in MOT}
PAPER_LOCAL = re.compile(
    r'\b(compounds?|analogues?|racemates?|derivatives?|examples?|entry|entries|series|tables?|'
    r'schemes?|figures?|isomers?)\s+\d+[a-z]?\b|\b[Rr]\d\b', re.I)


def near_atoms(mol, patt):
    m = mol.GetSubstructMatch(patt)
    if not m:
        return None
    ch = set(range(mol.GetNumAtoms())) - set(m)
    near = set(ch)
    for i in list(ch):
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            near.add(nb.GetIdx())
    return near


def judge_reason_only(reason, inp_smi):
    """Gates for an R-only arm, which emits a rationale and no molecule.

    Scoring an R arm with molecule gates fails `parses` on every row and reports 0% -- a property
    of the tool, not the model. What can still be checked without a proposed analogue:
      non-trivial        at least six words and a purpose clause
      no paper-only refs "compound 19" / "R3" cannot be acted on prospectively
      groups exist       every chemical group named must be in the INPUT molecule; naming one that
                         is not there is the 47% failure, and it is checkable from the hit alone
    What cannot: whether the named group is the one edited, since no edit was proposed.
    """
    g = collections.OrderedDict()
    inp = Chem.MolFromSmiles(inp_smi or '')
    g['has a rationale'] = bool(reason.strip())
    if not g['has a rationale']:
        return g
    g['rationale non-trivial'] = len(reason.split()) >= 6 and bool(PURPOSE.search(reason))
    g['no paper-only references'] = PAPER_LOCAL.search(reason) is None
    low = reason.lower()
    said = [k for k in MOT if WORD[k].search(low)]
    if inp is None:
        g['every named group exists'] = not said
    else:
        absent = [k for k in said
                  if not (PAT[k] is not None and inp.HasSubstructMatch(PAT[k]))]
        g['every named group exists'] = not absent
    return g


def judge(reason, smi, inp_smi):
    g = collections.OrderedDict()
    inp = Chem.MolFromSmiles(inp_smi or '')
    m = Chem.MolFromSmiles(smi) if smi else None
    g['parses'] = m is not None and inp is not None
    if not g['parses']:
        return g
    g['single fragment'] = '.' not in smi
    if not g['single fragment']:
        return g
    g['changed'] = Chem.MolToSmiles(m) != Chem.MolToSmiles(inp)
    g['not absurd'] = Descriptors.MolWt(m) <= 750 and m.GetNumHeavyAtoms() <= 55
    tc = DataStructs.TanimotoSimilarity(GEN.GetFingerprint(inp), GEN.GetFingerprint(m))
    g['analogue-like'] = 0.35 <= tc <= 0.98
    g['rationale non-trivial'] = len(reason.split()) >= 6 and bool(PURPOSE.search(reason))
    g['no paper-only references'] = PAPER_LOCAL.search(reason) is None
    if not all(g.values()):
        return g
    low = reason.lower()
    said = [k for k in MOT if WORD[k].search(low)]
    absent = [k for k in said
              if not (PAT[k] is not None and (inp.HasSubstructMatch(PAT[k])
                                              or m.HasSubstructMatch(PAT[k])))]
    g['every named group exists'] = not absent
    if absent:
        return g
    if not said:
        g['names the edited group'] = True          # vague, not wrong
        return g
    try:
        res = rdFMCS.FindMCS([inp, m], timeout=2, ringMatchesRingOnly=True)
        patt = Chem.MolFromSmarts(res.smartsString) if res and res.numAtoms else None
    except Exception:
        patt = None
    if patt is None:
        g['names the edited group'] = True
        return g
    at_site = False
    for mol in (inp, m):
        near = near_atoms(mol, patt)
        if not near:
            continue
        for k in said:
            if PAT[k] is None:
                continue
            for mm in mol.GetSubstructMatches(PAT[k]):
                if set(mm) & near:
                    at_site = True
                    break
            if at_site:
                break
    g['names the edited group'] = at_site
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='data/v6_eval/v6_heldout_eval.jsonl')
    ap.add_argument('--arms', nargs='+', required=True, help='label=path')
    a = ap.parse_args()
    ev = [json.loads(l) for l in open(a.eval)]

    print('%-26s %9s   %s' % ('arm', 'USABLE', 'biggest losses'))
    print('-' * 96)
    for spec in a.arms:
        label, path = spec.split('=', 1)
        if not os.path.exists(path):
            print('%-26s (missing)' % label)
            continue
        # Align by eval_id, not by position. A generation file can be SHORT -- a preemption
        # mid-write leaves a truncated row, and --resume can leave gaps -- and positional pairing
        # would then score every later row against the wrong input molecule and report it as a
        # clean number. Rows that cannot be matched are counted and reported, never silently
        # dropped into a denominator.
        rows, broken = [], 0
        for l in open(path):
            l = l.strip()
            if not l:
                continue
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                broken += 1
        key = 'eval_id' if rows and rows[0].get('eval_id') is not None else None
        if key and all(e.get(key) is not None for e in ev):
            by = {r.get(key): r for r in rows}
            rows = [by.get(e.get(key)) for e in ev]
            missing = sum(1 for r in rows if r is None)
        else:
            rows = rows[:len(ev)] + [None] * max(0, len(ev) - len(rows))
            missing = sum(1 for r in rows if r is None)
        tal = collections.Counter()
        ok = 0
        n = 0
        for i, r in enumerate(rows[:len(ev)]):
            if r is None:
                continue
            comp = r.get('completion') or ''
            reason = re.sub(r'^SITE:[^\n]*\n', '', comp.split('SMILES:')[0]).strip()
            smi = comp.split('SMILES:', 1)[1].strip().split('\n')[0].strip() \
                if 'SMILES:' in comp else ''
            g = (judge(reason, smi, ev[i].get('input_smiles')) if smi
                 else judge_reason_only(reason, ev[i].get('input_smiles')))
            n += 1
            bad = [k for k, v in g.items() if not v]
            if bad:
                tal[bad[0]] += 1
            else:
                ok += 1
        top = ', '.join('%s %d' % (k, v) for k, v in tal.most_common(3))
        nomol = sum(1 for r in rows[:len(ev)]
                    if r is not None and 'SMILES:' not in (r.get('completion') or ''))
        kind = 'R-only' if nomol > 0.9 * n else ('joint' if nomol < 0.1 * n else 'mixed')
        if missing or broken:
            print('%-26s   NOTE: %d of %d eval rows have no generation%s -- the percentage below '
                  'is over the %d that do'
                  % (label, missing, len(ev),
                     ', %d unparseable' % broken if broken else '', n))
        print('%-26s %6d %4.1f%%  [%s] %s' % (label, ok, 100.0 * ok / max(1, n), kind, top))


if __name__ == '__main__':
    main()
