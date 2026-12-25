"""Filter and rank generated analogues, so only defensible molecules reach a chemist or an advisor.

ORDER MATTERS: hard gates first, then ranking. A gate that is really a preference (e.g. "I would
rather it kept the ring") throws away good molecules; a preference promoted to a gate is how a
cohort ends up judging 200 near-identical survivors.

HARD GATES (a failure here is not a matter of taste)
  parses            RDKit must read it. An unparseable string is not a molecule.
  single fragment   A '.' means a counterion or a second species came along; the analogue is then
                    not a single compound and its properties are meaningless.
  changed           Identical to the input is not an analogue.
  warhead intact    For a covalent programme the acrylamide must survive ON THE LARGEST FRAGMENT.
                    An anywhere-SMARTS match counts a warhead that floated off as a fragment --
                    measured earlier in this programme to inflate retention 6-14x.
  not absurd        MW <= 750 and heavy atoms <= 55. Beyond that it is not a hit-to-lead step.
  analogue-like     Tanimoto to the input in [0.35, 0.98]. Below, it is a different molecule and
                    the rationale cannot be about it; at 1.0 (different SMILES, same graph) it is
                    a rewrite, not a change.

RANKING (what a chemist would actually look at)
  rationale has a purpose clause, names a residue the model was ACTUALLY GIVEN, states a direction
  molecule is novel against the training corpus, and the edit is a sensible size

Everything is reported with counts at each gate, because "we generated 200 and show 10" is only
honest if the 190 are accounted for.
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

ACRYL = Chem.MolFromSmarts('C=CC(=O)N')          # acrylamide warhead
PURPOSE = re.compile(r'\b(to |in order to|aim|the aim|designed|intended|improve|increase|reduce|'
                     r'block|avoid|enhance|exploit|fill|pick up|gain|explore|establish|probe|'
                     r'optimi|mimic|restrict|rigidif|lower|raise|prevent|retain|maintain|confer|'
                     r'selectivit|potenc|solubilit|clearance|permeabilit|stabilit|because|since|'
                     r'so that|thereby|would|should|may )', re.I)
# References that only mean something inside the paper the rationale was learned from. In a
# prospective request there is no compound 19, no racemate 88 and no R3 -- nothing in the prompt
# assigns those labels, so the sentence cannot be acted on. Measured at 44.4% of held-out rows.
PAPER_LOCAL = re.compile(
    r'\b(compounds?|analogues?|racemates?|derivatives?|examples?|entry|entries|series|'
    r'tables?|schemes?|figures?|isomers?)\s+\d+[a-z]?\b'
    r'|\b[Rr]\d\b|\bR\s?\d\s?(group|position|substituent)'
    r'|\b(the|this|our|their)\s+(hit|lead|parent)\s+series\b'
    r'|\bcompound\s+[0-9]+[a-z]?\b', re.I)

RESID = re.compile(r'\b([A-Z][a-z]{2})[- ]?(\d{1,4})\b')


# Ring systems and groups a rationale might name. Used to ask the one question that separates a
# real design statement from a fluent one: is the group it names the group that CHANGED?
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
       'azetidine': 'C1CNC1', 'alkene': 'C=C', 'alkyne': 'C#C', 'phenyl': 'c1ccccc1'}
MOTP = {k: Chem.MolFromSmarts(v) for k, v in MOT.items()}


def names_wrong_group(reason, inp, out):
    """Does the rationale name a group that is NOT where the change happened?

    This is the failure that fluency hides. Three of the first ten ZAP70 survivors said "extend
    the alkene chain" while adding a methyl to a ring carbon, or named a pyrrole/pyrazole when the
    edited ring was an imidazole. Each is a real group somewhere in the molecule, so a check for
    "does the named group exist" passes them -- which is why that check reported 90% and meant
    nothing. The question has to be whether the named group is AT THE EDIT.

    Returns (verdict, named_at_site, named_elsewhere). verdict False = names only groups that are
    elsewhere, i.e. the sentence is about the wrong part of the molecule.
    """
    said = {k for k in MOT if k in (reason or '').lower()}
    if not said:
        return True, set(), set()              # vague, but not wrong
    try:
        res = rdFMCS.FindMCS([inp, out], timeout=2, ringMatchesRingOnly=True)
    except Exception:
        return True, set(), set()
    if not res or res.numAtoms == 0:
        return True, set(), set()
    patt = Chem.MolFromSmarts(res.smartsString)
    if patt is None:
        return True, set(), set()
    at_site = set()
    for mol in (inp, out):
        m = mol.GetSubstructMatch(patt)
        if not m:
            continue
        changed = set(range(mol.GetNumAtoms())) - set(m)
        near = set(changed)
        for i in list(changed):
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                near.add(nb.GetIdx())
        for k in said:
            pp = MOTP.get(k)
            if pp is None:
                continue
            for mm in mol.GetSubstructMatches(pp):
                if set(mm) & near:
                    at_site.add(k)
                    break
    elsewhere = said - at_site
    return bool(at_site) or not said, at_site, elsewhere


def names_absent_group(reason, inp, out):
    """Groups the rationale names that exist in NEITHER the input nor the proposed analogue.

    Separate failure from naming the wrong location. Four of the first five ZAP70 survivors called
    the hit's imidazole a "pyrazole" -- a pyrazole has adjacent N-N, an imidazole has N-C-N, and
    mol1 has the latter. The group named is simply not in the molecule, in or out. A chemist reads
    that as the model not knowing what it is looking at, and it is the first thing an outside
    reviewer will pick up, so it has to be a gate and not a deduction.
    """
    said = {k for k in MOT if k in (reason or '').lower()}
    if not said:
        return set()
    present = set()
    for mol in (inp, out):
        if mol is None:
            continue
        for k in said:
            pp = MOTP.get(k)
            if pp is not None and mol.HasSubstructMatch(pp):
                present.add(k)
    return said - present


def fp(m):
    return GEN.GetFingerprint(m)


def largest_frag(m):
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    return max(frags, key=lambda x: x.GetNumHeavyAtoms()) if frags else m


def edit_size(a, b):
    try:
        res = rdFMCS.FindMCS([a, b], timeout=2, ringMatchesRingOnly=True)
    except Exception:
        return None
    if not res or res.numAtoms == 0:
        return None
    return max(a.GetNumHeavyAtoms(), b.GetNumHeavyAtoms()) - res.numAtoms


def judge(rec, inp_mol, inp_fp, covalent, given_residues, train_fps):
    g = collections.OrderedDict()
    smi = (rec.get('smiles') or '').strip()
    m = Chem.MolFromSmiles(smi) if smi else None
    g['parses'] = m is not None
    if not g['parses']:
        return g, None, {}
    g['single fragment'] = '.' not in smi
    if not g['single fragment']:
        return g, None, {}
    g['changed'] = Chem.MolToSmiles(m) != Chem.MolToSmiles(inp_mol)
    if covalent:
        lf = largest_frag(m)
        g['warhead intact'] = lf.HasSubstructMatch(ACRYL)
    mw = Descriptors.MolWt(m)
    g['not absurd'] = mw <= 750 and m.GetNumHeavyAtoms() <= 55
    tc = DataStructs.TanimotoSimilarity(inp_fp, fp(m))
    g['analogue-like'] = 0.35 <= tc <= 0.98
    if not all(g.values()):
        return g, None, {'tanimoto': round(tc, 3), 'mw': round(mw, 1)}

    reason = rec.get('reason') or ''
    # HARD GATE: the sentence must not be about a different part of the molecule.
    pl = PAPER_LOCAL.search(reason)
    g['no paper-only references'] = pl is None
    if pl:
        return g, None, {'tanimoto': round(tc, 3), 'paper_ref': pl.group(0)}
    absent = names_absent_group(reason, inp_mol, m)
    g['every named group exists'] = not absent
    if absent:
        return g, None, {'tanimoto': round(tc, 3), 'named_absent': sorted(absent)}
    ok_site, at_site, elsewhere = names_wrong_group(reason, inp_mol, m)
    g['rationale names the edited group'] = ok_site
    if not ok_site:
        return g, None, {'tanimoto': round(tc, 3), 'named_elsewhere': sorted(elsewhere)}
    named = {('%s%s' % (mm.group(1), mm.group(2))).upper() for mm in RESID.finditer(reason)}
    grounded = bool(named & {r.upper() for r in given_residues})
    es = edit_size(inp_mol, m)
    novel = True
    if train_fps:
        f = fp(m)
        novel = max((DataStructs.TanimotoSimilarity(f, t) for t in train_fps), default=0) < 0.95
    score = (3 * bool(PURPOSE.search(reason))
             + 4 * bool(at_site)          # names the group it actually changed
             + 4 * grounded
             + 2 * (6 <= len(reason.split()) <= 70)
             + 2 * novel
             + 2 * (es is not None and 1 <= es <= 12)
             + 1 * (0.5 <= tc <= 0.92))
    meta = {'tanimoto': round(tc, 3), 'mw': round(mw, 1), 'heavy': m.GetNumHeavyAtoms(),
            'edit_atoms': es, 'names_residue': sorted(named)[:4], 'residue_in_table': grounded,
            'has_purpose': bool(PURPOSE.search(reason)), 'novel': novel, 'score': score,
            'names_at_site': sorted(at_site), 'names_elsewhere': sorted(elsewhere),
            'canonical': Chem.MolToSmiles(m)}
    return g, score, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--prompts', required=True, help='to recover the input and its table residues')
    ap.add_argument('--corpus', default='data/v7_corpus_R/sft_pocket_9k.jsonl',
                    help='training analogues, for the novelty check')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    meta_by_case = {}
    for line in open(a.prompts):
        r = json.loads(line)
        meta_by_case.setdefault(r['case'], {'input_smiles': r['input_smiles'],
                                            'target': r.get('target'),
                                            'residues': r.get('table_residues') or []})
    train_fps = []
    if os.path.exists(a.corpus):
        for i, line in enumerate(open(a.corpus)):
            if i > 4000:
                break
            try:
                s = json.loads(line).get('analogue_smiles')
            except json.JSONDecodeError:
                continue
            mm = Chem.MolFromSmiles(s or '')
            if mm is not None:
                train_fps.append(fp(mm))
    print('novelty reference: %d training analogues\n' % len(train_fps))

    by = collections.defaultdict(list)
    for line in open(a.gens):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        comp = r.get('completion') or ''
        reason = re.sub(r'^SITE:[^\n]*\n', '', comp.split('SMILES:')[0]).strip()
        smi = comp.split('SMILES:', 1)[1].strip().split('\n')[0].strip() if 'SMILES:' in comp else ''
        by[r.get('case') or 'testset'].append({'reason': reason, 'smiles': smi,
                                               'pose_model': r.get('pose_model')})

    result = {}
    for case, rows in by.items():
        ctx = meta_by_case.get(case)
        if not ctx:
            print('%s: no prompt context, skipped' % case)
            continue
        inp = Chem.MolFromSmiles(ctx['input_smiles'])
        covalent = inp is not None and inp.HasSubstructMatch(ACRYL)
        ifp = fp(inp)
        tally = collections.Counter()
        kept = []
        seen = set()
        for rec in rows:
            g, score, meta = judge(rec, inp, ifp, covalent, ctx['residues'], train_fps)
            failed = [k for k, v in g.items() if not v]
            if failed:
                tally['FAIL: ' + failed[0]] += 1
                continue
            can = meta['canonical']
            if can in seen:
                tally['FAIL: duplicate molecule'] += 1
                continue
            seen.add(can)
            tally['passed all gates'] += 1
            kept.append({**rec, **meta})
        kept.sort(key=lambda r: -r['score'])
        result[case] = {'target': ctx['target'], 'input_smiles': ctx['input_smiles'],
                        'covalent': covalent, 'n_generated': len(rows),
                        'gate_tally': dict(tally), 'top': kept[:a.top],
                        'n_passed': len(kept)}
        print('=== %s  (%s, covalent=%s) ===' % (case, ctx['target'], covalent))
        print('  generated %d -> %d unique molecules pass every gate' % (len(rows), len(kept)))
        for k, v in tally.most_common():
            print('    %-34s %4d' % (k, v))
        if kept:
            print('  top score %d, median of survivors %d'
                  % (kept[0]['score'], kept[len(kept) // 2]['score']))
        print()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(result, open(a.out, 'w'), indent=1)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
