"""Score R as a DESIGN tool, not as a reference-reproduction model.

WHY THIS REPLACES THE SPECIFICITY GAP. The gap asks "did the model emit the one rationale this
paper happened to print". For a prospective tool that is the wrong question: a chemist review of
40 rows found 32.5% matched the paper, 52.5% were legitimate alternative designs the paper did not
take, and 15% were chemically wrong -- and token overlap scores the 52.5% identically to the 15%.
It also punishes diversity, which is the thing R is supposed to have: sampling took distinct
rationales from 24.8% to 100% while the gap halved.

So measure what the tool is for. Four questions, none of which needs a paper at inference:

  DIVERSITY     80% of eval rows share a byte-identical prompt with another row. Within such a
                group the model saw exactly the same molecule+target+pocket, so the spread of its
                rationales across the group IS its diversity, measured on data we already have --
                no extra sampling run. Reference spread is the target to match, not to beat.

  SITE          Every rationale implies WHERE on the molecule to change. The true site comes from
                the input/analogue pair, so it is objectively checkable. Same-site rationales
                agree at cosine 0.844 vs 0.308 across sites, so the site carries most of the
                content. Scored as recall@k over the prompt group, because there are ~5.9
                plausible sites per molecule and crediting only the author's pick punishes a good
                alternative.

  POCKET        R is given a measured contact table and is meant to support pocket-driven design.
                So: when it names a residue, is that residue actually in the table it was given?
                This is the only question that tests the pocket input at all.

  SOUNDNESS     Chemically defensible or not -- a judge question, run separately.

CAVEAT ON SITE EXTRACTION, measured earlier in this programme: an MCS atom map is stereo-blind, so
stereo-only pairs yield no site, and counterions can be mapped as ligand atoms. Rows where the
site cannot be determined are reported, never silently dropped.
"""
import argparse
import collections
import json
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog('rdApp.*')

TOK = re.compile(r'[a-z]{4,}')
# residue mentions: 3-letter or 1-letter code plus number, and bare numbers near residue words
RESID = re.compile(r'\b([A-Z][a-z]{2}|[A-Z])[- ]?(\d{1,4})\b')


def toks(s):
    return set(TOK.findall((s or '').lower()))


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def reason(r):
    return (r.get('completion') or '').split('SMILES:')[0].strip()


def changed_atoms(smi_a, smi_b):
    """Atoms of A not covered by the MCS with B -- i.e. the site the edit touches."""
    ma, mb = Chem.MolFromSmiles(smi_a or ''), Chem.MolFromSmiles(smi_b or '')
    if ma is None or mb is None:
        return None
    res = rdFMCS.FindMCS([ma, mb], timeout=5, matchValences=False,
                         ringMatchesRingOnly=True, completeRingsOnly=False)
    if not res or res.numAtoms == 0:
        return None
    patt = Chem.MolFromSmarts(res.smartsString)
    if patt is None:
        return None
    match = ma.GetSubstructMatch(patt)
    if not match:
        return None
    return set(range(ma.GetNumAtoms())) - set(match)


def site_descriptors(mol, atom_idx):
    """Chemist-legible names for the changed region: ring systems and groups it sits in/next to."""
    out = set()
    if mol is None or not atom_idx:
        return out
    MOT = {'benzimidazole': 'c1nc2ccccc2[nH]1', 'piperazine': 'C1CNCCN1',
           'piperidine': 'C1CCNCC1', 'morpholine': 'C1COCCN1', 'pyridine': 'c1ccncc1',
           'pyrimidine': 'c1cncnc1', 'indole': 'c1ccc2[nH]ccc2c1', 'quinoline': 'c1ccc2ncccc2c1',
           'thiophene': 'c1ccsc1', 'furan': 'c1ccoc1', 'imidazole': 'c1cnc[nH]1',
           'triazole': 'c1nnc[nH]1', 'pyrazole': 'c1cn[nH]c1', 'sulfonamide': 'S(=O)(=O)N',
           'urea': 'NC(=O)N', 'amide': 'C(=O)N', 'ester': 'C(=O)OC', 'nitrile': 'C#N',
           'carboxylic': 'C(=O)[OH]', 'trifluoromethyl': 'C(F)(F)F', 'phenyl': 'c1ccccc1',
           'naphthalene': 'c1ccc2ccccc2c1', 'guanidine': 'NC(=N)N', 'tetrazole': 'c1nnn[nH]1',
           'thiazole': 'c1cscn1', 'oxazole': 'c1cocn1', 'methoxy': 'CO', 'hydroxyl': '[OX2H]',
           'nitro': '[N+](=O)[O-]', 'halogen': '[F,Cl,Br,I]'}
    nbr = set(atom_idx)
    for i in list(atom_idx):
        a = mol.GetAtomWithIdx(i)
        for b in a.GetNeighbors():
            nbr.add(b.GetIdx())
    for name, sma in MOT.items():
        p = Chem.MolFromSmarts(sma)
        if p is None:
            continue
        for m in mol.GetSubstructMatches(p):
            if set(m) & nbr:
                out.add(name)
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='data/v6_eval/v6_heldout_eval.jsonl')
    ap.add_argument('--arms', nargs='+', required=True, help='label=path pairs')
    a = ap.parse_args()

    ev = [json.loads(l) for l in open(a.eval)]
    ref = [(r.get('ref_reason') or '').strip() for r in ev]

    # prompt groups: rows the model could not tell apart from its input alone
    groups = collections.defaultdict(list)
    for i, r in enumerate(ev):
        groups[(r.get('prompt') or '')].append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    print('%d rows | %d distinct prompts | %d groups with >1 row covering %d rows (%.0f%%)\n'
          % (len(ev), len(groups), len(multi), sum(len(g) for g in multi),
             100 * sum(len(g) for g in multi) / len(ev)))

    # true site per row, computed once
    site, nosite = {}, 0
    for i, r in enumerate(ev):
        ch = changed_atoms(r.get('input_smiles'), r.get('ref_analogue_smiles'))
        if not ch:
            nosite += 1
            continue
        d = site_descriptors(Chem.MolFromSmiles(r.get('input_smiles') or ''), ch)
        if d:
            site[i] = d
        else:
            nosite += 1
    print('true site determined for %d of %d rows (%d undetermined: stereo-only edits, '
          'MCS failures, or no recognised group at the site)\n' % (len(site), len(ev), nosite))

    # residues the model was actually given
    given = {}
    for i, r in enumerate(ev):
        tr = r.get('table_residues') or []
        if isinstance(tr, str):
            tr = re.findall(r'[A-Z][a-z]{2}\d{1,4}', tr)
        given[i] = {str(x).upper().replace('-', '') for x in tr}

    print('%-26s %9s %9s | %9s %9s | %9s %9s' %
          ('arm', 'distinct', 'spread', 'site@1', 'site@k', 'res named', 'in table'))
    print('-' * 104)

    def row(label, gens):
        # DIVERSITY within identical-prompt groups
        uniq, spread = [], []
        for g in multi:
            rs = [gens[i] for i in g if i < len(gens)]
            if len(rs) < 2:
                continue
            uniq.append(len({x.strip().lower() for x in rs}) / len(rs))
            ds = [1 - jac(toks(rs[x]), toks(rs[y]))
                  for x in range(len(rs)) for y in range(x + 1, len(rs))]
            if ds:
                spread.append(sum(ds) / len(ds))
        # SITE recall@1 and @k over the group
        h1 = n1 = hk = nk = 0
        for g in multi:
            for i in g:
                if i not in site or i >= len(gens):
                    continue
                n1 += 1
                low = gens[i].lower()
                if any(s in low for s in site[i]):
                    h1 += 1
            # recall@k: did ANY generation in the group name this row's site
            pool = ' '.join(gens[i].lower() for i in g if i < len(gens))
            for i in g:
                if i not in site:
                    continue
                nk += 1
                if any(s in pool for s in site[i]):
                    hk += 1
        # POCKET grounding
        named = grounded = 0
        for i, gtext in enumerate(gens):
            ms = {('%s%s' % (m.group(1), m.group(2))).upper() for m in RESID.finditer(gtext)}
            if not ms:
                continue
            named += 1
            if ms & given.get(i, set()):
                grounded += 1
        print('%-26s %8.1f%% %9.3f | %8.1f%% %8.1f%% | %9d %8s' %
              (label,
               100 * sum(uniq) / len(uniq) if uniq else 0,
               sum(spread) / len(spread) if spread else 0,
               100 * h1 / n1 if n1 else 0,
               100 * hk / nk if nk else 0,
               named,
               ('%.0f%%' % (100 * grounded / named)) if named else 'n/a'))

    row('REFERENCE (the papers)', ref)
    print('-' * 104)
    for spec in a.arms:
        label, path = spec.split('=', 1)
        try:
            gens = [reason(json.loads(l)) for l in open(path) if l.strip()]
        except FileNotFoundError:
            print('%-26s (missing)' % label)
            continue
        row(label, gens)


if __name__ == '__main__':
    main()
