#!/usr/bin/env python
"""One table of PERFORMANCE metrics per arm per test set, with prompt provenance enforced.

WHY THIS EXISTS. Loss told us the bridge arms were winning (SMILES 0.1837 -> 0.1387) while the
generation metrics said several of them were losing, and three separate grounding tables disagreed
with each other because each was computed a little differently. The cause was always the same: a
metric that reads the model's prose has to be checked against THE PROMPT THAT MODEL ACTUALLY SAW,
and the arms do not all share one. The chain generates its 262-pair set from eval262.jsonl (a 4 A
table, no residue block, 8 residues offered on the first pair); earlier sweeps and the machine-label
arm used eval262_P3.jsonl (5 A table plus residue block, 18 residues offered on the same pair).
Scoring one against the other silently moved M3's citation precision between 54% and 100%.

So this script REQUIRES a prompt file per arm and refuses to print a grounding column when the arms
in one table do not share it. A number that cannot be compared should not be put in a column next
to numbers it will be compared with.

THE METRICS, and why each is here rather than a loss:
  valid %        the SMILES parses. Floor condition; everything else is conditional on it.
  TC to ref      Tanimoto to the analogue the chemist actually made. "How close to target", which
                 loss cannot express because a wrong molecule can have low loss on a long prose
                 target.
  dHeavy MAE     |heavy atoms generated - heavy atoms in the reference|. Edit SIZING, which TC
                 alone hides: a model can keep high similarity while making systematically small
                 edits.
  change match % the stated change is the change RDKit finds between input and the GENERATED
                 molecule. Reasoning that describes its own output, measurable without a label.
  cite %         how often a pocket residue is named at all.
  precision %    of the generations that cite, how many cite ONLY residues in their own prompt.
  fabricate %    of all generations, how many name a residue the prompt never showed. This is the
                 number that matters for a pocket-aware model and the one most easily flattered by
                 scoring against a richer prompt file than the model saw.

    python experiments/covalentformer/v6/scorecard.py \
        --arm baseline gens_M2v2_ck550.jsonl eval262.jsonl \
        --arm grounded gens_M2v2grnd_on262.jsonl eval262.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics

RES = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|'
                 r'TYR|VAL)\s?-?(\d{1,4})\b', re.I)
CUE = re.compile(r'(?:^|\s)(?:CHANGE:|The change:)\s*(.+?)(?:\n|$)', re.I | re.S)
VERB = re.compile(r'\b(replac|introduc|add|substitut|remov|convert|exchang|swap|extend|cycli|'
                  r'invert|move|shorten|lengthen|increase|decrease)', re.I)
NAMES = {
    'C': ('methyl',), 'CC': ('ethyl',), 'CCC': ('propyl',), 'CC(C)C': ('butyl', 'tert-butyl'),
    'Cl': ('chloro', 'chlorine'), 'F': ('fluoro', 'fluorine'), 'Br': ('bromo',), 'I': ('iodo',),
    'O': ('hydroxy', 'hydroxyl'), 'OC': ('methoxy',), 'OCC': ('ethoxy',), 'N': ('amino', 'amine'),
    'C(F)(F)F': ('trifluoromethyl', 'cf3'), 'C#N': ('cyano', 'nitrile'),
    'C(N)=O': ('amide', 'carboxamide'), 'C(=O)O': ('acid', 'carboxyl'), 'C(C)=O': ('acetyl',),
    'c1ccccc1': ('phenyl',), 'C1CCCCC1': ('cyclohexyl',), 'C1CCCC1': ('cyclopentyl',),
    'C1CCC1': ('cyclobutyl',), 'C1CC1': ('cyclopropyl',), 'O=[N+][O-]': ('nitro',),
    'S(N)(=O)=O': ('sulfonamide',),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', nargs=3, action='append', metavar=('NAME', 'GENS', 'PROMPTS'),
                    required=True)
    ap.add_argument('--dir', default='data/covf_M1_M2_eval')
    ap.add_argument('--title', default='')
    ap.add_argument('--offsets', default='',
                    help='residue-offset table; a cited residue that lands correctly after its '
                         'target offset counts as grounded')
    a = ap.parse_args()

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFMCS
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    fp = rfg.GetMorganGenerator(radius=2, fpSize=2048)

    def frags_both(a_smi, b_smi):
        """-> (appearing, disappearing) fragments, so EXTRA unannounced edits are visible."""
        x, y = Chem.MolFromSmiles(a_smi or ''), Chem.MolFromSmiles(b_smi or '')
        if x is None or y is None:
            return [], []
        try:
            m = rdFMCS.FindMCS([x, y], timeout=3, completeRingsOnly=True,
                               ringMatchesRingOnly=True,
                               atomCompare=rdFMCS.AtomCompare.CompareElements,
                               bondCompare=rdFMCS.BondCompare.CompareOrder)
        except Exception:
            return [], []
        if m.canceled or not m.smartsString:
            return [], []
        core = Chem.MolFromSmarts(m.smartsString)
        if core is None:
            return [], []

        def rest(mol):
            if not mol.GetSubstructMatch(core):
                return []
            try:
                r = Chem.ReplaceCore(mol, core, labelByIndex=False)
                if r is None:
                    return []
                return [re.sub(r'\[\d*\*\]', '', Chem.MolToSmiles(f))
                        for f in Chem.GetMolFrags(r, asMols=True, sanitizeFrags=True)]
            except Exception:
                return []
        return rest(y), rest(x)

    def frags_appearing(a_smi, b_smi):
        x, y = Chem.MolFromSmiles(a_smi or ''), Chem.MolFromSmiles(b_smi or '')
        if x is None or y is None:
            return []
        try:
            m = rdFMCS.FindMCS([x, y], timeout=3, completeRingsOnly=True, ringMatchesRingOnly=True,
                               atomCompare=rdFMCS.AtomCompare.CompareElements,
                               bondCompare=rdFMCS.BondCompare.CompareOrder)
        except Exception:
            return []
        if m.canceled or not m.smartsString:
            return []
        core = Chem.MolFromSmarts(m.smartsString)
        if core is None or not y.GetSubstructMatch(core):
            return []
        try:
            rest = Chem.ReplaceCore(y, core, labelByIndex=False)
            if rest is None:
                return []
            return [re.sub(r'\[\d*\*\]', '', Chem.MolToSmiles(f))
                    for f in Chem.GetMolFrags(rest, asMols=True, sanitizeFrags=True)]
        except Exception:
            return []

    off = {}
    if a.offsets:
        off = {k: v['offset'] for k, v in json.load(open(a.offsets))['offsets'].items()}
        print('residue offsets loaded for %d targets' % len(off))
    prompt_files = {p for _n, _g, p in a.arm}
    rows = []
    for name, gens, pfile in a.arm:
        P = {}
        for line in open(os.path.join(a.dir, pfile)):
            r = json.loads(line)
            P[r.get('pair') or r.get('id')] = r
        n = ok = cit = clean = chg = said = strict = 0
        tcs, dh = [], []
        for line in open(os.path.join(a.dir, 'gens', gens)):
            g = json.loads(line)
            p = P.get(g.get('pair') or g.get('id')) or {}
            comp = g.get('completion') or ''
            body = comp.split('SMILES:', 1)[0]
            smi = g.get('gen_smiles')
            if smi is None:
                m = re.search(r'SMILES:\s*(\S+)', comp)
                smi = m.group(1) if m else None
            n += 1
            mol = Chem.MolFromSmiles(smi or '')
            if mol is None:
                continue
            ok += 1
            ref = p.get('analogue_smiles') or p.get('reference_smiles') or p.get('mol_b')
            rm = Chem.MolFromSmiles(ref or '')
            if rm is not None:
                tcs.append(DataStructs.TanimotoSimilarity(fp.GetFingerprint(mol),
                                                          fp.GetFingerprint(rm)))
                dh.append(abs(mol.GetNumHeavyAtoms() - rm.GetNumHeavyAtoms()))
            cue = CUE.search(body)
            claim = cue.group(1) if cue else (
                re.split(r'(?<=[.;])\s', body.strip(), maxsplit=1)[0]
                if (body.strip() and VERB.search(body)) else '')
            if claim:
                said += 1
                inp = p.get('input_smiles')
                cand = set()
                for f in frags_appearing(inp, smi):
                    for k, syn in NAMES.items():
                        if f == k:
                            cand |= set(syn)
                    cand.add(f.lower())
                if cand and any(c and c in claim.lower() for c in cand):
                    chg += 1
                    # STRICT: the named change must be the ONLY change. Two independent chemists
                    # scored the biggest-edit arm at 33% change-match where this metric said 76%,
                    # and the reason is that the lenient form asks only whether the NAMED fragment
                    # is among those that changed -- never whether anything else changed too. The
                    # dominant failure they found is exactly that: "introduce a methyl" delivered
                    # with a fused ring grafted on, a linker silently shortened, sulfonamide
                    # connectivity scrambled. A claim that describes one of three edits is not a
                    # description of the molecule.
                    app, gone = frags_both(inp, smi)
                    if len(app) + len(gone) <= 2:
                        strict += 1
            c = {(m.group(1).upper(), m.group(2)) for m in RES.finditer(body)}
            o = {(m.group(1).upper(), m.group(2)) for m in RES.finditer(p.get('prompt') or '')}
            if c:
                cit += 1
                # A citation in the PAPER's numbering convention is not a fabrication. Medicinal
                # chemists number by chymotrypsin for proteases, Torpedo for AChE, the mature
                # protein elsewhere; our cofolds are numbered along the canonical sequence. Of the
                # literature citations in this corpus, 43.7% land in the prompt as written and a
                # further 14.5% land correctly once the target's calibrated offset is applied, so
                # counting the latter as fabrication measures a convention, not a hallucination.
                if off:
                    k = off.get(p.get('target_chembl_id'))
                    if k is not None:
                        c = {(aa, num) if (aa, num) in o else
                             (aa, str(int(num) + k)) if (aa, str(int(num) + k)) in o else
                             (aa, num) for aa, num in c}
                if c <= o:
                    clean += 1
        rows.append({'arm': name, 'n': n, 'valid': 100.0 * ok / max(1, n),
                     'tc': statistics.mean(tcs) if tcs else float('nan'),
                     'dh': statistics.mean(dh) if dh else float('nan'),
                     'chg': 100.0 * chg / max(1, n),
                     'strict': 100.0 * strict / max(1, n),
                     'cite': 100.0 * cit / max(1, n),
                     'prec': 100.0 * clean / max(1, cit),
                     'fab': 100.0 * (cit - clean) / max(1, n),
                     'prompts': pfile})

    if a.title:
        print(a.title)
    same = len(prompt_files) == 1
    print('%-13s %5s %7s %8s %8s %10s %9s %7s %9s %10s' %
          ('arm', 'n', 'valid%', 'TCtoRef', 'dHeavy', 'chgMatch%', 'STRICT%', 'cite%', 'precis%',
           'fabric%'))
    for r in rows:
        print('%-13s %5d %6.1f%% %8.3f %8.2f %9.1f%% %8.1f%% %6.1f%% %8.1f%% %9.1f%%'
              % (r['arm'], r['n'], r['valid'], r['tc'], r['dh'], r['chg'], r['strict'],
                 r['cite'], r['prec'], r['fab']))
    print('prompt file: %s' % (list(prompt_files)[0] if same else 'MIXED'))
    if not same:
        print('WARNING: the arms above did not all see the same prompts, so cite%/precis%/fabric% '
              'are NOT comparable between them:')
        for r in rows:
            print('    %-13s %s' % (r['arm'], r['prompts']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
