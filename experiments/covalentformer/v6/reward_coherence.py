#!/usr/bin/env python
"""A reward that reads the pocket out of the PROMPT TEXT, so RL can run on the literature corpora.

WHY NOT reward_verifiers.py. That reward is better instrumented and its weights are tuned on a
measured correlation trace, but `score()` needs a structured MODEL_INPUT -- per-atom contacts as
objects -- and the literature corpora carry only the built prompt string. Generating MODEL_INPUT
for 9,269 literature pairs means re-deriving contacts from 8,102 cofolds; doable, and not worth
blocking the first RL run on.

WHAT IT REWARDS, and why these terms. The programme's goal is a model that, from an input ligand
and its pocket, produces an intent, a change, and a molecule that agree with each other. Measured
on the 262-pair benchmark, the best literature arm has caught the machine-labelled arm on
self-coherence (52.7% vs 51.5% change-matches-molecule) and still loses on fabrication (4.2% of
generations cite a residue that is not in the prompt, against 0.0%). Those two numbers are the
headroom, so they are the reward:

    change_matches   the fragment the text names is the fragment RDKit finds between the input and
                     the GENERATED molecule. Self-consistency, no ground truth needed, which is
                     what lets this run on any prompt.
    grounded         every residue cited appears in THIS prompt's table or residue block. Checked
                     against the prompt, because a residue that exists in another protein is still
                     a fabrication here.
    states_change    there is a change clause at all.
    parses/sane      the molecule parses and is analogue-sized rather than a rewrite.

DELIBERATELY NOT REWARDED: matching the chemist's actual analogue. We have that label and it is
tempting, but maximising it rewards guessing the paper, and the cheapest way to win is the most
probable edit -- add a methyl, add a chlorine. It stays a FILTER for building SFT corpora, never
an objective.

THE OBVIOUS HACK, and the guard. `grounded` can be farmed by never naming a residue, so naming is
rewarded separately and capped: credit rises to CITE_TARGET mentions and does not grow after, so
spraying names earns nothing extra while silence earns nothing at all.
"""
from __future__ import annotations

import re

RES3 = (r'(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)')
RES = re.compile(r'\b%s\s?-?(\d{1,4})\b' % RES3, re.I)
CHANGE_CUE = re.compile(r'(?:^|\s)(?:CHANGE:|The change:)\s*(.+?)(?:\n|$)', re.I | re.S)
VERBS = re.compile(r'\b(replac|introduc|add|substitut|remov|convert|exchang|swap|extend|cycli|'
                   r'invert|move|shorten|lengthen)', re.I)
CITE_TARGET = 2          # mentions beyond this earn no further credit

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

WEIGHTS = {
    'change_matches': 1.00,     # the headline term: prose and molecule must agree
    'grounded': 0.60,           # no fabricated residues
    'cites': 0.30,              # ...but silence is not grounding
    'states_change': 0.20,
    'edit_sane': 0.20,
}


def _frags(smi_in, smi_out):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS
    RDLogger.DisableLog('rdApp.*')
    a, b = Chem.MolFromSmiles(smi_in or ''), Chem.MolFromSmiles(smi_out or '')
    if a is None or b is None:
        return []
    try:
        m = rdFMCS.FindMCS([a, b], timeout=3, completeRingsOnly=True, ringMatchesRingOnly=True,
                           atomCompare=rdFMCS.AtomCompare.CompareElements,
                           bondCompare=rdFMCS.BondCompare.CompareOrder)
    except Exception:
        return []
    if m.canceled or not m.smartsString:
        return []
    core = Chem.MolFromSmarts(m.smartsString)
    if core is None or not b.GetSubstructMatch(core):
        return []
    try:
        rest = Chem.ReplaceCore(b, core, labelByIndex=False)
        if rest is None:
            return []
        return [re.sub(r'\[\d*\*\]', '', Chem.MolToSmiles(f))
                for f in Chem.GetMolFrags(rest, asMols=True, sanitizeFrags=True)]
    except Exception:
        return []


def score(prompt, sent, gen_smi, inp_smi, **_kw):
    """-> (total, components). `sent` is the generated prose, `gen_smi` its SMILES."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    c = {k: 0.0 for k in WEIGHTS}
    mol = Chem.MolFromSmiles(gen_smi or '')
    if mol is None:
        return 0.0, c                      # an unparsable molecule earns nothing at all

    body = (sent or '')
    cue = CHANGE_CUE.search(body)
    said = cue.group(1) if cue else (
        re.split(r'(?<=[.;])\s', body.strip(), maxsplit=1)[0] if VERBS.search(body) else '')
    if said:
        c['states_change'] = 1.0

    if said and inp_smi:
        names = set()
        for f in _frags(inp_smi, gen_smi):
            for k, syn in NAMES.items():
                if f == k:
                    names |= set(syn)
            names.add(f.lower())
        if names and any(n and n in said.lower() for n in names):
            c['change_matches'] = 1.0

    cited = {(m.group(1).upper(), m.group(2)) for m in RES.finditer(body)}
    offered = {(m.group(1).upper(), m.group(2)) for m in RES.finditer(prompt or '')}
    if cited:
        c['grounded'] = 1.0 if cited <= offered else 0.0
        c['cites'] = min(len(cited), CITE_TARGET) / float(CITE_TARGET)
    else:
        c['grounded'] = 0.0                # silence is not grounding
        c['cites'] = 0.0

    if inp_smi:
        mi = Chem.MolFromSmiles(inp_smi)
        if mi is not None:
            fp = rfg.GetMorganGenerator(radius=2, fpSize=2048)
            dh = abs(mi.GetNumHeavyAtoms() - mol.GetNumHeavyAtoms())
            tc = DataStructs.TanimotoSimilarity(fp.GetFingerprint(mi), fp.GetFingerprint(mol))
            c['edit_sane'] = 1.0 if (dh <= 12 and 0.4 <= tc < 1.0) else 0.0

    total = sum(WEIGHTS[k] * c[k] for k in WEIGHTS) / sum(WEIGHTS.values())
    return total, c
