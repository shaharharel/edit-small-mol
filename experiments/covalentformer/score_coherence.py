#!/usr/bin/env python
"""Does the model's own prose describe the molecule it actually produced?

WHY THIS IS THE METRIC THAT MATTERS. The programme's goal is a model that, from an input ligand and
its pocket, produces three things that hang together: an INTENT a chemist would recognise, a stated
CHANGE that follows from it, and a MOLECULE that is that change. Every metric we have scores those
separately -- validity and Tanimoto score the molecule, `grounded` scores whether cited residues
exist in the table -- and none of them asks whether the sentence and the structure agree. A model
can score well on both halves while describing an edit it did not make, and on the 262-pair
benchmark we have already seen prose and molecule drift apart: the 29k bridge arm emitted a change
sentence in 49% of generations while naming a pocket residue in 6.1%.

Coherence needs no ground truth. The generated SMILES and the input SMILES define the edit that
was actually made; the generated text states the edit the model believes it made. Comparing them
is a closed loop over the model's own output, so it can be measured on ANY prompt -- which also
makes it the natural reward for policy optimisation, where "reproduce the chemist's exact molecule"
is both sparse and, as an objective, an invitation to make the smallest safest edit.

WHAT IS SCORED, per generation:
  parses           the SMILES is a molecule at all.
  states_change    the text contains a change clause ("The change:" / "CHANGE:").
  change_matches   the fragment the text names is the fragment that actually appeared, by MCS
                   between input and generated molecule. This is the self-consistency term.
  grounded         every residue the text cites appears in that prompt's own contact table or
                   residue block. Cited residues are checked against the prompt, not against a
                   global list, because a residue that exists in some other protein is still a
                   fabrication here.
  intent_present   the text says something before the change clause, i.e. there is a reason and
                   not only a description.
  edit_sane        the molecule is a plausible analogue rather than a rewrite: heavy-atom change
                   within 12 and Tanimoto to the input at least 0.4.

A generation is COHERENT when it parses, states a change, that change matches the molecule, every
cited residue is real, and the edit is sane. The headline `coherent` rate is deliberately strict:
partial credit is reported term by term so a regression can be read off the term that moved.

    python experiments/covalentformer/score_coherence.py --gens <gens.jsonl> \
        --prompts <eval prompts.jsonl> [--arm NAME]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

RES3 = (r'(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)')
RES = re.compile(r'\b%s\s?-?(\d{1,4})\b' % RES3, re.I)
CHANGE_CUE = re.compile(r'(?:^|\s)(?:CHANGE:|The change:)\s*(.+?)(?:\n|$)', re.I | re.S)

NAMES = {
    'C': ('methyl',), 'CC': ('ethyl',), 'CCC': ('propyl',), 'CC(C)C': ('butyl', 'tert-butyl'),
    'Cl': ('chloro', 'chlorine'), 'F': ('fluoro', 'fluorine'), 'Br': ('bromo',), 'I': ('iodo',),
    'O': ('hydroxy', 'hydroxyl'), 'OC': ('methoxy',), 'OCC': ('ethoxy',),
    'N': ('amino', 'amine'), 'C(F)(F)F': ('trifluoromethyl', 'cf3'), 'C#N': ('cyano', 'nitrile'),
    'C(N)=O': ('amide', 'carboxamide'), 'C(=O)O': ('acid', 'carboxyl'), 'C(C)=O': ('acetyl',),
    'c1ccccc1': ('phenyl',), 'C1CCCCC1': ('cyclohexyl',), 'C1CCCC1': ('cyclopentyl',),
    'C1CCC1': ('cyclobutyl',), 'C1CC1': ('cyclopropyl',), 'O=[N+][O-]': ('nitro',),
    'S(N)(=O)=O': ('sulfonamide',),
}


def fragments_changed(smi_in, smi_out):
    """-> (appearing fragment smiles, disappearing fragment smiles) by MCS, or (None, None)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS
    RDLogger.DisableLog('rdApp.*')
    a, b = Chem.MolFromSmiles(smi_in or ''), Chem.MolFromSmiles(smi_out or '')
    if a is None or b is None:
        return None, None
    try:
        m = rdFMCS.FindMCS([a, b], timeout=3, completeRingsOnly=True, ringMatchesRingOnly=True,
                           atomCompare=rdFMCS.AtomCompare.CompareElements,
                           bondCompare=rdFMCS.BondCompare.CompareOrder)
    except Exception:
        return None, None
    if m.canceled or not m.smartsString:
        return None, None
    core = Chem.MolFromSmarts(m.smartsString)
    if core is None:
        return None, None

    def rest(mol):
        if not mol.GetSubstructMatch(core):
            return []
        try:
            r = Chem.ReplaceCore(mol, core, labelByIndex=False)
        except Exception:
            return []
        if r is None:
            return []
        try:
            return [re.sub(r'\[\d*\*\]', '', Chem.MolToSmiles(f))
                    for f in Chem.GetMolFrags(r, asMols=True, sanitizeFrags=True)]
        except Exception:
            return []
    return rest(b), rest(a)


def names_for(frags):
    out = set()
    for f in frags or []:
        for k, syn in NAMES.items():
            if f == k:
                out |= set(syn)
        out.add(f.lower())          # the raw SMILES counts as a name: smirks-style bridges use it
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', required=True)
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--arm', default='')
    ap.add_argument('--dump', type=int, default=0, help='print this many worked examples')
    a = ap.parse_args()

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    fp = rfg.GetMorganGenerator(radius=2, fpSize=2048)

    prompts = {}
    for l in open(os.path.expanduser(a.prompts)):
        r = json.loads(l)
        key = r.get('pair') or r.get('id')
        prompts[key] = r

    t = collections.Counter()
    shown = 0
    for l in open(os.path.expanduser(a.gens)):
        g = json.loads(l)
        key = g.get('pair') or g.get('id')
        p = prompts.get(key) or {}
        prompt = p.get('prompt') or ''
        inp = p.get('input_smiles') or g.get('input_smiles')
        comp = g.get('completion') or ''
        body = comp.split('SMILES:', 1)[0]
        smi = g.get('gen_smiles')
        if smi is None:
            m = re.search(r'SMILES:\s*(\S+)', comp)
            smi = m.group(1) if m else None
        t['generations'] += 1
        mol = Chem.MolFromSmiles(smi or '')
        if mol is None:
            continue
        t['parses'] += 1

        cue = CHANGE_CUE.search(body)
        said_span = None
        if cue:
            said_span = (cue.start(), cue.group(1))
        else:
            # A cue-free fallback, because the reference arm does not use one. M3's labels open
            # with the transformation in plain prose ("Replace the 5-methyloxazol-2-yl group with
            # n-propoxy...") and the cue regex scored it 0.0% on a corpus where 99.6% of outputs
            # describe an edit -- a measurement artefact, not a model property. A first sentence
            # carrying a transformation verb counts as the change statement.
            first = re.split(r'(?<=[.;])\s', body.strip(), maxsplit=1)[0] if body.strip() else ''
            if re.search(r'\b(replac|introduc|add|substitut|remov|convert|exchang|swap|extend|'
                         r'cycli|invert|move|shorten|lengthen|increase|decrease)', first, re.I):
                said_span = (len(first), first)
        if said_span:
            t['states_change'] += 1

        # does what it SAYS match what it DID
        change_ok = False
        if said_span and inp:
            app, _gone = fragments_changed(inp, smi)
            said = said_span[1].lower()
            cand = names_for(app)
            if cand and any(c and c in said for c in cand):
                change_ok = True
        if change_ok:
            t['change_matches_molecule'] += 1

        # every cited residue must be in THIS prompt
        cited = {(m.group(1).upper(), m.group(2)) for m in RES.finditer(body)}
        offered = {(m.group(1).upper(), m.group(2)) for m in RES.finditer(prompt)}
        if cited:
            t['cites a residue'] += 1
            if cited <= offered:
                t['all cited residues are in the prompt'] += 1
            else:
                t['CITES A RESIDUE NOT IN THE PROMPT'] += 1
        grounded = (not cited) or (cited <= offered)

        # An intent is a REASON, not simply more text. Defining it positionally scored the
        # baseline at 0.0% because its outputs are a single sentence with nothing after the change
        # clause -- a length artefact, not incoherence. A purpose marker anywhere in the body is
        # length-independent and is what a chemist would call a rationale.
        intent_present = bool(re.search(
            r'\bto (improve|reduce|increase|decrease|avoid|block|enhance|probe|test|address|'
            r'exploit|gain|lower|raise|prevent|retain|maintain|fill|pick up|establish)\b'
            r'|\bbecause\b|\bin order to\b|\btesting whether\b|\bto assess\b|\bso as to\b'
            r'|\bhypothes\w+|\brationale\b|\bexpect\w+ to\b|\bshould\b|\bcould\b|'
            r'\bmay\b|\bwould\b', body, re.I))
        if intent_present:
            t['states an intent'] += 1

        edit_sane = False
        if inp:
            mi = Chem.MolFromSmiles(inp)
            if mi is not None:
                dh = abs(mi.GetNumHeavyAtoms() - mol.GetNumHeavyAtoms())
                tc = DataStructs.TanimotoSimilarity(fp.GetFingerprint(mi), fp.GetFingerprint(mol))
                edit_sane = dh <= 12 and tc >= 0.4
        if edit_sane:
            t['edit is a plausible analogue'] += 1

        # COHERENT deliberately excludes the intent term. Whether a rationale is PRESENT can be
        # regex-detected; whether it is a good reason cannot, and three successive definitions of
        # "states an intent" ranked the arms three different ways -- 0.0% for the baseline when it
        # was positional, 36.6% for the machine arm when it was marker-based, because each arm
        # writes in a different register. Everything left here is checkable without reading prose:
        # the molecule parses, the stated change is the change RDKit finds, every cited residue is
        # in this prompt, and the edit is analogue-sized. Intent QUALITY goes to the agent panel,
        # which is what a panel is for. `states an intent` is still reported, as a description of
        # the output rather than as a term of the score.
        if change_ok and grounded and edit_sane:
            t['COHERENT (all terms)'] += 1
            if shown < a.dump:
                shown += 1
                print('--- coherent example ---\n%s\n  -> %s\n' % (' '.join(body.split())[:300], smi))

    n = max(1, t['generations'])
    print('arm %s | %d generations' % (a.arm or os.path.basename(a.gens), t['generations']))
    for k in ('parses', 'states an intent', 'states_change', 'change_matches_molecule',
              'cites a residue', 'all cited residues are in the prompt',
              'CITES A RESIDUE NOT IN THE PROMPT', 'edit is a plausible analogue',
              'COHERENT (all terms)'):
        print('  %-38s %5d  (%5.1f%%)' % (k, t[k], 100.0 * t[k] / n))
    if t['states_change']:
        print('  of those that state a change, it matches the molecule: %.1f%%'
              % (100.0 * t['change_matches_molecule'] / t['states_change']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
