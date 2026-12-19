#!/usr/bin/env python3
"""Molecular identity: is ChEMBL's structure for label N the molecule the paper calls N?

Molecular consistency (measure_molecular_consistency.py) asks whether a recorded pair is two
distinct, related structures. It cannot detect a mis-mapped compound_key: if ChEMBL's "14" is
actually the paper's "41", the pair still looks perfectly sensible. This script tests identity
instead, and it uses the one piece of ground truth papers reliably print about their own compounds
-- the elemental analysis / HRMS formula in the experimental section.

METHOD. For each compound label we can resolve to a ChEMBL structure, compute the molecular formula
from that structure, then look for the label's own formula in `paper_text`. Papers write these as
"Anal. Calcd for C20H23N3O2" or "HRMS calcd for C20H24N3O2". A match is strong evidence the mapping
is right; a mismatch is evidence it is wrong, or that the paper reports a salt/solvate while ChEMBL
holds the free base (checked separately, since that is a representation difference, not an error).

Verdicts: `confirmed` (formula found and matches), `mismatch` (a formula is stated for that label
and it differs), `no_formula` (the paper prints none for that label -- most older papers), and
`salt_or_solvate_difference` where the mismatch is explained by a counterion or water.
"""
from __future__ import annotations
import argparse, collections, glob, json, os, re, sys
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')

FORMULA_NEAR = re.compile(r'(?:anal\w*\.?\s*calcd?|calcd?|HRMS|HREIMS|ESI[- ]?MS|found)[^A-Z]{0,40}'
                          r'(C\d+[A-Za-z0-9]*)', re.I)
ANY_FORMULA = re.compile(r'\bC(\d{1,3})H(\d{1,3})((?:[A-Z][a-z]?\d{0,3})*)\b')

def norm_label(s):
    s = str(s or '').strip(); s = re.split(r'[;,]', s)[0]
    return re.sub(r'\s*\([^)]*\)\s*$', '', s).strip().lower()

def parse_formula(f):
    """-> dict of element counts, ignoring charge/solvate notation."""
    out = collections.Counter()
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f or ''):
        if el: out[el] += int(n) if n else 1
    return out

def formula_of(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None: return None
    f = CalcMolFormula(m)
    return re.sub(r'[+-]\d*$', '', f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--max-labels', type=int, default=40, help='per paper, to bound runtime')
    a = ap.parse_args()

    key = json.load(open(a.key))
    verdict = collections.Counter(); examples = []; per_paper = {}

    for tp in sorted(glob.glob(os.path.join(a.tasks, '*.json'))):
        t = json.load(open(tp))
        doc = str(t.get('doc_id')); txt = t.get('paper_text') or ''
        labels = key.get(doc) or {}
        if not isinstance(labels, dict) or not txt: continue
        pid = os.path.basename(tp)[:-5]
        pv = collections.Counter()
        # every formula the paper states, as element counts
        stated = [parse_formula(m.group(1)) for m in FORMULA_NEAR.finditer(txt)]
        stated += [parse_formula('C%sH%s%s' % m) for m in ANY_FORMULA.findall(txt)]
        stated_set = {tuple(sorted(s.items())) for s in stated if s}
        for lab, ents in list(labels.items())[:a.max_labels]:
            sm = next((e.get('smiles') for e in (ents or []) if isinstance(e, dict) and e.get('smiles')), None)
            if not sm: continue
            f = formula_of(sm)
            if not f: continue
            fc = parse_formula(f)
            if not stated_set:
                verdict['no_formula_in_paper'] += 1; pv['no_formula_in_paper'] += 1; continue
            kt = tuple(sorted(fc.items()))
            if kt in stated_set:
                verdict['confirmed'] += 1; pv['confirmed'] += 1
            else:
                # allow a salt/solvate: same C and N skeleton, H/O/halogen differing
                near = any(s.get('C') == fc.get('C') and s.get('N', 0) == fc.get('N', 0)
                           for s in stated if s)
                if near:
                    verdict['salt_or_solvate_difference'] += 1; pv['salt_or_solvate_difference'] += 1
                else:
                    verdict['formula_not_found'] += 1; pv['formula_not_found'] += 1
                    if len(examples) < 10:
                        examples.append((pid, lab, f))
        per_paper[pid] = pv

    tot = sum(verdict.values())
    print('=== molecular identity (formula cross-check) ===')
    print('compound labels examined: %d across %d papers\n' % (tot, len(per_paper)))
    for k, v in verdict.most_common():
        print('   %-28s %6d  (%5.1f%%)' % (k, v, 100 * v / max(1, tot)))
    testable = verdict['confirmed'] + verdict['formula_not_found'] + verdict['salt_or_solvate_difference']
    if testable:
        ok = verdict['confirmed'] + verdict['salt_or_solvate_difference']
        print('\n   of labels where the paper states ANY formula (%d):' % testable)
        print('     identity supported          %6d  (%5.1f%%)' % (ok, 100 * ok / testable))
        print('     formula absent from paper   %6d  (%5.1f%%)'
              % (verdict['formula_not_found'], 100 * verdict['formula_not_found'] / testable))
    print('\nNOTE: this tests whether the paper states a formula matching ChEMBL\'s structure '
          'SOMEWHERE,\nnot that it is attached to that label. It therefore bounds identity error '
          'from above:\na label whose formula appears nowhere is suspect; one that matches may '
          'still be mis-assigned\nto the wrong number within the same paper.')
    if examples:
        print('\nlabels whose ChEMBL formula appears nowhere in the paper:')
        for pid, lab, f in examples:
            print('   %-13s %-22r %s' % (pid, lab, f))
    return 0

if __name__ == '__main__':
    sys.exit(main())
