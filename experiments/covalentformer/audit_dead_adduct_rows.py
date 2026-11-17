#!/usr/bin/env python
"""Find and repair the SFT rows whose prompt asserts a covalent bond on a ligand that cannot form one.

    python experiments/covalentformer/audit_dead_adduct_rows.py                 # audit only
    python experiments/covalentformer/audit_dead_adduct_rows.py --write-clean OUT

THE BUG. A ligand extracted from a covalent complex comes back as the POST-reaction adduct with the
protein atom stripped, so the electrophile is already spent: a Michael acceptor returns as a
saturated amide, a sulfonyl fluoride as a sulfonic acid, a ketone as the thiohemiketal's alcohol.
The contact table is built from the same structure and still prints `COVALENT BOND to CYS909.SG`,
so the row teaches the model that a bond exists on a molecule with nothing to form it with.

Measured before this script existed: 1,115 of 8,917 rows declare a covalent bond and 325 of those
(29.1%) have a dead warhead. The consequences were all verified -- the `warhead_lost` guard was
inert on these prompts, the labelling brief's "keeps the warhead" was vacuous, and a generation
that re-installed a Michael acceptor was reconstructing the prompt's own pre-reaction parent rather
than proposing anything.

WHY THIS DOES NOT RECONSTRUCT THE PARENT. The obvious repair is to run the reaction backwards --
propionamide to acrylamide, sulfonic acid to sulfonyl fluoride. It is the wrong repair, because the
spent adduct is structurally indistinguishable from a compound that was always a saturated amide. A
retro-Michael applied corpus-wide would convert genuine non-covalent propionamides into acrylamides
that were never synthesised, i.e. it would fabricate chemistry in a far larger number of rows than
it fixed. The defensible repair is to stop asserting the bond: the row keeps its molecule and its
geometry and loses the one claim that is false. `--write-clean` rewrites the covalent row of the
table as a plain contact and records the edit, so the training signal is "these atoms are 1.8 A
apart", which is true, instead of "these atoms are bonded", which is not.

Rows whose warhead is intact keep their covalent assertion untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

SRC = os.path.join(ROOT, 'experiments/covalentformer/v6/sft_out_g3g4/sft_pocket.jsonl')
COV_RE = re.compile(r'COVALENT BOND', re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--write-clean', dest='write_clean', default=None,
                    help='emit a corpus with the false covalent assertions demoted to contacts')
    ap.add_argument('--report', default=None, help='write the affected pair list as JSON')
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    from src.data.utils.warheads import find_warhead
    RDLogger.DisableLog('rdApp.*')

    # A THIRD bucket, because two were not enough to be honest.
    #
    # The vocabulary deliberately excludes the bare aldehyde: `warheads.py` restricts aldehydes to
    # the peptidic arrangement (alpha to a nitrogen-bearing carbon) on the grounds that an aryl
    # aldehyde is usually a synthetic handle, and that call was made against evidence of
    # over-matching. But the single largest block of "dead" rows found here is P31947 (14-3-3
    # sigma), whose ligands carry ARYL aldehydes -- and for that target the aldehyde IS the
    # warhead, forming a reversible adduct. Counting those 234 rows as dead would overstate the
    # bug by a factor of two; silently adding aryl aldehydes to the vocabulary would reverse a
    # reviewed decision on the strength of one target. So they are reported separately and left
    # unrepaired, and the choice stays visible instead of being buried in a count.
    ALDEHYDE = Chem.MolFromSmarts('[#6][CX3H1]=[OX1]')

    n = n_cov = n_dead = n_fixed = n_amb = 0
    amb_by_target = Counter()
    by_target = Counter()
    by_class = Counter()
    affected = []
    out = open(a.write_clean, 'w') if a.write_clean else None

    for l in open(a.src):
        r = json.loads(l)
        n += 1
        prompt = r.get('prompt') or ''
        declares = bool(COV_RE.search(prompt))
        if not declares:
            if out:
                out.write(l)
            continue
        n_cov += 1
        inp = r.get('input_smiles')
        wh = find_warhead(inp) if inp else None
        if wh:
            by_class[wh[0]] += 1
            if out:
                out.write(l)
            continue
        # declares a bond, no electrophile in the vocabulary -- but check the excluded class first
        if inp and ALDEHYDE is not None:
            m = Chem.MolFromSmiles(inp)
            if m is not None and m.HasSubstructMatch(ALDEHYDE):
                n_amb += 1
                amb_by_target[r.get('target') or '?'] += 1
                if out:
                    out.write(l)                  # left exactly as it was: not a confirmed bug
                continue
        # declares a bond, has no electrophile
        n_dead += 1
        by_target[r.get('target') or '?'] += 1
        affected.append({'pair': r.get('pair'), 'pdb': r.get('pdb'), 'target': r.get('target'),
                         'split': r.get('split'), 'input_smiles': inp})
        if out:
            lines = prompt.split('\n')
            for i, ln in enumerate(lines):
                if COV_RE.search(ln):
                    # Demote the claim, keep the geometry. The distance is left exactly as it was;
                    # only the word "bond" goes, because the distance is a measurement and the bond
                    # was an inference from a structure whose ligand had already reacted.
                    lines[i] = COV_RE.sub('CLOSE CONTACT (bond not asserted: the deposited ligand '
                                          'is the reacted adduct, so no electrophile remains)', ln)
                    n_fixed += 1
            r2 = dict(r)
            r2['prompt'] = '\n'.join(lines)
            r2['dead_adduct_repaired'] = True
            out.write(json.dumps(r2) + '\n')
    if out:
        out.close()

    print('rows                                %d' % n)
    print('rows declaring a covalent bond      %d' % n_cov)
    # n_cov - n_dead would quietly fold the ambiguous aldehyde rows into "intact" and leave the
    # class breakdown below it short by exactly that many, so the three buckets are counted
    # explicitly and checked to add up.
    n_intact = n_cov - n_dead - n_amb
    print('  of those, warhead INTACT          %d' % n_intact)
    assert n_intact + n_dead + n_amb == n_cov, 'bucket counts do not add up'
    print('  of those, DEAD adduct (the bug)   %d  (%.1f%% of covalent rows)'
          % (n_dead, 100.0 * n_dead / max(1, n_cov)))
    print('  of those, AMBIGUOUS (aldehyde)    %d  -- a class the vocabulary excludes by design;'
          % n_amb)
    print('                                       counted neither way, left unrepaired')
    if amb_by_target:
        print('  ambiguous by target               %s' % dict(amb_by_target.most_common(5)))
    if by_class:
        print('intact warhead classes            %s' % dict(by_class.most_common()))
    if by_target:
        print('dead rows by target               %s' % dict(by_target.most_common(8)))
    if a.write_clean:
        print('\nwrote %s  (%d covalent assertions demoted)' % (a.write_clean, n_fixed))
    if a.report:
        json.dump(affected, open(a.report, 'w'), indent=1)
        print('wrote %s' % a.report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
