#!/usr/bin/env python
"""Give W3's covalent-stratum cofolds the bond constraint they are missing.

WHY THIS EXISTS. The 164 W3 YAMLs were written as plain protein+ligand, with no `constraints`
block -- and 80 of the 164 rows are the covalent stratum. That is exactly the configuration that
produced the sec-7 result: `sec7_manifest.json` says `constraint: "none (unconstrained cofold)"`
and the warhead landed 6.75-16.13 A from Cys346 in all 145 molecules, with the reference binder
mol1 itself at 7.49 A. Every covalent column (d_SG, geom_ok, Burgi-Dunitz, the covvina terms,
k_inact_proxy) was unreportable as a result. Launching W3 unconstrained would buy that twice.

TWO THINGS MUST BE RIGHT, and both are checked rather than assumed:

  the CYSTEINE   Numbering comes from the literature per target, and is then VERIFIED against the
                 sequence actually in the YAML: if residue N is not a cysteine in that exact
                 sequence, the row is refused, not shifted or guessed. Sequence construct and
                 UniProt numbering disagree often enough that an unchecked residue index is how a
                 constraint gets placed on a serine.

  the WARHEAD    `derive_warhead_atom_name` from compute_full_boltz_metrics -- the same canonical-
                 rank logic the scorer uses to MEASURE d_SG. Deriving the constraint with one
                 convention and measuring it with another would silently constrain one atom and
                 score a different one.

A row missing either is written WITHOUT a constraint and listed in the report. An unconstrained
covalent row is not a disaster as long as nobody later reads a covalent number off it, which is
precisely what the sec-7 memory exists to prevent.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from compute_full_boltz_metrics import derive_warhead_atom_name  # noqa: E402

# Target cysteine per covalent programme, UniProt numbering, with the drug that establishes it.
# Every one of these is verified against the YAML's own sequence before use.
CYS = {
    'CHEMBL203':  (797, 'EGFR C797 -- osimertinib/afatinib acrylamide'),
    'CHEMBL3650': (488, 'FGFR1 C488 -- FIIN-2 / PRN1371 P-loop cysteine'),
    'CHEMBL3973': (552, 'FGFR4 C552 -- BLU-554 / H3B-6527'),
    'CHEMBL5251': (481, 'BTK C481 -- ibrutinib'),
    'CHEMBL2148': (909, 'JAK3 C909 -- ritlecitinib'),
    'CHEMBL2959': (442, 'ITK C442 -- covalent ITK series'),
    # Isocitrate dehydrogenase is deliberately absent: the covalent IDH1 literature does not give
    # one agreed residue for this series, and a guessed cysteine is worse than no constraint.
}


def read_seq(text):
    m = re.search(r'sequence:\s*(\S+)', text)
    return m.group(1) if m else None


def read_smiles(text):
    m = re.search(r"smiles:\s*'([^']+)'", text)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yaml-dir', default=os.path.join(ROOT, 'data/w3_cofold_yaml'))
    ap.add_argument('--exclude-target', default=None,
                    help='skip rows for this target (e.g. CHEMBL203 to defer EGFR)')
    ap.add_argument('--apply', action='store_true',
                    help='without this the script only reports what it would change')
    a = ap.parse_args()

    man = json.load(open(os.path.join(a.yaml_dir, 'manifest.json')))
    done = refused = skipped = already = 0
    reasons = {}
    for name, rec in sorted(man.items()):
        p = os.path.join(a.yaml_dir, '%s.yaml' % name)
        if not os.path.exists(p):
            continue
        if rec['stratum'] != 'covalent':
            skipped += 1
            continue
        if a.exclude_target and rec['target'] == a.exclude_target:
            skipped += 1
            continue
        text = open(p).read()
        if 'constraints:' in text:
            already += 1
            continue

        ent = CYS.get(rec['target'])
        if not ent:
            refused += 1
            reasons[name] = 'no literature cysteine for %s' % rec['target']
            continue
        pos, prov = ent
        seq = read_seq(text)
        if not seq or len(seq) < pos or seq[pos - 1] != 'C':
            refused += 1
            reasons[name] = ('residue %d is %r in this construct, not C'
                             % (pos, (seq[pos - 1] if seq and len(seq) >= pos else None)))
            continue
        smi = read_smiles(text) or rec.get('input_smiles')
        atom = derive_warhead_atom_name(smi)
        if not atom:
            refused += 1
            reasons[name] = 'no warhead SMARTS matched the ligand'
            continue

        block = ('constraints:\n  - bond:\n      atom1: [A, %d, SG]\n'
                 '      atom2: [B, 1, %s]\n' % (pos, atom))
        if a.apply:
            open(p, 'w').write(text.rstrip('\n') + '\n' + block)
            rec['constraint'] = {'cys': pos, 'ligand_atom': atom, 'provenance': prov}
        done += 1

    print('covalent rows constrained : %d' % done)
    print('already had a constraint  : %d' % already)
    print('refused (left unconstrained): %d' % refused)
    print('not covalent / excluded   : %d' % skipped)
    for k, v in sorted(reasons.items())[:12]:
        print('   %s: %s' % (k, v))
    if a.apply:
        json.dump(man, open(os.path.join(a.yaml_dir, 'manifest.json'), 'w'), indent=1)
        print('manifest updated with per-row constraint provenance')
    else:
        print('\nDRY RUN -- rerun with --apply to write the YAMLs')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
