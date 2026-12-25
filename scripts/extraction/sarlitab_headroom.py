#!/usr/bin/env python3
"""Measure how much of sarlitAB's drop pile is recoverable, before spending a training run on it.

A+B yielded 549 train rows against A-alone's 492 -- a 12% gain from doubling the paper corpus,
which is not what the submissions suggested was in there. 1,794 candidates were dropped, and two of
the six reasons look like infrastructure rather than data:

  'no UniProt target' (644). The builder reads the accession's UniProt from `UNP` lines in the
  mmCIF, falling back on `expected_pairs.json`. Tranche B's papers are disjoint from version A's,
  so `expected_pairs.json` covers none of them, and whatever the mmCIF does not state is lost.
  `v2_entry_meta.json` already holds a UniProt list for all 112,039 PDB entries, pulled from the
  PDB API when tranche B's paper pool was selected. It is a strictly better source than a regex
  over a file, and it was sitting unused.

  "A's chemical component not identifiable" (940). Compound A is matched to a deposited component
  by EXACT canonical SMILES equality. A worker deriving a structure from an IUPAC name will not
  reproduce the deposited ligand's protonation, tautomer or stereo-annotation, so an exact match
  fails on pairs that are in fact the same compound. This script counts how many match on
  connectivity alone -- InChIKey's first block, which ignores stereochemistry and protonation but
  is still an identity claim about the skeleton, not a similarity guess.

Nothing here writes a dataset. It prints what a patched builder would recover, so the decision to
patch is made on a number.
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
V6 = os.path.join(ROOT, 'experiments', 'covalentformer', 'v6')
sys.path.insert(0, V6)

from rdkit import Chem, RDLogger                                          # noqa: E402

RDLogger.DisableLog('rdApp.*')

import build_sarlita_arm as BA                                            # noqa: E402
import evidence_v4 as E                                                   # noqa: E402


def skeleton(smi):
    """InChIKey first block: connectivity only, blind to stereo and protonation state."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m).split('-')[0]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default=os.path.join(V6, 'sft_out_sarlitAB', 'sft_pocket.jsonl'))
    ap.add_argument('--meta', default=os.path.join(ROOT, 'data', 'source_papers',
                                                   'v2_entry_meta.json'))
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.arm)]
    ex = [r for r in rows if r['split'] == 'excluded']
    print('%d excluded candidates' % len(ex))
    print(json.dumps(dict(collections.Counter(r['reject_reason'] for r in ex).most_common()),
                     indent=1))

    meta = json.load(open(a.meta))

    # ---- reason 1: the target the mmCIF did not state ---------------------------------------
    no_tgt = [r for r in ex if r['reject_reason'].startswith('no UniProt')]
    got = [r for r in no_tgt if (meta.get(r['pdb']) or {}).get('uniprot')]
    print('\nno-target drops          %5d' % len(no_tgt))
    print('  accession in v2_entry_meta with a UniProt  %5d  (%d distinct accessions)'
          % (len(got), len({r['pdb'] for r in got})))
    print('  still unresolved                           %5d' % (len(no_tgt) - len(got)))

    # ---- reason 2: the component an exact SMILES match could not find ------------------------
    no_comp = [r for r in ex if r['reject_reason'].startswith("A's chemical component")]
    print('\nunidentifiable-component drops %5d  (%d distinct accessions)'
          % (len(no_comp), len({r['pdb'] for r in no_comp})))

    ccd_skel, recovered, checked = {}, 0, 0
    per_acc = collections.defaultdict(list)
    for r in no_comp:
        per_acc[r['pdb']].append(r)
    for n, (pdb, group) in enumerate(sorted(per_acc.items()), 1):
        comps, _uni = BA.cif_facts(pdb)
        for code in sorted(comps):
            if code not in ccd_skel:
                try:
                    m, _names = E.ccd_mol(code)
                    ccd_skel[code] = skeleton(Chem.MolToSmiles(m)) if m else None
                except Exception:
                    ccd_skel[code] = None
        present = {ccd_skel[c] for c in comps if ccd_skel.get(c)}
        for r in group:
            sk = skeleton(r['input_smiles'])
            checked += 1
            if sk and sk in present:
                recovered += 1
        if n % 100 == 0:
            print('  %d/%d accessions scanned, %d recovered' % (n, len(per_acc), recovered))

    print('  compound A parsed and checkable            %5d' % checked)
    print('  matches a deposited component on skeleton  %5d' % recovered)
    print('  genuinely absent from the structure        %5d' % (checked - recovered))

    print('\nceiling if both are patched: %d + %d + %d = %d train rows'
          % (549, len(got), recovered, 549 + len(got) + recovered))
    print('(the two sets can overlap only if a row was dropped twice, which it cannot be -- '
          'reject() fires once per candidate, on the first failing guard, so target drops were '
          'never component-checked and may fail there instead.)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
