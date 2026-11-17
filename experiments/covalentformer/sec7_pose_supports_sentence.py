#!/usr/bin/env python
"""Ask whether the section-7 cofold POSE supports each generated sentence's named contacts.

    python experiments/covalentformer/sec7_pose_supports_sentence.py \
        --sentences sec7_sentences.json --out data/w3_analysis/sec7_pose_support.json

THE POINT. Every section-7 sentence names residues ("spread the substituent near LYS369.CG at
3.67 A toward MET414"). `groundedness` already checks that a named residue appeared in the CONTACT
TABLE we showed the model -- that is a test of copying, not of chemistry. This asks the harder
question: in the model's own predicted complex, is the named residue anywhere near the ligand? A
sentence that names residues on the far side of the protein is reasoning about a pocket it did not
build, and that is a usable filter even if we are generous about the threshold.

WHY A PERCENTILE AND NOT AN ANGSTROM CUTOFF. Picking "4.5 A is a contact" imports a crystallographic
convention into a set of UNCONSTRAINED Boltz poses that are known to be loose here: this cofold run
had no covalent constraint, and mol1's own acrylamide sits 7.49 A from Cys346 (see
sec7_unconstrained_cofold_no_covalent_geometry). Against that pose quality a 4.5 A rule would fail
almost every sentence, including the true ones. So each named residue is scored by its PERCENTILE
among all residue-to-ligand distances in its own structure. A model naming genuine contacts lands
near 0; a model naming residues at random averages 50. The null is the structure itself, so it
absorbs however loose the pose happens to be.

THE COVALENT CLAUSE IS REPORTED, NEVER JUDGED. Sentences assert "retaining the 1.40 A CYS346
covalent bond". This cofold cannot speak to that: it was run unconstrained, so the warhead-to-SG
distance reflects the absence of the constraint rather than the plausibility of the claim. Those
clauses are counted and set aside. Judging them here would manufacture failures out of a known
limitation of the input structures.

Distances are the minimum over heavy atoms of the residue to heavy atoms of the ligand, then the
MEDIAN over the five Boltz models, so one bad model cannot decide a sentence's fate.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PRED = os.path.join(ROOT, 'data/boltz_sec7_145/sec7_out/boltz_results_sec7_stage/predictions')
MANIFEST = os.path.join(ROOT, 'data/boltz_sec7_145/sec7_manifest.json')

RES3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS',
        'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
# LYS369.CG, MET414, CYS346.SG -- the atom suffix is optional and deliberately ignored, because an
# unconstrained pose cannot resolve which atom of a side chain points at the ligand.
RES_RE = re.compile(r'\b(%s)\s?(\d{1,4})\b' % '|'.join(sorted(RES3)))
COV_RE = re.compile(r'covalent', re.I)
LIG = 'LIG1'


def parse_cif(path):
    """-> (ligand_xyz, {(resname, seq): [xyz, ...]}), heavy atoms only, model 1 of the file."""
    lig = []
    res = defaultdict(list)
    with open(path) as fh:
        for line in fh:
            if not (line.startswith('ATOM') or line.startswith('HETATM')):
                continue
            f = line.split()
            if len(f) < 13:
                continue
            if f[2] == 'H':                      # heavy atoms only
                continue
            try:
                xyz = (float(f[10]), float(f[11]), float(f[12]))
            except ValueError:
                continue
            if f[5] == LIG:
                lig.append(xyz)
            else:
                try:
                    seq = int(f[6])
                except ValueError:
                    continue
                res[(f[5], seq)].append(xyz)
    return lig, res


def min_dists(lig, res):
    """-> {(resname, seq): min heavy-atom distance to the ligand}."""
    out = {}
    for key, atoms in res.items():
        best = 1e9
        for ax, ay, az in atoms:
            for bx, by, bz in lig:
                d = (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2
                if d < best:
                    best = d
        out[key] = best ** 0.5
    return out


def median(v):
    v = sorted(v)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sentences', required=True,
                    help='JSON: {canonical_smiles: [row_id, sentence, source]}, or with --by-item '
                         '{cofold_item: [smiles, sentence]}')
    ap.add_argument('--by-item', action='store_true',
                    help='the JSON keys ARE cofold item names. Preferred: section 7 carries '
                         'data-item on every row, so the ligand-to-structure link is exact and '
                         'no SMILES canonicalisation can silently merge or drop a row.')
    ap.add_argument('--pred', default=PRED)
    ap.add_argument('--manifest', default=MANIFEST)
    ap.add_argument('--out', default=None)
    ap.add_argument('--pctl-ok', type=float, default=25.0,
                    help='a named residue counts as pose-supported below this percentile')
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    def can(s):
        m = Chem.MolFromSmiles(s or '')
        return Chem.MolToSmiles(m) if m is not None else None

    sentences = json.load(open(a.sentences))
    man = json.load(open(a.manifest))
    # canonical smiles -> cofold item name
    item_of = {}
    for it in man['items']:
        c = can(it.get('smiles'))
        if c:
            item_of.setdefault(c, it['name'])

    # cache per item: median-over-models distance map
    cache = {}

    def dists_for(item):
        if item in cache:
            return cache[item]
        d = None
        for sub in (item, 'decoy_%s' % item):
            p = os.path.join(a.pred, sub)
            if os.path.isdir(p):
                per = defaultdict(list)
                for f in sorted(os.listdir(p)):
                    if not f.endswith('.cif'):
                        continue
                    lig, res = parse_cif(os.path.join(p, f))
                    if not lig:
                        continue
                    for k, v in min_dists(lig, res).items():
                        per[k].append(v)
                if per:
                    d = {k: median(v) for k, v in per.items()}
                break
        cache[item] = d
        return d

    if a.by_item:
        work = [(k, v[0], k, v[1], 'report#sec7') for k, v in sentences.items()]
    else:
        work = [(k, k, item_of.get(k), v[1], v[2]) for k, v in
                ((kk, [vv[0], vv[1], vv[2]]) for kk, vv in sentences.items())]

    rows = []
    n_no_item = n_no_struct = 0
    for row_id, smi, item, sent, src in work:
        if not item:
            n_no_item += 1
            continue
        d = dists_for(item)
        if not d:
            n_no_struct += 1
            continue
        ordered = sorted(d.values())
        named = []
        for rn, num in RES_RE.findall(sent):
            num = int(num)
            key = (rn, num)
            dist = d.get(key)
            if dist is None:
                # named a residue the structure does not have at that number, or the wrong identity
                actual = [k for k in d if k[1] == num]
                named.append({'res': '%s%d' % (rn, num), 'dist': None,
                              'pctl': None,
                              'identity_mismatch': bool(actual),
                              'actual_at_number': actual[0][0] if actual else None})
                continue
            below = sum(1 for x in ordered if x < dist)
            named.append({'res': '%s%d' % (rn, num), 'dist': round(dist, 2),
                          'pctl': round(100.0 * below / len(ordered), 1),
                          'identity_mismatch': False, 'actual_at_number': None})
        checkable = [x for x in named if x['pctl'] is not None]
        ok = [x for x in checkable if x['pctl'] <= a.pctl_ok]
        rows.append({
            'row_id': row_id, 'item': item, 'smiles': smi, 'sentence': sent, 'source': src,
            'named': named,
            'n_named': len(named), 'n_checkable': len(checkable), 'n_supported': len(ok),
            'frac_supported': (len(ok) / len(checkable)) if checkable else None,
            'median_pctl': median([x['pctl'] for x in checkable]),
            'median_dist': median([x['dist'] for x in checkable]),
            'asserts_covalent': bool(COV_RE.search(sent)),
        })

    print('molecules with a sentence      %d' % len(sentences))
    print('  no cofold item matched       %d' % n_no_item)
    print('  no structure on disk         %d' % n_no_struct)
    print('  scored                       %d' % len(rows))
    scored = [r for r in rows if r['n_checkable']]
    mism = sum(1 for r in rows for x in r['named'] if x['identity_mismatch'])
    absent = sum(1 for r in rows for x in r['named'] if x['pctl'] is None and not x['identity_mismatch'])
    print('\nnamed residues                 %d' % sum(r['n_named'] for r in rows))
    print('  identity mismatch at number  %d  (said e.g. LYS369, that number is another residue)'
          % mism)
    print('  no such residue number       %d' % absent)
    print('\nNULL: a random namer averages percentile 50.0')
    allp = [x['pctl'] for r in rows for x in r['named'] if x['pctl'] is not None]
    print('  median percentile of named residues  %.1f' % (median(allp) or -1))
    print('  median distance of named residues    %.2f A' % (median(
        [x['dist'] for r in rows for x in r['named'] if x['dist'] is not None]) or -1))
    print('  fraction of named residues <= p%.0f    %.1f%%'
          % (a.pctl_ok, 100.0 * sum(1 for p in allp if p <= a.pctl_ok) / max(1, len(allp))))

    print('\nper-molecule support (frac of named residues at or below p%.0f)' % a.pctl_ok)
    buckets = {'all supported': 0, 'most (>=50%)': 0, 'some (<50%)': 0, 'none': 0}
    for r in scored:
        f = r['frac_supported']
        if f == 1.0:
            buckets['all supported'] += 1
        elif f >= 0.5:
            buckets['most (>=50%)'] += 1
        elif f > 0:
            buckets['some (<50%)'] += 1
        else:
            buckets['none'] += 1
    for k, v in buckets.items():
        print('  %-16s %3d  (%.0f%%)' % (k, v, 100.0 * v / max(1, len(scored))))

    cov = sum(1 for r in rows if r['asserts_covalent'])
    print('\nsentences asserting a covalent bond  %d  -- SET ASIDE, not judged: this cofold run was'
          % cov)
    print('   unconstrained, so warhead-to-SG distance measures the missing constraint, not the claim')

    worst = sorted(scored, key=lambda r: (r['frac_supported'], r['median_pctl'] or 0))[:8]
    print('\nweakest sentences (filter candidates)')
    for r in worst:
        print('  %-12s supported %d/%d  median p%.0f / %.1f A'
              % (r['row_id'], r['n_supported'], r['n_checkable'],
                 r['median_pctl'] or -1, r['median_dist'] or -1))
        print('    %s' % r['sentence'][:150])

    if a.out:
        json.dump(rows, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
