#!/usr/bin/env python
"""W3 stage 2: the leakage check, which runs BEFORE any generation or scoring.

A "late" molecule that already sits in the SFT corpus is not held out, and a hit on it
measures recall of training data, not prospective design. This script answers, for every
series, how much of it the model has already seen -- and it runs first on purpose, because
run afterwards it becomes a way to explain away a disappointing number.

Three levels of contamination are reported separately, because they mean different things:

  exact      the late molecule's canonical SMILES appears in the corpus. Fatal: a hit on
             this molecule is memorisation.
  near       a trivial variant of a corpus molecule: SAME Bemis-Murcko scaffold and within
             NEAR_DHEAVY heavy atoms. Nearly as bad as exact -- a one-atom variant of a
             training example is not a prediction.

             This criterion replaced a Tanimoto >= 0.9 test, which a positive control
             showed to be inert. Appending one methyl to a corpus molecule moved Morgan
             Tc to 0.485-0.771, never >= 0.9, because these molecules are small enough
             that one atom changes a large fraction of their bit vector. For scale,
             aspirin -- structurally unrelated to anything in the corpus -- scores 0.52.
             A fingerprint threshold high enough to avoid flagging aspirin is far too
             high to catch a true near-duplicate, so the test is structural instead of
             fingerprint-based and the max-Tc distribution is reported as data, not a gate.
  early_seen the EARLY (prompt) molecule is in the corpus. Not disqualifying on its own,
             but it means the model recognises the chemotype, so a hit is interpolation
             inside a known series rather than extrapolation to a new one.

Output marks each series usable / degraded / unusable. Only `usable` series carry the
headline claim; the others are reported separately rather than quietly dropped.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V6 = os.path.join(ROOT, 'experiments/covalentformer/v6')


def _rd():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as rfg
    RDLogger.DisableLog('rdApp.*')
    return Chem, DataStructs, rfg


def scaffold_index(smis):
    """Murcko scaffold -> sorted heavy-atom counts of the corpus molecules carrying it.

    Keyed on scaffold because that is the part a near-duplicate cannot change: a trivial
    variant of a training molecule keeps the ring system and moves a substituent.
    """
    Chem, _, _ = _rd()
    from rdkit.Chem.Scaffolds import MurckoScaffold
    idx = {}
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            sc = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
        except Exception:
            continue
        if sc and is_substantial(sc):
            idx.setdefault(sc, []).append(m.GetNumHeavyAtoms())
    return idx


def is_substantial(scaffold_smiles, min_atoms=10, min_rings=2):
    """Is this scaffold specific enough that sharing it means anything?

    Needed because a negative control failed without it: aspirin, caffeine and ibuprofen
    were all flagged as near-duplicates of the training corpus. Their Murcko scaffolds are
    bare benzene and purine, which the corpus of course also contains at a similar heavy
    atom count, so the criterion fired on a shared functional-group ring rather than on a
    shared chemotype. Same trap the series extractor hit with a 32-member 'benzene series'.
    """
    Chem, _, _ = _rd()
    m = Chem.MolFromSmiles(scaffold_smiles)
    return bool(m and m.GetNumHeavyAtoms() >= min_atoms
                and m.GetRingInfo().NumRings() >= min_rings)


def load_corpus(arms):
    """Every molecule the model could have seen: both sides of every training pair.

    Both sides matter. A molecule that only ever appeared as a prompt input is still a
    molecule whose structure the model was shown.
    """
    Chem, _, _ = _rd()
    smis = set()
    files = []
    for arm in arms:
        d = os.path.join(V6, arm)
        for fn in ('sft_pocket.jsonl', 'sft_blind.jsonl'):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                files.append(p)
    for p in files:
        for line in open(p):
            try:
                r = json.loads(line)
            except Exception:
                continue
            for k in ('input_smiles', 'analogue_smiles'):
                s = r.get(k)
                if s:
                    smis.add(s)
    canon = set()
    for s in smis:
        m = Chem.MolFromSmiles(str(s))
        if m:
            canon.add(Chem.MolToSmiles(m))
    return canon, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--series', default=os.path.join(
        ROOT, 'data/tier4_scored/sec7_retrospective_series.json'))
    ap.add_argument('--arms', nargs='*', default=['sft_out_g3g4_intent_int_ext'],
                    help='SFT corpora the evaluated checkpoint was trained on')
    ap.add_argument('--near-dheavy', type=int, default=2,
                    help='same Murcko scaffold and within this many heavy atoms = near-duplicate')
    ap.add_argument('--near-tc', type=float, default=0.9,
                    help='recorded for reference only; no longer gates the verdict')
    ap.add_argument('--out', default=os.path.join(
        ROOT, 'results/paper_evaluation/sec7_retrospective_leakage.json'))
    a = ap.parse_args()

    Chem, DataStructs, rfg = _rd()
    from rdkit.Chem.Scaffolds import MurckoScaffold as Murcko
    corpus, files = load_corpus(a.arms)
    print('corpus: %d unique molecules from %d files' % (len(corpus), len(files)))
    for f in files:
        print('   ', os.path.relpath(f, ROOT))
    if not corpus:
        print('\nNO CORPUS FOUND -- refusing to certify any series as clean.')
        return 1

    cscaf = scaffold_index(corpus)
    print('corpus Murcko scaffolds: %d distinct' % len(cscaf))
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    cfps = []
    for s in corpus:
        m = Chem.MolFromSmiles(s)
        if m:
            cfps.append(gen.GetFingerprint(m))
    print('corpus fingerprints: %d' % len(cfps))

    series = json.load(open(a.series))['series']
    out = []
    for s in series:
        cut = s['cutoff_year']
        early = [m for m in s['members'] if m['year'] <= cut]
        late = [m for m in s['members'] if m['year'] > cut]

        def canon(x):
            m = Chem.MolFromSmiles(str(x['smiles']))
            return Chem.MolToSmiles(m) if m else None

        late_c = [(m, canon(m)) for m in late]
        early_c = [(m, canon(m)) for m in early]

        n_exact = sum(1 for _, c in late_c if c and c in corpus)
        n_early_seen = sum(1 for _, c in early_c if c and c in corpus)

        n_near = 0
        max_tcs = []
        for m, c in late_c:
            if not c or c in corpus:
                continue
            mm = Chem.MolFromSmiles(c)
            if mm is None:
                continue
            # structural near-duplicate test (size-robust); see module docstring
            try:
                sc = Chem.MolToSmiles(Murcko.GetScaffoldForMol(mm))
            except Exception:
                sc = None
            if sc and sc in cscaf and is_substantial(sc):
                nh = mm.GetNumHeavyAtoms()
                if min(abs(nh - x) for x in cscaf[sc]) <= a.near_dheavy:
                    n_near += 1
            # fingerprint similarity recorded as data, not used as a gate
            if cfps:
                max_tcs.append(max(DataStructs.BulkTanimotoSimilarity(
                    gen.GetFingerprint(mm), cfps)))

        n_late = len(late)
        contaminated = n_exact + n_near
        frac = contaminated / max(1, n_late)
        if n_exact == 0 and n_near == 0:
            verdict = 'usable'
        elif frac <= 0.25:
            verdict = 'degraded'
        else:
            verdict = 'unusable'

        out.append(dict(
            target_chembl_id=s['target_chembl_id'], target_name=s['target_name'],
            scaffold=s['scaffold'], stratum=s['stratum'], cutoff_year=cut,
            n_early=len(early), n_late=n_late,
            late_exact_in_corpus=n_exact, late_near_in_corpus=n_near,
            early_in_corpus=n_early_seen,
            late_max_tc_median=(round(float(sorted(max_tcs)[len(max_tcs)//2]), 3)
                                if max_tcs else None),
            late_max_tc_max=(round(max(max_tcs), 3) if max_tcs else None),
            contaminated_frac=round(frac, 3), verdict=verdict))
        print('%-14s %-9s cut %d  early %3d late %3d | exact %3d near %3d earlyseen %3d -> %s'
              % (s['target_chembl_id'], s['stratum'], cut, len(early), n_late,
                 n_exact, n_near, n_early_seen, verdict))

    import collections
    c = collections.Counter(o['verdict'] for o in out)
    cs = collections.Counter(o['verdict'] for o in out if o['stratum'] == 'covalent')
    print('\nverdicts: %s' % dict(c))
    print('covalent stratum only: %s' % dict(cs))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'series': out, 'arms': a.arms, 'near_tc': a.near_tc,
               'corpus_size': len(corpus)}, open(a.out, 'w'), indent=1)
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
