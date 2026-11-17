#!/usr/bin/env python
"""COHORT-LEVEL EVALUATION — one script, four panels, runnable on any (anchor, generated) cohort.

PURPOSE. Model checkpoints are hours away; this exists so that when they land the evaluation is
already coined AND already tested against real cohorts generated in the past. Nothing here needs a
GPU or a checkpoint: the input is a CSV/JSONL with an anchor column and a generated column.

THE PANELS, in the order they must be read:

  P0 INTEGRITY   Is there anything to evaluate at all? Parse rate, COPY rate, no-op rate, internal
                 duplication. This panel runs FIRST and gates the rest, because #235 is on the
                 books: the ladder scorer called a PURE-COPY model 100% novel. A cohort that is
                 68% verbatim copies of its own input (#231) can post excellent diversity and
                 property numbers while containing no design at all. Every downstream panel is
                 therefore reported TWICE -- once on all parsed rows, once on the COPY-EXCLUDED
                 denominator (#246's clean-denominator lesson).

  P1 DISTRIBUTION  GuacaMol/MOSES-style quality: validity, uniqueness, novelty vs a reference set,
                 internal diversity, scaffold count, and per-descriptor KL divergence against the
                 reference. guacamol/moses/fcd are NOT installed here and are not silently faked:
                 the standard metrics that need only rdkit are computed directly, and FCD -- which
                 needs a pretrained ChemNet -- is reported as UNAVAILABLE rather than approximated.
                 TOP-SCAFFOLD SHARE is surfaced prominently because #188 is the binding scope
                 limit on this whole project: 75% of one pool was a single ring system appearing in
                 0.6% of real covalent ligands, a 125x enrichment that sat in no stamp anywhere.

  P2 COVALENT    Warhead retention vs the anchor, warhead-class distribution, electrophile
                 presence. STRUCTURAL ONLY. #9 stands: do NOT score generations on a covalent-fit
                 claim -- no metric on disk supports one, and #8 measured 292 cofolds where every
                 covalent metric came back null or wrong-signed. This panel says what the molecule
                 IS, never how well it would react.

  P3 RETROSPECTIVE  Against the 10 famous covalent programs (BTK/ibrutinib, EGFR/osimertinib,
                 KRAS_G12C/sotorasib, MPRO/nirmatrelvir, ...). Reported PER PROGRAM, never pooled.
                 Every similarity number carries a RANDOM-DRAW NULL, because #233 is the cautionary
                 case: a molecule sat at T=0.198 from a target set and looked meaningful until the
                 random-draw median turned out to be 0.211 -- i.e. BELOW chance. A similarity
                 without its null is not a result.

WHAT THIS SCRIPT WILL NOT DO. It will not pool across programs, will not report a covalent-fit
score, will not compute novelty without naming the reference set, and will not report any
similarity without its null. Each of those has already cost this project a withdrawn finding.
"""
from __future__ import annotations
import argparse
import collections
import csv
import json
import math
import os
import random
import sys

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, Descriptors, QED, Crippen
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

# Warhead SMARTS. Deliberately a SMALL, named set: these are the electrophiles that actually occur
# in the corpus (#133 measured acrylamide at 96.16% of one pool -- the monoculture is the finding,
# so the classifier must be able to SEE the minority classes, not lump them).
WARHEADS = [
    ('acrylamide',      Chem.MolFromSmarts('[CX3](=O)[NX3][#6]')),   # amide N adjacent, checked w/ vinyl below
    ('vinyl_ketone',    Chem.MolFromSmarts('C=CC(=O)')),
    ('chloroacetamide', Chem.MolFromSmarts('ClCC(=O)N')),
    ('nitrile',         Chem.MolFromSmarts('[NX1]#[CX2]')),
    ('epoxide',         Chem.MolFromSmarts('C1OC1')),
    ('aldehyde',        Chem.MolFromSmarts('[CX3H1](=O)[#6]')),
    ('boronic',         Chem.MolFromSmarts('B(O)O')),
    ('sulfonyl_F',      Chem.MolFromSmarts('S(=O)(=O)F')),
    ('disulfide',       Chem.MolFromSmarts('[#16][#16]')),
    ('michael_acceptor', Chem.MolFromSmarts('C=C[CX3]=[OX1]')),
]


def canon(s, strip_iso=True):
    """Canonical SMILES. ISOTOPES ARE STRIPPED BY DEFAULT.

    #216/#125: the raw-string comparison is a blind spot -- a `keep` leak measured 0.00% until
    dummy isotopes were stripped, then jumped to 14.42%. A copy that differs only by an isotope
    label is a copy. Comparing raw strings understates duplication, always in the flattering
    direction.
    """
    if not s or not isinstance(s, str):
        return None
    m = Chem.MolFromSmiles(s.strip())
    if m is None:
        return None
    if strip_iso:
        for a in m.GetAtoms():
            a.SetIsotope(0)
    try:
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def fp(m, nbits=2048):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nbits)


def panel0_integrity(rows):
    """Parse / copy / no-op / duplication. GATES EVERYTHING ELSE."""
    n = len(rows)
    parsed = [r for r in rows if r['gen_c']]
    copies = [r for r in parsed if r['anc_c'] and r['gen_c'] == r['anc_c']]
    uniq = {r['gen_c'] for r in parsed}
    out = {
        'n_rows': n,
        'n_parsed': len(parsed),
        'parse_rate': len(parsed) / n if n else 0.0,
        'n_copy_of_anchor': len(copies),
        'copy_rate': len(copies) / len(parsed) if parsed else 0.0,
        'n_unique_generated': len(uniq),
        'internal_uniqueness': len(uniq) / len(parsed) if parsed else 0.0,
        'n_noncopy': len(parsed) - len(copies),
    }
    return out


def _desc(m):
    return {
        'MW': Descriptors.MolWt(m),
        'logP': Crippen.MolLogP(m),
        'TPSA': Descriptors.TPSA(m),
        'QED': QED.qed(m),
        'HBD': Descriptors.NumHDonors(m),
        'HBA': Descriptors.NumHAcceptors(m),
        'rings': Descriptors.RingCount(m),
        'rotb': Descriptors.NumRotatableBonds(m),
        'heavy': m.GetNumHeavyAtoms(),
    }


def _kl(p_vals, q_vals, bins=20):
    """KL(P||Q) over a shared histogram — GuacaMol's KL-divergence benchmark, computed directly
    since guacamol is not installed. Laplace-smoothed so an empty bin cannot produce inf."""
    if not p_vals or not q_vals:
        return None
    lo = min(min(p_vals), min(q_vals)); hi = max(max(p_vals), max(q_vals))
    if hi <= lo:
        return 0.0
    w = (hi - lo) / bins
    P = [1.0] * bins; Q = [1.0] * bins
    for v in p_vals:
        P[min(int((v - lo) / w), bins - 1)] += 1
    for v in q_vals:
        Q[min(int((v - lo) / w), bins - 1)] += 1
    sp = sum(P); sq = sum(Q)
    return sum((P[i] / sp) * math.log((P[i] / sp) / (Q[i] / sq)) for i in range(bins))


def panel1_distribution(mols, ref_mols, rng, sample=1500):
    """Distribution quality. `mols` should be the COPY-EXCLUDED set when that denominator is used."""
    if not mols:
        return {'note': 'no molecules'}
    smis = [Chem.MolToSmiles(m) for m in mols]
    scafs = []
    for m in mols:
        try:
            scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            pass
    sc = collections.Counter(scafs)
    top_share = (sc.most_common(1)[0][1] / len(scafs)) if scafs else None

    # internal diversity on a sample -- full pairwise is O(n^2) and 5000 rows is 12.5M pairs
    sub = mols if len(mols) <= sample else rng.sample(mols, sample)
    fps = [fp(m) for m in sub]
    tot, cnt = 0.0, 0
    for i in range(len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:])
        tot += sum(sims); cnt += len(sims)
    intdiv = 1.0 - (tot / cnt) if cnt else None

    d = [_desc(m) for m in mols]
    out = {
        'n': len(mols),
        'n_unique_smiles': len(set(smis)),
        'n_murcko_scaffolds': len(sc),
        'scaffolds_per_mol': len(sc) / len(mols),
        'top_scaffold_share': top_share,          # #188: the monoculture check
        'internal_diversity': intdiv,
        'diversity_sample_n': len(sub),
        'FCD': 'UNAVAILABLE (fcd/ChemNet not installed; not approximated)',
        'descriptors_median': {k: sorted(x[k] for x in d)[len(d) // 2] for k in d[0]},
    }
    if ref_mols:
        rd = [_desc(m) for m in ref_mols]
        refset = {Chem.MolToSmiles(m) for m in ref_mols}
        out['novelty_vs_reference'] = sum(1 for s in set(smis) if s not in refset) / len(set(smis))
        out['reference_n'] = len(ref_mols)
        out['KL_divergence'] = {k: _kl([x[k] for x in d], [x[k] for x in rd]) for k in d[0]}
    else:
        out['novelty_vs_reference'] = None
        out['KL_divergence'] = 'no reference set supplied -- novelty is UNDEFINED, not 1.0'
    return out


def warhead_classes(m):
    """All matching classes (multi-label). Overlapping by construction -- see primary_class."""
    hits = []
    for name, patt in WARHEADS:
        if patt is not None and m.HasSubstructMatch(patt):
            hits.append(name)
    # acrylamide is the amide pattern AND a vinyl; the amide SMARTS alone over-fires on any amide
    if 'acrylamide' in hits and 'michael_acceptor' not in hits and 'vinyl_ketone' not in hits:
        hits.remove('acrylamide')
    return hits


# ONE class per molecule, most-specific first. WHY THIS EXISTS, caught by running this script on a
# real past cohort before any model landed: acrylamide, vinyl_ketone and michael_acceptor all match
# the SAME acrylamide, so counting CLASS HITS instead of MOLECULES returned 4579/4579/4579 and a
# "top class share" of 33.2%. The true share is ~99.9% -- one chemotype. The monoculture check is
# the entire reason this panel exists (#188: 75% of a pool was one ring system, 125x enriched, in
# no stamp anywhere), and the hit-counting version would have REPORTED THE MONOCULTURE AS ABSENT.
# Same defect as #223, where warhead labels split one class into two across 8,719 rows.
CLASS_PRIORITY = ['chloroacetamide', 'sulfonyl_F', 'epoxide', 'boronic', 'disulfide',
                  'nitrile', 'aldehyde', 'acrylamide', 'vinyl_ketone', 'michael_acceptor']


def primary_class(hits):
    for c in CLASS_PRIORITY:
        if c in hits:
            return c
    return None


def panel2_covalent(rows_parsed):
    """STRUCTURAL warhead accounting. Explicitly NOT a covalent-fit claim (#9)."""
    anc_has, gen_has, retained, n_pairs = 0, 0, 0, 0
    cls = collections.Counter()        # PRIMARY class, one vote per MOLECULE
    multi = collections.Counter()      # multi-label presence, for transparency
    for r in rows_parsed:
        gm = Chem.MolFromSmiles(r['gen_c'])
        if gm is None:
            continue
        gh = warhead_classes(gm)
        pc = primary_class(gh)
        if pc:
            cls[pc] += 1
        for c in gh:
            multi[c] += 1
        gen_has += bool(gh)
        if r['anc_c']:
            am = Chem.MolFromSmiles(r['anc_c'])
            if am is not None:
                ah = warhead_classes(am)
                n_pairs += 1
                anc_has += bool(ah)
                if ah and gh and set(ah) & set(gh):
                    retained += 1
    n = len(rows_parsed)
    return {
        'n_scored': n,
        'generated_with_warhead': gen_has,
        'generated_warhead_rate': gen_has / n if n else None,
        'anchor_with_warhead': anc_has,
        'pairs_compared': n_pairs,
        'warhead_class_RETAINED': retained,
        'warhead_retention_rate': retained / anc_has if anc_has else None,
        'primary_class_counts': dict(cls.most_common()),
        'top_class_share': (cls.most_common(1)[0][1] / sum(cls.values())) if cls else None,
        'multilabel_hit_counts': dict(multi.most_common()),
        'share_note': 'top_class_share is over PRIMARY class, one vote per MOLECULE. The '
                      'multilabel counts overlap (acrylamide/vinyl_ketone/michael_acceptor all '
                      'match one acrylamide) and must NOT be used as a denominator.',
        'NOT_CLAIMED': 'structural only -- no covalent-fit, reactivity or potency claim (#9, #8)',
    }


def panel3_programs(mols, programs, rng, n_null=2000):
    """Per-program nearest-neighbour similarity, EACH WITH ITS RANDOM-DRAW NULL (#233).

    Two directions, because they answer different questions:
      cohort_to_program  for each generated mol, its max T to any program member -- "does the
                         cohort look like this chemotype at all"
      program_to_cohort  for each program member, its max T to the cohort -- "did the cohort
                         RECOVER this drug series", which is the retrospective question
    """
    if not mols or not programs:
        return {'note': 'no cohort or no program sets loaded'}
    cfps = [fp(m) for m in mols]
    out = {}
    for name, pmols in programs.items():
        if not pmols:
            continue
        pfps = [fp(m) for m in pmols]
        c2p = [max(DataStructs.BulkTanimotoSimilarity(f, pfps)) for f in cfps]
        p2c = [max(DataStructs.BulkTanimotoSimilarity(f, cfps)) for f in pfps]
        # NULL: random pairs drawn from the SAME two pools. If the cohort's similarity does not
        # beat this, there is no signal -- #233 is exactly the case where it did not.
        nulls = []
        for _ in range(min(n_null, len(cfps) * len(pfps))):
            nulls.append(DataStructs.TanimotoSimilarity(rng.choice(cfps), rng.choice(pfps)))
        nulls.sort()
        med = lambda xs: sorted(xs)[len(xs) // 2]
        out[name] = {
            'program_n': len(pmols),
            'cohort_to_program_median_maxT': med(c2p),
            'program_to_cohort_median_maxT': med(p2c),
            'program_to_cohort_best': max(p2c),
            'random_draw_median_T': med(nulls),
            'random_draw_p95_T': nulls[int(0.95 * len(nulls))],
            'BEATS_NULL': med(c2p) > nulls[int(0.95 * len(nulls))],
        }
    return out


def load_rows(path, anchor_col, gen_col):
    rows = []
    if path.endswith('.jsonl'):
        for line in open(path):
            d = json.loads(line)
            rows.append({'anchor': d.get(anchor_col, ''), 'gen': d.get(gen_col, '')})
    else:
        with open(path) as fh:
            for d in csv.DictReader(fh):
                rows.append({'anchor': d.get(anchor_col, ''), 'gen': d.get(gen_col, '')})
    for r in rows:
        r['anc_c'] = canon(r['anchor'])
        r['gen_c'] = canon(r['gen'])
    return rows


def load_programs(path):
    """Program sets: {name: [smiles,...]} json, or a dir of <NAME>.smi files."""
    progs = {}
    if not path or not os.path.exists(path):
        return progs
    if os.path.isdir(path):
        for f in sorted(os.listdir(path)):
            nm = os.path.splitext(f)[0]
            p = os.path.join(path, f)
            if f.endswith('.smi') or f.endswith('.txt'):
                progs[nm] = [l.split()[0] for l in open(p) if l.strip()]
            elif f.endswith('.jsonl') and nm != 'manifest':
                # build_covalent_programs.py output: one JSON per molecule. 'canon' is the
                # deduplicated canonical SMILES it keyed on; fall back to the raw field.
                rows = [json.loads(l) for l in open(p) if l.strip()]
                progs[nm] = [r.get('canon') or r.get('smiles') for r in rows
                             if r.get('canon') or r.get('smiles')]
    else:
        progs = json.load(open(path))
    out = {}
    for k, v in progs.items():
        ms = [Chem.MolFromSmiles(s) for s in v]
        out[k] = [m for m in ms if m is not None]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True, help='CSV or JSONL with anchor + generated columns')
    ap.add_argument('--anchor-col', default='anchor')
    ap.add_argument('--gen-col', default='generated')
    ap.add_argument('--reference', default='', help='SMILES file: the TRAIN set novelty is measured against')
    ap.add_argument('--ref-col', default='')
    ap.add_argument('--programs', default='', help='json {name:[smiles]} or dir of <NAME>.smi')
    ap.add_argument('--seed', type=int, default=20260924)
    ap.add_argument('--out', default='')
    ap.add_argument('--max-ref', type=int, default=5000)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    rows = load_rows(a.cohort, a.anchor_col, a.gen_col)
    p0 = panel0_integrity(rows)

    parsed = [r for r in rows if r['gen_c']]
    noncopy = [r for r in parsed if not (r['anc_c'] and r['gen_c'] == r['anc_c'])]
    mols_all = [Chem.MolFromSmiles(r['gen_c']) for r in parsed]
    mols_all = [m for m in mols_all if m is not None]
    mols_nc = [Chem.MolFromSmiles(r['gen_c']) for r in noncopy]
    mols_nc = [m for m in mols_nc if m is not None]

    ref_mols = []
    if a.reference:
        smis = []
        if a.reference.endswith('.csv') and a.ref_col:
            with open(a.reference) as fh:
                smis = [d[a.ref_col] for d in csv.DictReader(fh)]
        else:
            smis = [l.strip().split()[0] for l in open(a.reference) if l.strip()]
        if len(smis) > a.max_ref:
            smis = rng.sample(smis, a.max_ref)
        ref_mols = [Chem.MolFromSmiles(s) for s in smis]
        ref_mols = [m for m in ref_mols if m is not None]

    programs = load_programs(a.programs)

    res = {
        'cohort': a.cohort,
        'seed': a.seed,
        'P0_integrity': p0,
        'P1_distribution_ALL': panel1_distribution(mols_all, ref_mols, rng),
        'P1_distribution_COPY_EXCLUDED': panel1_distribution(mols_nc, ref_mols, rng),
        'P2_covalent_ALL': panel2_covalent(parsed),
        'P2_covalent_COPY_EXCLUDED': panel2_covalent(noncopy),
        'P3_programs_COPY_EXCLUDED': panel3_programs(mols_nc, programs, rng),
    }

    # Human-readable summary, with the gate stated first.
    print('=' * 78)
    print('COHORT: %s' % a.cohort)
    print('=' * 78)
    print('P0 INTEGRITY  (gates everything below)')
    print('  rows %d | parsed %d (%.1f%%) | COPIES OF ANCHOR %d (%.1f%%) | unique %d (%.1f%%)'
          % (p0['n_rows'], p0['n_parsed'], 100 * p0['parse_rate'], p0['n_copy_of_anchor'],
             100 * p0['copy_rate'], p0['n_unique_generated'], 100 * p0['internal_uniqueness']))
    if p0['copy_rate'] > 0.20:
        print('  *** COPY RATE > 20%% -- every panel below is reported on BOTH denominators for')
        print('      exactly this reason (#231/#235). Read the COPY_EXCLUDED column.')
    for key in ('P1_distribution_COPY_EXCLUDED', 'P2_covalent_COPY_EXCLUDED'):
        print('\n%s' % key)
        for k, v in res[key].items():
            if isinstance(v, float):
                print('  %-28s %.4f' % (k, v))
            elif isinstance(v, (int, str)):
                print('  %-28s %s' % (k, v))
            elif isinstance(v, dict):
                print('  %-28s %s' % (k, json.dumps(v)[:200]))
    if programs:
        print('\nP3 PROGRAMS (per program, NEVER pooled; each vs its own random-draw null)')
        print('  %-14s %8s %10s %10s %10s  %s'
              % ('program', 'n', 'coh→prog', 'prog→coh', 'null_p95', 'beats_null'))
        for nm, v in res['P3_programs_COPY_EXCLUDED'].items():
            print('  %-14s %8d %10.4f %10.4f %10.4f  %s'
                  % (nm, v['program_n'], v['cohort_to_program_median_maxT'],
                     v['program_to_cohort_median_maxT'], v['random_draw_p95_T'],
                     'YES' if v['BEATS_NULL'] else 'no'))
    else:
        print('\nP3 PROGRAMS: no program sets supplied -- retrospective panel NOT run')

    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1, default=str)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
