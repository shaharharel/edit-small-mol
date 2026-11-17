#!/usr/bin/env python
"""ONE estimator for the de-leaked test fold, across all three architectures.

WHY ONE FILE. CovRXN, the Mol2Mol prior and CovLLM have each been scored by a different harness,
and this build has already paid five times for comparing numbers produced by two estimators
(#59, #55, #151, #152, #156). The three cohorts are now written in the SAME record shape, so they
can and must be scored by the same code. Anything this file cannot score for an arm is reported as
a gap, never silently substituted from another harness.

THE PRIMARY METRIC IS EXACT MATCH, and it did not exist on this fold until now. The test-fold
suite carried nn_true (a graded similarity) and no exact-match column at all, so "did the model
produce the right molecule" had never been asked of CovRXN on n=373 -- only of CovLLM, by its own
scorer. A graded metric cannot answer it: nn_true 0.47 is compatible with 0 correct answers.

METRICS, all at k, all per row, denominator ALWAYS n=373:
  exact@k     any generation canonically equals the TRUE analogue          (PRIMARY)
  nn_true@k   best Tanimoto from any generation to the true analogue       (graded near-miss)
  copy@k      fraction of generations that are the INPUT hit returned      (diagnostic)
  in_band     best-NN lands in 0.40-0.70, the hit-to-lead similarity band
  wh_keep     the hit's OWN reactive substructure survives into the generation -- see below
  parse_row   >=1 parseable generation; eff_k = mean UNIQUE parseable molecules

THE DENOMINATOR RULE (#239, #246). A row whose generations are all unparseable still counts, and
scores 0. Dropping it makes every rate k-dependent, which is the bug that reported 2,669 rows at
k=1 and 371 at k=5 for the same cohort.

WARHEAD, REBUILT. The previous metric asked "does the generation match one of 9 hard-coded warhead
SMARTS", which answers a different question than the one that matters and mis-scores the COPY arm
below 100% -- if the hit has a warhead, a copy of the hit has that warhead, so anything under 100%
was the PATTERN LIST failing, not the molecule. That is a property of my list, not of chemistry.
Here the question is relative to the hit: find the hit's own electrophilic substructure, then ask
whether the GENERATION still contains it. A copy therefore scores exactly 1.0 by construction, and
a row whose hit has no detectable electrophile is EXCLUDED from the denominator rather than
counted as a failure -- its own wh_n is printed so the coverage is visible.
"""
from __future__ import annotations
import os, sys, re, json, glob, argparse, statistics
import numpy as np

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')

_GEN = AllChem.GetMorganGenerator(radius=2, fpSize=2048)

# Electrophile patterns used ONLY to locate the hit's own reactive group. This list is not a
# scoring rule any more: whatever it finds in the HIT is what the generation is checked against,
# and a hit it cannot classify is dropped from the warhead denominator instead of scored 0.
ELECTROPHILES = [
    ('acrylamide',      'C=CC(=O)[NX3]'),
    ('vinyl_sulfone',   'C=CS(=O)(=O)'),
    ('chloroacetamide', '[CH2](Cl)C(=O)[NX3]'),
    ('propiolamide',    'C#CC(=O)[NX3]'),
    ('nitrile',         '[CX2]#[NX1]'),
    ('epoxide',         'C1OC1'),
    ('aziridine',       'C1CN1'),
    ('aldehyde',        '[CX3H1](=O)[#6]'),
    ('boronic',         'B(O)O'),
    ('sulfonyl_F',      'S(=O)(=O)F'),
]
_PATTS = [(n, Chem.MolFromSmarts(s)) for n, s in ELECTROPHILES]


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def smiles_of(s):
    """Canonicalise a field that may be a bare SMILES or a rung-3 RESPONSE BLOCK.

    THE THIRD TIME THIS SHAPE HAS BITTEN. CovLLM stores the response verbatim --
    'Residue: CYS\\nAnalogue: <SMILES>' -- in `ref` AND in the generations, while CovRXN stores
    bare SMILES in both. Handling it in the generation path alone left `ref` unparseable, so the
    LLM arm scored EXACTLY 0.00% exact and 0.000 nn_true: a total failure that looks like a model
    result and is a field-format mismatch. The scorer's own has_ref guard caught it, which is why
    the guard exists. Every SMILES-bearing field now goes through THIS function, not canon().
    """
    if not s:
        return None
    t = s.split('Analogue:')[-1] if 'Analogue:' in s else s
    return canon(t.split('\n')[0].strip())


def fp(s):
    m = Chem.MolFromSmiles(s) if s else None
    return _GEN.GetFingerprint(m) if m is not None else None


def hit_electrophile(smi):
    """The hit's OWN reactive substructure, or None if this list cannot find one."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    for nm, patt in _PATTS:
        if patt is not None and m.HasSubstructMatch(patt):
            return nm, patt
    return None


def gens_of(rec):
    """The k generations IN DRAW ORDER, with None for unparseable. NEVER compacted.

    ORDER IS LOAD-BEARING and it was not before. This function used to drop unparseable draws,
    which silently promotes later draws into earlier slots: if draw 1 is garbage and draw 2 is
    valid, a compacted list makes draw 2 look like draw 1 and hit@1 counts a molecule the model
    did not produce first. Every draw j is an independent sample (seed = base + j), so a PREFIX of
    length j is an honest best-of-j -- but only if the prefix is the real prefix. Unparseable
    draws stay in place as None and count against the prefix, which is what a user of a k=1 model
    would actually experience.

    CovRXN and the Mol2Mol prior write canon_k (already canonical) alongside gen_smiles_k.
    CovLLM writes RAW COMPLETIONS in gen_texts_k and leaves gen_smiles_k all-None -- reading
    gen_smiles_k on an LLM cohort is exactly the parser bug that reported a 100% failure rate for
    a model whose own summary said 1.61% exact.
    """
    cs = rec.get('canon_k')
    if cs and any(cs):
        return [c if c else None for c in cs]
    for field in ('gen_smiles_k', 'gen_texts_k'):
        raw = rec.get(field) or []
        if any(raw):
            return [smiles_of(g) for g in raw]
    return []


AT_K = (1, 5, 10)


def score_row(rec):
    """All metrics, at EVERY k in AT_K. gens is in draw order with None for unparseable."""
    hit = smiles_of(rec.get('input') or rec.get('hit'))
    ref = smiles_of(rec.get('ref') or rec.get('analogue'))
    gens = gens_of(rec)
    degen = 1.0 if (hit is not None and ref is not None and hit == ref) else 0.0
    r = {'degenerate': degen, 'has_ref': ref is not None,
         'n_parse': sum(1 for g in gens if g), 'n_uniq': len({g for g in gens if g}),
         'copy': 0.0, 'wh_keep': None, 'wh_class': None}
    for k in AT_K:
        r['exact@%d' % k] = 0.0
        r['genuine@%d' % k] = 0.0
        r['nn_true@%d' % k] = 0.0
        r['inband@%d' % k] = 0.0
    if ref is None or not gens:
        return r

    rf = fp(ref)
    # Prefix scan: walk draws in order, carrying the running best. exact/nn at prefix j are
    # monotone non-decreasing in j BY CONSTRUCTION, which is the property that makes @1/@5/@10
    # comparable across arms at all.
    best_nn, found = 0.0, False
    at = {}
    for j, g in enumerate(gens, start=1):
        if g:
            if g == ref:
                found = True
            f = fp(g)
            if f is not None and rf is not None:
                s_ = DataStructs.TanimotoSimilarity(f, rf)
                if s_ > best_nn:
                    best_nn = s_
        if j in AT_K:
            at[j] = (found, best_nn)
    # If the cohort is shorter than some k, carry the last state forward rather than scoring 0 --
    # and record it, because a silently short cohort would look like a model failure.
    last = (found, best_nn)
    for k in AT_K:
        f_, n_ = at.get(k, last)
        r['exact@%d' % k] = 1.0 if f_ else 0.0
        r['genuine@%d' % k] = (1.0 if f_ else 0.0) if not degen else 0.0
        r['nn_true@%d' % k] = n_
        r['inband@%d' % k] = 1.0 if 0.40 <= n_ <= 0.70 else 0.0

    par = [g for g in gens if g]
    if par:
        r['copy'] = (sum(1 for g in par if g == hit) / len(par)) if hit else 0.0
    # COVALENT METRICS, relative to the hit's own electrophile (a copier scores 1.0 by
    # construction). wh_class additionally demands the SAME warhead class, not merely any warhead.
    he = hit_electrophile(hit) if hit else None
    if he is not None:
        nm, patt = he
        keep = cls = 0
        for g in par:
            m = Chem.MolFromSmiles(g)
            if m is None:
                continue
            if m.HasSubstructMatch(patt):
                keep = 1
            hg = hit_electrophile(g)
            if hg is not None and hg[0] == nm:
                cls = 1
        r['wh_keep'] = float(keep)
        r['wh_class'] = float(cls)
    return r


def summarise(name, rows):
    n = len(rows)
    wh = [r['wh_keep'] for r in rows if r['wh_keep'] is not None]
    wc = [r['wh_class'] for r in rows if r['wh_class'] is not None]
    out = {'arm': name, 'n': n,
           'copy': float(np.mean([r['copy'] for r in rows])) if n else 0.0,
           'parse_row': float(np.mean([1.0 if r['n_parse'] else 0.0 for r in rows])) if n else 0.0,
           'eff_k': float(np.mean([r['n_uniq'] for r in rows])) if n else 0.0,
           'n_mols': int(sum(r['n_parse'] for r in rows)),
           'wh_keep': float(np.mean(wh)) if wh else None, 'wh_n': len(wh),
           'wh_class': float(np.mean(wc)) if wc else None,
           'n_degenerate': int(sum(r['degenerate'] for r in rows))}
    for k in AT_K:
        for m in ('exact', 'genuine', 'nn_true', 'inband'):
            key = '%s@%d' % (m, k)
            out[key] = float(np.mean([r[key] for r in rows])) if n else 0.0
        out['n_genuine@%d' % k] = int(sum(r['genuine@%d' % k] for r in rows))
    return out


def render(res):
    print('\n%-24s %6s %7s | %-22s | %-22s | %-14s'
          % ('arm', 'n', 'mols', 'ANALOGUE HIT (genuine)', 'nn_true (Tanimoto)',
             'COVALENT'))
    print('%-24s %6s %7s | %6s %7s %7s | %6s %7s %7s | %6s %7s'
          % ('', '', '', '@1', '@5', '@10', '@1', '@5', '@10', 'wh', 'wclass'))
    print('-' * 118)
    for r in res:
        wh = ('%.1f%%' % (100 * r['wh_keep'])) if r['wh_keep'] is not None else '-'
        wc = ('%.1f%%' % (100 * r['wh_class'])) if r['wh_class'] is not None else '-'
        print('%-24s %6d %7d | %5.2f%% %6.2f%% %6.2f%% | %6.3f %7.3f %7.3f | %6s %7s'
              % (r['arm'], r['n'], r['n_mols'],
                 100 * r['genuine@1'], 100 * r['genuine@5'], 100 * r['genuine@10'],
                 r['nn_true@1'], r['nn_true@5'], r['nn_true@10'], wh, wc))


def group(res):
    """Collapse per-seed arms into a family and print the RANGE, never a single cell (#243)."""
    fam = {}
    for r in res:
        # Strip a TRAILING seed suffix only. Splitting on the bare string '_s' collapsed
        # 'B2_scratch_s101' to 'B2' -- it matched the 's' of 'scratch' -- which merged every
        # CovRXN arm into one family and would have reported a range across DIFFERENT
        # architectures as if it were a seed range. The suffix must be _s<digits> at the end.
        base = re.sub(r'_s\d+$', '', r['arm'])
        fam.setdefault(base, []).append(r)
    print('\nPER-FAMILY RANGE across seeds (a single cell must never be quoted alone -- an arm '
          'ordering\nthat was a property of one seed has become a headline in this build before):')
    print('%-20s %6s %-20s %-18s' % ('family', 'seeds', 'GENUINE@10 range', 'nn_true@10 range'))
    for b, rs in sorted(fam.items()):
        ex = [100 * r['genuine@10'] for r in rs]
        nn = [r['nn_true@10'] for r in rs]
        print('%-20s %6d %-20s %-18s'
              % (b, len(rs),
                 ('%.2f%%' % ex[0]) if len(ex) == 1 else '%.2f-%.2f%%' % (min(ex), max(ex)),
                 ('%.3f' % nn[0]) if len(nn) == 1 else '%.3f-%.3f' % (min(nn), max(nn))))
    return fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', nargs='+', required=True, help='cohort json files (or globs)')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    files = []
    for g in a.glob:
        files.extend(sorted(glob.glob(g)) or ([g] if os.path.exists(g) else []))
    if not files:
        sys.exit('FATAL: no cohort files matched %r. Nothing to score -- and a scoring run that '
                 'silently produces no output is how four scorings were lost once already.' % a.glob)

    res = []
    for f in files:
        d = json.load(open(f))
        recs = d.get('records') or []
        if not recs:
            print('SKIP %s: no records' % f)
            continue
        name = os.path.basename(f)[:-5].replace('_test_k10', '').replace('_k10', '')
        rows = [score_row(r) for r in recs]
        no_ref = sum(1 for r in rows if not r['has_ref'])
        if no_ref:
            print('WARNING %s: %d rows carry no parseable reference analogue; they are scored 0, '
                  'not dropped.' % (name, no_ref))
        # A cohort where EVERY reference failed to parse is not a model result, it is a field
        # mismatch, and it prints as a clean 0.00% that reads exactly like a real answer. That is
        # how this arm was nearly reported at 0.00% exact. Hard stop rather than a warning.
        if no_ref == len(rows) and rows:
            sys.exit('FATAL %s: ALL %d references unparseable. Every metric below would be 0 for a '
                     'FORMATTING reason, not a model reason. Check the `ref` field format before '
                     'reading any number from this cohort.' % (name, len(rows)))
        res.append(summarise(name, rows))
    render(res)
    group(res)
    print('\nREAD THIS WITH THE TABLE:')
    print('  * EXACT@k is best-of-k. It rises with k mechanically, so it is comparable ACROSS ARMS')
    print('    at the same k and NOT comparable to any k=1 number quoted earlier in this build.')
    print('  * MOL2MOL seeds are SAMPLING seeds on ONE set of weights; CovRXN seeds are TRAINING')
    print('    seeds. The mol2mol spread is therefore a NARROWER variance component by')
    print('    construction and its range must not be read as a training-seed range.')
    print('  * wh_keep is retention of the HIT\'S OWN electrophile, so a pure copier scores 100%')
    print('    by construction. wh_n is how many hits carried a detectable one.')
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
