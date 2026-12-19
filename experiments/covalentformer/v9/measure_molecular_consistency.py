#!/usr/bin/env python3
"""Molecular consistency: do the recorded pairs correspond to real, related structures?

This is one of the three approval metrics. It is deliberately a STRUCTURAL check, independent of
the reasoning text: a pair is molecularly consistent when both members resolve to distinct
structures that stand in an analogue relationship. It does NOT check whether the stated rationale
matches the change -- that is reasoning fidelity, a separate measure, and conflating them was an
earlier error (correction C06).

Resolution comes from the answer key, which maps a paper's compound_key to ChEMBL structures. The
key is never shown to extractors; it is used only here, after the fact.

Four verdicts per pair:
  consistent          both resolve, distinct, Tanimoto in the analogue band
  partially           both resolve and differ, but similarity is outside the band (a very large
                      edit, or a pair that is barely a pair) -- flagged, not condemned, because
                      scaffold hops and hybridisations are real design moves
  contradictory       both resolve to the SAME structure, i.e. the pair asserts a change that the
                      structures say did not happen
  unverifiable        one or both labels have no structure in the key -- a coverage limit of ChEMBL,
                      NOT an extractor error, and reported separately so it cannot be read as one

Usage:
  python experiments/covalentformer/v9/measure_molecular_consistency.py \
      --out-dir data/v9_pilot100/out --tasks data/v9_pilot100/tasks \
      --key data/v9_pilot100/ANSWER_KEY_DO_NOT_SHIP.json
"""
from __future__ import annotations
import argparse, collections, glob, json, os, re, sys

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdFMCS
    RDLogger.DisableLog('rdApp.*')
except ImportError:
    sys.exit('needs rdkit: conda activate quris')

# Analogue band. Below LO a "pair" is two largely unrelated molecules; at 1.0 it is one molecule
# twice. Chosen to be permissive: the point is to catch non-pairs, not to police medicinal
# chemistry, and hybridisations legitimately sit low.
LO, HI = 0.25, 0.999


class NoObservations(ValueError):
    """A rate was asked for over zero examined pairs. 0/0 is not 0% and not 100%."""


class KeyLookupError(LookupError):
    """A paper is absent from the answer key, which is not the same as a paper with no entries.

    `idx.get(doc, ({}, {}))` made every pair in that paper `unverifiable`. A doc-id prefix
    mismatch therefore presented as a ChEMBL coverage limit -- the one verdict the report
    explicitly tells the reader NOT to read as an extraction error -- and nothing said that the
    lookup had missed. Absence of the key is a defect in this script's inputs and must stop it.
    """


def norm_key(s):
    """Compound labels carry disambiguators the key does not: '80(S)', '144(isomers A+B)',
    '51; CIP-36'. Reduce to the bare label so resolution is not defeated by annotation."""
    s = str(s or '').strip()
    s = re.split(r'[;,]', s)[0]
    s = re.sub(r'\s*\([^)]*\)\s*$', '', s)
    return s.strip().lower()


def build_index(key: dict) -> dict:
    """paper_key -> ({exact label: [smiles]}, {normalised label: [smiles] or None}).

    Two maps, and the exact one wins. Normalising alone is WRONG for figure-position labels:
    'Fig 7, Cpd 7; Fig 8, Cpd 3' normalises onto 'Fig 7, Cpd 7', silently overwriting a different
    compound, which made 40 perfectly good pairs look like changes between identical structures.
    A normalised label that more than one distinct structure claims is mapped to None -- ambiguous,
    therefore unverifiable -- rather than resolved to an arbitrary winner.
    """
    idx = {}
    for doc, labels in key.items():
        exact, norm = {}, {}
        if isinstance(labels, dict):
            for lab, entries in labels.items():
                sm = [e.get('smiles') for e in (entries or []) if isinstance(e, dict) and e.get('smiles')]
                if not sm:
                    continue
                exact[str(lab).strip().lower()] = sm
                n = norm_key(lab)
                if n in norm and norm[n] is not None and norm[n][0] != sm[0]:
                    norm[n] = None          # collision between distinct structures
                elif n not in norm:
                    norm[n] = sm
        idx[str(doc)] = (exact, norm)
    return idx


def resolve(maps, label):
    """Exact match first; normalised only as a fallback, and never when it is ambiguous."""
    exact, norm = maps
    k = str(label or '').strip().lower()
    if k in exact:
        return exact[k]
    return norm.get(norm_key(label))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--suffix', default='__a.json')
    ap.add_argument('--report', default=None)
    a = ap.parse_args()

    idx = build_index(json.load(open(a.key)))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    verdict = collections.Counter()
    sims, examples, per_paper = [], [], {}
    big_edits = []

    for f in sorted(glob.glob(os.path.join(a.out_dir, '*' + a.suffix))):
        pid = os.path.basename(f).replace(a.suffix, '')
        tp = os.path.join(a.tasks, pid + '.json')
        if not os.path.exists(tp):
            continue
        doc = str(json.load(open(tp)).get('doc_id'))
        if doc not in idx:
            raise KeyLookupError(
                'paper %s (doc_id %r) is not in the answer key %s. Falling back to an empty '
                'lookup marks every one of its pairs `unverifiable`, which is indistinguishable '
                'from a paper whose labels are genuinely absent from ChEMBL.'
                % (pid, doc, a.key))
        lookup = idx[doc]
        sub = json.load(open(f))
        pv = collections.Counter()
        for e in sub.get('episodes') or []:
            for p in e.get('pair_changes') or []:
                sb = resolve(lookup, p.get('before'))
                sa = resolve(lookup, p.get('after'))
                if not sb or not sa:
                    verdict['unverifiable'] += 1; pv['unverifiable'] += 1
                    continue
                mb, ma = Chem.MolFromSmiles(sb[0]), Chem.MolFromSmiles(sa[0])
                if mb is None or ma is None:
                    verdict['unverifiable'] += 1; pv['unverifiable'] += 1
                    continue
                cb, ca = Chem.MolToSmiles(mb), Chem.MolToSmiles(ma)
                if cb == ca:
                    verdict['contradictory'] += 1; pv['contradictory'] += 1
                    if len(examples) < 12:
                        examples.append((pid, p.get('before'), p.get('after'), 'identical structures'))
                    continue
                from rdkit import DataStructs
                t = DataStructs.TanimotoSimilarity(gen.GetFingerprint(mb), gen.GetFingerprint(ma))
                sims.append(t)
                if LO <= t <= HI:
                    verdict['consistent'] += 1; pv['consistent'] += 1
                else:
                    verdict['partially'] += 1; pv['partially'] += 1
                    big_edits.append((pid, p.get('before'), p.get('after'), round(t, 3)))
        per_paper[pid] = pv

    tot = sum(verdict.values())
    ver = tot - verdict['unverifiable']
    if not tot:
        raise NoObservations(
            'no pair was examined across %d papers, so there is no consistency rate. 0/0 printed '
            'as 0.0%% verifiable, which reads as a measured failure rather than an unrun '
            'measurement.' % len(per_paper))
    print('=== molecular consistency ===')
    print('pairs examined            : %d  (from %d papers)' % (tot, len(per_paper)))
    print('structurally verifiable   : %d  (%.1f%%)' % (ver, 100 * ver / tot))
    if ver:
        print('\nof the verifiable pairs:')
        for k in ('consistent', 'partially', 'contradictory'):
            print('   %-14s %6d   %5.1f%%' % (k, verdict[k], 100 * verdict[k] / ver))
        print('\n   CONSISTENCY = consistent+partially / verifiable = %.1f%%'
              % (100 * (verdict['consistent'] + verdict['partially']) / ver))
        print('   (the approval target is >=98%; `contradictory` is the only true failure)')
    print('\nunverifiable (no ChEMBL structure for a label): %d (%.1f%%) -- a coverage limit, '
          'not an extraction error' % (verdict['unverifiable'], 100 * verdict['unverifiable'] / tot))
    if sims:
        sims.sort()
        print('\nTanimoto over verifiable pairs: p10 %.2f  median %.2f  p90 %.2f'
              % (sims[len(sims)//10], sims[len(sims)//2], sims[9*len(sims)//10]))
    if examples:
        print('\nCONTRADICTORY (a change asserted between identical structures):')
        for pid, b, aft, why in examples:
            print('   %-13s %r -> %r : %s' % (pid, b, aft, why))
    if big_edits:
        big_edits.sort(key=lambda x: x[3])
        print('\nlowest-similarity pairs (scaffold hops / hybridisations, or non-pairs):')
        for pid, b, aft, t in big_edits[:8]:
            print('   %-13s %-14r -> %-14r Tanimoto %.3f' % (pid, b, aft, t))
    if a.report:
        json.dump({'verdicts': dict(verdict), 'per_paper': {k: dict(v) for k, v in per_paper.items()}},
                  open(a.report, 'w'), indent=1)
        print('\nwrote %s' % a.report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
