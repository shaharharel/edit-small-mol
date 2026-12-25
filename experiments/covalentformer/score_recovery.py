#!/usr/bin/env python
"""Exact and series recovery on the held-out test set. The primary metric.

  EXACT   the generated molecule canonicalises to the reference analogue for THAT row.
  SERIES  it canonicalises to some OTHER analogue the same paper made -- MINUS this row's own
          input. Counting the input was a real bug: echoing the hit unchanged scored 46.3%,
          double any model, because the hit is itself a member of the paper's series.

NULLS, printed alongside every run, because neither number means anything alone:
  echo-the-input   emit the hit unchanged. Exact and series must both be 0.0%.
  random analogue  draw uniformly from the whole eval set's analogue bag. Scores ~3-4% series by
                   combinatorics alone: a paper's series averages 19.3 of the 1,081 molecules in
                   the bag, so a blind draw lands in the right pool a few percent of the time.
                   A model at 20% series is therefore ~5x a null, not infinitely above zero.

Site discrimination is deliberately NOT here. It is a within-group vocabulary test and it can be
gamed by naming many rings; recovery against the paper's own molecules cannot.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def canon(s):
    """RDKit parses the EMPTY STRING into an empty molecule, not None, so a missing SMILES came
    back as a valid canonical '' and R-only arms scored 100% valid while emitting no molecule at
    all. Reject anything that canonicalises to nothing."""
    t = (s or '').strip()
    if not t:
        return None
    m = Chem.MolFromSmiles(t)
    if m is None or m.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(m) or None


def mol_of(row):
    """Pull the molecule out, whichever shape the arm emits it in.

    Three shapes exist in our files and the first version only handled one:
      joint arm   completion contains a "SMILES:" line after the rationale
      M arm       the PROMPT ends at "SMILES: ", so the completion is the bare molecule with no
                  marker at all -- this made every M-conditioned arm look like it emitted nothing
      either      a precomputed `gen_smiles` field, which the generator writes when it can
    Prefer gen_smiles when present, since it is what the generator itself parsed.
    """
    g = (row.get('gen_smiles') or '').strip()
    if g:
        return g
    c = row.get('completion') or ''
    if 'SMILES:' in c:
        return c.split('SMILES:', 1)[1].strip().split('\n')[0].strip()
    first = c.strip().split('\n')[0].strip()
    return first or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='data/v6_eval/v6_heldout_eval.jsonl')
    ap.add_argument('--arms', nargs='+', required=True, help='label=path')
    a = ap.parse_args()

    ev = [json.loads(l) for l in open(a.eval)]
    by_id = {r.get('eval_id'): r for r in ev}
    # the paper's analogue pool, for series recovery
    pool = collections.defaultdict(set)
    for r in ev:
        c = canon(r.get('ref_analogue_smiles'))
        if c:
            pool[str(r.get('doc_id'))].add(c)
    bag = sorted({c for v in pool.values() for c in v})

    def score(rows):
        n = valid = exact = series = 0
        for r in rows:
            if r is None:
                continue
            e = by_id.get(r.get('eval_id'))
            if e is None:
                continue
            n += 1
            g = canon(mol_of(r))
            if g is None:
                continue
            valid += 1
            own = canon(e.get('ref_analogue_smiles'))
            inp = canon(e.get('input_smiles'))
            ser = pool[str(e.get('doc_id'))] - ({inp} if inp else set())
            if own and g == own:
                exact += 1
            elif g in ser:
                series += 1
        return n, valid, exact, series

    print('%-26s %7s %8s %8s %9s' % ('arm', 'rows', 'valid', 'EXACT', 'SERIES'))
    print('-' * 64)
    for spec in a.arms:
        label, path = spec.split('=', 1)
        if not os.path.exists(path):
            print('%-26s (missing)' % label)
            continue
        rows = [json.loads(l) for l in open(path) if l.strip()]
        n, valid, exact, series = score(rows)
        if not n:
            print('%-26s (no rows matched the eval set)' % label)
            continue
        if valid == 0:
            print('%-26s %7d %8s %8s %9s   <- emits no molecule; needs the R->M pipeline'
                  % (label, n, '0', '-', '-'))
            continue
        print('%-26s %7d %7.1f%% %7.1f%% %8.1f%%'
              % (label, n, 100.0 * valid / n, 100.0 * exact / n, 100.0 * series / n))

    # the two nulls, computed on the same eval set every time
    print('-' * 64)
    ex = se = 0
    for r in ev:
        g = canon(r.get('input_smiles'))
        own = canon(r.get('ref_analogue_smiles'))
        ser = pool[str(r.get('doc_id'))] - ({g} if g else set())
        if g and own and g == own:
            ex += 1
        elif g in ser:
            se += 1
    print('%-26s %7d %7.1f%% %7.1f%% %8.1f%%'
          % ('NULL echo the input', len(ev), 100.0, 100.0 * ex / len(ev), 100.0 * se / len(ev)))
    rng = random.Random(7)
    ex = se = 0
    for r in ev:
        g = bag[rng.randrange(len(bag))]
        own = canon(r.get('ref_analogue_smiles'))
        inp = canon(r.get('input_smiles'))
        ser = pool[str(r.get('doc_id'))] - ({inp} if inp else set())
        if own and g == own:
            ex += 1
        elif g in ser:
            se += 1
    print('%-26s %7d %7.1f%% %7.1f%% %8.1f%%'
          % ('NULL random analogue', len(ev), 100.0, 100.0 * ex / len(ev), 100.0 * se / len(ev)))


if __name__ == '__main__':
    main()
