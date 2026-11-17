#!/usr/bin/env python
"""SELF-TEST for score_test_k.py: score models whose TRUE answer is known in advance.

WHY. "The eval ran" and "the eval is correct" are different claims, and this build has confused
them repeatedly -- #235 is a scorer that called a pure-copy model 100% novel, #232 is an aux head
reading its own label, #224 is the precedent for fixing it (validate against a model whose score
is derivable by hand). score_test_k.py is NEW and every number in the current head-to-head table
comes out of it. It must be tested against constructed cohorts, not trusted.

THE CONSTRUCTED MODELS, each with a score derivable WITHOUT running anything:

  ORACLE   emits the true analogue k times.
           exact@k MUST be 1.000. GENUINE@k MUST be (n - n_degenerate)/n. nn_true MUST be 1.000.
  COPIER   emits the input hit k times.
           exact@k MUST equal the degenerate rate exactly (hit == analogue on those rows and
           nowhere else). GENUINE@k MUST be 0.000 -- this is the property the whole GENUINE
           column exists to enforce, and #235 is what happens when nobody checks it.
           copy MUST be 1.000. wh_keep MUST be 1.000 (a copy retains the hit's own electrophile
           by construction; anything less indicts the substructure matcher, not the model).
  EMPTY    emits nothing.
           Every metric MUST be 0.000 and n MUST still be the full row count -- the denominator
           rule (#239/#246). If n shrinks, rates are k-dependent and the table is meaningless.
  LLMFMT   the ORACLE, but written in rung-3 response format ('Residue: X\\nAnalogue: <SMILES>')
           in BOTH the generation field and the `ref` field.
           MUST score identically to ORACLE. This is the regression test for the field-format bug
           that made the CovLLM arm read 0.00% exact / 0.000 nn_true -- a total failure that looks
           exactly like a real model result.

A test that cannot fail is not a test, so each expectation is asserted against a derived value,
never against whatever the scorer happens to print.
"""
from __future__ import annotations
import os, sys, json, argparse, subprocess, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from score_test_k import score_row, summarise, smiles_of                  # noqa: E402


def build(rows, mode, k=10):
    out = []
    for r in rows:
        hit, ana = r['hit'], r['analogue']
        if mode == 'oracle':
            g = [ana] * k
        elif mode == 'copier':
            g = [hit] * k
        elif mode == 'empty':
            g = []
        elif mode == 'llmfmt':
            g = ['Residue: CYS\nAnalogue: %s' % ana] * k
        else:
            sys.exit('unknown mode %r' % mode)
        rec = {'input': hit, 'ref': ana, 'gen_smiles_k': g, 'canon_k': None}
        if mode == 'llmfmt':
            # BOTH sides in response format -- that is exactly the shape that broke the real run.
            rec = {'input': hit, 'ref': 'Residue: CYS\nAnalogue: %s' % ana,
                   'gen_smiles_k': [None] * k, 'gen_texts_k': g, 'canon_k': None}
        out.append(rec)
    return out


def check(name, got, want, tol=1e-9):
    ok = abs(got - want) <= tol
    print('  %-34s got %.4f  want %.4f   %s' % (name, got, want, 'OK' if ok else '*** FAIL'))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/covrxn_clean2/test.jsonl')
    ap.add_argument('--k', type=int, default=10)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data)]
    n = len(rows)
    # The degenerate rate is DERIVED from the data, not read off the scorer -- otherwise the test
    # would be checking the scorer against itself.
    n_deg = sum(1 for r in rows
                if smiles_of(r['hit']) is not None
                and smiles_of(r['hit']) == smiles_of(r['analogue']))
    print('data %s | rows %d | DERIVED degenerate rows (hit == analogue): %d (%.2f%%)\n'
          % (a.data, n, n_deg, 100.0 * n_deg / max(n, 1)))

    fails = 0
    results = {}
    for mode in ('oracle', 'copier', 'empty', 'llmfmt'):
        recs = build(rows, mode, a.k)
        s = summarise(mode, [score_row(r) for r in recs])
        results[mode] = s
        print('%s:' % mode.upper())
        if mode in ('oracle', 'llmfmt'):
            for k in (1, 5, 10):
                # The ORACLE emits the analogue on EVERY draw, so it must already be perfect at
                # @1. If @1 < @10 here, the prefix scan is reading draws out of order.
                fails += not check('exact@%d' % k, s['exact@%d' % k], 1.0)
                fails += not check('genuine@%d' % k, s['genuine@%d' % k], (n - n_deg) / n)
                fails += not check('nn_true@%d' % k, s['nn_true@%d' % k], 1.0)
            fails += not check('n (denominator)', s['n'], n)
        elif mode == 'copier':
            for k in (1, 5, 10):
                fails += not check('exact@%d == degenerate rate' % k, s['exact@%d' % k], n_deg / n)
                fails += not check('genuine@%d == 0 (#235 trap)' % k, s['genuine@%d' % k], 0.0)
            fails += not check('copy', s['copy'], 1.0)
            fails += not check('wh_keep (copy retains its own)', s['wh_keep'], 1.0)
            # A copy is the SAME warhead class, not merely some warhead.
            fails += not check('wh_class (copy keeps its class)', s['wh_class'], 1.0)
        elif mode == 'empty':
            fails += not check('exact@10', s['exact@10'], 0.0)
            fails += not check('nn_true@10', s['nn_true@10'], 0.0)
            fails += not check('n (denominator UNCHANGED)', s['n'], n)
            fails += not check('eff_k', s['eff_k'], 0.0)
        print()

    # The format regression: ORACLE and LLMFMT are the SAME MODEL in two encodings and must be
    # indistinguishable on every metric. A gap here is the bug that reported 0.00%/0.000.
    print('FORMAT REGRESSION (oracle vs llmfmt must be identical):')
    for kmet in ('exact@1', 'exact@10', 'genuine@1', 'genuine@10', 'nn_true@1', 'nn_true@10',
                 'copy', 'eff_k'):
        fails += not check(kmet, results['llmfmt'][kmet], results['oracle'][kmet])

    print('\n%s' % ('ALL CHECKS PASSED -- the scorer is validated against four models whose true '
                    'scores are\nderivable by hand, including the copy trap and the field-format '
                    'trap.' if not fails else
                    '*** %d CHECK(S) FAILED -- do NOT quote any number from this scorer.' % fails))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
