#!/usr/bin/env python
"""The rung-3 prompt renderer, RECOVERED FROM THE DATA because its producer is gone.

WHY THIS FILE EXISTS. data/ladder/rung3_*.jsonl is an ORPHAN ARTIFACT: no file in the repo on
either box renders "quadrant -x-y: ... nearest wall 3.3 A; 47% of contacts on the attack side",
so the script that built the corpus the top rung was trained on is not on disk. #84 is the
precedent for what that costs.

Any ZAP70 prompt must match the trained format EXACTLY. #248 is the standing warning: rung 2
appears to destroy rung 1's 59.7% EXACT down to 0.0%, and "format mismatch" is a live alternative
explanation to "catastrophic forgetting". Hand-writing a plausible-looking prompt would put the
ZAP70 numbers on the wrong side of that same ambiguity. My own first attempt was wrong in two
ways at once -- a collapsed pocket rendering and a generic task line where the corpus uses an
OP-SPECIFIC one -- so eyeballing is demonstrably not good enough.

THE VERIFICATION is the point of the file: --verify re-renders the pocket block for real rung-3
rows from the 56-d vectors in covrxn_clean2 and demands a CHARACTER-EXACT match against the
instruction those rows actually carry. Anything less than 100% means the reconstruction is wrong
and the ZAP70 prompts built from it are not comparable to training.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np

# Order is load-bearing: it is the order pocket_lateral() ravels, and the order the corpus prints.
QUADS = ['-x-y', '+x-y', '-x+y', '+x+y']
SHELLS = ['<4A', '4-7A', '7-10A']
CLASSES = ['hydrophobic', 'aromatic', 'charged', 'polar']

# op -> task clause, read off the corpus (6 ops, 1:1, 2360/2360 rows accounted for).
OP_TASK = {
    'LINK_EXTEND': 'lengthen the linker',
    'LINK_SHORTEN': 'shorten the linker',
    'REPLACE': 'replace a group',
    'GROW': 'grow the substituent',
    'TRIM': 'trim the substituent',
    'NONE': 'make no size change',
}


def render_pocket(vec):
    """The 56-d lateral vector as the VERBOSE text block rung 3 was trained on."""
    v = np.asarray(vec, dtype=float)
    if v.shape[0] != 56:
        sys.exit('FATAL: pocket vector has %d dims, expected 56' % v.shape[0])
    occ = v[:48].reshape(len(QUADS), len(SHELLS), len(CLASSES))
    near, zf = v[48:52], v[52:56]
    lines = []
    for qi, q in enumerate(QUADS):
        parts = []
        for si, sh in enumerate(SHELLS):
            for ci, cl in enumerate(CLASSES):
                n = int(round(occ[qi, si, ci]))
                if n > 0:
                    parts.append('%d %s at %s' % (n, cl, sh))
        if not parts:
            # A quadrant with zero occupancy in every shell prints the word 'open' rather than
            # nothing. 44 of 2360 train rows and 6 of 373 test rows turn on this, and without it
            # the reconstruction stalls at 98.1% -- close enough to look right, wrong enough to
            # put a ZAP70 prompt off-distribution on exactly the rows with the emptiest pockets.
            parts.append('open')
        parts.append('nearest wall %.1f A' % near[qi])
        parts.append('%d%% of contacts on the attack side' % int(round(100 * zf[qi])))
        lines.append('  quadrant %s: %s' % (q, '; '.join(parts)))
    return '\n'.join(lines)


def build_instruction(hit, pocket_vec, op, elec='C'):
    """The full rung-3 instruction. Template and wording taken verbatim from the corpus."""
    if op not in OP_TASK:
        sys.exit('FATAL: op %r is not one of the six the corpus uses: %s'
                 % (op, sorted(OP_TASK)))
    return ('Covalent hit-to-lead. The hit below binds covalently through a %s electrophile. '
            'You are given the binding pocket around the reaction centre, described in the '
            'reaction frame (+z is the attack direction).\n\n'
            'Hit: %s\n\n'
            'Pocket:\n%s\n\n'
            'Task: %s. State which protein residue the warhead reacts with, then give the '
            'analogue.' % (elec, hit, render_pocket(pocket_vec), OP_TASK[op]))


def elec_from_rxn(rxn):
    """Recover the electrophile ELEMENT from the one-hot at the head of the 63-d rxn vector.

    The first pass hardcoded 'C' and matched 86.36% of rows -- the 13.64% that failed are B, S, N
    and friends. A verification that is allowed to pass at 86% is not a verification, so the
    element is read from the vector like everything else.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'stage0'))
    from build_covrxn_features import ELEMS
    block = np.asarray(rxn[:len(ELEMS)], dtype=float)
    return ELEMS[int(block.argmax())] if block.max() > 0 else 'C'


def verify(rung3_path, covrxn_path):
    """Re-render real rows and demand a CHARACTER-EXACT match. Anything else is a failure."""
    # (hit, analogue) is NOT a unique key: the same edit appears in several complexes, with
    # DIFFERENT pockets. Keying on it silently paired rows with another complex's pocket, which
    # looked exactly like a renderer bug -- same 'nearest wall 1.4 A', every count different.
    # Only unambiguous keys can test the renderer; ambiguous ones are counted and reported, not
    # quietly scored.
    cv, dupes = {}, set()
    for l in open(covrxn_path):
        r = json.loads(l)
        k = (r['hit'], r['analogue'], r.get('protein'))
        if k in cv:
            dupes.add(k)
        cv[k] = r
    rows = [json.loads(l) for l in open(rung3_path)]
    matched = ok = ambiguous = 0
    first_bad = None
    for r in rows:
        k = (r['hit'], r['analogue'], r.get('protein'))
        if k in dupes:
            ambiguous += 1
            continue
        src = cv.get(k)
        if src is None:
            continue
        matched += 1
        got = build_instruction(r['hit'], src['pocket'], r['op'], elec_from_rxn(src['rxn']))
        if got == r['instruction']:
            ok += 1
        elif first_bad is None:
            first_bad = (r['instruction'], got)
    print('rung3 rows %d | ambiguous key (skipped) %d | uniquely matched %d | '
          'EXACT instruction match %d (%.2f%%)'
          % (len(rows), ambiguous, matched, ok, 100.0 * ok / max(matched, 1)))
    if first_bad:
        a, b = first_bad
        al, bl = a.split('\n'), b.split('\n')
        print('\nFIRST MISMATCH, line by line:')
        for i in range(max(len(al), len(bl))):
            x = al[i] if i < len(al) else '<missing>'
            y = bl[i] if i < len(bl) else '<missing>'
            if x != y:
                print('  corpus : %s' % x)
                print('  ours   : %s' % y)
    if matched and ok == matched:
        print('\nRECONSTRUCTION VERIFIED on %d rows. ZAP70 prompts built from this renderer are '
              'byte-comparable to what rung 3 was trained on.' % matched)
        return 0
    print('\nRECONSTRUCTION NOT VERIFIED. Do NOT build ZAP70 prompts from this renderer.')
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--rung3', default='data/ladder/rung3_train.jsonl')
    ap.add_argument('--covrxn', default='data/covrxn_clean2/train.jsonl')
    a = ap.parse_args()
    if a.verify:
        return verify(a.rung3, a.covrxn)
    ap.error('nothing to do; pass --verify or import render_pocket/build_instruction')


if __name__ == '__main__':
    sys.exit(main())
