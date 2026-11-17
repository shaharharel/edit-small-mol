#!/usr/bin/env python
"""THE SHORT POCKET RENDERING (V2 arm), written here for the first time.

#223 pre-registered "verbose vs short pocket rendering" and #225 reported it QA'd, but no short
renderer has ever existed in the repo -- I found `rung3_prompt.py` contains only `render_pocket`.
This file supplies the missing half, and it is a SEPARATE module rather than an edit so the
verbose path that produced every existing rung-3 number stays byte-identical.

WHAT IT DISCARDS, AND WHY THAT IS NOT A CHOICE MADE TONIGHT. The pre-registration states short
discards **36 of 56 dims**. The vector is 48 occupancy (4 quadrants x 3 shells x 4 residue
classes) + 4 nearest-wall + 4 signed-z. Summing occupancy over the four RESIDUE CLASSES leaves
4 x 3 = 12, and 12 + 4 + 4 = 20 kept, 36 discarded -- exactly the filed figure. The spec therefore
pins the compression uniquely: the residue-class labels go and nothing else does. Reconstructing
it any other way would make this a different experiment wearing a pre-registered label.

WHAT SURVIVES: where the pocket is (quadrant), how far (shell), how much (count), how close the
wall is, and how much sits on the attack side. What is lost is WHAT the residues are -- which is
precisely the axis H2 tests: was the model using residue chemistry, or only geometry?

THE OTHER PRE-REGISTERED NUMBERS ARE PREDICTIONS THIS FILE CAN FAIL. #223 says short halves the
prompt (527 -> 254 tokens) and doubles the supervised share (8.9% -> 18.8%). Those are measurable
the moment the corpus is built, and `main()` measures them rather than assuming them, so a
mis-reconstruction announces itself instead of quietly training a mislabelled arm.
"""
from __future__ import annotations
import os, sys, json, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from rung3_prompt import QUADS, SHELLS, CLASSES, OP_TASK, render_pocket   # noqa: E402


def render_pocket_short(vec):
    """The 56-d lateral vector as the SHORT text block: occupancy summed over residue class."""
    v = np.asarray(vec, dtype=float)
    if v.shape[0] != 56:
        sys.exit('FATAL: pocket vector has %d dims, expected 56' % v.shape[0])
    occ = v[:48].reshape(len(QUADS), len(SHELLS), len(CLASSES)).sum(axis=2)
    near, zf = v[48:52], v[52:56]
    lines = []
    for qi, q in enumerate(QUADS):
        parts = ['%d at %s' % (int(round(occ[qi, si])), sh)
                 for si, sh in enumerate(SHELLS) if int(round(occ[qi, si])) > 0]
        if not parts:
            # Same guard, same reason as the verbose renderer: a quadrant empty in every shell
            # prints 'open'. Dropping it puts the emptiest pockets off-distribution.
            parts.append('open')
        parts.append('wall %.1f A' % near[qi])
        parts.append('%d%% attack side' % int(round(100 * zf[qi])))
        lines.append('  %s: %s' % (q, '; '.join(parts)))
    return '\n'.join(lines)


def build_instruction_short(hit, pocket_vec, op, elec='C'):
    """Identical to build_instruction except for the pocket block, so the ONLY difference between
    the V2 arm and rung 3 is the thing under test."""
    if op not in OP_TASK:
        sys.exit('FATAL: op %r is not one of the six the corpus uses: %s' % (op, sorted(OP_TASK)))
    return ('Covalent hit-to-lead. The hit below binds covalently through a %s electrophile. '
            'You are given the binding pocket around the reaction centre, described in the '
            'reaction frame (+z is the attack direction).\n\n'
            'Hit: %s\n\n'
            'Pocket:\n%s\n\n'
            'Task: %s. State which protein residue the warhead reacts with, then give the '
            'analogue.' % (elec, hit, render_pocket_short(pocket_vec), OP_TASK[op]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--covrxn', default='data/covrxn_clean2',
                    help='source of hit/analogue/pocket/op -- the SAME rows rung 3 was built from')
    ap.add_argument('--rung3', default='data/ladder',
                    help='existing VERBOSE rung3 files, read only to compare prompt lengths')
    ap.add_argument('--out', default='data/ladder_short')
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B')
    a = ap.parse_args()

    # The tokenizer is used ONLY for the length report that tests #223's pre-registered numbers.
    # The CORPUS does not need it, and the V100 (the CovRXN box) has no `transformers` installed.
    # Making it optional means the data can be built where the splits live and measured where the
    # tokenizer lives, instead of the build failing on a diagnostic.
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    except Exception as e:
        print('NOTE: no tokenizer here (%s) -- writing the corpus, SKIPPING the length check. '
              'The #223 check must then be run on a host that has one.' % type(e).__name__)
        tok = None
    os.makedirs(a.out, exist_ok=True)

    for split in ('train', 'valid', 'test', 'mpro'):
        src = os.path.join(a.covrxn, '%s.jsonl' % split)
        if not os.path.exists(src):
            print('%-6s SKIP (no %s)' % (split, src)); continue
        rows = [json.loads(l) for l in open(src)]
        vlen, slen, sup = [], [], []
        out = []
        for r in rows:
            pv = r.get('pocket')
            if pv is None or len(pv) != 56:
                sys.exit('FATAL: row lacks a 56-d pocket; the short arm cannot be built from it.')
            elec = r.get('elec', 'C')
            instr_s = build_instruction_short(r['hit'], pv, r['op'], elec)
            # The verbose form is rebuilt from the SAME row so the comparison is exact rather than
            # a comparison against a differently-filtered file.
            instr_v = ('Covalent hit-to-lead. The hit below binds covalently through a %s '
                       'electrophile. You are given the binding pocket around the reaction '
                       'centre, described in the reaction frame (+z is the attack direction).'
                       '\n\nHit: %s\n\nPocket:\n%s\n\nTask: %s. State which protein residue the '
                       'warhead reacts with, then give the analogue.'
                       % (elec, r['hit'], render_pocket(pv), OP_TASK[r['op']]))
            # FIELD NAMES MUST MATCH THE VERBOSE CORPUS EXACTLY. The trainer reads r['output'];
            # my first pass wrote 'response' and V2 died on KeyError before a single step. The
            # verbose rung3 row is ['instruction','output','nucleophile','op','protein','hit',
            # 'analogue'], so the short row is built to the same schema and asserted against it.
            nuc = r.get('nuc_res') or r.get('nucleophile') or 'CYS'
            resp = 'Residue: %s\nAnalogue: %s' % (nuc, r['analogue'])
            if tok is not None:
                vlen.append(len(tok(instr_v)['input_ids']))
                slen.append(len(tok(instr_s)['input_ids']))
                sup.append(len(tok(resp)['input_ids']))
            out.append({'instruction': instr_s, 'output': resp, 'nucleophile': nuc,
                        'op': r['op'], 'protein': r.get('protein'),
                        'hit': r['hit'], 'analogue': r['analogue']})
        # SCHEMA GUARD: a short row that does not carry every key the verbose row carries is a
        # corpus the trainer will reject at run time, which is how this file failed the first time.
        want = {'instruction', 'output', 'nucleophile', 'op', 'protein', 'hit', 'analogue'}
        if out and set(out[0]) != want:
            sys.exit('FATAL: short row schema %s != verbose schema %s'
                     % (sorted(set(out[0])), sorted(want)))
        with open(os.path.join(a.out, 'rung3_%s.jsonl' % split), 'w') as fo:
            for o in out:
                fo.write(json.dumps(o) + '\n')
        if tok is None or not vlen:
            print('%-6s n=%-5d written (length check SKIPPED, no tokenizer)' % (split, len(out)))
        else:
            mv, ms, mr = float(np.mean(vlen)), float(np.mean(slen)), float(np.mean(sup))
            print('%-6s n=%-5d verbose %6.1f tok | short %6.1f tok (%.2fx) | supervised share '
                  '%.1f%% -> %.1f%%'
                  % (split, len(out), mv, ms, ms / mv, 100 * mr / (mv + mr), 100 * mr / (ms + mr)))
    print('\nPRE-REGISTERED (#223): 527 -> 254 tokens, supervised share 8.9%% -> 18.8%%.')
    print('The train row above is the test of that reconstruction -- it can fail.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
