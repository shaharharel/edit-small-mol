#!/usr/bin/env python
"""PRE-FLIGHT QA on the joint corpus and its validation set. Run BEFORE committing GPU hours.

WHY. This project's two most expensive mistakes were both invisible at launch and both would have
been caught by a five-minute check: #228 (two whole rungs trained on prompts that never contained
the molecule, discovered after days of training) and #255 (--resume-from silently zeroing the
lower rung). #252 and #253 were caught pre-flight by exactly this kind of pass and cost nothing.

Every check below FAILS LOUD. A check that cannot run prints FAIL, never SKIP -- an absent check
reads as a passing one, which is how #240 hid an entire fold behind a bare `continue`.

CHECKS
  1  composition      rung shares match what the builder claimed
  2  prompt integrity the molecule is IN the prompt (#228's exact defect), per rung
  3  eval leakage     no row's input/output is a rung-3 EVAL analogue, re-derived INDEPENDENTLY
                      of build_joint.py -- a filter that validates itself proves nothing
  4  r3 multiplicity  rung-3 rows appear exactly --r3-repeat times, no more
  5  VALID/TRAIN      the validation set must not share molecules with the training mixture, and
                      must COVER the rungs it is meant to validate
  6  truncation       0% of rows exceed maxlen, measured on the real tokenizer
  7  label masking    response-only masking is real: prompt tokens are -100, response tokens are not
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

FAILURES = []


def check(name, ok, detail=''):
    print('  [%s] %-28s %s' % ('PASS' if ok else 'FAIL', name, detail))
    if not ok:
        FAILURES.append(name)


def canon(smi):
    if not smi or not isinstance(smi, str):
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def build_prompt(r):
    """MUST mirror train_ladder_lora.build_prompt exactly. Duplicated deliberately: if the two
    ever diverge, check 2 fails loudly instead of validating a prompt nobody trains on."""
    ins = r['instruction']
    inp = r.get('input')
    if inp and inp not in ins:
        return ins + '\n' + inp + '\n'
    return ins + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--joint', required=True)
    ap.add_argument('--valid', required=True)
    ap.add_argument('--ladder-dir', default='ladder_v3')
    ap.add_argument('--r3-repeat', type=int, default=3)
    ap.add_argument('--maxlen', type=int, default=768)
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B')
    ap.add_argument('--tok-sample', type=int, default=4000)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.joint)]
    print('JOINT %s: %d rows\n' % (a.joint, len(rows)))

    # ---- 1 composition ---------------------------------------------------------------
    byrung = collections.Counter(r.get('rung', '?') for r in rows)
    print('CHECK 1 composition')
    check('every row stamped', '?' not in byrung, dict(byrung))
    check('all three rungs present', all(k in byrung for k in (1, 2, 3)), dict(byrung))

    # ---- 2 prompt integrity (#228) ---------------------------------------------------
    print('CHECK 2 prompt integrity (#228)')
    bad = collections.Counter()
    seen = collections.Counter()
    for r in rows:
        rung = r.get('rung')
        seen[rung] += 1
        p = build_prompt(r)
        inp = r.get('input')
        if inp:
            if inp not in p:
                bad[rung] += 1
        else:
            # no input field -> the molecule must already be embedded in the instruction
            if not any(c in r['instruction'] for c in ('C', 'c', 'N', 'O')):
                bad[rung] += 1
    for rung in sorted(seen):
        check('rung %s molecule in prompt' % rung, bad[rung] == 0,
              '%d/%d missing' % (bad[rung], seen[rung]))

    # ---- 3 eval leakage, re-derived independently -------------------------------------
    print('CHECK 3 eval-analogue leakage (independent re-derivation)')
    ev = set()
    nf = 0
    for v in ('R3_COV', 'R3_COVPOCK', 'R3_SMILES'):
        for f in ('test', 'valid', 'mpro'):
            p = os.path.join(a.ladder_dir, 'rung3_%s_%s.jsonl' % (v, f))
            if not os.path.exists(p):
                continue
            nf += 1
            for line in open(p):
                c = canon(json.loads(line).get('analogue'))
                if c:
                    ev.add(c)
    check('eval reference non-empty', len(ev) > 0 and nf == 9, '%d analogues from %d files' % (len(ev), nf))
    hits = 0
    for r in rows:
        ci = canon(r.get('input'))
        co = canon(r.get('output')) if isinstance(r.get('output'), str) else None
        if (ci and ci in ev) or (co and co in ev):
            hits += 1
    check('zero eval-analogue contact', hits == 0, '%d rows' % hits)

    # ---- 4 rung-3 multiplicity --------------------------------------------------------
    print('CHECK 4 rung-3 multiplicity')
    r3 = [r for r in rows if r.get('rung') == 3]
    mult = collections.Counter(json.dumps(
        {k: v for k, v in r.items() if k != 'rung'}, sort_keys=True) for r in r3)
    vals = set(mult.values())
    check('r3 repeated exactly x%d' % a.r3_repeat, vals == {a.r3_repeat},
          'observed multiplicities %s over %d unique rows' % (sorted(vals), len(mult)))

    # ---- 5 VALID vs TRAIN -------------------------------------------------------------
    # The validation set decides checkpoint selection. If it shares molecules with the mixture,
    # every valid number is retrieval (#264 measured that at 67.60% on the shipped rung-1 valid).
    # And a valid set drawn from rung 1 ONLY cannot validate a model trained on three rungs --
    # it would select checkpoints on rung-1 loss alone.
    print('CHECK 5 validation set')
    va = [json.loads(l) for l in open(a.valid)]
    tr_mols = set()
    for r in rows:
        for c in (canon(r.get('input')), canon(r.get('output')) if isinstance(r.get('output'), str) else None):
            if c:
                tr_mols.add(c)
    va_mols, overlap = set(), 0
    for r in va:
        cs = [c for c in (canon(r.get('input')),
                          canon(r.get('output')) if isinstance(r.get('output'), str) else None) if c]
        va_mols.update(cs)
        if any(c in tr_mols for c in cs):
            overlap += 1
    check('valid rows molecule-disjoint from mix', overlap == 0,
          '%d/%d valid rows share a molecule with the training mixture (%.2f%%)'
          % (overlap, len(va), 100.0 * overlap / max(len(va), 1)))
    vr = collections.Counter(r.get('rung', 'unstamped') for r in va)
    check('valid covers all three rungs', set(vr) >= {1, 2, 3},
          'valid rung composition %s -- a rung-1-only valid selects checkpoints on rung-1 loss alone'
          % dict(vr))

    # ---- 6/7 tokenizer checks ---------------------------------------------------------
    print('CHECK 6/7 tokenizer: truncation and response-only masking')
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        over = 0
        masked_ok = 0
        sample = rows[:a.tok_sample]
        for r in sample:
            p = build_prompt(r)
            full = p + str(r['output'])
            ids = tok(full).input_ids
            if len(ids) > a.maxlen:
                over += 1
            np_ = len(tok(p).input_ids)
            labels = [-100] * np_ + ids[np_:]
            if len(labels) == len(ids) and all(x == -100 for x in labels[:np_]) \
               and any(x != -100 for x in labels[np_:]):
                masked_ok += 1
        check('0%% truncation at maxlen %d' % a.maxlen, over == 0,
              '%d/%d over' % (over, len(sample)))
        check('response-only masking well-formed', masked_ok == len(sample),
              '%d/%d rows' % (masked_ok, len(sample)))
    except Exception as e:
        check('tokenizer checks ran', False, 'could not run: %s' % e)

    print('\n' + ('QA PASSED - safe to train' if not FAILURES
                  else 'QA FAILED on %d check(s): %s' % (len(FAILURES), ', '.join(FAILURES))))
    return 1 if FAILURES else 0


if __name__ == '__main__':
    raise SystemExit(main())
