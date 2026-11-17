#!/usr/bin/env python
"""Split PocketPair's one-network task into the two networks of the R -> M architecture.

    python experiments/covalentformer/build_rm_corpora.py --src v6/sft_out_g3g4

WHY THIS SPLIT EXISTS. Section 8.3 measured the thing that decides the architecture. Given its own
freely generated rationale the adapter recovers the reference analogue 0.188 of the time; given the
CHEMISTS' rationale forced as a prefix, 0.703; given a DIFFERENT input's rationale, 0.000 -- it
follows whatever sentence it is handed, into the right chemistry or the wrong one. So the molecule
head is not the bottleneck. The rationale is. And in the single-network corpus the rationale is
trained as a side effect of predicting the molecule, on a loss that is dominated by neither.

Two corpora come out, from the same rows, the same split assignment and the same pocket table:

    R   prompt = instruction + target + input SMILES + contact table
        completion = the reviewed sentence, and nothing else

    M   prompt = the same, PLUS the sentence, PLUS the literal token `SMILES:`
        completion = the analogue SMILES, and nothing else

M's prompt is built to be byte-identical to what section 8.3's forced-prefix probe fed the
single-network adapter at inference. That is deliberate: 8.3's oracle arm is then exactly M's
training distribution, so 0.703 stops being a loose upper bound on "some two-stage pipeline" and
becomes the number M is trying to reproduce when it is handed a correct sentence. If M scores far
below 0.703 the split itself lost something; if it scores at it, the whole remaining question is R.

TWO THINGS THIS DOES NOT DO.

  It does not re-split. Train/val assignment is copied per row from the source corpus, which split
  over connected components of the target-PDB graph. Re-deriving it here with a different seed would
  put a pocket R trained on into M's validation set, and the end-to-end number would be measuring
  memorisation of pockets rather than the pipeline.

  It does not drop the REJECT rows. `load_rows_jsonl` asserts that the excluded rows are present and
  carry empty completions; it is the guard that stops a rejected label reaching training. Rebuilding
  without them would trip that assertion, and "fixing" the assertion would remove the guard.

THE SENTENCE / SMILES BOUNDARY. The source completion is `<sentence>\\nSMILES: <smiles>`. Rows whose
completion does not carry exactly one `SMILES:` line are NOT coerced -- they are reported and
dropped from both corpora together, so R and M stay row-aligned. A row split on a guessed boundary
would train R to emit half a molecule.
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = '\nSMILES:'


def split_completion(c):
    """('sentence', 'smiles') or None if the boundary is not unambiguous."""
    if not c or c.count(MARK) != 1:
        return None
    sent, smi = c.split(MARK, 1)
    # Only the RIGHT-hand whitespace comes off the sentence. The source completion opens directly on
    # the first word -- the prompt already ends `### Response:\n` -- so left-stripping would be a
    # no-op on every row today, and lstrip() would silently eat a leading token the day a corpus is
    # built differently. R must open on the same token as the single-network adapter or the two stop
    # being comparable on one scorer. The round-trip assertion below is what actually holds this:
    # M's prompt+completion is byte-identical to the source's prompt+completion.
    sent, smi = sent.rstrip(), smi.strip()
    if not sent.strip() or not smi or '\n' in smi:
        return None
    return sent, smi


# The two clauses of the shared instruction that demand a SMILES line. They are TRUE for the
# single-network arm and for M, and FALSE for R, whose completion is prose only.
#
# An instruction that disagrees with its own completion teaches the model to ignore instructions --
# the same call `build_ether0_schema_v2.py:22-25` already made for that arm, and it paid the same
# cost: the prompt is deliberately NOT byte-identical to the other arms. R can afford that and M
# cannot. M's prompt has to stay byte-identical to the section-8.3 forced-prefix probe or its score
# stops being readable against the 0.703 ceiling; R has no such anchor.
#
# Leaving the conflict in would have cost two things concretely: a zero-shot R baseline becomes
# unmeasurable, because a model obeying the instruction emits a SMILES and scores zero on every
# sentence-only metric; and if trained R's sentences came out worse than the single-network arm's
# free-running sentences, "the split lost something" could not be separated from "the instruction
# contradicted the target".
R_DROP = (" Then give the analogue's SMILES on its own line.\n"
          "Answer with the sentence, then a line of the form 'SMILES: <smiles>'.")
R_ADD = "\nAnswer with the sentence alone; do not write a SMILES."


def r_prompt(p):
    """The shared prompt with the two SMILES-demanding clauses replaced. Refuses on a miss."""
    if R_DROP not in p:
        raise ValueError('R instruction patch did not match; the shared prompt has changed')
    return p.replace(R_DROP, R_ADD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(HERE, 'v6/sft_out_g3g4'))
    ap.add_argument('--out-r', default=os.path.join(HERE, 'v6/sft_out_R_g3g4'))
    ap.add_argument('--out-m', default=os.path.join(HERE, 'v6/sft_out_M_g3g4'))
    ap.add_argument('--arm', default='pocket', choices=['pocket', 'blind'])
    a = ap.parse_args()

    src = os.path.join(a.src, 'sft_%s.jsonl' % a.arm)
    rows = [json.loads(l) for l in open(src)]

    os.makedirs(a.out_r, exist_ok=True)
    os.makedirs(a.out_m, exist_ok=True)
    fr = open(os.path.join(a.out_r, 'sft_%s.jsonl' % a.arm), 'w')
    fm = open(os.path.join(a.out_m, 'sft_%s.jsonl' % a.arm), 'w')

    n = {'excluded': 0, 'written': 0, 'unsplittable': 0}
    for r in rows:
        if r['split'] == 'excluded':
            # Passed through untouched, empty completion and all. Both consumers need them.
            fr.write(json.dumps(r) + '\n')
            fm.write(json.dumps(r) + '\n')
            n['excluded'] += 1
            continue

        parts = split_completion(r.get('completion'))
        if parts is None:
            n['unsplittable'] += 1
            continue
        sent, smi = parts

        rr = dict(r)
        rr['prompt'] = r_prompt(r['prompt'])
        rr['completion'] = sent
        rr['stage'] = 'R'
        fr.write(json.dumps(rr) + '\n')

        rm = dict(r)
        # The forced-prefix form from section 8.3, byte for byte.
        rm['prompt'] = '%s%s\nSMILES:' % (r['prompt'], sent)
        rm['completion'] = ' %s' % smi
        rm['stage'] = 'M'
        # The split must be a re-partition of the same bytes, not a re-rendering of them. If this
        # fires, M's training distribution has drifted from the forced-prefix probe that produced
        # the 0.703 upper bound, and M's score could no longer be read against it.
        assert rm['prompt'] + rm['completion'] == r['prompt'] + r['completion'], \
            'M round-trip differs from source on %s' % r.get('pair')
        assert r['completion'].startswith(rr['completion']), \
            'R completion is not a prefix of source on %s' % r.get('pair')
        fm.write(json.dumps(rm) + '\n')
        n['written'] += 1

    fr.close()
    fm.close()
    for k in ('written', 'excluded', 'unsplittable'):
        print('  %-14s %d' % (k, n[k]))

    # R'S SUPERVISION IS ONE-TO-MANY, AND THE NUMBER BELONGS IN THE BUILD OUTPUT.
    #
    # The prompt carries the input molecule and its pocket but NOT the analogue, so one input with
    # k analogues yields k rows sharing a prompt. In the single-network corpus the molecule broke
    # the tie inside a joint (sentence, molecule) target. R's target is the sentence alone, so the
    # same rows are one prompt with several different correct answers.
    #
    # This is not a defect to clean up -- it is what R is: a sampler over design ideas, which is
    # what section 8.3 concluded a real pipeline needs ("sample many rationales and then molecules
    # per rationale"). It does impose two things on everything downstream, and they are easy to get
    # wrong silently:
    #   R MUST NOT BE DECODED GREEDILY. eval_sft.py's generate() is do_sample=False; greedy
    #   decoding of a multi-modal conditional returns the hedged average of the modes, which is the
    #   exact failure the split exists to remove.
    #   R MUST BE SCORED MULTI-REFERENCE, max over that prompt's gold sentences. Against a single
    #   reference, a correct alternative rationale scores as a miss.
    tr = [json.loads(l) for l in open(os.path.join(a.out_r, 'sft_%s.jsonl' % a.arm))]
    tr = [x for x in tr if x['split'] == 'train']
    golds = {}
    for x in tr:
        golds.setdefault(x['prompt'], set()).add(x['completion'])
    multi = {p: g for p, g in golds.items() if len(g) > 1}
    print('  R train rows   %d on %d distinct prompts' % (len(tr), len(golds)))
    print('  R one-to-many  %d prompts carry >1 gold sentence, covering %d rows (%.0f%%)'
          % (len(multi), sum(1 for x in tr if x['prompt'] in multi),
             100.0 * sum(1 for x in tr if x['prompt'] in multi) / max(1, len(tr))))
    print('wrote %s' % a.out_r)
    print('wrote %s' % a.out_m)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
