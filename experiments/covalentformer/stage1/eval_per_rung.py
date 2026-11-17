#!/usr/bin/env python
"""PER-RUNG held-out loss from ONE checkpoint. Closes a blind spot in the joint arm.

WHY. The joint mixture is 80.6% rung-1 rows (406,017 of 503,895). Its training loss is therefore
almost entirely a rung-1 number, and a falling curve says nothing about whether rung 3 -- the
2,626 rows the whole build exists for, 1.6% of the mixture -- is being learned at all. The trainer
evaluates its valid set ONCE, at the end, and reports a single pooled figure. So for the entire
run there is no signal on the rung that matters. That is the same shape as #240, where an entire
fold was skipped by a bare `continue` and nobody noticed for days.

This scores a named checkpoint on the joint valid set BROKEN OUT BY RUNG, so the three rungs are
never averaged into one number.

TWO RULES THIS FILE ENFORCES.
  * ONE CHECKPOINT. The per-rung panel and any floor it is compared against are computed in the
    same process from the same weights. A panel and the null it qualifies must come from the same
    checkpoint, or the contrast straddles two models (#151/#152).
  * A FLOOR PER RUNG. Loss alone is not interpretable across rungs -- rung-3 rows carry ~527-token
    pocket prompts and rung-1 rows ~89 tokens, so their losses are not on the same scale and a
    cross-rung comparison is a category error. The BASE-MODEL loss on the identical rows is
    computed alongside, so each rung is read as a DELTA against its own untrained reference.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys


def build_prompt(r):
    """Must mirror train_ladder_lora.build_prompt exactly (#228)."""
    ins = r['instruction']
    inp = r.get('input')
    if inp and inp not in ins:
        return ins + '\n' + inp + '\n'
    return ins + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--valid', required=True)
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B')
    ap.add_argument('--maxlen', type=int, default=768)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--base-too', action='store_true',
                    help='also score the BASE model on the identical rows, as a per-rung floor')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    rows = [json.loads(l) for l in open(a.valid)]
    byr = collections.Counter(r.get('rung', '?') for r in rows)
    print('valid %s: %d rows, rungs %s' % (a.valid, len(rows), dict(byr)))

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def score(model, tag):
        model.eval()
        tot = collections.defaultdict(float)
        ntok = collections.defaultdict(int)
        with torch.no_grad():
            for i in range(0, len(rows), a.bs):
                b = rows[i:i + a.bs]
                for r in b:
                    p = build_prompt(r)
                    full = p + str(r['output'])
                    ids = tok(full, truncation=True, max_length=a.maxlen).input_ids
                    np_ = len(tok(p, truncation=True, max_length=a.maxlen).input_ids)
                    if len(ids) <= np_:
                        continue                      # no response tokens -> not scorable
                    inp = torch.tensor([ids]).to(model.device)
                    lab = torch.tensor([[-100] * np_ + ids[np_:]]).to(model.device)
                    out = model(input_ids=inp, labels=lab)
                    n = len(ids) - np_
                    rung = r.get('rung', '?')
                    tot[rung] += float(out.loss) * n     # token-weighted, never row-weighted
                    ntok[rung] += n
        print('\n%s  PER-RUNG held-out loss (token-weighted)' % tag)
        res = {}
        for rung in sorted(tot):
            res[str(rung)] = {'loss': tot[rung] / max(ntok[rung], 1),
                              'resp_tokens': ntok[rung], 'rows': byr.get(rung, 0)}
            print('   rung %-3s rows %-5d resp_tokens %-7d loss %.4f'
                  % (rung, byr.get(rung, 0), ntok[rung], res[str(rung)]['loss']))
        return res

    print('loading base %s' % a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                device_map='auto', trust_remote_code=True)
    out = {'adapter': a.adapter, 'valid': a.valid}
    if a.base_too:
        out['base'] = score(base, 'BASE (untrained floor)')

    print('\napplying adapter %s' % a.adapter)
    model = PeftModel.from_pretrained(base, a.adapter, is_trainable=False)
    out['adapted'] = score(model, 'ADAPTED')

    if a.base_too:
        print('\nPER-RUNG DELTA (base - adapted; POSITIVE = the adapter helped that rung)')
        for rung in sorted(out['adapted']):
            d = out['base'][rung]['loss'] - out['adapted'][rung]['loss']
            print('   rung %-3s  base %.4f  adapted %.4f  delta %+.4f'
                  % (rung, out['base'][rung]['loss'], out['adapted'][rung]['loss'], d))
        print('\nCross-rung loss LEVELS are not comparable (rung-3 prompts are ~527 tok vs ~89 for '
              'rung-1). Read the per-rung DELTA, never the levels.')
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(out, open(a.out, 'w'), indent=2)
        print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
