#!/usr/bin/env python
"""Split the validation loss into its two halves: the rationale, and the molecule.

WHY. Three literature runs peak in their first half epoch and then degrade for eight consecutive
evaluations. The completion they are scored on is two different kinds of thing welded together:

    <a one-to-three sentence design rationale>\nSMILES: <the analogue>

and only one of them is degenerate. 66.5% of the 9k's training rows share BOTH their prompt and
their rationale with a row carrying a DIFFERENT analogue -- same input molecule, one stated reason,
several members of the author's series, pairwise Tanimoto a median 0.749. The rationale term has no
such contradiction. So the total loss can rise because the molecule term is being averaged over
answers that disagree, WHILE the rationale term is still improving, and a single scalar cannot tell
those apart. That is the instrument problem this script fixes.

It reports, per checkpoint, over the same validation rows:

    reason nats/token     the design rationale up to (but excluding) the "SMILES:" marker
    smiles nats/token     the molecule after it
    total  nats/token     what the trainer's eval_loss reports, reproduced as a check

Run it on the checkpoints a run already wrote and the shape of the two curves answers the question
without training anything. If `reason` improves monotonically while `smiles` turns up, the early
stopping is an artifact of selecting on the sum, and the fix is the selection metric, not the data.
If both turn up together, the data is the problem and the degeneracy has to be treated.

    python experiments/covalentformer/v6/eval_segment_loss.py \
        --run sft_runs/chemdfm_lit9k --data-dir data/pocketpair_lit --corpus sft_pocket_9k.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MARK = '\nSMILES:'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='a run directory holding checkpoint-*/')
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--corpus', default='sft_pocket.jsonl')
    ap.add_argument('--model', default='chemdfm')
    ap.add_argument('--max-length', type=int, default=3328)
    ap.add_argument('--limit', type=int, default=0, help='validation rows, 0 = all')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    import train_sft as T

    tok = T.build_tokenizer(T.MODELS[a.model], a.model)
    rows = [json.loads(l) for l in open(os.path.join(a.data_dir, a.corpus))]
    val = [r for r in rows if r.get('split') == 'val' and (r.get('completion') or '').strip()]
    if a.limit:
        val = val[:a.limit]
    print('validation rows: %d' % len(val))

    # Where the molecule starts, in TOKENS, for each row. Tokenised by prefix length rather than
    # by searching the token stream: the marker's tokenisation depends on what precedes it, so a
    # token-level search finds the wrong boundary on some rows and silently misattributes a few
    # tokens from one segment to the other.
    items = []
    for r in val:
        comp = r['completion']
        i = comp.find(MARK)
        if i < 0:
            continue
        p_ids = list(tok(r['prompt'], add_special_tokens=True)['input_ids'])
        c_ids = list(tok(comp, add_special_tokens=False)['input_ids']) + [T.EOS_ID]
        if len(p_ids) + len(c_ids) > a.max_length:
            continue
        head = list(tok(comp[:i], add_special_tokens=False)['input_ids'])
        items.append({'ids': p_ids + c_ids, 'n_prompt': len(p_ids),
                      'n_reason': len(head), 'n_comp': len(c_ids)})
    print('scorable rows: %d (a row with no SMILES marker or over max_length is skipped)'
          % len(items))

    base = AutoModelForCausalLM.from_pretrained(
        T.MODELS[a.model], torch_dtype=torch.bfloat16, device_map='cuda', trust_remote_code=True)

    cks = sorted(glob.glob(os.path.join(a.run, 'checkpoint-*')),
                 key=lambda p: int(p.rsplit('-', 1)[1]))
    if not cks:
        sys.exit('no checkpoints under %s' % a.run)
    print('checkpoints: %s' % ', '.join(os.path.basename(c) for c in cks))

    out = []
    for ck in cks:
        model = PeftModel.from_pretrained(base, ck, torch_dtype=torch.bfloat16)
        model.eval()
        agg = {'reason': [0.0, 0], 'smiles': [0.0, 0]}
        with torch.no_grad():
            for it in items:
                ids = torch.tensor([it['ids']], device='cuda')
                logits = model(input_ids=ids).logits.float()
                # next-token loss: position t predicts token t+1
                lp = torch.log_softmax(logits[0, :-1], dim=-1)
                tgt = ids[0, 1:]
                nll = -lp.gather(1, tgt[:, None])[:, 0]
                # the completion's first token is predicted from the prompt's last position
                s = it['n_prompt'] - 1
                r_end = s + it['n_reason']
                agg['reason'][0] += float(nll[s:r_end].sum())
                agg['reason'][1] += r_end - s
                agg['smiles'][0] += float(nll[r_end:s + it['n_comp']].sum())
                agg['smiles'][1] += it['n_comp'] - it['n_reason']
        del model
        torch.cuda.empty_cache()
        rec = {'checkpoint': os.path.basename(ck),
               'step': int(ck.rsplit('-', 1)[1]),
               'reason_nats_per_token': agg['reason'][0] / max(1, agg['reason'][1]),
               'smiles_nats_per_token': agg['smiles'][0] / max(1, agg['smiles'][1]),
               'total_nats_per_token': ((agg['reason'][0] + agg['smiles'][0])
                                       / max(1, agg['reason'][1] + agg['smiles'][1])),
               'reason_tokens': agg['reason'][1], 'smiles_tokens': agg['smiles'][1]}
        out.append(rec)
        print('%-18s reason %.4f | smiles %.4f | total %.4f'
              % (rec['checkpoint'], rec['reason_nats_per_token'],
                 rec['smiles_nats_per_token'], rec['total_nats_per_token']))

    if len(out) > 1:
        first, best_r = out[0], min(out, key=lambda r: r['reason_nats_per_token'])
        best_s = min(out, key=lambda r: r['smiles_nats_per_token'])
        best_t = min(out, key=lambda r: r['total_nats_per_token'])
        print('\nbest REASON at %s | best SMILES at %s | best TOTAL at %s'
              % (best_r['checkpoint'], best_s['checkpoint'], best_t['checkpoint']))
        print('if the rationale keeps improving past the TOTAL minimum, selecting on the sum threw '
              'away a better rationale model than it kept.')
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)
        print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
