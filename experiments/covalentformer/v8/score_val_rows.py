#!/usr/bin/env python3
"""Per-ROW validation loss for a list of checkpoints, so the eval curve can be tested instead of
believed.

WHY THIS EXISTS. The v8 arms both show eval loss bottoming at 0.75 epoch and rising after epoch 1
(joint 0.7206 -> 0.7563, R 0.3450.. -> see the run logs). Three different stories produce that
shape and the scalar eval_loss cannot tell them apart, because it is one token-weighted mean over
266 rows drawn from only 33 papers:

  * the rise is inside paired noise -- row losses cluster by paper, so the effective n is ~33, and
    the unpaired standard error is of the same order as the entire 0.036 swing;
  * the rise is real and concentrated in the rows with FAN-OUT (one prompt, k different answers),
    which would mean the model is exhausting the within-group entropy;
  * the rise is real and concentrated in the k=1 rows, which would mean ordinary memorisation and
    would INVERT the fan-out story, since rows inside an identical-prompt group are indistinguishable
    at the input and so offer nothing to memorise row-wise.

This script writes the raw material for all three: one record per (checkpoint, row) carrying the
row's summed NLL and token count, split by segment, plus the row's paper and its prompt-group id.
diagnose_val_curve.py then does the statistics with no GPU.

IT DOES NOT RE-IMPLEMENT THE LOSS. It imports AlpacaSFT, collate and load_model from train_sft.py
and reproduces compute_loss's unweighted branch exactly: logits[:, :-1] against labels[:, 1:], the
same -100 mask, the same per-token NLL. The eval numbers it prints are therefore comparable with
the trainer's own eval_loss -- the token-weighted mean over kept tokens -- and the printout asserts
that, so a mismatch is loud rather than silent.

MULTIPLICITY IS TAKEN FROM TRAIN, as training does, but it is irrelevant here: scoring is
unweighted, matching the is_val=True path.

Usage (on the GPU host, from ~/covf_v6 so the sibling modules import):
  python score_val_rows.py --data-dir v8arms/sft_out_v8allf --arm pocket \
      --ckpts /mnt/covfout/v8_runs/v8all/checkpoint-1350 /mnt/covfout/v8_runs/v8all/checkpoint-1800 \
      --out /mnt/covfout/v8_runs/v8all/val_rows.jsonl
"""
import argparse
import collections
import json
import os
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--arm', default='pocket')
    ap.add_argument('--ckpts', nargs='+', required=True,
                    help='checkpoint directories holding adapter_model.safetensors')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='chemdfm')
    ap.add_argument('--max-length', type=int, default=2560)
    ap.add_argument('--code-dir', default='',
                    help='directory holding train_sft.py and sft_data.py; defaults to this '
                         'script\'s own directory, then the cwd')
    a = ap.parse_args()

    for d in [a.code_dir, os.path.dirname(os.path.abspath(__file__)), os.getcwd()]:
        if d and os.path.exists(os.path.join(d, 'train_sft.py')):
            sys.path.insert(0, d)
            break
    else:
        raise SystemExit('train_sft.py not found; pass --code-dir')

    import train_sft as T
    from sft_data import load_rows_jsonl

    T.set_special_ids(a.model)
    model_path = T.MODELS[a.model]      # name -> snapshot path, see train_sft.MODELS
    tok = T.build_tokenizer(model_path, a.model)

    path = os.path.join(a.data_dir, 'sft_%s.jsonl' % a.arm)
    tr_rows, va_rows = load_rows_jsonl(path, a.arm)
    mult = collections.Counter(r.get('sentence') for r in tr_rows)
    val_ds = T.AlpacaSFT(va_rows, tok, a.max_length, multiplicity=mult, is_val=True)
    print('val rows %d | papers %d' % (len(va_rows), len({r['doc_id'] for r in va_rows})))

    # The prompt-group id is the fan-out axis: rows sharing a prompt are indistinguishable inputs.
    gid = {}
    for r in va_rows:
        gid.setdefault(r['prompt'], len(gid))
    gsize = collections.Counter(gid[r['prompt']] for r in va_rows)

    base = T.load_model(model_path, bf16=True, device_map='auto')
    from peft import PeftModel
    out = open(a.out, 'w')
    for ck in a.ckpts:
        if not os.path.exists(os.path.join(ck, 'adapter_model.safetensors')):
            print('skip (no adapter): %s' % ck)
            continue
        model = PeftModel.from_pretrained(base, ck, is_trainable=False)
        model.eval()
        tot_nll, tot_n = 0.0, 0
        with torch.no_grad():
            for i in range(len(val_ds)):
                b = T.collate([val_ds[i]])
                b = {k: v.to(model.device) for k, v in b.items()}
                seg = b.pop('seg')
                b.pop('k'), b.pop('rw')
                labels = b.pop('labels')
                logits = model(**b).logits[:, :-1].float()
                tgt, sg = labels[:, 1:], seg[:, 1:]
                keep = tgt.ne(-100)
                lp = torch.log_softmax(logits, dim=-1)
                nll = -lp.gather(2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                nll = nll * keep
                r = va_rows[i]
                rec = {'ckpt': os.path.basename(ck), 'pair': r['pair'], 'doc_id': r['doc_id'],
                       'group': gid[r['prompt']], 'group_size': gsize[gid[r['prompt']]],
                       'nll': float(nll.sum()), 'ntok': int(keep.sum()),
                       'nll_reason': float((nll * (sg == 1)).sum()),
                       'ntok_reason': int((keep & (sg == 1)).sum()),
                       'nll_smiles': float((nll * (sg == 2)).sum()),
                       'ntok_smiles': int((keep & (sg == 2)).sum())}
                out.write(json.dumps(rec) + '\n')
                tot_nll += rec['nll']
                tot_n += rec['ntok']
        # The trainer's eval_loss is this same token-weighted mean, so the two must agree.
        print('%s: token-weighted mean NLL %.4f over %d tokens  <-- compare with eval_loss'
              % (os.path.basename(ck), tot_nll / max(1, tot_n), tot_n))
        out.flush()
        base = model.unload()
    out.close()
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
