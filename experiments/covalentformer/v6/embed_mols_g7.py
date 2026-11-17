#!/usr/bin/env python3
"""Extract frozen hidden-state embeddings for a list of SMILES from a ChemDFM + LoRA model.

    python embed_mols_g7.py --adapter sft_runs/chemdfm_pocket_g3g4_int_ext/adapter \
        --smiles zap70_smiles.txt --out zap70_g7_emb.npz

WHY. The IC50 question is whether a 14B chemistry LLM's internal representation beats a
fingerprint at predicting a within-assay potency DELTA. That is answerable without building a head:
freeze the model, take the hidden state, hand it to the predictors already validated in
run_paper_evaluation.py, and compare against the standing baseline on the same split and seeds.
Phase 1 of this project measured every pretrained transformer embedding BEHIND Morgan FP
(ChemBERTa-2 0.658, MoLFormer-XL 0.691 vs Morgan 0.634), so the prior is that this loses -- which is
exactly why it is worth one pass rather than a head.

WHAT IS POOLED, and why it matters. The vector is the mean of the LAST hidden layer over the SMILES
TOKENS ONLY, not over the whole sequence: the wrapper text is identical for every molecule, so
including it adds a large constant component that survives into (emb_b - emb_a) as noise and makes
cosine geometry between molecules look artificially tight. The last-token state is saved alongside,
because for a decoder the final position is the one trained to carry the summary, and the two can
disagree. Both are L2-normalised; the raw norms are kept so a reader can check that pooling did not
collapse.

THE MOLECULE IS PRESENTED AS THE MODEL SAW IT IN TRAINING -- `INPUT SMILES: <smi>` -- rather than as
a bare string. A LoRA trained on one framing is not guaranteed to represent another the same way,
and the point is to probe the trained model, not a format it has never read.
"""
import argparse
import json
import os

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = 'OpenDFM/ChemDFM-v2.0-14B'
WRAP = 'INPUT SMILES: %s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', help='LoRA adapter dir; omit to embed with the base model')
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--smiles', required=True, help='one SMILES per line')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=8)
    a = ap.parse_args()

    smis = [l.strip() for l in open(a.smiles) if l.strip()]
    print('[emb] %d SMILES, adapter=%s' % (len(smis), a.adapter or 'NONE (base)'))

    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    # The wrapper is constant, so its token count is constant: everything after it is the molecule.
    n_prefix = len(tok(WRAP % '', add_special_tokens=True)['input_ids']) - 1

    mean_v, last_v, norms = [], [], []
    with torch.no_grad():
        for i in range(0, len(smis), a.batch):
            chunk = smis[i:i + a.batch]
            enc = tok([WRAP % s for s in chunk], return_tensors='pt', padding=True,
                      add_special_tokens=True)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            h = model(**enc, output_hidden_states=True).hidden_states[-1].float()
            mask = enc['attention_mask'].float()
            for j in range(len(chunk)):
                m = mask[j].clone()
                # drop the shared prefix and any padding, so only molecule tokens are pooled
                m[:n_prefix] = 0.0
                if m.sum() < 1:                 # a one-token molecule: fall back to all of it
                    m = mask[j].clone()
                v = (h[j] * m[:, None]).sum(0) / m.sum()
                idx = int(mask[j].sum().item()) - 1
                mean_v.append(v.cpu().numpy())
                last_v.append(h[j, idx].cpu().numpy())
                norms.append([float(np.linalg.norm(mean_v[-1])), float(np.linalg.norm(last_v[-1]))])
            if (i // a.batch) % 10 == 0:
                print('  %d/%d' % (i + len(chunk), len(smis)), flush=True)

    def norm(x):
        x = np.asarray(x, dtype=np.float32)
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-6, None)

    np.savez_compressed(a.out, smiles=np.array(smis), mean=norm(mean_v), last=norm(last_v),
                        raw_norms=np.array(norms, dtype=np.float32),
                        meta=json.dumps({'base': a.base, 'adapter': a.adapter,
                                         'wrap': WRAP, 'n_prefix': n_prefix,
                                         'dim': int(np.asarray(mean_v).shape[1])}))
    print('[emb] dim %d  mean-norm range %.1f-%.1f  -> %s'
          % (np.asarray(mean_v).shape[1], np.array(norms)[:, 0].min(),
             np.array(norms)[:, 0].max(), a.out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
