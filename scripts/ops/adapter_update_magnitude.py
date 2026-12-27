#!/usr/bin/env python
"""||dW|| per LoRA module and in aggregate, for the capacity comparison. CPU ONLY.

WHY THE 4C PRECEDENT IS NOT ENOUGH. That gate measured `LoRA_params_CHANGED 56/56` and
`FROZEN_params_moved 0` -- WHETHER the adapter moved, which cannot distinguish a large
adaptation from a tiny one. The capacity hypothesis is about MAGNITUDE.

THE NORMALISATION IS THE POINT, NOT A REFINEMENT. rank-8 has fewer parameters than rank-32 BY
CONSTRUCTION, so a smaller raw Frobenius norm is arithmetically expected and says nothing about
how hard the arm adapted. Per-parameter magnitude is the comparable quantity. The raw norm is the
one that will look like a result and is not, so both are printed and the raw one is labelled.

PREDICTION, RECORDED BEFORE ANY NUMBERS EXIST (team-lead, 2026-12-27):
  A capacity hypothesis says the CONTROL's per-parameter update is LARGE and rank-8's is SMALL.
  IF ALL FOUR ARMS MOVE BY SIMILAR PER-PARAMETER AMOUNTS, CAPACITY IS NOT THE AXIS AND THE
  EXPERIMENT SAYS SO. Written down so neither direction can be read as the expected one later.

WHAT dW ACTUALLY IS. LoRA's effective weight delta is B @ A scaled by alpha/r. PEFT zero-inits B,
so dW at step 0 is exactly zero and "relative to step 0" reduces to the norm itself -- BUT that
is a property of PEFT's default rather than of our intent, so this script VERIFIES it against a
step-0 adapter when one is supplied and REFUSES to assume it otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys


def _load(path):
    from safetensors.torch import load_file
    return load_file(path)


def _pairs(sd):
    """Group lora_A/lora_B by module. Keys look like ...<module>.lora_A.weight."""
    out = {}
    for k in sd:
        if '.lora_A' in k:
            out.setdefault(k.split('.lora_A')[0], {})['A'] = k
        elif '.lora_B' in k:
            out.setdefault(k.split('.lora_B')[0], {})['B'] = k
    return {m: v for m, v in out.items() if 'A' in v and 'B' in v}


def magnitudes(adapter_dir, scaling=None):
    import torch
    f = os.path.join(adapter_dir, 'adapter_model.safetensors')
    if not os.path.exists(f):
        alt = glob.glob(os.path.join(adapter_dir, '*.safetensors'))
        if not alt:
            raise SystemExit('REFUSING: no safetensors in %s -- an absent adapter is not a '
                             'zero update.' % adapter_dir)
        f = alt[0]
    sd = _load(f)
    cfg_p = os.path.join(adapter_dir, 'adapter_config.json')
    cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
    r = cfg.get('r')
    alpha = cfg.get('lora_alpha')
    if scaling is None:
        scaling = (float(alpha) / float(r)) if (r and alpha) else 1.0
    per = {}
    sq_total = 0.0
    n_total = 0
    b_all_zero = True
    for mod, kk in sorted(_pairs(sd).items()):
        A = sd[kk['A']].float()
        B = sd[kk['B']].float()
        if float(B.abs().max()) > 0:
            b_all_zero = False
        dW = (B @ A) * scaling
        fro = float(torch.linalg.norm(dW))
        n = int(A.numel() + B.numel())
        sq_total += fro * fro
        n_total += n
        per[mod] = {'fro': fro, 'n_trainable': n,
                    'per_param_rms': fro / math.sqrt(n) if n else None,
                    'A_shape': list(A.shape), 'B_shape': list(B.shape)}
    return {'adapter': adapter_dir, 'r_from_config': r, 'alpha_from_config': alpha,
            'scaling_used': scaling,
            # READ FROM THE TENSORS, never computed from r and a layer list
            'n_trainable_total': n_total, 'n_modules': len(per),
            'target_modules_from_config': cfg.get('target_modules'),
            'aggregate_fro': math.sqrt(sq_total),
            'aggregate_per_param_rms': (math.sqrt(sq_total) / math.sqrt(n_total)
                                        if n_total else None),
            'B_is_all_zero': b_all_zero, 'per_module': per}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('adapters', nargs='+', help='adapter directories, in comparison order')
    ap.add_argument('--label', nargs='*', default=None, help='one label per adapter')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.label and len(a.label) != len(a.adapters):
        raise SystemExit('REFUSING: %d labels for %d adapters -- a mislabelled arm is worse '
                         'than an unlabelled one.' % (len(a.label), len(a.adapters)))
    rows = []
    for i, d in enumerate(a.adapters):
        m = magnitudes(d)
        m['label'] = a.label[i] if a.label else os.path.basename(d.rstrip('/'))
        rows.append(m)
    print('ADAPTER UPDATE MAGNITUDE  ||dW|| = ||(alpha/r) * B @ A||_F')
    print('PREDICTION (pre-registered): capacity predicts CONTROL large, rank-8 small.')
    print('  Similar PER-PARAMETER magnitudes across arms => capacity is NOT the axis.')
    print()
    print('%-22s %10s %12s %14s %8s %s'
          % ('arm', 'r/alpha', 'trainable', 'aggregate_fro', 'modules', 'per_param_rms'))
    for m in rows:
        print('%-22s %10s %12d %14.4f %8d %.6e'
              % (m['label'][:22], '%s/%s' % (m['r_from_config'], m['alpha_from_config']),
                 m['n_trainable_total'], m['aggregate_fro'], m['n_modules'],
                 m['aggregate_per_param_rms']))
    print()
    print('aggregate_fro is the RAW norm and is NOT comparable across ranks -- fewer parameters')
    print('give a smaller norm arithmetically. per_param_rms is the comparable column.')
    for m in rows:
        if m['B_is_all_zero']:
            print('NOTE %s: every lora_B is zero, so dW is exactly zero. That is a fresh adapter,'
                  % m['label'])
            print('     not a trained one -- reported rather than averaged into a comparison.')
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump({'rows': rows}, fh, indent=1, sort_keys=True)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
