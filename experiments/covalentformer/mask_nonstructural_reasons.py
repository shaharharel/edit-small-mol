#!/usr/bin/env python
"""Stop spending prose supervision on rationales no input-side context can predict.

WHY. The split eval loss puts the rationale at ~2.25 nats/token against the SMILES line's 0.18,
and three arms built from different data and different prompts -- M2-v2 uncapped (1.1998 /
rationale 2.247), the k<=3 capped corpus (1.1997 / 2.241) and the input-properties corpus --
converge on the same floor. That is the signature of an information ceiling, not an optimiser
problem. Classifying the 9,269 literature rationales says where the ceiling comes from: 47.1% rest
on evidence the prompt does not contain (cell and in vivo data, solubility, selectivity against
another target, metabolism, PK). No contact table implies "we lowered logP to cut clearance", so
those tokens are noise the model can only memorise, and fitting them costs capacity that the
learnable 33.6% and the SMILES line would otherwise get.

HOW. Train rows whose rationale does not rest on the structure get their RATIONALE tokens masked
via `reason_w = 0.0`, which `--reason-weight row` applies per row. The FIRST version of this
script set `k = 1e9` instead, on the assumption that inv_k would scale those tokens to nothing.
It would not have: train_sft.py derives k from a Counter over rationale TEXT (line 239) and never
reads a row's own `k`, so that arm trained byte-identically to the baseline and had to be killed.
The per-row weight is a new path in the trainer, and val rows are forced to 1.0 inside the dataset
so the eval loss stays the same functional in every arm. The row is kept: its SMILES
line still trains the molecule objective at full weight, so this is a reweighting, not a data cut,
and the analogue supervision is untouched. Structure-grounded rows keep their ORIGINAL k, so the
duplication handling of the baseline arm is unchanged and masking is the only variable.

VAL IS NOT MASKED. The val split is the measuring instrument. Masking it would make this arm's
eval_loss incomparable with the arms we are judging it against -- and the question being asked is
precisely whether this arm predicts held-out rationales better, including the ones it refused to
train on. Mask the supervision, never the measurement.

    python experiments/covalentformer/mask_nonstructural_reasons.py \
        --in <corpus>/sft_pocket.jsonl --out <corpus_mask>/sft_pocket.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re

# The pocket vocabulary: a named residue, or an argument that rests on the site itself. These are
# the rationales a contact table can actually support.
STRUCTURAL = re.compile(
    r'\b(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val)\s?\d'
    r'|pocket|binding site|H-?bond|hydrogen bond|hydrophobic|clash|steric|sub-?pocket'
    r'|back pocket|hinge|cleft|gatekeeper|solvent[- ]exposed|buried|occupanc|vector'
    r'|\bfills?\b|\bfilling\b|contact', re.I)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    a = ap.parse_args()

    n = masked = kept = passed = 0
    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as out:
        for line in open(os.path.expanduser(a.src)):
            r = json.loads(line)
            n += 1
            if r.get('split') != 'train':
                passed += 1
                out.write(json.dumps(r) + '\n')
                continue
            s = r.get('sentence') or ''
            if STRUCTURAL.search(s):
                r['reason_supervised'] = True
                kept += 1
            else:
                r['reason_w'] = 0.0
                r['reason_supervised'] = False
                masked += 1
            out.write(json.dumps(r) + '\n')

    tr = kept + masked
    print('train rows %d: rationale supervised %d (%.1f%%), masked %d (%.1f%%)'
          % (tr, kept, 100.0 * kept / max(1, tr), masked, 100.0 * masked / max(1, tr)))
    print('every row still trains its SMILES line at full weight -- no analogue supervision lost')
    print('val and excluded rows passed through unchanged: %d' % passed)
    print('wrote %s  (run it with --reason-weight row)' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
