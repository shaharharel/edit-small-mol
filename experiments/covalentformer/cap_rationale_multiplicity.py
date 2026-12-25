#!/usr/bin/env python
"""Cap how many TRAIN rows may share one rationale, and say what that costs.

WHY. A literature rationale attaches to every analogue in the series it explains, so the row
count overstates the supervision: M2-v2 holds 9,269 train rows over 4,619 distinct rationales,
71% of rows share their sentence with another, and the worst group has 48. M1-v2 is worse --
24,669 rows over 9,531 rationales, max 60. The arm trained on machine labels has one sentence
per task (k = 1.000 over 16,011) and trains for two epochs without flattening; the literature
arms flatten inside one.

`inv_k` already scales rationale tokens by 1/k, which means a row in a group of 48 trains almost
entirely on its SMILES line while still costing a full forward pass. Capping makes that explicit:
the rows that carry no new prose are dropped rather than silently discounted, so a step averages
over more distinct sentences at the same batch size.

WHICH ROWS SURVIVE A CAP. The ones whose MOLECULE content differs most, measured as distance from
the group's other analogues -- keeping an arbitrary k of them would bias toward whichever order
the builder happened to emit. Ties break on the larger potency gain, so a kept row is the more
informative edit of the two.

VAL IS NEVER CAPPED. The val split is the measuring instrument; changing it between arms would
make their losses incomparable. Excluded (REJECT) rows pass through untouched, because the loader
asserts their presence.

    python experiments/covalentformer/cap_rationale_multiplicity.py \
        --in <corpus>/sft_pocket.jsonl --out <corpus_cap3>/sft_pocket.jsonl --cap 3
"""
from __future__ import annotations

import argparse
import collections
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--cap', type=int, default=3, help='max train rows per distinct rationale')
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.expanduser(a.src))]
    tr = [r for r in rows if r.get('split') == 'train']
    other = [r for r in rows if r.get('split') != 'train']
    groups = collections.defaultdict(list)
    for r in tr:
        groups[(r.get('sentence') or '').strip()].append(r)

    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import rdFingerprintGenerator as rfg
        RDLogger.DisableLog('rdApp.*')
        gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)

        def fp(s):
            m = Chem.MolFromSmiles(s or '')
            return gen.GetFingerprint(m) if m else None
    except ImportError:
        gen = None

        def fp(_s):
            return None

    def spread(r, peers):
        """Mean Tanimoto DISTANCE from this row's analogue to the group's other analogues."""
        f = fp(r.get('analogue_smiles'))
        if f is None:
            return 0.0
        ds = []
        for p in peers:
            if p is r:
                continue
            g = fp(p.get('analogue_smiles'))
            if g is not None:
                ds.append(1.0 - DataStructs.TanimotoSimilarity(f, g))
        return sum(ds) / len(ds) if ds else 0.0

    kept, dropped = [], 0
    for _s, g in groups.items():
        if len(g) <= a.cap:
            kept.extend(g)
            continue
        ranked = sorted(g, key=lambda r: (-spread(r, g), -abs(r.get('delta_p') or 0)))
        kept.extend(ranked[:a.cap])
        dropped += len(g) - a.cap

    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as fh:
        for r in kept + other:
            fh.write(json.dumps(r) + '\n')

    k_before = [len(g) for g in groups.values()]
    gk = collections.Counter((r.get('sentence') or '').strip() for r in kept)
    k_after = list(gk.values())
    print('train rows %d -> %d (dropped %d, %.1f%%)'
          % (len(tr), len(kept), dropped, 100.0 * dropped / max(1, len(tr))))
    print('distinct rationales unchanged: %d -> %d' % (len(groups), len(gk)))
    print('multiplicity  mean %.2f -> %.2f | max %d -> %d'
          % (sum(k_before) / len(k_before), sum(k_after) / len(k_after),
             max(k_before), max(k_after)))
    print('rows per distinct rationale is the supervision that matters, and it is now <= %d'
          % a.cap)
    print('wrote %s (val and excluded rows passed through unchanged: %d)'
          % (a.dst, len(other)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
