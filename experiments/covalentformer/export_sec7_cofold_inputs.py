#!/usr/bin/env python
"""Boltz-2 cofold inputs for the 144 section-7 molecules, plus mol1 itself as the reference.

The cohort is defined exactly as section 7 defines it -- `load_zap70()` from
`patch_report_nov03.py` is imported rather than reimplemented, so the table and the cofolds can
never drift apart. Molecules are keyed by their item id, which is what the report's rows already
carry, so wiring a click-to-pose card later is a lookup and not a join.

No covalent bond constraint. These are acrylamides and the Cys346 adduct is the point, but a
constrained cofold answers "can this bond geometry close" while an unconstrained one answers "does
the model put the warhead near Cys346 on its own" -- the second is the question worth asking of
generated molecules, and it is also the one comparable to the 280-anchor run already on disk.

Sequence and the cached MSA path are taken from `experiments/boltz_inputs_zap70_anchors.py` so this
batch is directly comparable to those anchors.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

MOL1 = ('O=C(Nc1cccc(Nc2nccc(-c3cccnc3)n2)c1)C=C')   # overwritten from patch_report_nov03 if present
SHARED_MSA = '/home/shaharh_quris_ai/zap70_msa.csv'


def zap70_seq():
    """Lifted from the anchor script by parsing it, so the two batches cannot diverge."""
    import re
    src = open(os.path.join(ROOT, 'experiments/boltz_inputs_zap70_anchors.py')).read()
    m = re.search(r'ZAP70_SEQ = \(\s*(.*?)\s*\)\s*\n', src, re.S)
    if not m:
        raise SystemExit('could not read ZAP70_SEQ from boltz_inputs_zap70_anchors.py')
    return ''.join(re.findall(r'"([A-Z]+)"', m.group(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'experiments/boltz_inputs/sec7_zap70_144'))
    ap.add_argument('--msa', default=SHARED_MSA)
    a = ap.parse_args()

    sys.path.insert(0, HERE)
    import patch_report_nov03 as P
    rows, n_items, n_lost = P.load_zap70()
    print('[sec7] %d items, %d lost warhead, %d interesting to both labellers'
          % (n_items, n_lost, len(rows)))

    seq = zap70_seq()
    print('[seq] ZAP70 %d residues, Cys346 = %s (expect C)' % (len(seq), seq[345]))

    os.makedirs(a.out, exist_ok=True)
    manifest = []
    # mol1 first: the parent every one of these is an analogue of. Without it in the same batch
    # there is nothing to compare a generated pose against.
    jobs = [('mol1', P.MOL1)] + [(r['item'], r['smiles']) for r in rows]
    seen = set()
    for name, smi in jobs:
        if name in seen:
            continue
        seen.add(name)
        open(os.path.join(a.out, '%s.yaml' % name), 'w').write(
            'version: 1\n'
            'sequences:\n'
            '  - protein:\n'
            '      id: A\n'
            '      sequence: %s\n'
            '      msa: %s\n'
            '  - ligand:\n'
            '      id: B\n'
            "      smiles: '%s'\n" % (seq, a.msa, smi))
        manifest.append({'name': name, 'smiles': smi})

    json.dump({'n': len(manifest), 'msa': a.msa, 'seq_len': len(seq),
               'constraint': 'none (unconstrained cofold)', 'items': manifest},
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print('[out] %d yamls + manifest.json in %s' % (len(manifest), a.out))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
