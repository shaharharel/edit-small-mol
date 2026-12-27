#!/usr/bin/env python
"""A FIXED training subset, scored in EVAL MODE, as the gap's matched instrument.

WHY THIS REPLACES SINGLE-BATCH TRAINING LOSSES. A training loss logged per step is one minibatch
in train mode with dropout active, so two adjacent values are different examples under a
different mask: any single difference conflates learning with batch variation, which is the
caveat that had to be attached to every percentage in this campaign. A FIXED subset scored in
EVAL MODE at every checkpoint makes the train side the same KIND of measurement as the
validation side, and the gap becomes a matched comparison instead of a mixed one.

FIXED MEANS FIXED ACROSS ARMS, NOT MERELY WITHIN ONE. The subset is selected deterministically
from the shared training panel by a seeded shuffle of sorted pair_uids, so every arm on that
panel scores the identical rows and a cross-arm gap comparison is matched by construction rather
than by coincidence. Its size and sha256 are recorded.

WHAT IT IS NOT. It is NOT held-out: these rows are trained on, by design -- that is what makes it
the TRAIN side of the gap. It must never be read as a second validation set, so the artifact says
so in its own header and the filename carries TRAIN_DIAGNOSTIC.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panel', required=True, help='the TRAINING panel the arms share')
    ap.add_argument('--n', type=int, default=240,
                    help='subset size. Default 240 to match the monitor, so the two sides of '
                         'the gap have the same denominator.')
    ap.add_argument('--seed', type=int, required=True,
                    help='REQUIRED, no default: a defaulted seed cannot be told from a chosen '
                         'one in the artifact, which is how five arms ran at lr 1e-4.')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.panel)]
    if not rows:
        raise SystemExit('REFUSING: %s is empty -- an empty subset is not a diagnostic.' % a.panel)
    uids = sorted(str(r.get('pair_uid')) for r in rows)
    if len(set(uids)) != len(uids):
        raise SystemExit('REFUSING: duplicate pair_uid in the panel; a seeded shuffle over a '
                         'non-unique key is not reproducible.')
    if a.n > len(rows):
        raise SystemExit('REFUSING: asked for %d rows of %d. A subset larger than the panel '
                         'would silently become the panel.' % (a.n, len(rows)))
    rnd = random.Random(a.seed)
    pick = set(rnd.sample(uids, a.n))          # seeded over SORTED uids -> reproducible
    sel = [r for r in rows if str(r.get('pair_uid')) in pick]
    if len(sel) != a.n:
        raise SystemExit('REFUSING: selected %d of a requested %d' % (len(sel), a.n))

    if not a.out.endswith('.jsonl') or 'TRAIN_DIAGNOSTIC' not in os.path.basename(a.out):
        raise SystemExit('REFUSING: the output name must carry TRAIN_DIAGNOSTIC. These rows are '
                         'TRAINED ON and must never be mistaken for a validation set.')
    with open(a.out, 'w') as fh:
        for r in sel:
            fh.write(json.dumps(r, sort_keys=True) + '\n')
    sha = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()

    pubs = sorted({str(r.get('paper_id')) for r in sel})
    print('FIXED TRAIN DIAGNOSTIC SUBSET -- scored in EVAL MODE, NOT held out')
    print('  source panel     %s' % a.panel)
    print('  rows             %d of %d' % (len(sel), len(rows)))
    print('  publications     %d' % len(pubs))
    print('  seed             %d  (over SORTED pair_uids, so every arm picks the same rows)'
          % a.seed)
    print('  sha256           %s' % sha[:16])
    print('  out              %s' % a.out)
    print()
    print('  THESE ROWS ARE TRAINED ON. They are the TRAIN side of the gap and are not a second')
    print('  validation set. The gap is matched only because both sides are now scored the same')
    print('  way -- eval mode, fixed membership, same denominator.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
