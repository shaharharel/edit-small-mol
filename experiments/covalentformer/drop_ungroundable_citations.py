#!/usr/bin/env python
"""Keep only rows whose pocket claims we can actually show the model, and count what that costs.

WHY. A literature rationale cites a residue in 8.4% of rows, and only 65.1% of those citations can
be found in the prompt the model is given -- 47.2% as written, a further 17.9% once the target's
calibrated numbering offset is applied. The rest name a residue our structure does not have at that
position: a different isoform, a homologue, or a legacy convention (chymotrypsin numbering for the
coagulation factors, Torpedo for acetylcholinesterase) with no second sequence to align to. The
remaining 20.6% is concentrated -- 12 targets hold 58% of it.

Training on those rows teaches the model to assert residues it was never shown, which is the
mechanism behind the fabrication the benchmark measures (20.6% of baseline generations on the 262
set cite a residue absent from their own prompt). This builds the corpus that does not: every row
whose rationale makes no pocket claim is kept untouched, and a row that does make one is kept only
if every residue it names is in its own prompt, directly or after the offset.

TWO MODES, because the honest comparison needs both:
  drop   the row leaves the corpus. Smaller corpus, nothing ungroundable anywhere.
  mask   the row stays and its RATIONALE loss is switched off (reason_w = 0) while its SMILES line
         still trains. Same row count as the baseline, so a loss difference cannot be corpus size.

WHAT THIS CANNOT DO. It cannot make the model READ the pocket. The swap control -- same ligand, a
pocket from a different protein -- shows every arm so far keeps citing at the same rate with
precision collapsing to 6.3%, so citations are driven by the target learnt in training rather than
by the table in the prompt. Cleaning the supervision removes a reason to fabricate; it does not
install prompt-reading.

    python experiments/covalentformer/drop_ungroundable_citations.py \
        --in <corpus>/sft_pocket.jsonl --offsets <offsets.json> --mode drop --out <out>/sft_pocket.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

RES = re.compile(r'\b(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|'
                 r'Tyr|Val)\s?-?(\d{1,4})\b', re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--offsets', default='')
    ap.add_argument('--mode', choices=['drop', 'mask'], default='drop')
    ap.add_argument('--out', dest='dst', required=True)
    a = ap.parse_args()

    off = {}
    if a.offsets:
        off = {k: v['offset'] for k, v in json.load(open(a.offsets))['offsets'].items()}

    t = collections.Counter()
    keep = []
    for line in open(os.path.expanduser(a.src)):
        r = json.loads(line)
        if r.get('split') != 'train':
            keep.append(r)
            continue
        t['train rows'] += 1
        cited = {(m.group(1).upper(), m.group(2)) for m in RES.finditer(r.get('sentence') or '')}
        if not cited:
            t['no pocket claim -- kept as is'] += 1
            keep.append(r)
            continue
        t['makes a pocket claim'] += 1
        offered = {(m.group(1).upper(), m.group(2))
                   for m in RES.finditer(r.get('prompt') or '')}
        k = off.get(r.get('target_chembl_id'))
        ok = True
        for aa, num in cited:
            if (aa, num) in offered:
                continue
            if k is not None and (aa, str(int(num) + k)) in offered:
                continue
            ok = False
            break
        if ok:
            t['  every cited residue is groundable -- kept'] += 1
            keep.append(r)
        elif a.mode == 'mask':
            r['reason_w'] = 0.0
            r['ungroundable_citation'] = True
            t['  ungroundable -- rationale loss masked, SMILES kept'] += 1
            keep.append(r)
        else:
            t['  ungroundable -- row dropped'] += 1

    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as fh:
        for r in keep:
            fh.write(json.dumps(r) + '\n')
    for key, v in t.most_common():
        print('  %-48s %6d' % (key, v))
    tr = sum(1 for r in keep if r.get('split') == 'train')
    print('train rows %d -> %d (mode %s), %d targets had an offset'
          % (t['train rows'], tr, a.mode, len(off)))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
