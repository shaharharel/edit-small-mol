#!/usr/bin/env python
"""Turn a fused bridged target into an explicitly STAGED one, to test whether structure matters.

THE QUESTION. A bridged target today reads as continuous prose: the chemist's intent, then "The
change: ...", then the SMILES line. The model therefore learns a HABIT -- mention the change
somewhere before committing. A staged target names the steps:

    INTENT: improve selectivity over Lck by filling the lipophilic shelf
    CHANGE: *C(C)C is replaced by *C1CCCC1, at C14, which faces TYR432.OH at 3.79 A
    SMILES: ...

which asks the model to learn a PROCEDURE instead, with a slot it must fill in order. The two are
not obviously different to a language model, and the cheap experiment settles it. It matters
because of how the fused arms behaved at inference: the 9k arm improved its training loss while
emitting the change clause in only 9% of generations, and the 29k arm reached 49% -- so emission
is learnable but unreliable, and an explicit slot is the obvious way to make it obligatory.

WHAT IS AND IS NOT CHANGED. Only the completion's surface form. The prompt, the splits, the row
set, the multiplicity key (`sentence`) and `bridge_char_start` all carry over, recomputed for the
new offsets so the trainer still scores the bridge as its own segment at full weight. So a staged
arm differs from its fused twin in exactly one respect.

ONE RISK WORTH STATING. Markers are tokens the base model has never seen in this role, and a model
that learns the format perfectly can still fill the CHANGE slot with something unrelated to its own
molecule. That is precisely what score_coherence.py measures, so the arms are compared on
change-matches-molecule rather than on loss.

    python experiments/covalentformer/stage_cot_markers.py \
        --in <corpus>/sft_pocket.jsonl --out <corpus_staged>/sft_pocket.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re

SMILES_MARK = '\nSMILES:'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    a = ap.parse_args()

    n = staged = plain = 0
    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as out:
        for line in open(os.path.expanduser(a.src)):
            r = json.loads(line)
            n += 1
            comp = r.get('completion') or ''
            cut = comp.find(SMILES_MARK)
            if r.get('split') not in ('train', 'val') or cut == -1:
                out.write(json.dumps(r) + '\n')
                continue
            body, tail = comp[:cut], comp[cut:]
            bridge = (r.get('edit_sentence') or '').strip()
            if bridge and bridge in body:
                intent = body.replace(bridge, '').strip()
                change = re.sub(r'^The change:\s*', '', bridge).strip()
                head = 'INTENT: %s\nCHANGE: %s' % (intent, change.rstrip('.') + '.')
                r['bridge_char_start'] = head.index('\nCHANGE:') + 1
                staged += 1
            else:
                # no bridge on this row: it still gets the INTENT marker, so the arm does not also
                # differ in which rows carry markers at all
                head = 'INTENT: %s' % body.strip()
                r.pop('bridge_char_start', None)
                plain += 1
            r['completion'] = head + tail
            r['bridge_style'] = (r.get('bridge_style') or 'mcs') + '+staged'
            out.write(json.dumps(r) + '\n')
    print('rows %d | staged with a CHANGE slot %d | intent-only %d' % (n, staged, plain))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
