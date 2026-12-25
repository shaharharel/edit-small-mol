#!/usr/bin/env python
"""Factor 2: give the model the rationale and ask it to EXECUTE it. The learnable half of hit2lead.

THE DECOMPOSITION, and why this is the arm that matters. The task we want is
P(rationale, analogue | input, pocket). It factorises as

    factor 1   P(rationale | input, pocket)              -- irreducibly one-to-many
    factor 2   P(analogue  | input, pocket, rationale)    -- well-posed when the rationale is specific

Measured, factor 1 cannot be learned as a point prediction: one prompt carries up to 61 valid
(rationale, analogue) pairs, 75.4% of training rows come from such prompts, and cross-entropy on a
one-to-many map returns the AVERAGE rationale -- which is literally "vary the substituent to
explore potency". That is the 95% hedging we measured; it is the loss-minimising answer, not a
training failure. Scoring factor 1 against the paper's specific rationale was the error.

Factor 2 asks a different question, and it is the question a hit2lead model actually has to answer:
given this ligand, this pocket, and THIS design intent, produce the molecule. The rationale moves
into the prompt, so the degeneracy collapses -- the intent selects among the 61.

WHY THIS IS NOT "an edit explainer". The explain-only reframing (analogue in the prompt, predict
the reason) was rejected for good reason: it cannot propose anything. Factor 2 keeps generation. At
inference the chain runs as written -- the model proposes a rationale, then executes it -- and the
two factors can be trained separately and composed, which is ordinary teacher forcing of a chain.
A factor-2 model is immediately useful on its own: a chemist supplies the intent and gets molecules.

OFF-PROMPT RATIONALES BECOME USABLE HERE. About 36% of literature rationales rest on evidence the
prompt never shows -- microsomal stability, oral PK, a prior SAR table. Those are perfectly good
medicinal chemistry; they simply cannot be PREDICTED from a contact table. As factor-1 targets they
teach guessing. As factor-2 inputs they are fine: "block the metabolic soft spot at the para
position" is executable whether or not the model could have thought of it. So this arm keeps rows
that factor-1 training should drop.

THE TARGET IS THE CHANGE AND THE MOLECULE, not the rationale. The rationale is context now, so
repeating it in the completion would train the model to echo its own prompt.

    python experiments/covalentformer/build_factor2.py \
        --in <grounded corpus>/sft_pocket.jsonl --out <out>/sft_pocket.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re

SMILES_MARK = '\nSMILES:'
ANCHOR = '\n### Response:\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    a = ap.parse_args()

    n = built = skipped = 0
    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as out:
        for line in open(os.path.expanduser(a.src)):
            r = json.loads(line)
            n += 1
            comp = r.get('completion') or ''
            prompt = r.get('prompt') or ''
            cut = comp.find(SMILES_MARK)
            intent = ' '.join((r.get('sentence') or '').split())
            if r.get('split') not in ('train', 'val') or cut == -1 or not intent or ANCHOR not in prompt:
                out.write(json.dumps(r) + '\n')
                continue
            bridge = (r.get('edit_sentence') or '').strip()
            # the rationale moves into the prompt, as the design brief it is
            head, tail = prompt.split(ANCHOR, 1)
            r['prompt'] = (head + '\nDESIGN INTENT to carry out: ' + intent + '\n' + ANCHOR + tail)
            # the completion keeps only what must be produced: the change, then the molecule
            if bridge:
                body = re.sub(r'^The change:\s*', '', bridge).rstrip('.')
                r['completion'] = 'CHANGE: %s.%s' % (body, comp[cut:])
                r['bridge_char_start'] = 0
            else:
                r['completion'] = comp[cut:].lstrip('\n')
                r.pop('bridge_char_start', None)
            r['bridge_style'] = 'factor2'
            # `sentence` now describes the PROMPT, not the target. Keep it for the multiplicity
            # table (rows sharing a rationale still share one), but it is no longer supervised.
            built += 1
            out.write(json.dumps(r) + '\n')
    print('rows %d | factor-2 rows %d | passed through %d' % (n, built, n - built - skipped))
    print('the rationale is now PROMPT context; the target is CHANGE + SMILES only')
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
