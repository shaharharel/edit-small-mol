#!/usr/bin/env python
"""Can the molecule be STEERED by a rationale? Three forced-prefix arms on the 64 held-out inputs.

THE QUESTION THIS SETTLES. The pocket ablation showed the pocket's content does not change the
molecule; the coupling test showed the molecule DOES obey the direction of the rationale the model
itself wrote (own 0.89 vs permuted 0.54, p~1e-6). Those two facts are only compatible if the
rationale is where the design decision is made and the pocket is not what makes it. If so, writing
the rationale first and then the molecule -- which the SFT format ALREADY does -- cannot help, but
supplying a BETTER rationale should.

So force the prefix. The prompt is extended with a rationale and the literal `SMILES:` token, and
the model may only emit the molecule:

  oracle     the rationale the chemists' own analogue earns (reference_sentence). If the molecule
             channel is steerable by text, this arm should recover the reference analogue far more
             often than free running (PocketPair-9k baseline: 7.8% exact / 18.8% near).
  mismatch   a rationale taken from a DIFFERENT held-out input -- same corpus, same register,
             wrong chemistry. Steerability means this arm's molecules follow the borrowed sentence
             away from this input's answer. Without it, `oracle` cannot be distinguished from "any
             prefix raises recovery".
  self       the model's own greedy rationale, re-fed as a forced prefix. Separates "text steers
             the molecule" from "an ORACLE text steers it": self should reproduce free-running
             behaviour, and if it does not, the prefix itself is doing something and both other
             arms are confounded.

A null in `oracle` is the strong result: it would mean the molecule is not reachable through the
rationale at all, and that a rationale-first pipeline -- however it is ordered or enforced -- cannot
work without a reward on the molecule itself.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, 'intent_ablation_prompts.jsonl')
GENS = os.path.join(HERE, 'intent_gens_ctrl.jsonl')
OUT = os.path.join(HERE, 'rationale_forced_prompts.jsonl')


def main():
    prompts = [json.loads(l) for l in open(PROMPTS)]
    gens = {r['target']: r for r in (json.loads(l) for l in open(GENS))}

    rows = [p for p in prompts if p.get('target') in gens and p.get('split') == 'val']
    print('%d prompts, %d with a matching generation record' % (len(prompts), len(rows)))

    out = open(OUT, 'w')
    n = 0
    for i, p in enumerate(rows):
        g = gens[p['target']]
        ref = (g.get('reference_sentence') or '').strip()
        # the mismatch donor is the next input in the list, so every row has one and no row
        # donates to itself
        donor = gens[rows[(i + 1) % len(rows)]['target']]
        mis = (donor.get('reference_sentence') or '').strip()
        greedy = next((x.get('gen_sentence') or '' for x in g['generations']
                       if x.get('decode') == 'greedy'), '').strip()
        for arm, sent in (('oracle', ref), ('mismatch', mis), ('self', greedy)):
            if not sent:
                continue
            r = dict(p)
            # The forced prefix. `SMILES:` is included so the model cannot continue the prose and
            # re-derive a rationale of its own -- the next token it chooses must be the molecule.
            r['prompt'] = p['prompt'].rstrip() + '\n' + sent + '\nSMILES:'
            r['forced_arm'] = arm
            r['forced_sentence'] = sent
            r['donor_target'] = donor['target'] if arm == 'mismatch' else None
            r['programme'] = 'rationale_forced/%s' % p['target']
            out.write(json.dumps(r) + '\n')
            n += 1
    out.close()
    print('wrote %s : %d prompts (%d inputs x 3 arms)' % (OUT, n, len(rows)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
