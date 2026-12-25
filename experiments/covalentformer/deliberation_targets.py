#!/usr/bin/env python
"""A target that SURVEYS candidate sites before committing to one, built from the prompt alone.

WHY. Every chain-of-thought arm so far uses a one-step template -- intent, the change, the SMILES
-- in 24 to 80 tokens, and four variations on its CONTENT (MCS prose, pocket-cited prose, a bare
reaction string, the chemist's own words) all landed within noise of each other. That is what you
would expect: they differ in how the single step is phrased, not in how much reasoning happens. A
medicinal chemist does something else first. They look at several positions, say why each is or is
not attractive, and then commit -- and the rejected options are most of the thinking.

WHAT THIS BUILDS. A deliberation block listing the candidate attachment sites with what each one
faces, then the commitment:

    SITES: C6 faces HIS367.ND1 at 3.7 A (polar/apolar packing); C14 faces TYR432.OH at 3.8 A
           (polar contact); N1 faces PRO101.CD at 4.0 A (hydrophobic contact)
    CHOSE: C6
    CHANGE: *Cl is added at C6, which faces HIS367.ND1 at 3.71 A (polar/apolar packing).
    SMILES: ...

EVERY NUMBER COMES FROM THE PROMPT'S OWN CONTACT TABLE. The sites, the partners and the distances
are rows the model is already shown, so the block cannot leak the answer and cannot fabricate
geometry: it is a restatement of the context, ordered as a decision. The only privileged fact is
WHICH site was chosen, and predicting that is the task.

WHAT IS DELIBERATELY NOT IN IT. No potency, no outcome, no "this would have been less potent" --
the corpus knows the measured delta for alternative analogues of the same input, and using it would
train the model to assert results it cannot know at inference. The pro/con is geometric only.

HONEST LIMIT. The rejected sites are real positions with real contacts, but the REASON they were
not chosen is not in our data -- we are showing the survey, not the chemist's judgement of it. So
this tests whether surveying before committing helps at all, not whether we can teach a chemist's
priorities.

    python experiments/covalentformer/deliberation_targets.py \
        --in <grounded corpus>/sft_pocket.jsonl --out <out>/sft_pocket.jsonl --sites 3
"""
from __future__ import annotations

import argparse
import json
import os
import re

SMILES_MARK = '\nSMILES:'
ROW = re.compile(r'^([A-Z][a-z]?\d+)\s+([A-Z][a-z]?)\s+(\S+)\s+\S+\s+([\d.]+)\s+\S*\s*\|\s*(.*)$',
                 re.M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', dest='dst', required=True)
    ap.add_argument('--sites', type=int, default=3)
    a = ap.parse_args()

    n = built = skipped = 0
    os.makedirs(os.path.dirname(os.path.expanduser(a.dst)) or '.', exist_ok=True)
    with open(os.path.expanduser(a.dst), 'w') as out:
        for line in open(os.path.expanduser(a.src)):
            r = json.loads(line)
            n += 1
            bridge = (r.get('edit_sentence') or '').strip()
            comp = r.get('completion') or ''
            cut = comp.find(SMILES_MARK)
            if r.get('split') not in ('train', 'val') or cut == -1 or not bridge:
                out.write(json.dumps(r) + '\n')
                continue
            rows = ROW.findall(r.get('prompt') or '')
            # the chosen site is named in the grounded bridge: "... at C6, which faces ..."
            m = re.search(r'\bat ([A-Z][a-z]?\d+), which faces', bridge)
            if not rows or not m:
                skipped += 1
                out.write(json.dumps(r) + '\n')
                continue
            chosen = m.group(1)
            # closest contacts first: the sites a chemist would look at
            rows.sort(key=lambda t: float(t[3]))
            # THE CHOSEN SITE IS ADDED FIRST AND NEVER TRUNCATED. The first version collected the
            # closest contacts and then cut the list to `sites`, which dropped the chosen site
            # whenever it was not among them -- emitting "CHOSE: C6" under a survey that never
            # mentioned C6. A commitment to an unlisted option is worse than no survey: it teaches
            # that the deliberation block need not contain the answer.
            chosen_row, others, seen = None, [], set()
            for lab, _el, faces, dist, inter in rows:
                if lab in seen:
                    continue
                seen.add(lab)
                short = re.sub(r',?\s*geometry unknown.*$', '', inter or '').strip() or 'contact'
                short = re.sub(r'\s*\([^)]*\)\s*$', '', short).strip() or 'contact'
                if lab == chosen and chosen_row is None:
                    chosen_row = (lab, faces, dist, short)
                else:
                    others.append((lab, faces, dist, short))
            if chosen_row is None:
                skipped += 1
                out.write(json.dumps(r) + '\n')
                continue
            picked = [chosen_row] + others[:max(0, a.sites - 1)]
            picked.sort(key=lambda t: float(t[2]))     # present them by distance, not by choice
            sites = '; '.join('%s faces %s at %s A (%s)' % (l, f, d, i) for l, f, d, i in picked)
            body = comp[:cut].rstrip()
            intent = body.replace(bridge, '').strip()
            head = ('INTENT: %s\nSITES: %s\nCHOSE: %s\nCHANGE: %s'
                    % (intent, sites, chosen, re.sub(r'^The change:\s*', '', bridge)))
            r['completion'] = head + comp[cut:]
            r['bridge_char_start'] = head.index('\nCHANGE:') + 1
            r['bridge_style'] = 'deliberation'
            r['n_sites'] = len(picked[:a.sites + 1])
            built += 1
            out.write(json.dumps(r) + '\n')
    print('rows %d | deliberation targets %d | no chosen site to anchor on %d' % (n, built, skipped))
    print('wrote %s' % a.dst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
