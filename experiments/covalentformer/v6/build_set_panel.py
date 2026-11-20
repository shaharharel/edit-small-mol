#!/usr/bin/env python3
"""Ten molecules, three anonymous methods, a SET of candidates from each. Which set would you use?

WHY SETS AND NOT ONE CANDIDATE EACH. Every earlier panel showed one proposal per method, which is
what greedy decoding gives. But a med-chemist does not receive one idea from a design tool; they
receive a handful and keep the good ones. A method that produces four duds and one excellent
analogue may be worth more than one that produces five mediocre ones, and a single-candidate panel
cannot see that difference. Each method here is sampled k times at a temperature, so the reviewer
judges the OFFER, not a point estimate.

WHAT THE REVIEWER IS ASKED. Per molecule: the best single candidate across all methods (molecule
and rationale judged separately, because the programme's whole question is whether good prose and
good molecules come from the same place), and a per-method verdict on the set as a whole. Methods
are shuffled per case and labelled A/B/C, and the key is written outside the panel directory.

    python build_set_panel.py --prompts panel10_P3.jsonl \
        --models M1=<gens> M2=<gens> M3=<gens> --out <dir>
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

SLOTS = 'ABCDEF'


def canon(s):
    m = Chem.MolFromSmiles(s or '')
    return Chem.MolToSmiles(m) if m else None


def sentence(r):
    t = r.get('gen_sentence')
    if t is None and r.get('gen_smiles') is not None:
        t = (r.get('completion') or '').split('SMILES:', 1)[0]
    return (t or '').strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompts', required=True, help='the 10-molecule eval jsonl')
    ap.add_argument('--models', nargs='+', required=True, metavar='NAME=PATH')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=3)
    a = ap.parse_args()

    prompts = {json.loads(l)['pair']: json.loads(l) for l in open(os.path.expanduser(a.prompts))}
    gens = collections.defaultdict(lambda: collections.defaultdict(list))
    for spec in a.models:
        name, path = spec.split('=', 1)
        for line in open(os.path.expanduser(path)):
            r = json.loads(line)
            gens[name][r['pair']].append(r)
    names = [s.split('=', 1)[0] for s in a.models]
    print('methods: %s | molecules: %d' % (', '.join(names), len(prompts)))

    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    rng = random.Random(a.seed)
    key, blocks = {}, []
    for i, pid in enumerate(sorted(prompts), 1):
        p = prompts[pid]
        sides = list(names)
        rng.shuffle(sides)
        key[pid] = {SLOTS[j]: sides[j] for j in range(len(sides))}

        # the contact table, read off the prompt the models were actually given, so the reviewer
        # checks citations against the same text the model saw and not a prettier reconstruction
        body = p['prompt']
        tbl = body.split('### Input:', 1)[-1].strip()

        cards = []
        for slot, mname in zip(SLOTS, sides):
            rows = gens[mname].get(pid) or []
            seen, lines = set(), []
            for j, r in enumerate(rows, 1):
                smi = canon(r.get('gen_smiles'))
                if not smi:
                    lines.append('    %d. [no parseable molecule]  %s' % (j, sentence(r)))
                    continue
                dup = ' (same molecule as an earlier candidate)' if smi in seen else ''
                seen.add(smi)
                lines.append('    %d. %s%s\n       %s' % (j, smi, dup, sentence(r)))
            cards.append('  [%s] %d candidates\n%s' % (slot, len(rows), '\n'.join(lines)))

        blocks.append("""
================================================================================
MOLECULE {i} of {n}   id {pid}   target {tgt}
================================================================================
{inp}

--------------------------------------------------------------------------------
THREE METHODS, each offering several candidates for THIS input. The methods are
anonymised and their order changes between molecules. A candidate is one proposed
analogue plus the reason that method gave for it.

{cards}
--------------------------------------------------------------------------------
Answer for molecule {i}:

  best_molecule        which single candidate is the analogue you would actually make?
                       Give it as "<slot><number>", e.g. "B3". Judge the MOLECULE only:
                       a sensible medicinal-chemistry step from the input, no implausible
                       valence or unstable motif. Ignore how well it is argued.
  best_reasoning       which single candidate's REASON is the one you would put in front
                       of a project team? Same "<slot><number>" form. Judge the PROSE
                       against its own molecule and this contact table: does it describe
                       the change that was actually made, and is every residue it names
                       real and attached to the atom that owns it? These two answers are
                       allowed to disagree, and it is informative when they do.
  per_method           for EACH of A, B and C:
                         usable_candidates  how many of its candidates you would keep
                         best_of_set        "<slot><number>" of its own best
                         set_is_varied      true if its candidates explore different ideas,
                                            false if they are the same edit reworded
                         would_use_method   would you ask this method for ideas again?
  one_line_why         one line on what separated the methods here.

Work out each edit with RDKit before judging it; do not read the SMILES by eye.
""".format(i=i, n=len(prompts), pid=pid, tgt=p.get('target'), inp=tbl, cards='\n\n'.join(cards)))

    open(os.path.join(out, 'panel.txt'), 'w').write(
        'TEN MOLECULES, THREE ANONYMOUS METHODS, SEVERAL CANDIDATES EACH\n'
        'Return ONE json object keyed by the molecule id exactly as printed, with the fields the\n'
        'case asks for. Score every molecule; a skipped one is indistinguishable from a bad one.\n'
        + ''.join(blocks))
    kp = out.rstrip('/') + '_KEY.json'
    json.dump(key, open(kp, 'w'), indent=1)
    print('wrote %s/panel.txt (%d molecules)' % (out, len(prompts)))
    print('key at %s  -- NOT inside the panel directory' % kp)
    bal = collections.Counter((m, s) for d in key.values() for s, m in d.items())
    for m in names:
        print('  %-4s %s' % (m, '  '.join('%s:%d' % (s, bal[(m, s)]) for s in SLOTS[:len(names)])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
