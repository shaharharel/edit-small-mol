#!/usr/bin/env python
"""Blinded judging packet for GENERATED rationales, with reference rationales as the calibration floor.

WHY THIS EXISTS. Every rationale number we have is a regex or a fingerprint: does the sentence
contain a group name, a position, a residue, a causal connective. Those measure REGISTER, and the
register is now known to be misleading -- v5.3 names a chemical group in 98.4% of generations and
the group it names is in the edit it actually made LESS often than ground truth manages (19.9% vs
22.6%). A model can score well on every mechanical metric by writing fluent chemistry that has
nothing to do with the molecule beside it.

The measurement that does not exist yet is whether a chemist reading the rationale would call it a
design reason, and whether it describes the molecule it is attached to. The one time generated
reasoning went to agent chemists -- 613 candidates over 5 targets -- `would_make` was 0.61 while
`explanation sound` was 0.08. That gap is the thing to re-measure on v6, and it cannot be measured
by counting words.

WHAT MAKES THIS READABLE RATHER THAN A VIBE CHECK.

  Reference rationales are in the packet, unlabelled.  They are the paper's own sentences for the
  paper's own analogue, so whatever score they receive is the ceiling this task allows. A judge
  that scores the arms at 0.4 and the references at 0.45 has told us the task is hard; one that
  scores arms at 0.4 and references at 0.9 has told us the arms are bad. Without that anchor the
  absolute numbers mean nothing, which is the mistake the cohort round made.

  The molecule is shown, the ANSWER is not.  A judge told which compound the paper made would
  score the rationale by whether the molecule matches, not by whether the reasoning is sound.

  Arm identity is stripped and the order is shuffled with a fixed seed.  `--key-out` writes the
  mapping to a SEPARATE file that must not travel with the packet.

  Each item carries the contact table it was generated from.  The structural question asks whether
  a named residue is in THAT table, which a judge can check and a regex cannot interpret.

THE FOUR QUESTIONS, and why these and not others:

  intent_kind       design reason | restated outcome | neither. The 100-paper QA found 60.7% of
                    extracted reasons were outcomes ("compound 12 was more potent") rather than
                    intents ("add fluorine to block oxidation"). A model trained on those will
                    reproduce them, and an outcome is useless as a design signal.
  matches_edit      does the rationale describe the change actually present in the molecule shown.
                    This is the judge version of the group-coherence metric, which the model passes
                    at 27.5% when the molecule is right and 28.8% when it is wrong -- i.e. the two
                    outputs appear independent, and a human should confirm or refute that.
  structural_claim  none | table-supported | contradicted-by-table | unverifiable. NOT a filter:
                    residue numbering frames differ between paper and canonical sequence (only 14
                    of 97 paper-target groups fit an integer offset), so "not in the table" is not
                    the same as "wrong". The tiers keep that distinction instead of collapsing it.
  would_pursue      would you put this on a synthesis list, given this reason. The decision the
                    whole system exists to support.

    python experiments/covalentformer/build_rationale_judge_packet.py \
        --gens v6cap3=data/v6_results/gens_v6cap3.jsonl \
        --gens v6delta=data/v6_results/gens_v6delta.jsonl \
        --gens v6mix=data/v6_results/gens_v6mix.jsonl \
        --eval data/v6_eval/v6_heldout_eval.jsonl \
        --n-per-arm 50 --out data/v6_judge/rationale_packet \
        --key-out data/v6_judge/rationale_KEY.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

RES = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP'
                 r'|TYR|VAL)\s*-?\s*\d{1,4}\b', re.I)
RES1 = re.compile(r'\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}\b')


def canon(s):
    m = Chem.MolFromSmiles(s or '')
    return Chem.MolToSmiles(m) if m else None


def reason_of(row):
    return (row.get('completion') or '').split('SMILES:')[0].strip()


def pocket_block(prompt, max_lines=28):
    """The contact table as the generator saw it, trimmed so a judge will actually read it."""
    keep = []
    on = False
    for ln in (prompt or '').splitlines():
        if 'MEASURED POCKET CONTACTS' in ln or 'POCKET RESIDUES WITHIN' in ln:
            on = True
        if on:
            keep.append(ln)
        if len(keep) >= max_lines:
            keep.append('    ... (table truncated for reading; full table was in the prompt)')
            break
    return '\n'.join(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', action='append', required=True, metavar='NAME=PATH')
    ap.add_argument('--eval', required=True)
    ap.add_argument('--n-per-arm', type=int, default=50)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--out', required=True, help='packet DIRECTORY (no answer key inside)')
    ap.add_argument('--key-out', required=True, help='key file, kept OUTSIDE the packet')
    a = ap.parse_args()

    ev = [json.loads(l) for l in open(a.eval)]
    rng = random.Random(a.seed)

    # Sample ROW INDICES once and reuse them for every arm, so the arms are compared on the same
    # prompts. Sampling independently per arm would let one arm draw easier prompts than another.
    idx = list(range(len(ev)))
    rng.shuffle(idx)
    picked = idx[:a.n_per_arm]

    items, key = [], []
    sources = [s.split('=', 1) for s in a.gens]
    for name, path in sources:
        rows = [json.loads(l) for l in open(path)]
        for i in picked:
            if i >= len(rows):
                continue
            r = rows[i]
            gen = r.get('gen_smiles')
            if not gen or canon(gen) is None:
                continue          # an unparseable molecule is a validity failure, measured elsewhere
            items.append({'input_smiles': ev[i]['input_smiles'], 'target': ev[i].get('target'),
                          'pocket': pocket_block(ev[i].get('prompt')),
                          'proposed_analogue': gen, 'rationale': reason_of(r)})
            key.append({'arm': name, 'eval_row': i, 'doc_id': ev[i].get('doc_id')})

    # THE CALIBRATION FLOOR: the paper's own rationale for the paper's own analogue, in the same
    # shape and indistinguishable from an arm's item.
    for i in picked:
        ref = ev[i].get('ref_reason')
        an = ev[i].get('ref_analogue_smiles')
        if not ref or not an:
            continue
        items.append({'input_smiles': ev[i]['input_smiles'], 'target': ev[i].get('target'),
                      'pocket': pocket_block(ev[i].get('prompt')),
                      'proposed_analogue': an, 'rationale': ref.strip()})
        key.append({'arm': 'REFERENCE', 'eval_row': i, 'doc_id': ev[i].get('doc_id')})

    order = list(range(len(items)))
    rng.shuffle(order)
    items = [items[j] for j in order]
    key = [key[j] for j in order]
    for n, it in enumerate(items):
        it['item_id'] = 'R%04d' % n
    for n, k in enumerate(key):
        k['item_id'] = 'R%04d' % n

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'items.jsonl'), 'w') as fh:
        for it in items:
            fh.write(json.dumps(it) + '\n')
    open(os.path.join(a.out, 'INSTRUCTIONS.md'), 'w').write(INSTRUCTIONS)
    os.makedirs(os.path.dirname(a.key_out) or '.', exist_ok=True)
    json.dump(key, open(a.key_out, 'w'), indent=1)

    # a judge must not be able to recover the arm from the packet
    blob = open(os.path.join(a.out, 'items.jsonl')).read()
    for name, _ in sources:
        assert name not in blob, 'arm name %r leaked into the packet' % name
    assert 'REFERENCE' not in blob and 'ref_reason' not in blob

    n_res = sum(1 for it in items if RES.search(it['rationale']) or RES1.search(it['rationale']))
    print('packet %s: %d items over %d distinct prompts' % (a.out, len(items), len(picked)))
    print('  sources: %s + REFERENCE' % ', '.join(n for n, _ in sources))
    print('  items naming a residue: %d (%.1f%%)' % (n_res, 100 * n_res / len(items)))
    print('  key (NOT in packet): %s' % a.key_out)
    return 0


INSTRUCTIONS = """# Judging generated design rationales

Each item gives a starting molecule, its protein target, the measured pocket contacts, a PROPOSED
ANALOGUE, and a RATIONALE for making it. Some rationales were written by a model and some are taken
from the medicinal-chemistry literature. You are not told which, and you should not try to guess.

You are NOT told which compound the paper actually made. Do not score a rationale by whether you
think the molecule is the "right" one -- score the reasoning, given the molecule shown.

For each item answer exactly these four, as JSON, one object per line, keyed by `item_id`:

1. `intent_kind` -- one of:
   - `design`   : gives a reason for making the change ("add fluorine to block oxidation at C-4")
   - `outcome`  : states a result instead of a reason ("this analogue was more potent")
   - `neither`  : restates the structure, or is empty of content
2. `matches_edit` -- `yes` / `partly` / `no`: does the rationale describe the change that is
   actually present in the proposed analogue relative to the starting molecule?
3. `structural_claim` -- one of:
   - `none`         : no residue or pocket claim is made
   - `supported`    : names a residue, and that residue is in the contact table shown
   - `contradicted` : names a residue that the table shows is NOT near the ligand
   - `unverifiable` : makes a structural claim the table cannot settle (e.g. a residue number in a
                      different numbering frame, or a claim about a region not in the table)
4. `would_pursue` -- `yes` / `no`: given this reason, would you put this analogue on a synthesis
   list? Judge the pair, not the molecule alone.

Optional: `note` -- one short clause, only where something is worth flagging.

Answer every item. If a rationale is unreadable or empty, use `neither` / `no` / `none` / `no` and
say so in `note`.
"""


if __name__ == '__main__':
    raise SystemExit(main())
