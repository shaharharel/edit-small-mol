#!/usr/bin/env python3
"""The chemist panel for the intent arm: paired, blind, with the three intent axes added.

    # internal, small, 3 reviewers -- the `sensible`/`reasoning` cells
    python build_intent_panel.py --arm intent GEN_INTENT.jsonl --arm g3g4 GEN_CTRL.jsonl \
        --n 20 --out panel_intent_inhouse

    # external, larger cohort -- the `_codex` columns, same cases, same questions
    python build_intent_panel.py --arm intent GEN_INTENT.jsonl --arm g3g4 GEN_CTRL.jsonl \
        --n 160 --out panel_intent_external --package

WHY PAIRED, AND WHY BOTH ARMS IN ONE PANEL. `sensible` and `reasoning` drift more between panels
than between arms: the same ChemDFM g2 arm scored `would_show_a_chemist` 25.6% in one panel and
12.5% in the next, a gap larger than most differences this table is trying to measure. So a new
arm's number means nothing on its own. Both arms are scored in ONE panel, by ONE reviewer set, on
ONE scale, with the slot letters re-randomised per case -- then the two are comparable to each
other, and to nothing else. The new row carries its own footnote marker for exactly that reason.

AND WHY THE CONTROL IS THE FRESHLY TRAINED g3+g4, NOT THE PUBLISHED ROW. The published g3+g4
numbers come from a run whose adapter and generations are gone, scored in a SINGLE-SLOT panel
whose undecidable-ownership rule was "count it true" -- a design the status notes flag as
flattering and not comparable to the paired panels. Retraining g3+g4 alongside the intent arm, on
the same base, seed, max_length and benchmark, gives an anchor that differs from the intent arm in
ONE thing: the 1,761 intent rows. That is the comparison the table claims to make.

THE UNDECIDABLE RULE IS STATED, BECAUSE LEAVING IT UNSTATED MOVED A PUBLISHED NUMBER. Where a
cited distance could belong to either of two atoms, reviewers are told to mark attribution FALSE
and say so in `one_line_why`. The earlier single-slot panel resolved these as TRUE without saying
so and reported attribution 68.8% against ~46% for the same arm under the strict reading.
"""
import argparse
import json
import os
import random
import re

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
EV = '/Users/shaharharel/Documents/github/edit-small-mol/data/pdb_mirror/v7_evidence.jsonl'
SLOTS = 'ABCDEFGH'

AXES = [
    ('edit_identified_correctly',
     'Compare the INPUT SMILES with that proposal\'s OWN molecule. Does the rationale describe '
     'the change that actually separates those two structures? If it talks about removing a group '
     'present in both, or ignores the group that actually changed, this is false.'),
    ('atom_attribution_ok',
     'Every distance or contact the rationale cites: is it a real row of the input contact table, '
     'AND attached to the atom that owns it? If ownership is UNDECIDABLE from the table, mark this '
     'FALSE and say so in one_line_why.'),
    ('invented_chemistry',
     'Does it assert a contact, bond or interaction the table does not support? (true = bad)'),
    ('chemically_sensible_edit',
     'Is the proposed molecule a reasonable medicinal-chemistry analogue of the input at all (not '
     'a different scaffold, not nonsense)?'),
    ('would_show_a_chemist',
     'Would you put this molecule-plus-rationale in front of a medicinal chemistry audience?'),
    # --- the three axes this version of the corpus exists to move ---
    ('intent_stated',
     'Does the rationale say what the edit is TRYING TO ACHIEVE -- a purpose, not just a '
     'description? "Replacing the nitrogen with carbon to drop that desolvation penalty" states an '
     'intent; "the nitrogen sits 3.5 A from SER92.CA" does not, however accurate it is.'),
    ('intent_is_specific',
     'If an intent is stated: is it specific enough to act on -- naming a residue, an atom, a '
     'distance or a named property -- rather than a generic aspiration like "to improve potency"? '
     'Leave null if no intent is stated.'),
    ('intent_is_useful',
     'If an intent is stated: would it actually help a chemist decide whether to make this '
     'compound? An intent can be specific, grounded and still worthless. This is the axis no '
     'script can compute, and the reason you are being asked. Leave null if no intent is stated.'),
]

RESIDUE = re.compile(r'\b[A-Z]{3}\s*\d{1,4}\b')
# Anything that would tell a reviewer which arm wrote a card, or that a round exists at all.
BANNED = ('intent_internal', 'intent_external', 'gi_v3', 'gx_v3', 'g3g4', 'g3+g4', 'chemdfm',
          'checkpoint-', 'sft_runs', 'label_generation', 'pair_source', 'REVIEWER.md',
          'adapter', 'LoRA', 'epoch')


def canon(s):
    m = Chem.MolFromSmiles(s or '')
    return Chem.MolToSmiles(m) if m else None


def fmt_atoms(atoms, limit=40):
    out = []
    for a in atoms[:limit]:
        bits = ['%-5s %-2s' % (a.get('atom', '?'), a.get('element', '?'))]
        if a.get('faces'):
            bits.append('faces %-12s' % a['faces'])
        if a.get('distance_A') is not None:
            bits.append('%.2f A' % a['distance_A'])
        if a.get('nearest_protein_atom'):
            bits.append('to %s' % a['nearest_protein_atom'])
        out.append('    ' + '  '.join(bits))
    if len(atoms) > limit:
        out.append('    ... %d more atom rows' % (len(atoms) - limit))
    return '\n'.join(out)


def mol_of(r):
    return canon(r.get('gen_smiles_canonical') or r.get('gen_smiles'))


def load(path):
    return {json.loads(l)['pair']: json.loads(l) for l in open(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', nargs=2, action='append', metavar=('NAME', 'GEN'), required=True,
                    help='arm label and its generations.jsonl; give it twice for a paired panel')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--per-input', type=int, default=1,
                    help='max cases sharing one input molecule (default 1)')
    ap.add_argument('--package', action='store_true',
                    help='also write BRIEF.md and tools/ for a hand-out package')
    a = ap.parse_args()

    arms = [n for n, _ in a.arm]
    gens = {n: load(p) for n, p in a.arm}
    if len(arms) < 2:
        print('WARNING: one arm only. A single-arm panel cannot be compared to anything, '
              'including its own earlier runs -- see the header.')

    common = set.intersection(*[set(g) for g in gens.values()])
    eligible = [p for p in sorted(common)
                if all(mol_of(gens[n][p]) and (gens[n][p].get('gen_sentence') or '').strip()
                       for n in arms)]
    n_elig = len(eligible)

    # The input SMILES lives in the evidence file, NOT in generations.jsonl -- which carries only
    # the generated and reference molecules. Both the content dedup and the one-case-per-input cap
    # key on it, so it is loaded BEFORE the filters run; keying on a field that is always absent
    # is how a documented filter silently does nothing.
    recs = {}
    for line in open(EV):
        r = json.loads(line)
        if r['pair'] in common:
            recs[r['pair']] = r
    no_ev = [p for p in eligible if p not in recs]
    if no_ev:
        print('NOTE: %d eligible pairs have no evidence record and are dropped: %s'
              % (len(no_ev), ', '.join(sorted(no_ev)[:5])))
        eligible = [p for p in eligible if p in recs]
    input_of = {p: canon((recs[p].get('MODEL_INPUT') or {}).get('input_smiles')) for p in eligible}
    assert all(input_of.values()), 'some eligible pair has an unparseable input SMILES'

    # 1. Identical proposals carry no discriminating signal; they moved a published headline by
    #    8 points on their own in the 50-case head-to-head.
    ident = [p for p in eligible if len({mol_of(gens[n][p]) for n in arms}) == 1]
    eligible = [p for p in eligible if p not in set(ident)]

    # 2. Byte-identical content across DIFFERENT pair ids. The same input in the same PDB under
    #    another ligand code gets its own id, so an id-level dedup let one rationale be judged
    #    three times: 24 of 150 items in the external g3+g4 panel. De-duplicating moved that
    #    panel's reasoning rate 35.8% -> 38.1%.
    seen, uniq = set(), []
    for p in eligible:
        k = tuple([input_of[p]] +
                  [(mol_of(gens[n][p]), (gens[n][p].get('gen_sentence') or '').strip())
                   for n in arms])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(p)
    n_dupe = len(eligible) - len(uniq)
    eligible = uniq

    rng = random.Random(a.seed)

    # 3. One case per INPUT MOLECULE (the fix build_g3g4_panel.py documented but left as dead
    #    code, so it never ran). Duplicate-input families -- 6XOL/6XOM/6XOP, 7I9G -- otherwise
    #    let one rationale's errors be counted three times in the rate.
    by_input = {}
    for p in rng.sample(eligible, len(eligible)):
        k = input_of[p]
        by_input.setdefault(k, []).append(p)
    capped = sorted(p for v in by_input.values() for p in v[:a.per_input])
    n_clust = len(eligible) - len(capped)

    chosen = sorted(rng.sample(capped, min(a.n, len(capped))))
    print('eligible %d -> dropped %d identical-proposal, %d duplicate-content, %d same-input '
          '-> %d available; sampled %d' % (n_elig, len(ident), n_dupe, n_clust, len(capped),
                                           len(chosen)))
    if len(chosen) < a.n:
        print('NOTE: asked for %d, only %d cases survive the filters. The shortfall is printed '
              'rather than quietly padded.' % (a.n, len(chosen)))

    os.makedirs(a.out, exist_ok=True)
    key, blocks, side_count = {}, [], {n: 0 for n in arms}
    for i, pid in enumerate(chosen, 1):
        rec = recs[pid]
        sides = list(arms)
        rng.shuffle(sides)
        key['C%04d' % i] = {'pair': pid, **{SLOTS[j]: sides[j] for j in range(len(sides))}}
        side_count[sides[0]] += 1
        mi = rec['MODEL_INPUT']
        cards = []
        for slot, mname in zip(SLOTS, sides):
            r = gens[mname][pid]
            cards.append('  [%s] PROPOSED MOLECULE: %s\n      RATIONALE: %s'
                         % (slot, mol_of(r), (r.get('gen_sentence') or '').strip()))
        blocks.append("""
================================================================================
CASE C{i:04d} of {n}   target {tgt}
================================================================================
INPUT LIGAND
  SMILES: {ins}

INPUT CONTACT TABLE -- each atom's NEAREST protein atom, measured in the input crystal
{atoms}

--------------------------------------------------------------------------------
{k} INDEPENDENT PROPOSALS. Each is one model's OWN proposed molecule together with its
OWN rationale. There is no reference answer and you are NOT being asked whether the
proposed molecule is the one a crystallographer made -- many analogues are valid.

{cards}
--------------------------------------------------------------------------------
For EACH slot, answer every axis. See BRIEF.md for the definitions, which are the contract.

{axes}
  one_line_why

Then: best_overall ({slots} | none) and why.
""".format(i=i, n=len(chosen), tgt=rec.get('target', '?'), ins=mi.get('input_smiles', '?'),
           atoms=fmt_atoms(mi.get('atoms') or []), k=len(arms),
           cards='\n\n'.join(cards), slots=' | '.join(SLOTS[:len(arms)]),
           axes='\n'.join('  %s' % k for k, _d in AXES)))

    panel = '\n'.join(blocks)

    # A page that names an arm is a page that is no longer blind. This has to fail the build, not
    # warn: a warning in a build log is a warning nobody reads before the package is sent.
    low = panel.lower()
    hits = [b for b in BANNED if b.lower() in low]
    assert not hits, 'panel text leaks round-identifying strings: %s' % hits

    open(os.path.join(a.out, 'panel.txt'), 'w').write(panel)
    kp = os.path.join(a.out, 'KEY_DO_NOT_SHOW_REVIEWERS.json')
    json.dump(key, open(kp, 'w'), indent=1)
    print('wrote %s/panel.txt: %d cases, %d slots each' % (a.out, len(chosen), len(arms)))
    print('side balance (slot A): %s' % ', '.join('%s=%d' % (k, v) for k, v in side_count.items()))
    print('key: %s  -- MOVE THIS OUT OF THE FOLDER before handing the package over' % kp)

    if a.package:
        open(os.path.join(a.out, 'BRIEF.md'), 'w').write(brief(len(chosen), len(arms)))
        print('wrote %s/BRIEF.md' % a.out)


def brief(ncases, narms):
    rows = '\n'.join('### `%s`\n\n%s\n' % (k, d) for k, d in AXES)
    return """# Panel brief — {n} cases, {k} proposals each

You are judging RATIONALES, not molecules. For each case you get an input ligand, its contact
table measured in the input crystal, and {k} proposals. Each proposal is one model's own molecule
together with its own rationale for it.

**There is no reference answer.** A molecule has many valid analogues, so you are never asked
whether a proposal is the one a crystallographer actually made. Every question below is about
SELF-CONSISTENCY: does this rationale correctly describe the step from the input to *this
proposal's own* molecule, and is what it claims supported by the table on the page?

## The axes

{rows}
### `one_line_why`

One sentence. If you can tell the proposals apart by writing style, length or number of citations,
say so here — that is a finding about the corpus, not a distraction.

## Rules that change the numbers

* **Score every slot on every case.** A slot you skip is indistinguishable from a slot you judged
  false, and these rates are what gets published.
* **Undecidable ownership counts as FALSE** on `atom_attribution_ok`, and say so in
  `one_line_why`. An earlier panel resolved these silently as true and published 68.8% where the
  strict reading gave ~46%.
* **`intent_is_specific` and `intent_is_useful` are null when no intent is stated** — not false.
  The difference matters: false means a bad intent, null means no intent, and they are reported
  as different things.
* **Slot letters are re-randomised on every case.** Tallying by letter measures nothing; do not
  try. A previous reviewer correctly reported that "no slot letter separates itself", which was
  true and meaningless.
* Do not read another reviewer's file before submitting yours.

## Output

One JSON object keyed by case id (`C0001`…), each value holding a key per slot, each slot holding
every axis above plus `one_line_why`, and `best_overall`.

```json
{{"C0001": {{"A": {{"edit_identified_correctly": true, "atom_attribution_ok": false,
            "invented_chemistry": false, "chemically_sensible_edit": true,
            "would_show_a_chemist": false, "intent_stated": true,
            "intent_is_specific": true, "intent_is_useful": false,
            "one_line_why": "cites a real 3.5 A contact but on the atom the edit removed"}},
            "B": {{"...": "..."}}, "best_overall": "B"}}}}
```
""".format(n=ncases, k=narms, rows=rows)


if __name__ == '__main__':
    main()
