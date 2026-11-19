#!/usr/bin/env python3
"""Blind FOUR-ARM self-consistency panel -- the sensible/reasoning columns for every
untested arm, scored on one scale by one set of reviewers.

The first panel showed the chemists the input, the contact table, and THE ANALOGUE THAT WAS
ACTUALLY CRYSTALLISED, then asked whether the sentence described that edit. So it measured
sentence-vs-REFERENCE. That is unfair as the primary read: a molecule has many valid analogues,
and 37% of benchmark rows share a prompt with a different "correct" answer, so a model that
proposes a different reasonable analogue was scored wrong.

This panel replaces the reference with THE MOLECULE THE MODEL ITSELF EMITTED. The question becomes
self-consistency: does the rationale describe the edit from the input to the model's own output?
That has a single defensible answer, needs no reference, and is the property the model must have
for its reasoning to mean anything.

Only rows where the model emitted a parseable, different molecule are eligible -- self-consistency
is undefined with no molecule, and trivial if the model echoed the input.
"""
import argparse, json, os, random
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
EV = '/Users/shaharharel/Documents/github/edit-small-mol/data/pdb_mirror/v7_evidence.jsonl'
SCR = ('/private/tmp/claude-501/-Users-shaharharel-Documents-github-edit-small-mol/'
       'a64ce54a-c2cc-42bc-bc54-bfe1ad41d081/scratchpad/alltab/sft_runs')
# The five arms that have NEVER had a chemist panel. All in ONE panel, not five pairwise ones:
# the ChemDFM g2-vs-g3 panel put would_show_a_chemist at 12.5% for an arm the earlier panel had
# at 25.6%, so panel-to-panel drift on these columns is larger than most differences between
# arms. One panel, one set of reviewers, one scale -- then the arms are comparable to each other.
# Head-to-head to separate TWO explanations of why the external 165-case panel disagrees with the
# in-house one: a different absolute bar (calibration) versus a different ORDERING of the arms.
# ChemDFM g3 and ether0 schema B have never been scored in one panel by the in-house reviewers --
# the in-house ordering between them was assembled across two separate panels, which is not a
# comparison. Same cases, same reviewers, two arms.
# The arms are now passed in as `--models name=path`, because every previous use of this script
# edited this constant in place -- which means the file no longer records which panel it built, and
# two panels built a week apart are indistinguishable in git. The pair below is only a default for
# the current question: the A+B literature arm at epoch 5 against the published g3+g4 crystal arm.
MODELS = {}
DEFAULT_MODELS = {
    'sarlitAB_ep5': 'sft_runs/chemdfm_pocket_sarlitAB/eval_ep5/generations.jsonl',
    'g3g4':         'g3g4_eval_results/chemdfm/generations.jsonl',
}
# Sliced to the number of arms. This was 'AB', and the rubric below said "TWO INDEPENDENT
# PROPOSALS", "For EACH of A and B" and "best_overall (A | B | none)" in prose -- so passing a
# third arm would have printed a third card onto a page that never asked anyone to score it.
SLOTS = 'ABCDEF'


def gen_sentence(r):
    """The model's own prose, wherever the writer put it.

    The older eval writer emits `gen_sentence`. gen_from_prompts.py, which produced the M1/M2
    runs, writes the whole model output to `completion` (rationale, then a `SMILES:` line) and
    keeps the PROMPT's intent sentence under `sentence` -- so reading `gen_sentence` alone made
    every one of its rows ineligible and the panel silently came out empty.
    """
    t = r.get('gen_sentence')
    if t is None and r.get('gen_smiles') is not None:
        t = (r.get('completion') or '').split('SMILES:', 1)[0]
    return (t or '').strip()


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
        if a.get('interaction'):
            bits.append(str(a['interaction']))
        out.append('    ' + '  '.join(bits))
    if len(atoms) > limit:
        out.append('    ... %d more atom rows' % (len(atoms) - limit))
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--models', nargs='+', default=None, metavar='NAME=PATH',
                    help='arms to compare, e.g. sarlitAB_ep5=<path> g3g4=<path>')
    ap.add_argument('--restrict-to-batches', default=None,
                    help='only sample cases appearing in these panel .txt batches, so a '
                         'difference between two panels cannot be a difference in which '
                         'molecules were looked at. Off by default: it was hard-wired to one '
                         'earlier panel, which silently shrank eligibility for every later use.')
    a = ap.parse_args()

    global MODELS
    MODELS = dict(m.split('=', 1) for m in a.models) if a.models else dict(DEFAULT_MODELS)
    print('arms: %s' % ', '.join(MODELS))

    gens = {}
    for k, p in MODELS.items():
        path = p if os.path.isabs(p) else os.path.join(HERE, p)
        gens[k] = {json.loads(l)['pair']: json.loads(l) for l in open(path)}

    eligible = []
    common = set.intersection(*[set(g) for g in gens.values()])
    for pid in sorted(common):
        ok = True
        for k in MODELS:
            r = gens[k][pid]
            g = canon(r.get('gen_smiles_canonical') or r.get('gen_smiles'))
            if not g or not gen_sentence(r):
                ok = False
        if ok:
            eligible.append(pid)
    if a.restrict_to_batches:
        import glob as _g
        import re as _re
        ext = set()
        for _f in _g.glob(os.path.join(os.path.expanduser(a.restrict_to_batches), '*.txt')):
            ext |= set(_re.findall(r'id (\S+ \S+->\S+)', open(_f).read()))
        before = len(eligible)
        eligible = [p for p in eligible if p in ext]
        print("eligible restricted to %s: %d of %d" % (a.restrict_to_batches, len(eligible), before))
    # ONE CASE PER DISTINCT SET OF PROPOSALS, NOT PER BENCHMARK PAIR. A benchmark pair is
    # (input -> reference analogue), but a model's proposal is a function of the INPUT ALONE -- it
    # never sees the reference. So two pairs that share an input and differ only in which analogue
    # was crystallised yield the IDENTICAL two proposals, and putting both in the panel asks a
    # reviewer to score the same two molecules and the same two sentences twice.
    #
    # The first run of this panel sampled 60 pairs and carried only 54 distinct proposal sets:
    # cases 56-59 were one set scored four times. That inflates n by 10% with correlated
    # observations, and it is invisible in the panel text because the pair ids differ.
    #
    # Dedup on the proposals themselves rather than on the input, because two inputs could in
    # principle both produce an echo or the same obvious analogue, and that is the same problem.
    rng = random.Random(a.seed)
    by_props, dropped = {}, 0
    for pid in eligible:
        sig = frozenset(canon(gens[k][pid].get('gen_smiles_canonical')
                              or gens[k][pid].get('gen_smiles')) for k in MODELS)
        if sig in by_props:
            dropped += 1
            continue
        by_props[sig] = pid
    uniq = sorted(by_props.values())
    if dropped:
        print('dropped %d pair(s) whose proposals duplicate another pair\'s (same input, '
              'different reference analogue): %d distinct proposal sets from %d eligible pairs'
              % (dropped, len(uniq), len(eligible)))
    chosen = sorted(rng.sample(uniq, min(a.n, len(uniq))))
    print('eligible pairs (both models emitted a molecule and a sentence): %d; distinct proposal '
          'sets %d; sampled %d' % (len(eligible), len(uniq), len(chosen)))

    recs = {}
    for line in open(EV):
        r = json.loads(line)
        if r['pair'] in set(chosen):
            recs[r['pair']] = r

    os.makedirs(a.out, exist_ok=True)
    n_arms = len(MODELS)
    n_word = {2: 'TWO', 3: 'THREE', 4: 'FOUR', 5: 'FIVE', 6: 'SIX'}.get(n_arms, str(n_arms))
    slot_list = (', '.join(SLOTS[:n_arms - 1]) + ' and ' + SLOTS[n_arms - 1]
                 if n_arms > 1 else SLOTS[0])
    slot_choices = ' | '.join(SLOTS[:n_arms])
    key, blocks = {}, []
    for i, pid in enumerate(chosen, 1):
        rec = recs[pid]
        sides = list(MODELS)
        rng.shuffle(sides)
        key[pid] = {SLOTS[j]: sides[j] for j in range(len(sides))}
        mi = rec['MODEL_INPUT']
        cards = []
        for slot, mname in zip(SLOTS, sides):
            r = gens[mname][pid]
            cards.append("""  [{slot}] PROPOSED MOLECULE: {smi}
      RATIONALE: {sent}""".format(slot=slot,
                                  smi=canon(r.get('gen_smiles_canonical') or r.get('gen_smiles')),
                                  sent=gen_sentence(r)))
        blocks.append("""
================================================================================
CASE {i} of {n}   id {pid}   target {tgt}
================================================================================
INPUT LIGAND
  SMILES: {ins}

INPUT CONTACT TABLE -- each atom's NEAREST protein atom, measured in the input crystal
{atoms}

--------------------------------------------------------------------------------
{n_word} INDEPENDENT PROPOSALS. Each is one model's OWN proposed molecule together with
its OWN rationale. There is no reference answer and you are NOT being asked whether
the proposed molecule is the one a crystallographer made -- many analogues are valid.

{cards}
--------------------------------------------------------------------------------
For EACH of {slot_list}, judge ONLY self-consistency and groundedness:

  edit_identified_correctly  Compare the INPUT SMILES with that proposal's OWN molecule. Does the
                             rationale describe the change that actually separates those two
                             structures? If the rationale talks about removing a group that is
                             present in both, or ignores the group that actually changed, this is
                             false.
  atom_attribution_ok        Every distance or contact the rationale cites: is it a real row of
                             the input contact table, AND attached to the atom that owns it?
  invented_chemistry         Does it assert a contact, bond or interaction the table does not
                             support?
  chemically_sensible_edit   Is the proposed molecule a reasonable medicinal-chemistry analogue of
                             the input at all (not a different scaffold, not nonsense)?
  would_show_a_chemist       Would you put this molecule-plus-rationale in front of a medicinal
                             chemistry audience?
  one_line_why

Then: best_overall ({slot_choices} | none) and why.

Return ONE json object keyed by the case id, each value holding a key per slot {slot_list} with the five
booleans plus one_line_why, and best_overall. Score every slot on every case: a slot you skip is
indistinguishable from a slot you judged false, and the rates are what the table reports.
""".format(i=i, n=len(chosen), pid=pid, tgt=rec.get('target', '?'),
           ins=mi.get('input_smiles', '?'), atoms=fmt_atoms(mi.get('atoms') or []),
           cards='\n\n'.join(cards), n_word=n_word, slot_list=slot_list,
           slot_choices=slot_choices))

    open(os.path.join(a.out, 'panel.txt'), 'w').write('\n'.join(blocks))
    # OUTSIDE a.out. The key was previously written into the folder that gets handed to reviewers,
    # where the slot-to-arm mapping is one `ls` away from unblinding the whole panel.
    kp = os.path.join(os.path.dirname(a.out.rstrip('/')),
                      os.path.basename(a.out.rstrip('/')) + '_KEY.json')
    json.dump(key, open(kp, 'w'), indent=2)
    print('wrote %s/panel.txt: %d cases; key at %s' % (a.out, len(key), kp))
    # Every arm against every slot, not just "arm one in slot A". With three arms a shuffle can be
    # balanced on slot A and still put one arm last twice as often as the others, and slot position
    # is a known bias at this panel size -- so it has to be visible before reviewers are dispatched.
    print('slot balance (arm x slot, out of %d cases)' % len(key))
    for m in sorted(MODELS):
        print('  %-18s %s' % (m, '  '.join(
            '%s:%d' % (sl, sum(1 for v in key.values() if v.get(sl) == m))
            for sl in SLOTS[:n_arms])))


if __name__ == '__main__':
    main()
