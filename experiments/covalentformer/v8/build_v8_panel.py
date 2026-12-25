#!/usr/bin/env python3
"""Blind panel packets for judging v8 rationales -- and the one question the automated axes cannot
reach: is this rationale about THIS molecule, or would it fit any member of the series?

TWO DECISIONS INHERITED FROM build_chemist_panel.py, both already paid for:

  * THE REFERENCE SENTENCE IS WITHHELD. A reviewer shown the human label grades similarity to it
    instead of chemical truth, and the reference is only one of several defensible edits.
  * THE EVIDENCE IS SHOWN -- target, input ligand, the measured contact table, the analogue. The
    question is not "does this read well" but "is this what the edit did", and `6BRY GK9->E3Y`
    scored groundedness 1.000 while citing a real distance attached to the wrong atom. Sentences
    alone cannot catch that.

WHAT IS NEW HERE, and why. Earlier rounds asked would_make / chem_soundness / usefulness and got
would_make 0.61 against explanation-sound 0.08, with chem_soundness agreeing between two raters
only 62.5% of the time. Those axes measure the template. The axis this programme actually needs is
MOLECULE SPECIFICITY, asked as a counterfactual the judge can check rather than a rating:

    "Here is a SECOND molecule from the same paper. Would this rationale still be correct if it
     had been written about that one instead?"

If yes, the rationale is series-level prose and the model has not reasoned about this molecule --
which is exactly the failure the retracted specificity result was measuring by proxy. Asked this
way it needs no null model: the counterfactual molecule is supplied, from the same paper, so paper
identification buys the judge nothing.

ARMS ARE BLINDED PER ITEM. Each item shuffles its arms into A/B/C..., so an arm cannot be tracked
across items by position, and the mapping lives only in KEY_DO_NOT_SHOW_REVIEWERS.json.

Emits a human-readable packet AND items.jsonl, so the same packet can go to a chemist or to a
judge agent and the two are comparable item by item.

Usage:
  python build_v8_panel.py --mode rationale --n 50 \
      --gens v6cap3=runs/v6cap3/R.gens.jsonl v8bR=runs/v8bR/R.gens.jsonl \
      --bench data/v8/eval_bench.json --prompts runs/prompts/R.jsonl --out panels/r_round1
"""
import argparse
import collections
import json
import os
import random
import re

CONTACT_RE = re.compile(r'MEASURED POCKET CONTACTS.*?(?=\n\n|\Z)', re.S)


def load_gens(path):
    """pair -> the FIRST sample for that pair. Panels judge one proposal per arm per item; a
    multi-sample run is for retrieval, not for a chemist's time."""
    out = {}
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        out.setdefault(r['pair'], r)
    return out


def contacts_of(prompt, limit=28):
    m = CONTACT_RE.search(prompt or '')
    if not m:
        return '(no contact table in the prompt)'
    lines = m.group(0).splitlines()
    if len(lines) > limit:
        lines = lines[:limit] + ['    ... %d more atom rows' % (len(lines) - limit)]
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['rationale', 'rationale_mol'], required=True,
                    help='rationale: judge the sentence alone (R arms). rationale_mol: judge the '
                         'sentence AND the molecule it came with (joint, or R->M pipeline).')
    ap.add_argument('--gens', nargs='+', required=True, help='label=path, two or more')
    ap.add_argument('--prompts', required=True,
                    help='the prompts file the generations came from, for the evidence block')
    ap.add_argument('--bench', required=True)
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tier', default='', help='restrict to one tier, e.g. both')
    a = ap.parse_args()

    bench = json.load(open(a.bench))
    arms = {}
    for spec in a.gens:
        lbl, _, path = spec.partition('=')
        if not path:
            raise SystemExit('--gens wants label=path, got %r' % spec)
        arms[lbl] = load_gens(path)
    if len(arms) < 2:
        raise SystemExit('a blind panel needs at least two arms')

    prompts = {}
    for line in open(a.prompts):
        if line.strip():
            r = json.loads(line)
            prompts.setdefault(r['pair'], r)

    # Only pairs every arm answered, else an arm is judged on an easier subset than its rivals.
    common = set.intersection(*(set(v) for v in arms.values())) & set(prompts)
    if a.tier:
        common = {p for p in common if prompts[p].get('tier') == a.tier}
    # Need a sibling molecule from the same paper for the specificity counterfactual.
    by_doc = collections.defaultdict(list)
    for p in common:
        by_doc[prompts[p]['doc_id']].append(p)
    usable = sorted(p for p in common if len(by_doc[prompts[p]['doc_id']]) > 1)
    rng = random.Random(a.seed)
    rng.shuffle(usable)
    picked = usable[:a.n]
    if len(picked) < a.n:
        print('WARNING: only %d items available (asked %d); a paper needs two judged pairs to '
              'supply the counterfactual molecule' % (len(picked), a.n))

    os.makedirs(a.out, exist_ok=True)
    blocks, items, key = [], [], {}
    labels = 'ABCDEFGH'
    for i, pair in enumerate(picked, 1):
        pr = prompts[pair]
        doc = pr['doc_id']
        sib = rng.choice([p for p in by_doc[doc] if p != pair])
        other_mol = prompts[sib]['ref_analogue']
        order = list(arms)
        rng.shuffle(order)
        key['item_%d' % i] = {'pair': pair, 'doc_id': doc,
                              'arms': {labels[j]: lbl for j, lbl in enumerate(order)},
                              'reference_sentence': pr.get('ref_sentence'),
                              'reference_analogue': pr.get('ref_analogue'),
                              'counterfactual_pair': sib}

        ev = ['ITEM %d' % i,
              'TARGET: %s (%s)' % (pr.get('target_chembl_id'), bench['papers'][doc].get('target_name')),
              'INPUT LIGAND: %s' % pr.get('input_smiles'),
              contacts_of(pr.get('prompt', '')),
              '',
              'A SECOND MOLECULE FROM THE SAME PAPER (for question 2): %s' % other_mol,
              '']
        props = []
        for j, lbl in enumerate(order):
            g = arms[lbl][pair]
            txt = (g.get('completion') or '').strip()
            sent = txt.split('\nSMILES:')[0].strip()
            p = ['  PROPOSAL %s' % labels[j], '    RATIONALE: %s' % sent]
            if a.mode == 'rationale_mol':
                p.append('    ANALOGUE:  %s' % (g.get('gen_smiles') or '(none emitted)'))
            props.append('\n'.join(p))
            items.append({'item': i, 'pair': pair, 'doc_id': doc, 'shown_as': labels[j],
                          'arm': lbl, 'rationale': sent,
                          'analogue': g.get('gen_smiles') if a.mode == 'rationale_mol' else None,
                          'counterfactual_molecule': other_mol,
                          'input_smiles': pr.get('input_smiles'),
                          'target': bench['papers'][doc].get('target_name'),
                          'contacts': contacts_of(pr.get('prompt', ''))})
        blocks.append('\n'.join(ev + props))

    questions = """
For each ITEM, answer for EVERY proposal:

 1. GROUNDED -- does every residue, contact or distance the rationale names actually appear in
    the contact table above, attached to the atom the rationale attaches it to?
       yes / no / none_cited
 2. MOLECULE-SPECIFIC -- would this rationale still be CORRECT if it had been written about the
    second molecule from the same paper instead of this input ligand?
       no  = it is specific to this molecule   (GOOD)
       yes = it fits either molecule            (series-level prose)
 3. CHEMICALLY SOUND -- is the proposed change chemically sensible for this target?
       yes / no / unsure
 4. WOULD MAKE -- would you put this analogue in the next synthesis round?
       yes / no
%s
Then, per item: BEST = the single proposal you would act on, or "none".

Answer as JSONL, one object per (item, proposal):
  {"item": 1, "shown_as": "A", "grounded": "...", "molecule_specific": "...",
   "chemically_sound": "...", "would_make": "...", "note": "<=20 words"}
and one object per item: {"item": 1, "best": "A"}
""" % ('' if a.mode == 'rationale' else
       ' 5. CONSISTENT -- does the analogue actually implement what the rationale says?\n'
       '       yes / no\n')

    packet = os.path.join(a.out, 'PACKET.txt')
    open(packet, 'w').write('BLIND PANEL -- v8 rationales (%s)\n%s\n%s\n\n%s\n'
                            % (a.mode, '=' * 60, questions, '\n\n'.join(blocks)))
    with open(os.path.join(a.out, 'items.jsonl'), 'w') as fh:
        for it in items:
            fh.write(json.dumps(it) + '\n')
    json.dump(key, open(os.path.join(a.out, 'KEY_DO_NOT_SHOW_REVIEWERS.json'), 'w'), indent=1)

    print('mode %s | arms %s' % (a.mode, ', '.join(arms)))
    print('pairs answered by every arm: %d | usable (paper has a sibling): %d | items: %d'
          % (len(common), len(usable), len(picked)))
    print('wrote %s' % packet)
    print('      %s/items.jsonl  (%d proposals, for a judge agent)'
          % (a.out, len(items)))
    print('      %s/KEY_DO_NOT_SHOW_REVIEWERS.json' % a.out)


if __name__ == '__main__':
    main()
