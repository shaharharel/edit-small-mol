#!/usr/bin/env python
"""Build a blinded chemist panel asking whether a rationale sentence is USEFUL and POCKET-RELATED.

WHY THIS PANEL EXISTS. The sarlitA arm scored `sentences_naming_a_residue = 0.000` on the frozen
262-pair benchmark, which read as "the model never talks about the pocket". That reading was wrong
twice over. First the metric: its regex wants `SER92`, and authors write `Arg-108`, `Lys498`,
`E274`, so every author-format residue was invisible -- counted properly, 16.0% of generations name
a residue and 34.7% name a pocket, subsite or site feature. Second the benchmark: its references
carry an explicit distance in 262 of 262 sentences while NO author sentence in the training data
carries one (0 of 492), so the benchmark scores a vocabulary the supervision never contained.

What a lexicon cannot settle is whether the sentences are any USE. The generations are also
mode-collapsed -- 100% open "The authors explain", 5 distinct six-word openings against 269 in the
training labels, 99.2% explain a weakening -- so a chemist is being asked to find the signal inside
a formula. Hence the two questions here, which are the ones actually asked: is this sentence about
the binding pocket, and would it help you decide whether to make the compound.

THREE ARMS, BLINDED. Rating the model alone would answer nothing, because "not useful" could mean
the model is bad OR that one-sentence SAR rationale is never useful to a chemist. So each item is
drawn from one of three sources, shuffled together, with the source recorded only in a key file
written OUTSIDE the handed-out folder:

    model      the sarlitA-trained model's own sentence and its own proposed molecule
    author     a genuine author-written rationale from the sarlitA labels, with the real analogue
    grounded   a structure-grounded benchmark reference sentence, with its analogue

`author` is the ceiling that matters: if chemists do not find real author rationale useful, then
mining more of it is not worth doing, whatever the model scores. `grounded` is the style the
benchmark rewards. Comparing the three separates "the model is bad at this" from "this kind of
sentence does not help".

Calibration items pair a sentence with a DIFFERENT item's molecules. They should be judged
unsupported. A reviewer who passes them is not reading, and their batch is discarded.

Usage:
    python scripts/extraction/build_sentence_usefulness_panel.py [--out DIR] [--per-arm 30]
"""

import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.join(HERE, '..', '..', 'experiments', 'covalentformer', 'v6')
ARM = os.path.join(V6, 'sft_out_sarlitA', 'sft_pocket.jsonl')

RUBRIC = """Judge the SENTENCE, not the molecule's novelty. Five fields per item:

  about_the_pocket      Does the sentence make a claim about the binding site -- a pocket, subsite,
                        residue, or a specific protein-ligand interaction?
                        "yes"    names a pocket/subsite/residue or a specific interaction
                        "partly" gestures at binding or shape without locating it anywhere
                        "no"     purely about the molecule, potency or a property

  useful_for_decision   Would this sentence help you decide whether to make this compound?
                        1 = useless or misleading   2 = vague   3 = mildly informative
                        4 = would inform the decision   5 = would change the decision
                        Judge it as a chemist reading it cold, with the contact table beside it.

  claim_supported       Is the claim consistent with the INPUT CONTACT TABLE and the two molecules?
                        "supported"    every claim checks out
                        "unsupported"  asserts something the table neither shows nor contradicts
                        "contradicted" the table or the structures say otherwise
                        "n/a"          makes no checkable structural claim

  would_show_a_chemist  Would you put this sentence in front of a medicinal chemistry audience?

  one_line_why          One line. What is missing, wrong, or genuinely useful about it.

The sentence being formulaic is NOT by itself a reason to score it low on usefulness -- a dull
sentence that correctly locates the change is useful. Score what it tells you."""


def contact_table(prompt):
    """Pull the measured-contact block out of the training prompt, for the reviewer to check against."""
    m = re.search(r'(MEASURED POCKET CONTACTS.*?)(?:\n### Response:|\Z)', prompt, re.S)
    if not m:
        return '  (no contact table was available for this input)'
    return m.group(1).rstrip()


def sentence_of(completion):
    return (completion or '').split('\nSMILES:')[0].strip()


def load_arm():
    rows = [json.loads(l) for l in open(ARM)]
    return ([r for r in rows if r['split'] == 'train'],
            [r for r in rows if r['split'] == 'val'])


def load_generations(path):
    gens = {}
    for l in open(path):
        r = json.loads(l)
        gens[r['pair']] = r
    return gens


def build_items(gen_path, per_arm, seed, batch_size=25):
    rnd = random.Random(seed)
    train, val = load_arm()
    gens = load_generations(gen_path)

    # val pairs the model actually produced a parseable molecule for
    gen_ok = [r for r in val if gens.get(r['pair'], {}).get('gen_smiles')]
    rnd.shuffle(gen_ok)
    rnd.shuffle(train)

    # model and grounded arms drawn from DISJOINT val pairs: a reviewer who saw the same A->B twice
    # with two different sentences would anchor the second rating on the first.
    model_rows = gen_ok[:per_arm]
    grounded_rows = gen_ok[per_arm:per_arm * 2]
    author_rows = train[:per_arm]

    items = []
    for r in model_rows:
        g = gens[r['pair']]
        items.append(dict(arm='model', pair=r['pair'], target=r['target'],
                          input_smiles=r['input_smiles'], proposed=g['gen_smiles'],
                          sentence=sentence_of(g['completion']), table=contact_table(r['prompt'])))
    for r in grounded_rows:
        items.append(dict(arm='grounded', pair=r['pair'], target=r['target'],
                          input_smiles=r['input_smiles'], proposed=r['analogue_smiles'],
                          sentence=sentence_of(r['completion']), table=contact_table(r['prompt'])))
    for r in author_rows:
        items.append(dict(arm='author', pair=r['pair'], target=r['target'],
                          input_smiles=r['input_smiles'], proposed=r['analogue_smiles'],
                          sentence=sentence_of(r['completion']), table=contact_table(r['prompt'])))

    # calibration: a real sentence bolted onto someone else's chemistry.
    # Snapshot before appending: indexing `items` from the end WHILE appending to it makes the
    # offset cancel out, so every calibration item drew the same donor sentence -- and three
    # identical sentences in one panel is itself the tell the check is trying to avoid.
    pool = list(items)
    n_cal = max(3, per_arm // 10)
    for i in range(n_cal):
        host, donor = pool[i], pool[-(i + 1)]
        assert host['pair'] != donor['pair'], 'calibration donor must be different chemistry'
        items.append(dict(arm='calibration', pair=host['pair'], target=host['target'],
                          input_smiles=host['input_smiles'], proposed=host['proposed'],
                          sentence=donor['sentence'], table=host['table']))

    # A calibration item reuses another item's sentence verbatim. If both land in the SAME batch the
    # reviewer reads that sentence twice and the hidden check stops being hidden -- the first build
    # did exactly that for 1 of 3. Reshuffle until no batch holds a sentence twice, which also keeps
    # the model's own repeated sentences from appearing side by side.
    def collisions(order, batch_size):
        n = 0
        for b0 in range(0, len(order), batch_size):
            seen = set()
            for it in order[b0:b0 + batch_size]:
                if it['sentence'] in seen:
                    n += 1
                seen.add(it['sentence'])
        return n

    for attempt in range(200):
        rnd.shuffle(items)
        if collisions(items, batch_size) == 0:
            break
    else:
        raise RuntimeError('could not place items without a repeated sentence inside a batch')

    for i, it in enumerate(items, 1):
        it['item_id'] = 'item_%03d' % i
    return items


def render(items, batch_size):
    """Emit the plain-text batches, matching the format the earlier eval panels used."""
    batches, n = [], len(items)
    for b0 in range(0, n, batch_size):
        chunk = items[b0:b0 + batch_size]
        buf = []
        for it in chunk:
            idx = items.index(it) + 1
            buf.append('=' * 80)
            buf.append('ITEM %d of %d   item_id %s   id %s   target %s'
                       % (idx, n, it['item_id'], it['pair'], it['target']))
            buf.append('=' * 80)
            buf.append('INPUT LIGAND')
            buf.append('  SMILES: %s' % it['input_smiles'])
            buf.append('')
            buf.append(it['table'])
            buf.append('')
            buf.append('-' * 80)
            buf.append('ONE SENTENCE about the change from the input to the molecule below. You are')
            buf.append('NOT asked whether this is the analogue anyone actually made.')
            buf.append('')
            buf.append('  PROPOSED MOLECULE: %s' % it['proposed'])
            buf.append('  SENTENCE: %s' % it['sentence'])
            buf.append('-' * 80)
            buf.append(RUBRIC)
            buf.append('')
        batches.append('\n'.join(buf))
    return batches


START = """# Sentence usefulness panel -- are these rationales any use to a chemist?

Paste everything below the line to the agent or reviewer running this task.

---

You are scoring **one-sentence SAR rationales**. Nothing you write becomes training data. You are
answering two questions a results table cannot answer on its own:

1. **Is the sentence about the binding pocket?**
2. **Would it help a chemist decide whether to make the compound?**

Every item is the same shape: an input ligand that was crystallised in a protein pocket, that
ligand's measured contact table, one proposed molecule, and one sentence. **The items come from
more than one source and you are not told which** -- some were written by the authors of a
published paper, some by a model. Do not try to guess; score each on its own terms.

## What to do

1. Read this file in full, including the rubric that repeats under every item.
2. Work through the files in `batches/` -- {bs} items each, {n} total.
3. **Three reviewers independently per batch.** They must not read each other's output.
4. Each reviewer writes `score_out/batch_NN_rev{{A,B,C}}.json`:

```json
{{"batch": 1, "reviewer": "A",
 "items": [{{"item_id": "item_001",
            "about_the_pocket": "yes|partly|no",
            "useful_for_decision": 1,
            "claim_supported": "supported|unsupported|contradicted|n/a",
            "would_show_a_chemist": true,
            "one_line_why": "..."}}]}}
```

5. Validate before you hand back: `python tools/check_my_submission.py score_out/batch_01_revA.json`

## The one thing that will be checked

A few items pair a real sentence with **a different item's chemistry**. They are not marked. If
they are scored as supported and useful, the batch is discarded as unread. This is the only
hidden check and it is here so the useful ratings can be trusted.

## What NOT to do

- Do not reward or punish a sentence for being formulaic. A dull sentence that correctly locates
  the change is useful; a fluent one that locates nothing is not.
- Do not judge whether the proposed molecule is the one the crystallographer made. Many analogues
  are valid and that is not the question.
- Do not cite a contact that is not a row of the table you were given.
"""

CHECKER = '''#!/usr/bin/env python
"""Validate one reviewer submission. Usage: python check_my_submission.py score_out/batch_01_revA.json"""
import json, sys

POCKET = {'yes', 'partly', 'no'}
SUPP = {'supported', 'unsupported', 'contradicted', 'n/a'}


def main(path):
    d = json.load(open(path))
    errs = []
    for k in ('batch', 'reviewer', 'items'):
        if k not in d:
            errs.append('missing top-level key %r' % k)
    seen = set()
    for i, it in enumerate(d.get('items', []), 1):
        w = 'item %d' % i
        iid = it.get('item_id')
        if not iid:
            errs.append('%s: no item_id' % w)
        elif iid in seen:
            errs.append('%s: duplicate item_id %s' % (w, iid))
        else:
            seen.add(iid)
        if it.get('about_the_pocket') not in POCKET:
            errs.append('%s: about_the_pocket must be one of %s' % (w, sorted(POCKET)))
        u = it.get('useful_for_decision')
        if not isinstance(u, int) or not 1 <= u <= 5:
            errs.append('%s: useful_for_decision must be an int 1-5' % w)
        if it.get('claim_supported') not in SUPP:
            errs.append('%s: claim_supported must be one of %s' % (w, sorted(SUPP)))
        if not isinstance(it.get('would_show_a_chemist'), bool):
            errs.append('%s: would_show_a_chemist must be true/false' % w)
        if not (it.get('one_line_why') or '').strip():
            errs.append('%s: one_line_why is empty' % w)
    if errs:
        print('NOT OK -- %d problem(s):' % len(errs))
        for e in errs:
            print('  -', e)
        return 1
    print('OK: %d items, batch %s reviewer %s' % (len(d['items']), d['batch'], d['reviewer']))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', default=os.path.join(
        V6, 'sft_runs', 'chemdfm_pocket_sarlitA_eosfix', 'eval', 'generations.jsonl'))
    ap.add_argument('--out', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/sentence_usefulness_panel'))
    ap.add_argument('--per-arm', dest='per_arm', type=int, default=30)
    ap.add_argument('--batch-size', dest='batch_size', type=int, default=25)
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()

    if not os.path.exists(a.gen):
        sys.exit('generations not found: %s' % a.gen)

    items = build_items(a.gen, a.per_arm, a.seed, a.batch_size)
    batches = render(items, a.batch_size)

    os.makedirs(os.path.join(a.out, 'batches'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'tools'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'score_out'), exist_ok=True)

    for i, b in enumerate(batches, 1):
        open(os.path.join(a.out, 'batches', 'batch_%02d.txt' % i), 'w').write(b)
    open(os.path.join(a.out, 'START_HERE.md'), 'w').write(
        START.format(bs=a.batch_size, n=len(items)))
    open(os.path.join(a.out, 'tools', 'check_my_submission.py'), 'w').write(CHECKER)

    # The key never goes in the handed-out folder: it carries the arm labels and the calibration
    # item ids, which are exactly what the reviewer must not see.
    key = os.path.join(os.path.dirname(a.out.rstrip('/')),
                       os.path.basename(a.out.rstrip('/')) + '_KEY.json')
    json.dump({'seed': a.seed, 'generations': a.gen, 'n_items': len(items),
               'arms': {it['item_id']: it['arm'] for it in items},
               'calibration': [it['item_id'] for it in items if it['arm'] == 'calibration'],
               'pairs': {it['item_id']: it['pair'] for it in items}},
              open(key, 'w'), indent=2)

    from collections import Counter
    print('items %d  batches %d' % (len(items), len(batches)))
    for arm, n in sorted(Counter(it['arm'] for it in items).items()):
        print('   %-12s %d' % (arm, n))
    print('handed folder: %s' % a.out)
    print('key (NOT handed out): %s' % key)


if __name__ == '__main__':
    main()
