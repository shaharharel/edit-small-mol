#!/usr/bin/env python3
"""Blind panel over the LABELS THEMSELVES -- not over any model's output.

Every chemist panel in this project so far has scored what a trained model emitted. That answers
"which training set produces better sentences", and it cannot answer "are these two label sets
measuring the same thing", because a model's output is its training labels filtered through
whatever it failed to learn. This script puts the reference sentences in front of reviewers.

THE PAIRING IS THE WHOLE POINT
------------------------------
The two label families were written over different pair pools -- 0 shared pair ids out of 656 and
7,692 -- so an unpaired comparison would be confounded by which pairs each family happened to
cover: different targets, different pocket quality, different papers. But 71 pairs carry the SAME
(input_smiles, analogue_smiles) in both families, 70 of them on the same target and 69 in the same
PDB entry. On those, both families describe one identical edit, so a reviewer preference is a
preference between ways of describing chemistry rather than between chemistries.

That is also this panel's main limitation, stated up front: 71 pairs that both pipelines happened
to reach are not a random sample of either corpus. The corpus-level text statistics printed at the
end are there so the reader can judge how typical these 71 are before generalising from them.

WHAT IS ASKED, AND WHY IT IS NOT THE USUAL RUBRIC
-------------------------------------------------
The decision in front of us is not "which label set wins". It is whether to train on them jointly
or separately, and the measured answer so far is that joint training produces a model
indistinguishable from the crystal arm alone -- 656 literature rows against 7,692 crystal rows
left no trace of the literature voice. So this panel asks, per case, whether the two sentences are
REDUNDANT, COMPLEMENTARY or CONTRADICTORY, and whether a merged sentence would beat either. If
they are mostly complementary, the joint arm is failing a mixing problem, not a data problem, and
8%-of-corpus is the thing to fix. If they are mostly redundant, there is nothing to mix.

`has_design_intent` is scored separately from usefulness because it is the one thing the
literature family structurally has and the crystal family structurally lacks: an author's stated
reason for making the compound. A crystal label can name every contact spent and gained and still
not say what the chemist was reaching for.

    python build_label_panel.py --out ~/Downloads/covalentformer_labelling_task/labels_lit_vs_crystal
"""
import argparse
import collections
import json
import os
import random
import re

ARMS = {
    'literature': 'sft_out_sarlitAB',   # worker extractions of what the paper's authors said
    'crystal':    'sft_out_g3g4',       # sentences written against the measured contact table
}
SLOTS = 'AB'
HERE = os.path.dirname(os.path.abspath(__file__))


def load(arm_dir, split='train'):
    rows = []
    for line in open(os.path.join(HERE, arm_dir, 'sft_pocket.jsonl')):
        r = json.loads(line)
        if r['split'] == split:
            rows.append(r)
    return rows


def table_block(prompt):
    """The contact table as the labeller saw it, lifted back out of the prompt.

    Re-rendering it from `table_residues` would show reviewers a different table from the one the
    sentence was written against, and the question here is whether the sentence is checkable
    against ITS OWN evidence.
    """
    m = re.search(r'(MEASURED POCKET CONTACTS.*?)(?:\n\n|\n### |\Z)', prompt, re.S)
    return m.group(1).rstrip() if m else '(no contact table in this row)'


def stats(sents):
    res = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|'
                     r'TRP|TYR|VAL)[- ]?\d+', re.I)
    dist = re.compile(r'\d+\.\d+\s*(?:Å|A\b)')
    intent = re.compile(r'\b(designed|intended|aim|to improve|to increase|to probe|to explore|'
                        r'in order to|sought|strategy|rationale|hypothesis|to test)\b', re.I)
    auth = re.compile(r'\b(the authors|authors (explain|report|note|state)|series[- ]level|'
                      r'retrospectively)\b', re.I)
    n = max(1, len(sents))
    return {
        'n': len(sents),
        'mean_words': sum(len(s.split()) for s in sents) / n,
        'names_a_residue': sum(1 for s in sents if res.search(s)) / n,
        'cites_a_distance': sum(1 for s in sents if dist.search(s)) / n,
        'intent_language': sum(1 for s in sents if intent.search(s)) / n,
        'attributes_to_authors': sum(1 for s in sents if auth.search(s)) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--batch', type=int, default=15, help='cases per reviewer batch')
    ap.add_argument('--n', type=int, default=0, help='0 = every paired case')
    a = ap.parse_args()
    out = os.path.expanduser(a.out.rstrip('/'))

    arms = {k: load(v) for k, v in ARMS.items()}
    idx = {}
    for k, rows in arms.items():
        d = collections.defaultdict(list)
        for r in rows:
            d[(r['input_smiles'], r['analogue_smiles'])].append(r)
        idx[k] = d
        print('%-11s %5d train rows, %5d distinct edits' % (k, len(rows), len(d)))

    shared = sorted(set(idx['literature']) & set(idx['crystal']))
    print('edits labelled by BOTH families: %d' % len(shared))

    rng = random.Random(a.seed)
    chosen = shared if not a.n else sorted(rng.sample(shared, min(a.n, len(shared))))

    key, blocks = {}, []
    for i, k in enumerate(chosen, 1):
        # One label per family per case. Where the crystal family wrote the same edit twice (g3 and
        # g4 are two labelling passes), the first is taken rather than both: showing two crystal
        # sentences and one literature sentence would let a reviewer infer the family from the
        # count alone, which unblinds the panel.
        picks = {fam: idx[fam][k][0] for fam in ARMS}
        lit = picks['literature']
        cid = '%s %s' % (lit.get('pdb', '?'), lit['pair'].split(None, 1)[-1])
        fams = list(ARMS)
        rng.shuffle(fams)
        key[cid] = {SLOTS[j]: fams[j] for j in range(len(fams))}
        cards = []
        for slot, fam in zip(SLOTS, fams):
            cards.append('  [%s] %s' % (slot, (picks[fam].get('reference_sentence')
                                               or picks[fam]['completion'].split('\nSMILES:')[0]
                                               ).strip()))
        blocks.append("""
================================================================================
CASE {i} of {n}   id {cid}   target {tgt}
================================================================================
THE EDIT (identical for both sentences below)
  INPUT    : {ins}
  ANALOGUE : {ans}

MEASURED CONTACTS OF THE INPUT LIGAND, as both labellers saw them
{table}

--------------------------------------------------------------------------------
TWO SENTENCES, WRITTEN INDEPENDENTLY ABOUT THAT SAME EDIT. These are human- and
pipeline-written reference labels, not model output. Neither is a right answer.

{cards}
--------------------------------------------------------------------------------
For EACH of A and B:

  about_the_pocket        yes / partly / no. Does it engage the PROTEIN environment -- a residue, a
                          subpocket, a contact, sterics against something? `yes` = the pocket is the
                          substance. `partly` = gestured at ("fits deeper", "more room") naming
                          nothing in it. `no` = purely about the molecule.
  has_design_intent       yes / no. Does it say what the change was FOR -- what a chemist was
                          reaching for? A pure statement of consequence ("gives up the 2.8 A bond")
                          is `no`, however good it is. This is scored separately from usefulness on
                          purpose: do not reward or punish a sentence twice for the same property.
  verifiable_against_table  yes / partly / no. Could you check this sentence against the contact
                          table above? A claim with no checkable content is `no` even if plausible.
  useful_for_decision     1-5. Would it help a medicinal chemist decide what to make next?
                          1 = no information. 2 = a direction, no reason. 3 = plausible mechanism,
                          unverifiable. 4 = specific checkable structural claim. 5 = would change
                          what you synthesise. Not a politeness score: vague-but-true is a 1 or 2.
  one_line_why

Then, for the CASE as a whole:

  more_useful             "A" | "B" | "none"
  relationship            "redundant"      they say the same thing
                          "complementary"  each carries something the other lacks
                          "contradictory"  they cannot both be true of this edit
                          "unrelated"      they are not about the same change
  merged_would_be_better  yes / no. Would one sentence carrying BOTH sentences' content be more
                          useful than the better of the two alone?
  relationship_why        one line

Return ONE json object keyed by the case id, each value holding a key per slot A and B with the
five per-label fields, plus more_useful, relationship, merged_would_be_better and
relationship_why. Score every slot on every case: a skipped slot is indistinguishable from a low
one, and the rates are what the table reports.
""".format(i=i, n=len(chosen), cid=cid, tgt=lit.get('target', '?'),
           ins=lit['input_smiles'], ans=lit['analogue_smiles'],
           table=table_block(lit['prompt']), cards='\n\n'.join(cards)))

    os.makedirs(os.path.join(out, 'batches'), exist_ok=True)
    open(os.path.join(out, 'panel.txt'), 'w').write('\n'.join(blocks))
    for b in range(0, len(blocks), a.batch):
        bn = b // a.batch + 1
        open(os.path.join(out, 'batches', 'batch_%02d.txt' % bn), 'w').write(
            '\n'.join(blocks[b:b + a.batch]))
    # OUTSIDE the handed-out folder: inside it, the slot-to-family mapping is one `ls` from
    # unblinding the panel.
    kp = os.path.join(os.path.dirname(out), os.path.basename(out) + '_KEY.json')
    json.dump(key, open(kp, 'w'), indent=2)
    print('wrote %s/panel.txt: %d cases in %d batches; key at %s'
          % (out, len(key), (len(blocks) + a.batch - 1) // a.batch, kp))
    for fam in sorted(ARMS):
        print('  %-11s %s' % (fam, '  '.join(
            '%s:%d' % (s, sum(1 for v in key.values() if v.get(s) == fam)) for s in SLOTS)))

    # ---- how typical are these 71 of the corpora they came from? -----------------------------
    print('\ncorpus text statistics -- the panel cases against each family as a whole')
    print('%-24s %8s %7s %9s %9s %8s %8s'
          % ('', 'n', 'words', 'names-res', 'distance', 'intent', 'authors'))
    for fam, d in sorted(ARMS.items()):
        allsent = [(r.get('reference_sentence') or r['completion'].split('\nSMILES:')[0]).strip()
                   for r in arms[fam]]
        panelsent = [(idx[fam][k][0].get('reference_sentence')
                      or idx[fam][k][0]['completion'].split('\nSMILES:')[0]).strip()
                     for k in chosen]
        for tag, ss in (('%s (all)' % fam, allsent), ('%s (panel)' % fam, panelsent)):
            s = stats(ss)
            print('%-24s %8d %7.1f %8.0f%% %8.0f%% %7.0f%% %7.0f%%'
                  % (tag, s['n'], s['mean_words'], 100 * s['names_a_residue'],
                     100 * s['cites_a_distance'], 100 * s['intent_language'],
                     100 * s['attributes_to_authors']))


if __name__ == '__main__':
    main()
