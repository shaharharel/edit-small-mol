#!/usr/bin/env python3
"""Why is explanation_is_sound only 0.08? Classify the labellers' reasons and check them.

    python experiments/covalentformer/v6/error_analysis_cohort_judgement.py

CONTEXT. The blind cohort round (613 candidates, 5 targets, 2 labellers, scored by
`score_cohort_judgement.py`) returned interesting_analogue 0.87, intent_is_clear 0.91,
would_make_it 0.61 -- and explanation_is_sound 0.08. So the labellers approve the MOLECULES and
reject the SENTENCES. 655 of the 750 approvals carry an explanation the labeller judged unsound.
This script asks what exactly is wrong with those sentences, per target, and which categories are
fixable in the pipeline versus inherent to the task.

THE 0.08 IS NOT A REGRESSION, WHICH IS THE FIRST THING TO GET RIGHT. The closest prior axis was
`reasoning_helpful` in the covalent-programmes rounds, which was true 1 time in 2,934 labels
(0.0003) with every item's `one_line_why` filled in, so that zero is a real verdict rather than an
unfilled template. would_make_it over the same rounds was 0.163-0.238 against 0.612 here. Both
numbers moved UP. They are also not the same question -- "helpful" is utility, "sound" is
correctness -- and the cohort composition and labellers differ, so this is a direction, not a
measured delta. The script prints both so the comparison is never made from memory.

TAXONOMY. Categories are regex over the labellers' free-text notes, counted MULTI-LABEL (a note
can raise two faults) and also as a PRIMARY category by priority, because the totals otherwise
exceed the number of notes and look like a bigger problem than they are. The categories were read
off a sample of notes first, not invented a priori; `--dump N` prints uncategorised notes so the
taxonomy can be checked for the faults it is missing rather than only confirmed on the ones it
catches.

EACH CATEGORY MAPS TO A KNOWN DEFECT OR DOES NOT, AND THAT IS THE POINT. Three of them correspond
to bugs already recorded in this project (ownership_criterion_holes, covalent_distance_mislabelled,
covalent_adduct_extraction_bug). If the blind labellers' complaints line up with those, the round is
independent confirmation and the fixes are already scoped. If a large category maps to nothing
known, that is the new finding and it needs its own entry.

OUTPUT: results/paper_evaluation/cohort_judgement_errors.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
KEY = os.path.join(HERE, 'cohort_judgement_KEY_DO_NOT_SHIP.json')
TASK = os.path.expanduser('~/Downloads/covalentformer_labelling_task/cohort_judgement')
PRIOR = os.path.expanduser('~/Downloads/covalentformer_labelling_task')
OUT = os.path.join(ROOT, 'results', 'paper_evaluation', 'cohort_judgement_errors.json')

UNIPROT = {'P43403': 'ZAP70', 'P52333': 'JAK3', 'Q06187': 'BTK',
           'P28074': 'PSMB5', 'P43235': 'CathepsinK'}

# Ordered: the first match becomes the PRIMARY category. Ordering is by how actionable the fault
# is, not by frequency -- a warhead error invalidates the candidate outright, while an over-claimed
# contact is a wording fix, so warhead wins when a note raises both.
CATEGORIES = [
    ('warhead_or_electrophile', re.compile(
        r'electrophil|warhead|acrylamid|cyanoacryl|covalent bond|michael|retain\w* the covalent'
        r'|destroy\w*.{0,30}(motif|warhead)|no free electrophile', re.I)),
    ('ownership_wrong_group', re.compile(
        r'ownership|atom.name|belongs to|cannot be (assigned|prove)|not an? \w+ carbon'
        r'|unresolved.{0,20}ownership|cites \[|the edit touches', re.I)),
    ('hbond_without_angle', re.compile(
        r'no angle|without an angle|angle is (not|unknown)|typed as.{0,30}polar'
        r'|hydrogen bond.{0,40}(no|unknown).{0,10}(angle|geometry)|geometr\w+ (is )?unknown', re.I)),
    # THE DOMINANT FAULT, and it is not a prose fault. The sentence template states ONE
    # single-point edit; the molecule actually carries several simultaneous changes. A first pass
    # with only the narrow `edit_misdescribed` pattern below left 43% of notes uncategorised, and
    # every uncategorised example was this: "also replaces", "two-site redesign", "obscures this
    # second change", "extensively rearranges", "removes X, introduces Y, inverts Z". That makes it
    # a GENERATION failure (the candidate is not a matched molecular pair at all), not a wording
    # one, so it is scored separately and ranked above the wording categories.
    ('multi_site_edit_claimed_single', re.compile(
        r'also (replaces|changes|removes|introduces|adds)|two.site|second (change|edit)'
        r'|obscur\w+|extensively|rearrang|in addition|combines|additional \w+ (unit|group)'
        r'|rewir\w+|while (also|simultaneously)|more than one|multiple (changes|edits|sites)'
        r'|not (merely|only) |as it \w+|both .{0,30}(arms|become)|changes its ring relationship',
        re.I)),
    ('edit_misdescribed', re.compile(
        r'not (a |an )?\w+ (replacement|truncation|homologation)|actually replaces|omits that'
        r'|misdescrib|contradicts|visibly contradicts|rdkit shows|is replaced by'
        r'|now carries|cannot rescue|unspecified stereochem|inverts the', re.I)),
    # Distinct from over-claiming: the cited residue/row is not in the packet AT ALL, so the
    # sentence invented a contact rather than over-reading a real one. Worth its own row because
    # the fix is different -- over-claiming is a wording constraint, fabrication is a grounding
    # failure in generation.
    ('residue_absent_from_table', re.compile(
        r'absent from (this|the) table|no row for|not in (this|the) table|does not appear'
        r'|cannot be found|is not listed|no such (row|contact|residue)|not present in the (table'
        r'|packet)', re.I)),
    ('contact_table_overclaim', re.compile(
        r'table (supports|supplies|shows|alone|does not)|the row has|row is|no row'
        r'|not supported by the (table|packet)|from this packet|cannot be prove\w* from the table',
        re.I)),
    ('speculative_pose', re.compile(
        r'no observed pose|not demonstrated|aim, not|speculat|would need|unverified pose'
        r'|redistribution is an aim', re.I)),
]
AXES = ('interesting_analogue', 'explanation_is_sound', 'intent_is_clear', 'would_make_it')


def load_labels(task):
    d = os.path.join(task, 'score_out')
    out = collections.defaultdict(dict)
    for fn in sorted(os.listdir(d)):
        if fn.startswith('TEMPLATE_') or not fn.endswith('.json'):
            continue
        try:
            b = json.load(open(os.path.join(d, fn)))
        except json.JSONDecodeError:
            continue
        rev = str(b.get('reviewer') or '?').strip()
        for i, r in (b.get('candidates') or {}).items():
            if isinstance(r, dict) and not any(r.get(ax) is None for ax in AXES):
                out[rev][i] = r
    return out


def prior_round_rates(base):
    """Closest prior axes, recomputed rather than quoted, with evidence they were really answered."""
    import glob
    rows = {}
    for d in ('covalent_programmes', 'covalent_programmes_full', 'covalent_programmes_1500',
              'mol1_candidate_pick', 'mol1_round2'):
        acc, why = collections.defaultdict(list), 0
        n = 0
        for f in glob.glob(os.path.join(base, d, 'score_out', '*rev*.json')):
            try:
                b = json.load(open(f))
            except Exception:
                continue
            for _, r in (b.get('candidates') or {}).items():
                if not isinstance(r, dict):
                    continue
                n += 1
                if (r.get('one_line_why') or '').strip():
                    why += 1
                for k, v in r.items():
                    if isinstance(v, bool):
                        acc[k].append(v)
        if not n:
            continue
        rows[d] = {'n_labels': n, 'n_with_free_text': why,
                   'rates': {k: sum(v) / len(v) for k, v in acc.items()}}
    return rows


def classify(note):
    hits = [nm for nm, rx in CATEGORIES if rx.search(note or '')]
    return hits, (hits[0] if hits else 'uncategorised')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default=TASK)
    ap.add_argument('--prior', default=PRIOR)
    ap.add_argument('--key', default=KEY)
    ap.add_argument('--dump', type=int, default=6,
                    help='print this many uncategorised notes so the taxonomy can be checked')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    items = dict(json.load(open(a.key))['items'])
    labels = load_labels(a.task)
    revs = sorted(labels)

    # ---- the regression question, answered with numbers rather than from memory
    prior = prior_round_rates(a.prior)
    print('prior rounds -- closest axes, recomputed (free_text filled = reviewers really worked it)')
    for d, r in prior.items():
        rr = r['rates']
        near = {k: rr[k] for k in ('reasoning_helpful', 'claim_matches_molecule',
                                   'would_make_it', 'ownership_correct') if k in rr}
        print('  %-26s n=%4d free_text=%4d  %s'
              % (d, r['n_labels'], r['n_with_free_text'],
                 '  '.join('%s %.4f' % (k, v) for k, v in near.items())))
    print('  %-26s n=%4d free_text=%4d  explanation_is_sound %.4f  would_make_it %.4f'
          % ('cohort_judgement (this)', sum(len(labels[r]) for r in revs),
             sum(1 for r in revs for i in labels[r] if (labels[r][i].get('note') or '').strip()),
             sum(labels[r][i]['explanation_is_sound'] for r in revs for i in labels[r])
             / sum(len(labels[r]) for r in revs),
             sum(labels[r][i]['would_make_it'] for r in revs for i in labels[r])
             / sum(len(labels[r]) for r in revs)))
    print('  -> explanation/reasoning quality went UP, not down; the axes differ in DEFINITION '
          '("helpful" vs "sound"), so read this as a direction, not a delta.')

    # ---- taxonomy over unsound notes
    multi = collections.Counter()
    primary = collections.Counter()
    per_target = collections.defaultdict(collections.Counter)
    wm_by_cat = collections.defaultdict(list)
    uncat = []
    n_unsound = 0
    for rev in revs:
        for i, rec in labels[rev].items():
            if rec['explanation_is_sound']:
                continue
            n_unsound += 1
            note = rec.get('note') or ''
            hits, prim = classify(note)
            for h in hits:
                multi[h] += 1
            primary[prim] += 1
            tgt = UNIPROT.get(items.get(i, {}).get('target'), '?')
            per_target[tgt][prim] += 1
            wm_by_cat[prim].append(bool(rec['would_make_it']))
            if prim == 'uncategorised' and len(uncat) < a.dump:
                uncat.append((i, note))

    print('\n%d unsound labels. PRIMARY category (one per note, priority-ordered):' % n_unsound)
    print('%-26s %6s %7s %10s' % ('category', 'n', 'share', 'would_make'))
    for nm, c in primary.most_common():
        wm = wm_by_cat[nm]
        print('%-26s %6d %7.3f %10.3f'
              % (nm, c, c / n_unsound, sum(wm) / len(wm) if wm else float('nan')))
    print('\nMULTI-LABEL counts (a note can raise several faults; totals exceed %d):' % n_unsound)
    for nm, c in multi.most_common():
        print('  %-26s %5d  %.3f of unsound notes' % (nm, c, c / n_unsound))

    print('\nprimary category by target (share of that target\'s unsound notes)')
    cats = [nm for nm, _ in primary.most_common()]
    print('%-13s %6s' % ('target', 'n') + ''.join('%14s' % c[:13] for c in cats))
    for tgt in sorted(per_target, key=lambda t: -sum(per_target[t].values())):
        tot = sum(per_target[tgt].values())
        print('%-13s %6d' % (tgt, tot)
              + ''.join('%14.3f' % (per_target[tgt][c] / tot) for c in cats))

    if uncat:
        print('\nuncategorised notes (check what the taxonomy is missing):')
        for i, n in uncat:
            print('  [%s] %s' % (i, n[:240]))

    payload = {'n_unsound_labels': n_unsound,
               'primary': dict(primary), 'multi_label': dict(multi),
               'would_make_by_category': {k: sum(v) / len(v) for k, v in wm_by_cat.items() if v},
               'per_target_primary': {t: dict(c) for t, c in per_target.items()},
               'prior_rounds': prior,
               'uncategorised_examples': [{'item': i, 'note': n} for i, n in uncat]}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(payload, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % os.path.relpath(a.out, ROOT))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
