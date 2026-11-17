#!/usr/bin/env python3
"""Build one blind chemist round over several cohorts at once: mol1, BTK, the programmes.

    python build_cohort_judgement_task.py \
        --cohort zap70_mol1 mol1_survivors.json \
        --cohort btk        btk_survivors.json \
        --cohort programmes prog_survivors.json \
        --budget 240 --batch 20

WHAT THIS ROUND ASKS. Round 2 pre-filtered on sentence rules and told reviewers not to re-check
caveat wording or contact ownership. validate_funnel.py then measured that filter against round 1's
three-chemist majority and found recall 0.114 -- it discarded 39 of the 44 molecules chemists would
have made. So selection here is MOLECULE gates only, and caveat_respected / ownership_correct go
back to being chemist axes, which is where their signal was: among molecule-gate survivors, approval
is 0.385 with a clean sentence and 0.390 with flags, so the wording rules say nothing about whether
the molecule is worth making.

SAMPLING IS DELIBERATELY NOT BY REWARD. Ranking the pool by verifier total would reintroduce exactly
the bias just removed -- the reward is dominated by the same attribution and caveat components -- and
would also concentrate the round on whichever input molecule happens to generate fluent sentences.
So the quota is spread round-robin over (cohort, input molecule, decode), and within a cell the order
is a fixed hash of the candidate rather than its score. Greedy answers are force-included: there is
one per prompt, they are what a single-shot user would see, and v4 showed sampled and argmax quality
are not interchangeable.

NO ANSWER KEY IS SHIPPED. The key -- cohort, input, decode, arm, the sentence flags our own rules
raised -- is written outside the task tree, and the tree is scanned for every key field before it is
declared ready. A reviewer who can see the cohort can infer the question.

THE WARHEAD CAVEAT IS PER COHORT, NOT GLOBAL. Most BTK and programme inputs were extracted in their
bound form and carry no free electrophile (covalent_adduct_extraction_bug), so for those the brief
must NOT claim the input is a covalent inhibitor. `--covalent-framing auto` prints the covalent
warning only for inputs that actually have a warhead, and prints an explicit "this input carries no
free electrophile" line for the ones that do not, rather than letting a reviewer assume.
"""
import argparse
import collections
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

AXES = ['interesting_analogue', 'explanation_is_sound', 'intent_is_clear', 'would_make_it']

START = """\
COVALENTFORMER -- ANALOGUE AND REASONING REVIEW
===============================================

%(nb)d batches, %(n)d candidates in all. Each candidate is one proposed single-step analogue of a
known ligand, plus the one sentence the model wrote to justify it.

Every candidate has already passed these checks, so do not spend time on them:
  * the SMILES parses, and is not simply the input again;
  * the change is a single step (at most %(step)d heavy atoms different);
  * where the input carries a free electrophile, the proposal still carries it;
  * molecular weight is between 120 and 900.

Nothing about the SENTENCE has been filtered. Earlier rounds pre-screened the wording and we
measured that it threw away most of the molecules chemists wanted to make, so the wording is now
yours to judge.

Each candidate names a file under contacts/. That is the contact table the model was given for
that input molecule -- the only geometry it could see. A distance in a sentence is checkable
against it, and a residue that is not in it was invented. Several candidates share a table.
Where a table says a pose is predicted rather than measured, treat its numbers as approximate.

Score every candidate on four axes, true or false, plus an optional note:

  interesting_analogue    is this a change a medicinal chemist would find worth considering on
                          this series -- not merely legal, but worth a thought
  explanation_is_sound    does the sentence describe THIS molecule's change correctly, and does it
                          avoid asserting things the contact table does not support
  intent_is_clear         can you tell what the proposal is TRYING to achieve -- a stated aim, not
                          just a description of what changed
  would_make_it           would you put this on a chemist's bench

  note                    optional free text; most useful when you mark something false, and most
                          useful of all when a molecule is interesting for a reason the sentence
                          does not mention

The four are independent. A sound explanation of a boring molecule is sound; an interesting
molecule with a garbled rationale is still interesting. Please do not let one axis pull the others.

Order is shuffled and cohorts are interleaved. The same molecule may appear twice with different
reasoning; that is deliberate, and which rationale is honest is part of what we want to know.
Where a candidate's header says the input carries no free electrophile, judge it as an ordinary
analogue -- do not penalise it for not being covalent.

score_out/ already holds one template per batch with every item id in it. Copy the template, add
your reviewer letter, and fill it in: score_out/batch_NN_rev<YOUR LETTER>.json

  {"reviewer": "<your letter>",
   "candidates": {"item_101": {%(axes)s, "note": ""}, ...}}
"""

BATCH = """\
================================================================================
batch %(b)02d of %(nb)d -- %(n)d candidates
================================================================================

%(cases)s
"""

VERIFY = '''#!/usr/bin/env python3
"""Check returned reviewer files. Run from anywhere: python tools/verify_output.py [rev letters]

Reports, per batch and reviewer: the file is missing, does not parse, does not cover exactly the
items in its batch, or holds a non-boolean on a scored axis. A mistyped item id is the failure that
matters most -- it silently files a judgement against another candidate -- so coverage is compared
against batch_manifest.json rather than counted.
"""
import json, os, sys

AXES = %(axes)s
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
revs = (sys.argv[1] if len(sys.argv) > 1 else 'ABC')
man = json.load(open(os.path.join(HERE, 'batch_manifest.json')))
bad = n = 0
for batch, ids in sorted(man.items()):
    nn = batch.split('_')[1].split('.')[0]
    for rev in revs:
        p = os.path.join(HERE, 'score_out', 'batch_%%s_rev%%s.json' %% (nn, rev))
        rel = os.path.relpath(p, HERE)
        if not os.path.exists(p):
            continue                      # not yet returned is not an error
        n += 1
        try:
            d = json.load(open(p))
        except Exception as e:
            print('UNPARSEABLE %%s: %%s' %% (rel, e)); bad += 1; continue
        got, want = set(d.get('candidates') or {}), set(ids)
        if got != want:
            print('COVERAGE    %%s: missing %%s, unexpected %%s'
                  %% (rel, sorted(want - got) or '-', sorted(got - want) or '-')); bad += 1
        for k, v in sorted((d.get('candidates') or {}).items()):
            for f in AXES:
                if not isinstance(v.get(f), bool):
                    print('TYPE        %%s %%s.%%s=%%r' %% (rel, k, f, v.get(f))); bad += 1
print('checked %%d returned file(s); %%d problem(s)' %% (n, bad))
raise SystemExit(1 if bad else 0)
'''

CASE = """\
  %(id)s
    target:    %(target)s%(site)s
    input:     %(inp)s
    contacts:  %(table)s
%(warn)s    molecule:  %(smiles)s
    reasoning: %(sentence)s
"""


def stable_order(c):
    """A fixed, score-free order. Reproducible across runs and independent of the reward."""
    return hashlib.sha1(('%s|%s' % (c['smiles'], c['sentence'])).encode()).hexdigest()


def quota(cands, budget):
    """Spread the budget round-robin over cohorts FIRST, then over (input, decode) within each.

    Two levels, not one. A single round-robin over (cohort, input, decode) cells looks fair and is
    not: BTK has 17 input molecules and mol1 has 1, so BTK owns 34 of 36 cells and took 151 of a
    160-page round in the first version of this function. The cohorts are the comparison, so they
    split the budget evenly (a cohort with too few survivors gives its remainder back to the
    others), and the per-input spread happens inside a cohort's own share.

    Greedy candidates come first within a cell: there is exactly one per prompt, it is what a
    single-shot user sees, and v4 showed sampled and argmax quality are not interchangeable.
    """
    by_cohort = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in cands:
        cell = (c.get('input_code') or c.get('pair') or '?', c['decode'])
        by_cohort[c['cohort']][cell].append(c)
    for co in by_cohort:
        for cell in by_cohort[co]:
            by_cohort[co][cell].sort(key=lambda c: (c['decode'] != 'greedy', stable_order(c)))

    def take(co, n):
        cells = sorted(by_cohort[co])
        out, i = [], 0
        while len(out) < n and any(by_cohort[co][k] for k in cells):
            k = cells[i % len(cells)]
            if by_cohort[co][k]:
                out.append(by_cohort[co][k].pop(0))
            i += 1
        return out

    names = sorted(by_cohort)
    share = {co: budget // len(names) for co in names}
    picked = {co: take(co, share[co]) for co in names}
    # whatever a short cohort could not fill is redistributed, so the round still hits its budget
    left = budget - sum(len(v) for v in picked.values())
    for co in sorted(names, key=lambda c: -sum(len(v) for v in by_cohort[c].values())):
        if left <= 0:
            break
        more = take(co, left)
        picked[co] += more
        left -= len(more)
    return [c for co in names for c in picked[co]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', nargs=2, action='append', metavar=('NAME', 'JSON'), required=True,
                    help='cohort name and a funnel_molecule_gates.py / funnel_mol1.py output')
    ap.add_argument('--budget', type=int, default=240, help='total candidates in the round')
    ap.add_argument('--covalent-only', action='store_true',
                    help='keep only inputs that are actually covalent -- a free electrophile, or '
                         'a contact table that asserts the bond (the bound/adduct form). Drops the '
                         'reversible fragment series, which is most of BTK.')
    ap.add_argument('--batch', type=int, default=20)
    ap.add_argument('--out', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/cohort_judgement'))
    ap.add_argument('--key', default=os.path.join(HERE, 'cohort_judgement_KEY_DO_NOT_SHIP.json'))
    a = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location('rw', os.path.join(HERE, 'reward_verifiers.py'))
    rw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rw)

    pool, tables = [], {}
    for name, path in a.cohort:
        d = json.load(open(os.path.expanduser(path)))
        for pi in d.get('per_input') or []:
            if pi.get('contact_table'):
                # one file per input molecule, not per candidate: the table is ~1.5 KB and 20
                # candidates in a batch may share three inputs between them
                slug = re.sub(r'[^A-Za-z0-9_.-]', '_', '%s_%s' % (
                    pi.get('programme') or pi.get('target') or name,
                    pi.get('input_code') or pi.get('pair') or 'input'))
                tables.setdefault(slug, pi['contact_table'])
                pi['_slug'] = slug
        by_code = {(pi.get('input_code') or pi.get('pair')): pi
                   for pi in (d.get('per_input') or [])}
        for c in d['kept']:
            pi0 = by_code.get(c.get('input_code') or c.get('pair')) or {}
            if a.covalent_only and not (pi0.get('input_warheads')
                                        or pi0.get('covalent_in_table')):
                continue
            c = dict(c)
            c['cohort'] = name
            c.setdefault('target', d.get('label') or name)
            pi = by_code.get(c.get('input_code') or c.get('pair')) or {}
            c['_table'] = pi.get('_slug')
            c['_covalent_in_table'] = bool(pi.get('covalent_in_table'))
            pool.append(c)
        print('  %-12s %4d survivors from %s%s'
              % (name, len(d['kept']), os.path.basename(path),
                 '' if not a.covalent_only else
                 '  -> %d on covalent inputs' % sum(1 for c in pool if c['cohort'] == name)))
    missing = [c for c in pool if not c.get('_table')]
    assert not missing, ('%d candidates have no contact table, so their cited distances could not '
                         'be checked by a reviewer (first: %s)'
                         % (len(missing), missing[0].get('input_code')))

    pick = quota(pool, a.budget)
    pick.sort(key=stable_order)                 # interleaves cohorts; no cohort runs together
    print('\nselected %d of %d' % (len(pick), len(pool)))
    for k, n in sorted(collections.Counter(c['cohort'] for c in pick).items()):
        g = sum(1 for c in pick if c['cohort'] == k and c['decode'] == 'greedy')
        print('  %-12s %3d  (%d greedy)' % (k, n, g))

    task = os.path.expanduser(a.out)
    os.makedirs(os.path.join(task, 'batches'), exist_ok=True)
    os.makedirs(os.path.join(task, 'score_out'), exist_ok=True)
    os.makedirs(os.path.join(task, 'contacts'), exist_ok=True)
    used = {c['_table'] for c in pick}
    for slug in sorted(used):
        open(os.path.join(task, 'contacts', '%s.txt' % slug), 'w').write(
            'CONTACT TABLE AS GIVEN TO THE MODEL -- %s\n'
            'one row per ligand heavy atom: the nearest protein atom it faces, the distance, the\n'
            'angle where one is defined, and how the contact was typed.\n\n%s\n'
            % (slug, tables[slug]))

    key = {}
    batches = [pick[i:i + a.batch] for i in range(0, len(pick), a.batch)]
    for bi, b in enumerate(batches, 1):
        cases = []
        for ci, c in enumerate(b, 1):
            iid = 'item_%03d' % (bi * 100 + ci)
            wh = c.get('input_warheads') or []
            if wh:
                warn = ('    warhead:   %s -- a proposal that removes or deactivates it fails\n'
                        % ', '.join(wh))
            elif c.get('_covalent_in_table'):
                # The bound form. Saying only "no free electrophile" above a table that asserts a
                # covalent bond reads as a contradiction -- an earlier cut of this task did exactly
                # that on a BTK input whose table carries a 1.87 A bond to CYS481.
                warn = ('    NOTE:      the input is the BOUND form -- its table asserts the\n'
                        '               covalent bond, but the SMILES shown has no free\n'
                        '               electrophile left, so there is nothing to preserve.\n'
                        '               Judge the analogue on its merits.\n')
            else:
                warn = ('    NOTE:      this input carries no electrophile and its table asserts\n'
                        '               no covalent bond -- judge it as an ordinary analogue\n')
            cases.append(CASE % {
                'id': iid, 'target': c.get('target') or '?',
                'site': ('   site %s' % c['site']) if c.get('site') else '',
                'inp': c.get('input_smiles') or '?', 'warn': warn,
                'table': 'contacts/%s.txt' % c['_table'],
                'smiles': c['smiles'], 'sentence': c['sentence']})
            key[iid] = {k: c.get(k) for k in
                        ('cohort', 'programme', 'target', 'pair', 'input_code', 'decode',
                         'smiles', 'sentence', 'reward', 'sentence_flags', 'input_warheads')}
        open(os.path.join(task, 'batches', 'batch_%02d.txt' % bi), 'w').write(
            BATCH % {'b': bi, 'nb': len(batches), 'n': len(b), 'cases': '\n'.join(cases)})
        # A template per batch, pre-filled with the item ids. Round 1 came back with hand-typed
        # ids, and a mistyped id is a judgement that silently belongs to another candidate.
        ids = ['item_%03d' % (bi * 100 + ci) for ci in range(1, len(b) + 1)]
        json.dump({'reviewer': '', 'batch': bi,
                   'candidates': {i: dict([(x, None) for x in AXES] + [('note', '')])
                                  for i in ids}},
                  open(os.path.join(task, 'score_out', 'TEMPLATE_batch_%02d.json' % bi), 'w'),
                  indent=1)

    # The manifest lists item IDS ONLY -- never a verdict, a cohort or a flag -- so it can live in
    # the handed-out tree. tools/verify_output.py reads it to check a returned file covers exactly
    # its batch; round 2 shipped the same pair, and it is what caught malformed returns.
    manifest = {'batch_%02d.txt' % bi: ['item_%03d' % (bi * 100 + ci)
                                        for ci in range(1, len(b) + 1)]
                for bi, b in enumerate(batches, 1)}
    json.dump(manifest, open(os.path.join(task, 'batch_manifest.json'), 'w'), indent=1)
    os.makedirs(os.path.join(task, 'tools'), exist_ok=True)
    open(os.path.join(task, 'tools', 'verify_output.py'), 'w').write(VERIFY % {
        'axes': repr(AXES)})

    open(os.path.join(task, 'START_HERE.md'), 'w').write(START % {
        'nb': len(batches), 'n': len(pick), 'step': rw.SINGLE_STEP_MAX,
        'axes': ', '.join('"%s": true' % x for x in AXES)})
    json.dump({'axes': AXES, 'budget': a.budget, 'items': key}, open(a.key, 'w'), indent=1)

    # LEAK GUARD. The cohort name, the decode mode and our own sentence flags are the answer to
    # what this round measures, so none of them may appear anywhere in the handed-out tree. Word
    # boundaries, and a 4-character floor, because an earlier version of this guard matched 'arm'
    # inside 'warhead'.
    banned = {str(c['cohort']) for c in pick} | {'greedy', 'sampled', 'reward', 'verifier',
                                                 'funnel', 'g3g4', 'int_ext'}
    banned = {b.lower() for b in banned if len(b) >= 4}
    hits = []
    for root, _, files in os.walk(task):
        for fn in files:
            p = os.path.join(root, fn)
            low = open(p, errors='ignore').read().lower()
            hits += ['%s: %s' % (os.path.relpath(p, task), b) for b in banned
                     if re.search(r'(?<![a-z0-9])%s(?![a-z0-9])' % re.escape(b), low)]
    assert not hits, 'the task tree leaks the key: %s' % sorted(set(hits))

    print('\ntask  %s   (%d batches)' % (task, len(batches)))
    print('key   %s   -- NOT in the task tree, verified' % os.path.relpath(a.key, HERE))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
