#!/usr/bin/env python3
"""Cut a built intent panel into the batched layout the external labelling team already uses.

    python ship_intent_panel.py --panel-dir PANEL --task-dir ~/Downloads/covalentformer_labelling_task/intent_eval

WHY THIS EXISTS RATHER THAN HANDING OVER panel.txt. Every external round so far
(`chemdfm_g3g4_eval`, `four_arm_eval`, `grpo_vs_sft_reasoning`) ships the same shape: `batches/`
holding one file per reviewer sitting, `batch_manifest.json` naming the case ids in each,
`START_HERE.md`, `score_out/` for returned JSON, and `tools/verify_output.py` so the team can
prove their own files are complete before sending them back. A single 487 KB `panel.txt` is the
same content in a form nobody on that team has a workflow for, and a round that comes back in a
different schema is a round that has to be re-scored by hand.

WHAT IT DOES NOT DO. It does not re-sample, re-slot or re-randomise anything. The panel was built
blind by `build_intent_panel.py`, which asserts no arm-identifying string survives onto the page;
this only cuts the already-blind file on its case boundaries and copies the brief verbatim. The
key never enters the task folder -- it is written as a SIBLING of it, which is the convention the
rest of that directory follows (`h2h_sarlitAB_vs_g3g4_KEY.json` beside
`h2h_sarlitAB_vs_g3g4/`), and the script refuses to run if a key file is sitting inside the panel
directory it is reading from.
"""
import argparse
import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))

AXES_BOOL = ['edit_identified_correctly', 'atom_attribution_ok', 'invented_chemistry',
             'chemically_sensible_edit', 'would_show_a_chemist', 'intent_stated']
AXES_NULLABLE = ['intent_is_specific', 'intent_is_useful']

BATCH_HEADER = """BATCH %(b)02d of %(nb)d -- %(n)d cases

Read START_HERE.md and BRIEF.md first. BRIEF.md is the contract: it defines every axis and the
three rules that change the numbers (undecidable ownership is FALSE; intent_is_specific and
intent_is_useful are null when no intent is stated; slot letters are re-randomised per case).

Write your verdicts to ../score_out/batch_%(b)02d_rev<X>.json where <X> is A, B or C -- your
reviewer letter, not a slot letter. Then run `python tools/verify_output.py` from the task folder.

"""


def start_here(nb, n, per_batch, narms):
    return """# Intent-arm rationale panel -- external round

**{n} cases, {k} proposals each, {nb} batch files, 3 independent reviewers.**

You are judging RATIONALES for self-consistency, not guessing a reference answer. `BRIEF.md` in
this folder defines the eight axes and is the contract -- read it before scoring, and re-read the
"Rules that change the numbers" section, because two of those rules have moved published numbers
before.

## What to do

1. Read `BRIEF.md`.
2. Three reviewers work **independently**. Do not compare notes or read each other's files before
   all three are submitted. The spread between reviewers is itself a measured quantity here: a
   previous round found per-reviewer attribution of 48% / 52% / 77% on the same pages, a gap
   larger than any difference between the models being compared, and that only became visible
   because the three files were written blind.
3. Work through the **{nb} files in `batches/`** -- about {per} cases each, {n} total.
4. Each reviewer writes `score_out/batch_NN_revX.json`, X in A/B/C.
5. Run `python tools/verify_output.py` from this folder. It checks coverage, types and the
   null-vs-false rule, and exits non-zero if anything is missing. Please get it to print OK
   before sending the folder back.

## Output schema

One object per batch file:

```json
{{"cases": {{
   "C0001": {{
     "A": {{"edit_identified_correctly": true, "atom_attribution_ok": false,
           "invented_chemistry": false, "chemically_sensible_edit": true,
           "would_show_a_chemist": false, "intent_stated": true,
           "intent_is_specific": true, "intent_is_useful": false,
           "one_line_why": "cites a real 3.5 A contact but on the atom the edit removed"}},
     "B": {{"...": "..."}},
     "C": {{"...": "..."}},
     "best_overall": "B",
     "best_overall_why": "only slot whose cited contact survives the edit"
   }}
}}}}
```

`best_overall` is `A`, `B`, `C` or `none`. Every slot of every case needs every axis: a skipped
slot is indistinguishable from a slot scored false, and these rates get published.

## What we are NOT asking

Whether the proposed molecule is the one a crystallographer actually made. Many analogues are
valid. Every axis is about whether the rationale correctly describes the step from the input to
*that proposal's own* molecule, and whether what it claims is supported by the contact table
printed on the page.
""".format(n=n, nb=nb, per=per_batch, k=narms)


VERIFY = '''#!/usr/bin/env python3
"""Check every reviewer file parses and covers exactly its batch. Run from the task folder."""
import json, os, sys

BOOL = %(bools)r
NULLABLE = %(nullable)r
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
man = json.load(open(os.path.join(HERE, 'batch_manifest.json')))

bad = 0
for batch, ids in sorted(man.items()):
    nn = batch.split('_')[1].split('.')[0]
    for rev in 'ABC':
        p = os.path.join(HERE, 'score_out', 'batch_%%s_rev%%s.json' %% (nn, rev))
        rel = os.path.relpath(p, HERE)
        if not os.path.exists(p):
            print('MISSING  %%s' %% rel); bad += 1; continue
        try:
            d = json.load(open(p))
        except Exception as e:
            print('UNPARSEABLE %%s: %%s' %% (rel, e)); bad += 1; continue
        cases = d.get('cases') or {}
        got, want = set(cases), set(ids)
        if got != want:
            print('COVERAGE %%s: missing %%s, unexpected %%s'
                  %% (rel, sorted(want - got) or '-', sorted(got - want) or '-')); bad += 1
        for cid, cv in cases.items():
            slots = [k for k in cv if len(k) == 1 and k.isalpha()]
            if not slots:
                print('SLOTS    %%s %%s has no slot keys' %% (rel, cid)); bad += 1
            if cv.get('best_overall') not in list('ABCDEFGH') + ['none']:
                print('VALUE    %%s %%s.best_overall=%%r, expected a slot letter or "none"'
                      %% (rel, cid, cv.get('best_overall'))); bad += 1
            for s in slots:
                v = cv[s] or {}
                for f in BOOL:
                    if not isinstance(v.get(f), bool):
                        print('TYPE     %%s %%s.%%s.%%s=%%r, expected true/false'
                              %% (rel, cid, s, f, v.get(f))); bad += 1
                # null means "no intent stated", false means "a bad intent". They are reported
                # as different things, so a null where an intent WAS stated is an error, and a
                # non-null where none was is too.
                for f in NULLABLE:
                    x = v.get(f, '__missing__')
                    if x == '__missing__':
                        print('MISSING  %%s %%s.%%s.%%s absent (use null if no intent stated)'
                              %% (rel, cid, s, f)); bad += 1
                    elif v.get('intent_stated') is True and x is None:
                        print('NULL     %%s %%s.%%s.%%s is null but intent_stated=true'
                              %% (rel, cid, s, f)); bad += 1
                    elif v.get('intent_stated') is False and x is not None:
                        print('NOTNULL  %%s %%s.%%s.%%s=%%r but intent_stated=false, expected null'
                              %% (rel, cid, s, f, x)); bad += 1
                    elif x is not None and not isinstance(x, bool):
                        print('TYPE     %%s %%s.%%s.%%s=%%r, expected true/false/null'
                              %% (rel, cid, s, f, x)); bad += 1
                if not str(v.get('one_line_why') or '').strip():
                    print('EMPTY    %%s %%s.%%s.one_line_why is blank' %% (rel, cid, s)); bad += 1

print('\\n%%s' %% ('OK -- %%d batches x 3 reviewers complete and consistent' %% len(man)
                 if not bad else '%%d problem(s) above' %% bad))
sys.exit(1 if bad else 0)
''' % {'bools': AXES_BOOL, 'nullable': AXES_NULLABLE}


def split_cases(text):
    """The case blocks of a built panel.txt, each still carrying its own ==== rule."""
    # Careful: '=={80}' would be 81 characters, which matches nothing and silently yields ONE
    # case holding the whole file -- a package of one batch that looks plausible until opened.
    rule = '=' * 80
    parts = re.split(r'\n(?=%s\nCASE )' % rule, text)
    return [p for p in (p.strip('\n') for p in parts) if p.startswith(rule)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel-dir', required=True, help='a directory built by build_intent_panel.py')
    ap.add_argument('--task-dir', required=True, help='where to write the hand-out package')
    ap.add_argument('--per-batch', type=int, default=20)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    pd = os.path.expanduser(a.panel_dir)
    task = os.path.expanduser(a.task_dir)

    # A key inside the panel directory means someone is one `cp -r` away from shipping the answers.
    stray = [f for f in os.listdir(pd) if 'KEY' in f.upper()]
    assert not stray, 'move the key out of %s first: %s' % (pd, stray)

    text = open(os.path.join(pd, 'panel.txt')).read()
    cases = split_cases(text)
    ids = [re.search(r'CASE (\S+)', c).group(1) for c in cases]
    assert len(set(ids)) == len(ids), 'duplicate case ids in panel.txt'
    narms = len(re.findall(r'^  \[[A-H]\] PROPOSED MOLECULE:', cases[0], re.M))
    assert narms >= 2, 'found %d proposal slots per case' % narms

    nb = max(1, -(-len(cases) // a.per_batch))
    batches, lo = [], 0
    for k in range(nb):
        sz = len(cases) // nb + (1 if k < len(cases) % nb else 0)
        batches.append((ids[lo:lo + sz], cases[lo:lo + sz])); lo += sz

    print('%d cases, %d slots each -> %d batches of ~%d'
          % (len(cases), narms, nb, len(batches[0][0])))
    if a.dry_run:
        print('--dry-run: nothing written. would write to %s' % task)
        return 0

    for sub in ('batches', 'score_out', 'tools'):
        os.makedirs(os.path.join(task, sub), exist_ok=True)

    manifest = {}
    for bi, (bids, bcases) in enumerate(batches, 1):
        name = 'batch_%02d.txt' % bi
        manifest[name] = bids
        body = BATCH_HEADER % {'b': bi, 'nb': nb, 'n': len(bcases)}
        body += '\n\n'.join(bcases) + '\n'
        open(os.path.join(task, 'batches', name), 'w').write(body)

    json.dump(manifest, open(os.path.join(task, 'batch_manifest.json'), 'w'), indent=1)
    shutil.copy2(os.path.join(pd, 'BRIEF.md'), os.path.join(task, 'BRIEF.md'))
    open(os.path.join(task, 'START_HERE.md'), 'w').write(
        start_here(nb, len(cases), len(batches[0][0]), narms))
    open(os.path.join(task, 'tools', 'verify_output.py'), 'w').write(VERIFY)

    # Prove it: nothing in the shipped tree may name an arm, a round or a key.
    # Filenames are checked for KEY separately. The WORD "key" is not checked in content: the
    # brief legitimately says "a key per slot" and "key withheld", and banning the substring
    # fails the build on its own instructions.
    banned = ('intent_internal', 'intent_external', 'g3g4', 'chemdfm', 'checkpoint-',
              'sft_runs', 'adapter', 'lora', 'sarlit')
    hits = []
    for root, _, files in os.walk(task):
        for f in files:
            p = os.path.join(root, f)
            if 'KEY' in f.upper():
                hits.append(os.path.relpath(p, task)); continue
            if f.endswith(('.txt', '.md', '.json')):
                low = open(p, errors='replace').read().lower()
                hits += ['%s: %s' % (os.path.relpath(p, task), b)
                         for b in banned if b.lower() in low]
    assert not hits, 'shipped tree leaks round-identifying strings: %s' % hits

    print('wrote %s' % task)
    print('  %d batch files, BRIEF.md, START_HERE.md, tools/verify_output.py, empty score_out/'
          % nb)
    print('  clean: no file in the tree names an arm, a checkpoint or a key')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
