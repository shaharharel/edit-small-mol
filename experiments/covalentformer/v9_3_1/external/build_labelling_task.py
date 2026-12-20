#!/usr/bin/env python3
"""Build the standalone external labelling task for the v9.3.1 confirmation run.

WHAT THIS PRODUCES. One delivery folder per extractor, each completely self-contained: an extractor
with no access to this repository, to any previous conversation, to our documentation or to us must
be able to read it, do the work and return a submission that passes the checker.

THE THREE THINGS IT MUST NOT DO, each of which has already gone wrong once in this project:

1. **It must not tell an extractor which arm a paper is in.** The cohort is 25 previously-affected
   papers and 25 fresh ones, and the comparison is worthless if an extractor can sort their own
   assignment. Packets are therefore built by ONE run of ONE builder (see the build plan), and this
   script asserts that no delivered file names a cohort, a fault class or another paper's id.

2. **It must not hand a duplicate to one person twice.** Ten papers are read by two extractors. A
   duplicate read twice by the same person measures nothing about agreement.

3. **It must not leak a worked example drawn from the cohort.** The example here is a real accepted
   submission from a DEVELOPMENT paper that is not in either arm, upgraded to the current contract
   and re-verified against the shipped checker. An example that failed its own checker would be
   worse than no example at all.

WHY THE EXAMPLE IS UPGRADED RATHER THAN USED AS-IS. The cleanest real submissions predate the
fields this version added, so they are complete under the old contract and incomplete under the new
one. The upgrade adds only what the record itself decides -- a basis of `measured_values` where both
values are present and the numbers settle the sign -- and the result is re-checked. Nothing is
invented; if a field could not be filled from the record, the example would be rejected here rather
than guessed.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V931_DIR = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
CONFIRM = os.path.join(ROOT, 'data/v9_3_1_confirm')
BUNDLE = os.path.join(ROOT, 'data/v9_3_1_external/candidate_bundle')
DEFAULT_OUT = os.path.expanduser('~/Downloads/covalentformer_labelling_task')

#: The worked example. A development paper, in NEITHER arm, whose submission passes the frozen
#: checker with 0 errors and 0 warnings, and which carries every reasoning level, several pairs and
#: an outcome with real numbers. Chosen by measurement over all out-of-cohort papers, not by taste.
EXAMPLE_PAPER = 'doc_30775'

#: Anything here in a delivered file means the delivery is contaminated. Paper text is exempt: an
#: author may write any word, and we do not rewrite a publication to suit our vocabulary.
FORBIDDEN = [
    (re.compile(r'\b(?:affected cohort|fresh cohort|confirmation cohort|this cohort)\b', re.I),
     'cohort framing'),
    (re.compile(r'\bC\d\d_[a-z_]+\b'), 'internal fault class'),
    (re.compile(r'\b(?:A-\d{1,2}|F-R\d+)\b(?!\d)'), 'internal finding id'),
    (re.compile(r'(?<![\w/])[axy]\d\d(?![\w])'), 'internal reader id'),
    #: ADJUDICATION ARTIFACTS, not the word. This deliberately matches the bundle guard's own
    #: rule rather than being stricter than it. A ruling already settled that AGGREGATE prose --
    #: "the largest adjudicated fault group, 15 records over 12 papers" -- carries no record
    #: coordinate and no verdict on a named record, teaches a real fault class, and ships. A
    #: delivery check that re-refused what we deliberately approved would not be more careful; it
    #: would just be inconsistent, and it would strip the explanations that make the rules make
    #: sense. The leak is a TABLE, or a verdict attached to a named record, which clause 5 catches.
    (re.compile(r'\b(?:answer.?key|adjudicat\w*\s+(?:table|file|sheet|log|export|csv|json)|'
                r'adjudications?\.(?:json|csv)|quarantin\w*)\b', re.I), 'grading material'),
    (re.compile(r'doc_\d+/e\d+/p\d+'), 'internal record coordinate'),
]
PAPER_TEXT_KEYS = ('paper_text', 'title', 'abstract', 'tables', 'captions', 'body', 'sections',
                   'full_text', 'text', 'compound_labels', 'compound_labels_mined')


def log(m):
    print(m, flush=True)


def die(m):
    print('FATAL: %s' % m, file=sys.stderr)
    sys.exit(2)


# ---------------------------------------------------------------------------------------------
# cohort + assignment
# ---------------------------------------------------------------------------------------------
def load_assignment():
    """Which extractor gets which papers, read from the staged workspaces themselves.

    Read from the STAGED TREE rather than from a plan file, because the staged tree is what would
    actually be delivered. A plan that disagreed with the stage would be a plan, not a delivery.
    """
    assign = {}
    for w in sorted(glob.glob(os.path.join(CONFIRM, 'workspaces', '*'))):
        name = os.path.basename(w)
        ins = sorted(glob.glob(os.path.join(w, 'in', '*.json')))
        if not ins:
            die('workspace %s has no packets; run prepare_confirmation.py first' % name)
        assign[name] = [os.path.basename(p)[:-len('.json')] for p in ins]
    if not assign:
        die('no staged workspaces found under %s' % CONFIRM)
    return assign


def assert_duplicates_are_independent(assign):
    seen = {}
    for ws, papers in assign.items():
        for p in papers:
            seen.setdefault(p, []).append(ws)
    for p, wss in seen.items():
        if len(wss) != len(set(wss)):
            die('%s was assigned twice to the same extractor (%s)' % (p, wss))
    dups = {p: w for p, w in seen.items() if len(w) > 1}
    log('  %d papers, %d assignments, %d read twice, all by different extractors'
        % (len(seen), sum(len(v) for v in assign.values()), len(dups)))
    return seen


# ---------------------------------------------------------------------------------------------
# the worked example
# ---------------------------------------------------------------------------------------------
def _osem():
    import importlib.util
    p = os.path.join(BUNDLE, 'tools', 'outcome_semantics.py')
    s = importlib.util.spec_from_file_location('osem_for_example', p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _upgrade_outcome(o, osem):
    """Add only what the record itself decides. Returns (changed, why).

    `measured_values` means THE NUMBERS IN THIS RECORD SETTLE THE SIGN. A first draft tested only
    that the value fields were non-empty, which is not the same thing and produced a worked example
    the shipped checker rejected: one outcome carried values the parser could not resolve to a point,
    so the basis asserted a decision the record could not support. The builder caught it and refused
    to ship, which is the behaviour wanted -- but the lesson is that "a value is present" and "the
    values decide" are different claims, and only the second licenses this basis.

    `parse_value` returns a Measurement, not a float: `.point` is the number and `.censor` marks a
    bound like `>20`, which decides nothing when both sides share it.
    """
    if o.get('observed_direction_basis'):
        return False, 'already present'
    vb = osem.parse_value(o.get('value_before'))
    va = osem.parse_value(o.get('value_after'))
    ok = (getattr(vb, 'point', None) is not None and getattr(va, 'point', None) is not None
          and getattr(vb, 'censor', None) is None and getattr(va, 'censor', None) is None)
    if ok:
        o['observed_direction_basis'] = 'measured_values'
        return True, 'both values resolve to a point, so the numbers decide the sign'
    return False, ('NOT UPGRADEABLE: the values do not resolve to a comparable pair '
                   '(%r -> %r)' % (o.get('value_before'), o.get('value_after')))


#: Field notes for SCHEMA.md. Only fields that need a word of explanation appear here; the rest are
#: listed with their level so the document is still complete. Written once, keyed to the real schema.
FIELD_NOTES = {
    'before': 'the authors\' own label for the starting compound, e.g. "5a"',
    'after': 'the authors\' own label for the resulting compound',
    'change_quote': 'VERBATIM sentence from the paper describing this change. Copied exactly.',
    'change_quote_kind': 'verbatim_prose for a sentence; table_transcription if you read it off a '
                         'table row rather than a sentence',
    'pair_evidence': 'how the paper links these two compounds',
    'pair_source': 'prose | table -- where you found the pair',
    'pair_basis': 'explicit (this pair is discussed) | stated_series (a series statement covers '
                  'it) | systematic (it falls out of a systematic enumeration)',
    'table_ref': 'which table and row the values come from, in the paper\'s own numbering',
    'naming_convention': 'anything a reader needs to follow the paper\'s labelling',
    'intent_pair_link': 'how strongly the stated intent attaches to THIS pair',
    'before_inferred': 'true if you had to infer which compound is the parent',
    'assignment_by_order': 'true if you matched items by the order of a "respectively" list',
    'ambiguous': 'true if you are genuinely unsure; say why in note',
    'note': 'anything a reader needs to judge the record. Your own words, not a quote.',
    'endpoint': 'what was measured, as the paper names it, e.g. "IC50, A431 cells"',
    'value_before': 'as PRINTED, including error bars and any > or < -- do not convert',
    'value_after': 'as PRINTED',
    'units': 'as printed in the column header or caption',
    'observed_direction': 'which way THE NUMBER moved: increase | decrease | unchanged | '
                          'not_determined',
    'observed_direction_basis': 'measured_values if the numbers decide it; author_qualitative if '
                                'only a sentence does (then quote it in direction_quote); '
                                'fold_change if the paper printed only a relative figure',
    'desired_direction': 'which way the chemists WANTED it to move. Not the same field as '
                         'observed_direction and never joined to it.',
    'objective_met': 'the authors\' own judgement about whether the goal was met -- this is where '
                     '"no further benefit" and "activity retained" belong',
    'source': 'table | prose',
    'table_id': 'the table the values came from',
    'column': 'the column the values came from',
    'objective': 'what the chemists were trying to achieve, with a quote',
    'hypothesis': 'a claim THIS PAPER makes about why a change should work, with a quote',
    'hypothesis_role': 'design_motivation | prior_knowledge_applied | post_hoc_explanation | '
                       'background_only | unclear',
    'strategy': 'how they went about it, with a quote',
    'no_change_reason': 'why this episode records no pairs, when it records none',
    'episode_id': 'your own identifier for the episode, unique within the paper',
}


def _write_schema(dst, ep_t, pr_t, oc_t):
    """SCHEMA.md, generated from the same derived skeleton as the template.

    Generated rather than written for the reason given above: a hand-maintained schema document
    drifts from the schema, and an extractor following a drifted document produces a submission
    whose errors are our fault.
    """
    L = ['# Output schema', '',
         'One file per paper: `answers/<paper_id>.json`, named exactly as the packet in `tasks/`.',
         '', 'Generated from the accepted answer in `example/`, so it cannot disagree with it. '
         'Where this document and `RULES.md` differ, **RULES.md wins** -- it is the contract.', '',
         'Fields whose value may legitimately be empty are the majority. **An empty field is a '
         'real answer**; see `COMMON_MISTAKES.md` item 2.', '',
         '```', 'paper            the paper id, exactly as the packet names it',
         'paper_note       anything about the paper as a whole (optional)',
         'episodes[]       one per design decision', '```', '']
    for title, keys, indent in (('## Episode fields', ep_t, ''),
                                ('## Pair fields (`episodes[].pair_changes[]`)', pr_t, ''),
                                ('## Outcome fields (`...pair_changes[].outcomes[]`)', oc_t, '')):
        L += [title, '']
        L += ['| field | meaning |', '|---|---|']
        for k in keys:
            if k in ('pair_changes', 'outcomes'):
                L.append('| `%s` | the nested list, see below |' % k)
                continue
            L.append('| `%s` | %s |' % (k, FIELD_NOTES.get(k, '')))
        L += ['']
    L += ['## The vocabularies', '',
          'Fields with a fixed set of allowed values are listed in `VOCABULARY_REFERENCE.md` and '
          'defined in `RULES.md`. The checker rejects any value outside them, so copy them '
          'exactly -- including the underscores.', '',
          '## A worked instance', '',
          'See `example/answer_doc_30775.json` with `example/WALKTHROUGH.md` beside it. That record '
          'passes the checker in `tools/` with zero errors.', '']
    open(os.path.join(dst, 'SCHEMA.md'), 'w', encoding='utf-8').write('\n'.join(L))


def build_example(dst, cohort):
    if EXAMPLE_PAPER in cohort:
        die('the worked example %s is IN the confirmation cohort' % EXAMPLE_PAPER)
    subs = glob.glob(os.path.join(ROOT, 'data/v9_3_run/workspaces/*/out/%s.json' % EXAMPLE_PAPER))
    task = os.path.join(ROOT, 'data/v9_3_packets_repaired/tasks/%s.json' % EXAMPLE_PAPER)
    if not subs or not os.path.exists(task):
        die('worked example %s: submission or packet missing' % EXAMPLE_PAPER)
    sub = json.load(open(subs[0], encoding='utf-8'))

    osem = _osem()
    upgraded, skipped = 0, []
    for e in sub.get('episodes') or []:
        for p in e.get('pair_changes') or []:
            if not p.get('change_quote_kind') and p.get('change_quote'):
                #: Prose unless the record says otherwise: these quotes are sentences from the
                #: body, not transcribed table rows. Declaring prose is the conservative call --
                #: it keeps the verbatim-quote rule switched ON for them.
                p['change_quote_kind'] = 'verbatim_prose'
            for o in p.get('outcomes') or []:
                ch, why = _upgrade_outcome(o, osem)
                if ch:
                    upgraded += 1
                elif 'NOT UPGRADEABLE' in why:
                    skipped.append(why)
    if skipped:
        die('the worked example cannot be completed from its own content: %s' % skipped[0])

    os.makedirs(os.path.join(dst, 'example'), exist_ok=True)
    ex_task = os.path.join(dst, 'example', 'task_%s.json' % EXAMPLE_PAPER)
    ex_ans = os.path.join(dst, 'example', 'answer_%s.json' % EXAMPLE_PAPER)
    shutil.copy2(task, ex_task)
    json.dump(sub, open(ex_ans, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

    #: The example must pass the checker WE SHIP, not the repo's copy, and not "probably".
    chk = os.path.join(BUNDLE, 'tools', 'check_my_submission.py')
    r = subprocess.run([sys.executable, chk, ex_ans, ex_task], capture_output=True, text=True)
    out = r.stdout + r.stderr
    n_err = len(re.findall(r'\bERROR\b', out))
    if n_err:
        die('the worked example does NOT pass the shipped checker (%d errors). An example that '
            'fails its own checker is worse than no example.\n%s' % (n_err, out[:1500]))
    log('  worked example %s: %d outcomes upgraded, checker reports 0 errors'
        % (EXAMPLE_PAPER, upgraded))

    #: THE TEMPLATE IS DERIVED FROM THE ACCEPTED ANSWER, never hand-written. A hand-written
    #: skeleton named `label_before`, `change_description` and `hypothesis_role` on every pair --
    #: field names this schema does not use (it uses `before`, `after`, `change_quote`,
    #: `pair_evidence`, `table_ref`, `parent_basis`). Shipping that would have had an external
    #: extractor fill in fields that do not exist and omit the ones that do, and the checker's
    #: complaints would have been about OUR template rather than their work. Deriving the skeleton
    #: from a record that passes the checker makes that class of error impossible: the template
    #: cannot drift from the schema, because it IS the schema.
    def _blank(v):
        if isinstance(v, dict):
            return {k: _blank(x) for k, x in v.items()}
        if isinstance(v, list):
            return []
        if isinstance(v, bool):
            return False
        if isinstance(v, (int, float)):
            return None
        return ''

    ep_keys, pr_keys, oc_keys = {}, {}, {}
    for e in sub.get('episodes') or []:
        for k, v in e.items():
            ep_keys.setdefault(k, v)
        for pr in e.get('pair_changes') or []:
            for k, v in pr.items():
                pr_keys.setdefault(k, v)
            for oc in pr.get('outcomes') or []:
                for k, v in oc.items():
                    oc_keys.setdefault(k, v)

    oc_t = {k: _blank(v) for k, v in oc_keys.items()}
    pr_t = {k: ([oc_t] if k == 'outcomes' else _blank(v)) for k, v in pr_keys.items()}
    ep_t = {k: ([pr_t] if k == 'pair_changes' else _blank(v)) for k, v in ep_keys.items()}
    tmpl = {'paper': '<paper id, exactly as the packet names it>',
            'paper_note': '', 'episodes': [ep_t]}
    json.dump(tmpl, open(os.path.join(dst, 'example', 'template_empty.json'), 'w',
                         encoding='utf-8'), indent=1, ensure_ascii=False)
    log('  template derived from the accepted answer: %d episode / %d pair / %d outcome fields'
        % (len(ep_t), len(pr_t), len(oc_t)))
    _write_schema(dst, ep_t, pr_t, oc_t)
    return out


# ---------------------------------------------------------------------------------------------
# per-extractor folder
# ---------------------------------------------------------------------------------------------
TASK_DOCS = os.path.join(HERE, 'task_docs')


def copy_tools(dst):
    """The two executables, sanitised, into one assignment folder.

    Duplicated per assignment rather than shared, deliberately. They are ~100 KB and putting them
    beside the extractor's own `tasks/` keeps the checker command a bare
    `python3 tools/check_my_submission.py answers/x.json tasks/x.json` from inside their own folder.
    That command is the step most likely to be got wrong, and a `../../` path to save a megabyte
    would be a poor trade.
    """
    os.makedirs(os.path.join(dst, 'tools'), exist_ok=True)
    # The ONE sanitiser, and the one place the string exceptions are declared. Re-pointed here from
    # an earlier duplicate module so that this path cannot drift from the bundle build's: a second
    # scrubber with its own patterns is a second thing to keep correct, and the audit that found
    # repo paths still in the delivered package found them because two scrubbers disagreed.
    import sanitise_shipped_tool as _san  # noqa: E402
    import make_candidate_bundle as _mcb  # noqa: E402
    for f in ('check_my_submission.py', 'outcome_semantics.py'):
        src_path = os.path.join(V931_DIR, f)
        raw = io.open(src_path, encoding='utf-8').read()
        exceptions = _mcb.TOOL_STRING_EXCEPTIONS.get('tools/' + f, ())
        try:
            clean, _report = _san.sanitise_source(
                raw, current_version=_mcb.CURRENT_VERSION, string_exceptions=exceptions)
            # Same guarantee the bundle ships under: the shipped copy is the same program, up to the
            # declared exceptions, asserted on the tree and on the compiled code object.
            _san.assert_functional_identity(raw, clean, f, exceptions)
        except (AssertionError, SyntaxError) as exc:
            die('refusing to ship %s: %s' % (f, exc))
        left = _san.scan(_san.prose_only(clean))
        if left:
            die('refusing to ship %s: internal references remain %s' % (f, sorted(left)[:4]))
        compile(clean, f, 'exec')
        io.open(os.path.join(dst, 'tools', f), 'w', encoding='utf-8').write(clean)
    shutil.copy2(os.path.join(TASK_DOCS, 'HOW_TO_RUN.md'),
                 os.path.join(dst, 'tools', 'HOW_TO_RUN.md'))


def build_instructions(dst, cohort):
    """The shared scientific materials: ONE copy, read by every extractor, owned by none."""
    os.makedirs(dst, exist_ok=True)
    for f in ('RULES.md', 'EXTRACTION_INSTRUCTIONS.md', 'VOCABULARY_REFERENCE.md'):
        src = os.path.join(BUNDLE, f)
        if not os.path.exists(src):
            die('bundle is missing %s -- rebuild the candidate bundle first' % f)
        shutil.copy2(src, os.path.join(dst, f))
    for f in ('README.md', 'THE_SCIENTIFIC_TASK.md', 'COMMON_MISTAKES.md', 'CHECKLIST.md',
              'SUBMITTING.md'):
        src = os.path.join(TASK_DOCS, f)
        if not os.path.exists(src):
            die('authored doc missing: %s' % src)
        shutil.copy2(src, os.path.join(dst, f))
    build_example(dst, cohort)
    shutil.copy2(os.path.join(TASK_DOCS, 'WALKTHROUGH.md'),
                 os.path.join(dst, 'example', 'WALKTHROUGH.md'))
    #: The checker goes here too, so the worked example can be RUN where it is read. Without it an
    #: extractor who wants to confirm the example really passes would have to reach across into
    #: someone's assignment folder for a copy of the tool. Both copies are generated from the same
    #: source by the same function, so they are byte-identical.
    copy_tools(dst)


def copy_assignment(dst, papers):
    """The extractor's own packets, their PDFs and their rendered pages. Nothing else."""
    copy_tools(dst)
    for sub in ('tasks', 'pdfs', 'pages', 'answers'):
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
    n_pdf = n_png = 0
    for pid in papers:
        src = os.path.join(CONFIRM, 'tasks_v931', '%s.json' % pid)
        if not os.path.exists(src):
            die('packet missing for %s' % pid)
        task = json.load(open(src, encoding='utf-8'))

        pdf_name = (task.get('page_evidence') or {}).get('source_pdf') or task.get('source_pdf')
        if pdf_name:
            cand = os.path.join(CONFIRM, 'pdfs_50', os.path.basename(pdf_name))
            if os.path.exists(cand):
                shutil.copy2(cand, os.path.join(dst, 'pdfs', os.path.basename(pdf_name)))
                n_pdf += 1

        #: Rewrite every render path to the package-relative location BEFORE writing the packet,
        #: and copy the PNG next to it. A packet whose render.path points into our repo is a
        #: package that looks complete and is not.
        pe = task.get('page_evidence') or {}
        for d in pe.get('render_directives') or []:
            p = d.get('render') or d.get('path')
            if isinstance(p, dict):
                p = p.get('path')
            if not p:
                continue
            abs_p = p if os.path.isabs(p) else os.path.join(ROOT, p)
            if not os.path.exists(abs_p):
                die('render PNG missing on disk for %s: %s' % (pid, p))
            local = os.path.join('pages', '%s__%s' % (pid, os.path.basename(abs_p)))
            shutil.copy2(abs_p, os.path.join(dst, local))
            n_png += 1
            if 'render' in d and not isinstance(d.get('render'), dict):
                d['render'] = local
            elif isinstance(d.get('render'), dict):
                d['render']['path'] = local
            else:
                d['path'] = local
        json.dump(task, open(os.path.join(dst, 'tasks', '%s.json' % pid), 'w',
                             encoding='utf-8'), indent=1, ensure_ascii=False)
    return n_pdf, n_png


# ---------------------------------------------------------------------------------------------
# the delivery check
# ---------------------------------------------------------------------------------------------
def _walk_strings(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in PAPER_TEXT_KEYS:
                continue
            yield from _walk_strings(v, path + '/' + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_strings(v, path + '[%d]' % i)
    elif isinstance(obj, str):
        yield path, obj


def verify_shared(dst):
    """The shared instructions, including the worked example, swept for internal references."""
    problems = []
    for f in sorted(glob.glob(os.path.join(dst, '*.md')) + glob.glob(os.path.join(dst, '*/*.md'))):
        t = open(f, encoding='utf-8').read()
        for rx, what in FORBIDDEN:
            for m in set(rx.findall(t)):
                problems.append('%s carries %s %r' % (os.path.basename(f), what, str(m)[:30]))
    for need in ('README.md', 'RULES.md', 'EXTRACTION_INSTRUCTIONS.md', 'VOCABULARY_REFERENCE.md',
                 'COMMON_MISTAKES.md', 'CHECKLIST.md', 'SUBMITTING.md', 'SCHEMA.md',
                 'THE_SCIENTIFIC_TASK.md', 'example/WALKTHROUGH.md',
                 'example/template_empty.json'):
        if not os.path.exists(os.path.join(dst, need)):
            problems.append('missing required file %s' % need)
    return problems


def verify(dst, papers, cohort):
    """Refuse to deliver a contaminated folder. Every check here has a real defect behind it."""
    problems = []

    mine = set(papers)
    for f in sorted(glob.glob(os.path.join(dst, 'tasks', '*.json'))):
        pid = os.path.basename(f)[:-len('.json')]
        if pid not in mine:
            problems.append('tasks/ holds %s, which is not this extractor\'s assignment' % pid)
        for p, s in _walk_strings(json.load(open(f, encoding='utf-8'))):
            for rx, what in FORBIDDEN:
                for m in set(rx.findall(s)):
                    problems.append('%s %s carries %s %r' % (pid, p[:40], what, str(m)[:30]))
            for other in set(re.findall(r'doc_\d+', s)) - {pid}:
                problems.append('%s names another paper id %s' % (pid, other))

    for f in sorted(glob.glob(os.path.join(dst, '*.md')) + glob.glob(os.path.join(dst, '*/*.md'))):
        t = open(f, encoding='utf-8').read()
        for rx, what in FORBIDDEN:
            for m in set(rx.findall(t)):
                problems.append('%s carries %s %r' % (os.path.basename(f), what, str(m)[:30]))

    #: Every referenced render must exist INSIDE the folder.
    for f in sorted(glob.glob(os.path.join(dst, 'tasks', '*.json'))):
        pe = (json.load(open(f, encoding='utf-8')).get('page_evidence') or {})
        for d in pe.get('render_directives') or []:
            p = d.get('render') or d.get('path')
            if isinstance(p, dict):
                p = p.get('path')
            if not p:
                problems.append('%s has a render directive with no path' % os.path.basename(f))
            elif os.path.isabs(p) or not os.path.exists(os.path.join(dst, p)):
                problems.append('%s render path escapes the package or is missing: %s'
                                % (os.path.basename(f), p))

    for need in ('tools/check_my_submission.py', 'tools/outcome_semantics.py',
                 'tools/HOW_TO_RUN.md', 'ASSIGNMENT.md'):
        if not os.path.exists(os.path.join(dst, need)):
            problems.append('missing required file %s' % need)

    if os.path.isdir(os.path.join(dst, 'answers')) and os.listdir(os.path.join(dst, 'answers')):
        problems.append('answers/ is not empty -- an extractor must start from nothing')
    return problems


ASSIGNMENT_MD = """# Your assignment

You have **{n} papers**. **Everything you need is in this folder.** Nothing you need is outside it,
and you should not need to look outside it for any reason.

```
START_HERE_EXTRACTOR.md   read this first
instructions/             the scientific task: what to record and how
tasks/                    your {n} paper packets, one JSON file each
pdfs/                     the original publication for each, as a PDF
pages/                    page images for tables missing from the packet text
answers/                  EMPTY -- your work goes here, one file per paper
tools/                    the checker, and how to run it
```

## Start

Read `START_HERE_EXTRACTOR.md`, then `instructions/README.md`.

## Check your work

From this folder:

```
python3 tools/check_my_submission.py answers/<paper_id>.json tasks/<paper_id>.json
```

All of them:

```
for f in answers/*.json; do
  echo "== $f"
  python3 tools/check_my_submission.py "$f" "tasks/$(basename "$f")"
done
```

Fix every `ERROR`. Read every `WARN` and decide -- `instructions/README.md` explains the difference.

## Return

Your `answers/` folder, one JSON file per packet in `tasks/`, named identically, plus the checker
output for each paper and your note on time taken and anything unclear (`instructions/SUBMITTING.md`
asks for that note).

Your submission must be independently your own work.
"""

EXTRACTOR_START = """# Start here

You are recovering **design reasoning** from {n} medicinal-chemistry papers: why the chemists made
each change they made, and what happened when they did -- recorded in a structured form, grounded in
each paper's own words.

You do not need a chemistry background. You do need to read carefully, and to be strict about one
thing: **record what the paper says, not what it probably meant.**

## Read these, in this order

1. `instructions/README.md` -- how the task works and what you produce. Twenty minutes.
2. `instructions/THE_SCIENTIFIC_TASK.md` -- what counts as a design decision, and the distinctions
   that matter. Read this before your first paper.
3. `instructions/example/` -- a complete accepted answer for a paper that is not one of yours, with
   `WALKTHROUGH.md` explaining it field by field.
4. `instructions/COMMON_MISTAKES.md` -- short, and it will save you more time than anything else.

Then do ONE paper, run the checker on it, fix what it reports, and read its warnings before you do
the other four.

`instructions/RULES.md` is the full contract. You do not need to read it end to end before starting;
use it when the checker names a rule, or when something is not settled elsewhere. Where it and any
other document disagree, **it wins**.

## The two things that matter most

**A quote must be verbatim.** Every quote field is text copied exactly from the paper, including its
typos and odd spacing. The checker searches the paper for it. Never tidy a quote.

**An empty answer is a real answer.** Many papers state no reason for most of their compounds.
Leaving the reasoning empty is correct and expected for those. Inventing a plausible rationale is the
single most damaging thing you can do here, because afterwards nobody can tell it from a real one.

## Everything is in this folder

There is nothing to install -- **Python 3.9 or newer and nothing else**, no pip, no internet.

If something is missing, unreadable, or the checker crashes, report it with your submission rather
than working around it. A traceback is a bug in our tool, not a verdict on your work.
"""


def write_assignment_md(dst, papers):
    io.open(os.path.join(dst, 'ASSIGNMENT.md'), 'w', encoding='utf-8').write(
        ASSIGNMENT_MD.format(n=len(papers)))
    io.open(os.path.join(dst, 'START_HERE_EXTRACTOR.md'), 'w', encoding='utf-8').write(
        EXTRACTOR_START.format(n=len(papers)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--folder', default='v931_confirmation_SEND')
    ap.add_argument('--one', action='store_true', help='author-time: first assignment only')
    a = ap.parse_args()

    aff = {p['paper_id'] for p in json.load(
        open(os.path.join(CONFIRM, 'COHORT_AFFECTED_25.json'), encoding='utf-8'))['papers']}
    fre = {p['paper_id'] for p in json.load(
        open(os.path.join(CONFIRM, 'COHORT_FRESH_25.json'), encoding='utf-8'))['papers']}
    cohort = aff | fre

    assign = load_assignment()
    assert_duplicates_are_independent(assign)

    base = os.path.join(a.out, a.folder)
    if os.path.isdir(base):
        shutil.rmtree(base)
    os.makedirs(base)

    #: THE INSTRUCTIONS GO INSIDE EACH ASSIGNMENT, not beside them. A shared `instructions/` folder
    #: one level up forced every document to print `../../instructions/...`, and those paths only
    #: resolve if the extractor is standing inside the full tree -- where `ls ..` lists all twelve
    #: assignments (revealing which ten papers are duplicated, i.e. the whole overlap design) and
    #: `ls ../../` shows the coordinator's own brief, which explains that design in words. The
    #: coordinator was therefore asked to do two incompatible things: hand over an isolated folder,
    #: and let the printed paths work. Building them once and copying into each assignment costs a
    #: few megabytes of byte-identical text and makes isolation PHYSICALLY true instead of a
    #: promise -- the extractor's folder is the whole world, and the ZIP is the boundary.
    staged = os.path.join(a.out, '.instructions_staged')
    if os.path.isdir(staged):
        shutil.rmtree(staged)
    build_instructions(staged, cohort)
    shutil.copy2(os.path.join(TASK_DOCS, 'START_HERE.md'), os.path.join(base, 'START_HERE.md'))

    all_problems = {}
    for i, (ws, papers) in enumerate(sorted(assign.items()), 1):
        dst = os.path.join(base, 'assignments', 'extractor_%02d' % i)
        os.makedirs(dst)
        n_pdf, n_png = copy_assignment(dst, papers)
        shutil.copytree(staged, os.path.join(dst, 'instructions'))
        write_assignment_md(dst, papers)
        probs = verify(dst, papers, cohort)
        all_problems['extractor_%02d' % i] = probs
        log('  extractor_%02d  %d packets, %d pdfs, %d pages, %d problems'
            % (i, len(papers), n_pdf, n_png, len(probs)))
        if a.one:
            break

    #: Every copy of the instructions is delivered, so every copy is swept -- and they must be
    #: byte-identical to each other, or twelve folders have silently drifted apart.
    digests = set()
    for i in range(1, len(assign) + 1):
        d = os.path.join(base, 'assignments', 'extractor_%02d' % i, 'instructions')
        if not os.path.isdir(d):
            continue
        probs = verify_shared(d)
        if probs:
            all_problems['extractor_%02d/instructions' % i] = probs
        h = hashlib.sha256()
        for f in sorted(glob.glob(os.path.join(d, '**', '*'), recursive=True)):
            if os.path.isfile(f):
                h.update(os.path.relpath(f, d).encode())
                h.update(open(f, 'rb').read())
        digests.add(h.hexdigest())
    if len(digests) > 1:
        all_problems['instructions'] = ['the %d copies of instructions/ are NOT identical'
                                        % len(digests)]
    log('  instructions   %d copies, %d distinct digest(s)' % (len(assign), len(digests)))
    shutil.rmtree(staged, ignore_errors=True)

    #: No cross-folder path may survive in anything an extractor reads.
    for i in range(1, len(assign) + 1):
        d = os.path.join(base, 'assignments', 'extractor_%02d' % i)
        for f in glob.glob(os.path.join(d, '*.md')) + glob.glob(os.path.join(d, 'instructions/*.md')):
            t = open(f, encoding='utf-8').read()
            if '../' in t:
                all_problems.setdefault('extractor_%02d' % i, []).append(
                    '%s prints a path that leaves the folder' % os.path.basename(f))

    bad = {k: v for k, v in all_problems.items() if v}
    if bad:
        log('')
        log('DELIVERY REFUSED -- %d folder(s) contaminated' % len(bad))
        for k, v in list(bad.items())[:4]:
            for pr in v[:6]:
                log('  %s: %s' % (k, pr))
        sys.exit(1)
    #: The per-assignment ZIP is the isolation boundary, not a convenience. An extractor given only
    #: their own archive cannot list a sibling folder or read the coordinator's brief, which is what
    #: makes the overlap design undisclosable rather than merely undisclosed.
    dist = os.path.join(base, 'dist')
    os.makedirs(dist, exist_ok=True)
    for i in range(1, len(assign) + 1):
        src = os.path.join(base, 'assignments', 'extractor_%02d' % i)
        if not os.path.isdir(src):
            continue
        out_zip = os.path.join(dist, 'extractor_%02d' % i)
        shutil.make_archive(out_zip, 'zip', root_dir=src)
    log('  dist           %d per-extractor archives' % len(glob.glob(os.path.join(dist, '*.zip'))))
    log('')
    log('package clean -> %s' % base)


if __name__ == '__main__':
    main()
