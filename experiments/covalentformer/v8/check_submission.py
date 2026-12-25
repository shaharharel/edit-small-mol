#!/usr/bin/env python
"""The v8 checker. It is the brief, in code.

v7's overreach could not be fixed by instruction -- a hedging clause moved it 5.3% -> 5.1% while
deleting the substance. So v8 puts the constraint in a program the labeller runs before sending:
`rationale_prospective` must contain NOTHING a model could not know at inference from a hit and a
pocket. Five classes, each measured at full scale on the v7 3k round so the thresholds are not
guesses:

    attribution to the authors   73.2% of v7 rationales
    measured value               27.3%
    paper compound label         24.6%
    outcome rather than intent   24.9%
    table / figure pointer        0.1%
    ANY of the above             83.9%

Those five patterns are also the scorer we grade v8 with, so a submission that passes the checker
cannot fail the headline metric. That is deliberate: the metric and the instruction should not be
able to disagree.

Also checked, carried over from the v7 QA because each was a real defect:
  quote verbatim         a paraphrased "quote" is not evidence
  series consistency     pairs sharing a covers-set must carry byte-identical rationale text
  covers labels present  no range-extension ("7a-7f" -> an invented 7d)
  field consistency      rationale iff not (empty / not_a_design_pair / no_reason_in_paper)
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

# --- the five unknowable classes -------------------------------------------------------------
FORBIDDEN = collections.OrderedDict([
    ('paper compound label',
     re.compile(r'\b(?:compounds?|analogues?|derivatives?|examples?|entry|entries|isomers?|'
                r'racemates?)\s+\d+[a-z]?\b|\(\s*[RS]\s*\)-\d+\b|\b[Rr]\d\b')),
    # MEASURED OUTCOMES ONLY. The first version banned every number, which an extractor showed
    # is too broad: in `47494-03` the reason is "MW 722, cLogP 5.4, and a metabolically labile
    # sulfonate group" -- those are properties of the STARTING compound, computable from the hit
    # at inference, so stripping them damaged a reason that was already usable. What a model
    # cannot know is a property of a molecule that does not exist yet. So assay readouts and
    # fold-changes stay banned; computed descriptors of the input do not.
    ('measured outcome',
     re.compile(r'\b\d+(?:\.\d+)?\s*(?:nM|uM|µM|pM|mM)\b|'
                r'\b\d+(?:\.\d+)?[- ]?fold\b|'
                r'\b(?:IC50|EC50|Ki|Kd|pIC50|t1/2|t½|half-life)\b', re.I)),
    ('attribution to authors',
     re.compile(r'\b(?:the authors|they (?:found|showed|observed|report|reported)|'
                r'was (?:found|shown|observed|reported)|were (?:found|shown|reported)|'
                r'reportedly|as reported|in this (?:study|work|series|paper)|'
                # "this series" with up to four intervening words. The narrow form caught
                # "in this series" and "this series" but PASSED "on this CHK1 series" and
                # "on this aminopyridine-aminopyrazinecarbonitrile CHK1 series", which the brief
                # says must fail. A labeller found the gap by reading the regex against the README
                # rather than trusting either -- three labellers had already tripped the phrase,
                # each fixing a different preposition, because the gate's verdict and the written
                # contract disagreed.
                r'this(?:\s+\S+){0,4}\s+series)\b', re.I)),
    ('outcome rather than intent',
     re.compile(r'\b(?:resulted in|led to|abolished|turned out|was more potent|was less potent|'
                r'proved (?:more|less|to be))\b', re.I)),
    ('table / figure pointer',
     re.compile(r'\b(?:table|figure|fig\.?|scheme|entry)\s*\d', re.I)),
])
MAXWORDS = 60

# --- VACUITY: reported, never rejected ------------------------------------------------------
# An extractor found the hole the forbidden-token gates cannot see: negative design knowledge
# ("don't touch this vector") can only be justified by an outcome, so in intent voice it inverts
# into "probe this vector". On 59040 the paper's actual decision was a STOP rule -- "hardly any
# amine side chain substitutions led to an increase in activity, hence no further significant R4
# changes were made" -- and the trainable field can only say the opposite. On 126834, eleven rows
# carry "find which position the subpocket prefers", i.e. the question repeated eleven times with
# the answer stripped. Both score 100% clean.
#
# This is MEASURED AND REPORTED, NOT GATED, and that is deliberate: failing a probe rationale
# would push a labeller to invent a mechanism the paper never stated, which is a worse defect than
# vagueness and one the other gates cannot catch. A probe rationale is the honest answer when the
# paper only probed. We need to know how much of the corpus is that, not to hide it.
PROBE = re.compile(r'\b(?:probe|test|explore|examine|assess|evaluate|determine|investigate|'
                   r'establish|map|survey|scan|gauge)\b', re.I)
COMMIT = re.compile(r'\b(hydrogen[- ]bond|h-bond|salt bridge|pi[- ]stack|van der Waals|'
                    r'hydrophobic|occupy|fill|reach|engage|block|shield|mask|rigidif|constrain|'
                    r'preorgani[sz]|lower|raise|reduce|increase|improve|remove|avoid|prevent|'
                    r'retain|contact|metaboli|clearance|solubilit|permeabilit|selectivit|'
                    r'stabilit|lipophilic|polarit|basicit|charge|donor|acceptor|conformation|'
                    r'subpocket|pocket|cleav|resist)', re.I)


def check_rationale(t):
    """Every forbidden class this text trips. Empty list means it is trainable."""
    return [k for k, rx in FORBIDDEN.items() if rx.search(t)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--answers', required=True)
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()

    fail = collections.Counter()
    n = collections.Counter()
    ex = collections.defaultdict(list)

    for ap_ in sorted(glob.glob(os.path.join(a.answers, 'paper_*.jsonl'))):
        doc = os.path.basename(ap_)[len('paper_'):-len('.jsonl')]
        tp = os.path.join(a.tasks, 'paper_%s.json' % doc)
        if not os.path.exists(tp):
            fail['no task file'] += 1
            continue
        task = json.load(open(tp))
        text = task.get('paper_text') or ''
        if isinstance(text, dict):
            text = ' '.join(str(v) for v in text.values())
        task_ids = {str(p['pair_id']) for p in task['pairs']}
        rows = [json.loads(l) for l in open(ap_) if l.strip()]
        n['papers'] += 1
        n['pairs'] += len(rows)

        got = {str(r.get('pair_id')) for r in rows}
        if got != task_ids:
            fail['id mismatch'] += 1
            ex['id mismatch'].append('%s: %d answered vs %d asked' % (doc, len(got), len(task_ids)))

        grp = collections.defaultdict(set)
        for r in rows:
            rat = (r.get('rationale_prospective') or '').strip()
            flags = (bool(r.get('not_a_design_pair')), bool(r.get('no_reason_in_paper')))
            ev = r.get('evidence') or {}
            q = (ev.get('quote') or '').strip()

            # a rationale is expected exactly when neither opt-out flag is set
            # A QUOTE IS VERIFIED ON EVERY ROW, NOT ONLY TRAINABLE ONES.
            # A labeller found this: quote verification sat inside the `trainable rows` branch, so
            # a non-verbatim quote on an opted-out row shipped silently. Opt-outs carry quotes too
            # -- that is how `not_a_design_pair` is justified -- and a fabricated quote is the one
            # defect that cannot be repaired later, because nothing records what the paper said.
            _q = (r.get('evidence') or {}).get('quote') if isinstance(r.get('evidence'), dict) else None
            _q = (_q or '').strip()
            if _q and any(flags) and _q not in text:
                fail['quote not verbatim'] += 1
                ex['quote not verbatim'].append('%s %s (opted out): %r'
                                                % (doc, r.get('pair_id'), _q[:70]))

            rule = (r.get('series_rule') or '').strip()
            if not rule:
                # A MISSING series_rule IS A FAILURE, not just a low count.
                # A labeller found this: the checker counted `series rules` but never failed a row
                # for lacking one, so one paper shipped 24 correct opt-outs of which only 8 carried
                # a rule -- 16 pairs of a QSAR paper contributing nothing -- behind a clean official
                # gate. The rule is where an opted-out pair's knowledge survives, so a row without
                # one is a row that taught us nothing, whatever its flags say.
                fail['series_rule missing'] += 1
                ex['series_rule missing'].append('%s %s' % (doc, r.get('pair_id')))
            if rule:
                n['series rules'] += 1
                bad_rule = check_rationale(rule)
                if bad_rule:
                    fail['FORBIDDEN in series_rule'] += 1
                    ex['FORBIDDEN in series_rule'].append(
                        '%s %s: [%s] %s' % (doc, r.get('pair_id'), ','.join(bad_rule), rule[:90]))

            if any(flags):
                n['opted out'] += 1
                if rule:
                    n['opted out BUT carries a rule'] += 1
                if rat:
                    fail['rationale despite opt-out'] += 1
                    ex['rationale despite opt-out'].append('%s %s' % (doc, r.get('pair_id')))
                continue
            if not rat:
                n['empty, no flag'] += 1
                fail['empty with no opt-out flag'] += 1
                ex['empty with no opt-out flag'].append('%s %s' % (doc, r.get('pair_id')))
                continue

            n['trainable rows'] += 1
            if PROBE.search(rat) and not COMMIT.search(rat):
                n['probe-only (vacuous) rationale'] += 1
                ex['probe-only (vacuous) rationale'].append('%s %s: %s'
                                                            % (doc, r.get('pair_id'), rat[:90]))
                if (r.get('series_rule') or '').strip() and COMMIT.search(r['series_rule']):
                    n['  ...but its series_rule commits'] += 1
            if r.get('hypothesis_contradicted'):
                # the paper's own data refutes the reasoning. Still a rationale, still trainable,
                # but we must be able to find these later: training on a hypothesis the source
                # marks as inoperative teaches the inverse of the lesson.
                n['hypothesis contradicted'] += 1
            bad = check_rationale(rat)
            if bad:
                fail['FORBIDDEN in rationale'] += 1
                for b in bad:
                    fail['  - ' + b] += 1
                ex['FORBIDDEN in rationale'].append('%s %s: [%s] %s'
                                                    % (doc, r.get('pair_id'), ','.join(bad), rat[:90]))
            if len(rat.split()) > MAXWORDS:
                fail['over %d words' % MAXWORDS] += 1
            if not q:
                fail['no evidence quote'] += 1
                ex['no evidence quote'].append('%s %s' % (doc, r.get('pair_id')))
            elif q not in text:
                fail['quote not verbatim'] += 1
                ex['quote not verbatim'].append('%s %s: %r' % (doc, r.get('pair_id'), q[:70]))
            for lab in (r.get('covers') or []):
                n['covers labels'] += 1
                if not re.search(r'(?<![\w-])%s(?![\w-])' % re.escape(str(lab)), text):
                    fail['covers label absent from paper'] += 1
            if r.get('covers') and r.get('applies_to') != 'series':
                fail['covers without series'] += 1
            if r.get('applies_to') == 'series' and r.get('covers'):
                grp[tuple(sorted(map(str, r['covers'])))].add(rat)
        for cov, rs in grp.items():
            n['series groups'] += 1
            if len(rs) > 1:
                fail['series reworded per pair'] += 1
                ex['series reworded per pair'].append('%s: %d phrasings for %s' % (doc, len(rs), cov[:3]))

    print('%d papers, %d pairs | %d trainable, %d opted out'
          % (n['papers'], n['pairs'], n['trainable rows'], n['opted out']))
    if n['hypothesis contradicted']:
        print('  of the trainable rows, %d (%.1f%%) are flagged hypothesis_contradicted -- the '
              'paper refutes its own reasoning, so exclude or down-weight these'
              % (n['hypothesis contradicted'],
                 100.0 * n['hypothesis contradicted'] / max(1, n['trainable rows'])))
    if n['trainable rows']:
        clean = n['trainable rows'] - fail['FORBIDDEN in rationale']
        print('TRAINABLE AND CLEAN: %d of %d (%.1f%%)   [v7 for comparison: 16.1%% clean]'
              % (clean, n['trainable rows'], 100.0 * clean / n['trainable rows']))
    print()
    if n['probe-only (vacuous) rationale']:
        print('  PROBE-ONLY rationales: %d of %d trainable (%.1f%%) ask a question without '
              'committing to a mechanism. NOT a checker failure -- rejecting these would push a '
              'labeller to invent mechanisms -- but they are weak training targets. %d of them '
              'have a series_rule that does commit.'
              % (n['probe-only (vacuous) rationale'], n['trainable rows'],
                 100.0 * n['probe-only (vacuous) rationale'] / max(1, n['trainable rows']),
                 n['  ...but its series_rule commits']))
    if n['series rules']:
        print('  %d series_rule entries, %d of them on pairs that are otherwise opt-outs '
              '(knowledge we were previously discarding)'
              % (n['series rules'], n['opted out BUT carries a rule']))
    order = ['FORBIDDEN in rationale'] + ['  - ' + k for k in FORBIDDEN] + [
        'FORBIDDEN in series_rule',
        'series_rule missing',
        'quote not verbatim', 'no evidence quote', 'series reworded per pair',
        'covers label absent from paper', 'covers without series',
        'rationale despite opt-out', 'empty with no opt-out flag',
        'over %d words' % MAXWORDS, 'id mismatch', 'no task file']
    for k in order:
        c = fail.get(k, 0)
        tag = 'OK  ' if c == 0 else ('FAIL' if not k.startswith('  -') else '    ')
        print('%s %-34s %5d' % (tag, k, c))
        if a.verbose:
            for e in ex.get(k, [])[:5]:
                print('       %s' % e)
    return 1 if (fail['FORBIDDEN in rationale'] or fail['quote not verbatim']
                 or fail['series_rule missing']) else 0


if __name__ == '__main__':
    raise SystemExit(main())
