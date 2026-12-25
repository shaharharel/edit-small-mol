#!/usr/bin/env python
"""Metrics for judging an extracted design-intent sentence. Computed, not panelled.

WHY THIS EXISTS. The 100-paper run recorded intent as `purpose: "what they were trying to
achieve, in their words"`, and "in their words" produced fragments: "its potency", "limited
activity", "bulky or polar substituents". 58.1% of purposes carry no intent verb at all. The
proposed fix is two sentences per record --

    reason_verbatim   the authors' own reason, but a COMPLETE SENTENCE, not a fragment
    refined_intent    the extractor's rephrasing of that intent, using the quote and the
                      paper context, written so a chemist could act on it

-- and that proposal cannot be accepted or rejected on examples. These are the metrics that
decide it, and they are deliberately mechanical so they can run on every record of a
1,000-paper batch rather than on a sample a panel can afford.

THE FIVE AXES, and why each is here.

1. COMPLETE SENTENCE. The actual defect. A fragment has no finite verb -- "limited activity"
   names a thing, it does not state anything. Checked by requiring a finite verb or an
   infinitive construction plus a minimum length.

2. NAMES A CHANGE. A design intent must say what was altered. Without this the sentence is a
   programme goal ("improve the series") and no model can tie it to a pair of molecules.

3. NAMES AN OBJECTIVE. What property or interaction the change was meant to affect. This is
   what separates "replace the ester with an amide" from a design intent.

4. CARRIES A HYPOTHESIS. The marker of pre-hoc reasoning -- "to", "in order to", "expecting",
   "designed to", "hypothesising". Its ABSENCE together with a comparative result is exactly
   the "limited activity" / "shows lower affinity" failure, which is reported separately as
   `outcome_shape` because it is the specific thing we are trying to stop collecting.

5. GROUNDED. The refined sentence must not introduce chemistry the passage does not contain.
   Measured as the fraction of its content words found in the passage. This is a cheap
   necessary condition, NOT proof of faithfulness -- a sentence can reuse every word of a
   passage and still misstate it, exactly as set-membership groundedness failed for the R
   arm (0.897 automated against 47.5% reviewer-confirmed atom ownership). Treat a low score
   as damning and a high score as "not obviously invented".

HEADLINE: `briefable` = complete sentence AND names a change AND names an objective. That is
the operational definition of a design intent a chemist could act on, and it is the number to
compare across the three sentence types.

These are lexicon heuristics, so they measure SHAPE, not truth. A sentence can be briefable by
this definition and still be wrong about the paper; that is what the agent-chemist panels are
for. What these metrics do is make the fragment problem measurable on every record.

Usage:
  python scripts/extraction/score_intent_sentence_quality.py \
      --refined <scratch>/refine/returned --old <scratch>/refine__OLD.json \
      --tasks <scratch>/refine
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from pathlib import Path

# a finite verb or an infinitive -- what a fragment lacks
FINITE = re.compile(
    r'\b(is|are|was|were|be|been|being|has|have|had|do|does|did|can|could|will|would|may'
    r'|might|should|shall|must)\b'
    r'|\bto\s+[a-z]{3,}'
    r'|\b\w+(?:ed|es|ing)\b', re.I)
# an imperative opening, which is how a briefed intent is usually written
IMPERATIVE = re.compile(
    r'^\s*(replace|introduce|append|add|remove|substitute|swap|extend|shorten|cyclis|cycliz'
    r'|methylat|alkylat|acylat|fluorinat|invert|rigidif|constrain|combine|merge|truncat'
    r'|enlarge|reduce|increase|incorporat|install|modify|vary|convert|move|shift)', re.I)

CHANGE = re.compile(
    r'\b(replac\w*|introduc\w*|append\w*|substitut\w*|swap\w*|exchang\w*|extend\w*|shorten\w*'
    r'|homolog\w*|cyclis\w*|cycliz\w*|ring[- ]clos\w*|methylat\w*|demethylat\w*|alkylat\w*'
    r'|acylat\w*|fluorinat\w*|halogenat\w*|invert\w*|epimeris\w*|rigidif\w*|constrain\w*'
    r'|bioisoster\w*|isoster\w*|scaffold hop\w*|truncat\w*|enlarg\w*|install\w*|incorporat\w*'
    r'|modif\w*|conver\w*|deriv\w*|analogu\w*|linker|side[- ]chain|substituent)\b', re.I)

OBJECTIVE = re.compile(
    r'\b(potenc\w*|activit\w*|affinit\w*|selectiv\w*|solubilit\w*|permeabilit\w*|stabilit\w*'
    r'|metabol\w*|clearance|half[- ]life|exposure|bioavailab\w*|pK[ai]|lipophilic\w*|logP'
    r'|logD|hERG|CYP\w*|P[- ]?gp|efflux|toxicit\w*|hydrogen[- ]bond\w*|H[- ]bond\w*'
    r'|hydrophob\w*|steric\w*|electrostat\w*|pocket|cleft|subsite|S\d\b|residue|interact\w*'
    r'|occupanc\w*|conformat\w*|binding mode|covalen\w*|reactivit\w*|PK\b)\b', re.I)

HYPOTHESIS = re.compile(
    r'\b(in order to|so as to|with the aim|aim\w* (?:to|at)|designed to|intend\w* to'
    r'|hypothesi\w*|postulat\w*|reason\w* that|expect\w*|anticipat\w*|predict\w*'
    r'|on the basis|based on|rational\w*|probe|explor\w*|investigat\w*|test\w* whether'
    r'|might|would|could|to improve|to increase|to reduce|to enhance|to avoid|to overcome'
    r'|to maintain|to retain|to achieve|to exploit|to fill|to mimic|to block)\b', re.I)

# the failure mode we are trying to stop collecting: a comparative result, no hypothesis
OUTCOME = re.compile(
    r'\b(\d+(?:\.\d+)?[- ]fold|more potent|less potent|better activit\w*|lower activit\w*'
    r'|higher activit\w*|limited activit\w*|improved|decreas\w*|increas\w*|drop\w* off'
    r'|most potent|least potent|IC50|EC50|\bKi\b|\bKd\b|showed|exhibit\w*|gave|yielded'
    r'|was found|turned out)\b', re.I)

STOP = set('a an the of to in on at for with and or but by from as is are was were be been '
           'being that this these those it its their there which who whom whose into onto '
           'than then so such not no nor if when while also both each other more most less '
           'least very much many some any all we our they them he she his her'.split())


def content_words(s):
    return [w for w in re.findall(r'[a-z][a-z0-9\-]{2,}', (s or '').lower()) if w not in STOP]


def grounded(sent, passage):
    """fraction of the sentence's content words present in the passage"""
    cw = content_words(sent)
    if not cw:
        return None
    hay = (passage or '').lower()
    return sum(1 for w in cw if w in hay) / len(cw)


def score(sent, passage=None):
    s = (sent or '').strip()
    if not s:
        return None
    words = s.split()
    complete = bool(FINITE.search(s) or IMPERATIVE.match(s)) and len(words) >= 5
    ch, ob = bool(CHANGE.search(s)), bool(OBJECTIVE.search(s))
    hy, oc = bool(HYPOTHESIS.search(s)), bool(OUTCOME.search(s))
    return dict(
        chars=len(s), words=len(words),
        complete_sentence=complete,
        names_change=ch, names_objective=ob, has_hypothesis=hy,
        # a comparative result with no hypothesis -- the "limited activity" shape
        outcome_shape=oc and not hy,
        briefable=complete and ch and ob,
        grounded=grounded(s, passage) if passage is not None else None,
    )


def summarise(name, rows):
    rows = [r for r in rows if r]
    if not rows:
        print(f'{name:18} (none)')
        return
    n = len(rows)

    def pc(k):
        return sum(1 for r in rows if r[k]) / n
    g = [r['grounded'] for r in rows if r.get('grounded') is not None]
    print(f'{name:18} {n:4} {st.median([r["words"] for r in rows]):7.0f} '
          f'{pc("complete_sentence"):11.1%} {pc("names_change"):9.1%} '
          f'{pc("names_objective"):11.1%} {pc("has_hypothesis"):11.1%} '
          f'{pc("outcome_shape"):12.1%} {pc("briefable"):10.1%} '
          + (f'{st.median(g):9.2f}' if g else '        -'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refined', required=True, help='dir of refine returns')
    ap.add_argument('--old', required=True, help='refine__OLD.json')
    ap.add_argument('--tasks', required=True, help='dir of refine task files (for passages)')
    ap.add_argument('--json-out')
    a = ap.parse_args()

    old = json.loads(Path(os.path.expanduser(a.old)).read_text())
    passages = {}
    for f in glob.glob(os.path.join(os.path.expanduser(a.tasks), 'rf__*.json')):
        for it in json.loads(Path(f).read_text())['items']:
            passages[it['item_id']] = it['passage']
    ref = {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(a.refined), '*.json'))):
        for k, v in (json.loads(Path(f).read_text()).get('refined') or {}).items():
            ref[k] = v

    ids = sorted(set(old) & set(ref))
    S = {'old_purpose': [], 'reason_verbatim': [], 'refined_intent': []}
    for i in ids:
        p = passages.get(i, '')
        S['old_purpose'].append(score(old[i].get('old_purpose'), p))
        S['reason_verbatim'].append(score(ref[i].get('reason_verbatim'), p))
        S['refined_intent'].append(score(ref[i].get('refined_intent'), p))

    print(f'{len(ids)} records with all three sentence types available\n')
    print(f'{"sentence type":18} {"n":>4} {"words":>7} {"complete":>11} {"change":>9} '
          f'{"objective":>11} {"hypoth":>11} {"outcome-only":>12} {"BRIEFABLE":>10} '
          f'{"grounded":>9}')
    print('-' * 112)
    for k in ('old_purpose', 'reason_verbatim', 'refined_intent'):
        summarise(k, S[k])

    print('\nCoverage (a null sentence is a refusal, not a failure):')
    for k in ('old_purpose', 'reason_verbatim', 'refined_intent'):
        nn = sum(1 for r in S[k] if r)
        print(f'  {k:18} non-null {nn}/{len(ids)} = {nn/len(ids):.1%}')

    print('\nYield per 100 records of BRIEFABLE sentences (coverage x briefable):')
    for k in ('old_purpose', 'reason_verbatim', 'refined_intent'):
        rows = [r for r in S[k] if r]
        b = sum(1 for r in rows if r['briefable'])
        print(f'  {k:18} {b}/{len(ids)} = {b/len(ids):.1%}')

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(
            {k: [r for r in v] for k, v in S.items()}, indent=1))
        print(f'\nwrote {a.json_out}')


if __name__ == '__main__':
    main()
