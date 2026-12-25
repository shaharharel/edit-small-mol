#!/usr/bin/env python3
"""Downstream classification of `hypothesis_role`, from evidence, with provenance.

WHY THIS EXISTS
---------------
`hypothesis_role` says what a recorded hypothesis WAS to the chemists: the motivation for making
the compound, knowledge carried in from earlier work, an explanation offered after the numbers
came in, or background. It matters because a dataset that cannot separate a design motivation
from a post-hoc rationalisation cannot be used to train or evaluate design reasoning -- the
post-hoc rows leak the answer.

The field was NOT required in the dispatched 100-assignment package: the contract defines the
vocabulary and the checker validates the value, but neither requires the field to be present.
On the confirmation cohort it is present on 31 of 176 hypothesis-bearing episodes (17.6%).
The remaining 145 are classified here, downstream, because every one of them carries a verbatim
hypothesis quote -- the evidence survived even though the label did not.

WHAT THIS IS NOT
----------------
This does not re-extract, does not touch the frozen assignment, and does not overwrite an
extractor's own classification. An extractor label is kept verbatim in `role_original` and is
never replaced; `role_effective` prefers it over anything inferred here. Where this module's
own evidence is weak the answer is `unclear`, which is a value the contract already allows --
guessing a role would manufacture exactly the signal the field is supposed to carry.

THE RULES, AND WHAT THEY REST ON
--------------------------------
Each rule fires on the hypothesis quote and its surrounding sentence, and every decision records
which rule fired and the span that triggered it, so a reader can disagree with any single call.

  post_hoc_explanation    tense and deixis that can only follow a measurement: "this explains",
                          "is consistent with", "may account for", "presumably because", a result
                          noun ("the improved potency") as the SUBJECT of an explanatory verb.
  design_motivation       intent before synthesis: "to improve", "in order to", "we designed",
                          "was introduced to", "with the aim of", "prompted us to".
  prior_knowledge_applied an attribution to earlier work: a citation marker, "previously
                          reported", "it is known that", "based on the literature".
  background_only         states a fact about the target or series with no link to this change.
  unclear                 nothing fires, or two rules of opposite kind fire with equal weight.

A deliberate asymmetry: post_hoc evidence is tested FIRST and wins ties. Mislabelling a post-hoc
rationalisation as a design motivation puts a leaked answer into the training signal; the reverse
error only loses a row. The costs are not symmetric, so the rules are not either.

LIMITATION, STATED PLAINLY
--------------------------
These are lexical rules over one sentence of context. They were written against the v9.3
confirmation cohort and have NOT been validated against adjudicated human labels -- there are only
31 extractor-supplied roles in that cohort, too few to measure precision per class. Treat
`role_inferred` as a hypothesis about the row, carrying its own evidence, and NOT as ground truth.
`role_confidence` is a rule-strength ordinal, not a probability.
"""
import argparse, collections, csv, json, os, re, sys

RULES = [
    # (role, confidence, name, pattern)
    ('post_hoc_explanation', 'high', 'explains_result', re.compile(
        r'\b(this|these|the)\s+\w*\s*(result|observation|finding|increase|decrease|improvement|'
        r'loss|gain|difference)s?\b[^.]{0,60}\b(suggest|indicat|explain|reflect|consistent|'
        r'attribut|account)', re.I)),
    ('post_hoc_explanation', 'high', 'retrospective_marker', re.compile(
        r'\b(may|might|could|likely|presumably|probably)\s+(be\s+)?(due to|explained|attributed|'
        r'account(ed)? for|responsible for)\b', re.I)),
    ('post_hoc_explanation', 'medium', 'consistent_with', re.compile(
        r'\b(is|are|was|were)\s+consistent with\b|\bin (line|agreement) with\b', re.I)),
    ('post_hoc_explanation', 'medium', 'observed_then_rationalised', re.compile(
        r'\b(observed|resulted in|led to|afforded|gave)\b[^.]{0,80}\b(suggest|imply|indicat)', re.I)),

    ('prior_knowledge_applied', 'high', 'citation_marker', re.compile(
        r'\[(\d{1,3})(\s*[,\-]\s*\d{1,3})*\]|\bref(s)?\.\s*\d|\bet al\.', re.I)),
    ('prior_knowledge_applied', 'high', 'previously_reported', re.compile(
        r'\b(previously|earlier|prior)\s+(reported|described|shown|demonstrated|found)\b|'
        r'\bit (is|has been) (well[- ])?(known|established|reported|shown)\b|'
        r'\bbased on (the )?(literature|previous|earlier|prior|reported)\b', re.I)),

    ('design_motivation', 'high', 'purpose_clause', re.compile(
        r'\b(in order to|with the (aim|goal|intention) of|so as to|was (designed|introduced|'
        r'incorporated|chosen|selected|made) to|were (designed|introduced|incorporated) to)\b', re.I)),
    ('design_motivation', 'high', 'we_designed', re.compile(
        r'\bwe (designed|sought|aimed|set out|hypothesi[sz]ed|reasoned|envisaged|targeted)\b|'
        r'\b(prompted|led) us to\b|\bour (design|strategy|approach) (was|aimed)\b', re.I)),
    ('design_motivation', 'medium', 'to_improve', re.compile(
        r'\bto (improve|increase|reduce|decrease|enhance|optimi[sz]e|minimi[sz]e|avoid|block|'
        r'prevent|maintain|retain|probe|explore|exploit|address|overcome)\b', re.I)),
    ('design_motivation', 'medium', 'strategy_noun', re.compile(
        r'\b(strategy|rationale|approach|hypothesis) (was|is) to\b|\breplacement .{0,30}(was|were) '
        r'(expected|anticipated|predicted)\b', re.I)),

    ('background_only', 'medium', 'target_fact', re.compile(
        r'\b(the (enzyme|receptor|protein|target|pocket|site)\b[^.]{0,80}\b(is|are|contains|'
        r'harbou?rs|features)\b)', re.I)),
]

#: post_hoc is tested first and wins a tie; see the module docstring for why the costs are not
#: symmetric. Order matters and is load-bearing, so it is stated once, here.
ROLE_PRIORITY = ['post_hoc_explanation', 'prior_knowledge_applied',
                 'design_motivation', 'background_only']
CONF_RANK = {'high': 2, 'medium': 1, 'low': 0}
VALID = set(ROLE_PRIORITY) | {'unclear'}


def context_for(quote, paper_text, window=240):
    """The quote plus surrounding characters, so a rule can see the sentence it sits in.

    A hypothesis quote is often a clause; the tense that reveals a post-hoc rationalisation
    frequently lives in the words either side of it.
    """
    if not quote or not paper_text:
        return quote or ''
    nq = re.sub(r'\s+', ' ', re.sub(r'-\s+', '', quote)).strip()
    nt = re.sub(r'\s+', ' ', re.sub(r'-\s+', '', paper_text))
    i = nt.find(nq[:80]) if len(nq) >= 80 else nt.find(nq)
    if i < 0:
        return nq
    return nt[max(0, i - window): i + len(nq) + window]


def classify(quote, context):
    """Return (role, confidence, [fired rules]). `unclear` when nothing fires or a tie."""
    hay = context or quote or ''
    if not hay.strip():
        return 'unclear', 'low', []
    fired = []
    for role, conf, name, pat in RULES:
        m = pat.search(hay)
        if m:
            fired.append(dict(role=role, confidence=conf, rule=name,
                              span=m.group(0)[:120]))
    if not fired:
        return 'unclear', 'low', []
    best = {}
    for f in fired:
        r = f['role']
        if r not in best or CONF_RANK[f['confidence']] > CONF_RANK[best[r]['confidence']]:
            best[r] = f
    # highest confidence wins; ties broken by ROLE_PRIORITY (post_hoc first, deliberately)
    top = max(CONF_RANK[f['confidence']] for f in best.values())
    cands = [r for r, f in best.items() if CONF_RANK[f['confidence']] == top]
    # a genuine conflict between an intent rule and a retrospective rule at equal strength is
    # NOT resolved by priority -- it is reported as unclear, because both readings are live.
    if 'post_hoc_explanation' in cands and 'design_motivation' in cands:
        return 'unclear', 'low', fired
    role = sorted(cands, key=lambda r: ROLE_PRIORITY.index(r))[0]
    return role, best[role]['confidence'], fired


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pairs', required=True, help='exported v9_2_all_pairs.csv')
    ap.add_argument('--tasks', required=True, help='packet dir, for paper_text context')
    ap.add_argument('--out', required=True, help='output JSON')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs, encoding='utf-8')))
    if not rows:
        sys.exit('no rows in %s' % a.pairs)

    text = {}
    for pid in {r['paper_id'] for r in rows}:
        p = os.path.join(a.tasks, '%s.json' % pid)
        if os.path.exists(p):
            try:
                text[pid] = json.load(open(p, encoding='utf-8')).get('paper_text', '')
            except Exception:
                text[pid] = ''

    out, stats = [], collections.Counter()
    # one decision per EPISODE (the field lives on the episode), applied to its rows
    seen = {}
    for r in rows:
        ht = (r.get('hypothesis_text') or '').strip()
        if not ht:
            stats['rows_without_a_hypothesis'] += 1
            continue
        key = (r['paper_id'], r['episode_id'])
        orig = (r.get('hypothesis_role') or '').strip()
        # ROLE IS NOT ALWAYS UNIFORM WITHIN AN EPISODE (fixed v93-d5k).
        # The episode decision used to be cached on the FIRST row seen: a first row carrying an
        # extractor role cached `role_inferred=None` for the whole episode, and any LATER row of
        # that episode without a role of its own then produced `eff = None` and tripped
        # `assert eff in VALID` with 'bad role None'.
        #
        # Measured over the corpora, per episode carrying a hypothesis:
        #   GPT-3K     batch_1: 658 episodes, 0 whose rows disagree on hypothesis_role.
        #   CLAUDE-2K  5,046 episodes, 265 whose rows disagree, of which 7 mix a set role with
        #              a blank one. Those 7 are the crash; the other 258 carry two different
        #              non-blank roles and never reached the assert.
        # So the latent defect existed in the 3k path too and simply never fired there.
        #
        # The fix computes the inferred role WHEN IT IS NEEDED rather than only when the first
        # row of an episode happens to lack a role. A blank row is classified downstream and
        # marked `inferred_downstream_v1`; it does NOT inherit a sibling row's extractor label,
        # because 258 episodes show the extractor's own label is not always constant within an
        # episode and attributing one row's label to another would be exactly the silent
        # correction this pipeline refuses to make. `role_original` stays verbatim throughout
        # and nothing an extractor wrote is overwritten.
        if key not in seen:
            seen[key] = dict(role_inferred=None, role_confidence=None, rules=[],
                             provenance=None)
            if orig:
                stats['episodes_with_extractor_role'] += 1
        d = seen[key]
        if not orig and d['role_inferred'] is None:
            ctx = context_for(r.get('hypothesis_quote') or ht, text.get(r['paper_id'], ''))
            role, conf, fired = classify(r.get('hypothesis_quote') or ht, ctx)
            d.update(role_inferred=role, role_confidence=conf, rules=fired,
                     provenance='inferred_downstream_v1')
            stats['episodes_classified_here'] += 1
            stats['inferred__%s' % role] += 1
            stats['confidence__%s' % conf] += 1
            if stats['episodes_with_extractor_role'] and orig == '':
                pass
        eff = orig if orig else d['role_inferred']
        assert eff in VALID, 'bad role %r' % eff
        if orig:
            stats['rows_with_extractor_role'] += 1
        else:
            stats['rows_inferred_here'] += 1
        out.append(dict(
            pair_uid=r.get('pair_uid'), paper_id=r['paper_id'], episode_id=r['episode_id'],
            role_original=orig or None,            # NEVER overwritten
            role_inferred=d['role_inferred'],
            role_effective=eff,                    # extractor's label wins where it exists
            role_confidence=d['role_confidence'],
            # provenance is per ROW, not per episode: within one episode some rows can carry an
            # extractor label and others be classified here, and a single episode-level token
            # would mislabel the provenance of whichever kind it did not describe.
            role_provenance=('extractor' if orig else d['provenance']),
            evidence=d['rules'],
            hypothesis_quote=(r.get('hypothesis_quote') or '')[:400],
        ))
        stats['rows_emitted'] += 1

    json.dump(dict(stats=dict(sorted(stats.items())), records=out),
              open(a.out, 'w', encoding='utf-8'), indent=1)

    n_ep = stats['episodes_with_extractor_role'] + stats['episodes_classified_here']
    print('hypothesis-bearing episodes        %d' % n_ep)
    print('  carried an extractor role        %d  (kept verbatim, never overwritten)'
          % stats['episodes_with_extractor_role'])
    print('  classified downstream here       %d' % stats['episodes_classified_here'])
    print()
    for k in sorted(stats):
        if k.startswith('inferred__'):
            print('    %-34s %d' % (k.replace('inferred__', ''), stats[k]))
    print()
    for k in ('high', 'medium', 'low'):
        if stats.get('confidence__%s' % k):
            print('    confidence %-8s %d' % (k, stats['confidence__%s' % k]))
    print()
    print('rows emitted                       %d' % stats['rows_emitted'])
    print('written -> %s' % a.out)


if __name__ == '__main__':
    main()
