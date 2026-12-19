#!/usr/bin/env python3
"""ONE scorer for the v9.3 validation cohort. One definition per metric, in one place.

WHY THIS FILE EXISTS. The v9 campaign measured the same corpus with six separate scripts
(`aggregate_faithfulness.py`, `aggregate_leakage.py`, `aggregate_blind_repair.py`,
`score_agreement.py`, `measure_molecular_consistency.py`, `eligibility_waterfall.py`), each with
its own idea of what a verdict is, which fields to read and what the denominator is. Every
analysis defect in the audit's registry is a consequence of that: the same quantity was computed
twice, differently, and the disagreement was only caught when an independent count existed to
contradict it (E44). This module is the single definition of each metric, written so a reader can
see the definition next to the number.

THE RULES THIS FILE ENFORCES, each earned by a documented failure:

  * COVERAGE AND ACCURACY ARE NEVER ONE NUMBER. Identity is 84.5% coverage AND 92.3% accuracy;
    structure RESOLUTION is 99.7%. Three different quantities, confused before (E45).
    `coverage_accuracy()` returns a dict and has no scalar form.
  * JOINT ELIGIBILITY IS RECOMPUTED FROM NAMED FIELDS, with the definition inline, never copied
    from a summary file and never collected by pattern-matching verdict strings (E44).
  * A NULL REASONING LEVEL PASSES FAITHFULNESS VACUOUSLY. 18 of 100 pairs carry no reasoning and
    the contract permits exactly that (rule 10b). Scoring them as failures gave a spurious 33%.
  * COHERENCE IS PART OF JOINT ELIGIBILITY. A pair faithful to the paper but attached to a
    different transformation than the one it describes cannot train the task (E46.1).
  * WEIGHTED AND RAW, SIDE BY SIDE, always. The sample is stratified; raw is not a corpus rate.
  * CONFIDENCE INTERVALS ARE CLUSTERED BY PAPER. One episode contributed 200 pairs, 15.9% of the
    hypothesis-bearing pool (E46). An unclustered interval on this corpus is wrong, and until now
    nothing reported had intervals at all.
  * YIELD IS MEDIAN, MEAN AND TRIMMED MEAN. One paper contributes 225 pairs.
  * EPISODE COUNTS ARE NOT A YIELD OR AGREEMENT METRIC. Readers disagree 27% on episodes and 13%
    on pairs, and doc_13145 gave 15 vs 11 episodes with exactly 63 pairs both times (E42).
  * UNITS ARE CHECKED. Papers, episodes, pairs, levels, endpoints and items are different things;
    a ratio that mixes them is void (the 276-episodes-over-455-pairs error).
  * NO POOLED MULTI-TARGET R-SQUARED. Project metrics policy; this file computes no R2 at all.

Usage:
    python experiments/covalentformer/v9_3/score_all.py \
        --cohort 'data/v9_repr100/workspaces/*/out/*__a.json' \
        --validation data/v9_final_validation \
        [--json out.json] [--boot 2000]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import statistics
import sys

# --------------------------------------------------------------------------- units

UNITS = ('papers', 'episodes', 'pairs', 'levels', 'endpoints', 'items')


class UnitError(ValueError):
    """A ratio whose numerator and denominator count different things."""


class WeightError(ValueError):
    """A sampling-weighted figure asked for over rows that do not carry a usable weight.

    Raised rather than silently defaulting the weight to 1.0 or silently dropping the row. Both of
    those quietly change a reported corpus rate and leave no trace in the printed output; the v9
    aggregator printed "raw figures above stand" and carried on, which is an unmeasured path that
    can move a headline number without anyone noticing.
    """


class AbsenceError(ValueError):
    """An absent observation reached a metric that has no declared policy for absence."""


class Count(collections.namedtuple('Count', 'n unit')):
    """A count that remembers what it counts. Exists so a ratio can refuse to mix units."""

    def __new__(cls, n, unit):
        if unit not in UNITS:
            raise UnitError('unknown unit %r; one of %s' % (unit, list(UNITS)))
        return super().__new__(cls, int(n), unit)


def rate(num: Count, den: Count):
    """num/den, only when both count the SAME unit.

    Comparing 276 episodes against 455 pairs and drawing a conclusion from the gap is the defect
    this refuses: different denominators, so the comparison was void.
    """
    if not isinstance(num, Count) or not isinstance(den, Count):
        raise UnitError('rate() takes Count objects so the unit can be checked')
    if num.unit != den.unit:
        raise UnitError('cannot divide %s by %s -- different units, the ratio is void'
                        % (num.unit, den.unit))
    return (num.n / den.n) if den.n else float('nan')


# --------------------------------------------------------------------------- verdict vocabularies

#: Faithfulness verdicts that make a level DEFECTIVE. `unverifiable` is absence of evidence and is
#: deliberately not here; a null level is not in here either because it is never emitted as one.
BAD_FAITH = frozenset({'overstated', 'retrospective', 'unsupported', 'contradicted',
                       'extra_change', 'wrong_change', 'no_change', 'unresolvable'})
FAITH_LEVELS = ('objective', 'hypothesis', 'strategy', 'constraints')

#: Endpoint identity verdicts. These are the ONLY strings that are identity verdicts.
IDENTITY_VERDICTS = frozenset({'verified', 'contradicted', 'unverifiable', 'source_conflict'})

#: `stereo_class` values. These are ANNOTATIONS on a verdict, never verdicts themselves. Treating
#: them as verdicts failed 21 soundly annotated pairs and understated strict joint usability as
#: 45.5% when it is 49.6% (E44).
STEREO_ANNOTATIONS = frozenset({'match', 'representation', 'not_applicable',
                                'racemate_vs_enantiomer', 'contradicted'})

CONSISTENT = frozenset({'consistent', 'consistent_under_alternative'})
LEAK_CLASSES = ('product_revealing', 'informative_open', 'too_vague')


# --------------------------------------------------------------------------- absence policy
#: WHAT AN ABSENT OBSERVATION MEANS, per metric, decided once and tested once.
#:
#: The failure class this exists to kill: a missing verdict silently scoring as a pass. It is the
#: most dangerous defect available to this scorer, because the number it produces is high, looks
#: healthy, and is indistinguishable from a measured result. Every entry below is asserted in
#: tests/test_v9_3_scoring.py::TestAbsencePolicy -- where absence passes, the test asserts WHY;
#: where it does not, the test asserts that it fails.
ABSENCE_POLICY = {
    'faithfulness': {
        'absent_counts_as': 'PASS (vacuous)',
        'why': 'rule 10b permits recording a molecular comparison with no stated reason. A pair '
               'with no populated reasoning level has nothing to be unfaithful about. 18 of the '
               '100 validation pairs are exactly this; scoring them as failures gave a spurious '
               '33%. The pass is recorded as `faith_vacuous_pass` so it is never mistaken for a '
               'measured clean verdict, and `carries_reasoning` is tracked beside it.',
    },
    'coherence': {
        'absent_counts_as': 'PASS only when the pair carries no reasoning',
        'why': 'coherence is agreement between a rationale and the recorded transformation. With '
               'no rationale there is nothing to disagree -- vacuous, like faithfulness. With a '
               'rationale present and no coherence judgement the pair is UNMEASURED, and an '
               'unmeasured pair does not pass.',
    },
    'identity': {
        'absent_counts_as': 'FAIL (not verified)',
        'why': 'identity verification is a positive claim: this structure is the compound the '
               'paper calls that label. No verdict is no such claim. `both_verified` requires at '
               'least one endpoint verdict to exist and every one present to read `verified`. '
               'Absence of evidence is separately visible as `identity_unmeasured`, and feeds '
               'the PRACTICAL definition (not contradicted) rather than the strict one.',
    },
    'consistency': {
        'absent_counts_as': 'FAIL (not consistent)',
        'why': 'molecular consistency is a structural check that was either run or not. An absent '
               'verdict means the pair was never checked, which is not the same as checked and '
               'found consistent, and must not be counted as one.',
    },
    'leakage': {
        'absent_counts_as': 'PASS only when the pair carries no reasoning',
        'why': 'the leakage probe withholds the product and asks whether the REASONING reveals '
               'it. A pair with no reasoning has nothing to leak, so no judgement is the correct '
               'outcome and not a gap -- in the v9.3 cohort all 18 unjudged pairs are exactly '
               'the 18 that carry no reasoning. A reasoning-bearing pair with no leakage '
               'judgement is UNMEASURED: it is reported as `leak_unmeasured_with_reasoning` and '
               'is refused joint eligibility, because passing it would be a pass nobody measured.',
    },
}


# --------------------------------------------------------------------------- field readers
# Every reader below names the field it reads. None of them pattern-match values, and none of them
# walk a record recursively looking for things that "look like" verdicts. That is the E44 bug.

def level_text(v):
    """The text of a reasoning level, whatever shape the field takes.

    `objective` is a {text, quote} OBJECT, not a string. Treating it as a string returned '' for
    every populated level and therefore a false zero.
    """
    if v is None:
        return ''
    if isinstance(v, dict):
        return str(v.get('text') or '').strip()
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, list):
        return ' '.join(x for x in (level_text(y) for y in v) if x).strip()
    return ''


def pairs_of(episode):
    """The episode's molecular pairs. The field is `pair_changes`.

    Querying `pairs` returns nothing on every real record, which reads as a true zero rather than
    as a missing field. An episode that carries `pairs` and no `pair_changes` is a schema error and
    is raised, not silently counted as empty.
    """
    if not isinstance(episode, dict):
        return []
    if 'pair_changes' in episode:
        return episode.get('pair_changes') or []
    if 'pairs' in episode:
        raise KeyError("episode has `pairs` but not `pair_changes`; the v9 schema field is "
                       "`pair_changes` and reading `pairs` returns a false zero")
    return []


def faithfulness_levels(rec):
    """[(level_name, verdict)] for one faithfulness record, reading BOTH storage locations.

    The validator put objective/hypothesis/strategy inside `levels` but `constraints` in a
    TOP-LEVEL LIST, one entry per constraint item, because an episode may carry several. Reading
    only `levels` dropped all 29 constraint verdicts; since constraints carry 8 of the 12 defects
    in this cohort, the clean rate inflated from 89/100 to 96/100 (E44).
    """
    out = []
    lv = rec.get('levels') or {}
    if not isinstance(lv, dict):
        lv = {}
    for name in ('objective', 'hypothesis', 'strategy'):
        d = lv.get(name)
        v = d.get('verdict') if isinstance(d, dict) else d
        if v:
            out.append((name, str(v).strip().lower()))
    # constraints: the top-level list wins; `levels['constraints']` is read only as a fallback, so
    # a record that uses either shape is scored, and neither shape is double counted.
    cons = rec.get('constraints')
    if isinstance(cons, dict):
        cons = [cons]
    if not isinstance(cons, list):
        cons = []
    if not cons:
        d = lv.get('constraints')
        cons = [d] if isinstance(d, dict) else ([] if d is None else [{'verdict': d}])
    for c in cons:
        v = c.get('verdict') if isinstance(c, dict) else c
        if v:
            out.append(('constraints', str(v).strip().lower()))
    return out


def identity_endpoints(rec):
    """[(side, verdict)] for one identity record, from the NAMED `verdict` field only.

    `stereo_class` lives in the same record and takes values like `match`, `representation` and
    `not_applicable`. Those are stereochemistry annotations, not endpoint verdicts. Collecting
    every string in the record that looked like a verdict and requiring all of them to equal
    `verified` failed 21 perfectly good pairs (E44).
    """
    out = []
    for side in ('before', 'after'):
        d = rec.get(side)
        if not isinstance(d, dict):
            continue
        v = d.get('verdict')
        if not v:
            continue
        out.append((side, str(v).strip().lower()))
    return out


def leak_levels(rec):
    """[(level_name, classification)] for one leakage record, from `per_level`."""
    out = []
    pl = (rec or {}).get('per_level') or {}
    if not isinstance(pl, dict):
        return out
    for name in FAITH_LEVELS:
        d = pl.get(name)
        c = d.get('classification') if isinstance(d, dict) else d
        if c:
            out.append((name, str(c).strip().lower()))
    return out


# --------------------------------------------------------------------------- label / key lookup

def doc_key(x):
    """The bare document number, however the caller spells it.

    The answer key is keyed by bare number ('6690'); packets are named `doc_6690.json` and carry
    `doc_id: 6690`. Looking the key up by `doc_6690` resolved ZERO structures and shipped 82
    label-only items without a single error, because a miss is indistinguishable from a paper with
    no entries.
    """
    s = str(x if x is not None else '').strip()
    m = re.match(r'^doc[_\-]?(\d+)$', s, re.I)
    if m:
        return m.group(1)
    return s


def answer_key_entries(key, paper_id):
    """The answer key's label->entries mapping for `paper_id`, trying both spellings.

    Raises LookupError when the paper is genuinely absent, so a prefix mismatch cannot present as
    an empty paper.
    """
    for k in (doc_key(paper_id), str(paper_id), 'doc_%s' % doc_key(paper_id)):
        if k in key:
            return key[k]
    raise LookupError('no answer-key entry for %r (tried %r); a prefix mismatch returns ZERO '
                      'structures and looks exactly like a paper with no entries'
                      % (paper_id, doc_key(paper_id)))


def build_label_index(labels):
    """(exact, folded) maps for one paper's compound labels.

    Compound labels are CASE SENSITIVE. doc_16893 prints `7l` AND `7L` as different compounds with
    different structures; lower-casing the lookup gave `7L` the molecule of `7l` (E46.2). The
    folded map is a fallback only, and a folded key claimed by more than one distinct structure
    maps to None -- ambiguous, therefore unresolved, rather than resolved to an arbitrary winner.
    """
    exact, folded = {}, {}
    for lab, entries in (labels or {}).items():
        sm = [e.get('smiles') for e in (entries or []) if isinstance(e, dict) and e.get('smiles')]
        if not sm:
            continue
        exact[str(lab)] = sm[0]
        f = str(lab).strip().lower()
        if f in folded and folded[f] is not None and folded[f] != sm[0]:
            folded[f] = None            # two distinct structures claim this folded spelling
        elif f not in folded:
            folded[f] = sm[0]
    return exact, folded


def resolve_label(index, label):
    """Exact spelling first; the case-folded fallback only where nothing collides."""
    exact, folded = index
    k = str(label if label is not None else '')
    if k in exact:
        return exact[k]
    return folded.get(k.strip().lower())


# --------------------------------------------------------------------------- metrics

def coverage_accuracy(counts, verified='verified', wrong='contradicted'):
    """Coverage AND accuracy, separately and always both.

    coverage = (verified + contradicted) / all endpoints -- where evidence exists at all
    accuracy = verified / (verified + contradicted)      -- of those, the share that is right

    Reporting one number for identity is the defect: 84.5% coverage with 92.3% accuracy is not
    "identity is 84.5% correct", and neither is the 99.7% at which structures merely RESOLVE.
    There is deliberately no scalar return.
    """
    c = collections.Counter({k: int(v) for k, v in dict(counts).items()})
    total = sum(c.values())
    judged = c[verified] + c[wrong]
    return {
        'n_endpoints': total,
        'n_judged': judged,
        'n_verified': c[verified],
        'n_contradicted': c[wrong],
        'n_no_evidence': total - judged,
        'coverage': rate(Count(judged, 'endpoints'), Count(total, 'endpoints')),
        'accuracy': rate(Count(c[verified], 'endpoints'), Count(judged, 'endpoints')),
        'counts': dict(c),
        'definition': 'coverage=(verified+contradicted)/all; accuracy=verified/(verified+'
                      'contradicted). Never collapse these into one number.',
    }


def yield_stats(per_paper, unit='pairs', trim=0.1):
    """Median, mean AND trimmed mean of a per-paper yield. Never the mean alone.

    Mean alone reported 23.1 pairs/paper when the median was 16, because one paper contributed
    225. `unit='episodes'` is refused: episode segmentation is a presentation choice, readers
    disagree 27% on it against 13% on pairs, and doc_13145 gave 15 vs 11 episodes with exactly 63
    pairs both times (E42).
    """
    if unit == 'episodes':
        raise UnitError('episode count is not a yield metric: segmentation is a presentation '
                        'choice and readers disagree on it twice as much as on pairs (E42). '
                        'Count pairs.')
    if unit not in UNITS:
        raise UnitError('unknown unit %r' % unit)
    v = sorted(int(x) for x in per_paper)
    if not v:
        return {'unit': unit, 'n_papers': 0}
    k = int(len(v) * trim)
    core = v[k:len(v) - k] or v
    return {
        'unit': unit,
        'n_papers': len(v),
        'total': sum(v),
        'median': statistics.median(v),
        'mean': sum(v) / len(v),
        'trimmed_mean': sum(core) / len(core),
        'trim_fraction': trim,
        'min': v[0],
        'max': v[-1],
        'p90': v[min(len(v) - 1, int(0.9 * len(v)))],
        'top_contributor_share': v[-1] / sum(v) if sum(v) else 0.0,
        'definition': 'per-paper %s. Median and trimmed mean are reported beside the mean '
                      'because a single paper can dominate it.' % unit,
    }


def row_weight(it):
    """The sampling weight of one row, or a RAISE naming the row.

    A missing weight used to default to 1.0. That is the silent-fallback defect: the weighted
    figure then quietly becomes a blend of true weights and invented ones, it still prints as
    "weighted", and nothing in the output says which rows were invented. The sampling manifest
    promises `weight` (= 1/p_include) on every row (`weighting_is_mandatory`), so a row without one
    is a manifest defect and must stop the run.
    """
    w = it.get('weight') if isinstance(it, dict) else None
    try:
        w = float(w)
    except (TypeError, ValueError):
        raise WeightError(
            'row %r carries no usable sampling `weight` (got %r). A missing weight is NOT 1.0: '
            'defaulting it silently reweights the corpus estimate and prints as if measured. Fix '
            'the sampling manifest, or ask for the unweighted figure explicitly with '
            'unweighted=True / --unweighted.'
            % ((it.get('pair_uid') if isinstance(it, dict) else it), w))
    if not (w > 0):
        raise WeightError('row %r has sampling weight %r; a weight must be positive (=1/p_include)'
                          % (it.get('pair_uid'), w))
    return w


def rate_raw_and_weighted(items, pred, weight_of=None, unweighted=False):
    """A rate reported raw AND sampling-weighted, always both -- or explicitly neither.

    The validation sample is stratified with a floor of one per non-empty cell, so rare strata are
    deliberately over-represented and the raw mean is not a corpus estimate. `weight_of` reads
    `weight` (= 1/p_include) from the sampling manifest row and RAISES when a row has none.

    `unweighted=True` is the only way to get a figure with no corpus estimate attached, and it says
    so in the result (`weighted=None`, `unweighted=True`) rather than printing an unweighted number
    under a weighted label.
    """
    items = list(items)
    n = len(items)
    hits = [bool(pred(it)) for it in items]
    if unweighted:
        return {
            'n': n,
            'n_hits': sum(hits),
            'raw': (sum(hits) / n) if n else float('nan'),
            'weighted': None,
            'sum_weights': None,
            'unweighted': True,
            'definition': 'raw = hits/n over the drawn sample. NO corpus estimate is reported: '
                          'unweighted was requested EXPLICITLY. Raw is not a corpus rate.',
        }
    weight_of = weight_of or row_weight
    ws = [float(weight_of(it)) for it in items]
    sw = sum(ws)
    return {
        'n': n,
        'n_hits': sum(hits),
        'raw': (sum(hits) / n) if n else float('nan'),
        'weighted': (sum(w for w, h in zip(ws, hits) if h) / sw) if sw else float('nan'),
        'sum_weights': sw,
        'unweighted': False,
        'definition': 'raw = hits/n over the drawn sample; weighted = sum(w|hit)/sum(w) with '
                      'w=1/p_include from the sampling manifest. Raw is not a corpus rate.',
    }


def cluster_bootstrap_ci(items, statfn, cluster_of, n_boot=2000, alpha=0.05, seed=31415):
    """Percentile bootstrap CI, resampling PAPERS (clusters), not rows.

    Pairs inside one paper are not independent draws: one episode contributed 200 pairs, 15.9% of
    the hypothesis-bearing pool, and doc_16893 contributes 225 of 2,534 pairs in the cohort. An
    unclustered interval treats those as 225 independent observations and comes out far too
    narrow. Resampling clusters with replacement is the correction.
    """
    items = list(items)
    if not items:
        return {'point': float('nan'), 'lo': float('nan'), 'hi': float('nan'),
                'n': 0, 'n_clusters': 0, 'n_boot': 0, 'clustered': True}
    groups = collections.OrderedDict()
    for it in items:
        groups.setdefault(cluster_of(it), []).append(it)
    keys = list(groups)
    rng = random.Random(seed)
    point = statfn(items)
    draws = []
    for _ in range(n_boot):
        boot = []
        for _ in range(len(keys)):
            boot.extend(groups[keys[rng.randrange(len(keys))]])
        try:
            x = statfn(boot)
        except ZeroDivisionError:
            continue
        if x == x:                       # drop NaN
            draws.append(x)
    draws.sort()
    if not draws:
        return {'point': point, 'lo': float('nan'), 'hi': float('nan'), 'n': len(items),
                'n_clusters': len(keys), 'n_boot': 0, 'clustered': True}
    lo = draws[max(0, int((alpha / 2) * len(draws)) - 1)]
    hi = draws[min(len(draws) - 1, int((1 - alpha / 2) * len(draws)))]
    return {'point': point, 'lo': lo, 'hi': hi, 'n': len(items), 'n_clusters': len(keys),
            'n_boot': len(draws), 'alpha': alpha, 'clustered': True,
            'definition': 'percentile bootstrap over PAPERS; rows within a paper are not '
                          'independent draws.'}


# --------------------------------------------------------------------------- joint eligibility

def joint_eligibility(faith, ident, cons, leak):
    """Joint usability for one pair, recomputed from named fields with the definition inline.

    strict    = reasoning carries no defective level  (null levels pass VACUOUSLY, rule 10b)
                AND the reasoning is COHERENT with the recorded transformation
                AND both endpoints identity-VERIFIED
                AND the edit is molecularly consistent
                AND no reasoning level is product_revealing
    practical = the same, except identity need only be NOT CONTRADICTED -- an unverifiable
                endpoint is absence of evidence, not evidence of error.

    `carries_reasoning` is tracked separately because the primary learning task needs a rationale
    and a vacuous faithfulness pass does not supply one.

    EVERY ABSENT OBSERVATION HAS A DECLARED DECISION. See ABSENCE_POLICY at the top of this file:
    faithfulness and leakage pass vacuously on a pair with no reasoning and ONLY there; identity
    and consistency fail when unmeasured; a reasoning-bearing pair whose leakage or coherence was
    never judged is refused, because passing it would be a pass nobody measured. An absent verdict
    scoring as a pass is the defect this block exists to prevent.

    This is never copied from a summary file. Both of the day's aggregation bugs (E44) came from
    reading a shape instead of checking it; the definition lives here so it can be inspected.
    """
    faith, ident, cons, leak = (faith or {}), (ident or {}), (cons or {}), (leak or {})
    levels = faithfulness_levels(faith)
    defective = [(n, v) for n, v in levels if v in BAD_FAITH]
    carries_reasoning = bool(levels)

    # FAITHFULNESS, absent => PASS, vacuously (ABSENCE_POLICY['faithfulness']). Named, not
    # incidental: the pass is flagged so it can never be read as a measured clean verdict.
    faith_vacuous_pass = not carries_reasoning
    faith_clean = not defective

    # COHERENCE, absent => pass ONLY on a pair with no reasoning (ABSENCE_POLICY['coherence']).
    # With a rationale present and no judgement the pair is unmeasured, and unmeasured is not a
    # pass. `coherent is False` (or the string 'false') is a measured failure, as before.
    coherent = faith.get('coherent')
    coherence_scored = coherent is not None
    coherence_measured_bad = (coherent is False
                             or str(coherent).strip().lower() == 'false')
    coherence_unmeasured_with_reasoning = bool(carries_reasoning and not coherence_scored)
    coherence_ok = (not coherence_measured_bad) and not coherence_unmeasured_with_reasoning
    ok_faith = faith_clean and coherence_ok

    # IDENTITY, absent => FAIL (ABSENCE_POLICY['identity']). `bool(eps)` is the guard that makes
    # it so: with no endpoint verdict at all, `all(...)` over an empty list would be True and an
    # unverified pair would pass strict eligibility.
    eps = identity_endpoints(ident)
    identity_unmeasured = not eps
    both_verified = bool(eps) and all(v == 'verified' for _, v in eps)
    any_contradicted = any(v == 'contradicted' for _, v in eps)

    # CONSISTENCY, absent => FAIL (ABSENCE_POLICY['consistency']). An empty verdict string is not
    # in CONSISTENT, so absence fails; the flag makes that explicit rather than incidental.
    cv = str(cons.get('verdict') or '').strip().lower()
    consistency_unmeasured = not cv
    ok_cons = cv in CONSISTENT

    # LEAKAGE, absent => pass ONLY on a pair with no reasoning (ABSENCE_POLICY['leakage']).
    classes = leak_levels(leak)
    leak_scored = bool(classes)
    leak_product_revealing = any(c == 'product_revealing' for _, c in classes)
    leak_unmeasured_with_reasoning = bool(carries_reasoning and not leak_scored)
    leak_vacuous_pass = bool(not carries_reasoning and not leak_scored)
    ok_leak = (not leak_product_revealing) and not leak_unmeasured_with_reasoning

    strict = bool(ok_faith and both_verified and ok_cons and ok_leak)
    practical = bool(ok_faith and eps and not any_contradicted and ok_cons and ok_leak)
    return {
        'levels_scored': len(levels),
        'n_defective_levels': len(defective),
        'defective': defective,
        'carries_reasoning': carries_reasoning,
        'faith_clean': faith_clean,
        'faith_vacuous_pass': faith_vacuous_pass,
        'coherent': coherent,
        'coherence_ok': coherence_ok,
        'coherence_scored': coherence_scored,
        'coherence_unmeasured_with_reasoning': coherence_unmeasured_with_reasoning,
        'identity_both_verified': both_verified,
        'identity_any_contradicted': any_contradicted,
        'identity_unmeasured': identity_unmeasured,
        'identity_endpoints': eps,
        'consistency_verdict': cv or None,
        'consistency_ok': ok_cons,
        'consistency_unmeasured': consistency_unmeasured,
        'leak_product_revealing': leak_product_revealing,
        'leak_scored': leak_scored,
        'leak_unmeasured_with_reasoning': leak_unmeasured_with_reasoning,
        'leak_vacuous_pass': leak_vacuous_pass,
        'joint_strict': strict,
        'joint_practical': practical,
        'joint_strict_with_reasoning': bool(strict and carries_reasoning),
        'joint_practical_with_reasoning': bool(practical and carries_reasoning),
    }


# --------------------------------------------------------------------------- cohort / loading

def load_verdicts(path):
    """A verdict file, as {key: record}. Accepts both `{meta, verdicts}` and a bare mapping."""
    if not os.path.exists(path):
        return {}
    d = json.load(open(path))
    if isinstance(d, dict) and 'verdicts' in d and isinstance(d['verdicts'], dict):
        return d['verdicts']
    return d if isinstance(d, dict) else {}


def cohort_yield(pattern):
    """Per-paper pair and episode counts from the extraction output.

    Episodes are counted, and reported, as a descriptive fact about segmentation. They are NOT
    offered as a yield metric: `yield_stats(unit='episodes')` refuses.
    """
    per_paper_pairs, per_paper_eps = {}, {}
    for f in sorted(glob.glob(pattern)):
        pid = re.sub(r'__[ab]\.json$', '', os.path.basename(f))
        d = json.load(open(f))
        eps = d.get('episodes') or []
        per_paper_eps[pid] = len(eps)
        per_paper_pairs[pid] = sum(len(pairs_of(e)) for e in eps)
    return per_paper_pairs, per_paper_eps


def score_cohort(validation_dir, cohort_glob=None, n_boot=2000, unweighted=False):
    """Every metric for one cohort, each with one definition."""
    V = validation_dir
    sample = json.load(open(os.path.join(V, 'VALIDATION_SAMPLE.json')))
    F = load_verdicts(os.path.join(V, 'faithfulness_verdicts.json'))
    I = load_verdicts(os.path.join(V, 'identity_verdicts.json'))
    C = load_verdicts(os.path.join(V, 'consistency_verdicts.json'))
    L = load_verdicts(os.path.join(V, 'leakage_verdicts_v2.json')) \
        or load_verdicts(os.path.join(V, 'leakage_verdicts.json'))
    # leakage is keyed by withheld-product item id, mapped onto pair_uid by its task file
    lk = {}
    for tf in ('LEAKAGE_TASK_V2.json', 'LEAKAGE_TASK.json'):
        p = os.path.join(V, tf)
        if os.path.exists(p):
            for it in json.load(open(p)).get('items') or []:
                if L.get(it.get('item_id')) and it.get('pair_uid') not in lk:
                    lk[it['pair_uid']] = L[it['item_id']]
            break

    rows = []
    for s in sample['pairs']:
        uid = s['pair_uid']
        r = dict(s)
        r.update(joint_eligibility(F.get(uid), I.get(uid), C.get(uid), lk.get(uid)))
        rows.append(r)

    def r_and_w(pred, subset=None):
        return rate_raw_and_weighted([x for x in rows if subset is None or subset(x)], pred,
                                     unweighted=unweighted)

    def ci(pred, subset=None):
        sub = [x for x in rows if subset is None or subset(x)]
        return cluster_bootstrap_ci(
            sub, lambda it: (sum(1 for x in it if pred(x)) / len(it)) if it else float('nan'),
            lambda x: x.get('paper'), n_boot=n_boot)

    reasoning = lambda x: x['carries_reasoning']
    out = {
        'cohort': {'validation_dir': V, 'n_pairs_sampled': len(rows),
                   'n_papers_contributing': len({x.get('paper') for x in rows}),
                   'sample_meta': sample.get('meta', {})},
        'faithfulness': {
            'definition': 'a pair is clean when no POPULATED reasoning level is defective. A pair '
                          'with no populated level passes VACUOUSLY -- rule 10b permits recording '
                          'a molecular comparison with no stated reason, so a null level is '
                          'correct behaviour, not a defect.',
            'bad_verdicts': sorted(BAD_FAITH),
            'pairs_clean': r_and_w(lambda x: x['faith_clean']),
            'pairs_clean_ci': ci(lambda x: x['faith_clean']),
            'pairs_coherent': r_and_w(lambda x: x['coherence_ok']),
            'carries_reasoning': r_and_w(reasoning),
            'n_vacuous_passes': sum(1 for x in rows if not x['carries_reasoning']),
            'level_instances': _level_table(rows, F),
        },
        'absence': _absence_block(rows),
        'identity': _identity_block(rows, I, n_boot, unweighted=unweighted),
        'consistency': {
            'definition': 'verdict in %s on the recorded transformation.' % sorted(CONSISTENT),
            'ok': r_and_w(lambda x: x['consistency_ok']),
            'ok_ci': ci(lambda x: x['consistency_ok']),
            'n_scored': sum(1 for x in rows if x['consistency_verdict']),
        },
        'leakage': {
            'definition': 'product_revealing at ANY populated level, products withheld from the '
                          'validator.',
            'product_revealing': r_and_w(lambda x: x['leak_product_revealing']),
            'product_revealing_ci': ci(lambda x: x['leak_product_revealing']),
            'n_scored': sum(1 for x in rows if x['leak_scored']),
        },
        'joint': {
            'definition': joint_eligibility.__doc__.strip().split('\n\n')[1],
            'strict': r_and_w(lambda x: x['joint_strict']),
            'strict_ci': ci(lambda x: x['joint_strict']),
            'practical': r_and_w(lambda x: x['joint_practical']),
            'practical_ci': ci(lambda x: x['joint_practical']),
            'strict_with_reasoning': r_and_w(lambda x: x['joint_strict_with_reasoning']),
            'strict_with_reasoning_ci': ci(lambda x: x['joint_strict_with_reasoning']),
            'practical_with_reasoning': r_and_w(lambda x: x['joint_practical_with_reasoning']),
            'practical_with_reasoning_ci': ci(lambda x: x['joint_practical_with_reasoning']),
            'strict_among_reasoning_bearing': r_and_w(lambda x: x['joint_strict'], reasoning),
            'practical_among_reasoning_bearing': r_and_w(lambda x: x['joint_practical'], reasoning),
        },
        'rows': rows,
    }
    if cohort_glob:
        pp, pe = cohort_yield(cohort_glob)
        out['yield'] = {
            'pairs_per_paper': yield_stats(pp.values(), unit='pairs'),
            'episodes_per_paper_DESCRIPTIVE_ONLY': {
                'median': statistics.median(sorted(pe.values())) if pe else None,
                'mean': (sum(pe.values()) / len(pe)) if pe else None,
                'warning': 'episode counts are reported for description only. They are NOT a '
                           'yield or agreement metric (E42).',
            },
            'top_papers_by_pairs': sorted(pp.items(), key=lambda kv: -kv[1])[:5],
        }
    return out


def _absence_block(rows):
    """What was NOT observed, counted, beside the declared decision for each absence.

    This block exists so that a pass granted by absence is visible in the output. The dangerous
    version of this scorer is the one where 18 unjudged pairs quietly raise a headline and nothing
    on the page says how many observations the number rests on.
    """
    n_leak_gap = sum(1 for x in rows if x['leak_unmeasured_with_reasoning'])
    n_coh_gap = sum(1 for x in rows if x['coherence_unmeasured_with_reasoning'])
    return {
        'policy': ABSENCE_POLICY,
        'faith_vacuous_passes': sum(1 for x in rows if x['faith_vacuous_pass']),
        'leak_vacuous_passes': sum(1 for x in rows if x['leak_vacuous_pass']),
        'identity_unmeasured': sum(1 for x in rows if x['identity_unmeasured']),
        'consistency_unmeasured': sum(1 for x in rows if x['consistency_unmeasured']),
        'leak_unmeasured_with_reasoning': n_leak_gap,
        'coherence_unmeasured_with_reasoning': n_coh_gap,
        'unmeasured_pairs_refused': n_leak_gap + n_coh_gap,
        'note': 'a vacuous pass is a pair with nothing to judge (rule 10b) and is correct. An '
                'UNMEASURED pair carries reasoning that nobody judged; it is refused joint '
                'eligibility rather than passed. Both are counted here so neither is invisible.',
    }


def _level_table(rows, F):
    """Per-level faithfulness verdict counts, in LEVEL units, with the denominator named."""
    by = collections.Counter()
    for r in rows:
        for name, v in faithfulness_levels(F.get(r['pair_uid']) or {}):
            by[(name, v)] += 1
    tbl = {}
    for name in FAITH_LEVELS:
        n = sum(v for (a, _), v in by.items() if a == name)
        if not n:
            continue
        sup = by[(name, 'supported')]
        tbl[name] = {
            'unit': 'levels', 'n_level_instances': n, 'n_supported': sup,
            'supported_rate': rate(Count(sup, 'levels'), Count(n, 'levels')),
            'counts': {v: c for (a, v), c in by.items() if a == name},
        }
    tbl['_denominator'] = 'LEVEL INSTANCES, not pairs. A pair carries 0-4 of them; mixing the ' \
                          'two denominators voids the ratio.'
    return tbl


def _identity_block(rows, I, n_boot, unweighted=False):
    """Identity: coverage and accuracy separately, at endpoint level, plus the pair-level rate."""
    counts = collections.Counter()
    for r in rows:
        for _, v in identity_endpoints(I.get(r['pair_uid']) or {}):
            counts[v] += 1
    ca = coverage_accuracy(counts)
    both = cluster_bootstrap_ci(
        rows, lambda it: (sum(1 for x in it if x['identity_both_verified']) / len(it)) if it
        else float('nan'), lambda x: x.get('paper'), n_boot=n_boot)
    return {
        'definition': 'endpoint verdict read from the NAMED `verdict` field. `stereo_class` '
                      '(match / representation / not_applicable) is a stereochemistry annotation '
                      'and is NEVER an endpoint verdict (E44).',
        'endpoint_coverage_and_accuracy': ca,
        'pairs_both_endpoints_verified': rate_raw_and_weighted(
            rows, lambda x: x['identity_both_verified'], unweighted=unweighted),
        'pairs_both_endpoints_verified_ci': both,
        'pairs_any_contradicted': rate_raw_and_weighted(
            rows, lambda x: x['identity_any_contradicted'], unweighted=unweighted),
        'note': 'structure RESOLUTION (a SMILES exists for the label) is a different quantity '
                'again -- 99.7% corpus-wide -- and must not be quoted as identity verification.',
    }


# --------------------------------------------------------------------------- reporting

def _pct(x):
    return '  n/a' if x != x else '%5.1f%%' % (100 * x)


def _line(label, rw, ci=None):
    w = ('   UNWEIGHTED (requested)' if rw.get('weighted') is None
         else 'weighted %s' % _pct(rw['weighted']))
    s = '  %-42s raw %s   %s  (n=%d)' % (label, _pct(rw['raw']), w, rw['n'])
    if ci and ci.get('n_boot'):
        s += '\n  %-42s 95%% CI [%s, %s]  clustered by paper, %d papers' % (
            '', _pct(ci['lo']), _pct(ci['hi']), ci['n_clusters'])
    return s


def report(res):
    o = []
    c = res['cohort']
    o.append('=== v9.3 UNIFIED SCORING ===')
    o.append('%d pairs sampled from %d papers | %s'
             % (c['n_pairs_sampled'], c['n_papers_contributing'], c['validation_dir']))
    o.append('Every rate below is reported RAW and SAMPLING-WEIGHTED; every interval is a '
             'cluster bootstrap over PAPERS.')

    f = res['faithfulness']
    o.append('\n-- SCIENTIFIC FAITHFULNESS (unit: pairs) ---------------------------------')
    o.append('  %s' % f['definition'])
    o.append(_line('pairs with no defective level', f['pairs_clean'], f['pairs_clean_ci']))
    o.append('  %-42s %d (rule 10b: correct behaviour, not a defect)'
             % ('of which vacuous (no reasoning at all)', f['n_vacuous_passes']))
    o.append(_line('pairs coherent with their transformation', f['pairs_coherent']))
    o.append(_line('pairs carrying any reasoning', f['carries_reasoning']))
    o.append('  per level (unit: LEVEL INSTANCES, not pairs):')
    for k in FAITH_LEVELS:
        t = f['level_instances'].get(k)
        if t:
            o.append('    %-14s n=%-4d supported %s' % (k, t['n_level_instances'],
                                                        _pct(t['supported_rate'])))

    ab = res['absence']
    o.append('\n-- WHAT WAS NOT OBSERVED (absence policy) --------------------------------')
    o.append('  faithfulness vacuous passes (no reasoning at all)  %d   -- rule 10b, a PASS'
             % ab['faith_vacuous_passes'])
    o.append('  leakage vacuous passes (no reasoning to leak)      %d   -- a PASS, and only here'
             % ab['leak_vacuous_passes'])
    o.append('  identity unmeasured (no endpoint verdict)          %d   -- a FAIL, never verified'
             % ab['identity_unmeasured'])
    o.append('  consistency unmeasured (no verdict)               %d   -- a FAIL, never consistent'
             % ab['consistency_unmeasured'])
    o.append('  reasoning-bearing pairs with NO leakage judgement  %d   -- UNMEASURED, refused'
             % ab['leak_unmeasured_with_reasoning'])
    o.append('  reasoning-bearing pairs with NO coherence verdict  %d   -- UNMEASURED, refused'
             % ab['coherence_unmeasured_with_reasoning'])
    o.append('  %s' % ab['note'])

    i = res['identity']
    ca = i['endpoint_coverage_and_accuracy']
    o.append('\n-- MOLECULAR IDENTITY ----------------------------------------------------')
    o.append('  %s' % i['definition'])
    o.append('  COVERAGE  %s  (%d of %d endpoints carry evidence either way)'
             % (_pct(ca['coverage']), ca['n_judged'], ca['n_endpoints']))
    o.append('  ACCURACY  %s  (%d verified of %d judged)'
             % (_pct(ca['accuracy']), ca['n_verified'], ca['n_judged']))
    o.append('  (two numbers, never one: %s)' % i['note'])
    o.append(_line('pairs with both endpoints verified', i['pairs_both_endpoints_verified'],
                   i['pairs_both_endpoints_verified_ci']))
    o.append(_line('pairs with a contradicted endpoint', i['pairs_any_contradicted']))

    cn = res['consistency']
    o.append('\n-- MOLECULAR CONSISTENCY -------------------------------------------------')
    o.append('  %s' % cn['definition'])
    o.append(_line('consistent', cn['ok'], cn['ok_ci']))

    lk = res['leakage']
    o.append('\n-- STRUCTURE LEAKAGE -----------------------------------------------------')
    o.append('  %s' % lk['definition'])
    o.append(_line('product_revealing', lk['product_revealing'], lk['product_revealing_ci']))

    j = res['joint']
    o.append('\n-- JOINT USABILITY (recomputed from named fields) -------------------------')
    for ln in j['definition'].split('\n'):
        o.append('  %s' % ln.strip())
    o.append(_line('strict', j['strict'], j['strict_ci']))
    o.append(_line('strict AND carries reasoning', j['strict_with_reasoning'],
                   j['strict_with_reasoning_ci']))
    o.append(_line('practical', j['practical'], j['practical_ci']))
    o.append(_line('practical AND carries reasoning', j['practical_with_reasoning'],
                   j['practical_with_reasoning_ci']))
    o.append(_line('strict, among reasoning-bearing pairs only',
                   j['strict_among_reasoning_bearing']))
    o.append(_line('practical, among reasoning-bearing pairs only',
                   j['practical_among_reasoning_bearing']))

    y = res.get('yield')
    if y:
        p = y['pairs_per_paper']
        o.append('\n-- YIELD (unit: pairs per paper) -----------------------------------------')
        o.append('  median %.1f | mean %.2f | trimmed mean (%.0f%% each side) %.2f | max %d'
                 % (p['median'], p['mean'], 100 * p['trim_fraction'], p['trimmed_mean'], p['max']))
        o.append('  %d papers, %d pairs; the largest single paper is %.1f%% of all pairs.'
                 % (p['n_papers'], p['total'], 100 * p['top_contributor_share']))
        o.append('  top contributors: %s'
                 % ', '.join('%s=%d' % kv for kv in y['top_papers_by_pairs']))
        o.append('  %s' % y['episodes_per_paper_DESCRIPTIVE_ONLY']['warning'])
    o.append('\nNo pooled multi-target R-squared is computed anywhere in this file '
             '(project metrics policy).')
    return '\n'.join(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--validation', default='data/v9_final_validation',
                    help='directory holding VALIDATION_SAMPLE.json and the verdict files')
    ap.add_argument('--cohort', default='data/v9_repr100/workspaces/*/out/*__a.json',
                    help='glob of primary extraction output, for yield')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--json', default=None, help='also write the full result here')
    ap.add_argument('--unweighted', action='store_true',
                    help='report RAW rates only and say so. Without this flag a row missing its '
                         'sampling `weight` raises: a missing weight is never silently 1.0.')
    a = ap.parse_args(argv)
    res = score_cohort(a.validation, a.cohort, n_boot=a.boot, unweighted=a.unweighted)
    print(report(res))
    if a.json:
        dump = {k: v for k, v in res.items() if k != 'rows'}
        dump['rows'] = [{k: v for k, v in r.items() if k != 'defective'} for r in res['rows']]
        json.dump(dump, open(a.json, 'w'), indent=1, default=str)
        print('\nwrote %s' % a.json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
