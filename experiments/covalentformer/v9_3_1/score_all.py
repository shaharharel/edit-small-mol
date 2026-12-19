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
  * THREE VIEWS, NEVER A SILENT FILTER (defect F5). Until 2026-12-19 this file mentioned neither
    the quarantine nor the correction layer, so every quality figure it printed was over the
    UNCORRECTED cohort: a pair whose molecular identity is KNOWN to be contradicted counted toward
    validated yield. The fix is not a filter -- a filter replaces one unlabelled number with
    another. RAW, CORRECTED and QUARANTINED are reported side by side, by SCOPE (scopes are not
    interchangeable; see CORRECTION_SCOPES), with the exclusion cost beside every figure.
  * OUTCOME RELIABILITY IS SCORED PER OUTCOME, AND ON ITS OWN LINE (Fix 2, v9.3.1). Extractors
    record `unit_suspect` / `value_suspect` on an INDIVIDUAL OUTCOME. The export dropped
    `unit_suspect` entirely (452 outcome rows / 315 pairs / 15 papers in the v9.2 cohort; 556 /
    379 / 10 in the v9.3 run) and this file never read either flag, so the 1000x-unit hazard the
    extractors faithfully recorded reached no metric. It is now scored, PER OUTCOME: a pair with
    one unreliable measurement and three reliable ones keeps its three. A pair is refused OUTCOME
    eligibility only when every outcome it has is flagged. The exclusion is its own reported line
    (`outcome_reliability`, `outcome_exclusion_cost`) and is NOT folded into joint_strict, so the
    frozen E46 figures stay reproducible and the new cost is readable beside them.
  * THE PRIMARY UNIT IS AUDITED USABLE PAIRS PER PAPER, paired WITHIN paper. A pair the quarantine
    removes and a pair a new version recovers both appear in a per-paper delta; neither appears in
    a matched-pair analysis, which is why matched pairs are supplementary here. No paper is
    screened on its baseline value, including a baseline of 0% or 100% (Amendment 5); the
    discordant-paper count is an OUTPUT.
  * A TARGET GETS ONE OF THREE WORDS: MET, MISSED or UNCERTAIN, read off the paper-clustered
    interval and not the point estimate. UNCERTAIN is a real outcome and is never a pass.

Usage:
    python experiments/covalentformer/v9_3/score_all.py \
        --cohort 'data/v9_repr100/workspaces/*/out/*__a.json' \
        --validation data/v9_final_validation \
        --corrections data/v9_3_applicability/correction_layer_report.json \
        [--json out.json] [--boot 2000] [--recovered recovered.json]

    `--no-corrections` restores the pre-F5 behaviour and prints a warning saying so.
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
#: `unverifiable` added 2026-12-20 with the contract's new stereo_class value. An auditor
#: reached for it rather than guess when the publication could not settle a centre, and
#: without it here the value falls through the annotation set entirely -- which is the
#: same absent-value defect the new enum exists to fix. Being IN this set means the token
#: is recognised vocabulary, not that the pair is sound: whether an unverifiable centre
#: makes a pair usable is decided by the usability tiers, not here.
STEREO_ANNOTATIONS = frozenset({'match', 'representation', 'not_applicable',
                                'racemate_vs_enantiomer', 'contradicted',
                                'unverifiable'})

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
    'outcome_reliability': {
        'absent_counts_as': 'NOT A FAILURE, and NOT a pass either -- counted separately',
        'why': 'FIX 2. `unit_suspect` / `value_suspect` are recorded by the extractor on an '
               'INDIVIDUAL OUTCOME, not on the pair. A pair with one unreliable measurement and '
               'three reliable ones keeps its three reliable ones, so the unit of exclusion is '
               'the OUTCOME: `n_outcomes_clean` is what a consumer may use. A pair is refused '
               'OUTCOME eligibility only when it has at least one outcome and EVERY outcome is '
               'flagged, because then nothing reliable is left. A pair with ZERO outcomes is '
               'neither clean nor suspect: rule 10b permits a molecular comparison with no '
               'measurement, so it is reported as `outcomes_absent` and is never counted as a '
               'suspect exclusion. A pair whose uid is not in the cohort at all is a JOIN '
               'FAILURE and raises (Fix 3), never a silent clean.',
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


# --------------------------------------------------------------------------- outcome reliability
# FIX 2. The extractor records the 1000x-unit hazard as `unit_suspect` on an individual outcome
# inside `pair_changes[].outcomes[]`. The export had no column for it (DictWriter is built with
# extrasaction='ignore', so the field vanished without a word) and this scorer never looked at it,
# so the hazard reached neither a reviewer nor a metric. MEASURED before the fix:
#   v9.2 repr100 cohort : unit_suspect 452 outcome rows / 315 pairs / 15 papers
#                         value_suspect 156 outcome rows / 136 pairs / 35 papers
#   v9.3 run cohort     : unit_suspect 556 / 379 / 10 ; value_suspect 51 / 49 / 16
# The exclusion is reported on its OWN lines (`outcome_reliability` below and the
# `outcome_exclusion_cost` block), never folded into joint_strict -- folding it in would replace
# one unlabelled number with another, which is the F5 defect.

SUSPECT_FLAGS = ('unit_suspect', 'value_suspect')


def _flag_true(v):
    return v is True or (isinstance(v, str) and v.strip().lower() == 'true')


def outcome_reliability(outcomes):
    """Per-OUTCOME reliability for one pair. The unit of exclusion is the outcome, not the pair.

    Returns counts and a per-outcome index of which flags fired, so a consumer can keep the clean
    measurements of a pair that also has a flagged one. `outcomes_absent` is a third state and is
    not a failure: 171 of the 3,021 v9.3 pairs record no measurement at all and rule 10b permits
    exactly that.
    """
    outs = list(outcomes or [])
    per = []
    for i, o in enumerate(outs):
        fl = [f for f in SUSPECT_FLAGS if _flag_true((o or {}).get(f))]
        per.append({'i': i, 'endpoint': (o or {}).get('endpoint'), 'flags': fl,
                    'clean': not fl})
    n_sus = sum(1 for x in per if x['flags'])
    return {
        'n_outcomes': len(outs),
        'n_outcomes_unit_suspect': sum(1 for x in per if 'unit_suspect' in x['flags']),
        'n_outcomes_value_suspect': sum(1 for x in per if 'value_suspect' in x['flags']),
        'n_outcomes_suspect_any': n_sus,
        'n_outcomes_clean': len(outs) - n_sus,
        'outcomes_absent': not outs,
        'per_outcome': per,
        # A pair is refused OUTCOME eligibility only when every outcome it has is flagged.
        'outcome_eligible': bool(outs) and (len(outs) - n_sus) > 0,
        'all_outcomes_suspect': bool(outs) and n_sus == len(outs),
        'mixed_suspect_and_clean': bool(n_sus and (len(outs) - n_sus)),
    }


PAIR_UID_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_\-]*/e\d+/p\d+')


def glob_search_dir(pattern):
    """The deepest wildcard-free directory of a glob: the directory it ACTUALLY searched.

    An error that names only the pattern leaves the reader guessing whether the directory exists;
    naming the directory it reached is the difference between a diagnosable failure and a
    mysterious one.
    """
    lit = re.split(r'[*?\[]', pattern or '', 1)[0]
    return lit if os.path.isdir(lit) else os.path.dirname(lit)


def load_outcome_flags(cohort_glob):
    """{pair_uid: outcome_reliability(...)} read from the extraction submissions themselves.

    The submissions are the source of truth; the export CSV is a derived artifact. Both are read
    in `tests/test_v9_3_1_flag_propagation.py` and asserted to agree token for token, which is how
    the three propagation hops (JSON -> export -> scoring) are each proven with a count.

    M-1 / M-2 (v9.3.1). THIS STAGE RAISES RATHER THAN RETURNING AN UNUSABLE RESULT, on both of the
    ways it could not reach its input:

      * a glob that matches NOTHING. It used to return `{}`, and `load_cohort_rows` guarded the
        join with `if O:`, so the whole outcome join was skipped and `joint_strict` was still
        printed -- 49/100, naming a source the run never reached.
      * a glob pointed at the UN-BRIDGED run layout (`out/<doc_id>.json`). The pid derivation
        strips only `__a.json` / `__b.json`, so every key came back as `doc_122084.json/e0/p0`
        with the extension ON THE KEY: 3,187 records, 0 of them joinable to the exported
        `doc_122084/e0/p0`, returned as though fine. Same family as the `doc_doc_36854` spelling
        defect that swept 0 of 100 papers and exited 0.

    The key shape is asserted HERE, where the key is built, not left for a downstream join to
    notice -- a downstream join only notices when a validation sample is in play.
    """
    files = sorted(glob.glob(cohort_glob or ''))
    if not files:
        d = glob_search_dir(cohort_glob)
        raise AssertionError(
            'INTEGRITY: the outcome sweep reached 0 submissions. glob=%r; directory searched=%r '
            '(exists=%s). A glob that matches nothing is an UNREACHABLE INPUT, not a cohort that '
            'happens to carry no outcomes: every pair would score as unflagged while '
            'joint_strict was still reported against a source the run never read. If outcomes '
            'are genuinely not measured, request it explicitly '
            '(load_cohort_rows(..., outcomes_not_measured=True), or --outcomes-not-measured).'
            % (cohort_glob, d, os.path.isdir(d)))
    out = {}
    for f in files:
        pid = re.sub(r'__[ab]\.json$', '', os.path.basename(f))
        d = json.load(open(f))
        for ei, ep in enumerate(d.get('episodes') or []):
            for pj, p in enumerate(pairs_of(ep)):
                uid = '%s/e%d/p%d' % (pid, ei, pj)
                if not PAIR_UID_RE.fullmatch(uid):
                    raise AssertionError(
                        'INTEGRITY: the outcome sweep derived the MALFORMED pair_uid %r from %r. '
                        'The paper id %r is not a bare doc id: the un-bridged run layout writes '
                        'out/<doc_id>.json, so the `.json` stays ON THE KEY and every record '
                        'built from it joins to NOTHING downstream while this function reports '
                        'success. Bridge the layout first -- '
                        'experiments/covalentformer/v9_3/collect_run_cohort.py writes '
                        'out/<doc_id>__a.json -- and point the cohort glob at what it wrote.'
                        % (uid, f, pid))
                out[uid] = outcome_reliability(p.get('outcomes'))
    _require_nonempty(out, 'outcome flags from %d submission(s) matching %r (the files were '
                           'reached but carry no pair at all)' % (len(files), cohort_glob))
    return out


def load_outcome_flags_from_csv(path):
    """The same block, rebuilt from the EXPORT, to prove the export hop carries the flags.

    Reads the per-outcome columns Fix 2 restored, splitting on the ' || ' the exporter joins with.
    """
    import csv as _csv
    out = {}
    with open(path, encoding='utf-8') as fh:
        rd = _csv.DictReader(fh)
        need = ['pair_uid', 'n_outcomes', 'endpoints', 'outcome_unit_suspect',
                'outcome_value_suspect']
        for row in rd:
            if not out:
                missing = [c for c in need if c not in row]
                if missing:
                    raise AssertionError(
                        'INTEGRITY: export %s lacks the per-outcome reliability columns %s. '
                        'This is the Fix 2 defect: the flags were detected and dropped.'
                        % (path, missing))
            n = int(row['n_outcomes'] or 0)
            split = lambda c: ([t.strip() for t in row[c].split('||')] if n else [])
            u, v, e = split('outcome_unit_suspect'), split('outcome_value_suspect'), split('endpoints')
            per = []
            for i in range(n):
                fl = []
                if i < len(u) and u[i].lower() == 'true':
                    fl.append('unit_suspect')
                if i < len(v) and v[i].lower() == 'true':
                    fl.append('value_suspect')
                per.append({'i': i, 'endpoint': (e[i] if i < len(e) else None), 'flags': fl,
                            'clean': not fl})
            n_sus = sum(1 for x in per if x['flags'])
            out[row['pair_uid']] = {
                'n_outcomes': n,
                'n_outcomes_unit_suspect': sum(1 for x in per if 'unit_suspect' in x['flags']),
                'n_outcomes_value_suspect': sum(1 for x in per if 'value_suspect' in x['flags']),
                'n_outcomes_suspect_any': n_sus, 'n_outcomes_clean': n - n_sus,
                'outcomes_absent': not n, 'per_outcome': per,
                'outcome_eligible': bool(n) and (n - n_sus) > 0,
                'all_outcomes_suspect': bool(n) and n_sus == n,
                'mixed_suspect_and_clean': bool(n_sus and (n - n_sus)),
            }
    return out


# --------------------------------------------------------------------------- joint eligibility

def joint_eligibility(faith, ident, cons, leak, outc=None):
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

    OUTCOME RELIABILITY (Fix 2) is a SEPARATE AXIS, deliberately. `joint_strict` and
    `joint_practical` keep their published definitions so the frozen E46 figures remain
    reproducible; `joint_strict_outcome_usable` is the enforced tier, and the difference between
    the two IS the exclusion cost, reported on its own line. Folding the flags into joint_strict
    would replace one unlabelled number with another.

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
    # OUTCOME RELIABILITY, absent => NEITHER a pass nor a fail; counted on its own line.
    # `outc is None` means the pair was not joined to the cohort at all. That is a join failure,
    # not a clean pair, and `outcome_scored` records it so it can never read as a measured pass.
    outc = outc if isinstance(outc, dict) else None
    o_scored = outc is not None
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
    # ENFORCED tier: the same eligibility, AND at least one outcome left that is not flagged.
    # A pair that records no outcome at all cannot satisfy it -- there is no measurement to
    # train on -- but it is reported as `outcomes_absent`, never as a suspect exclusion.
    o_eligible = bool(outc and outc.get('outcome_eligible'))
    o_all_suspect = bool(outc and outc.get('all_outcomes_suspect'))
    o_absent = bool(outc and outc.get('outcomes_absent'))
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
        # --- Fix 2: outcome reliability, per outcome, on its own axis ---
        'outcome_scored': o_scored,
        'n_outcomes': (outc or {}).get('n_outcomes'),
        'n_outcomes_unit_suspect': (outc or {}).get('n_outcomes_unit_suspect'),
        'n_outcomes_value_suspect': (outc or {}).get('n_outcomes_value_suspect'),
        'n_outcomes_suspect_any': (outc or {}).get('n_outcomes_suspect_any'),
        'n_outcomes_clean': (outc or {}).get('n_outcomes_clean'),
        'outcomes_absent': o_absent,
        'outcome_eligible': o_eligible,
        'all_outcomes_suspect': o_all_suspect,
        'mixed_suspect_and_clean': bool(outc and outc.get('mixed_suspect_and_clean')),
        'joint_strict_outcome_usable': bool(strict and o_eligible),
        'joint_practical_outcome_usable': bool(practical and o_eligible),
        'excluded_by_outcome_flags': bool(strict and o_all_suspect),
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


def cohort_papers(cohort_glob):
    """The distinct paper ids a cohort glob reaches."""
    return {re.sub(r'__[ab]\.json$', '', os.path.basename(f))
            for f in glob.glob(cohort_glob or '')}


def declared_cohort_size(cohort_glob):
    """(n, path) as the cohort's OWN `SAMPLE.json` declares it, else (None, None).

    M-3. `collect_run_cohort.py` writes `SAMPLE.json` with `n` RIGHT BESIDE the records it
    collected, and nothing downstream ever read it: a 50-paper cohort loaded with no error and
    exported a plausible 1,476-row CSV while the declaration sitting next to the data said 100.
    A declared count beside the data it describes is the cheapest check available.
    """
    d = glob_search_dir(cohort_glob)
    for _ in range(4):
        p = os.path.join(d, 'SAMPLE.json')
        if os.path.isfile(p):
            try:
                sm = json.load(open(p))
            except ValueError:
                return None, p
            n = sm.get('n') if isinstance(sm, dict) else None
            return (n if isinstance(n, int) else None), p
        nd = os.path.dirname(d)
        if not nd or nd == d:
            break
        d = nd
    return None, None


def require_declared_cohort_size(cohort_glob, expect_papers=None):
    """M-3. A cohort must hold the number of papers it DECLARES it holds.

    The cardinality check used to be opt-in on every stage that could catch a lost paper
    (`--expect-papers`, default None), while the cohort shipped the answer in `SAMPLE.json`. It is
    now read by default. An explicit `expect_papers` overrides the declaration -- it is the
    stronger statement -- and when neither exists the result says UNCHECKED rather than passing.
    """
    found = cohort_papers(cohort_glob)
    n, src = declared_cohort_size(cohort_glob)
    want = expect_papers if expect_papers is not None else n
    who = ('--expect-papers' if expect_papers is not None else src)
    if want is not None and len(found) != want:
        raise AssertionError(
            'INTEGRITY: cohort glob %r reaches %d paper(s), but %s declares %d. A cohort that '
            'lost a paper still exports a plausible CSV and still scores a plausible rate, so '
            'the mismatch is fatal here and not a warning. Directory searched: %r.'
            % (cohort_glob, len(found), who, want, glob_search_dir(cohort_glob)))
    return {'n_papers_found': len(found), 'n_declared': n, 'declared_by': src,
            'expect_papers': expect_papers, 'asserted_against': who if want is not None else None,
            'asserted': want is not None,
            'why_not_asserted': (None if want is not None else
                                 'no SAMPLE.json carrying an integer `n` was found beside %r and '
                                 'no expect_papers was given: the cardinality is UNCHECKED and is '
                                 'reported as such, never as a pass.' % cohort_glob)}


def load_cohort_rows(validation_dir, cohort_glob=None, outcome_csv=None,
                     max_unjoined_pairs=0, outcomes_not_measured=False, expect_papers=None):
    """The scored rows, and the verdict tables behind them, loaded ONCE.

    Split out of `score_cohort` so the SAME rows can be scored over a subset -- the corrected and
    quarantined views -- without re-reading the verdict files. Two views built from two separate
    loads of the cohort could silently differ; one load and an explicit row subset cannot.
    """
    V = validation_dir
    # M-3: the cohort's declared cardinality, asserted BEFORE anything is measured.
    cardinality = require_declared_cohort_size(cohort_glob, expect_papers) if cohort_glob else None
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

    # FIX 2 hop 3: outcome reliability, joined by pair_uid from the extraction submissions (the
    # source of truth) or, with --outcome-csv, from the export, so the hop under test can be
    # chosen explicitly. FIX 3: the join must be COMPLETE. A pair_uid the cohort cannot supply is
    # an ERROR; before this, no outcome flag was read at all, so the join did not exist to fail.
    #
    # M-1 (v9.3.1): AN EMPTY OR UNREACHABLE OUTCOME SOURCE RAISES. This block used to read
    #   `if O:` -- so a `cohort_glob` matching nothing skipped the join check entirely and the
    #   run reported `joint_strict` 49/100 while NAMING A SOURCE IT NEVER READ. A published
    #   metric computed from an input that was never read is an invalid evaluation, not an
    #   inconvenience. Absence is now a REQUEST (`outcomes_not_measured`), never an inference
    #   from emptiness, and when it is requested every affected metric says so in the output.
    O, o_src = {}, None
    if outcomes_not_measured:
        if outcome_csv or cohort_glob:
            raise AssertionError(
                'INTEGRITY: outcomes_not_measured was requested together with an outcome source '
                '(cohort_glob=%r, outcome_csv=%r). "Not measured" is a statement about this run, '
                'not a fallback for a source that failed to load: name a source or disclaim one, '
                'not both.' % (cohort_glob, outcome_csv))
        o_src = 'NOT MEASURED -- requested explicitly (outcomes_not_measured)'
    elif outcome_csv:
        O, o_src = load_outcome_flags_from_csv(outcome_csv), 'export:%s' % outcome_csv
        _require_nonempty(O, 'outcome flags from the export %r (the file was read and yielded no '
                             'pair; a named source that reaches nothing is a broken input, not a '
                             'cohort without outcomes)' % outcome_csv)
    elif cohort_glob:
        O, o_src = load_outcome_flags(cohort_glob), 'cohort:%s' % cohort_glob
    else:
        o_src = 'NOT MEASURED -- no outcome source was named'
    join = None
    if O or cohort_glob or outcome_csv:
        join = _require_join([s['pair_uid'] for s in sample['pairs']], O.keys(),
                             'validation sample -> outcome flags',
                             max_missing=max_unjoined_pairs)

    rows = []
    for s in sample['pairs']:
        uid = s['pair_uid']
        r = dict(s)
        r.update(joint_eligibility(F.get(uid), I.get(uid), C.get(uid), lk.get(uid), O.get(uid)))
        rows.append(r)
    _require_nonempty(rows, 'scored cohort rows')
    return rows, {'validation_dir': V, 'sample': sample, 'F': F, 'I': I, 'C': C, 'leak': lk,
                  'outcomes': O, 'outcome_source': o_src, 'outcome_join': join,
                  'outcomes_not_measured': not O,
                  'cohort_cardinality': cardinality}


def score_cohort(validation_dir, cohort_glob=None, n_boot=2000, unweighted=False,
                 outcome_csv=None, outcomes_not_measured=False, expect_papers=None):
    """Every metric for one cohort, each with one definition.

    This is the RAW view: every retained pair, with no correction-layer exclusion applied. It is
    the figure the audit froze (E46) and it is reported beside, never instead of, the corrected
    and quarantined views -- see `score_views()`.
    """
    rows, ctx = load_cohort_rows(validation_dir, cohort_glob=cohort_glob,
                                 outcome_csv=outcome_csv,
                                 outcomes_not_measured=outcomes_not_measured,
                                 expect_papers=expect_papers)
    return score_rows(rows, ctx, cohort_glob=cohort_glob, n_boot=n_boot, unweighted=unweighted)


def score_rows(rows, ctx, cohort_glob=None, n_boot=2000, unweighted=False, view='raw',
               view_note=None):
    """Every metric over an EXPLICIT row set, so a view is a subset and never a second load."""
    V = ctx['validation_dir']
    sample = ctx['sample']
    F, I = ctx['F'], ctx['I']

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
                   'view': view, 'view_note': view_note or VIEW_NOTES.get(view),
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
        'outcome_reliability': _outcome_block(rows, ctx),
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
            # Fix 2: the ENFORCED tier, reported beside the published one, never replacing it.
            'strict_outcome_usable': r_and_w(lambda x: x['joint_strict_outcome_usable']),
            'strict_outcome_usable_ci': ci(lambda x: x['joint_strict_outcome_usable']),
            'practical_outcome_usable': r_and_w(lambda x: x['joint_practical_outcome_usable']),
            'practical_outcome_usable_ci': ci(lambda x: x['joint_practical_outcome_usable']),
            # M-1: the outcome tier carries its own measured-ness beside its value, so a tier
            # that collapses to 0 because nothing was read cannot be read as a tier that is 0.
            'outcome_tier_measured': bool(ctx.get('outcomes')),
            'outcome_tier_source': ctx.get('outcome_source'),
            'outcome_tier_definition':
                'joint_strict_outcome_usable = joint_strict AND the pair retains at least one '
                'outcome that no reliability flag touches. A pair with zero outcomes cannot '
                'satisfy it and is reported as outcomes_absent, NOT as a suspect exclusion.',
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


def _require_nonempty(obj, what, min_n=1):
    """FIX 3. An empty or zero-row output FAILS. There is no legitimate run of this scorer that
    scores nothing, so nothing means a broken input and must not be printed as a result."""
    if len(obj) < min_n:
        raise AssertionError('INTEGRITY: %s produced %d item(s), minimum %d. An empty output of '
                             'this stage is a broken input, not a finding.'
                             % (what, len(obj), min_n))
    return obj


def _require_join(left, right, what, max_missing=0):
    """FIX 3. Join completeness, with the misses NAMED. A pair the cohort cannot supply is an
    ERROR, not a silent default."""
    L, R = set(left), set(right)
    _require_nonempty(L, '%s: left side' % what)
    missing = sorted(L - R)
    if len(missing) > max_missing:
        # M-2: when NOTHING joins and the right side is not empty, the cause is almost always a
        # key SHAPE mismatch, not a missing record. Naming one key from each side turns a
        # mysterious 0/N into a diagnosable one (`doc_122084.json/e0/p0` vs `doc_122084/e0/p0`).
        shape = ''
        if R and not (L & R):
            shape = (' NOTHING joined while the right side holds %d key(s): this is a key SHAPE '
                     'mismatch, not a missing record. left example=%r  right example=%r'
                     % (len(R), sorted(L)[0], sorted(R)[0]))
        raise AssertionError(
            'INTEGRITY: %s joined %d/%d keys; %d unjoined (budget %d). Examples: %s%s'
            % (what, len(L & R), len(L), len(missing), max_missing, missing[:10], shape))
    return {'n_left': len(L), 'n_right': len(R), 'n_joined': len(L & R), 'missing': missing}


def _outcome_block(rows, ctx):
    """FIX 2, ON ITS OWN LINE. The reliability exclusion, never folded into another number.

    Every quantity here is per OUTCOME except where the name says pairs, because the unit of
    exclusion is the outcome. `pairs_mixed_suspect_and_clean` is the count the requirement turns
    on: those pairs keep their clean measurements and are NOT excluded.
    """
    scored = [x for x in rows if x.get('outcome_scored')]
    if not scored:
        return {'measured': False,
                'why': 'no outcome flags were joined; pass --cohort (submissions) or '
                       '--outcome-csv (export) so the hop is explicit. Absence is reported, '
                       'never scored as clean.',
                # M-1: the output SAYS it was not measured and names what was (not) read. An
                # empty source can no longer reach this branch by accident -- it raises -- so
                # this branch means the absence was requested.
                'outcomes_not_measured': True,
                'source': ctx.get('outcome_source'),
                'policy': ABSENCE_POLICY['outcome_reliability']}
    tot = lambda k: sum(x.get(k) or 0 for x in scored)
    n = lambda pred: sum(1 for x in scored if pred(x))
    return {
        'measured': True,
        'source': ctx.get('outcome_source'),
        'join': ctx.get('outcome_join'),
        'policy': ABSENCE_POLICY['outcome_reliability'],
        'definition': 'unit_suspect / value_suspect as recorded by the extractor on an '
                      'INDIVIDUAL OUTCOME. Flags are counted per outcome; a pair is refused '
                      'outcome eligibility only when EVERY outcome it has is flagged.',
        'n_pairs_scored': len(scored),
        'outcome_rows': tot('n_outcomes'),
        'outcome_rows_unit_suspect': tot('n_outcomes_unit_suspect'),
        'outcome_rows_value_suspect': tot('n_outcomes_value_suspect'),
        'outcome_rows_suspect_any': tot('n_outcomes_suspect_any'),
        'outcome_rows_clean': tot('n_outcomes_clean'),
        'pairs_with_a_unit_suspect_outcome': n(lambda x: x.get('n_outcomes_unit_suspect')),
        'pairs_with_a_value_suspect_outcome': n(lambda x: x.get('n_outcomes_value_suspect')),
        'pairs_with_any_suspect_outcome': n(lambda x: x.get('n_outcomes_suspect_any')),
        'pairs_all_outcomes_suspect': n(lambda x: x.get('all_outcomes_suspect')),
        'pairs_mixed_suspect_and_clean': n(lambda x: x.get('mixed_suspect_and_clean')),
        'pairs_outcomes_absent': n(lambda x: x.get('outcomes_absent')),
        'pairs_outcome_eligible': n(lambda x: x.get('outcome_eligible')),
        'retained_measurements_on_mixed_pairs': sum(
            x.get('n_outcomes_clean') or 0 for x in scored if x.get('mixed_suspect_and_clean')),
        'note': 'retained_measurements_on_mixed_pairs is the requirement made countable: that '
                'many reliable measurements sit on pairs that also carry a flagged one, and a '
                'pair-level roll-up would have discarded all of them.',
    }


def _outcome_exclusion_cost(rows):
    """The cost of ENFORCING the flags, as its own line: strict vs strict-and-outcome-usable."""
    scored = [x for x in rows if x.get('outcome_scored')]
    if not scored:
        return {'measured': False, 'why': 'no outcome flags joined'}
    s = sum(1 for x in scored if x['joint_strict'])
    su = sum(1 for x in scored if x['joint_strict_outcome_usable'])
    p = sum(1 for x in scored if x['joint_practical'])
    pu = sum(1 for x in scored if x['joint_practical_outcome_usable'])
    return {
        'measured': True,
        'definition': 'pairs that pass joint eligibility but retain no unflagged outcome, split '
                      'from pairs that pass but record no outcome at all. The two are different '
                      'and are never added together.',
        'n_pairs_scored': len(scored),
        'joint_strict': s,
        'joint_strict_outcome_usable': su,
        'strict_lost_to_all_outcomes_suspect': sum(
            1 for x in scored if x['joint_strict'] and x['all_outcomes_suspect']),
        'strict_lost_to_no_outcome_recorded': sum(
            1 for x in scored if x['joint_strict'] and x['outcomes_absent']),
        'joint_practical': p,
        'joint_practical_outcome_usable': pu,
        'practical_lost_to_all_outcomes_suspect': sum(
            1 for x in scored if x['joint_practical'] and x['all_outcomes_suspect']),
        'practical_lost_to_no_outcome_recorded': sum(
            1 for x in scored if x['joint_practical'] and x['outcomes_absent']),
    }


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


# --------------------------------------------------------------------------- views

#: WHAT EACH VIEW IS. Three views are reported, always, and no view is ever reported alone. The
#: defect this kills (F5, integration smoke test): `score_all.py` mentioned neither the quarantine
#: nor the correction layer, so every quality figure it printed was over the UNCORRECTED cohort --
#: a pair whose molecular identity is KNOWN to be contradicted still counted toward validated
#: yield. The fix is not a filter. A filter would have replaced one unlabelled number with another
#: unlabelled number, and the exclusion cost would be invisible.
VIEW_NOTES = {
    'raw': 'RAW: every retained pair, no correction-layer exclusion. These are the frozen E46 '
           'figures and they are reproduced exactly, so the corrected view can be read as a '
           'difference from something that was independently audited.',
    'corrected': 'CORRECTED: pairs the correction layer removes from primary training are '
                 'excluded, BY SCOPE. Scopes are not interchangeable -- see CORRECTION_SCOPES; '
                 'normalise_only and generation-only pairs are NOT removed from quality scoring.',
    'quarantined': 'QUARANTINED: the excluded set, scored on its own. This is the informative '
                   'view: if the quarantined pairs score like the retained ones, the quarantine '
                   'is not selecting for quality, and that is a finding, not a footnote.',
}


#: WHICH PACKET COHORT A FIGURE WAS EXTRACTED FROM. The repaired packets
#: (`data/v9_3_packets_repaired/tasks`) are a DIFFERENT cohort from the frozen v9.2 packets
#: (`data/v9_repr100/tasks`), and a quality figure does not carry its provenance in its value. The
#: audited 100-pair sample was extracted from the FROZEN packets; no v9.3 extraction exists yet,
#: so every figure in this file is a v9.2 figure and must be labelled one. Scoring a v9.3 run
#: against this file's output without recording which packets it came from is how the two sides of
#: a before/after comparison end up measured on different corpora.
PACKET_COHORTS = {
    'v9_2_frozen': 'data/v9_repr100/tasks',
    'v9_3_repaired': 'data/v9_3_packets_repaired/tasks',
}


def packet_provenance(packets=None):
    """Which packet cohort the scored extraction came from, recorded, never inferred."""
    pk = packets or PACKET_COHORTS['v9_2_frozen']
    known = {v: k for k, v in PACKET_COHORTS.items()}
    return {
        'packets': pk,
        'cohort': known.get(str(pk).rstrip('/'), 'UNDECLARED'),
        'known_cohorts': dict(PACKET_COHORTS),
        'note': 'the audited validation sample was extracted from the FROZEN v9.2 packets. A '
                'figure from the repaired packets is a different cohort and must be labelled as '
                'such before it is compared with anything here.',
    }


class ScopeError(ValueError):
    """A correction-layer scope string with no declared decision in this file.

    Raised rather than defaulted. A new scope silently treated as "keep" would admit pairs to the
    corrected view that the correction layer meant to remove, and a new scope silently treated as
    "drop" would delete good data; both print as a measured number. `correction_layer.py` is owned
    elsewhere and can add a scope, so an undeclared scope must stop the run.
    """


#: EVERY SCOPE, AND WHAT IT DOES, ONE ROW EACH. Collapsing these into a single boolean is the
#: error this table exists to prevent: `normalise_only` means the comparison is normalised and the
#: pair is KEPT, while `quarantine_pair` means the pair is gone from primary training. A boolean
#: cannot say both, and the counts differ by an order of magnitude (189 vs 16).
CORRECTION_SCOPES = {
    'quarantine_pair': {
        'removes_from_primary_training': True,
        'removes_from_quality_scoring': True,
        'undecided': False,
        'what_it_does': 'the pair leaves primary training: one endpoint identity is contradicted, '
                        'materially ambiguous (source_conflict), unresolvable by label, or the '
                        'paper sweep flagged the identity at tier STRONG. It is excluded from the '
                        'corrected quality view because a pair whose molecule is wrong cannot '
                        'evidence the quality of the corpus that keeps it.',
    },
    'exclude_from_primary_training': {
        'removes_from_primary_training': True,
        'removes_from_quality_scoring': True,
        'undecided': False,
        'what_it_does': 'BOTH endpoint identities are contradicted. Excluded from primary '
                        'training even where the local edit itself is preserved.',
    },
    'normalise_only': {
        'removes_from_primary_training': False,
        'removes_from_quality_scoring': False,
        'undecided': False,
        'what_it_does': 'the structures are normalised for COMPARISON only and the originals are '
                        'never overwritten (spurious tautomer edits). The pair stays in primary '
                        'training and STAYS IN QUALITY SCORING. Excluding it would be '
                        'over-exclusion dressed up as a correction.',
    },
    'quarantine_from_generation_training_only': {
        'removes_from_primary_training': False,
        'removes_from_quality_scoring': False,
        'undecided': False,
        'what_it_does': 'null edit under declared salt normalisation: the pair is withheld from '
                        'MOLECULAR-GENERATION training only. It is not removed from primary '
                        'training and not removed from quality scoring.',
    },
    'generation_only': {                      # short spelling, same decision
        'removes_from_primary_training': False,
        'removes_from_quality_scoring': False,
        'undecided': False,
        'what_it_does': 'alias of quarantine_from_generation_training_only.',
    },
    'review_queue': {
        'removes_from_primary_training': False,
        'removes_from_quality_scoring': False,
        'undecided': True,
        'what_it_does': 'UNDECIDED. Single-channel (formula-only) sweep evidence at tier REVIEW, '
                        'whose precision is 3 true of 8 hand-checked, so it never auto-excludes. '
                        'The pair is NOT removed, and its undecidedness is reported as a '
                        'sensitivity band rather than resolved by this scorer.',
    },
}


def scope_policy(scope):
    """The declared decision for one scope, or a RAISE naming the scope."""
    s = str(scope or '').strip()
    if s not in CORRECTION_SCOPES:
        raise ScopeError(
            'correction-layer scope %r has no declared decision in CORRECTION_SCOPES. It is NOT '
            'defaulted: treating an unknown scope as "keep" would admit pairs the correction '
            'layer meant to remove, and treating it as "drop" would delete good data. Declare it '
            '(removes_from_primary_training / removes_from_quality_scoring / undecided / '
            'what_it_does) and add a test.' % scope)
    return CORRECTION_SCOPES[s]


def load_corrections(path):
    """The correction layer's pair-level decisions, as {pair_uid: decision}.

    Reads `quarantine.decisions` from correction_layer_report.json. The file is produced by code
    owned elsewhere, so the shape is CHECKED rather than assumed: a report with no quarantine
    block raises instead of yielding an empty correction set, which would look exactly like a
    cohort with nothing to correct and would restore the F5 defect in silence.
    """
    if not path:
        return None
    if not os.path.exists(path):
        raise IOError('correction-layer report %r not found. Scoring without it reports the '
                      'UNCORRECTED cohort as if it were final, which is defect F5; pass '
                      '--no-corrections to say so explicitly.' % path)
    d = json.load(open(path))
    q = d.get('quarantine') if isinstance(d, dict) else None
    if not isinstance(q, dict) or 'decisions' not in q:
        raise KeyError('correction-layer report %r carries no `quarantine.decisions`; an empty '
                       'correction set is indistinguishable from a cohort with nothing to '
                       'correct' % path)
    by_uid = {}
    for dec in q.get('decisions') or []:
        uid = dec.get('pair_uid')
        if not uid:
            continue
        scope_policy(dec.get('scope'))        # raises on an undeclared scope, now, not later
        by_uid[uid] = dec
    return {
        'path': path,
        'layer_version': (d.get('meta') or {}).get('layer_version'),
        'n_pairs_considered': q.get('n_pairs_considered'),
        'n_pairs_with_any_record': q.get('n_pairs_with_any_record'),
        'scope_counts': q.get('scope_counts') or dict(
            collections.Counter(x['scope'] for x in by_uid.values())),
        'rule_hits': q.get('rule_hits') or {},
        'by_uid': by_uid,
    }


def annotate_corrections(rows, corrections):
    """Attach the correction-layer decision to every row, by SCOPE, in place.

    A row with no correction record is annotated explicitly (`correction_scope: None`) rather than
    left without the field, so a later consumer cannot mistake "never looked" for "clean".
    """
    by_uid = (corrections or {}).get('by_uid') or {}
    for r in rows:
        dec = by_uid.get(r.get('pair_uid'))
        if dec is None:
            r['correction_scope'] = None
            r['correction_reasons'] = []
            r['removed_from_primary_training'] = False
            r['excluded_from_quality_scoring'] = False
            r['correction_undecided'] = False
        else:
            pol = scope_policy(dec.get('scope'))
            r['correction_scope'] = str(dec.get('scope'))
            r['correction_reasons'] = list(dec.get('reasons') or [])
            r['removed_from_primary_training'] = bool(pol['removes_from_primary_training'])
            r['excluded_from_quality_scoring'] = bool(pol['removes_from_quality_scoring'])
            r['correction_undecided'] = bool(pol['undecided'])
    return rows


def _require_annotated(rows):
    for r in rows:
        if 'excluded_from_quality_scoring' not in r:
            raise AbsenceError(
                'row %r was never annotated with a correction-layer decision. Treating that as '
                '"not excluded" is the F5 defect: it would report the uncorrected cohort under a '
                'corrected label.' % r.get('pair_uid'))


def split_views(rows):
    """(retained, quarantined) by the DECLARED scope policy, never by a guessed boolean."""
    _require_annotated(rows)
    retained = [r for r in rows if not r['excluded_from_quality_scoring']]
    removed = [r for r in rows if r['excluded_from_quality_scoring']]
    return retained, removed


# --------------------------------------------------------------------------- targets

#: THE PRE-REGISTERED SCIENTIFIC TARGETS this file can measure, with the side that is GOOD.
#: Amendment 5: a target gets a point estimate, a paper-clustered interval and a verdict in
#: exactly one of three words. UNCERTAIN is a real outcome and is never presented as a pass.
#: Criteria 6-8 and 11 (agreement, applicability, cost) are NOT computed here and are listed as
#: not computed rather than quietly omitted.
TARGETS = {
    'faithfulness_levels_supported': {'target': 0.90, 'good': 'higher', 'unit': 'levels',
                                      'criterion': '1 scientific faithfulness'},
    'identity_accuracy': {'target': 0.95, 'good': 'higher', 'unit': 'endpoints',
                          'criterion': '2 molecular identity accuracy'},
    'identity_coverage': {'target': 0.80, 'good': 'higher', 'unit': 'endpoints',
                          'criterion': '3 molecular identity coverage'},
    'consistency': {'target': 0.92, 'good': 'higher', 'unit': 'pairs',
                    'criterion': '4 edit consistency'},
    'leakage_product_revealing_among_reasoning_bearing': {
        'target': 0.10, 'good': 'lower', 'unit': 'pairs',
        'criterion': '5 product leakage, denominator = REASONING-BEARING pairs (the 14.6% raw '
                     'figure). A pair with no reasoning has nothing to leak, so this denominator '
                     'is the defensible one -- but it is NOT the denominator the audit quoted '
                     'its 12.8% under, so both are reported.'},
    'leakage_product_revealing_all_pairs': {
        'target': 0.10, 'good': 'lower', 'unit': 'pairs',
        'criterion': '5 product leakage, denominator = ALL pairs (the 12.0% raw / 12.8% weighted '
                     'figure the audit quoted). Reported beside the reasoning-bearing '
                     'denominator because the pre-registration mixed the two and a single '
                     'number cannot say which it is.'},
}

TARGETS_NOT_COMPUTED_HERE = {
    '6 pair-selection agreement': 'experiments/covalentformer/v9/score_agreement.py',
    '7 direction agreement': 'experiments/covalentformer/v9/score_agreement.py',
    '8 rationale applicability': 'experiments/covalentformer/v9_3/sample_applicability_audit.py',
    '11 cost per paper': 'not a scorer output',
}


def target_verdict(lo, hi, target, good='higher'):
    """MET / MISSED / UNCERTAIN -- exactly one of three words, from the INTERVAL, not the point.

    UNCERTAIN is returned whenever the interval spans the target, including when the point
    estimate is comfortably on the good side. That is the honest verdict and it is not a pass.
    """
    if lo != lo or hi != hi:
        return 'UNCERTAIN'
    if good == 'higher':
        if lo >= target:
            return 'MET'
        if hi < target:
            return 'MISSED'
    elif good == 'lower':
        if hi <= target:
            return 'MET'
        if lo > target:
            return 'MISSED'
    else:
        raise ValueError('good must be "higher" or "lower", got %r' % good)
    return 'UNCERTAIN'


def _weighted_rate(items, pred, unweighted=False):
    if not items:
        return float('nan')
    if unweighted:
        return sum(1 for x in items if pred(x)) / len(items)
    ws = [row_weight(x) for x in items]
    sw = sum(ws)
    return (sum(w for w, x in zip(ws, items) if pred(x)) / sw) if sw else float('nan')


def _level_units(rows, F):
    """One row per LEVEL INSTANCE, carrying its paper and its pair's sampling weight."""
    out = []
    for r in rows:
        for name, v in faithfulness_levels(F.get(r['pair_uid']) or {}):
            out.append({'paper': r.get('paper'), 'level': name, 'verdict': v,
                        'weight': r.get('weight'), 'pair_uid': r.get('pair_uid')})
    return out


def _endpoint_units(rows, I):
    """One row per IDENTITY ENDPOINT, carrying its paper and its pair's sampling weight."""
    out = []
    for r in rows:
        for side, v in identity_endpoints(I.get(r['pair_uid']) or {}):
            out.append({'paper': r.get('paper'), 'side': side, 'verdict': v,
                        'weight': r.get('weight'), 'pair_uid': r.get('pair_uid')})
    return out


def targets_block(rows, ctx, n_boot=2000, unweighted=False):
    """Every measurable pre-registered target: point, paper-clustered CI, and one of three words.

    The interval is a cluster bootstrap over PAPERS in every view, including the quarantined one,
    where it is wide and says so rather than being omitted.
    """
    F, I = ctx['F'], ctx['I']
    levels = _level_units(rows, F)
    endpoints = _endpoint_units(rows, I)
    reasoning = [r for r in rows if r['carries_reasoning']]
    defs = [
        ('faithfulness_levels_supported', levels, lambda x: x['verdict'] == 'supported', None),
        ('identity_accuracy',
         [e for e in endpoints if e['verdict'] in ('verified', 'contradicted')],
         lambda x: x['verdict'] == 'verified', None),
        ('identity_coverage', endpoints,
         lambda x: x['verdict'] in ('verified', 'contradicted'), None),
        ('consistency', rows, lambda x: x['consistency_ok'], None),
        ('leakage_product_revealing_among_reasoning_bearing', reasoning,
         lambda x: x['leak_product_revealing'], None),
        ('leakage_product_revealing_all_pairs', rows,
         lambda x: x['leak_product_revealing'], None),
    ]
    out = {'_method': 'point = sampling-weighted rate (raw when --unweighted); interval = '
                      'percentile bootstrap over PAPERS; verdict from the INTERVAL, never the '
                      'point. MET = interval wholly on the good side, MISSED = wholly on the bad '
                      'side, UNCERTAIN = spans the target. UNCERTAIN is not a pass.',
           '_not_computed_here': TARGETS_NOT_COMPUTED_HERE}
    for name, items, pred, _ in defs:
        spec = TARGETS[name]
        ci = cluster_bootstrap_ci(items, lambda it: _weighted_rate(it, pred, unweighted),
                                  lambda x: x.get('paper'), n_boot=n_boot)
        out[name] = {
            'unit': spec['unit'], 'criterion': spec['criterion'],
            'target': spec['target'], 'good_side': spec['good'],
            'n_units': len(items),
            'point': ci['point'], 'ci_lo': ci['lo'], 'ci_hi': ci['hi'],
            'n_clusters': ci.get('n_clusters', 0),
            'verdict': target_verdict(ci['lo'], ci['hi'], spec['target'], spec['good']),
            'weighted': not unweighted,
        }
    return out


# --------------------------------------------------------------------------- exclusion cost

#: The metrics compared across views, by the path to their figure in a view result.
COST_METRICS = (
    ('faithfulness clean (pairs)', ('faithfulness', 'pairs_clean'), 'higher'),
    ('coherent with transformation', ('faithfulness', 'pairs_coherent'), 'higher'),
    ('carries reasoning', ('faithfulness', 'carries_reasoning'), 'higher'),
    ('identity both endpoints verified', ('identity', 'pairs_both_endpoints_verified'), 'higher'),
    ('identity any contradicted', ('identity', 'pairs_any_contradicted'), 'lower'),
    ('consistency', ('consistency', 'ok'), 'higher'),
    ('leakage product_revealing', ('leakage', 'product_revealing'), 'lower'),
    ('joint strict', ('joint', 'strict'), 'higher'),
    ('joint strict AND reasoning', ('joint', 'strict_with_reasoning'), 'higher'),
    ('joint practical', ('joint', 'practical'), 'higher'),
    ('joint practical AND reasoning', ('joint', 'practical_with_reasoning'), 'higher'),
)


def _figure(view, path):
    d = view
    for k in path:
        d = (d or {}).get(k) or {}
    if not d:
        return None
    return d.get('weighted') if d.get('weighted') is not None else d.get('raw')


def exclusion_cost(raw_view, corrected_view, rows, per_paper=None, cohort_cost=None):
    """What the correction costs: pairs removed, percentage points moved, and the yield cost.

    Amendment 4's rule: a corrected figure reported WITHOUT its cost is not a result. Every row
    here carries the number of pairs the exclusion removed beside the movement it produced, so a
    1.5pp "improvement" bought by deleting 12% of the corpus cannot read as an improvement.
    """
    _require_annotated(rows)
    removed = [r for r in rows if r['excluded_from_quality_scoring']]
    by_scope = collections.Counter(r['correction_scope'] for r in rows if r['correction_scope'])
    metrics = []
    for label, path, good in COST_METRICS:
        a, b = _figure(raw_view, path), _figure(corrected_view, path)
        if a is None or b is None:
            continue
        move = (b - a) if (a == a and b == b) else float('nan')
        metrics.append({
            'metric': label, 'good_side': good,
            'raw': a, 'corrected': b, 'delta_pp': 100 * move if move == move else float('nan'),
            'direction': ('no change' if (move == move and abs(move) < 1e-12)
                          else ('toward the good side' if ((move > 0) == (good == 'higher'))
                                else 'away from the good side')),
            'n_pairs_removed': len(removed),
        })
    return {
        'definition': 'raw view minus corrected view, on identical definitions and the same '
                      'loaded rows. Positive delta_pp = the corrected figure is higher.',
        'n_pairs_scored_raw': len(rows),
        'n_pairs_removed_from_quality_scoring': len(removed),
        'pct_pairs_removed': 100 * len(removed) / len(rows) if rows else float('nan'),
        'removed_by_scope': dict(collections.Counter(r['correction_scope'] for r in removed)),
        'recorded_by_scope_all': dict(by_scope),
        'kept_despite_a_record_by_scope': {
            k: v for k, v in by_scope.items()
            if not CORRECTION_SCOPES[k]['removes_from_quality_scoring']},
        'metrics': metrics,
        'per_paper_audited_yield': per_paper,
        'cohort_projection': cohort_cost,
        'amendment_4': 'a corrected figure without its exclusion cost is forbidden; both are '
                       'printed on the same page or neither is.',
    }


# --------------------------------------------------------------------------- per-paper pairing

def per_paper_usable_yield(rows, recovered=None, n_boot=2000):
    """The PRIMARY unit: independently audited, reasoning-bearing, USABLE examples per paper.

    Paired BY PAPER, not by matched pair. A pair the quarantine removes and a pair a new version
    recovers both land in the same per-paper delta, which a matched-pair analysis cannot see
    because a removed pair has no counterpart to match.

    AMENDMENT 5 IS ENFORCED HERE: every paper is computed, including papers whose raw value is 0
    or 100%. No paper is screened, excluded or down-weighted on its baseline value; the
    discordant-paper count is an OUTPUT below, never a filter applied above.

    `recovered` is an optional {paper: n_newly_recovered_usable_pairs}. When it is absent the
    recovery column is UNMEASURED and says so -- it is NOT zero.
    """
    _require_annotated(rows)
    usable = lambda r: bool(r.get('joint_strict_with_reasoning'))
    papers = sorted({r.get('paper') for r in rows})
    per = {}
    for p in papers:
        rs = [r for r in rows if r.get('paper') == p]
        kept = [r for r in rs if not r['excluded_from_quality_scoring']]
        n_raw = sum(1 for r in rs if usable(r))
        n_cor = sum(1 for r in kept if usable(r))
        rec = None if recovered is None else int((recovered or {}).get(p, 0))
        per[p] = {
            'n_audited_pairs': len(rs),
            'n_audited_after_quarantine': len(kept),
            'n_usable_raw': n_raw,
            'n_usable_corrected': n_cor,
            'n_usable_recovered': rec,
            'n_usable_corrected_plus_recovered': (n_cor if rec is None else n_cor + rec),
            'delta_usable': ((n_cor - n_raw) if rec is None else (n_cor + rec - n_raw)),
            'removed_pairs': [r['pair_uid'] for r in rs if r['excluded_from_quality_scoring']],
            'raw_value_extreme': n_raw in (0, len(rs)),
        }
    deltas = [v['delta_usable'] for v in per.values()]
    disc = [k for k, v in per.items() if v['delta_usable'] != 0]
    items = [{'paper': k, 'd': v['delta_usable']} for k, v in per.items()]
    ci = cluster_bootstrap_ci(items,
                              lambda it: (sum(x['d'] for x in it) / len(it)) if it
                              else float('nan'),
                              lambda x: x['paper'], n_boot=n_boot)
    return {
        'unit': 'independently audited, reasoning-bearing, usable pairs per paper',
        'definition': 'usable = joint_strict AND carries_reasoning, on the audited sample. Paired '
                      'WITHIN paper: corrected (+ recovered, when supplied) minus raw.',
        'n_papers': len(per),
        'n_papers_screened_out': 0,
        'screening_policy': 'NONE. Amendment 5: a baseline of 0%% or 100%% does not make a paper '
                            'uninformative. Every paper is computed; %d of %d sit at an extreme '
                            'raw value and all of them are included.'
                            % (sum(1 for v in per.values() if v['raw_value_extreme']), len(per)),
        'total_usable_raw': sum(v['n_usable_raw'] for v in per.values()),
        'total_usable_corrected': sum(v['n_usable_corrected'] for v in per.values()),
        'total_pairs_removed': sum(len(v['removed_pairs']) for v in per.values()),
        'numerator_vs_denominator': (
            'the movement in a corrected RATE decomposes into the usable pairs it loses '
            '(numerator) and the pairs it removes from the denominator. Both are printed: if the '
            'numerator is unchanged, the corrected rate rose ENTIRELY because the denominator '
            'shrank, and no usable example was gained.'),
        'mean_delta_per_paper': (sum(deltas) / len(deltas)) if deltas else float('nan'),
        'median_delta_per_paper': statistics.median(sorted(deltas)) if deltas else None,
        'mean_delta_ci': ci,
        'n_papers_discordant_OUTPUT': len(disc),
        'discordant_papers': sorted(disc),
        'recovery': ('UNMEASURED: no v9.3 recovery set was supplied. This is NOT zero; a recovered '
                     'pair cannot appear in a delta computed from the v9.2 audit alone.'
                     if recovered is None else
                     'supplied for %d papers' % len({k for k, v in (recovered or {}).items() if v})),
        'matched_pair_analysis': 'SUPPLEMENTARY. Available per row as `correction_scope` and the '
                                 'joint flags; the per-paper delta above is the primary unit.',
        'per_paper': per,
    }


def cohort_quarantine_yield(corrections, cohort_glob=None):
    """The quarantine's yield cost over the WHOLE cohort, per paper, measured where it can be.

    The removal count is MEASURED (every cohort pair carries a scope decision). The usable-pairs
    figure it implies is a PROJECTION and is labelled one: the usable RATE comes from the 100-pair
    audited sample, not from the 2,534 pairs this block counts.
    """
    if not corrections:
        return None
    removed_by_paper = collections.Counter()
    for dec in corrections['by_uid'].values():
        if scope_policy(dec.get('scope'))['removes_from_primary_training']:
            removed_by_paper[dec.get('paper')] += 1
    out = {
        'n_pairs_considered': corrections.get('n_pairs_considered'),
        'n_pairs_with_any_record': corrections.get('n_pairs_with_any_record'),
        'scope_counts': corrections.get('scope_counts'),
        'n_pairs_removed_from_primary_training': sum(removed_by_paper.values()),
        'n_papers_touched': len(removed_by_paper),
        'removed_per_paper': dict(removed_by_paper),
        'status': 'removal counts are MEASURED over the full cohort; any usable-pairs figure '
                  'derived from them is a PROJECTION using the audited sample rate.',
    }
    if cohort_glob:
        pp, _ = cohort_yield(cohort_glob)
        per = {}
        for pid, n in pp.items():
            rem = removed_by_paper.get(pid, 0)
            per[pid] = {'pairs': n, 'removed': rem, 'retained': n - rem}
        out['pairs_per_paper_before'] = yield_stats(pp.values(), unit='pairs')
        out['pairs_per_paper_after'] = yield_stats([v['retained'] for v in per.values()],
                                                   unit='pairs')
        out['mean_pairs_lost_per_paper'] = (sum(v['removed'] for v in per.values()) / len(per)
                                            if per else float('nan'))
        out['papers_losing_any_pair'] = sum(1 for v in per.values() if v['removed'])
        out['worst_papers'] = sorted(((k, v['removed'], v['pairs']) for k, v in per.items()),
                                     key=lambda t: -t[1])[:5]
    return out


# --------------------------------------------------------------------------- the three views

def score_views(validation_dir, cohort_glob=None, corrections_path=None, n_boot=2000,
                unweighted=False, recovered=None, packets=None, outcome_csv=None,
                outcomes_not_measured=False, expect_papers=None):
    """RAW, CORRECTED and QUARANTINED, on one loaded cohort, plus the exclusion cost.

    Never a silent filter. The three views are returned together and `report_views()` prints them
    together; there is no code path that returns a corrected figure on its own.
    """
    rows, ctx = load_cohort_rows(validation_dir, cohort_glob=cohort_glob,
                                 outcome_csv=outcome_csv,
                                 outcomes_not_measured=outcomes_not_measured,
                                 expect_papers=expect_papers)
    corr = load_corrections(corrections_path)
    annotate_corrections(rows, corr)
    retained, removed = split_views(rows)

    raw = score_rows(rows, ctx, cohort_glob=cohort_glob, n_boot=n_boot, unweighted=unweighted,
                     view='raw')
    corrected = score_rows(retained, ctx, cohort_glob=None, n_boot=n_boot, unweighted=unweighted,
                           view='corrected')
    quarantined = score_rows(removed, ctx, cohort_glob=None, n_boot=n_boot,
                             unweighted=unweighted, view='quarantined') if removed else None
    for name, v in (('raw', raw), ('corrected', corrected),
                    ('quarantined', quarantined)):
        if v is not None:
            v['targets'] = targets_block(v['rows'], ctx, n_boot=n_boot, unweighted=unweighted)
    per_paper = per_paper_usable_yield(rows, recovered=recovered, n_boot=n_boot)
    cost = exclusion_cost(raw, corrected, rows, per_paper=per_paper,
                          cohort_cost=cohort_quarantine_yield(corr, cohort_glob))
    return {
        'packet_provenance': packet_provenance(packets),
        'views': {'raw': raw, 'corrected': corrected, 'quarantined': quarantined},
        # Fix 2: its OWN line, beside the identity exclusion cost, never summed with it.
        'outcome_exclusion_cost': _outcome_exclusion_cost(rows),
        'outcome_source': ctx.get('outcome_source'),
        'view_notes': VIEW_NOTES,
        'correction_scopes': CORRECTION_SCOPES,
        'corrections': {k: v for k, v in (corr or {}).items() if k != 'by_uid'} if corr else None,
        'exclusion_cost': cost,
        'quarantined_view_is_empty': not removed,
        'guard': 'no code path admits a pair whose scope removes it from primary training to the '
                 'corrected view; asserted in tests/test_v9_3_scoring.py and mutation-tested.',
    }


def _targets_lines(t):
    o = ['  %s' % t['_method']]
    for name, spec in TARGETS.items():
        d = t.get(name)
        if not d:
            continue
        o.append('  %-46s %s  [%s, %s]  %s %s   -> %s'
                 % (name, _pct(d['point']), _pct(d['ci_lo']), _pct(d['ci_hi']),
                    '>=' if d['good_side'] == 'higher' else '<=', _pct(d['target']),
                    d['verdict']))
        o.append('  %-46s unit=%s n=%d, %d papers | criterion %s'
                 % ('', d['unit'], d['n_units'], d['n_clusters'], d['criterion']))
    o.append('  UNCERTAIN is a real outcome and is NOT a pass. Not computed here: %s'
             % ', '.join(sorted(t['_not_computed_here'])))
    return o


def report_views(res):
    """All three views, the scope table and the exclusion cost, in one printed block.

    There is deliberately no function that prints the corrected view alone.
    """
    o = ['', '#' * 78,
         '# v9.3 SCORING -- THREE VIEWS. Raw, corrected and quarantined are reported SEPARATELY,',
         '# with the exclusion cost. No view is a silent filter and none is reported alone.',
         '#' * 78, '',
         '-- CORRECTION-LAYER SCOPES (each scope stated, never collapsed to a boolean) -------']
    for k, v in CORRECTION_SCOPES.items():
        if v['what_it_does'].startswith('alias of'):
            o.append('  %-42s %s' % (k, v['what_it_does']))
            continue
        o.append('  %-42s primary-training: %-7s quality-scoring: %-7s %s'
                 % (k, 'REMOVED' if v['removes_from_primary_training'] else 'kept',
                    'EXCLUDED' if v['removes_from_quality_scoring'] else 'kept',
                    'UNDECIDED' if v['undecided'] else ''))
        o.append('  %-42s %s' % ('', v['what_it_does']))
    pv = res.get('packet_provenance') or {}
    if pv:
        o.append('  packet cohort: %s (%s). %s' % (pv['packets'], pv['cohort'], pv['note']))
    c = res.get('corrections')
    if c:
        o.append('  report: %s (layer %s) | scopes recorded: %s'
                 % (c.get('path'), c.get('layer_version'), c.get('scope_counts')))

    for name in ('raw', 'corrected', 'quarantined'):
        v = res['views'].get(name)
        o.append('')
        o.append('=' * 78)
        o.append('VIEW: %s' % name.upper())
        o.append('  %s' % VIEW_NOTES[name])
        o.append('=' * 78)
        if v is None:
            o.append('  NO PAIRS IN THIS VIEW. The audited sample contains no pair whose scope '
                     'removes it from primary training, so the quarantine cannot be evaluated on '
                     'this sample -- that is an ABSENCE of evidence about the quarantine, not '
                     'evidence that it is harmless.')
            continue
        o.append(report(v))
        o.append('')
        o.append('-- TARGETS (point, paper-clustered CI, one of three words) ----------------')
        o.extend(_targets_lines(v['targets']))

    k = res['exclusion_cost']
    o.append('')
    o.append('=' * 78)
    o.append('EXCLUSION COST  (Amendment 4: a corrected figure without its cost is not a result)')
    o.append('=' * 78)
    o.append('  pairs scored raw %d | removed from quality scoring %d (%.1f%%) | by scope %s'
             % (k['n_pairs_scored_raw'], k['n_pairs_removed_from_quality_scoring'],
                k['pct_pairs_removed'], k['removed_by_scope']))
    o.append('  kept DESPITE a correction record (scope does not exclude): %s'
             % (k['kept_despite_a_record_by_scope'] or '{}'))
    o.append('  %-38s %8s %10s %9s  %s' % ('metric', 'raw', 'corrected', 'delta pp', 'direction'))
    for m in k['metrics']:
        o.append('  %-38s %8s %10s %+9.2f  %s'
                 % (m['metric'], _pct(m['raw']), _pct(m['corrected']), m['delta_pp'],
                    m['direction']))
    pp = k.get('per_paper_audited_yield') or {}
    if pp:
        o.append('')
        o.append('-- PER-PAPER AUDITED USABLE YIELD (the PRIMARY unit; pairing is BY PAPER) --')
        o.append('  %s' % pp['definition'])
        o.append('  papers %d, screened out %d. %s'
                 % (pp['n_papers'], pp['n_papers_screened_out'], pp['screening_policy']))
        ci = pp['mean_delta_ci']
        o.append('  mean within-paper delta %+0.4f usable pairs/paper  95%% CI [%+0.4f, %+0.4f] '
                 '(bootstrap over %d papers)'
                 % (pp['mean_delta_per_paper'], ci['lo'], ci['hi'], ci['n_clusters']))
        o.append('  median within-paper delta %s | DISCORDANT PAPERS (an OUTPUT): %d'
                 % (pp['median_delta_per_paper'], pp['n_papers_discordant_OUTPUT']))
        o.append('  usable audited pairs %d -> %d (numerator) while %d pairs leave the '
                 'denominator. %s'
                 % (pp['total_usable_raw'], pp['total_usable_corrected'],
                    pp['total_pairs_removed'], pp['numerator_vs_denominator']))
        o.append('  newly recovered pairs: %s' % pp['recovery'])
        o.append('  %s' % pp['matched_pair_analysis'])
    cp = k.get('cohort_projection')
    if cp:
        o.append('')
        o.append('-- COHORT-WIDE QUARANTINE COST (removals MEASURED, yield PROJECTED) --------')
        o.append('  %d of %d cohort pairs leave primary training, across %d of the papers'
                 % (cp['n_pairs_removed_from_primary_training'], cp['n_pairs_considered'] or -1,
                    cp['n_papers_touched']))
        if 'pairs_per_paper_after' in cp:
            b, a = cp['pairs_per_paper_before'], cp['pairs_per_paper_after']
            o.append('  pairs/paper  median %.1f -> %.1f | mean %.2f -> %.2f | '
                     'mean lost %.2f per paper, %d papers lose at least one'
                     % (b['median'], a['median'], b['mean'], a['mean'],
                        cp['mean_pairs_lost_per_paper'], cp['papers_losing_any_pair']))
            o.append('  worst: %s' % ', '.join('%s -%d of %d' % w for w in cp['worst_papers']))
        o.append('  %s' % cp['status'])
    # ---- Fix 2: outcome reliability, ITS OWN SECTION, not folded into the figures above ----
    ob = (res['views']['raw'] or {}).get('outcome_reliability') or {}
    oc = res.get('outcome_exclusion_cost') or {}
    o.append('')
    o.append('-- OUTCOME RELIABILITY FLAGS (Fix 2; per OUTCOME, its own exclusion line) ----')
    if not ob.get('measured'):
        o.append('  NOT MEASURED: %s' % ob.get('why', 'no outcome flags joined'))
    else:
        o.append('  source: %s' % ob.get('source'))
        o.append('  outcome rows %d | unit_suspect %d | value_suspect %d | clean %d'
                 % (ob['outcome_rows'], ob['outcome_rows_unit_suspect'],
                    ob['outcome_rows_value_suspect'], ob['outcome_rows_clean']))
        o.append('  pairs: any suspect %d | ALL suspect %d | MIXED (keep their clean ones) %d '
                 '| no outcome recorded %d'
                 % (ob['pairs_with_any_suspect_outcome'], ob['pairs_all_outcomes_suspect'],
                    ob['pairs_mixed_suspect_and_clean'], ob['pairs_outcomes_absent']))
        o.append('  %d reliable measurements sit on mixed pairs; a pair-level roll-up would '
                 'have discarded every one' % ob['retained_measurements_on_mixed_pairs'])
        if oc.get('measured'):
            o.append('  ENFORCEMENT COST, strict: %d eligible -> %d outcome-usable '
                     '(-%d all-outcomes-suspect, -%d no outcome recorded)'
                     % (oc['joint_strict'], oc['joint_strict_outcome_usable'],
                        oc['strict_lost_to_all_outcomes_suspect'],
                        oc['strict_lost_to_no_outcome_recorded']))
            o.append('  ENFORCEMENT COST, practical: %d -> %d (-%d all-suspect, -%d no outcome)'
                     % (oc['joint_practical'], oc['joint_practical_outcome_usable'],
                        oc['practical_lost_to_all_outcomes_suspect'],
                        oc['practical_lost_to_no_outcome_recorded']))
        o.append('  the two losses are DIFFERENT things and are never added together.')
    o.append('')
    o.append('GUARD: %s' % res['guard'])
    return '\n'.join(o)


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
    ap.add_argument('--corrections',
                    default='data/v9_3_applicability/correction_layer_report.json',
                    help='the correction-layer report. With it, RAW, CORRECTED and QUARANTINED '
                         'are all reported, with the exclusion cost.')
    ap.add_argument('--no-corrections', action='store_true',
                    help='score the UNCORRECTED cohort only, and say so in the output. This is '
                         'the pre-F5 behaviour and must be asked for explicitly: a quarantined '
                         'pair then counts toward validated yield.')
    ap.add_argument('--packets', default=PACKET_COHORTS['v9_2_frozen'],
                    help='the packet cohort the scored extraction came from, RECORDED in the '
                         'output: data/v9_repr100/tasks (frozen v9.2) or '
                         'data/v9_3_packets_repaired/tasks (repaired v9.3). A figure does not '
                         'carry its provenance in its value.')
    ap.add_argument('--outcome-csv', default=None,
                    help='FIX 2: read the per-outcome reliability flags from an EXPORT CSV '
                         'instead of from the submissions, so the export hop can be scored '
                         'directly. Without it the flags come from --cohort, the source of '
                         'truth. With neither, outcome reliability is reported NOT MEASURED and '
                         'is never scored as clean.')
    ap.add_argument('--expect-papers', type=int, default=None,
                    help='FIX 3: assert the --cohort glob holds exactly this many papers. M-3: '
                         "without it the cohort's own SAMPLE.json `n` is used, so the check is "
                         'no longer opt-in; this flag overrides the declaration.')
    ap.add_argument('--outcomes-not-measured', action='store_true',
                    help='M-1: score with NO outcome source, deliberately. Every outcome metric '
                         'is then marked NOT MEASURED in the output. Required because an empty '
                         'or unreachable --cohort / --outcome-csv now RAISES: a sweep that '
                         'reaches 0 records must never be inferred to mean "no outcomes".')
    ap.add_argument('--recovered', default=None,
                    help='optional JSON {paper: n_newly_recovered_usable_pairs} for the '
                         'per-paper delta. Absent, recovery is reported as UNMEASURED, not zero.')
    a = ap.parse_args(argv)

    # FIX 3 / M-3: the paper count, asserted before anything is measured -- against
    # --expect-papers when given, otherwise against the count the cohort DECLARES in its own
    # SAMPLE.json. It used to be checked only when asked for, while the answer sat unread beside
    # the records: a 50-paper cohort then exported a plausible 1,476-row CSV.
    cohort_arg = None if a.outcomes_not_measured else a.cohort
    if cohort_arg:
        try:
            card = require_declared_cohort_size(cohort_arg, a.expect_papers)
        except AssertionError as ex:
            raise SystemExit(str(ex))
        if card['asserted']:
            print('cohort paper count ASSERTED: %d (against %s)'
                  % (card['n_papers_found'], card['asserted_against']))
        else:
            print('cohort paper count UNCHECKED: %d papers reached; %s'
                  % (card['n_papers_found'], card['why_not_asserted']))

    if a.no_corrections or not a.corrections:
        res = score_cohort(a.validation, cohort_arg, n_boot=a.boot, unweighted=a.unweighted,
                           outcome_csv=a.outcome_csv,
                           outcomes_not_measured=a.outcomes_not_measured,
                           expect_papers=a.expect_papers)
        print(report(res))
        print('\n!! UNCORRECTED VIEW ONLY (--no-corrections). The correction layer quarantines '
              'pairs whose molecular identity is contradicted; on this view they still count '
              'toward validated yield. This is defect F5 and was requested explicitly.')
    else:
        recovered = json.load(open(a.recovered)) if a.recovered else None
        views = score_views(a.validation, cohort_glob=cohort_arg,
                            corrections_path=a.corrections, n_boot=a.boot,
                            unweighted=a.unweighted, recovered=recovered, packets=a.packets,
                            outcome_csv=a.outcome_csv,
                            outcomes_not_measured=a.outcomes_not_measured,
                            expect_papers=a.expect_papers)
        res = views['views']['raw']
        print(report_views(views))
        res = dict(res)
        res['three_views'] = {k: (None if v is None else {kk: vv for kk, vv in v.items()
                                                          if kk != 'rows'})
                              for k, v in views['views'].items()}
        res['exclusion_cost'] = views['exclusion_cost']
        res['correction_scopes'] = views['correction_scopes']
        res['corrections'] = views['corrections']
        res['view_notes'] = views['view_notes']
        res['packet_provenance'] = views['packet_provenance']
        res['outcome_exclusion_cost'] = views['outcome_exclusion_cost']
        res['outcome_source'] = views['outcome_source']
    if a.json:
        dump = {k: v for k, v in res.items() if k != 'rows'}
        dump['rows'] = [{k: v for k, v in r.items() if k != 'defective'} for r in res['rows']]
        json.dump(dump, open(a.json, 'w'), indent=1, default=str)
        print('\nwrote %s' % a.json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
