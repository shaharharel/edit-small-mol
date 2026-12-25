"""Retrospective SAR analogue recovery on FGFR4 series. BENCHMARK CONSTRUCTION ONLY.

WHAT THIS IS, IN THE ONLY WORDS IT MAY BE CALLED. Retrospective SAR analogue recovery.
Given one molecule from a published SAR series and the series objective, recover the other
members of that same series. It is NOT chronological, NOT a potency improvement, and NOT
prospective discovery -- the members were all published together, so nothing here can
establish what came next. ``FORBIDDEN_CLAIMS`` names the phrasings that are refused, and
the label belongs in figure captions and file names too, not only in prose.

WHY THE PRIMARY EXPERIMENT IS SINGLE-LEAD. One starting molecule plus the objective is
what the primary model interface accepts. Few-shot completion is secondary and is offered
ONLY for methods that take a support set: synthesising that capability for a method that
lacks it would compare two different tasks and call it one.

SEEDS MUST NOT ENCODE THE ANSWER. A seed chosen by potency builds the answer into the
question -- the most potent compound in a series is usually the one the paper was written
around, so seeding on it leaks the endpoint. Seed selection here reads ONLY the author's
stated series parent and, failing that, a deterministic hash of the molecule. It never
reads an outcome, a potency, or a model output. ``seed_independence_evidence`` PROVES this
rather than claiming it: it permutes the potency column and shows the seeds do not move.

EVERY SUPPLIED MOLECULE IS EXCLUDED FROM ITS OWN TARGETS by canonical identity, so a
system cannot score by returning what it was handed.
"""

from __future__ import annotations

import collections
import hashlib
import json
from typing import Dict, List, Optional, Sequence

from .loader import LoadError
from .reserve import molecule_key

LABEL = 'retrospective SAR analogue recovery'

FORBIDDEN_CLAIMS = (
    'chronological',
    'predicted the next compound',
    'potency improvement',
    'prospective discovery',
    'successful prediction of potency',
)

#: Relationship types that establish an analogue relationship between series members.
ANALOGUE_RELATIONSHIPS = frozenset({'design_analogue', 'sar_comparison'})

#: Fields a seed selector may read. Anything outcome-shaped is absent by construction,
#: not merely unused: the selector is handed this projection, so it cannot reach further.
SEED_VISIBLE_FIELDS = ('pair_uid', 'paper_id', 'product_smiles', 'parent_smiles',
                       'parent_basis', 'pair_basis', 'relationship_type')

SEED_SALT = 'SARsmith-fgfr4-seed-20261225'


class BenchmarkUnavailable(LoadError):
    """The benchmark cannot be built as specified."""


def _norm(v) -> Optional[str]:
    s = str(v).strip()
    return None if s in ('None', 'nan', '', 'NaN') else s


def _constitution(smiles: str) -> Optional[str]:
    """Canonical SMILES with stereochemistry REMOVED.

    Used to tell an SAR series from a stereochemical resolution: four spellings of one
    compound share a scaffold and a fingerprint, and look exactly like a four-member
    series until stereo is stripped.
    """
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
    except Exception:                                         # pragma: no cover
        return None
    m = Chem.MolFromSmiles(smiles or '')
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None


def assess_series(members: Sequence[dict]) -> dict:
    """Is this a chemically meaningful SAR series? A shared scaffold does not say so.

    Uses only annotations already in the tables -- no new curation. Three conditions, each
    reported with its own reason so a drop is legible:

    1. at least 3 DISTINCT CONSTITUTIONS, else it is a stereochemical resolution;
    2. every member carries an analogue ``relationship_type``, with a MISSING value
       treated as unestablished rather than as a negative -- it is still a drop, because
       the benchmark needs the relationship affirmed, but the reason is different and the
       artifact says which;
    3. author-stated series evidence somewhere: a stated series parent, a stated series
       pair basis, or an SAR table reference naming held and varied columns.
    """
    constits = {c for c in (_constitution(m.get('product_smiles')) for m in members) if c}
    rts = [_norm(m.get('relationship_type')) for m in members]
    missing = sum(1 for r in rts if r is None)
    non_analogue = sorted({r for r in rts if r and r not in ANALOGUE_RELATIONSHIPS})
    stated = sum(1 for m in members
                 if _norm(m.get('pair_basis')) == 'stated_series'
                 or _norm(m.get('parent_basis')) == 'stated_series_parent')
    tables = sum(1 for m in members if _norm(m.get('table_ref')))
    reasons: List[str] = []
    if len(constits) < 3:
        reasons.append(
            'only %d distinct constitution(s) among %d members: a stereochemical '
            'resolution of one compound, not an SAR series'
            % (len(constits), len(members)))
    if missing:
        reasons.append(
            '%d of %d members carry no relationship_type, so the analogue relationship is '
            'UNESTABLISHED rather than denied' % (missing, len(members)))
    if non_analogue:
        reasons.append('non-analogue relationship(s) present: %s' % non_analogue)
    if stated == 0 and tables == 0:
        reasons.append(
            'no author-stated series evidence and no SAR table reference: a shared '
            'scaffold alone does not establish series membership')
    return {'members': len(members), 'distinct_constitutions': len(constits),
            'members_missing_relationship': missing,
            'non_analogue_relationships': non_analogue,
            'stated_series_evidence': stated, 'table_ref_rows': tables,
            'is_meaningful_sar_series': not reasons, 'drop_reasons': reasons}


def choose_seed(members: Sequence[dict]) -> dict:
    """Pick the starting lead. Reads nothing that could encode the answer.

    Preference order:
    1. the author's explicitly stated series parent (``parent_basis`` =
       ``stated_series_parent``) -- the paper's own starting point;
    2. failing that, a deterministic hash over the canonical molecule key, which is
       arbitrary but reproducible and independent of every measurement.

    Potency is never consulted. Where several members are stated parents, the hash breaks
    the tie, so the choice stays deterministic without becoming positional -- a positional
    tie-break would track table order, and table order tracks the authors' own ranking.
    """
    projected = [{k: m.get(k) for k in SEED_VISIBLE_FIELDS} for m in members]
    stated = [m for m in projected
              if _norm(m.get('parent_basis')) == 'stated_series_parent']
    pool = stated or projected

    def rank(m):
        k = molecule_key(m.get('product_smiles')) or str(m.get('product_smiles'))
        return hashlib.sha256((SEED_SALT + '|' + k).encode()).hexdigest()

    pick = sorted(pool, key=rank)[0]
    return {'pair_uid': pick.get('pair_uid'),
            'product_smiles': pick.get('product_smiles'),
            'basis': ('author_stated_series_parent' if stated
                      else 'deterministic_hash_no_stated_parent'),
            'candidates_considered': len(pool),
            'selection_read_only': list(SEED_VISIBLE_FIELDS),
            'potency_was_not_consulted': True}


def seed_independence_evidence(members: Sequence[dict],
                               potency_fields: Sequence[str] = (
                                   'value', 'potency', 'ic50', 'pic50', 'outcome_value')
                               ) -> dict:
    """PROVE the seed does not depend on potency, by permuting it and re-selecting.

    A claim that a selector ignores a field is cheap; a demonstration that its output is
    invariant when that field is scrambled is not. Reversing and rotating the values
    covers an accidental dependence on order as well as on magnitude.
    """
    base = choose_seed(members)['pair_uid']
    trials = []
    for name in potency_fields:
        for how, mutate in (('reversed', lambda vs: list(reversed(vs))),
                            ('rotated', lambda vs: vs[1:] + vs[:1]),
                            ('constant', lambda vs: [1.0] * len(vs))):
            vals = [m.get(name) for m in members]
            perm = mutate(vals)
            mutated = [dict(m, **{name: p}) for m, p in zip(members, perm)]
            trials.append({'field': name, 'permutation': how,
                           'seed_unchanged': choose_seed(mutated)['pair_uid'] == base})
    return {'baseline_seed': base, 'trials': len(trials),
            'all_invariant': all(t['seed_unchanged'] for t in trials),
            'failures': [t for t in trials if not t['seed_unchanged']],
            'why': ('a seed chosen on potency builds the answer into the question: the '
                    'most potent member is usually the compound the paper was written '
                    'around')}


def build_tasks(series: Dict[tuple, Sequence[dict]],
                few_shot_min_members: int = 8,
                few_shot_support: int = 3) -> dict:
    """Build the primary single-lead tasks and the secondary few-shot tasks.

    Every supplied molecule is removed from its own target set by canonical identity, so a
    system cannot score by echoing its input. Targets are reported as counts AND as the
    molecules themselves, because a recovery benchmark whose answers were never written
    down cannot be checked later.
    """
    primary, secondary, skipped = [], [], []
    for (paper, scaffold), members in sorted(series.items()):
        verdict = assess_series(members)
        if not verdict['is_meaningful_sar_series']:
            skipped.append({'paper_id': paper, 'scaffold': scaffold, **verdict})
            continue
        seed = choose_seed(members)
        seed_keys = {molecule_key(seed['product_smiles'])}
        # THE UNIT IS THE MOLECULE, NOT THE PAIR ROW. The same product appears in several
        # pair rows with different parents -- one series holds 24 rows over 13 distinct
        # products -- so a row-based denominator overstates what there is to recover by
        # up to 46% and would silently inflate every recall figure.
        member_keys = {k for k in (molecule_key(m.get('product_smiles'))
                                   for m in members) if k}
        target_keys = sorted(member_keys - seed_keys)
        primary.append({
            'task': 'single_lead_exploration',
            'paper_id': paper, 'scaffold': scaffold,
            'seed': seed,
            'n_targets': len(target_keys),
            'target_keys': target_keys,
            'member_rows': len(members),
            'member_molecules': len(member_keys),
            'duplicate_rows_collapsed': len(members) - len(member_keys),
            'supplied_excluded_from_targets': len(member_keys) - len(target_keys),
            'objective_source': ('the series objective as recorded, with no hypothesis, '
                                 'strategy or product information attached'),
        })
        if len(member_keys) >= few_shot_min_members:
            sup_keys = set(sorted(
                member_keys,
                key=lambda k: hashlib.sha256(
                    (SEED_SALT + '|support|' + k).encode()).hexdigest()
            )[:few_shot_support]) | seed_keys
            rest = sorted(member_keys - sup_keys)
            secondary.append({
                'task': 'few_shot_series_completion',
                'paper_id': paper, 'scaffold': scaffold,
                'support_size': len(sup_keys),
                'n_targets': len(rest),
                'target_keys': rest,
                'member_molecules': len(member_keys),
                'supplied_excluded_from_targets': len(member_keys) - len(rest),
                'only_for_methods_that_accept_support': True,
            })
    return {'label': LABEL,
            'forbidden_claims': list(FORBIDDEN_CLAIMS),
            'primary': primary, 'secondary': secondary, 'skipped_series': skipped,
            'eligible_series_before_meaningfulness_check': len(series),
            'eligible_series_after_meaningfulness_check': len(primary),
            'series_dropped_by_the_check': len(skipped)}


def summarise(per_series: Sequence[dict], key: str = 'recall') -> dict:
    """Macro average beside the aggregate, with the honest one named.

    A micro/aggregate figure is dominated by the largest series -- here one series holds
    28 of 126 molecules -- so it reports that series' behaviour wearing the benchmark's
    name. The macro average over series is the honest summary, and both ship.
    """
    vals = [s[key] for s in per_series if s.get(key) is not None]
    nums = [s.get('n_targets') or 0 for s in per_series if s.get(key) is not None]
    hits = [v * n for v, n in zip(vals, nums)]
    return {
        'series_scored': len(vals),
        'series_unscored': len(per_series) - len(vals),
        'macro_average': (round(sum(vals) / len(vals), 4) if vals else None),
        'macro_is_the_honest_number': True,
        'aggregate_micro': (round(sum(hits) / sum(nums), 4) if sum(nums) else None),
        'aggregate_is_dominated_by': ('the largest series; it reports that series wearing '
                                      'the benchmark name'),
        'rate_is_none_because': (None if vals else 'no series produced a scoreable result'),
        'largest_series_share_of_targets': (round(max(nums) / sum(nums), 3)
                                            if nums and sum(nums) else None),
    }
