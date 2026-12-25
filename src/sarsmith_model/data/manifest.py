"""The compact manifest, the one-to-many fanout report, and the 12 hand inspections.

THE MANIFEST is one row per training record, carrying: input hashes, engine, every
original key, roles, population membership, disclosure flags, dedup basis, rationale
scope, identity status, ``prompt_group``, ``plan_group``, outcome links and per-task
eligibility. The raw tables are never touched.

THE FANOUT REPORT uses ``GroupedSampler.fanout_report()`` and adds the fields the
handoff asks for that the sampler does not itself compute: conflicts, most-repeated
targets, effective weights, cross-partition collisions and token percentiles.

DISTINCT WORDING IS NOT PROOF OF A DIFFERENT SCIENTIFIC IDEA. ``plan_group`` is an
exact-text key and claims nothing more; the near-duplicate plans it fails to merge are
exactly what the per-prompt plan counts expose.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .loader import OUT_DIR, ROOT, ENGINES, write_json

TOKENIZER_DIR = os.path.join(ROOT, 'data/covf_v93_runs/_tokenizer/ChemDFM-v2.0-14B')


def _h(s: str) -> str:
    return hashlib.sha256((s or '').encode('utf-8')).hexdigest()[:16]


def build_manifest(ann: pd.DataFrame, pops, split_assignment: Dict[str, str], *,
                   pocket_mode: str = 'none') -> pd.DataFrame:
    """One row per headline pair row.  Raw tables unchanged; this is purely derived."""
    from ..tasks import Record, eligible_tasks
    from ..sampling import TEMPLATE_VERSION, plan_key, prompt_group_key

    recs: List[dict] = []
    for i, r in ann.iterrows():
        rec = Record(parent_smiles=r['parent_smiles'] or None,
                     objective=r['objective'] or None,
                     hypothesis=r['hypothesis'] or None,
                     strategy=r['strategy'] or None,
                     product=r['product_smiles'] or None,
                     paper_id=r['paper_id'], episode_uid=r['episode_uid'],
                     pair_uid=r['pair_uid'], engine=r['engine'])
        tasks = eligible_tasks(rec, include_partial=True)
        pg = {}
        for t in ('M1', 'M2', 'M3-R', 'M3-M'):
            if t in tasks:
                pg[t] = prompt_group_key(rec, t, pocket_mode, TEMPLATE_VERSION)
        recs.append({
            # identity and provenance -- never prompt content
            'pair_uid': r['pair_uid'], 'episode_uid': r['episode_uid'],
            'reading_uid': r['reading_uid'], 'paper_id': r['paper_id'],
            'engine': r['engine'], 'pair_index': r['pair_index'],
            # input hashes
            'parent_hash': _h(r['parent_smiles']), 'product_hash': _h(r['product_smiles']),
            'objective_hash': _h(r['objective']), 'hypothesis_hash': _h(r['hypothesis']),
            'strategy_hash': _h(r['strategy']),
            # roles and scope
            'relationship_type': r['relationship_type'], 'pair_basis': r['pair_basis'],
            'parent_basis': r['parent_basis'], 'direction_basis': r['direction_basis'],
            'intent_class': r['intent_class'], 'hypothesis_role': r['hypothesis_role'],
            'decision_type': r['decision_type'],
            'series_intent': bool(r['pair_basis'] == 'stated_series'),
            # membership
            'population_broad': bool(pops.broad.loc[i]),
            'population_proxy_filtered': bool(pops.proxy_filtered.loc[i]),
            'population_audited': bool(pops.audited.loc[i]),
            'evidence_status': pops.status.loc[i],
            'partition': split_assignment.get(r['paper_id'], 'unassigned'),
            # disclosure
            'proxy_product_revealing': bool(r['proxy_product_revealing']),
            'proxy_edit_revealing': bool(r['proxy_edit_revealing']),
            'proxy_result_revealing': bool(r['proxy_result_revealing']),
            # dedup
            'duplicate_status': r['duplicate_status'], 'dedup_basis': r['dedup_basis'],
            'pair_identity_hash': _h(r['pair_identity']),
            # identity status
            'parent_resolution': r['parent_resolution'],
            'product_resolution': r['product_resolution'],
            'structures_resolved': int(r['structures_resolved']),
            'null_edit': int(r['null_edit']),
            'identity_quarantined': bool(r['quarantined']),
            'unit_contradiction_state': r['unit_contradiction_state'],
            # grouping
            'prompt_group_M1': pg.get('M1'), 'prompt_group_M2': pg.get('M2'),
            'prompt_group_M3R': pg.get('M3-R'), 'prompt_group_M3M': pg.get('M3-M'),
            'plan_group': plan_key(rec),
            # outcome LINKS, never outcome values
            'n_outcomes': int(r['n_outcomes']),
            'n_outcomes_numeric_kind': int(r['n_outcomes_numeric_kind']),
            'objective_met_states': r['objective_met_states'],
            'has_author_stated_outcome': bool(r['has_author_stated_outcome']),
            'use_quantitative': int(r['use_quantitative']),
            # per-task eligibility
            'eligible_tasks': '|'.join(tasks),
            'recoverable_hypothesis': bool(r['recoverable_hypothesis']),
            'recoverable_strategy': bool(r['recoverable_strategy']),
        })
    return pd.DataFrame(recs)


def _tokenizer():
    if not os.path.isdir(TOKENIZER_DIR):
        return None, 'tokenizer directory absent at %s' % TOKENIZER_DIR
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=False), None
    except Exception as exc:                                  # pragma: no cover
        return None, '%s: %s' % (type(exc).__name__, exc)


def fanout_report(records, tasks=('M1', 'M2', 'M3-R', 'M3-M'), *,
                  partition_of: Optional[Dict[str, str]] = None,
                  pocket_mode: str = 'none', seed: int = 20261222,
                  token_sample: int = 4000) -> dict:
    """The pre-training one-to-many report, by engine and by task.

    Everything the sampler can answer comes from ``GroupedSampler.fanout_report()``; the
    rest is computed from the sampler's own public group nesting so the two cannot drift.
    """
    from ..sampling import GroupedSampler, TEMPLATE_VERSION
    from ..tasks import TASK_SPECS, render_prompt_body, render_completion

    out: Dict[str, dict] = {'template_version': TEMPLATE_VERSION,
                            'pocket_mode': pocket_mode, 'seed': seed}

    def one(label, recs):
        s = GroupedSampler(recs, tasks, pocket_mode=pocket_mode, seed=seed)
        base = s.fanout_report()
        for task in tasks:
            gks = [g for g in s.groups if g[0] == task]
            papers_per_group, engines_per_group, plans_per_group = [], [], []
            comp_counts, target_counter = [], Counter()
            for g in gks:
                papers = list(s.groups[g].keys())
                papers_per_group.append(len(papers))
                nplans = sum(len(p) for p in s.groups[g].values())
                plans_per_group.append(nplans)
                # GroupedSampler.groups is FOUR levels deep:
                #   (task, prompt_group) -> paper -> plan -> completion -> [row ids]
                # An earlier version of this block read it as three, so `comp_counts`
                # counted distinct completions per PLAN and `target_counter` was keyed
                # by PLAN key -- "most repeated targets" would have reported the most
                # repeated plans under a label saying products. The engine set at the
                # wrong depth is what raised; the mis-keyed counter would NOT have
                # raised, and that is the one worth naming.
                eng = set()
                for plans in s.groups[g].values():          # per publication
                    for comps in plans.values():            # per plan
                        for ck, rows in comps.items():      # per distinct completion
                            comp_counts.append(len(rows))
                            target_counter[ck] += len(rows)
                            eng.update(recs[i].engine for i in rows)
                engines_per_group.append(len(eng))
            d = base[task]
            n = len(gks) or 1
            d['conflicts'] = {
                'groups_spanning_multiple_publications': int(sum(
                    1 for x in papers_per_group if x > 1)),
                'groups_spanning_multiple_engines': int(sum(
                    1 for x in engines_per_group if x > 1)),
                'groups_with_multiple_distinct_plans': int(sum(
                    1 for x in plans_per_group if x > 1)),
                'note': ('identical prompts can legitimately describe different '
                         'intentions when target context is hidden; no hidden id is '
                         'added to disambiguate them')}
            # TARGET REPETITION IS A SECOND AXIS, AND IT BELONGS IN THE TABLE.
            # fanout_fractions counts DISTINCT COMPLETIONS PER PROMPT; this counts RAW
            # ROWS PER DISTINCT COMPLETION. They are different failure modes and one
            # table column cannot show both. M3-R is the case that forced this: it reads
            # 98.6% single-answer -- the cleanest of the four tasks on the fanout axis --
            # while one H+S text is the gold answer for 106 different pair rows, which
            # row-uniform sampling weights 106x. A sibling key is findable only by
            # someone who already suspects the problem, so these move inline.
            _c = sorted(target_counter.values(), reverse=True)
            _arr = np.array(_c) if _c else np.array([0])
            _top = max(1, len(_c) // 100)
            d['target_repetition'] = {
                'raw_rows_per_distinct_target': {
                    'p50': int(np.percentile(_arr, 50)),
                    'p90': int(np.percentile(_arr, 90)),
                    'p99': int(np.percentile(_arr, 99)),
                    'max': int(_arr.max())},
                'n_targets': len(_c),
                'n_targets_answering_10_or_more_rows': int((_arr >= 10).sum()),
                'fraction_of_rows_on_the_top_1pct_of_targets': round(
                    float(sum(_c[:_top]) / max(1, int(_arr.sum()))), 4),
                'most_repeated': [{'completion_key': k, 'raw_rows': v}
                                  for k, v in target_counter.most_common(5)],
                'note': ('a DIFFERENT axis from fanout_fractions: that counts distinct '
                         'completions per prompt, this counts raw rows per distinct '
                         'completion. A task can look single-answer on the first and be '
                         'dominated by a handful of targets on the second.')}
            # kept at the old key as well so nothing reading it breaks
            d['most_repeated_targets'] = d['target_repetition']['most_repeated']
            d['effective_weights'] = {
                'groups': len(gks),
                'row_uniform_rows': int(sum(comp_counts)),
                'distinct_completions': len(comp_counts),
                'grouped_draws_per_epoch': len(gks),
                'row_to_group_ratio': round(sum(comp_counts) / n, 4),
                'note': ('under grouped sampling each prompt is drawn once per epoch '
                         'whatever its row count; the ratio is the weight distortion '
                         'that row-uniform sampling would apply')}
            if partition_of is not None:
                by_part = defaultdict(set)
                for g in gks:
                    for paper in s.groups[g]:
                        by_part[g[1]].add(partition_of.get(paper, 'unassigned'))
                d['cross_partition_collisions'] = int(
                    sum(1 for v in by_part.values() if len(v) > 1))
        out[label] = base
        return s

    all_s = one('all', list(records))
    for e in ENGINES:
        sub = [r for r in records if r.engine == e]
        if sub:
            one('engine_%s' % e, sub)

    # token percentiles on the real tokenizer
    tok, err = _tokenizer()
    tp: Dict[str, dict] = {}
    if tok is None:
        tp['unavailable'] = err
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(records))[:token_sample]
        for task in tasks:
            req, outs = TASK_SPECS[task]
            pl, cl = [], []
            for i in idx:
                r = records[int(i)]
                if not all(r.get_field(f) is not None for f in req + outs):
                    continue
                pl.append(len(tok(render_prompt_body(r, task, pocket_mode),
                                  add_special_tokens=False)['input_ids']))
                cl.append(len(tok(render_completion(r, task)[0],
                                  add_special_tokens=False)['input_ids']))
            if pl:
                tp[task] = {
                    'n_sampled': len(pl),
                    'prompt_tokens': {k: int(np.percentile(pl, q)) for k, q in
                                      (('p50', 50), ('p90', 90), ('p99', 99), ('max', 100))},
                    'completion_tokens': {k: int(np.percentile(cl, q)) for k, q in
                                          (('p50', 50), ('p90', 90), ('p99', 99),
                                           ('max', 100))},
                    'prompt_plus_completion_p99': int(np.percentile(
                        np.array(pl) + np.array(cl), 99)),
                }
        tp['tokenizer'] = TOKENIZER_DIR
        tp['note'] = ('measured on the pinned local ChemDFM tokenizer; a context length '
                      'is chosen from these percentiles, never assumed')
    out['token_percentiles'] = tp
    out['_caveat'] = ('Distinct wording is not proof of a different scientific idea. '
                      'plan_group is an exact-text key; near-duplicate plans stay '
                      'distinct and show up as multiple plans per prompt.')
    return out


# ---------------------------------------------------------------------------------
# hand inspection
# ---------------------------------------------------------------------------------

INSPECTION_SLOTS = (
    ('gpt_full', 'GPT, every field present'),
    ('claude_full', 'Claude, every field present'),
    ('gpt_missing_strategy', 'GPT, objective+hypothesis but NO strategy'),
    ('claude_missing_hypothesis', 'Claude, objective but NO hypothesis'),
    ('repeated_objective', 'an objective repeated across several episodes'),
    ('shared_chemistry', 'a parent molecule shared by more than one publication'),
    ('unsuccessful_attempt', 'objective_met is False on every outcome'),
    ('no_outcome', 'no outcome record at all'),
    ('ambiguous_attribution', 'the extraction records the comparison as ambiguous'),
    ('series_intent', 'a series-level rationale applied to a member'),
    ('quarantined', 'a record quarantined for a confirmed identity defect'),
    ('unit_contradiction_never_ran', 'the unit detector never ran on this record'),
)


def inspection_sample(ann: pd.DataFrame, pops, *, seed: int = 20261222) -> dict:
    """12 records chosen to span the axes the handoff names, for reading by hand."""
    def pick(mask, salt):
        sub = ann[mask]
        if not len(sub):
            return None
        i = sorted(sub.index, key=lambda j: int(hashlib.sha256(
            ('%s|%d|%s' % (salt, seed, ann.at[j, 'pair_uid'])).encode()
        ).hexdigest()[:12], 16))[0]
        return i

    parent_papers = ann.groupby('parent_smiles')['paper_id'].nunique()
    obj_eps = ann.groupby('objective')['episode_uid'].nunique()
    full = ann['parent_smiles'].ne('') & ann['objective'].ne('') & \
        ann['hypothesis'].ne('') & ann['strategy'].ne('') & ann['product_smiles'].ne('')
    masks = {
        'gpt_full': (ann.engine == 'gpt') & full,
        'claude_full': (ann.engine == 'claude') & full,
        'gpt_missing_strategy': (ann.engine == 'gpt') & ann['has_objective'] &
                                ann['has_hypothesis_text'] & ~ann['has_strategy'],
        'claude_missing_hypothesis': (ann.engine == 'claude') & ann['has_objective'] &
                                     ~ann['has_hypothesis_text'],
        'repeated_objective': full & (ann['objective'].map(obj_eps).fillna(0) >= 5),
        'shared_chemistry': full & (ann['parent_smiles'].map(parent_papers).fillna(0) > 1),
        'unsuccessful_attempt': full & ann['objective_met_states'].eq('False'),
        'no_outcome': ann['n_outcomes'].eq(0) & ann['has_objective'],
        'ambiguous_attribution': ann['ambiguous'] & ann['has_objective'],
        'series_intent': full & ann['pair_basis'].eq('stated_series'),
        'quarantined': ann['quarantined'],
        'unit_contradiction_never_ran': ann['unit_contradiction_state'].eq('never_ran'),
    }
    out = []
    for slot, why in INSPECTION_SLOTS:
        i = pick(masks[slot], slot)
        if i is None:
            out.append({'slot': slot, 'why_chosen': why, 'found': False,
                        'note': 'no record matches this axis in the headline population'})
            continue
        r = ann.loc[i]
        out.append({
            'slot': slot, 'why_chosen': why, 'found': True,
            'engine': r['engine'], 'paper_id': r['paper_id'],
            'episode_uid': r['episode_uid'], 'pair_uid': r['pair_uid'],
            'population': {'broad': bool(pops.broad.loc[i]),
                           'proxy_filtered': bool(pops.proxy_filtered.loc[i]),
                           'audited': bool(pops.audited.loc[i]),
                           'evidence_status': pops.status.loc[i]},
            'parent_smiles': r['parent_smiles'] or None,
            'product_smiles': r['product_smiles'] or None,
            'objective': r['objective'] or None,
            'hypothesis': r['hypothesis'] or None,
            'strategy': r['strategy'] or None,
            'relationship_type': r['relationship_type'] or None,
            'pair_basis': r['pair_basis'] or None,
            'parent_basis': r['parent_basis'] or None,
            'direction_basis': r['direction_basis'] or None,
            'intent_class': r['intent_class'] or None,
            'hypothesis_role': r['hypothesis_role'] or None,
            'ambiguous': bool(r['ambiguous']),
            'n_outcomes': int(r['n_outcomes']),
            'objective_met_states': r['objective_met_states'],
            'unit_contradiction_state': r['unit_contradiction_state'],
            'disclosure_proxy': {'product': bool(r['proxy_product_revealing']),
                                 'edit': bool(r['proxy_edit_revealing']),
                                 'result': bool(r['proxy_result_revealing'])},
        })
    return {'seed': seed, 'n_slots': len(INSPECTION_SLOTS), 'records': out,
            'note': ('chosen deterministically by a stable hash per axis, not by hand, so '
                     'the sample cannot be curated; the written observations live in '
                     'INSPECTION_NOTES.md')}
