"""Provisional paper-grouped splits, with every held-out programme closed on D5K first.

ORDER MATTERS AND IS ENFORCED HERE. The held-out programmes and their exclusion closures
are computed over the COMBINED corpus **before** anything is sampled, before any
vocabulary is built and before a split is assigned. An exclusion applied to training but
not to a retrieval index, a vocabulary or a few-shot set leaks just as effectively.

WHY THE CLOSURE IS RECOMPUTED. The shipped FGFR4 closure was measured on the GPT
production reference alone: 4 papers, 99 molecules, 56 scaffolds, 108 of 91,073 pairs.
On the combined corpus it widens to 8 papers / 258 molecules / 105 scaffolds / 283 pairs
-- a 2.6x increase in the molecule list, and the new molecules are the held-out chemotype
itself (acrylamide 2-anilinopyrimidines bearing the 2,6-dichloro-3,5-dimethoxybenzyl
ether, i.e. the fisogatinib series), not incidental graph neighbours. The user has
ordered the expanded exclusions preserved, so the combined closure is the one applied and
the production-only closure is recomputed alongside purely as the comparison.

WHAT IS RESERVED, AND WHY EACH

    FGFR4_PILOT              the proposed first covalent programme; its closure
    ZAP70_MOL1               the Mol1 historical evaluation (CHEMBL2803, Cys346)
    W4_CALIBRATION           every publication the W4 panels read -- calibration and
                             final-evaluation evidence must stay out of development
    V931_PRODUCTION_FRESH_50 the external production-readiness cohort

Reservations go to TEST, which is where ``assign.assign_split`` puts a reserved
component entire. A reserved component is never broken to hit 75/10/15: integrity
outranks the percentages, and any partition more than 5pp off target is REPORTED as a
distortion rather than tuned away.

THE SPLIT IS PROVISIONAL. Final split ownership is unresolved, so every assignment is
marked ``PROVISIONAL`` and the dev-only regression panel is frozen from TRAINING-SIDE
development folds.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .loader import D5K, ENGINES, Corpus, must, text

SEED = 20261222
TARGET = {'train': 0.75, 'validation': 0.10, 'test': 0.15}

#: The Mol1 / ZAP70 historical evaluation.  CHEMBL2803 is a TARGET id, not a compound id,
#: so it is supplied as a target NAME and the closure reports whether it contributed
#: anything.  An id that matches nothing must read as "NOT FOUND", never as a clean zero.
ZAP70_MOL1 = {
    'documents': {},
    'target_names': ('ZAP70', 'ZAP-70', 'ZAP 70', 'ZAP70 kinase', 'Syk/ZAP-70',
                     'CHEMBL2803'),
    'compound_ids': (),
    'why': 'the ZAP70 Mol1 historical evaluation (anchor Cys346; CHEMBL2803)',
}


def _programme_defs():
    from covalentformer_eval.baselines.exclusions import FGFR4_PILOT
    return {
        'FGFR4_PILOT': dict(FGFR4_PILOT,
                            why='FGFR4 / compound 7, the proposed first covalent programme'),
        'ZAP70_MOL1': ZAP70_MOL1,
    }


def combined_pair_universe(corpus: Corpus) -> pd.DataFrame:
    """Every pair row of both engines, ALL reading roles.

    The closure must see duplicate readings too: a held-out molecule reached through a
    duplicate reading leaks exactly as much as one reached through a primary.
    """
    frames = []
    for e in ENGINES:
        p = corpus.t(e, 'pairs')[['pair_uid', 'paper_id', 'parent_smiles', 'product_smiles']]
        frames.append(p.assign(engine=e))
    out = pd.concat(frames, ignore_index=True)
    must(len(out) == 157468,
         'combined pair universe is %d rows, expected 157,468 (91,073 + 66,395)' % len(out))
    return out


def combined_outcome_universe(corpus: Corpus) -> pd.DataFrame:
    frames = []
    for e in ENGINES:
        o = corpus.t(e, 'outcomes')[['paper_id', 'endpoint']]
        frames.append(o.assign(engine=e))
    return pd.concat(frames, ignore_index=True)


def recompute_closures(corpus: Corpus, *, verbose: bool = True) -> dict:
    """Grow each held-out programme to fixpoint over the combined corpus and each arm.

    ``scaffold_transitive`` is left at its default (off), so these are the non-transitive
    closures -- made transitive, "shares a scaffold with something that shares a pair
    with something that shares a scaffold with the seed" walks the whole corpus through
    any common hinge binder.
    """
    from covalentformer_eval.baselines.exclusions import build_exclusion

    pairs_all = combined_pair_universe(corpus)
    out_all = combined_outcome_universe(corpus)
    corpora = {
        'combined': (pairs_all, out_all),
        'production_only': (pairs_all[pairs_all.engine == 'gpt'],
                            out_all[out_all.engine == 'gpt']),
        'claude_only': (pairs_all[pairs_all.engine == 'claude'],
                        out_all[out_all.engine == 'claude']),
    }
    res: Dict[str, dict] = {}
    for prog, spec in _programme_defs().items():
        res[prog] = {'why': spec['why'], 'closures': {}}
        for cname, (p, o) in corpora.items():
            ex = build_exclusion(p, o, seed_papers=spec['documents'],
                                 target_names=spec['target_names'],
                                 compound_ids=spec['compound_ids'])
            d = ex.as_dict()
            # as_dict() reports only n_pair_uids. The ids themselves are needed: a pair
            # in an UNEXCLUDED paper can still sit inside the programme's molecular
            # component, and that pair teaches the held-out chemistry under another
            # document id.
            d['pair_uids_list'] = sorted(ex.pair_uids)
            # MOLECULE-LEVEL list, requested by the baselines owner. as_dict() reports
            # only n_molecules, and a count cannot be intersected against anything -- a
            # consumer testing their own molecules against a number has to either skip
            # the check or test against a SAMPLE, which is the "broken match reads as a
            # legitimate empty result" trap wearing a different hat. Spelled with the
            # same mol_key() the scorer uses, so the two are comparable byte for byte.
            d['molecules'] = sorted(ex.molecules)
            d['molecule_key_spelling'] = ('covalentformer_eval.molkey.mol_key -- '
                                          'isomeric, stereo/charge/isotope preserving')
            d['scaffolds'] = sorted(ex.scaffolds)
            d['corpus_pairs'] = int(len(p))
            d['corpus_papers'] = int(p['paper_id'].nunique())
            res[prog]['closures'][cname] = d
            if verbose:
                print('   [closure] %-12s %-16s papers=%-3d molecules=%-4d scaffolds=%-4d '
                      'pairs=%d' % (prog, cname, len(d['papers']), d['n_molecules'],
                                    d['n_scaffolds'], d['n_pair_uids']))
        comb = res[prog]['closures']['combined']
        prod = res[prog]['closures']['production_only']
        res[prog]['widening_vs_production_only'] = {
            'new_papers': sorted(set(comb['papers']) - set(prod['papers'])),
            'n_new_molecules': comb['n_molecules'] - prod['n_molecules'],
            'applied': 'combined',
            'note': ('the COMBINED closure is the one applied; the production-only figure '
                     'is recomputed only so the widening is visible'),
        }
        if not comb['papers']:
            res[prog]['found_in_corpus'] = False
            res[prog]['note'] = (
                'NOT FOUND in the combined corpus: no publication names this programme in '
                'its endpoint text and no seed document is present. This is reported as '
                'absence, NOT as a clean exclusion of zero.')
        else:
            res[prog]['found_in_corpus'] = True
    return res


def _load_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as fh:
        return json.load(fh)


#: The config's ``data.held_out_programs`` names, mapped onto the programme definitions
#: this module actually computes. A name with no mapping is an ERROR, not a no-op: a
#: silently-unresolved programme is an exclusion that removes nothing, which is
#: indistinguishable from one that was never applied.
CONFIG_PROGRAMMES = {
    'FGFR4': ('excluded', ('FGFR4_PILOT',)),
    'ZAP70': ('excluded', ('ZAP70_MOL1',)),
    'historical_evaluation': ('reserved_test', ('W4_CALIBRATION',
                                                'V931_PRODUCTION_FRESH_50')),
}


def resolve_config_programmes(names: Sequence[str]) -> dict:
    """Map config programme names onto this module's definitions, or refuse."""
    unknown = [n for n in names if n not in CONFIG_PROGRAMMES]
    must(not unknown,
         'config names held-out programme(s) this module cannot resolve: %r. Known: %r. '
         'An unresolved programme would silently exclude nothing.'
         % (unknown, sorted(CONFIG_PROGRAMMES)))
    out = {'excluded': [], 'reserved_test': []}
    for n in names:
        kind, keys = CONFIG_PROGRAMMES[n]
        out[kind].extend(keys)
    return out


def reserved_papers(corpus: Corpus, closures: dict, *, verbose: bool = True) -> dict:
    """Two DIFFERENT guarantees, kept apart because they protect different things.

    ``excluded`` -- the held-out programmes and their closures. These publications and
    the closure's pair_uids leave the panel ENTIRELY: not train, not validation, not
    test. This phase has no final-test or historical-programme access, so putting them
    in a test fold would be a access path, not a guard.

    ``reserved_test`` -- W4 calibration evidence and the external production cohort.
    What must not be reused here is the ADJUDICATION, not the chemistry, so these are
    held at publication level and routed to test.
    """
    reserved: Dict[str, str] = {}
    excluded: Dict[str, str] = {}
    excluded_pair_uids: Set[str] = set()
    sources: Dict[str, dict] = {}

    for prog, blob in closures.items():
        comb = blob['closures']['combined']
        for p in comb['papers']:
            excluded.setdefault(p, 'held-out programme %s (combined closure)' % prog)
        for arm in ('combined',):
            excluded_pair_uids |= set(blob['closures'][arm].get('pair_uids_list') or ())
        sources[prog] = {'n_papers': len(comb['papers']), 'papers': sorted(comb['papers']),
                         'n_closure_pairs': comb['n_pair_uids'],
                         'n_closure_molecules': comb['n_molecules'],
                         'papers_touched_not_excluded': sorted(
                             set(comb['papers_touched']) - set(comb['papers'])),
                         'found_in_corpus': blob['found_in_corpus'],
                         'disposition': 'EXCLUDED from every partition'}

    # W4 calibration / final-evaluation evidence
    w4_path = os.path.join(D5K, 'w4_readings.csv')
    w4_papers: Set[str] = set()
    if os.path.exists(w4_path):
        w4_papers = set(pd.read_csv(w4_path)['paper_id'].astype(str).dropna())
        for p in w4_papers:
            reserved.setdefault(p, 'W4 calibration / adjudication evidence')
    sources['W4_CALIBRATION'] = {'n_papers': len(w4_papers),
                                 'source': 'data/v93_d5k/w4_readings.csv'}

    # the external production-readiness cohort
    root = os.path.dirname(os.path.dirname(D5K))
    cohort = _load_json(os.path.join(root, 'data/v9_3_1_confirm/COHORT_FRESH_25.json'), {})
    # ``papers`` is a list of RECORDS, not of ids.  ``set(records)`` raises
    # "unhashable type: dict"; a tolerant reader would instead have produced an empty
    # reservation that looked like a clean result.  Both shapes are accepted and the
    # extraction is asserted non-empty below.
    fresh = set()
    for item in (cohort.get('papers') or []):
        if isinstance(item, dict):
            pid = item.get('paper_id')
            if pid:
                fresh.add(str(pid))
        elif isinstance(item, str):
            fresh.add(item)
    must(not cohort.get('papers') or fresh,
         'COHORT_FRESH_25.json lists %d papers but none yielded a paper_id -- a reservation '
         'that removes nothing is indistinguishable from one never applied'
         % len(cohort.get('papers') or []))
    for p in fresh:
        reserved.setdefault(p, 'v9.3.1 external production-readiness cohort (FRESH_50)')
    sources['V931_PRODUCTION_FRESH_50'] = {
        'n_papers': len(fresh),
        'source': 'data/v9_3_1_confirm/COHORT_FRESH_25.json',
        'note': 'the file is named _25 and holds the LIVE 50-paper cohort; see '
                'data/v93_audit/HOLDOUT_MANIFESTS.json'}

    known = set(corpus.gpt_papers) | set(corpus.fresh_claude_papers) | set(corpus.shared_papers)
    present = {p: r for p, r in reserved.items() if p in known}
    excl_present = {p: r for p, r in excluded.items() if p in known}
    absent = sorted((set(reserved) | set(excluded)) - set(present) - set(excl_present))
    if verbose:
        print('   EXCLUDED publications (no partition): %d | reserved to TEST: %d | '
              'named but absent: %d' % (len(excl_present), len(present), len(absent)))
        for k, v in sources.items():
            print('     %-26s %s' % (k, {kk: vv for kk, vv in v.items()
                                         if kk not in ('papers',
                                                       'papers_touched_not_excluded')}))
    must(len(present) > 0 or len(excl_present) > 0,
         'positive control failed: NOTHING was reserved or excluded. An exclusion that '
         'removes nothing is indistinguishable from one that was never applied.')
    return {'reserved': present, 'excluded': excl_present,
            'excluded_pair_uids': excluded_pair_uids,
            'named_but_not_in_corpus': absent, 'sources': sources,
            'reason_counts': dict(pd.Series(list(present.values())).value_counts())
                             if present else {},
            'excluded_reason_counts': dict(pd.Series(list(excl_present.values())).value_counts())
                                      if excl_present else {}}


# ---------------------------------------------------------------------------------
# molecular keys and the group graph
# ---------------------------------------------------------------------------------

def molecular_keys(smiles: Iterable[str]) -> Dict[str, Optional[str]]:
    """Canonical key per distinct SMILES, using the EVALUATION's own ``mol_key``.

    Two different notions of molecular identity between the split filter and the scorer
    is exactly how a held-out molecule gets through, so this never uses a bare
    ``MolToSmiles``.
    """
    from covalentformer_eval.molkey import mol_key
    out: Dict[str, Optional[str]] = {}
    for s in set(x for x in smiles if isinstance(x, str) and x.strip()):
        try:
            out[s] = mol_key(s).key
        except Exception:
            out[s] = None
    return out


def scaffold_keys(keys: Iterable[str]) -> Dict[str, Optional[str]]:
    from covalentformer_eval.molkey import scaffold_key
    out: Dict[str, Optional[str]] = {}
    for k in set(x for x in keys if x):
        try:
            sk = scaffold_key(k)
        except Exception:
            sk = None
        out[k] = sk or None       # an empty scaffold (acyclic) would merge the corpus
    return out


def build_splits(ann: pd.DataFrame, corpus: Corpus, *, closures: Optional[dict] = None,
                 verbose: bool = True) -> dict:
    """Group by paper, reserve the held-out programmes, assign 75/10/15, measure leakage."""
    from covalentformer_eval.splits.assign import assign_split
    from covalentformer_eval.splits.groups import build_group_graph, component_report

    if closures is None:
        closures = recompute_closures(corpus, verbose=verbose)
    res_blob = reserved_papers(corpus, closures, verbose=verbose)

    # HELD-OUT PROGRAMMES LEAVE THE PANEL FIRST, before any key is computed, any group
    # is formed, any split is assigned and anything is sampled. Order is the guarantee:
    # a closure applied after a vocabulary or a retrieval index is built does not hold.
    ann = ann.copy()
    excl_papers = set(res_blob['excluded'])
    excl_pairs = set(res_blob['excluded_pair_uids'])
    ann['held_out_programme'] = ann['paper_id'].isin(excl_papers) | \
        ann['pair_uid'].isin(excl_pairs)
    n_excl_rows = int(ann['held_out_programme'].sum())
    if verbose:
        print('   held-out programme rows removed before anything else: %d '
              '(%d by publication, %d by closure pair_uid in another publication)'
              % (n_excl_rows, int(ann['paper_id'].isin(excl_papers).sum()),
                 int((~ann['paper_id'].isin(excl_papers) &
                      ann['pair_uid'].isin(excl_pairs)).sum())))
    must(n_excl_rows > 0,
         'positive control failed: the held-out closure removed ZERO rows from the panel')
    held = ann[ann['held_out_programme']].copy()
    ann = ann[~ann['held_out_programme']].copy()

    km = molecular_keys(list(ann['parent_smiles']) + list(ann['product_smiles']))

    def _keys(col):
        """Map SMILES -> canonical key, with EVERY missing value as None.

        ``Series.map(dict)`` returns ``np.nan`` for a key the dict does not hold, and
        **``nan`` is truthy in Python**. ``build_group_graph`` tests ``if par:``, so a
        NaN key passes the test, every row with an unresolved structure lands in the
        SAME ``by_parent[nan]`` bucket, and those papers are joined into one clique.
        Measured before this fix: 161,573 shared_parent edges and a largest component of
        1,181 publications (25.0% of the corpus) -- against an independent count of 1,303
        multi-paper molecular keys and ~2,126 possible edges. The giant component was
        entirely an artifact of the truthy NaN.
        """
        out = []
        for s in ann[col]:
            k = km.get(s) if isinstance(s, str) and s.strip() else None
            out.append(k if isinstance(k, str) and k else None)
        return out

    ann['parent_key'] = _keys('parent_smiles')
    ann['product_key'] = _keys('product_smiles')
    for c in ('parent_key', 'product_key'):
        bad = [v for v in ann[c] if v is not None and not isinstance(v, str)]
        must(not bad, '%s holds %d non-string, non-None values (e.g. %r); a truthy NaN '
                      'would fuse every unresolved structure into one group'
                      % (c, len(bad), bad[:3]))
    sk = scaffold_keys([v for v in ann['parent_key'] if v] +
                       [v for v in ann['product_key'] if v])
    ann['parent_scaffold'] = [sk.get(v) if v else None for v in ann['parent_key']]
    ann['product_scaffold'] = [sk.get(v) if v else None for v in ann['product_key']]

    rows = [{'paper_id': p, 'parent_key': a, 'product_key': b}
            for p, a, b in zip(ann['paper_id'], ann['parent_key'], ann['product_key'])]
    # Independent count of the only edges that CAN exist, so a graph that is bigger than
    # its own input is caught rather than explained.
    _by_mol: Dict[str, Set[str]] = defaultdict(set)
    for r in rows:
        for k in (r['parent_key'], r['product_key']):
            if k:
                _by_mol[k].add(r['paper_id'])
    _multi = {k: v for k, v in _by_mol.items() if len(v) > 1}
    _max_edges = sum(len(v) * (len(v) - 1) // 2 for v in _multi.values())
    if verbose:
        print('   molecular keys: %d distinct, %d shared by >1 publication, max papers '
              'per key %d, at most %d cross-paper edges'
              % (len(_by_mol), len(_multi),
                 max((len(v) for v in _by_mol.values()), default=0), _max_edges))
    # Shared publications already collapse: both engines carry the SAME paper_id, so one
    # node holds every reading of a publication and no reading can cross a split.
    g = build_group_graph(rows)
    for p in set(ann['paper_id']):
        g.add_node(p)
    comps = g.components()
    creport = component_report(g)
    _n_edges = sum(len(v) for v in g.edges.values())
    must(len(g.edges) <= _max_edges + 1,
         'the group graph has %d distinct paper pairs but at most %d are possible from '
         'its own molecular sharing -- the graph is bigger than its input, which is the '
         'truthy-NaN signature' % (len(g.edges), _max_edges))
    creport['edges_possible_from_molecular_sharing'] = int(_max_edges)
    creport['edges_built'] = int(len(g.edges))
    if verbose:
        print('   group graph: %d papers, %d components, largest %d (%.2f%%)'
              % (creport['n_papers'], creport['n_components'],
                 creport['largest_component'], 100 * creport['largest_component_share']))

    reserved_test = {p: r for p, r in res_blob['reserved'].items() if p in g.nodes}
    must(not (set(reserved_test) & excl_papers),
         'a held-out programme publication reached the reservation set; it must have left '
         'the panel entirely')
    split = assign_split(comps, reserved_test=reserved_test, seed=SEED, target=TARGET)
    ann['partition'] = ann['paper_id'].map(split.assignment).fillna('unassigned')
    held['partition'] = 'held_out_programme'
    for c in ('parent_key', 'product_key', 'parent_scaffold', 'product_scaffold'):
        held[c] = None
    if verbose:
        print('   split: %s  achieved=%s' % (split.report['counts'],
                                             split.report['achieved_fractions']))

    overlap = measure_overlap(ann)
    directed = directed_pair_overlap(ann)
    regression = freeze_dev_regression_panel(ann)

    return {
        'assignment': split.assignment,
        'forced': split.forced,
        'ann': ann,
        'held_out_rows': held,
        'report': {
            'status': 'PROVISIONAL',
            'seed': SEED,
            'target_fractions': TARGET,
            'grouping_key': 'paper_id (one node per publication, all engines and all '
                            'reading roles)',
            'assign_report': split.report,
            'component_report': creport,
            'reserved': {'n_papers': len(reserved_test),
                         'reason_counts': {k: int(v) for k, v in
                                           res_blob['reason_counts'].items()},
                         'named_but_not_in_corpus': res_blob['named_but_not_in_corpus'],
                         'sources': res_blob['sources']},
            'closures': closures,
            'held_out_programme': {
                'rows_removed': n_excl_rows,
                'publications_removed': len(excl_papers & set(held['paper_id'])),
                'closure_pair_uids_removed_in_other_publications': int(
                    (~held['paper_id'].isin(excl_papers)).sum()),
                'reason_counts': {k: int(v) for k, v in
                                  res_blob['excluded_reason_counts'].items()},
                'disposition': ('removed from every partition -- this phase has no final '
                                'test or historical-programme access, so a test fold '
                                'would be an access path, not a guard')},
            'overlap': overlap,
            'directed_pair_overlap': directed,
            'dev_regression_panel': regression['report'],
            'integrity_note': ('No component was split to meet a target percentage. '
                               'deviation_over_5pp in assign_report is a REPORTED '
                               'distortion, not a bug to tune away.'),
        },
        'dev_regression_rows': regression['rows'],
    }


def measure_overlap(ann: pd.DataFrame) -> dict:
    """Parent, product, scaffold and rendered-prompt overlap across the partitions.

    A clean group graph should make the molecular rows vacuous, which is exactly why they
    are asserted separately: it catches an edge the graph builder failed to add.
    """
    out: Dict[str, dict] = {}
    parts = ann['partition']
    for name, col in (('parent', 'parent_key'), ('product', 'product_key'),
                      ('parent_scaffold', 'parent_scaffold'),
                      ('product_scaffold', 'product_scaffold')):
        if col not in ann.columns:
            continue
        d = defaultdict(set)
        for v, p in zip(ann[col], parts):
            if isinstance(v, str) and v:
                d[v].add(p)
        cross = {k: sorted(v) for k, v in d.items() if len(v) > 1}
        out[name] = {'distinct_keys': len(d), 'in_multiple_partitions': len(cross),
                     'examples': dict(list(cross.items())[:5])}
    # any molecule in any role
    anyrole = defaultdict(set)
    for col in ('parent_key', 'product_key'):
        for v, p in zip(ann[col], parts):
            if isinstance(v, str) and v:
                anyrole[v].add(p)
    cross = {k: sorted(v) for k, v in anyrole.items() if len(v) > 1}
    out['molecule_any_role'] = {'distinct_keys': len(anyrole),
                                'in_multiple_partitions': len(cross),
                                'examples': dict(list(cross.items())[:5])}
    # rendered-prompt collisions: the actual allowed input, after normalisation
    pr = (ann['parent_smiles'].fillna('') + '\x1f' + ann['objective'].fillna(''))
    d = defaultdict(set)
    for v, p in zip(pr, parts):
        if v.strip('\x1f'):
            d[v].add(p)
    cross = {k: sorted(v) for k, v in d.items() if len(v) > 1}
    out['rendered_prompt_XG'] = {
        'distinct_prompts': len(d), 'in_multiple_partitions': len(cross),
        'note': ('an exact input collision across partitions is resolved by GROUPING '
                 '(paper components) or by excluding the dev duplicate; the count is '
                 'logged either way'),
        'examples': {k[:120]: v for k, v in list(cross.items())[:3]}}
    out['_note'] = ('Overlap is MEASURED and REPORTED. Scaffold overlap across partitions '
                    'is expected and is not by itself leakage: a Murcko scaffold is shared '
                    'by unrelated chemistry through any common hinge binder, which is why '
                    'the group graph deliberately carries no similarity edge.')
    return out


def directed_pair_overlap(ann: pd.DataFrame) -> dict:
    """No train/dev overlap of an exact directed pair OR its reverse.

    Checked on canonical molecular keys, not raw strings: a reversed pair re-spelled is
    the same leak.
    """
    byp = defaultdict(set)
    for a, b, p in zip(ann['parent_key'], ann['product_key'], ann['partition']):
        if isinstance(a, str) and isinstance(b, str) and a and b:
            byp[(a, b)].add(p)
    fwd = {k: sorted(v) for k, v in byp.items() if len(v) > 1}
    rev = {}
    for (a, b), parts in byp.items():
        other = byp.get((b, a))
        if other and (parts | other) - parts:
            rev[(a, b)] = sorted(parts | other)
    train_dev_fwd = {k: v for k, v in fwd.items()
                     if 'train' in v and 'validation' in v}
    train_dev_rev = {k: v for k, v in rev.items()
                     if 'train' in v and 'validation' in v}
    return {
        'distinct_directed_pairs': len(byp),
        'directed_pairs_in_multiple_partitions': len(fwd),
        'directed_pairs_train_and_validation': len(train_dev_fwd),
        'reversed_pairs_in_multiple_partitions': len(rev),
        'reversed_pairs_train_and_validation': len(train_dev_rev),
        'clean': not train_dev_fwd and not train_dev_rev,
        'examples': {('%s>>%s' % k)[:140]: v
                     for k, v in list(train_dev_fwd.items())[:3]},
    }


def freeze_dev_regression_panel(ann: pd.DataFrame, *, n: int = 24,
                                seed: int = SEED) -> dict:
    """A tiny dev-only regression panel, frozen from TRAINING-SIDE development folds.

    Final split ownership is unresolved, so this panel deliberately does NOT come from
    the test partition: it is drawn from the validation fold of the provisional split and
    is labelled dev-only. It exists to catch a regression, never to report a score.
    """
    sub = ann[(ann.partition == 'validation') & ann['parent_smiles'].ne('') &
              ann['objective'].ne('') & ann['product_smiles'].ne('')]
    if not len(sub):
        return {'rows': [], 'report': {'n': 0, 'reason': 'validation fold has no complete row'}}
    order = sorted(sub.index, key=lambda i: int(hashlib.sha256(
        ('devreg|%d|%s' % (seed, sub.at[i, 'pair_uid'])).encode()).hexdigest()[:12], 16))
    picked, papers = [], set()
    for i in order:
        p = sub.at[i, 'paper_id']
        if p in papers:
            continue
        picked.append(i)
        papers.add(p)
        if len(picked) >= n:
            break
    return {'rows': picked,
            'report': {'n': len(picked), 'papers': len(papers),
                       'partition': 'validation (PROVISIONAL)',
                       'label': 'dev-only regression panel; never a reported score',
                       'seed': seed}}
