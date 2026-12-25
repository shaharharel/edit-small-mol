"""ITEM 4 - extend target attribution to the Claude cohort, through the SAME code.

Reuses, UNMODIFIED, by import:
  w2_chembl_core.resolve_documents / load_document_activities / target_proteins /
  resolve_molecules            (ChEMBL 36 resolution, identical SQL)
  w2_target_attribution.classify         (the six attribution classes)
  w2_target_attribution.load_cofold_inputs
  w2_measurement_validation.endpoint_type

Nothing in this file re-implements an attribution rule.  If the GPT arm's rule changes, this
arm changes with it.

The two standing constraints are properties of `classify()` itself and are therefore
inherited rather than re-asserted here:
  * candidate activities are bounded by the PUBLICATION the pair came from, so a target is
    never assigned because the ligand was measured against that protein in some other paper;
  * absent ChEMBL evidence maps to `no_chembl_evidence`, never to a negative verdict about
    the extraction.
"""
from __future__ import annotations

import os
import pickle
import sys
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

REPO = '/Users/shaharharel/Documents/github/edit-small-mol'
for p in (REPO, os.path.join(REPO, 'experiments/covalentformer/v9_3_1'),
          os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import CLAUDE_TABLES, D5K, GPT_TABLES, dump, flag, must      # noqa: E402
from experiments.covalentformer.v9_3_1.w2_chembl_core import (           # noqa: E402
    connect, load_document_activities, resolve_documents, resolve_molecules, target_proteins)
from experiments.covalentformer.v9_3_1.w2_measurement_validation import (  # noqa: E402
    endpoint_type)
from experiments.covalentformer.v9_3_1.w2_target_attribution import (    # noqa: E402
    classify, load_cofold_inputs)

CACHE = os.path.join(D5K, 'w5', 'claude_chembl_cache.pkl')
OUT = os.path.join(D5K, 'target_attribution_claude.parquet')
SIX = ('directly_supported', 'multi_target_outcome_specific', 'plausible_unresolved',
       'unsuitable_endpoint', 'conflicting', 'no_chembl_evidence')


def build_cache():
    if os.path.exists(CACHE):
        print('reusing %s (%.0f MB)' % (CACHE, os.path.getsize(CACHE) / 1e6))
        with open(CACHE, 'rb') as fh:
            return pickle.load(fh)
    papers = pd.read_csv(os.path.join(CLAUDE_TABLES, 'papers.csv'))
    pairs = pd.read_csv(os.path.join(CLAUDE_TABLES, 'pairs.csv'), low_memory=False)
    must(len(papers) == 2297, 'Claude papers expected 2,297, got %d' % len(papers))
    con = connect()
    try:
        dois = sorted({d for d in papers['doi'].dropna().astype(str) if d.strip()})
        doc_map = resolve_documents(con, dois)
        print('documents: %d of %d DOIs resolve' % (len(doc_map), len(dois)), flush=True)
        must(len(doc_map) > 0, 'positive control failed: no Claude DOI resolved to a ChEMBL doc')
        docs = sorted(set(doc_map.values()))
        acts = load_document_activities(con, docs)
        print('activities: %d rows across %d documents'
              % (sum(len(v) for v in acts.values()), len(acts)), flush=True)
        tids = sorted({r['target'] for rows in acts.values() for r in rows if r.get('target')})
        prot = target_proteins(con, tids)
        print('targets: %d distinct; proteins resolved for %d' % (len(tids), len(prot)), flush=True)
    finally:
        con.close()
    smis = set(pairs['parent_smiles'].dropna()) | set(pairs['product_smiles'].dropna())
    keymap, smi2key, mstats = resolve_molecules(acts, smis)
    print('molecules: %s' % mstats, flush=True)
    blob = {'doi_to_doc': doc_map,
            'paper_to_doi': papers.set_index('paper_id')['doi'].to_dict(),
            'activities': acts, 'proteins': prot, 'chembl_key_to_id': keymap,
            'our_smiles_to_key': smi2key, 'molecule_stats': mstats,
            'chembl_release': 'ChEMBL_36'}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, 'wb') as fh:
        pickle.dump(blob, fh, protocol=4)
    print('cached -> %s (%.0f MB)' % (CACHE, os.path.getsize(CACHE) / 1e6))
    return blob


def main():
    cache = build_cache()
    acts, prot = cache['activities'], cache['proteins']
    doc_map, paper_doi = cache['doi_to_doc'], cache['paper_to_doi']
    keymap, smi2key = cache['chembl_key_to_id'], cache['our_smiles_to_key']
    cofold = load_cofold_inputs()
    must(len(cofold) > 0, 'positive control failed: cofold manifest loaded 0 ligands')
    print('cofold inputs: %d rows for %d distinct ligands'
          % (sum(len(v) for v in cofold.values()), len(cofold)), flush=True)

    pairs = pd.read_csv(os.path.join(CLAUDE_TABLES, 'pairs.csv'), low_memory=False)
    eps = pd.read_csv(os.path.join(CLAUDE_TABLES, 'episodes.csv'), low_memory=False)
    ph = pd.read_csv(os.path.join(CLAUDE_TABLES, 'pair_hypotheses.csv'), low_memory=False)
    oc = pd.read_csv(os.path.join(CLAUDE_TABLES, 'outcomes.csv'), low_memory=False)

    uq = flag(pairs, 'use_quantitative')
    sel = pairs[uq == 1].copy()
    must(len(sel) == 54268, 'Claude use_quantitative expected 54,268, got %d' % len(sel))

    # --- reasoning stratum, which is the prioritisation axis the brief asks for ----
    epi = eps.set_index('episode_uid')
    g = lambda c: sel['episode_uid'].map(epi[c]).astype('string').fillna('').str.strip()
    has_obj = g('objective').ne('')
    has_str = g('strategy').ne('')
    has_hyp = sel['pair_uid'].isin(set(ph['pair_uid']))
    gpt_papers = set(pd.read_parquet(os.path.join(GPT_TABLES, 'papers.parquet'))['paper_id'])
    sel['is_fresh'] = ~sel['paper_id'].isin(gpt_papers)
    sel['reasoning_stratum'] = (
        pd.Series('quantitative_only', index=sel.index)
        .mask(has_obj, 'objective')
        .mask(has_obj & has_hyp, 'objective_hypothesis')
        .mask(has_obj & has_hyp & has_str, 'complete_objective_hypothesis_strategy'))
    print('\nreasoning stratum x freshness (pairs):')
    print(pd.crosstab(sel['reasoning_stratum'], sel['is_fresh']))

    ocs = oc[oc['pair_uid'].isin(set(sel['pair_uid']))].copy()
    if 'outcome_is_placeholder' in ocs.columns:
        before = len(ocs)
        ocs = ocs[~ocs['outcome_is_placeholder'].astype(str).isin(('1', 'True', 'true'))]
        print('placeholder outcomes dropped: %d' % (before - len(ocs)))
    pr = sel.set_index('pair_uid')[['parent_smiles', 'product_smiles', 'reasoning_stratum',
                                   'is_fresh']]
    ocs = ocs.join(pr, on='pair_uid', rsuffix='_p')
    must(len(ocs) > 0, 'positive control failed: no Claude outcomes on eligible pairs')
    print('outcome rows %d over %d pairs' % (len(ocs), ocs['pair_uid'].nunique()), flush=True)

    by_doc_mol = {}
    for doc, rows in acts.items():
        for r in rows:
            by_doc_mol.setdefault((doc, r['mol']), []).append(r)

    now = datetime.now(timezone.utc).isoformat()
    recs = []
    for i, row in enumerate(ocs.itertuples(index=False)):
        doc = doc_map.get(paper_doi.get(row.paper_id))
        pk = smi2key.get(row.parent_smiles)
        qk = smi2key.get(row.product_smiles)
        pcid = keymap.get(pk) if pk else None
        qcid = keymap.get(qk) if qk else None
        prows = by_doc_mol.get((doc, pcid), []) if (doc and pcid) else []
        qrows = by_doc_mol.get((doc, qcid), []) if (doc and qcid) else []
        ep = endpoint_type(getattr(row, 'endpoint', None))
        r = classify(prows, qrows, acts.get(doc, []) if doc else [], ep)

        tgt = r.get('assigned_target')
        comps = prot.get(tgt, []) if tgt else []
        acc = [c['accession'] for c in comps if c.get('accession')]
        r.update({
            'target_name': comps[0]['target_name'] if comps else None,
            'target_organism': comps[0]['target_organism'] if comps else None,
            'n_protein_components': len([c for c in comps if c.get('accession')]),
            'accessions': ';'.join(sorted(set(acc))[:6]),
            'sequence_md5': ';'.join(sorted({c['sequence_md5sum'] for c in comps
                                             if c.get('sequence_md5sum')})[:4]),
            'sequence_length': comps[0].get('sequence_length') if comps else None,
        })
        cof = cofold.get(pcid, []) if pcid else []
        r['cofold_queued_for_parent'] = bool(cof)
        r['cofold_n_entries'] = len(cof)
        r['cofold_targets'] = ';'.join(sorted({c['cofold_target'] for c in cof})[:6])
        if tgt and cof:
            ct = {c['cofold_target'] for c in cof}
            r['cofold_target_matches_attribution'] = tgt in ct
            r['conflicts_with_cofold_input'] = tgt not in ct
        else:
            r['cofold_target_matches_attribution'] = None
            r['conflicts_with_cofold_input'] = None

        r.update({
            'outcome_uid': row.outcome_uid, 'pair_uid': row.pair_uid,
            'episode_uid': getattr(row, 'episode_uid', None), 'paper_id': row.paper_id,
            'reading_uid': getattr(row, 'reading_uid', None),
            'our_endpoint': getattr(row, 'endpoint', None),
            'reasoning_stratum': row.reasoning_stratum, 'is_fresh': bool(row.is_fresh),
            'chembl_doc': doc, 'document_resolved': bool(doc),
            'parent_chembl': pcid, 'product_chembl': qcid,
            'parent_resolved': bool(pcid), 'product_resolved': bool(qcid),
            'engine': 'CF-v93-Claude-2K', 'chembl_release': 'ChEMBL_36',
            'attributor_version': 'w2-attribution-1', 'run_timestamp': now,
        })
        recs.append(r)
        if i and i % 25000 == 0:
            print('   %d/%d' % (i, len(ocs)), flush=True)

    df = pd.DataFrame(recs)
    must(len(df) == len(ocs), 'row count changed during attribution')
    must(df['outcome_uid'].nunique() == len(df), 'outcome_uid is not unique - row unit broken')
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype('string')
    df.to_parquet(OUT, index=False)
    print('\nwrote %s: %d rows x %d cols' % (OUT, len(df), len(df.columns)))

    cls = Counter(df['attribution_class'].dropna())
    must(sum(cls.values()) == len(df), 'the six classes do not sum to the denominator')
    summ = {'engine': 'CF-v93-Claude-2K', 'row_unit': 'one row per OUTCOME',
            'denominator_outcome_rows': len(df),
            'denominator_distinct_pairs': int(df['pair_uid'].nunique()),
            'denominator_distinct_papers': int(df['paper_id'].nunique()),
            'six_classes': {k: int(cls.get(k, 0)) for k in SIX},
            'six_classes_pct': {k: round(100 * cls.get(k, 0) / len(df), 2) for k in SIX},
            'document_resolved': int((df['document_resolved'].astype(str) == 'True').sum()),
            'parent_resolved': int((df['parent_resolved'].astype(str) == 'True').sum()),
            'product_resolved': int((df['product_resolved'].astype(str) == 'True').sum()),
            'endpoint_type_unrecognised': int(
                (df['endpoint_type_recognised'].astype(str) == 'False').sum()),
            'assigned_target_populated': int(df['assigned_target'].notna().sum()),
            'cofold_queued_for_parent': int(
                (df['cofold_queued_for_parent'].astype(str) == 'True').sum()),
            'cofold_target_matches_attribution': int(
                (df['cofold_target_matches_attribution'].astype(str) == 'True').sum()),
            'conflicts_with_cofold_input': int(
                (df['conflicts_with_cofold_input'].astype(str) == 'True').sum()),
            'queued_rows_with_no_assigned_target': int(
                ((df['cofold_queued_for_parent'].astype(str) == 'True')
                 & df['assigned_target'].isna()).sum()),
            }
    print('\n%s' % summ['six_classes'])
    # by stratum and freshness
    summ['by_reasoning_stratum'] = {
        k: {kk: int(vv) for kk, vv in v.items()} for k, v in
        pd.crosstab(df['reasoning_stratum'], df['attribution_class']).to_dict('index').items()}
    summ['by_freshness'] = {
        str(k): {kk: int(vv) for kk, vv in v.items()} for k, v in
        pd.crosstab(df['is_fresh'].astype(str), df['attribution_class'])
        .to_dict('index').items()}
    dump('item4_claude_attribution_summary.json', summ)


if __name__ == '__main__':
    main()
