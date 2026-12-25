#!/usr/bin/env python3
"""Rebuild the ANSWER KEY for CF-v93-Claude-2K, using the IDENTICAL ChEMBL query the
GPT-3K key was built with.

WHY THIS EXISTS
---------------
Structural resolution in the production pipeline (export_review_package.py) resolves an
extractor's parent/product LABELS to SMILES by lookup in `ANSWER_KEY_DO_NOT_SHIP.json`.
The Claude cohort was staged without one. The GPT-3K key covers exactly 300 of the Claude
cohort's 2,298 staged papers -- the shared-300 -- and none of the 1,998 fresh papers. Run
against the GPT key alone, every fresh Claude pair would resolve to no structure and every
`use_*` flag would read as ineligible: a pipeline artifact indistinguishable from a finding.

This is NOT a new extraction and NOT a parallel reimplementation. It reruns the key-building
half of experiments/covalentformer/v9/build_v9_tasks.py (lines 166-185) verbatim in SQL:

    select cr.compound_key, count(distinct cr.molregno)
      from compound_records cr
     where cr.doc_id=? and cr.compound_key is not null
     group by cr.compound_key order by cr.compound_key

    select cs.canonical_smiles, cr.molregno
      from compound_records cr
      left join compound_structures cs on cs.molregno=cr.molregno
     where cr.doc_id=? and cr.compound_key=?

giving key[doc_id][compound_key] = [{smiles, molregno}, ...], the same shape and the same
ChEMBL 36 release the GPT key was cut from.

WHAT MAKES IT VERIFIABLE
------------------------
`--verify-shared` rebuilds the 300 shared papers from ChEMBL and diffs them against the
GPT-3K key entry for entry. If the two agree, the query here IS the query that produced the
GPT key, and the fresh-paper entries it writes are the same operation applied to different
papers. If they disagree, the key is NOT comparable across engines and the run stops: an
asymmetry here would silently invalidate Workstream 3's comparison, which is the one thing
this file must not do.

The label-count gate (MIN_LABELS/MAX_LABELS) in build_v9_tasks.py is a TASK-SELECTION
criterion, already applied when the cohort was drawn (DRAW_CLAUDE_COHORT.json). It is
deliberately not re-applied here: this writes the key for the papers that were actually
staged, and gating now would drop structures for papers whose submissions already exist.
"""
import argparse, glob, json, os, sqlite3, sys, collections, datetime, hashlib

DEF_DB = 'data/chembl_db/chembl/36/chembl_36.db'
GPT_KEY = 'data/v9_3_prod3000/ANSWER_KEY_DO_NOT_SHIP.json'


def labels_for(cx, doc_id):
    """label -> [{smiles, molregno}] for one ChEMBL doc_id. Identical SQL to build_v9_tasks."""
    labs = cx.execute(
        '''select cr.compound_key, count(distinct cr.molregno)
             from compound_records cr
            where cr.doc_id=? and cr.compound_key is not null
            group by cr.compound_key order by cr.compound_key''', (doc_id,)).fetchall()
    out = {}
    for k, _n in labs:
        mols = cx.execute(
            '''select cs.canonical_smiles, cr.molregno
                 from compound_records cr
                 left join compound_structures cs on cs.molregno=cr.molregno
                where cr.doc_id=? and cr.compound_key=?''', (doc_id, k)).fetchall()
        out[k] = [{'smiles': s, 'molregno': mr} for s, mr in mols]
    return out


def staged_papers(cohort):
    """Every paper with a staged task packet. The packet is what an extractor was given."""
    return sorted({os.path.basename(f)[:-5]
                   for f in glob.glob(os.path.join(cohort, 'workspaces/*/tasks/*.json'))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', default='data/v93_claude_cohort')
    ap.add_argument('--chembl-db', default=DEF_DB)
    ap.add_argument('--gpt-key', default=GPT_KEY)
    ap.add_argument('--out', default='data/v93_claude_cohort/ANSWER_KEY_DO_NOT_SHIP.json')
    ap.add_argument('--report', default='data/v93_claude_cohort/ANSWER_KEY_BUILD.json')
    ap.add_argument('--verify-shared', action='store_true',
                    help='diff the 300 shared papers against the GPT-3K key; abort on mismatch')
    a = ap.parse_args()

    papers = staged_papers(a.cohort)
    print('staged papers: %d' % len(papers))
    cx = sqlite3.connect('file:%s?mode=ro' % a.chembl_db, uri=True)

    gpt = json.load(open(a.gpt_key, encoding='utf-8'))
    gpt_docs = set(gpt)

    key, stats = {}, collections.Counter()
    no_doc, resolved_counts = [], []
    for p in papers:
        doc = p[4:] if p.startswith('doc_') else p
        ent = labels_for(cx, int(doc)) if doc.isdigit() else {}
        if not ent:
            no_doc.append(p)
            stats['papers_with_no_chembl_labels'] += 1
            continue
        key[doc] = ent
        stats['papers_with_labels'] += 1
        nres = sum(1 for v in ent.values() if any(m['smiles'] for m in v))
        resolved_counts.append(nres)
        stats['labels_total'] += len(ent)
        stats['labels_with_a_structure'] += nres
        stats['labels_ambiguous_multi_molregno'] += sum(1 for v in ent.values() if len(v) > 1)

    # ---- the comparability check ------------------------------------------------
    verify = {}
    if a.verify_shared:
        shared = [p for p in papers if (p[4:] if p.startswith('doc_') else p) in gpt_docs]
        agree = dis = 0
        examples = []
        for p in shared:
            doc = p[4:] if p.startswith('doc_') else p
            mine = key.get(doc, {})
            theirs = gpt[doc]
            # compare label -> sorted (smiles, molregno) multisets
            cf = lambda d: {k: sorted((m.get('smiles'), m.get('molregno')) for m in v)
                            for k, v in d.items()}
            if cf(mine) == cf(theirs):
                agree += 1
            else:
                dis += 1
                if len(examples) < 5:
                    mk, tk = set(mine), set(theirs)
                    examples.append({'paper': p, 'labels_only_mine': sorted(mk - tk)[:5],
                                     'labels_only_gpt': sorted(tk - mk)[:5],
                                     'n_labels_mine': len(mk), 'n_labels_gpt': len(tk)})
        verify = {'shared_papers_compared': len(shared), 'identical': agree,
                  'different': dis, 'examples': examples}
        print('verify shared-300 vs GPT-3K key: %d identical, %d different' % (agree, dis))
        if dis:
            json.dump(verify, open(a.report + '.FAILED', 'w'), indent=1)
            sys.exit('ABORT: the rebuilt key does not reproduce the GPT key on the shared '
                     'papers, so structural resolution would NOT be identical across engines. '
                     'Nothing written. See %s.FAILED' % a.report)

    json.dump(key, open(a.out, 'w'))
    blob = open(a.out, 'rb').read()
    rep = dict(built_at=datetime.datetime.now().isoformat(timespec='seconds'),
               chembl_db=a.chembl_db, cohort=a.cohort, out=a.out,
               sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob),
               staged_papers=len(papers), papers_in_key=len(key),
               papers_with_no_chembl_labels=no_doc[:50],
               n_papers_with_no_chembl_labels=len(no_doc),
               stats=dict(sorted(stats.items())), verify_shared=verify,
               method=('identical SQL to experiments/covalentformer/v9/build_v9_tasks.py '
                       'lines 166-185; ChEMBL 36; no label-count gate (task-selection '
                       'criterion, already applied at draw time)'))
    json.dump(rep, open(a.report, 'w'), indent=1)
    print('key -> %s  (%d papers, NEVER ship this)' % (a.out, len(key)))
    print('report -> %s' % a.report)
    for k, v in sorted(stats.items()):
        print('   %-36s %d' % (k, v))


if __name__ == '__main__':
    main()
