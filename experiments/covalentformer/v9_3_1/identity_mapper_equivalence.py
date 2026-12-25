#!/usr/bin/env python3
"""Is the mapper I reproduced for this audit the SAME mapper that shipped structures to auditors?

The v9.3 blinded audit packets (data/v9_3_audit200/auditors/*/in/records.json) carry real
`parent_smiles` / `product_smiles`.  Those came from export_review_package.py, which joins the
pair's label to an ANSWER KEY file via `smiles_for` (exact label, then a unique case-folded
fallback, else None).  The answer key itself is build_v9_tasks.py's ChEMBL table.

This script closes the chain end to end, on the delivered records, by replaying two paths:
  A  on-disk answer key  + export_review_package.smiles_for   -> delivered SMILES ?
  B  a FRESH ChEMBL 36 query (this audit's own rebuild)       -> delivered SMILES ?

If both reproduce every delivered structure, then the accuracy measured against the rebuild is
accuracy of the production mapper, not of a lookalike.  READ ONLY.
"""
from __future__ import annotations
import argparse, collections, glob, json, os, re, sqlite3, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def doc_num(x):
    m = re.match(r'^doc[_-]?(\d+)$', str(x or '').strip(), re.I)
    return m.group(1) if m else str(x or '').strip()


def chembl_index(db, docs):
    """The production query of build_v9_tasks.py, re-issued here."""
    cx = sqlite3.connect('file:%s?mode=ro' % db, uri=True)
    out = {}
    for d in docs:
        m = collections.OrderedDict()
        for k, s in cx.execute(
                'select cr.compound_key, cs.canonical_smiles from compound_records cr '
                'left join compound_structures cs on cs.molregno = cr.molregno '
                'where cr.doc_id = ? and cr.compound_key is not null', (int(d),)):
            if s and str(k) not in m:
                m[str(k)] = s                   # first structure wins, as the key builder does
        out[d] = m
    cx.close()
    return out


def lookup(d, label):
    lab = str(label or '').strip()
    if lab in d:
        return d[lab]
    folded = [k for k in d if k.strip().lower() == lab.lower()]
    return d[folded[0]] if len(folded) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', default='data/v9_3_audit200/auditors/*/in/records.json')
    ap.add_argument('--answer-key', default='data/v9_3_run_cohort/ANSWER_KEY_DO_NOT_SHIP.json')
    ap.add_argument('--db', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    recs = {}
    for f in sorted(glob.glob(a.records)):
        for r in json.load(open(f)):
            recs.setdefault(r['pair_uid'], r)

    from export_review_package import answer_key, smiles_for
    keyidx = answer_key(a.answer_key)
    docs = sorted({doc_num(r['paper_id']) for r in recs.values()})
    fresh = chembl_index(a.db, docs)

    tally = collections.Counter()
    diffs = []
    for uid, r in sorted(recs.items()):
        pid = r['paper_id']; d = doc_num(pid)
        for side, lab_f, smi_f in (('parent', 'parent_label', 'parent_smiles'),
                                   ('product', 'product_label', 'product_smiles')):
            lab = r.get(lab_f); delivered = (r.get(smi_f) or '') or None
            A = smiles_for(keyidx, pid, lab)
            B = lookup(fresh.get(d, {}), lab)
            tally['endpoints'] += 1
            tally['delivered_has_structure'] += bool(delivered)
            tally['A_key_replay_matches'] += (A == delivered)
            tally['B_fresh_chembl_matches'] += (B == delivered)
            tally['A_eq_B'] += (A == B)
            if not (A == delivered and B == delivered):
                diffs.append({'pair_uid': uid, 'side': side, 'label': lab,
                              'delivered': delivered, 'answer_key_replay': A,
                              'fresh_chembl': B})
    rep = {'n_records': len(recs), 'n_papers': len(docs), 'tally': dict(tally),
           'disagreements': diffs}
    json.dump(rep, open(a.out, 'w'), indent=1)
    n = tally['endpoints']
    print('records %d  papers %d  endpoints %d' % (len(recs), len(docs), n))
    print('  delivered carries a structure       %d/%d' % (tally['delivered_has_structure'], n))
    print('  A answer-key replay == delivered    %d/%d' % (tally['A_key_replay_matches'], n))
    print('  B fresh ChEMBL 36   == delivered    %d/%d' % (tally['B_fresh_chembl_matches'], n))
    print('  A == B                              %d/%d' % (tally['A_eq_B'], n))
    for x in diffs[:10]:
        print('   DIFF %s %s label=%r delivered=%s key=%s fresh=%s'
              % (x['pair_uid'], x['side'], x['label'],
                 (x['delivered'] or '-')[:40], (x['answer_key_replay'] or '-')[:40],
                 (x['fresh_chembl'] or '-')[:40]))
    print('-> %s' % a.out)


if __name__ == '__main__':
    main()
