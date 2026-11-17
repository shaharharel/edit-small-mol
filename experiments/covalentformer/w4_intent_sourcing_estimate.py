#!/usr/bin/env python
"""How many pocket-bearing, within-assay, affinity-IMPROVING pairs are there, and for how many
could a chemist's INTENT plausibly be recovered from the paper they came from?

    python experiments/covalentformer/w4_intent_sourcing_estimate.py \
        --out data/w3_analysis/w4_intent_sourcing.json

THE TWO QUESTIONS, AND WHY THE FIRST IS NOT 274,660.

(1) "do we have 250k affinity-improving same-assay pairs?" Every pair has a direction, so after
orienting weak->strong EVERY pair is nominally improving and the headline count is meaningless. The
number that matters is how many improve by enough to be a med-chem decision rather than assay
scatter. Within-assay reproducibility in ChEMBL is ~0.3-0.4 log units (Landrum & Riniker 2024), so
|delta| tiers are reported and the >=0.5 / >=1.0 tiers are the honest answers.

(2) "for how many can we extract intent from their paper?" A pair is paper-recoverable only if the
assay it was measured in points at a document that actually exists and that we could read. ChEMBL
gives `assays.doc_id -> docs(pubmed_id, doi, journal, year)`. Two filters are applied and reported
separately, because they fail for different reasons:

  REACHABLE: the doc has a DOI or a PubMed id at all. Many ChEMBL docs are deposited datasets or
  patents with no article behind them.

  READABLE: the publisher. We established this session that Elsevier refuses our key
  (AUTHENTICATION_ERROR) and that abstracts alone state programme-level drivers, not per-analogue
  rationale -- so a paywalled Elsevier paper is NOT a source of intent for us today even though its
  DOI resolves. The DOI prefix is the only publisher signal in ChEMBL, so the split is by prefix.

WHY PAIRS-PER-DOC IS THE DECIDING RATIO. One paper read yields intent for every pair measured in its
assays. If the distribution is as concentrated as the cofold hub distribution, a few hundred papers
cover a large share of the corpus, and manual or agentic reading becomes finite work. That curve is
the actual deliverable here.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections import Counter, defaultdict

DB = os.path.expanduser('~/.data/chembl/36/chembl_36.db')
EVID = 'data/pdb_mirror/v7_evidence.jsonl'
PAIRS = 'data/overlapping_assays/extracted/shared_pairs_deduped.csv'

# DOI prefix -> publisher, and whether full text is plausibly reachable for us TODAY.
# Elsevier is marked unreachable on evidence, not on principle: the key we hold was refused.
PUBLISHER = {
    '10.1016': ('Elsevier', False),
    '10.1021': ('ACS', False),
    '10.1002': ('Wiley', False),
    '10.1039': ('RSC', False),
    '10.1007': ('Springer', False),
    '10.1080': ('Taylor & Francis', False),
    '10.1124': ('ASPET', False),
    '10.1074': ('JBC (open archive)', True),
    '10.1371': ('PLOS', True),
    '10.3390': ('MDPI', True),
    '10.1186': ('BMC', True),
    '10.1038': ('Nature', False),
    '10.1093': ('OUP', False),
    '10.1136': ('BMJ', False),
    '10.4155': ('Future Science', False),
    '10.1517': ('Informa', False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=DB)
    ap.add_argument('--evidence', default=EVID)
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    import pandas as pd

    # ---- 1. the targets we have a pocket for (at least one deposited structure) ----
    accs = set()
    with open(a.evidence) as fh:
        for line in fh:
            try:
                accs.add(json.loads(line)['target'])
            except Exception:
                pass
    print('UniProt accessions with a crystal pocket   %d' % len(accs))

    con = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = con.cursor()
    tids = set()
    accl = sorted(accs)
    for i in range(0, len(accl), 800):
        chunk = accl[i:i + 800]
        q = ('SELECT DISTINCT td.chembl_id FROM target_dictionary td '
             'JOIN target_components tc ON tc.tid = td.tid '
             'JOIN component_sequences cs ON cs.component_id = tc.component_id '
             'WHERE cs.accession IN (%s)' % ','.join('?' * len(chunk)))
        tids.update(r[0] for r in cur.execute(q, chunk))
    print('  -> ChEMBL target ids                     %d' % len(tids))

    # ---- 2. within-assay pairs on those targets, by improvement magnitude ----
    df = pd.read_csv(a.pairs, usecols=['target_chembl_id', 'is_within_assay', 'delta',
                                       'assay_id_a', 'assay_id_b', 'mol_a_id', 'mol_b_id'])
    w = df[(df.is_within_assay == 1) & (df.target_chembl_id.isin(tids))].copy()
    w['adelta'] = w.delta.abs()
    print('\nwithin-assay pairs on pocket-bearing targets %d' % len(w))
    print('  targets represented                        %d' % w.target_chembl_id.nunique())
    tiers = {}
    for t in (0.0, 0.3, 0.5, 1.0, 1.5, 2.0):
        n = int((w.adelta >= t).sum())
        tiers['>=%.1f' % t] = n
        print('  |delta| >= %.1f log  %8d  (%5.1f%%)' % (t, n, 100.0 * n / max(1, len(w))))
    print('  NOTE within-assay reproducibility is ~0.3-0.4 log, so the >=0.5 tier is the first one')
    print('       where the improvement outruns the noise of the experiment it came from.')

    # ---- 3. the document behind each pair ----
    # within-assay means both measurements share an assay; take assay_id_a as the pair's assay.
    assays = sorted(set(int(x) for x in w.assay_id_a.dropna().unique()))
    doc_of = {}
    docmeta = {}
    for i in range(0, len(assays), 800):
        chunk = assays[i:i + 800]
        q = ('SELECT ass.assay_id, d.doc_id, d.pubmed_id, d.doi, d.journal, d.year, d.doc_type '
             'FROM assays ass LEFT JOIN docs d ON d.doc_id = ass.doc_id '
             'WHERE ass.assay_id IN (%s)' % ','.join('?' * len(chunk)))
        for aid, did, pmid, doi, jrnl, yr, dtype in cur.execute(q, chunk):
            doc_of[aid] = did
            if did is not None:
                docmeta[did] = {'pubmed_id': pmid, 'doi': doi, 'journal': jrnl,
                                'year': yr, 'doc_type': dtype}

    w['doc_id'] = w.assay_id_a.map(lambda x: doc_of.get(int(x)) if x == x else None)

    def bucket(did):
        m = docmeta.get(did)
        if m is None:
            return 'no document'
        if m['doc_type'] == 'PATENT':
            return 'patent'
        if not m['doi'] and not m['pubmed_id']:
            return 'no doi/pubmed'
        pref = (m['doi'] or '').split('/')[0]
        name, open_ok = PUBLISHER.get(pref, ('other/unknown', False))
        return ('open: ' if open_ok else 'paywalled: ') + name

    print('\n--- paper reachability, all %d within-assay pairs ---' % len(w))
    for tier_name, sub in (('all', w), ('|delta|>=0.5', w[w.adelta >= 0.5])):
        b = Counter(bucket(d) for d in sub.doc_id)
        ndoc = sub.doc_id.nunique()
        print('\n%s  (%d pairs, %d distinct documents, %.1f pairs/doc)'
              % (tier_name, len(sub), ndoc, len(sub) / max(1, ndoc)))
        for k, v in b.most_common():
            print('    %-28s %8d  (%5.1f%%)' % (k, v, 100.0 * v / max(1, len(sub))))
        openp = sum(v for k, v in b.items() if k.startswith('open'))
        print('    %-28s %8d  (%5.1f%%)  <- full text we can actually fetch today'
              % ('OPEN TOTAL', openp, 100.0 * openp / max(1, len(sub))))

    # ---- 4. the curve that decides whether reading papers is finite work ----
    sub = w[w.adelta >= 0.5]
    per_doc = Counter(d for d in sub.doc_id if d is not None)
    order = [n for _, n in per_doc.most_common()]
    tot = sum(order)
    print('\n--- pairs covered by reading the top-N most productive papers (|delta|>=0.5) ---')
    print('    %d documents cover %d pairs' % (len(order), tot))
    cum = 0
    marks = [10, 25, 50, 100, 250, 500, 1000, 2000, 5000]
    curve = {}
    for i, n in enumerate(order, 1):
        cum += n
        if i in marks or i == len(order):
            curve[i] = cum
            print('      top %5d papers -> %7d pairs  (%5.1f%%)  %6.1f pairs/paper'
                  % (i, cum, 100.0 * cum / max(1, tot), cum / i))

    # ---- 5. year distribution: a proxy for whether the paper is even digitised usefully ----
    yrs = Counter(docmeta[d]['year'] for d in sub.doc_id if d in docmeta and docmeta[d]['year'])
    recent = sum(v for k, v in yrs.items() if k and k >= 2010)
    print('\n    documents from 2010 or later: %d of %d (%.0f%%)'
          % (recent, sum(yrs.values()), 100.0 * recent / max(1, sum(yrs.values()))))

    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({'n_targets': len(tids), 'tiers': tiers, 'n_pairs': len(w),
                   'doc_curve_delta05': curve,
                   'buckets_all': dict(Counter(bucket(d) for d in w.doc_id)),
                   'buckets_delta05': dict(Counter(bucket(d) for d in sub.doc_id))},
                  open(a.out, 'w'), indent=1)
        print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
