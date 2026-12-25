"""Build the Boltz cofold queue for the v8 labelled pairs: input molecule x its ChEMBL protein.

WHAT TRAINING NEEDS. One complex per (input molecule, protein) so a pair can be conditioned on the
pocket. The input molecule is `smiles_before`; the protein is the pair's own ChEMBL target where
that target has a sequence, and otherwise the best sequenced target in the SAME ChEMBL document --
because 4,618 of the 14,759 labelled pairs carry a target row that names an organism, a cell line or
a placeholder rather than a protein, and 66% of those documents do contain a real protein. Only
28.8% of ChEMBL assays have a SINGLE PROTEIN target, so taking the pair's target field at face value
would discard most of the corpus.

THE LENGTH CAP IS A DELIBERATE CHOICE, NOT A DEFAULT. A previous queue in this programme used a
1,187-residue cap and silently dropped EGFR at 1,210 aa -- and with it all 82 covalent anchors, the
most important targets in the set. So this script does not impose a cap: it reports the length
distribution and the cost of each candidate cap, including which named targets each one would drop,
and takes the cap as an argument. A cap that removes a programme target is worse than a slow job.

Jobs are deduplicated on (molecule, protein) because input molecules repeat heavily -- a hub anchor
can serve 24 pairs -- so the job count is far below the pair count.
"""
import argparse
import collections
import glob
import json
import os
import sqlite3


def labelled_pairs(pkg):
    """(doc_id, smiles_before, target_chembl_id) for every ANSWERED pair."""
    out = []
    for af in glob.glob(os.path.join(pkg, 'answers', '*.jsonl')):
        doc = os.path.basename(af)[6:-6]
        tf = os.path.join(pkg, 'tasks', 'paper_%s.json' % doc)
        if not os.path.exists(tf):
            continue
        try:
            t = json.load(open(tf))
        except Exception:
            continue
        for p in (t.get('pairs') or []):
            out.append((int(t['doc_id']), p.get('smiles_before'), p.get('target_chembl_id')))
    return out


def target_seq(cur, chembl_id):
    """Longest sequence for a target, or None. Multi-chain targets return the longest chain."""
    cur.execute(
        """SELECT cs.sequence FROM target_dictionary td
           JOIN target_components tc ON tc.tid = td.tid
           JOIN component_sequences cs ON cs.component_id = tc.component_id
           WHERE td.chembl_id = ? AND cs.sequence IS NOT NULL""", (chembl_id,))
    seqs = [r[0] for r in cur.fetchall() if r[0]]
    return max(seqs, key=len) if seqs else None


def doc_best_protein(cur, doc_id):
    """The sequenced target in this document with the most activities."""
    cur.execute(
        """SELECT td.chembl_id, td.pref_name, COUNT(act.activity_id) n
           FROM assays a JOIN target_dictionary td ON td.tid = a.tid
           LEFT JOIN activities act ON act.assay_id = a.assay_id
           WHERE a.doc_id = ? AND EXISTS (
                 SELECT 1 FROM target_components tc
                 JOIN component_sequences cs ON cs.component_id = tc.component_id
                 WHERE tc.tid = td.tid AND cs.sequence IS NOT NULL)
           GROUP BY td.tid ORDER BY n DESC LIMIT 1""", (doc_id,))
    return cur.fetchone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--pkg', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/lit_v8_next2k_SEND'))
    ap.add_argument('--have', default='/tmp/cofold_pairs.txt',
                    help='existing CHEMBLmol__CHEMBLtarget complexes, one per line')
    ap.add_argument('--max-aa', type=int, default=0,
                    help='drop proteins longer than this; 0 = no cap (report only)')
    ap.add_argument('--out', default='results/v8/cofold_queue.jsonl')
    a = ap.parse_args()

    have = set()
    if os.path.exists(a.have):
        have = {l.strip() for l in open(a.have) if l.strip()}

    cx = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = cx.cursor()
    rows = labelled_pairs(a.pkg)

    smis = {s for _, s, _ in rows if s}
    cur.execute("CREATE TEMP TABLE w(smi TEXT PRIMARY KEY)")
    cur.executemany("INSERT OR IGNORE INTO w VALUES (?)", ((s,) for s in smis))
    cur.execute("""SELECT w.smi, md.chembl_id FROM w
                   JOIN compound_structures cs ON cs.canonical_smiles = w.smi
                   JOIN molecule_dictionary md ON md.molregno = cs.molregno""")
    s2c = dict(cur.fetchall())

    seq_cache, doc_cache = {}, {}
    jobs = {}
    st = collections.Counter()
    for doc, smi, tg in rows:
        mol = s2c.get(smi)
        if not mol:
            st['input molecule not in ChEMBL'] += 1
            continue
        prot, pref = tg, None
        if tg not in seq_cache:
            seq_cache[tg] = target_seq(cur, tg) if tg else None
        seq = seq_cache[tg]
        if not seq:                                   # recover from the document
            if doc not in doc_cache:
                doc_cache[doc] = doc_best_protein(cur, doc)
            r = doc_cache[doc]
            if not r:
                st['no protein anywhere in the document'] += 1
                continue
            prot, pref, _ = r
            if prot not in seq_cache:
                seq_cache[prot] = target_seq(cur, prot)
            seq = seq_cache[prot]
            st['protein RECOVERED from the document'] += 1
        else:
            st['protein from the pair\'s own target'] += 1
        key = '%s__%s' % (mol, prot)
        if key in have:
            st['complex already exists'] += 1
            continue
        j = jobs.setdefault(key, {'mol_chembl': mol, 'smiles': smi, 'target_chembl': prot,
                                  'target_pref': pref, 'seq_len': len(seq), 'n_pairs': 0})
        j['n_pairs'] += 1

    print('labelled pairs: %d' % len(rows))
    for k, v in st.most_common():
        print('  %-44s %6d' % (k, v))
    print()
    print('DISTINCT COFOLD JOBS (molecule x protein), before any length cap: %d' % len(jobs))
    print('  covering %d pairs' % sum(j['n_pairs'] for j in jobs.values()))
    print()

    lens = sorted(j['seq_len'] for j in jobs.values())
    print('  protein length distribution over the jobs:')
    for q in (50, 75, 90, 95, 99, 100):
        print('    p%-3d %5d aa' % (q, lens[min(len(lens) - 1, int(q / 100 * len(lens)))]))
    print()
    print('  cost of each candidate cap:')
    for cap in (800, 1000, 1187, 1400, 1800, 2500):
        keep = [j for j in jobs.values() if j['seq_len'] <= cap]
        drop = [j for j in jobs.values() if j['seq_len'] > cap]
        names = sorted({(j['target_pref'] or j['target_chembl']) for j in drop})
        print('    <=%4d aa : keep %5d jobs (%5d pairs)  drop %4d jobs  e.g. %s'
              % (cap, len(keep), sum(j['n_pairs'] for j in keep), len(drop),
                 ', '.join(n[:28] for n in names[:3]) or '-'))

    sel = [j for j in jobs.values() if not a.max_aa or j['seq_len'] <= a.max_aa]
    sel.sort(key=lambda j: -j['n_pairs'])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as fh:
        for j in sel:
            fh.write(json.dumps(j) + '\n')
    print()
    print('  wrote %d jobs to %s%s'
          % (len(sel), a.out, '' if not a.max_aa else ' (cap %d aa)' % a.max_aa))


if __name__ == '__main__':
    main()
