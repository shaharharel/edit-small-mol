"""Cofold coverage of the v8 labelled pairs, split by WHO extracted them.

Two extractions were run against disjoint paper sets:
  * mine      -- lit_v8_next2k_SEND  (1,467 papers answered)
  * external  -- lit_v8_3k_SEND      (1,841 papers answered, delivered as lit_v8_combined_answers)
The answer files carry only pair_id (`<doc_id>-<nn>`), so the molecules come from the matching
task package, not from the answers.

WHAT COUNTS AS COVERED. Training needs one Boltz complex per (input molecule, protein). The key is
CHEMBL<mol>__CHEMBL<target>, matching how the rest of the pipeline indexes complexes. A pair is
covered if that key is in the existing inventory OR in the queue currently running on A/B.

THE PROTEIN IS NOT ALWAYS THE PAIR'S OWN TARGET. Only 28.8% of ChEMBL assays have a single-protein
target, so where the pair's target row has no sequence we fall back to the best sequenced target in
the SAME document -- the same rule build_cofold_queue.py used, so the keys line up.
"""
import argparse
import collections
import glob
import json
import os
import sqlite3


def answered_pairs(answers_dir, tasks_dir):
    """(doc_id, smiles_before, target_chembl_id) for every pair in an ANSWERED paper."""
    out = []
    missing_tasks = 0
    for af in glob.glob(os.path.join(answers_dir, '*.jsonl')):
        doc = os.path.basename(af)[6:-6]
        tf = os.path.join(tasks_dir, 'paper_%s.json' % doc)
        if not os.path.exists(tf):
            missing_tasks += 1
            continue
        try:
            t = json.load(open(tf))
        except Exception:
            missing_tasks += 1
            continue
        for p in (t.get('pairs') or []):
            out.append((int(t['doc_id']), p.get('smiles_before'), p.get('target_chembl_id')))
    return out, missing_tasks


def target_seq(cur, chembl_id):
    cur.execute(
        """SELECT cs.sequence FROM target_dictionary td
           JOIN target_components tc ON tc.tid = td.tid
           JOIN component_sequences cs ON cs.component_id = tc.component_id
           WHERE td.chembl_id = ? AND cs.sequence IS NOT NULL""", (chembl_id,))
    seqs = [r[0] for r in cur.fetchall() if r[0]]
    return max(seqs, key=len) if seqs else None


def doc_best_protein(cur, doc_id):
    cur.execute(
        """SELECT td.chembl_id, COUNT(act.activity_id) n
           FROM assays a JOIN target_dictionary td ON td.tid = a.tid
           LEFT JOIN activities act ON act.assay_id = a.assay_id
           WHERE a.doc_id = ? AND EXISTS (
                 SELECT 1 FROM target_components tc
                 JOIN component_sequences cs ON cs.component_id = tc.component_id
                 WHERE tc.tid = td.tid AND cs.sequence IS NOT NULL)
           GROUP BY td.tid ORDER BY n DESC LIMIT 1""", (doc_id,))
    r = cur.fetchone()
    return r[0] if r else None


def analyse(label, rows, cur, have, queued, smi2chembl):
    st = collections.Counter()
    need = {}
    seq_cache, doc_cache = {}, {}
    for doc, smi, tg in rows:
        mol = smi2chembl.get(smi)
        if not mol:
            st['input molecule not in ChEMBL'] += 1
            continue
        prot = tg
        if tg not in seq_cache:
            seq_cache[tg] = target_seq(cur, tg) if tg else None
        if not seq_cache[tg]:
            if doc not in doc_cache:
                doc_cache[doc] = doc_best_protein(cur, doc)
            prot = doc_cache[doc]
            if not prot:
                st['no protein anywhere in the document'] += 1
                continue
        key = '%s__%s' % (mol, prot)
        if key in have:
            st['COVERED (complex already on disk)'] += 1
        elif key in queued:
            st['COVERED (in the queue now finishing)'] += 1
        else:
            st['NEEDS COFOLDING'] += 1
            need[key] = need.get(key, 0) + 1
    print('  %s' % label)
    print('    pairs answered %d' % len(rows))
    for k, v in st.most_common():
        print('      %-38s %6d  (%.1f%%)' % (k, v, 100.0 * v / max(1, len(rows))))
    print('    DISTINCT new cofold jobs needed: %d  (covering %d pairs)'
          % (len(need), sum(need.values())))
    return need


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--base', default=os.path.expanduser('~/Downloads/covalentformer_labelling_task'))
    ap.add_argument('--have', default='/tmp/cofold_pairs.txt')
    ap.add_argument('--queue-a', default='results/v8/cofold_run_A.jsonl')
    ap.add_argument('--queue-b', default='results/v8/cofold_run_B.jsonl')
    ap.add_argument('--out-needed', default='results/v8/cofold_needed_external.jsonl')
    ap.add_argument('--write', action='store_true', help='write the new queue for what is missing')
    a = ap.parse_args()

    have = {l.strip() for l in open(a.have) if l.strip()} if os.path.exists(a.have) else set()
    queued = set()
    for q in (a.queue_a, a.queue_b):
        if os.path.exists(q):
            for l in open(q):
                if l.strip():
                    j = json.loads(l)
                    queued.add('%s__%s' % (j['mol_chembl'], j['target_chembl']))
    print('  inventory: %d complexes on disk, %d in the running queue' % (len(have), len(queued)))
    print()

    sets = {
        'MINE      (lit_v8_next2k_SEND)':
            (os.path.join(a.base, 'lit_v8_next2k_SEND', 'answers'),
             os.path.join(a.base, 'lit_v8_next2k_SEND', 'tasks')),
        'EXTERNAL  (lit_v8_combined_answers x lit_v8_3k_SEND/tasks)':
            (os.path.join(a.base, 'lit_v8_combined_answers'),
             os.path.join(a.base, 'lit_v8_3k_SEND', 'tasks')),
    }

    cx = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = cx.cursor()

    allrows = {}
    smis = set()
    for label, (ans, tsk) in sets.items():
        rows, miss = answered_pairs(ans, tsk)
        allrows[label] = rows
        smis |= {s for _, s, _ in rows if s}
        if miss:
            print('  %s: %d answered papers had NO task file (skipped)' % (label.split()[0], miss))

    cur.execute('CREATE TEMP TABLE w(smi TEXT PRIMARY KEY)')
    cur.executemany('INSERT OR IGNORE INTO w VALUES (?)', ((s,) for s in smis))
    cur.execute("""SELECT w.smi, md.chembl_id FROM w
                   JOIN compound_structures cs ON cs.canonical_smiles = w.smi
                   JOIN molecule_dictionary md ON md.molregno = cs.molregno""")
    smi2chembl = dict(cur.fetchall())
    print('  input molecules resolved to ChEMBL ids: %d of %d distinct' % (len(smi2chembl), len(smis)))
    print()

    needs = {}
    for label, rows in allrows.items():
        needs[label] = analyse(label, rows, cur, have, queued, smi2chembl)
        print()

    ext_need = [k for lbl, n in needs.items() if lbl.startswith('EXTERNAL') for k in n]
    mine_need = [k for lbl, n in needs.items() if lbl.startswith('MINE') for k in n]
    both = set(ext_need) & set(mine_need)
    print('  combined new jobs: %d distinct (%d shared between the two extractions)'
          % (len(set(ext_need) | set(mine_need)), len(both)))


if __name__ == '__main__':
    main()
