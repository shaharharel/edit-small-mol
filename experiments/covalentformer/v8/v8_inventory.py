"""What the v8 extraction actually contains, before any v8 training run is configured.

Four questions, one pass: how many pairs exist, how many carry a trainable REASON, how many have a
POCKET, how many have a ChEMBL POTENCY delta -- and the intersection, which is the only number that
sizes an M or R corpus.

THREE SOURCES, and they are disjoint by paper.
  internal  lit_v8_next2k_SEND          answers/ written here
  external  lit_v8_3k_SEND tasks x lit_v8_combined_answers
            -- of which lit_v8_3k_AGENT_ANSWERS papers were answered by OUR agent, not the vendor,
               so 'external' is reported split into vendor and agent
  pilot     ~/Downloads/lit_v8_100      the 100-paper round the v8 brief was validated on

THE PILOT HAS NO probe_only FIELD. That flag was added to the brief after the 100-paper round, so
the pilot's probe_only count is 0 by ABSENCE, not by honesty. Never pool it with the other two on
that column.

WHAT A ROW NEEDS TO BE TRAINABLE. build_v8_corpus.py's rules, applied here as counts rather than as
a corpus: drop not_a_design_pair / no_reason_in_paper / direction_wrong; keep
hypothesis_contradicted (a prospective thought that failed is still prospective). A pair has a REASON
if rationale_prospective is non-empty after those drops; series_rule is counted SEPARATELY and never
merged in -- see the v8_series_rule note, 88.8% of series-sourced text sits on not_a_design_pair.

POCKETS. Only stores naming directories CHEMBL<mol>__CHEMBL<target> can be looked up by pair, and
poses sit 4-5 levels below the store root; a shallow glob silently indexes fewer and the shortfall
reads as 'no cofold'. Patterns here are the ones verified in the pose-inventory note. The two
finished cofold runs on A and B are counted SEPARATELY as 'remote': those poses exist but have not
been pulled to this machine yet.

POTENCY. The task files carry potency_change_log10, computed from ChEMBL when the pair's two
molecules share an assay. Null means no shared-assay delta -- the pair is real but has no label.
"""
import argparse
import collections
import glob
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cofold_coverage_by_source import target_seq, doc_best_protein  # noqa: E402

# Pose stores are NOT enumerated by glob here. Every hand-written glob so far has missed a store
# or a depth (w4_cifs and pocketpair_stereo_cifs sit 4 levels down and were absent from the v6-era
# list entirely, which under-reported the local inventory by ~1k complexes), and a wrong glob
# reports a clean zero rather than an error. Instead: find every directory under data/ named
# CHEMBL<mol>__CHEMBL<target> at ANY depth, and keep the ones that actually hold a .cif.
POSE_FIND = ['find', 'data', '-type', 'd', '-name', 'CHEMBL*__CHEMBL*']
POSE_CACHE = 'results/v8/pose_keys_local.txt' 
REMOTE_QUEUES = ['results/v8/cofold_ext_A.jsonl', 'results/v8/cofold_ext_B.jsonl',
                 'results/v8/cofold_run_A.jsonl', 'results/v8/cofold_run_B.jsonl']
DROP_FLAGS = ('not_a_design_pair', 'no_reason_in_paper', 'direction_wrong')


def pose_index(refresh=False):
    if os.path.exists(POSE_CACHE) and not refresh:
        keys = {l.strip() for l in open(POSE_CACHE) if l.strip()}
        print('  %d complexes from cache %s (--refresh-poses to rescan)' % (len(keys), POSE_CACHE))
        return keys
    import subprocess
    out = subprocess.run(POSE_FIND, capture_output=True, text=True).stdout.splitlines()
    by_store = collections.Counter()
    keys = set()
    for d in out:
        if not any(f.endswith('.cif') or f.endswith('.pdb') for f in os.listdir(d)):
            continue
        keys.add(os.path.basename(d))
        by_store[d.split('/')[1]] += 1
    for st, n in by_store.most_common():
        print('  %-26s %6d pose dirs' % (st, n))
    print('  %d dirs -> %d DISTINCT complexes' % (sum(by_store.values()), len(keys)))
    os.makedirs(os.path.dirname(POSE_CACHE), exist_ok=True)
    open(POSE_CACHE, 'w').write('\n'.join(sorted(keys)) + '\n')
    return keys


def remote_index():
    out = set()
    for q in REMOTE_QUEUES:
        if os.path.exists(q):
            for l in open(q):
                if l.strip():
                    j = json.loads(l)
                    out.add('%s__%s' % (j['mol_chembl'], j['target_chembl']))
    return out


def load_source(name, answers_dir, tasks_dir, agent_papers=frozenset()):
    """-> list of per-pair dicts, one for every pair of every ANSWERED paper."""
    rows, no_task, no_answer_row = [], 0, 0
    for af in sorted(glob.glob(os.path.join(answers_dir, '*.jsonl'))):
        base = os.path.basename(af)
        doc = base[len('paper_'):-len('.jsonl')]
        tf = os.path.join(tasks_dir, 'paper_%s.json' % doc)
        try:
            t = json.load(open(tf))
        except Exception:
            no_task += 1
            continue
        ans = {}
        for l in open(af):
            if l.strip():
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r.get('pair_id'):
                    ans[r['pair_id']] = r
        for p in (t.get('pairs') or []):
            a = ans.get(p.get('pair_id'))
            if a is None:
                no_answer_row += 1
                a = {}
            rows.append({
                'source': name,
                'answered_by': 'agent' if base in agent_papers else 'vendor',
                'doc_id': str(t.get('doc_id') or doc),
                'pair_id': p.get('pair_id'),
                'smiles_before': p.get('smiles_before'),
                'target_chembl_id': p.get('target_chembl_id'),
                'potency_change_log10': p.get('potency_change_log10'),
                'rationale': (a.get('rationale_prospective') or '').strip(),
                'series_rule': (a.get('series_rule') or '').strip(),
                'probe_only': bool(a.get('probe_only')),
                'hypothesis_contradicted': bool(a.get('hypothesis_contradicted')),
                'dropped': [f for f in DROP_FLAGS if a.get(f)],
                'has_answer_row': a != {},
            })
    return rows, no_task, no_answer_row


def resolve_molecules(cur, rows):
    smis = {r['smiles_before'] for r in rows if r['smiles_before']}
    cur.execute('CREATE TEMP TABLE IF NOT EXISTS w(smi TEXT PRIMARY KEY)')
    cur.execute('DELETE FROM w')
    cur.executemany('INSERT OR IGNORE INTO w VALUES (?)', ((s,) for s in smis))
    cur.execute("""SELECT w.smi, md.chembl_id FROM w
                   JOIN compound_structures cs ON cs.canonical_smiles = w.smi
                   JOIN molecule_dictionary md ON md.molregno = cs.molregno""")
    return dict(cur.fetchall()), len(smis)


def complex_key(cur, r, m, seq_cache, doc_cache):
    """CHEMBL<mol>__CHEMBL<protein>, with the same doc-level protein fallback the queue used."""
    mol = m.get(r['smiles_before'])
    if not mol:
        return None
    tg = r['target_chembl_id']
    if tg not in seq_cache:
        seq_cache[tg] = target_seq(cur, tg) if tg else None
    prot = tg
    if not seq_cache[tg]:
        doc = int(r['doc_id']) if str(r['doc_id']).isdigit() else None
        if doc not in doc_cache:
            doc_cache[doc] = doc_best_protein(cur, doc) if doc is not None else None
        prot = doc_cache[doc]
    return '%s__%s' % (mol, prot) if prot else None


def table(rows, have, remote):
    n = len(rows)
    reason = [r for r in rows if r['rationale'] and not r['dropped']]
    series = [r for r in rows if r['series_rule'] and not r['dropped']]
    pot = [r for r in rows if r['potency_change_log10'] is not None]
    pocket = [r for r in rows if r.get('key') in have]
    pocket_any = [r for r in rows if r.get('key') in have or r.get('key') in remote]
    both = [r for r in reason if r['potency_change_log10'] is not None]
    tri = [r for r in both if r.get('key') in have]
    tri_any = [r for r in both if r.get('key') in have or r.get('key') in remote]
    return collections.OrderedDict([
        ('papers', len({r['doc_id'] for r in rows})),
        ('pairs', n),
        ('pairs with an answer row', sum(r['has_answer_row'] for r in rows)),
        ('REASON (rationale, undropped)', len(reason)),
        ('  of those probe_only', sum(r['probe_only'] for r in reason)),
        ('  MECHANISM-BEARING (not probe_only)', sum(not r['probe_only'] for r in reason)),
        ('  of those hypothesis_contradicted', sum(r['hypothesis_contradicted'] for r in reason)),
        ('series_rule (undropped, separate)', len(series)),
        ('dropped by flag', sum(bool(r['dropped']) for r in rows)),
        ('POTENCY delta from ChEMBL', len(pot)),
        ('POCKET on this machine', len(pocket)),
        ('POCKET incl. A/B queue keys', len(pocket_any)),
        ('REASON + POCKET (R/M corpus, local)',
         len([r for r in reason if r.get('key') in have])),
        ('REASON + POCKET (incl. remote)',
         len([r for r in reason if r.get('key') in have or r.get('key') in remote])),
        ('reason + potency', len(both)),
        ('reason + potency + pocket (local)', len(tri)),
        ('reason + potency + pocket (incl. remote)', len(tri_any)),
        ('  of those mechanism-bearing', sum(not r['probe_only'] for r in tri_any)),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--base', default=os.path.expanduser('~/Downloads/covalentformer_labelling_task'))
    ap.add_argument('--pilot', default=os.path.expanduser('~/Downloads/lit_v8_100'))
    ap.add_argument('--out', default='results/v8/v8_inventory.json')
    ap.add_argument('--refresh-poses', action='store_true', help='rescan data/ for pose dirs')
    a = ap.parse_args()

    print('pose stores:')
    have = pose_index(a.refresh_poses)
    remote = remote_index()
    print('  listed in the A/B cofold queue files: %d complexes (%d of them NOT on this machine)'
          % (len(remote), len(remote - have)))
    print()

    agent = set(os.listdir(os.path.join(a.base, 'lit_v8_3k_AGENT_ANSWERS')))
    srcs = [
        ('internal', os.path.join(a.base, 'lit_v8_next2k_SEND', 'answers'),
         os.path.join(a.base, 'lit_v8_next2k_SEND', 'tasks'), frozenset()),
        ('external', os.path.join(a.base, 'lit_v8_combined_answers'),
         os.path.join(a.base, 'lit_v8_3k_SEND', 'tasks'), agent),
        ('pilot100', os.path.join(a.pilot, 'answers'), os.path.join(a.pilot, 'tasks'), frozenset()),
    ]
    rows = []
    notes = {}
    for name, ans, tsk, ag in srcs:
        r, no_task, no_row = load_source(name, ans, tsk, ag)
        notes[name] = {'answered_papers_without_task_file': no_task,
                       'pairs_in_answered_papers_with_no_answer_row': no_row}
        print('%-9s %5d pairs from %4d answered papers (%d answered papers had no task file)'
              % (name, len(r), len({x['doc_id'] for x in r}), no_task))
        rows += r
    print()

    cx = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = cx.cursor()
    m, n_smi = resolve_molecules(cur, rows)
    print('input molecules resolved to ChEMBL ids: %d of %d distinct' % (len(m), n_smi))
    seq_cache, doc_cache = {}, {}
    for r in rows:
        r['key'] = complex_key(cur, r, m, seq_cache, doc_cache)
    print('pairs with a resolvable (molecule, protein) key: %d of %d'
          % (sum(bool(r['key']) for r in rows), len(rows)))
    print()

    groups = collections.OrderedDict()
    groups['ALL v8'] = rows
    for s in ('internal', 'external', 'pilot100'):
        groups[s] = [r for r in rows if r['source'] == s]
    groups['external/vendor'] = [r for r in rows if r['source'] == 'external'
                                 and r['answered_by'] == 'vendor']
    groups['external/our agent'] = [r for r in rows if r['source'] == 'external'
                                    and r['answered_by'] == 'agent']
    res = {k: table(v, have, remote) for k, v in groups.items()}

    cols = list(groups)
    keys = list(res['ALL v8'])
    w = max(len(k) for k in keys) + 1
    print('%-*s %s' % (w, 'metric', ' '.join('%17s' % c for c in cols)))
    for k in keys:
        print('%-*s %s' % (w, k, ' '.join('%17d' % res[c][k] for c in cols)))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'groups': res, 'notes': notes,
               'pose_complexes_local': len(have), 'pose_complexes_remote': len(remote)},
              open(a.out, 'w'), indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
