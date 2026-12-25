#!/usr/bin/env python3
"""Export external-run submissions to the pairs-CSV schema build_audit_sample.py reads.

One row per (submission, episode, pair). Sampling input only; carries no adjudication.
Full submission paths go to a SIDE map (not the CSV) so they never reach validator packets.
Run with python3 -I (results dir is untrusted).
"""
import csv, glob, json, os, sys

def main(results, tasks, out_csv, out_map):
    rows, smap = [], {}
    for f in sorted(glob.glob(os.path.join(results, 'extractor_*/answers/*.json'))):
        ext = f.split('/')[-3]
        d = json.load(open(f))
        paper = os.path.basename(f)[:-5]
        sid = '%s@%s' % (paper, ext)
        pk = os.path.join(tasks, paper + '.json')
        assert os.path.exists(pk), pk
        pkt = json.load(open(pk))
        smap[sid] = {'submission_path': f, 'packet_path': pk, 'paper_in_json': d.get('paper'),
                     'source_pdf': pkt.get('source_pdf')}
        for e in d['episodes']:
            for i, p in enumerate(e['pair_changes']):
                o = p.get('outcomes') or []
                rows.append({
                    'pair_uid': '%s/%s/p%d@%s' % (paper, e['episode_id'], i, ext),
                    'paper_id': paper, 'submission_id': sid,
                    'episode_id': e['episode_id'], 'pair_index_in_episode': i,
                    'objective': e.get('objective', ''), 'hypothesis': e.get('hypothesis', ''),
                    'before': p.get('before'), 'after': p.get('after'),
                    'change_description': p.get('change_description', ''),
                    'change_quote': p.get('change_quote', ''),
                    'pair_basis': p.get('pair_basis'), 'parent_basis': p.get('parent_basis'),
                    'intent_pair_link': p.get('intent_pair_link'),
                    'pair_evidence': p.get('pair_evidence'), 'table_ref': p.get('table_ref'),
                    'n_outcomes': len(o), 'outcomes_json': json.dumps(o, ensure_ascii=False)})
    assert rows
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(smap, open(out_map, 'w'), indent=1)
    print('rows', len(rows), 'submissions', len(smap), 'papers', len({r['paper_id'] for r in rows}),
          'unique uids', len({r['pair_uid'] for r in rows}))

if __name__ == '__main__':
    main(*sys.argv[1:5])
