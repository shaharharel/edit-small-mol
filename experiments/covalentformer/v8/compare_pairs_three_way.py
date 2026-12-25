"""Join v6, v7 and v8 extractions at the PAIR level and emit a blind panel for chemist review.

WHY PAIR-LEVEL. compare_v6_v7_v8.py compares the three contracts on the same PAPERS, with regex
properties over the rationale text. That measures the contract's register, not whether the reason
given for a particular edit is right. The only way to ask the latter is to put the three versions'
text for THE SAME EDIT side by side, which needs a pair-level join.

THE JOIN KEY IS NOT pair_id. v7 and v8 both number pairs <doc_id>-<nn>, which invites joining on
that string -- but the two task builders enumerated each paper's pairs independently (v8 caps at 12
per paper and applies its own filters), so the same index is a different edit in general. The join
is therefore on (doc_id, canonical SMILES before, canonical SMILES after), with the unordered pair
as a fallback so a generation that stored the edit in the other direction still matches. v6 is
joined through the same key from its mol_a/mol_b columns.

The panel it writes is BLIND: the three rationales for a pair are shuffled and labelled A/B/C, with
a key written to a separate file. A chemist shown "v8" next to "v6" rates the label, not the text.
"""
import argparse
import collections
import csv
import glob
import json
import os
import random

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
csv.field_size_limit(10 ** 7)


def canon(s):
    if not s or not isinstance(s, str):
        return ''
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else ''


def key_of(doc, a, b):
    ca, cb = canon(a), canon(b)
    if not ca or not cb:
        return None
    return (str(doc), ca, cb)


def unordered(k):
    return (k[0],) + tuple(sorted(k[1:]))


def load_tasks(task_dir, pat='paper_*.json'):
    """pair_id -> (doc_id, smiles_before, smiles_after, label_before, label_after, target)."""
    out = {}
    for f in glob.glob(os.path.join(task_dir, pat)):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for p in d.get('pairs', []):
            out[p['pair_id']] = {
                'doc_id': str(d.get('doc_id', '')),
                'title': d.get('title', ''),
                'doi': d.get('doi', ''),
                'smiles_before': p.get('smiles_before', ''),
                'smiles_after': p.get('smiles_after', ''),
                'label_before': p.get('label_before', ''),
                'label_after': p.get('label_after', ''),
                'target': p.get('target', ''),
                'target_chembl_id': p.get('target_chembl_id', ''),
                'potency_change_log10': p.get('potency_change_log10', None),
                'assay_type': p.get('assay_type', ''),
            }
    return out


def load_answers(ans_dir):
    """pair_id -> answer record, from one jsonl per paper."""
    out = {}
    for f in glob.glob(os.path.join(ans_dir, 'paper_*.jsonl')):
        for line in open(f):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get('pair_id'):
                out[r['pair_id']] = r
    return out


def v8_text(r):
    """v8's reason, and which field it came from. series_rule is the v8 contract's main slot."""
    for k in ('rationale_prospective', 'series_rule'):
        v = (r.get(k) or '').strip()
        if v:
            return v, k
    return '', ''


def v7_text(r):
    return (r.get('rationale') or '').strip(), 'rationale'


def load_v6(csv_path):
    """(doc_id, canon_a, canon_b) -> list of v6 rows. v6's reason text is `purpose`."""
    out = collections.defaultdict(list)
    with open(csv_path, newline='') as fh:
        for row in csv.DictReader(fh):
            k = key_of(row.get('doc_id'), row.get('mol_a'), row.get('mol_b'))
            if k:
                out[unordered(k)].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v8-answers', default='data/v8_combined/answers')
    ap.add_argument('--v8-tasks', nargs='+',
                    default=['data/v8_round70/tasks', 'data/v8_round60/tasks'])
    ap.add_argument('--v7-root', default=os.path.expanduser(
        '~/Downloads/covalentformer_labelling_task/lit_v7_3k_SEND'))
    ap.add_argument('--v6-csv', default='data/lit_extract/v6_pairs_resolved.csv')
    ap.add_argument('--n', type=int, default=40, help='pairs to put in the blind panel')
    ap.add_argument('--seed', type=int, default=20261212)
    ap.add_argument('--out-join', default='results/v8/pair_join_v6_v7_v8.json')
    ap.add_argument('--out-panel', default='results/v8/chemist_panel_blind.json')
    ap.add_argument('--out-key', default='results/v8/chemist_panel_KEY.json')
    a = ap.parse_args()

    v8t = {}
    for d in a.v8_tasks:
        v8t.update(load_tasks(d))
    v8a = load_answers(a.v8_answers)
    v7t = load_tasks(os.path.join(a.v7_root, 'tasks'))
    v7a = load_answers(os.path.join(a.v7_root, 'answers'))
    v6 = load_v6(a.v6_csv)
    print('loaded: v8 tasks %d answers %d | v7 tasks %d answers %d | v6 keys %d'
          % (len(v8t), len(v8a), len(v7t), len(v7a), len(v6)))

    # index v7 by unordered structural key, keeping only answered pairs
    v7_by_key = collections.defaultdict(list)
    for pid, rec in v7a.items():
        t = v7t.get(pid)
        if not t:
            continue
        txt, _ = v7_text(rec)
        if not txt:
            continue
        k = key_of(t['doc_id'], t['smiles_before'], t['smiles_after'])
        if k:
            v7_by_key[unordered(k)].append((pid, t, rec, txt))

    rows = []
    for pid, rec in v8a.items():
        t = v8t.get(pid)
        if not t:
            continue
        txt8, field8 = v8_text(rec)
        if not txt8:
            continue
        k = key_of(t['doc_id'], t['smiles_before'], t['smiles_after'])
        if not k:
            continue
        uk = unordered(k)
        if uk not in v7_by_key or uk not in v6:
            continue
        pid7, t7, rec7, txt7 = v7_by_key[uk][0]
        v6rows = v6[uk]
        txt6 = ''
        for r6 in v6rows:
            if (r6.get('purpose') or '').strip():
                txt6 = r6['purpose'].strip()
                break
        if not txt6:
            continue
        r6 = v6rows[0]
        rows.append({
            'doc_id': t['doc_id'], 'title': t['title'], 'doi': t['doi'],
            'pair_id_v8': pid, 'pair_id_v7': pid7,
            'smiles_before': t['smiles_before'], 'smiles_after': t['smiles_after'],
            'label_before': t['label_before'], 'label_after': t['label_after'],
            'target': t7.get('target') or r6.get('target_chembl_id', ''),
            'target_chembl_id': t7.get('target_chembl_id') or r6.get('target_chembl_id', ''),
            'assay_type': t7.get('assay_type') or r6.get('std_type', ''),
            'potency_change_log10': t7.get('potency_change_log10'),
            'v6_delta': r6.get('delta'), 'v6_intent_type': r6.get('intent_type'),
            'v6_pocket_related': r6.get('pocket_related'),
            'v6': txt6, 'v7': txt7, 'v8': txt8, 'v8_field': field8,
            'v7_quote': (rec7.get('quote') or '').strip(),
            'v8_quote': ((rec.get('evidence') or {}) or {}).get('quote', '') if isinstance(rec.get('evidence'), dict) else '',
            'v8_applies_to': rec.get('applies_to', ''), 'v7_applies_to': rec7.get('applies_to', ''),
            'v8_probe_only': rec.get('probe_only'),
            'v8_not_a_design_pair': rec.get('not_a_design_pair'),
            'v8_hypothesis_contradicted': rec.get('hypothesis_contradicted'),
            'v6_n_rows_same_pair': len(v6rows),
        })

    rows.sort(key=lambda r: (r['doc_id'], r['pair_id_v8']))
    os.makedirs(os.path.dirname(a.out_join), exist_ok=True)
    json.dump({'n_shared_pairs': len(rows),
               'n_papers': len({r['doc_id'] for r in rows}),
               'rows': rows}, open(a.out_join, 'w'), indent=1)
    print('shared pairs with text in all three: %d over %d papers -> %s'
          % (len(rows), len({r['doc_id'] for r in rows}), a.out_join))
    if not rows:
        return

    # one pair per paper first, so the panel is not dominated by a single document
    rnd = random.Random(a.seed)
    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r['doc_id']].append(r)
    order = []
    docs = sorted(by_doc)
    rnd.shuffle(docs)
    for d in docs:
        order.append(rnd.choice(by_doc[d]))
    rest = [r for r in rows if r not in order]
    rnd.shuffle(rest)
    sample = (order + rest)[:a.n]

    panel, key = [], []
    for i, r in enumerate(sample, 1):
        arms = [('v6', r['v6']), ('v7', r['v7']), ('v8', r['v8'])]
        rnd.shuffle(arms)
        letters = 'ABC'
        # The POTENCY CHANGE IS WITHHELD from the panel and kept in the key. A reviewer who is
        # told the edit lost 2 log units will call any reason that predicts a loss "sound", which
        # is exactly the retrospective credit the v7 contract already takes for itself. Hiding it
        # makes the question prospective: would this reason have led you to make this compound.
        panel.append({
            'case': i,
            'target': r['target'], 'target_chembl_id': r['target_chembl_id'],
            'assay_type': r['assay_type'],
            'smiles_before': r['smiles_before'], 'smiles_after': r['smiles_after'],
            'reasons': {letters[j]: arms[j][1] for j in range(3)},
        })
        key.append({'case': i, 'doc_id': r['doc_id'], 'doi': r['doi'], 'title': r['title'],
                    'pair_id_v8': r['pair_id_v8'], 'pair_id_v7': r['pair_id_v7'],
                    'potency_change_log10': r['potency_change_log10'],
                    'compound_before': r['label_before'], 'compound_after': r['label_after'],
                    'arm_of_letter': {letters[j]: arms[j][0] for j in range(3)}})
    json.dump({'n': len(panel), 'cases': panel}, open(a.out_panel, 'w'), indent=1)
    json.dump({'seed': a.seed, 'key': key}, open(a.out_key, 'w'), indent=1)
    print('blind panel: %d cases -> %s (key: %s)' % (len(panel), a.out_panel, a.out_key))


if __name__ == '__main__':
    main()
