"""Turn the v8 labelling rounds into the triplet schema build_pocketpair_literature.py consumes.

    python experiments/covalentformer/v8/build_v8_triplets.py

so that the v8 arms are built by the SAME corpus builder, with the same prompt, the same contact
table and the same split machinery as v6cap3 / v6M / v6R. A v8 arm whose prompt differs in wording
cannot be compared with those, and the whole point of v8 is to compare the LABEL, not the format.

WHAT THIS ADDS over the answers themselves.

1. POTENCY, re-derived from ChEMBL rather than copied from the task file. The external 3k task pool
   left 51% of pairs with `potency_change_log10: null` (its own BUILD.json lists this as an
   inherited defect), but a shared assay often does exist -- the previous builder simply did not
   look. Here both molecules are resolved to molregnos and every assay of the paper is searched for
   one that measured BOTH. p_input / p_analogue / delta_p / assay_id come out of that assay, so the
   number is a within-assay delta or it is absent; a cross-assay subtraction is never invented.

2. A POSE-RESOLVABLE PROTEIN. The pair's own target is used when ChEMBL has a sequence for it;
   otherwise the document's best-sequenced target, which is the rule the cofold queue used, so the
   (molecule, protein) key lines up with the poses on disk. The pair's original target is kept in
   `target_chembl_id_assay` -- the TARGET line then names the protein whose pocket is in the table,
   which is what the model is being conditioned on.

3. `input_chembl_id`, so the builder's pose lookup is an id match, not a SMILES-string match.

WHAT IS NOT TRAINED ON. `evidence` (the paper's own quote) is carried for audit only; the brief
exists to keep that out of the target. `series_rule` is carried in its own field and is NOT the
reason -- see the v8_series_rule note.

ROWS DROPPED HERE: the three v8 exclusion flags, and rows with no rationale.
`hypothesis_contradicted` is KEPT (a prospective thought that failed is still prospective) and
`probe_only` is KEPT and flagged, so the corpus builder can make either variant.
"""
import argparse
import collections
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v8_inventory import load_source, pose_index, remote_index, DROP_FLAGS  # noqa: E402


def molregnos(cur, smis):
    cur.execute('CREATE TEMP TABLE IF NOT EXISTS w(smi TEXT PRIMARY KEY)')
    cur.execute('DELETE FROM w')
    cur.executemany('INSERT OR IGNORE INTO w VALUES (?)', ((s,) for s in smis))
    cur.execute("""SELECT w.smi, cs.molregno, md.chembl_id FROM w
                   JOIN compound_structures cs ON cs.canonical_smiles = w.smi
                   JOIN molecule_dictionary md ON md.molregno = cs.molregno""")
    out = {}
    for smi, mrn, cid in cur.fetchall():
        out[smi] = (mrn, cid)
    return out


def doc_activities(cur, doc_id):
    """assay_id -> {molregno: pchembl}, plus assay_id -> (standard_type, target_chembl_id)."""
    cur.execute("""SELECT ac.assay_id, ac.molregno, ac.pchembl_value, ac.standard_type,
                          td.chembl_id
                   FROM activities ac
                   JOIN assays a ON a.assay_id = ac.assay_id
                   JOIN target_dictionary td ON td.tid = a.tid
                   WHERE a.doc_id = ? AND ac.pchembl_value IS NOT NULL""", (doc_id,))
    vals = collections.defaultdict(dict)
    meta = {}
    for aid, mrn, pch, stype, tgt in cur.fetchall():
        vals[aid][mrn] = float(pch)
        meta[aid] = (stype or '', tgt)
    return vals, meta


def protein_of(cur, chembl_id):
    cur.execute("""SELECT td.target_type, td.pref_name,
                          (SELECT COUNT(*) FROM target_components tc
                           JOIN component_sequences cs ON cs.component_id = tc.component_id
                           WHERE tc.tid = td.tid AND cs.sequence IS NOT NULL)
                   FROM target_dictionary td WHERE td.chembl_id = ?""", (chembl_id,))
    r = cur.fetchone()
    return r if r else (None, None, 0)


def doc_best_protein_named(cur, doc_id):
    cur.execute(
        """SELECT td.chembl_id, td.pref_name, COUNT(act.activity_id) n
           FROM assays a JOIN target_dictionary td ON td.tid = a.tid
           LEFT JOIN activities act ON act.assay_id = a.assay_id
           WHERE a.doc_id = ? AND EXISTS (
                 SELECT 1 FROM target_components tc
                 JOIN component_sequences cs ON cs.component_id = tc.component_id
                 WHERE tc.tid = td.tid AND cs.sequence IS NOT NULL)
           GROUP BY td.tid ORDER BY n DESC LIMIT 1""", (doc_id,))
    r = cur.fetchone()
    return (r[0], r[1]) if r else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--base', default=os.path.expanduser('~/Downloads/covalentformer_labelling_task'))
    ap.add_argument('--pilot', default=os.path.expanduser('~/Downloads/lit_v8_100'))
    ap.add_argument('--out', default='data/v8/lit_triplets_v8.jsonl')
    ap.add_argument('--include-remote-poses', action='store_true',
                    help='count the A/B cofolds that have not been pulled down yet as has_cofold')
    a = ap.parse_args()

    have = pose_index()
    remote = remote_index()
    pose_keys = have | remote if a.include_remote_poses else have

    agent = set(os.listdir(os.path.join(a.base, 'lit_v8_3k_AGENT_ANSWERS')))
    rows = []
    for name, ans, tsk, ag in [
            ('internal', os.path.join(a.base, 'lit_v8_next2k_SEND', 'answers'),
             os.path.join(a.base, 'lit_v8_next2k_SEND', 'tasks'), frozenset()),
            ('external', os.path.join(a.base, 'lit_v8_combined_answers'),
             os.path.join(a.base, 'lit_v8_3k_SEND', 'tasks'), agent),
            ('pilot100', os.path.join(a.pilot, 'answers'),
             os.path.join(a.pilot, 'tasks'), frozenset())]:
        r, _, _ = load_source(name, ans, tsk, ag)
        rows += r
    print('answered pairs: %d' % len(rows))

    # the full answer records again, for the fields load_source does not keep
    extra = {}
    for d in (os.path.join(a.base, 'lit_v8_next2k_SEND', 'answers'),
              os.path.join(a.base, 'lit_v8_combined_answers'),
              os.path.join(a.pilot, 'answers')):
        for f in os.listdir(d) if os.path.isdir(d) else []:
            if not f.endswith('.jsonl'):
                continue
            for l in open(os.path.join(d, f)):
                if l.strip():
                    try:
                        j = json.loads(l)
                    except Exception:
                        continue
                    if j.get('pair_id'):
                        extra[j['pair_id']] = j

    tally = collections.Counter()
    keep = []
    for r in rows:
        if r['dropped']:
            tally['dropped: ' + ','.join(r['dropped'])] += 1
            continue
        if not r['rationale']:
            tally['no rationale'] += 1
            continue
        keep.append(r)
    print('with a trainable rationale: %d' % len(keep))

    cx = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = cx.cursor()

    # the task pair record holds smiles_after; load_source keeps only smiles_before
    smis = set()
    tasks = {}
    for base_dir, sub in ((os.path.join(a.base, 'lit_v8_next2k_SEND'), 'tasks'),
                          (os.path.join(a.base, 'lit_v8_3k_SEND'), 'tasks'),
                          (a.pilot, 'tasks')):
        d = os.path.join(base_dir, sub)
        for f in os.listdir(d) if os.path.isdir(d) else []:
            if not f.startswith('paper_'):
                continue
            try:
                j = json.load(open(os.path.join(d, f)))
            except Exception:
                continue
            for p in (j.get('pairs') or []):
                if p.get('pair_id'):
                    tasks[p['pair_id']] = p
    for r in keep:
        p = tasks.get(r['pair_id'], {})
        r['smiles_after'] = p.get('smiles_after')
        r['label_before'] = p.get('label_before')
        r['label_after'] = p.get('label_after')
        r['assay_type_task'] = p.get('assay_type')
        r['potency_task'] = p.get('potency_change_log10')
        if r['smiles_before']:
            smis.add(r['smiles_before'])
        if r['smiles_after']:
            smis.add(r['smiles_after'])
    ids = molregnos(cur, smis)
    print('SMILES resolved to ChEMBL: %d of %d' % (len(ids), len(smis)))

    seq_cache, doc_prot, doc_act = {}, {}, {}
    out = []
    for r in keep:
        a_id = ids.get(r['smiles_before'])
        b_id = ids.get(r['smiles_after'])
        if not a_id or not b_id:
            tally['a molecule is not in ChEMBL'] += 1
            continue
        doc = int(r['doc_id']) if str(r['doc_id']).isdigit() else None

        tgt = r['target_chembl_id']
        if tgt not in seq_cache:
            seq_cache[tgt] = protein_of(cur, tgt) if tgt else (None, None, 0)
        ttype, tname, nseq = seq_cache[tgt]
        prot, pname = tgt, tname
        if not nseq:
            if doc not in doc_prot:
                doc_prot[doc] = doc_best_protein_named(cur, doc) if doc is not None else (None, None)
            prot, pname = doc_prot[doc]
            if not prot:
                tally['no sequenced protein anywhere in the document'] += 1
                continue
            ttype = protein_of(cur, prot)[0]

        # within-assay potency, from the paper's own assays
        if doc not in doc_act:
            doc_act[doc] = doc_activities(cur, doc) if doc is not None else ({}, {})
        vals, meta = doc_act[doc]
        best = None
        for aid, mv in vals.items():
            if a_id[0] in mv and b_id[0] in mv:
                stype = meta[aid][0]
                score = (stype == (r['assay_type_task'] or ''), len(mv))
                if best is None or score > best[0]:
                    best = (score, aid, mv[a_id[0]], mv[b_id[0]], stype)
        if best:
            _, aid, p_in, p_an, stype = best
        else:
            aid, p_in, p_an, stype = None, None, None, (r['assay_type_task'] or '')
            tally['no shared assay for this pair in ChEMBL'] += 1

        full = extra.get(r['pair_id'], {})
        out.append({
            'doc_id': r['doc_id'],
            'pair_id': r['pair_id'],
            'source': r['source'],
            'answered_by': r['answered_by'],
            'label_a': r['label_before'], 'label_b': r['label_after'],
            'input_smiles': r['smiles_before'], 'analogue_smiles': r['smiles_after'],
            'input_chembl_id': a_id[1], 'analogue_chembl_id': b_id[1],
            'reason': r['rationale'],
            'series_rule': r['series_rule'],
            'probe_only': r['probe_only'],
            'hypothesis_contradicted': r['hypothesis_contradicted'],
            'applies_to': full.get('applies_to'),
            'evidence_quote': ((full.get('evidence') or {}).get('quote') or '')[:400],
            'intent_class': 'probe_only' if r['probe_only'] else 'design_reason',
            'target_chembl_id': prot, 'target_name': pname,
            'target_chembl_id_assay': tgt, 'target_type': ttype,
            'std_type': stype, 'assay_id': aid,
            'p_input': p_in, 'p_analogue': p_an,
            'delta_p': None if p_in is None else round(p_an - p_in, 3),
            'potency_change_log10_task': r['potency_task'],
            'has_cofold': ('%s__%s' % (a_id[1], prot)) in pose_keys,
        })

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as fh:
        for r in out:
            fh.write(json.dumps(r) + '\n')

    print()
    for k, v in tally.most_common():
        print('  %-52s %6d' % (k, v))
    n = len(out)
    print('\n%d triplets over %d papers' % (n, len({r['doc_id'] for r in out})))
    print('  single protein            %d' % sum(r['target_type'] == 'SINGLE PROTEIN' for r in out))
    print('  has_cofold                %d' % sum(r['has_cofold'] for r in out))
    print('  single protein + cofold   %d' % sum(r['target_type'] == 'SINGLE PROTEIN'
                                                 and r['has_cofold'] for r in out))
    print('  with a within-assay delta %d' % sum(r['delta_p'] is not None for r in out))
    print('  delta recovered where the task had none  %d'
          % sum(r['delta_p'] is not None and r['potency_change_log10_task'] is None for r in out))
    print('  probe_only                %d' % sum(r['probe_only'] for r in out))
    print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()
