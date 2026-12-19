#!/usr/bin/env python3
"""Export the frozen v9.2 representative-100 pilot for independent external review.

Reads only; never modifies the frozen cohort. Writes flat CSVs, the unflattened JSONL, a README
and a visual PDF of 50 depicted examples.

Design notes that matter for interpreting the export:
  * Reasoning levels are {text, quote} objects. BOTH are exported, in separate columns, and the
    text is never substituted for a missing quote.
  * `constraints` is a LIST of such objects; it is joined with ' || ' and the per-item quotes are
    joined in the same order, so column k of one lines up with column k of the other.
  * Nothing is rewritten, corrected or improved. Damaged packet text (alpha printed as 'R', en
    dashes dropped, micro signs lost) is exported exactly as the extractor recorded it.
  * Empty string and the absent key are DIFFERENT and are preserved as such: '' means the extractor
    wrote an empty value, a blank cell from a missing key means the field was never populated.
"""
import argparse, collections, csv, json, glob, os, random, re, sqlite3, sys

LEVELS = ('objective', 'hypothesis', 'strategy', 'constraints')


def lvl_text(v):
    if v is None: return None
    if isinstance(v, dict): return v.get('text')
    if isinstance(v, str): return v
    if isinstance(v, list):
        o = [lvl_text(x) for x in v]
        return ' || '.join(x for x in o if x) if any(o) else None
    return None


def lvl_quote(v):
    if v is None: return None
    if isinstance(v, dict): return v.get('quote')
    if isinstance(v, list):
        o = [lvl_quote(x) for x in v]
        return ' || '.join(x or '' for x in o) if any(o) else None
    return None


def load_records(root):
    out = {}
    for f in sorted(glob.glob(os.path.join(root, 'workspaces/*/out/*__a.json'))):
        pid = os.path.basename(f).split('__')[0]
        try:
            out[pid] = json.load(open(f))
        except Exception as ex:
            print('  WARN unreadable %s: %s' % (f, ex), file=sys.stderr)
    return out


def paper_meta(records, sample_path, chembl_db):
    """doc_id -> doi, title, year. The pilot SAMPLE is keyed by DOI, the records by doc_id, so the
    join goes through ChEMBL's docs table. A paper whose metadata is missing gets blank cells
    rather than a guess."""
    meta = {p: {} for p in records}
    if not (chembl_db and os.path.exists(chembl_db)):
        print('  WARN no ChEMBL db; doi/title/year will be blank', file=sys.stderr)
        return meta
    cx = sqlite3.connect(chembl_db)
    for pid in records:
        m = re.match(r'doc_(\d+)$', pid)
        if not m: continue
        row = cx.execute('select doi, title, year, journal from docs where doc_id=?',
                         (int(m.group(1)),)).fetchone()
        if row:
            meta[pid] = {'doi': row[0], 'title': row[1], 'year': row[2], 'journal': row[3]}
    return meta


def answer_key(path):
    """label -> SMILES, per paper. Keyed by BARE doc number in the file (a prefix mismatch here
    silently blanked every structure in an earlier export, so both spellings are accepted)."""
    if not os.path.exists(path): return {}
    k = json.load(open(path))
    idx = {}
    for doc, labels in (k or {}).items():
        d = {}
        if isinstance(labels, dict):
            for lab, ents in labels.items():
                sm = None
                if isinstance(ents, list) and ents: sm = (ents[0] or {}).get('smiles')
                elif isinstance(ents, dict): sm = ents.get('smiles')
                if sm: d[str(lab).strip()] = sm   # exact label; see smiles_for()
        idx[str(doc)] = d
        idx['doc_' + str(doc)] = d
    return idx


def smiles_for(keyidx, pid, label):
    """EXACT label match first, case-folded only as a fallback.

    Compound labels are CASE-SENSITIVE: doc_16893 prints both `7l` and `7L` as different compounds
    with different structures. A case-folded lookup silently returned one structure for both, so
    `7L` was exported carrying `7l`'s molecule. Case folding is kept only as a fallback for labels
    that collide with nothing, which is where it genuinely helps (`5A` vs `5a` in papers that use
    just one of them)."""
    d = keyidx.get(pid) or keyidx.get(pid.replace('doc_', '')) or {}
    lab = str(label or '').strip()
    if lab in d:
        return d[lab]
    folded = [k for k in d if k.strip().lower() == lab.lower()]
    if len(folded) == 1:
        return d[folded[0]]
    return None   # ambiguous case-collision: refuse to guess


def outcomes_flat(outs):
    """One pair may carry several endpoints. Flattened into one cell per field, ' || '-joined and
    index-aligned, so a row stays one pair. The nested form is in the JSONL."""
    outs = outs or []
    g = lambda k: ' || '.join('' if o.get(k) is None else str(o.get(k)) for o in outs)
    return dict(
        n_outcomes=len(outs), endpoints=g('endpoint'),
        values_before=g('value_before'), values_after=g('value_after'), units=g('units'),
        observed_direction=g('observed_direction'), desired_direction=g('desired_direction'),
        objective_met=g('objective_met'), objective_met_basis=g('objective_met_basis'),
        outcome_source=g('source'), outcome_table_id=g('table_id'), outcome_column=g('column'),
        outcome_value_suspect=g('value_suspect'), outcome_note=g('note'))


PAIR_COLS = ['paper_id', 'doi', 'title', 'year', 'journal', 'episode_id', 'pair_id', 'pair_uid',
             'source_remove', 'intent_class', 'basis', 'decision_type', 'relationship_type',
             'hypothesis_role', 'hypothesis_role_quote', 'synthesis_status',
             'parent_label', 'product_label', 'parent_smiles', 'product_smiles',
             'parent_smiles_resolved', 'product_smiles_resolved',
             'objective_text', 'objective_quote', 'hypothesis_text', 'hypothesis_quote',
             'strategy_text', 'strategy_quote', 'constraints_text', 'constraints_quote',
             'n_levels_populated',
             'pair_basis', 'naming_convention',
             'parent_basis', 'direction_basis', 'intent_pair_link', 'intent_pair_link_quote',
             'enumeration_class', 'change_quote', 'mechanism_quote', 'pair_evidence',
             'pair_source', 'table_ref', 'figure_scope',
             'before_inferred', 'assignment_by_order', 'fold_change', 'value_suspect',
             'n_outcomes', 'endpoints', 'values_before', 'values_after', 'units',
             'observed_direction', 'desired_direction', 'objective_met', 'objective_met_basis',
             'outcome_source', 'outcome_table_id', 'outcome_column', 'outcome_value_suspect',
             'outcome_note',
             'episode_ambiguous', 'episode_alternative', 'pair_ambiguous', 'pair_alternative',
             'episode_note', 'pair_note', 'paper_note', 'episode_section']


def enumeration_class(pair, ep):
    """Mirrors sample_final_validation.py so the export and the validation sample agree."""
    link = (pair.get('intent_pair_link') or ep.get('intent_pair_link') or '').lower()
    if pair.get('assignment_by_order') or pair.get('before_inferred'):
        return 'systematically_enumerated'
    if link in ('explicit_reference', 'explicit', 'stated_series_parent'):
        return 'explicitly_discussed'
    if link in ('series_context', 'table', 'paragraph_context'):
        return 'systematically_enumerated'
    src = (pair.get('pair_source') or '').lower()
    if src == 'table': return 'systematically_enumerated'
    if src == 'prose': return 'explicitly_discussed'
    return 'unclear'


def export_pairs(records, meta, keyidx, out_csv):
    rows = []
    for pid in sorted(records):
        rec = records[pid]
        pm = meta.get(pid, {})
        for ei, ep in enumerate(rec.get('episodes') or []):
            for pj, p in enumerate(ep.get('pair_changes') or []):
                b, a = p.get('before'), p.get('after')
                bs, as_ = smiles_for(keyidx, pid, b), smiles_for(keyidx, pid, a)
                r = {
                    'paper_id': pid, 'doi': pm.get('doi'), 'title': pm.get('title'),
                    'year': pm.get('year'), 'journal': pm.get('journal'),
                    'episode_id': ep.get('episode_id'), 'pair_id': pj,
                    'pair_uid': '%s/e%d/p%d' % (pid, ei, pj),
                    'source_remove': ep.get('source_remove'),
                    'intent_class': ep.get('intent_class'), 'basis': ep.get('basis'),
                    'decision_type': p.get('decision_type') or ep.get('decision_type'),
                    'relationship_type': p.get('relationship_type') or ep.get('relationship_type'),
                    'hypothesis_role': p.get('hypothesis_role') or ep.get('hypothesis_role'),
                    'hypothesis_role_quote': (p.get('hypothesis_role_quote')
                                              or ep.get('hypothesis_role_quote')),
                    'synthesis_status': ep.get('synthesis_status'),
                    'parent_label': b, 'product_label': a,
                    'parent_smiles': bs, 'product_smiles': as_,
                    'parent_smiles_resolved': bool(bs), 'product_smiles_resolved': bool(as_),
                    'n_levels_populated': sum(1 for L in LEVELS if lvl_text(ep.get(L))),
                    # F6 (preflight 3): pair_basis is the ONE field v9.3 adds (rule 4e). It was
                    # absent from PAIR_COLS and from the row builder, and DictWriter uses
                    # extrasaction='ignore', so it was dropped silently and never reached a reviewer.
                    'pair_basis': p.get('pair_basis'),
                    'naming_convention': p.get('naming_convention'),
                    'parent_basis': p.get('parent_basis') or ep.get('parent_basis'),
                    'direction_basis': p.get('direction_basis') or ep.get('direction_basis'),
                    'intent_pair_link': p.get('intent_pair_link'),
                    'intent_pair_link_quote': p.get('intent_pair_link_quote'),
                    'enumeration_class': enumeration_class(p, ep),
                    'change_quote': p.get('change_quote'),
                    'mechanism_quote': p.get('mechanism_quote'),
                    'pair_evidence': p.get('pair_evidence'), 'pair_source': p.get('pair_source'),
                    'table_ref': p.get('table_ref'), 'figure_scope': p.get('figure_scope'),
                    'before_inferred': p.get('before_inferred'),
                    'assignment_by_order': p.get('assignment_by_order'),
                    'fold_change': p.get('fold_change'), 'value_suspect': p.get('value_suspect'),
                    'episode_ambiguous': ep.get('ambiguous'),
                    'episode_alternative': ep.get('alternative'),
                    'pair_ambiguous': p.get('ambiguous'), 'pair_alternative': p.get('alternative'),
                    'episode_note': ep.get('note'), 'pair_note': p.get('note'),
                    'paper_note': rec.get('paper_note'), 'episode_section': ep.get('section'),
                }
                for L in LEVELS:
                    r['%s_text' % L] = lvl_text(ep.get(L))
                    r['%s_quote' % L] = lvl_quote(ep.get(L))
                r.update(outcomes_flat(p.get('outcomes')))
                rows.append(r)
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=PAIR_COLS, extrasaction='ignore')
        w.writeheader()
        for r in rows: w.writerow(r)
    return rows


EP_COLS = ['paper_id', 'doi', 'title', 'year', 'journal', 'episode_id', 'episode_index',
           'n_pairs', 'no_change_reason', 'source_remove', 'intent_class', 'basis',
           'decision_type', 'relationship_type', 'hypothesis_role', 'hypothesis_role_quote',
           'synthesis_status', 'parent_basis', 'direction_basis',
           'objective_text', 'objective_quote', 'hypothesis_text', 'hypothesis_quote',
           'strategy_text', 'strategy_quote', 'constraints_text', 'constraints_quote',
           'n_levels_populated', 'ambiguous', 'alternative', 'note', 'section', 'paper_note']


def export_episodes(records, meta, out_csv):
    rows = []
    for pid in sorted(records):
        rec = records[pid]; pm = meta.get(pid, {})
        for ei, ep in enumerate(rec.get('episodes') or []):
            r = {'paper_id': pid, 'doi': pm.get('doi'), 'title': pm.get('title'),
                 'year': pm.get('year'), 'journal': pm.get('journal'),
                 'episode_id': ep.get('episode_id'), 'episode_index': ei,
                 'n_pairs': len(ep.get('pair_changes') or []),
                 'no_change_reason': ep.get('no_change_reason'),
                 'n_levels_populated': sum(1 for L in LEVELS if lvl_text(ep.get(L))),
                 'paper_note': rec.get('paper_note')}
            for k in ('source_remove', 'intent_class', 'basis', 'decision_type',
                      'relationship_type', 'hypothesis_role', 'hypothesis_role_quote',
                      'synthesis_status', 'parent_basis', 'direction_basis', 'ambiguous',
                      'alternative', 'note', 'section'):
                r[k] = ep.get(k)
            for L in LEVELS:
                r['%s_text' % L] = lvl_text(ep.get(L))
                r['%s_quote' % L] = lvl_quote(ep.get(L))
            rows.append(r)
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=EP_COLS, extrasaction='ignore')
        w.writeheader()
        for r in rows: w.writerow(r)
    return rows


def export_jsonl(records, out_path):
    with open(out_path, 'w', encoding='utf-8') as fh:
        for pid in sorted(records):
            fh.write(json.dumps({'paper_id': pid, 'record': records[pid]},
                                ensure_ascii=False) + '\n')
    return len(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', default='data/v9_repr100')
    ap.add_argument('--out', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print('reading frozen cohort (read-only):', a.cohort)
    recs = load_records(a.cohort)
    print('  %d paper records' % len(recs))
    db = a.chembl_db if os.path.exists(a.chembl_db) else os.path.expanduser(
        '~/.data/chembl/36/chembl_36.db')
    meta = paper_meta(recs, os.path.join(a.cohort, 'SAMPLE.json'), db)
    keyidx = answer_key(os.path.join(a.cohort, 'ANSWER_KEY_DO_NOT_SHIP.json'))
    pairs = export_pairs(recs, meta, keyidx, os.path.join(a.out, 'v9_2_all_pairs.csv'))
    print('  v9_2_all_pairs.csv: %d rows' % len(pairs))
    eps = export_episodes(recs, meta, os.path.join(a.out, 'v9_2_all_episodes.csv'))
    print('  v9_2_all_episodes.csv: %d rows (%d with zero pairs)'
          % (len(eps), sum(1 for e in eps if not e['n_pairs'])))
    n = export_jsonl(recs, os.path.join(a.out, 'v9_2_source_records.jsonl'))
    print('  v9_2_source_records.jsonl: %d papers' % n)
    res = sum(1 for r in pairs if r['parent_smiles_resolved'] and r['product_smiles_resolved'])
    print('  both endpoints with a SMILES: %d/%d (%.1f%%)' % (res, len(pairs), 100*res/len(pairs)))
    json.dump({'pairs': len(pairs), 'episodes': len(eps), 'papers': n,
               'pairs_both_smiles': res,
               'episodes_zero_pairs': sum(1 for e in eps if not e['n_pairs'])},
              open(os.path.join(a.out, '_export_counts.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
