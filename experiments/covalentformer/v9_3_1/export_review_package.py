#!/usr/bin/env python3
"""Export an extraction cohort (v9.2 pilot or v9.3 run) for independent external review.

v9.3.1 PATCH -- two defects fixed here, both measured before they were fixed:

  FIX 2, SUSPECT FLAGS WERE DETECTED AND DROPPED AT EXPORT. Extractors record the 1000x-unit
  hazard as `unit_suspect` on an INDIVIDUAL OUTCOME inside `pair_changes[].outcomes[]`. The column
  list had no `unit_suspect` at all and `outcomes_flat()` never read it, so DictWriter
  (extrasaction='ignore') dropped it without a word: 452 outcome rows / 315 pairs / 15 papers in
  the v9.2 cohort and 556 / 379 / 10 in the v9.3 run reached a reviewer with the hazard erased.
  So were outcome-level `fold_change` (1,346 rows), `fold_change_reference`, `fold_change_direction`,
  `quote`, `assignment_by_order`, `order_counts`, `order_corroboration`, `ambiguous`, `alternative`
  and `note_flags`, and pair-level `order_counts`, `order_corroboration`, `axis_quote`,
  `order_decision` and `note_flags`.
  The flags are now preserved AT THE OUTCOME LEVEL, one ' || '-joined token per outcome in the
  same index order as `endpoints`, so a pair with one unreliable measurement and three reliable
  ones keeps its three reliable ones. No pair-level roll-up replaces them; the per-pair counts
  `n_outcomes_unit_suspect` / `_value_suspect` / `_suspect_any` / `n_outcomes_clean` are added
  BESIDE the per-outcome columns as a convenience, never instead of them.
  A correction to the brief that prompted this: pair-level `value_suspect` was reported as "a
  column empty for all 3,021 rows". That is true, but the v9.3 contract records value_suspect on
  the OUTCOME, and `outcome_value_suspect` already carried all 51 True tokens. The destroyed
  signal is `unit_suspect`, which is 11x larger. Pair-level `value_suspect` and `fold_change` are
  v9.2-era spellings (21 and 27 records, all v9.2); they are kept so the v9.2 export is unchanged.

  FIX 3, SILENT PARTIAL PROCESSING. `answer_key()` returned `{}` for a missing file, which made
  this script report `both endpoints with a SMILES: 0/3021 (0.0%)` as a result about the
  extraction. Every integrity check now lives in `integrity.py` and FAILS; see that module.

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import integrity as IG            # noqa: E402  (Fix 3: deterministic integrity assertions)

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


def load_records(root, expect_papers=None):
    """Every submission in the cohort, or an IntegrityError.

    FIX 3: an unreadable submission used to print a WARN to stderr and be dropped from the export,
    so a cohort could lose a paper and still produce a plausible CSV. A paper the loader cannot
    read is now an ERROR. `expect_papers` (when given) is checked against what was reached.
    """
    files = sorted(glob.glob(os.path.join(root, 'workspaces/*/out/*__a.json')))
    IG.require_nonempty(files, 'cohort submission glob under %s' % root)
    out, unreadable = {}, []
    for f in files:
        pid = os.path.basename(f).split('__')[0]
        try:
            out[pid] = json.load(open(f))
        except Exception as ex:
            unreadable.append('%s: %s' % (f, ex))
    if unreadable:
        IG._fail('cohort load: %d submission(s) could not be read. An unreadable paper is an '
                 'ERROR, not a WARN.' % len(unreadable), unreadable=unreadable[:10])
    if expect_papers is not None:
        IG.require_cardinality(len(out), expect_papers, 'cohort load')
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
    IG.require_file(path, 'answer key')          # FIX 3: {} is not a default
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
        # FIX 3: one spelling, normalised in one place. The v9.2 key is `36854` and the v9.3
        # run key is `doc_36854`; four spellings of one id is how the half-corpus sweep got in.
        for spelling in (str(doc), 'doc_' + IG.norm_doc(doc), IG.norm_doc(doc)):
            idx[spelling] = d
    IG.require_nonempty([v for v in idx.values() if v], 'answer key label index')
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


# FIX 2. Every field an extractor may record on an individual outcome, with the column it is
# exported as. A field absent from this map is dropped silently by DictWriter, which is exactly
# how `unit_suspect` was lost, so `export_pairs` asserts that no populated outcome field is
# missing from it (see OUTCOME_FIELD_MAP use below) rather than trusting the list to be complete.
OUTCOME_FIELD_MAP = {
    'endpoint': 'endpoints',
    'value_before': 'values_before',
    'value_after': 'values_after',
    'units': 'units',
    'observed_direction': 'observed_direction',
    'desired_direction': 'desired_direction',
    'objective_met': 'objective_met',
    'objective_met_basis': 'objective_met_basis',
    'source': 'outcome_source',
    'table_id': 'outcome_table_id',
    'column': 'outcome_column',
    'note': 'outcome_note',
    # --- restored by Fix 2: detected by the extractor, previously destroyed at export ---
    'unit_suspect': 'outcome_unit_suspect',
    'value_suspect': 'outcome_value_suspect',
    'fold_change': 'outcome_fold_change',
    'fold_change_reference': 'outcome_fold_change_reference',
    'fold_change_direction': 'outcome_fold_change_direction',
    'quote': 'outcome_quote',
    'assignment_by_order': 'outcome_assignment_by_order',
    'order_counts': 'outcome_order_counts',
    'order_corroboration': 'outcome_order_corroboration',
    'ambiguous': 'outcome_ambiguous',
    'alternative': 'outcome_alternative',
    'note_flags': 'outcome_note_flags',
}

OUTCOME_COLS = ['n_outcomes'] + [OUTCOME_FIELD_MAP[k] for k in OUTCOME_FIELD_MAP] + [
    'n_outcomes_unit_suspect', 'n_outcomes_value_suspect', 'n_outcomes_suspect_any',
    'n_outcomes_clean', 'pair_has_a_clean_outcome']


def _tok(v):
    """One ' || '-joined token. None becomes '' so index alignment survives a sparse field."""
    if v is None:
        return ''
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    return str(v)


def _is_true(v):
    return v is True or (isinstance(v, str) and v.strip().lower() == 'true')


def outcomes_flat(outs):
    """One pair may carry several endpoints. Flattened into one cell per field, ' || '-joined and
    index-aligned, so a row stays one pair. The nested form is in the JSONL.

    FIX 2: the reliability flags are preserved PER OUTCOME, in the same index order as
    `endpoints`. Token k of `outcome_unit_suspect` belongs to endpoint k. A pair with one
    unreliable measurement and three reliable ones therefore keeps its three reliable
    measurements; nothing here condemns a pair.
    """
    outs = outs or []
    g = lambda k: ' || '.join(_tok(o.get(k)) for o in outs)
    r = {col: g(field) for field, col in OUTCOME_FIELD_MAP.items()}
    r['n_outcomes'] = len(outs)
    # Per-pair counts BESIDE the per-outcome columns, never instead of them.
    r['n_outcomes_unit_suspect'] = sum(1 for o in outs if _is_true(o.get('unit_suspect')))
    r['n_outcomes_value_suspect'] = sum(1 for o in outs if _is_true(o.get('value_suspect')))
    r['n_outcomes_suspect_any'] = sum(
        1 for o in outs if _is_true(o.get('unit_suspect')) or _is_true(o.get('value_suspect')))
    r['n_outcomes_clean'] = len(outs) - r['n_outcomes_suspect_any']
    # A pair is not condemned by a flagged outcome: it keeps whatever clean measurements it has.
    r['pair_has_a_clean_outcome'] = bool(r['n_outcomes_clean'] > 0)
    return r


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
             # restored by Fix 2 (pair level); these had no column and were dropped silently
             'order_counts', 'order_corroboration', 'order_decision', 'axis_quote',
             'pair_note_flags',
             ] + OUTCOME_COLS + [
             'episode_ambiguous', 'episode_alternative', 'pair_ambiguous', 'pair_alternative',
             'episode_note', 'pair_note', 'paper_note', 'episode_section']


# Every field of a `pair_changes[]` entry (other than `outcomes`) that this exporter reads.
# A field an extractor populates that is NOT here is dropped, so `export_pairs` asserts against it.
PAIR_FIELD_SOURCES = frozenset({
    'before', 'after', 'change_quote', 'mechanism_quote', 'pair_evidence', 'pair_source',
    'pair_basis', 'naming_convention', 'intent_pair_link', 'intent_pair_link_quote',
    'decision_type', 'relationship_type', 'hypothesis_role', 'hypothesis_role_quote',
    'parent_basis', 'direction_basis', 'before_inferred', 'assignment_by_order', 'fold_change',
    'value_suspect', 'table_ref', 'figure_scope', 'ambiguous', 'alternative', 'note',
    'order_counts', 'order_corroboration', 'order_decision', 'axis_quote', 'note_flags',
})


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
                    # Fix 2, pair level: these were populated by extractors and had no column.
                    'order_counts': _tok(p.get('order_counts')),
                    'order_corroboration': _tok(p.get('order_corroboration')),
                    'order_decision': _tok(p.get('order_decision')),
                    'axis_quote': p.get('axis_quote'),
                    'pair_note_flags': _tok(p.get('note_flags')),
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
                # FIX 2/3: no populated outcome field may lack a column. DictWriter is
                # constructed with extrasaction='ignore', so an unmapped field is dropped in
                # silence -- which is precisely how `unit_suspect` was destroyed. The schema is
                # checked against the DATA, every row, not assumed from a list someone updated.
                for o in (p.get('outcomes') or []):
                    IG.require_fields_exported(
                        o.keys(), OUTCOME_FIELD_MAP.keys(),
                        'outcome schema at %s' % r['pair_uid'])
                IG.require_fields_exported(
                    [k for k in p.keys() if k != 'outcomes'], PAIR_FIELD_SOURCES,
                    'pair schema at %s' % r['pair_uid'])
    IG.require_nonempty(rows, 'pairs export')
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=PAIR_COLS, extrasaction='ignore')
        w.writeheader()
        for r in rows: w.writerow(r)
    # Output cardinality: what was written is what was built.
    with open(out_csv, encoding='utf-8') as fh:
        IG.require_cardinality(sum(1 for _ in csv.DictReader(fh)), len(rows), 'pairs CSV')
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
    ap.add_argument('--expect-papers', type=int, default=None,
                    help='FIX 3: assert the cohort holds exactly this many papers. Without it a '
                         'half cohort exports a plausible CSV.')
    ap.add_argument('--max-papers-without-key', type=int, default=0,
                    help='FIX 3: declared budget for cohort papers the answer key does not '
                         'cover. The default 0 means one uncovered paper is an ERROR.')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print('reading frozen cohort (read-only):', a.cohort)
    recs = load_records(a.cohort, expect_papers=a.expect_papers)
    print('  %d paper records' % len(recs))
    if a.expect_papers:
        print('  expected paper count ASSERTED: %d' % a.expect_papers)
    db = a.chembl_db if os.path.exists(a.chembl_db) else os.path.expanduser(
        '~/.data/chembl/36/chembl_36.db')
    meta = paper_meta(recs, os.path.join(a.cohort, 'SAMPLE.json'), db)
    keypath = os.path.join(a.cohort, 'ANSWER_KEY_DO_NOT_SHIP.json')
    keyidx = answer_key(keypath)
    # FIX 3: the answer key must cover the cohort it is being used on. A key for a DIFFERENT
    # cohort silently blanks every structure column, which this script once reported as
    # `both endpoints with a SMILES: 0/3021 (0.0%)` -- a statement about its own broken input.
    key_docs = {IG.norm_doc(k) for k, v in keyidx.items() if v}
    cov = IG.require_key_covers_cohort(key_docs, recs.keys(), 'answer key vs cohort',
                                       max_missing=a.max_papers_without_key)
    print(IG.coverage_line('answer key covers cohort papers', cov))
    pairs = export_pairs(recs, meta, keyidx, os.path.join(a.out, 'v9_2_all_pairs.csv'))
    print('  v9_2_all_pairs.csv: %d rows' % len(pairs))
    eps = export_episodes(recs, meta, os.path.join(a.out, 'v9_2_all_episodes.csv'))
    print('  v9_2_all_episodes.csv: %d rows (%d with zero pairs)'
          % (len(eps), sum(1 for e in eps if not e['n_pairs'])))
    n = export_jsonl(recs, os.path.join(a.out, 'v9_2_source_records.jsonl'))
    print('  v9_2_source_records.jsonl: %d papers' % n)
    res = sum(1 for r in pairs if r['parent_smiles_resolved'] and r['product_smiles_resolved'])
    print('  both endpoints with a SMILES: %d/%d (%.1f%%)' % (res, len(pairs), 100*res/len(pairs)))
    # FIX 3: a structure-resolution rate at the floor is a broken answer key, not a finding.
    IG.require_nonempty([1] * res, 'endpoint structure resolution (0 would mean the answer key '
                                   'never joined; that is an input defect, not a result)')
    # FIX 2: state the restored flags in the output, so the propagation hop is visible and not
    # merely asserted. These are the counts a downstream consumer can check against the CSV.
    susp = {
        'outcome_rows': sum(r['n_outcomes'] for r in pairs),
        'outcome_rows_unit_suspect': sum(r['n_outcomes_unit_suspect'] for r in pairs),
        'outcome_rows_value_suspect': sum(r['n_outcomes_value_suspect'] for r in pairs),
        'pairs_with_a_unit_suspect_outcome': sum(1 for r in pairs if r['n_outcomes_unit_suspect']),
        'pairs_with_a_value_suspect_outcome': sum(1 for r in pairs if r['n_outcomes_value_suspect']),
        'pairs_with_any_suspect_outcome': sum(1 for r in pairs if r['n_outcomes_suspect_any']),
        'pairs_all_outcomes_suspect': sum(1 for r in pairs if r['n_outcomes']
                                          and not r['n_outcomes_clean']),
        'pairs_mixed_suspect_and_clean': sum(1 for r in pairs if r['n_outcomes_suspect_any']
                                             and r['n_outcomes_clean']),
        'papers_with_a_unit_suspect_outcome': len({r['paper_id'] for r in pairs
                                                   if r['n_outcomes_unit_suspect']}),
        'papers_with_a_value_suspect_outcome': len({r['paper_id'] for r in pairs
                                                    if r['n_outcomes_value_suspect']}),
    }
    print('\n-- Fix 2: outcome reliability flags PRESERVED (per outcome, not per pair) --')
    for k, v in susp.items():
        print('   %-40s %5d' % (k, v))
    json.dump({'pairs': len(pairs), 'episodes': len(eps), 'papers': n,
               'pairs_both_smiles': res,
               'episodes_zero_pairs': sum(1 for e in eps if not e['n_pairs']),
               'answer_key_coverage': cov,
               'suspect_flags': susp},
              open(os.path.join(a.out, '_export_counts.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
