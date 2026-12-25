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
  * A ' || ' CELL MUST BE SPLIT AND STRIPPED, and a cell is not an observation. Token k belongs
    to endpoint k, so position is significant and a populated cell keeps its empty tokens
    ('True || ' flags endpoint 0, not endpoint 1). A cell in which NO outcome populates the field
    exports as '' and not as ' || ', because ' || ' is TRUTHY and carries nothing: the shipped
    export had 17,839 such cells and a consumer writing `if row['outcome_unit_suspect']:` read
    1,186 rows as flagged against a true flagged count of 379 pairs. The authoritative per-pair
    counts are the `n_outcomes_*` columns.
  * Nothing is rewritten, corrected or improved. Damaged packet text (alpha printed as 'R', en
    dashes dropped, micro signs lost) is exported exactly as the extractor recorded it.
  * Empty string and the absent key are DIFFERENT and are preserved as such: '' means the extractor
    wrote an empty value, a blank cell from a missing key means the field was never populated.

RULE 9c-bis (workstream B's contract change) ADDS FIVE OUTCOME FIELDS, and this exporter refused
any record carrying them until `OUTCOME_FIELD_MAP` was extended -- its own Fix 2 guard doing its
job. They are now mapped, each with its declared `VALUE_SPEC` transform (all 'join', the
index-aligned per-outcome join), and two of their semantics bear directly on the value check:

  * `units` and `units_verbatim` are DIFFERENT BY DESIGN. `units` carries the CORRECTED,
    machine-readable unit and `units_verbatim` the unit as printed, damaged forms included.
    A cell where the two disagree is CORRECT; the defect is a disagreement with no
    `unit_suspect: true` beside it, which `audit_unit_corrections` asserts at 0 on the exported,
    index-aligned cells. The value check cannot mistake the one for the other because each column
    is rebuilt from its OWN source field -- nothing compares the two columns against each other.
  * `value_before_normalised` / `value_after_normalised` sit ALONGSIDE the verbatim values, never
    in place of them. `value_before` / `value_after` stay verbatim free text; 3,068 value tokens
    in this corpus are not plain numbers, which is why a separate numeric field exists. Nothing
    here parses, normalises or repairs the verbatim pair.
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
    # --- rule 9c-bis (workstream B). ALONGSIDE the verbatim values, never instead of them:
    # `value_before` / `value_after` stay exactly as transcribed, footnote letters and ranges
    # included (3,068 value tokens in this corpus are not plain numbers: '6.9 +/- 0.3',
    # '140.0 (98.9-198)', 'NSb'). That is why a separate numeric field exists at all, and why
    # nothing here parses, normalises or repairs the verbatim pair -- repairing a transcribed
    # value at export is the silent transformation this workstream exists to prevent.
    'value_before_normalised': 'values_before_normalised',
    'value_after_normalised': 'values_after_normalised',
    'units': 'units',
    # `units` is now the CORRECTED, machine-readable unit and `units_verbatim` the unit AS
    # PRINTED, damaged forms included. THE TWO DISAGREEING IS THE CORRECT SHAPE OF A CORRECTED
    # OUTCOME, not a value-agreement defect: each column is rebuilt from its own source field by
    # its own declared transform, so `verify_value_agreement` never compares one against the
    # other. What IS a defect -- a disagreement with no `unit_suspect` beside it -- is asserted
    # by `audit_unit_corrections` below.
    'units_verbatim': 'units_verbatim',
    'observed_direction': 'observed_direction',
    'observed_direction_basis': 'observed_direction_basis',
    'direction_quote': 'outcome_direction_quote',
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
    # --- 2026-12-20: populated by v9.3 extractors, caught by the integrity guard on arm B.
    # reported_sd_* is the UNCERTAINTY on a transcribed value (241 entries on 50 papers); a
    # mean exported without its spread cannot be weighted or filtered downstream, so dropping
    # it silently is a scientific loss, not a schema tidy. figure_id and reference_compound are
    # provenance: which figure the number came off, and what a fold change was measured against.
    'reported_sd_before': 'outcome_reported_sd_before',
    'reported_sd_after': 'outcome_reported_sd_after',
    'figure_id': 'outcome_figure_id',
    'reference_compound': 'outcome_reference_compound',
    'objective_met_quote': 'outcome_objective_met_quote',
    # --- 2026-12-20, confirmation run: the SAME concepts under DIFFERENT names. The previous
    # cohort wrote reported_sd_* and figure_id; this one writes sem_* and figure_ref. The
    # contract does not close the outcome schema, so each extractor population coins its own
    # spelling and the guard stops the export until someone adds a column. Declared, not
    # merged: an SEM is not an SD and must not be silently pooled with one.
    'sem_before': 'outcome_sem_before',
    'sem_after': 'outcome_sem_after',
    'figure_ref': 'outcome_figure_ref',
}

#: The per-pair convenience counts, BESIDE the per-outcome columns and never instead of them.
OUTCOME_COUNT_COLS = ['n_outcomes_unit_suspect', 'n_outcomes_value_suspect',
                      'n_outcomes_suspect_any', 'n_outcomes_clean', 'pair_has_a_clean_outcome']


def outcome_cols():
    """The outcome block of the schema, RECOMPUTED from `OUTCOME_FIELD_MAP` on every call.

    A function, not a frozen list, because the frozen list is what went stale: the map grew five
    rule-9c-bis fields and the shipped CSV kept the 91 columns the list had when it was written.
    `export_pairs` compares the header it wrote against this, so the two can no longer drift.
    """
    return ['n_outcomes'] + list(OUTCOME_FIELD_MAP.values()) + list(OUTCOME_COUNT_COLS)


OUTCOME_COLS = outcome_cols()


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


def _join(values):
    """One ' || '-joined token per outcome -- and '' when NOT ONE of them carries anything.

    DEFECT (measured on the shipped export, v9.3 run, 3,021 pairs): `' || '.join` over a field
    no outcome populates produces `' || '`, `' ||  || '`, ... -- strings that are TRUTHY and
    carry zero observations. 17,839 such cells shipped, 1,186 of them in `outcome_unit_suspect`,
    where a consumer writing the obvious `if row['outcome_unit_suspect']:` reads 1,186 rows as
    flagged when not one of them is: a 3.1x overstatement of the unit problem against a true
    flagged count of 379 pairs. The data was recoverable; the obvious reading of it was wrong.

    THE FIX IS NARROW, and what it does NOT do matters as much as what it does:
      * the separator is unchanged, and a populated cell joins exactly as before;
      * POSITION IS STILL SIGNIFICANT. A cell with at least one observation keeps every one of
        its empty tokens, so `True || ` still says the flag is on endpoint 0 and not endpoint 1.
        Only the all-empty cell -- the one that distinguishes nothing -- collapses to ''.
      * it makes the outcome joins agree with the reasoning-level joins, which already return
        None (and so an empty cell) when no item carries text (`lvl_text`/`lvl_quote`).
    'Empty' is `token.strip() == ''`, the same reading the honest token parser uses. Measured on
    all three cohorts: 0 tokens are whitespace-but-not-empty, so nothing is lost by stripping.
    """
    toks = [_tok(v) for v in values]
    if not any(t.strip() for t in toks):
        return ''
    return ' || '.join(toks)


def _split(cell, n):
    """A joined cell read back as exactly `n` tokens, the inverse of `_join`.

    An all-empty join is exported as '' (see `_join`), so reading it back positionally means
    expanding '' to n empty tokens. Every audit below reads the cells token by token and would
    otherwise count the collapsed cell as a misalignment.
    """
    if not cell:
        return [''] * n
    return cell.split(' || ')


def outcomes_flat(outs):
    """One pair may carry several endpoints. Flattened into one cell per field, ' || '-joined and
    index-aligned, so a row stays one pair. The nested form is in the JSONL.

    FIX 2: the reliability flags are preserved PER OUTCOME, in the same index order as
    `endpoints`. Token k of `outcome_unit_suspect` belongs to endpoint k. A pair with one
    unreliable measurement and three reliable ones therefore keeps its three reliable
    measurements; nothing here condemns a pair.

    The join itself is `_join`, which returns '' when no outcome populates the field -- see its
    docstring for the 17,839 truthy-but-empty cells that motivated it. A cell carrying at least
    one observation is joined exactly as before, empty tokens and all.
    """
    outs = outs or []
    g = lambda k: _join(o.get(k) for o in outs)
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


PAIR_HEAD_COLS = ['paper_id', 'doi', 'title', 'year', 'journal', 'episode_id', 'pair_id', 'pair_uid',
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
             # --- C-1. Rule 4b's table-transcription block, rule 8c's `order_reversed` and rule
             # 9e's `stereo_class`: nine PAIR-level fields the contract requires and
             # `check_my_submission.py` ENFORCES, which had no column and no entry in
             # PAIR_FIELD_SOURCES. The exporter therefore RAISED on the first conformant
             # submission -- invisible only because 0 of 3,461 pairs in the v9.3 run populate any
             # of them, so nothing but a synthetic fixture reached the boundary. Same shape as
             # F-1: a field the contract requires, the checker enforces, and the export cannot
             # carry.
             #
             # NAMING. This file's convention is that the PAIR level keeps the bare field name
             # and the OUTCOME level takes the `outcome_` prefix (`fold_change` /
             # `outcome_fold_change`, `value_suspect` / `outcome_value_suspect`,
             # `order_counts` / `outcome_order_counts`). Eight of the nine follow it, `column`
             # among them: the outcome's `column` is exported as `outcome_column`, so a bare
             # pair-level `column` collides with nothing.
             # `units` is the one exception, and it is NOT a style choice. The OUTCOME's `units`
             # is exported under the bare name `units` -- the one place the convention was
             # broken -- and `r.update(outcomes_flat(...))` runs LAST, so a pair-level `units`
             # key would be silently OVERWRITTEN by the outcome's. A substitution in the unit
             # axis is the most dangerous class of defect in this dataset, and renaming the
             # outcome column is not available (the frozen baseline is asserted byte for byte).
             # So the pair-level field takes the prefix instead: `pair_units`.
             'change_quote_kind', 'row_before', 'row_after', 'column', 'pair_units',
             'reported_before', 'reported_after', 'order_reversed', 'stereo_class',
             ]

PAIR_TAIL_COLS = [
    'episode_ambiguous', 'episode_alternative', 'pair_ambiguous', 'pair_alternative',
    'episode_note', 'pair_note', 'paper_note', 'episode_section']


def pair_cols():
    """The pairs CSV schema the exporter declares TODAY: the pair-level columns, the outcome
    block recomputed from `OUTCOME_FIELD_MAP`, and the trailing pair/episode notes.

    `export_pairs` reads the header back off disk and asserts it against this, so a CSV written
    from a column list that predates the map cannot be mistaken for the whole schema (F-1).
    """
    return list(PAIR_HEAD_COLS) + outcome_cols() + list(PAIR_TAIL_COLS)


PAIR_COLS = pair_cols()


# Every field of a `pair_changes[]` entry (other than `outcomes`) that this exporter reads.
# A field an extractor populates that is NOT here is dropped, so `export_pairs` asserts against it.
PAIR_FIELD_SOURCES = frozenset({
    'before', 'after', 'change_quote', 'mechanism_quote', 'pair_evidence', 'pair_source',
    'pair_basis', 'naming_convention', 'intent_pair_link', 'intent_pair_link_quote',
    'decision_type', 'relationship_type', 'hypothesis_role', 'hypothesis_role_quote',
    'parent_basis', 'direction_basis', 'before_inferred', 'assignment_by_order', 'fold_change',
    'value_suspect', 'unit_suspect', 'table_ref', 'figure_scope', 'ambiguous', 'alternative',
    'note',
    # 2026-12-20, confirmation run: pair-level bookkeeping of outcomes the extractor saw but
    # did not turn into a comparison. These carry the extractor's own account of what was left
    # on the table, which is the record of what the yield number excludes.
    'reported_outcomes', 'unresolved_outcomes', 'uncompared_outcomes', 'uncompared_measurements',
    'comparison_quote',
    'order_counts', 'order_corroboration', 'order_decision', 'axis_quote', 'note_flags',
    # C-1: rule 4b (table transcription), rule 8c (`order_reversed`), rule 9e (`stereo_class`).
    # `check_my_submission.py` reads every one of these off the PAIR -- `p.get('column')`,
    # `p.get('units')`, `p.get('row_before')`, `p.get('order_reversed')`, the `PAIR_ENUMS` loop --
    # so a submission that obeys the contract carries them and this guard refused the export.
    'change_quote_kind', 'row_before', 'row_after', 'column', 'units',
    'reported_before', 'reported_after', 'order_reversed', 'stereo_class',
})


def enumeration_class(pair, ep=None):
    """CONTRACT.md rule 9e: the ONE source of the explicit-versus-enumerated distinction.

    FIX 4. This function used to re-derive the class from `intent_pair_link`,
    `assignment_by_order`, `before_inferred` and `pair_source` -- the exact thing the contract
    forbids ("Nothing downstream re-derives this from the text"). Measured against the contract's
    own table on the v9.3 run cohort, the re-derivation disagreed on **914 of 3,021 pairs (30.3%)
    across 86 of 100 papers**: 638 `explicit` pairs exported as `systematically_enumerated`, 193
    `stated_series` and 83 `systematic` exported as `explicitly_discussed`.

    The re-derivation is deleted. `pair_basis` is read, mapped, and nothing else is consulted.
    `ep` is accepted and ignored, so no caller silently reverts to the episode fallback.

    A cohort that predates `pair_basis` (the v9.2 pilot and earlier) gets
    `unavailable_pre_v9_3_no_pair_basis`. It does NOT get a proxy: the distinction was not
    recorded, so every statistic stratified on it is unavailable for that cohort, and saying so is
    the only honest output. The old derived value is still computable for comparison -- see
    `legacy_derived_enumeration_class` -- but it is never exported as the class.

    NOTE for the 914: the figure is 914, not 1,604. Two independent readers reached 1,604 by
    counting the 690 `stated_series` -> `systematically_enumerated` rows as violations. Those rows
    are contract-COMPLIANT: `stated_series` maps to `systematically_enumerated`.
    """
    pb = pair.get('pair_basis')
    if pb is None or str(pb).strip() == '':
        return IG.ENUMERATION_CLASS_UNAVAILABLE
    return IG.ENUMERATION_CLASS_BY_PAIR_BASIS.get(str(pb).strip())


def legacy_derived_enumeration_class(pair, ep):
    """The DELETED v9.2/v9.3 re-derivation, kept only so Fix 4's impact can be measured.

    Never written to the export. It exists to produce the old-versus-new table in
    `_enumeration_restratification.json`; a consumer that wants the class must read
    `enumeration_class`, which comes from `pair_basis` alone.
    """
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
                    'enumeration_class': enumeration_class(p),
                    'change_quote': p.get('change_quote'),
                    'mechanism_quote': p.get('mechanism_quote'),
                    'pair_evidence': p.get('pair_evidence'), 'pair_source': p.get('pair_source'),
                    'table_ref': p.get('table_ref'), 'figure_scope': p.get('figure_scope'),
                    'before_inferred': p.get('before_inferred'),
                    # C-1: rule 4b / 8c / 9e, read from the PAIR and nothing else. Rule 4b allows
                    # the column and its units "on the pair or on every outcome"; these columns
                    # carry the PAIR's value only, never a coalesce with the outcome's, so a
                    # reader can tell which grain recorded it. `units` is exported as
                    # `pair_units` because the outcome's column is the bare `units` -- see
                    # PAIR_HEAD_COLS.
                    'change_quote_kind': p.get('change_quote_kind'),
                    'row_before': p.get('row_before'), 'row_after': p.get('row_after'),
                    'column': p.get('column'), 'pair_units': p.get('units'),
                    'reported_before': p.get('reported_before'),
                    'reported_after': p.get('reported_after'),
                    'order_reversed': p.get('order_reversed'),
                    'stereo_class': p.get('stereo_class'),
                    'assignment_by_order': p.get('assignment_by_order'),
                    'fold_change': p.get('fold_change'), 'value_suspect': p.get('value_suspect'),
                    # 2026-12-20: extractors record unit_suspect on the PAIR as well as the
                    # outcome. The integrity guard caught it being dropped at doc_10903/e4/p0.
                    # It is the flag that routes a record for render-checked unit repair, and
                    # mM-for-uM cannot be detected any other way, so losing it is not cosmetic.
                    'unit_suspect': p.get('unit_suspect'),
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
                # 2026-12-21: unknown POPULATED fields now go to a sidecar instead of halting
                # the export (see integrity.require_fields_exported). The value and its locator
                # are preserved in full; a missing mandatory column or a broken join still fails.
                for oi, o in enumerate(p.get('outcomes') or []):
                    IG.require_fields_exported(
                        o.keys(), OUTCOME_FIELD_MAP.keys(),
                        'outcome schema at %s' % r['pair_uid'],
                        sidecar=True, row=o,
                        locator='%s/o%d' % (r['pair_uid'], oi))
                IG.require_fields_exported(
                    [k for k in p.keys() if k != 'outcomes'], PAIR_FIELD_SOURCES,
                    'pair schema at %s' % r['pair_uid'],
                    sidecar=True, row=p, locator=r['pair_uid'])
    IG.require_nonempty(rows, 'pairs export')
    unknown = IG.unknown_field_report()
    if unknown:
        side = os.path.join(os.path.dirname(out_csv), 'UNKNOWN_FIELDS_SIDECAR.json')
        with open(side, 'w', encoding='utf-8') as fh:
            json.dump(unknown, fh, indent=1, default=str)
        print()
        print('-- unknown populated fields: PRESERVED in a sidecar, not dropped --')
        for f, d in sorted(unknown.items(), key=lambda kv: -kv[1]['n_records']):
            print('   %-34s %5d record(s)  e.g. %s  first: %s'
                  % (f, d['n_records'], repr(d['sample_values'][0])[:40], d['first_seen']))
        print('   sidecar -> %s' % side)
        print('   these are field NAMES the contract never closed; the values are in the sidecar')
        print('   and in the original submissions. Declare the recurring ones in the next revision.')
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=PAIR_COLS, extrasaction='ignore')
        w.writeheader()
        for r in rows: w.writerow(r)
    # Output cardinality: what was written is what was built.
    with open(out_csv, newline='', encoding='utf-8') as fh:
        rd = csv.DictReader(fh)
        written_header = list(rd.fieldnames or [])
        IG.require_cardinality(sum(1 for _ in rd), len(rows), 'pairs CSV')
    # F-1: the header ON DISK against the schema the exporter DECLARES TODAY, recomputed from
    # `OUTCOME_FIELD_MAP`. The shipped export carried 91 columns while the map declared 96, and
    # every presence check passed because the five were never asked for -- which left the
    # rule-9c-bis unit guard reading `units_verbatim` out of a CSV that had no such column, so
    # it could only ever read 0. Asserted against what was WRITTEN, not against the list that
    # wrote it, so a stale list fails here rather than shipping.
    IG.require_schema_exact(written_header, pair_cols(),
                            'exported pairs CSV header vs the declared schema')
    return rows


# --------------------------------------------------------------------------------------------
# FIX 5. VALUE AGREEMENT, not merely column presence.
#
# Fix 2 and F6 proved a field had NO COLUMN. Fix 4 proved a field had a column and the WRONG
# VALUE in it, on 30.3% of pairs, for months, past two reviews and a frozen manifest. Presence
# checks cannot see that class of defect, so every column is now declared here with the exact
# transformation that produces it, and `verify_value_agreement` rebuilds the expected cell from
# the source record and compares it to what is ON DISK.
#
# The declaration is (source, field, transform):
#   source     'pair'            the `pair_changes[]` entry
#              'episode'         the enclosing `episodes[]` entry
#              'pair_or_episode' the pair's value, falling back to the episode's (a COALESCE, and
#                                a declared transformation: the export states which it took)
#              'record'          the paper-level submission
#              'key'             the exporter's own identifier, rebuilt from indices
#              'meta'            the ChEMBL docs join (external to the record)
#              'answer_key'      the answer-key join, looked up by the pair's own label
#   transform  'identity'        the value as `csv.DictWriter` renders it
#              'tok'             `_tok` (lists/dicts as sorted JSON; None as '')
#              'join'            ' || '-joined `_tok` over `outcomes[]`, index-aligned
#              'level_text' / 'level_quote'   the {text, quote} reasoning-level accessors
#              'enum_map'        CONTRACT.md rule 9e's fixed, total pair_basis mapping
#              'count:<name>'    an arithmetic derivation, recomputed independently below
#
# A column absent from this table is an UNDECLARED TRANSFORMATION and `require_value_agreement`
# fails on it, so a column cannot be added without saying where its value comes from.
#
# LIMITATION, stated rather than hidden: this table is a second, declarative statement of the
# same intent as the imperative row builder. It catches a row builder that reads the wrong field,
# coalesces the wrong way round, swaps two columns, misaligns a ' || ' join, or rewrites a value
# (all of which have happened); it cannot catch a table and a builder that are wrong in the same
# way. The table is checked against CONTRACT.md by review, and against the corpus for the one
# column where contract and code demonstrably disagreed (`enumeration_class`).
VALUE_SPEC = {
    'paper_id': ('key', 'paper_id', 'identity'),
    'pair_id': ('key', 'pair_id', 'identity'),
    'pair_uid': ('key', 'pair_uid', 'identity'),
    'doi': ('meta', 'doi', 'identity'),
    'title': ('meta', 'title', 'identity'),
    'year': ('meta', 'year', 'identity'),
    'journal': ('meta', 'journal', 'identity'),
    'episode_id': ('episode', 'episode_id', 'identity'),
    'source_remove': ('episode', 'source_remove', 'identity'),
    'intent_class': ('episode', 'intent_class', 'identity'),
    'basis': ('episode', 'basis', 'identity'),
    'synthesis_status': ('episode', 'synthesis_status', 'identity'),
    'episode_ambiguous': ('episode', 'ambiguous', 'identity'),
    'episode_alternative': ('episode', 'alternative', 'identity'),
    'episode_note': ('episode', 'note', 'identity'),
    'episode_section': ('episode', 'section', 'identity'),
    'decision_type': ('pair_or_episode', 'decision_type', 'identity'),
    'relationship_type': ('pair_or_episode', 'relationship_type', 'identity'),
    'hypothesis_role': ('pair_or_episode', 'hypothesis_role', 'identity'),
    'hypothesis_role_quote': ('pair_or_episode', 'hypothesis_role_quote', 'identity'),
    'parent_basis': ('pair_or_episode', 'parent_basis', 'identity'),
    'direction_basis': ('pair_or_episode', 'direction_basis', 'identity'),
    'parent_label': ('pair', 'before', 'identity'),
    'product_label': ('pair', 'after', 'identity'),
    'parent_smiles': ('answer_key', 'before', 'identity'),
    'product_smiles': ('answer_key', 'after', 'identity'),
    'parent_smiles_resolved': ('answer_key', 'before', 'count:resolved'),
    'product_smiles_resolved': ('answer_key', 'after', 'count:resolved'),
    'pair_basis': ('pair', 'pair_basis', 'identity'),
    'naming_convention': ('pair', 'naming_convention', 'identity'),
    'intent_pair_link': ('pair', 'intent_pair_link', 'identity'),
    'intent_pair_link_quote': ('pair', 'intent_pair_link_quote', 'identity'),
    'enumeration_class': ('pair', 'pair_basis', 'enum_map'),
    'change_quote': ('pair', 'change_quote', 'identity'),
    'mechanism_quote': ('pair', 'mechanism_quote', 'identity'),
    'pair_evidence': ('pair', 'pair_evidence', 'identity'),
    'pair_source': ('pair', 'pair_source', 'identity'),
    'table_ref': ('pair', 'table_ref', 'identity'),
    'figure_scope': ('pair', 'figure_scope', 'identity'),
    'before_inferred': ('pair', 'before_inferred', 'identity'),
    'assignment_by_order': ('pair', 'assignment_by_order', 'identity'),
    'fold_change': ('pair', 'fold_change', 'identity'),
    'value_suspect': ('pair', 'value_suspect', 'identity'),
    'axis_quote': ('pair', 'axis_quote', 'identity'),
    # C-1. Each declares the PAIR as its source, so `verify_value_agreement` fails if the row
    # builder ever coalesces one with the outcome's value of the same name. `pair_units` is the
    # column, `units` the source field: the mapping is stated here precisely because the two
    # names differ, and the outcome's own `units` column keeps its own declaration below.
    'change_quote_kind': ('pair', 'change_quote_kind', 'identity'),
    'row_before': ('pair', 'row_before', 'identity'),
    'row_after': ('pair', 'row_after', 'identity'),
    'column': ('pair', 'column', 'identity'),
    'pair_units': ('pair', 'units', 'identity'),
    'reported_before': ('pair', 'reported_before', 'identity'),
    'reported_after': ('pair', 'reported_after', 'identity'),
    'order_reversed': ('pair', 'order_reversed', 'identity'),
    'stereo_class': ('pair', 'stereo_class', 'identity'),
    'pair_ambiguous': ('pair', 'ambiguous', 'identity'),
    'pair_alternative': ('pair', 'alternative', 'identity'),
    'pair_note': ('pair', 'note', 'identity'),
    'order_counts': ('pair', 'order_counts', 'tok'),
    'order_corroboration': ('pair', 'order_corroboration', 'tok'),
    'order_decision': ('pair', 'order_decision', 'tok'),
    'pair_note_flags': ('pair', 'note_flags', 'tok'),
    'paper_note': ('record', 'paper_note', 'identity'),
    'n_levels_populated': ('episode', None, 'count:levels'),
    'n_outcomes': ('pair', None, 'count:n_outcomes'),
    'n_outcomes_unit_suspect': ('pair', 'unit_suspect', 'count:suspect'),
    'n_outcomes_value_suspect': ('pair', 'value_suspect', 'count:suspect'),
    'n_outcomes_suspect_any': ('pair', None, 'count:suspect_any'),
    'n_outcomes_clean': ('pair', None, 'count:clean'),
    'pair_has_a_clean_outcome': ('pair', None, 'count:has_clean'),
}
for _lvl in LEVELS:
    VALUE_SPEC['%s_text' % _lvl] = ('episode', _lvl, 'level_text')
    VALUE_SPEC['%s_quote' % _lvl] = ('episode', _lvl, 'level_quote')
for _src, _col in OUTCOME_FIELD_MAP.items():
    VALUE_SPEC[_col] = ('pair', _src, 'join')


def expected_cells(pid, rec, ei, ep, pj, p, pm, keyidx):
    """Rebuild every exported cell for one pair FROM THE SOURCE RECORD, by the declared transform.

    Deliberately written as a loop over `VALUE_SPEC` rather than as a second copy of the row
    literal in `export_pairs`, so the two are different code paths over the same data.
    """
    outs = p.get('outcomes') or []
    keys = {'paper_id': pid, 'pair_id': pj, 'pair_uid': '%s/e%d/p%d' % (pid, ei, pj)}
    out = {}
    for col, (src, field, tf) in VALUE_SPEC.items():
        if tf.startswith('count:'):
            kind = tf.split(':', 1)[1]
            if kind == 'resolved':
                v = bool(smiles_for(keyidx, pid, p.get(field)))
            elif kind == 'levels':
                v = len([L for L in LEVELS if lvl_text(ep.get(L))])
            elif kind == 'n_outcomes':
                v = len(outs)
            elif kind == 'suspect':
                v = len([o for o in outs if _is_true(o.get(field))])
            elif kind == 'suspect_any':
                v = len([o for o in outs
                         if _is_true(o.get('unit_suspect')) or _is_true(o.get('value_suspect'))])
            elif kind == 'clean':
                v = len([o for o in outs
                         if not (_is_true(o.get('unit_suspect'))
                                 or _is_true(o.get('value_suspect')))])
            elif kind == 'has_clean':
                v = bool([o for o in outs
                          if not (_is_true(o.get('unit_suspect'))
                                  or _is_true(o.get('value_suspect')))])
            else:
                raise AssertionError('undeclared count transform %r for %s' % (tf, col))
            out[col] = v
            continue
        if src == 'key':
            raw = keys[field]
        elif src == 'meta':
            raw = pm.get(field)
        elif src == 'record':
            raw = rec.get(field)
        elif src == 'episode':
            raw = ep.get(field)
        elif src == 'pair':
            raw = p.get(field)
        elif src == 'pair_or_episode':
            raw = p.get(field) or ep.get(field)
        elif src == 'answer_key':
            raw = smiles_for(keyidx, pid, p.get(field))
        else:
            raise AssertionError('undeclared source %r for %s' % (src, col))
        if tf == 'identity':
            out[col] = raw
        elif tf == 'tok':
            out[col] = _tok(raw)
        elif tf == 'join':
            out[col] = _join(o.get(field) for o in outs)
        elif tf == 'level_text':
            out[col] = lvl_text(raw)
        elif tf == 'level_quote':
            out[col] = lvl_quote(raw)
        elif tf == 'enum_map':
            out[col] = (IG.ENUMERATION_CLASS_UNAVAILABLE
                        if raw is None or str(raw).strip() == ''
                        else IG.ENUMERATION_CLASS_BY_PAIR_BASIS.get(str(raw).strip()))
        else:
            raise AssertionError('undeclared transform %r for %s' % (tf, col))
    return out


def verify_value_agreement(records, meta, keyidx, out_csv):
    """Fix 5's end-to-end check: every cell of the exported CSV against the source record."""
    exp = {}
    for pid in sorted(records):
        rec = records[pid]
        pm = meta.get(pid, {})
        for ei, ep in enumerate(rec.get('episodes') or []):
            for pj, p in enumerate(ep.get('pair_changes') or []):
                cells = expected_cells(pid, rec, ei, ep, pj, p, pm, keyidx)
                exp[cells['pair_uid']] = cells
    IG.require_columns(list(PAIR_COLS), list(VALUE_SPEC), 'VALUE_SPEC vs exported schema')
    # F-1 again, from the consumer's side: the CSV being verified must carry the schema this
    # exporter declares, or the verification is of a different artifact than the one described.
    with open(out_csv, newline='', encoding='utf-8') as fh:
        IG.require_schema_exact(list(csv.DictReader(fh).fieldnames or []), pair_cols(),
                                'verified pairs CSV header vs the declared schema')
    return IG.require_value_agreement(out_csv, exp, 'exported pairs CSV vs source records')


def audit_join_integrity(records, out_csv):
    """FIX 5b. The ' || ' joins promise index alignment; verify it, and measure the cosmetics.

    Three properties, each measured over the real corpus and then asserted:

      1. REVERSIBILITY. No source string value may contain the ' || ' delimiter. Measured at 0
         occurrences over the v9.3 run cohort (120 records, every string at every depth).
      2. OUTCOME ALIGNMENT. Every outcome-joined cell must split into exactly `n_outcomes` tokens.
      3. LEVEL ALIGNMENT. `constraints_text` and `constraints_quote` must split into the same
         number of tokens. This one is LATENT, not active: `lvl_text` drops an item whose text is
         empty (`if x`) while `lvl_quote` keeps it as an empty token (`x or ''`), so a constraints
         item with a quote but no text would shift every later quote by one. Measured: 246
         constraint items over all three cohorts, 0 of them with empty text, so the asymmetry has
         never fired. It is asserted here rather than left to chance.

    Reported, not asserted (they are faithful to the source and fixing them would be a rewrite):
      * Repeated identical tokens inside one join are overwhelmingly correct -- a pair with five
        nanomolar endpoints genuinely exports `nM || nM || nM || nM || nM`, because the token is
        per outcome. They are counted so a reader is not surprised by them.
      * Numeric value fields are FREE TEXT and carry footnote letters ('0i', '1900b', 'NSb') and
        measurement formats ('140.0 (98.9-198)', '6.9 +/- 0.3'). A consumer that casts
        `values_before` to float will fail on them. Counted here; NOT repaired, because repairing a
        transcribed value at export is precisely the silent transformation this workstream exists
        to prevent.
    """
    import re as _re
    # REVERSIBILITY, NARROWED TO THE FIELDS IT PROTECTS (v93-d5k).
    # This walked EVERY string at EVERY depth and asserted none contained ' || '. The property
    # that actually matters is narrower: a cell built by JOINING a per-outcome list with ' || '
    # must split back into the same tokens. A scalar field exported with the `identity`
    # transform -- one value, one column, never split -- can contain the literal ' || ' without
    # any join becoming irreversible.
    #
    # The original assertion was calibrated on 120 records (see this docstring's "Measured at 0
    # occurrences over the v9.3 run cohort"). Measured over the full corpora:
    #   GPT-3K     3,140 submissions: 0 occurrences in ANY field.
    #   Claude-2K  2,372 submissions: 2 occurrences, BOTH in `/paper_note`, none anywhere else.
    # `paper_note` is ('record', 'paper_note', 'identity') and is absent from OUTCOME_FIELD_MAP,
    # so neither hit touches a join. Asserting on them would have blocked ingestion of a cohort
    # whose joins are entirely sound, and the only ways past it would have been to edit two
    # original submissions or to silence the check wholesale.
    #
    # So: the assertion is kept at zero for joined fields, where it is load-bearing, and
    # occurrences in non-joined scalar fields are COUNTED AND REPORTED instead. This is
    # strictly stronger where reversibility is at stake and honest where it is not; because the
    # GPT corpus has zero occurrences in any field, this change cannot alter its tables.
    _joined_names = set(OUTCOME_FIELD_MAP) | {'constraints'}
    delim_hits, delim_hits_scalar = [], []
    for pid in sorted(records):
        def walk(o, path, joined):
            if isinstance(o, str):
                if ' || ' in o:
                    (delim_hits if joined else delim_hits_scalar).append(
                        '%s%s: %s' % (pid, path, o[:60]))
            elif isinstance(o, dict):
                for k, v in o.items():
                    walk(v, path + '/' + k, joined or k in _joined_names)
            elif isinstance(o, list):
                for i, v in enumerate(o): walk(v, path + '[%d]' % i, joined)
        walk(records[pid], '', False)
    IG.require_delimiter_free(delim_hits, ' || ',
                              'JOINED source values vs join delimiter')
    if delim_hits_scalar:
        print('  note: %d non-joined scalar value(s) contain %r; they are exported with the '
              'identity transform (one value, one column, never split), so no join is affected: '
              '%s' % (len(delim_hits_scalar), ' || ', '; '.join(delim_hits_scalar[:4])))

    joined_cols = sorted(OUTCOME_FIELD_MAP.values())
    mis_out, mis_lvl, lvl_one_sided = [], [], []
    collapsed = collections.Counter()
    dup_tokens = collections.Counter()
    footnote = collections.Counter()
    nonnumeric = collections.Counter()
    fnpat = _re.compile(r'^\s*[<>~=]?\s*\d+(?:[.,]\d+)?\s*[a-zA-Z]\s*$')
    numpat = _re.compile(r'^\s*[<>~=]?\s*[\d.,eE+\-]+\s*$')
    with open(out_csv, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            n = int(r['n_outcomes'] or 0)
            for c in joined_cols:
                v = r.get(c, '')
                if n and v == '':
                    # The all-empty join, collapsed to '' by `_join` so the obvious truthiness
                    # reading cannot overstate it. It is aligned by construction -- n empty
                    # tokens -- and counted here so the convention is visible in the artifact
                    # rather than only in the README.
                    collapsed[c] += 1
                elif n and len(v.split(' || ')) != n:
                    mis_out.append('%s/%s: n_outcomes=%d tokens=%d'
                                   % (r['pair_uid'], c, n, len(v.split(' || '))))
                toks = [t for t in v.split(' || ') if t.strip()] if v else []
                if len(toks) > 1 and len(set(toks)) < len(toks):
                    dup_tokens[c] += 1
            t, q = r.get('constraints_text', ''), r.get('constraints_quote', '')
            if (t or q):
                nt = len(t.split(' || ')) if t else 0
                nq = len(q.split(' || ')) if q else 0
                # A SHIFT NEEDS TWO POPULATED COLUMNS (v93-d5k).
                # The hazard this guards is a constraints item whose quote is present but whose
                # text is empty: `lvl_text` drops it (`if x`) while `lvl_quote` keeps an empty
                # token (`x or ''`), so every later quote lands against the wrong text. That
                # requires BOTH columns to carry tokens.
                #
                # When one column is entirely empty nothing can shift: there is no second
                # sequence to misalign against, and the empty cell is the documented ''-for-
                # all-empty convention, not a dropped token. Measured over both corpora, the
                # only row that reached this branch is doc_21564/e0/p0 (text=2, quote=0), whose
                # episode wrote `constraints` as a list of BARE STRINGS rather than the
                # contract's list of {text, quote} objects -- so no quote exists for either
                # item and both texts are captured correctly.
                #
                # Shape of the field, measured before this was changed, over every episode and
                # pair in both cohorts:
                #   CLAUDE-2K  list_of_dict 1,150 | list_of_STR 1 | single dict 21 | empty 5,183
                #   GPT-3K     list_of_dict   697 | list_of_STR 0 | single dict  0 | empty 11,587
                # i.e. ONE deviation in 1,151 populated Claude lists, and none in GPT, so this
                # change cannot affect the GPT tables. The deviation is reported, never
                # repaired: the submission is not edited and the bare strings stay as written.
                if nt and nq and nt != nq:
                    mis_lvl.append('%s: text_tokens=%d quote_tokens=%d' % (r['pair_uid'], nt, nq))
                elif nt != nq:
                    lvl_one_sided.append('%s: text_tokens=%d quote_tokens=%d'
                                         % (r['pair_uid'], nt, nq))
            for c in ('values_before', 'values_after'):
                for tkn in (r.get(c) or '').split(' || '):
                    if not tkn.strip():
                        continue
                    if fnpat.match(tkn):
                        footnote[c] += 1
                    if not numpat.match(tkn):
                        nonnumeric[c] += 1
    IG.require_alignment(mis_out, 'outcome join alignment')
    IG.require_alignment(mis_lvl, 'constraints text/quote alignment')
    if lvl_one_sided:
        print('  note: %d constraints row(s) populate only one of text/quote, so no index '
              'shift is possible; reported, not repaired: %s'
              % (len(lvl_one_sided), '; '.join(lvl_one_sided[:4])))
    return {
        'asserted': {
            'source_values_containing_the_delimiter': len(delim_hits),
            'outcome_join_misalignments': len(mis_out),
            'constraints_text_quote_misalignments': len(mis_lvl),
            'constraints_one_sided_reported_not_asserted': len(lvl_one_sided),
        },
        'reported_not_asserted': {
            'cells_exported_as_the_empty_join_form': dict(collapsed.most_common()),
            'empty_join_note': ("a cell in which NO outcome populates the field exports as '' "
                                "rather than ' || ', so `if row[col]:` cannot read an absent "
                                "observation as a present one. A cell with at least one "
                                "observation keeps every empty token, so position stays "
                                "significant: 'True || ' is endpoint 0, not endpoint 1."),
            'cells_with_a_repeated_identical_token': dict(dup_tokens.most_common()),
            'repeated_token_note': ('mostly correct: the token is PER OUTCOME, so five nanomolar '
                                    'endpoints legitimately export five nM tokens'),
            'value_tokens_with_a_trailing_footnote_letter': dict(footnote),
            'value_tokens_that_are_not_plain_numbers': dict(nonnumeric),
            'value_field_note': ('values_before / values_after are FREE TEXT as transcribed; '
                                 'casting them to float will fail. Not repaired at export.'),
        },
    }


def audit_unit_corrections(out_csv):
    """RULE 9c-bis, CHECKED ON WHAT WAS EXPORTED: `units` is the corrected machine-readable unit,
    `units_verbatim` the unit as printed, and `unit_suspect` is true whenever they differ.

    Read index-aligned, token k of each of the three columns belonging to endpoint k (the
    alignment itself is asserted by `audit_join_integrity`, which runs before this). Three
    outcomes are distinguished, and only one of them is a defect:

      * units == units_verbatim                      a unit nobody corrected. Nothing to check.
      * units != units_verbatim, unit_suspect true    A CORRECTION, AND CORRECT. Counted and
        reported, never failed: a cell where the two disagree is the whole point of the field
        pair, and reading it as a value-agreement defect would be a false failure.
      * units != units_verbatim, unit_suspect absent  the defect. Asserted at 0.

    Also reported, not asserted (workstream B owns the record-level version of it in
    `outcome_semantics.check_outcome`): outcomes flagged `unit_suspect` that carry no printed form
    at all. On the v9.3 run that is all 556 of them, which is exactly why the defect count above
    reads 0 today and why the guard is proven on a synthetic record in the test suite instead.
    """
    unflagged, corrected, flagged_no_printed_form, n_outcomes, skipped = [], 0, [], 0, 0
    with open(out_csv, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            n = int(r['n_outcomes'] or 0)
            if not n:
                continue
            # `_split` expands the collapsed all-empty join back to n empty tokens, so a
            # field no outcome populates stays index-aligned for this token-by-token read.
            u = _split(r.get('units'), n)
            v = _split(r.get('units_verbatim'), n)
            k = _split(r.get('outcome_unit_suspect'), n)
            if not (len(u) == len(v) == len(k) == n):
                # A misaligned row cannot be read token-by-token, and `require_alignment` is where
                # that is an error. Skipping it here is not silent: the count is reported, so a
                # caller that runs this check WITHOUT the alignment audit still sees the gap.
                skipped += 1
                continue
            n_outcomes += n
            for i in range(n):
                ui, vi, ki = u[i].strip(), v[i].strip(), k[i].strip()
                if ui and vi and ui != vi:
                    if _is_true(ki):
                        corrected += 1
                    else:
                        unflagged.append('%s/outcome %d: units=%r units_verbatim=%r '
                                         'unit_suspect=%r'
                                         % (r['pair_uid'], i, ui[:40], vi[:40], ki))
                elif _is_true(ki) and not vi:
                    flagged_no_printed_form.append('%s/outcome %d' % (r['pair_uid'], i))
    IG.require_unit_correction_flagged(unflagged, 'exported unit corrections vs unit_suspect')
    return {
        'asserted': {
            'outcomes_with_a_corrected_unit_and_no_flag': len(unflagged),
        },
        'reported_not_asserted': {
            'outcome_rows_read': n_outcomes,
            'pairs_skipped_as_misaligned': skipped,
            'outcomes_with_a_flagged_unit_correction': corrected,
            'outcomes_flagged_with_no_printed_form_recorded': len(flagged_no_printed_form),
            'correction_note': ('units != units_verbatim with unit_suspect=true is a CORRECTION '
                                'and is correct; it is counted here, never failed'),
        },
    }


def enumeration_restratification(records):
    """Fix 4's measured impact: the contract's class against the deleted re-derivation.

    Every count here is over the real cohort, and `legacy_*` rows exist only to quantify what the
    re-derivation did. A cohort without `pair_basis` yields `restratifiable: False` and no
    old-versus-new table at all -- the contract's class cannot be computed for it, so the earlier
    results stratified on the derived field are UNAVAILABLE, not merely changed.
    """
    rows, xtab = [], collections.Counter()
    for pid in sorted(records):
        for ei, ep in enumerate(records[pid].get('episodes') or []):
            for pj, p in enumerate(ep.get('pair_changes') or []):
                rows.append((pid, p.get('pair_basis'), enumeration_class(p),
                             legacy_derived_enumeration_class(p, ep)))
    IG.require_nonempty(rows, 'enumeration restratification')
    n_missing = sum(1 for r in rows if r[1] is None or str(r[1]).strip() == '')
    mode = IG.require_pair_basis_total(len(rows), n_missing, 'pair_basis population')
    IG.require_enumeration_mapping([r[1] for r in rows], 'pair_basis vocabulary')
    for _, pb, new, old in rows:
        xtab[(str(pb), old, new)] += 1
    viol = [r for r in rows if r[1] and r[2] != r[3]]
    agreed = [r for r in rows if r[1] and r[2] == r[3]]
    return {
        'cohort_mode': mode,
        'restratifiable': mode != 'legacy_pre_pair_basis',
        'n_pairs': len(rows), 'n_papers': len({r[0] for r in rows}),
        'n_pairs_without_pair_basis': n_missing,
        'dist_pair_basis': dict(collections.Counter(str(r[1]) for r in rows).most_common()),
        'new_contract_class': dict(collections.Counter(r[2] for r in rows).most_common()),
        'old_derived_class': dict(collections.Counter(r[3] for r in rows).most_common()),
        'n_pairs_reclassified': len(viol),
        'pct_pairs_reclassified': round(100.0 * len(viol) / len(rows), 2),
        'n_papers_with_a_reclassified_pair': len({r[0] for r in viol}),
        'n_pairs_unchanged': len(agreed),
        'reclassified_by_direction': dict(collections.Counter(
            '%s: %s -> %s' % (r[1], r[3], r[2]) for r in viol).most_common()),
        'compliant_by_direction': dict(collections.Counter(
            '%s: %s == %s' % (r[1], r[3], r[2]) for r in agreed).most_common()),
        'crosstab_pair_basis_old_new': {'%s | old=%s | new=%s' % k: v
                                        for k, v in sorted(xtab.items())},
    }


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
    ap.add_argument('--answer-key', default=None,
                    help='Override the in-cohort answer key path. The key is checked against the '
                         'cohort either way (Fix 3), so a mismatch fails instead of blanking every '
                         'structure column.')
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
    keypath = a.answer_key or os.path.join(a.cohort, 'ANSWER_KEY_DO_NOT_SHIP.json')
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

    # FIX 4: the contract's enumeration class, and what the deleted re-derivation did to it.
    restrat = enumeration_restratification(recs)
    json.dump(restrat, open(os.path.join(a.out, '_enumeration_restratification.json'), 'w'),
              indent=1)
    print('\n-- Fix 4: enumeration_class now read from pair_basis (CONTRACT.md rule 9e) --')
    print('   cohort mode                              %s' % restrat['cohort_mode'])
    if restrat['restratifiable']:
        print('   pairs reclassified vs the re-derivation  %d/%d (%.1f%%) over %d papers'
              % (restrat['n_pairs_reclassified'], restrat['n_pairs'],
                 restrat['pct_pairs_reclassified'],
                 restrat['n_papers_with_a_reclassified_pair']))
        for k, v in restrat['reclassified_by_direction'].items():
            print('     %-62s %5d' % (k, v))
        print('   contract class:  %s' % restrat['new_contract_class'])
        print('   old derived   :  %s' % restrat['old_derived_class'])
    else:
        print('   this cohort predates pair_basis: enumeration_class is UNAVAILABLE for all %d '
              'pairs.' % restrat['n_pairs'])
        print('   Statistics stratified on the OLD derived field cannot be restratified and must '
              'be reported as unavailable, not back-filled from a proxy.')

    # FIX 5b: the ' || ' joins' index-alignment promise, verified; cosmetics measured.
    joins = audit_join_integrity(recs, os.path.join(a.out, 'v9_2_all_pairs.csv'))
    json.dump(joins, open(os.path.join(a.out, '_join_and_cosmetic_audit.json'), 'w'), indent=1)
    print('\n-- Fix 5b: join reversibility and index alignment --')
    for k, v in joins['asserted'].items():
        print('   %-48s %5d' % (k, v))

    # Rule 9c-bis: the three-field unit relationship, on the exported cells.
    units_audit = audit_unit_corrections(os.path.join(a.out, 'v9_2_all_pairs.csv'))
    json.dump(units_audit, open(os.path.join(a.out, '_unit_correction_audit.json'), 'w'), indent=1)
    print('\n-- Rule 9c-bis: units vs units_verbatim vs unit_suspect (exported cells) --')
    for k, v in units_audit['asserted'].items():
        print('   %-48s %5d' % (k, v))
    print('   %-48s %5d  (correct, not a defect)'
          % ('outcomes_with_a_flagged_unit_correction',
             units_audit['reported_not_asserted']['outcomes_with_a_flagged_unit_correction']))

    # FIX 5: value agreement, cell by cell, against the source records.
    va = verify_value_agreement(recs, meta, keyidx, os.path.join(a.out, 'v9_2_all_pairs.csv'))
    json.dump(va, open(os.path.join(a.out, '_value_agreement.json'), 'w'), indent=1)
    print('\n-- Fix 5: exported VALUES verified against the source records --')
    print('   %d rows x %d declared columns = %d cells compared, %d disagreement(s)'
          % (va['n_rows'], va['n_columns_compared'], va['n_cells_compared'],
             va['n_disagreements']))

    json.dump({'pairs': len(pairs), 'episodes': len(eps), 'papers': n,
               'pairs_both_smiles': res,
               'episodes_zero_pairs': sum(1 for e in eps if not e['n_pairs']),
               'answer_key_coverage': cov,
               'suspect_flags': susp,
               'enumeration_restratification': restrat,
               'value_agreement': va,
               'join_and_cosmetic_audit': joins,
               'unit_correction_audit': units_audit},
              open(os.path.join(a.out, '_export_counts.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
