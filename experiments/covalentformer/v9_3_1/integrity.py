#!/usr/bin/env python3
"""Fix 3 -- deterministic integrity assertions, so silent partial processing is impossible.

WHY THIS FILE EXISTS. Three confirmed silent half-corpus runs on 2026-12-19, all of which printed
a number that looked like a result:

  1. `correction_layer.py --key` defaulted to the v9.2 answer key while `--tasks` pointed at the
     v9.3 run packets. The paper loop is `if not os.path.exists(tp): continue`, so the 50 papers
     that are in the v9.3 cohort but not in the v9.2 key were skipped in silence and the layer
     printed `papers swept: 50` as if 50 were the corpus. MEASURED here, not asserted: see
     `tests/test_v9_3_1_integrity.py::test_measured_half_corpus_sweep_is_reproducible`.
     Worse, and never noticed: the v9.3 key spells its documents `doc_36854` while the v9.2 key
     spells them `36854`, and the loop builds `'doc_%s.json' % doc_num` -- so passing the CORRECT
     key for the cohort yields `doc_doc_36854.json`, which exists for no paper, and the layer
     sweeps 0/100 while still exiting 0.
  2. `export_review_package.answer_key()` returns `{}` for a missing file. Every structure column
     then came out blank and the script reported `both endpoints with a SMILES: 0/3021 (0.0%)` as
     a finding about the extraction rather than as its own broken input.
  3. A frozen predictions file was nearly written with 0 records because a collection key inside
     the source report was guessed instead of read.

THE SHAPE OF THE FIX. Every one of those is the same defect: a stage could not reach part of its
input and carried on. So:

  * A paper in the cohort that a stage cannot reach is an ERROR, never a `continue`.
  * An empty or zero-row output FAILS. There is no legitimate run of these stages that produces
    nothing, so "nothing" is a broken input, not a result.
  * A key file that does not exist, or that is empty, FAILS. `{}` is not a default.
  * An identifier is NORMALISED once, in one place (`norm_doc`), and a join whose hit rate is
    below what the caller declares FAILS and names the misses.
  * A schema is declared by the columns a consumer actually reads, and a missing one FAILS.

None of these is a heuristic. Each takes an expected set or count from the caller and compares it
to what was actually reached; no check passes because a number "looks reasonable".

Raised errors are `IntegrityError`, which carries the counts so a caller can print them.
"""
from __future__ import annotations

import os
import re


class IntegrityError(AssertionError):
    """A stage could not reach part of its declared input, or produced nothing."""

    def __init__(self, message, **counts):
        super().__init__(message)
        self.counts = counts


def _fail(msg, **counts):
    detail = ''.join('\n    %-34s %s' % (k, v) for k, v in counts.items())
    raise IntegrityError('INTEGRITY: %s%s' % (msg, detail), **counts)


# --------------------------------------------------------------------------- identifiers

def norm_doc(x):
    """One spelling for a document id: the bare number, as a string.

    The v9.2 answer key is keyed `36854`, the v9.3 run key `doc_36854`, the submissions
    `doc_36854__a.json`, and the packets `doc_36854.json`. Four spellings of one identifier is
    how defect 1 above got in: whoever joins them must normalise, and must do it in ONE place or
    the next joiner picks a different one.
    """
    s = str(x).strip()
    s = re.sub(r'__[ab]\.json$', '', s)
    s = re.sub(r'\.json$', '', s)
    s = re.sub(r'^doc[_-]+', '', s)
    return s


def norm_docs(xs):
    return {norm_doc(x) for x in xs}


# --------------------------------------------------------------------------- existence

def require_file(path, what):
    """A missing input file FAILS. It is never an empty dict."""
    if not path:
        _fail('%s: no path given' % what, path=repr(path))
    if not os.path.exists(path):
        _fail('%s: file does not exist' % what, path=os.path.abspath(path))
    if os.path.getsize(path) == 0:
        _fail('%s: file is empty (0 bytes)' % what, path=os.path.abspath(path))
    return path


def require_nonempty(obj, what, min_n=1):
    """An empty or zero-row output FAILS loudly instead of being reported as a result."""
    n = len(obj)
    if n < min_n:
        _fail('%s produced %d item(s); the minimum is %d. An empty output of this stage is a '
              'broken input, not a finding.' % (what, n, min_n), n=n, min_n=min_n)
    return obj


def require_cardinality(n, expected, what):
    """Output row count must equal what the stage declared it would produce."""
    if int(n) != int(expected):
        _fail('%s: produced %d rows, expected %d' % (what, n, expected), got=n, expected=expected)
    return n


# --------------------------------------------------------------------------- coverage

def require_coverage(expected, reached, what, allow_missing=(), max_missing=0):
    """Every id in `expected` must have been reached by this stage.

    `allow_missing` is an EXPLICIT exemption list -- a paper is exempted by name and on the
    record, never by a `continue` that nobody sees. `max_missing` is a declared budget; the
    default 0 means a single unreachable paper is an error.
    """
    exp, got = norm_docs(expected), norm_docs(reached)
    exempt = norm_docs(allow_missing)
    missing = sorted(exp - got - exempt)
    if len(missing) > max_missing:
        _fail('%s reached %d/%d of the ids it was given; %d unreachable. A paper in the cohort '
              'that a stage cannot reach is an ERROR, not a skip.'
              % (what, len(exp & got), len(exp), len(missing)),
              n_expected=len(exp), n_reached=len(exp & got), n_missing=len(missing),
              missing=missing[:25] + (['...'] if len(missing) > 25 else []),
              exempted=sorted(exempt) or None, max_missing=max_missing)
    extra = sorted(got - exp)
    return {'n_expected': len(exp), 'n_reached': len(exp & got), 'missing': missing,
            'unexpected_extra': extra, 'exempted': sorted(exempt)}


def require_key_covers_cohort(key_docs, cohort_docs, what, max_missing=0):
    """The answer key must cover the cohort being processed.

    This is the check that the v9.2-key-vs-v9.3-cohort run would have failed: the two sets
    intersect in exactly 50 of 100 papers, and nothing in the old code compared them.
    """
    r = require_coverage(cohort_docs, key_docs, what, max_missing=max_missing)
    r['n_key_docs_not_in_cohort'] = len(r['unexpected_extra'])
    return r


# --------------------------------------------------------------------------- joins

def require_join(left_keys, right_keys, what, min_hit_rate=1.0):
    """Join completeness. A join that hits nothing used to print `UID JOIN FAILED` and return."""
    L, R = set(left_keys), set(right_keys)
    if not L:
        _fail('%s: left side of the join is empty' % what, n_left=0)
    hits = len(L & R)
    rate = hits / len(L)
    if rate < min_hit_rate - 1e-12:
        miss = sorted(L - R)
        _fail('%s: join hit %d/%d (%.1f%%), below the declared floor of %.1f%%'
              % (what, hits, len(L), 100 * rate, 100 * min_hit_rate),
              n_left=len(L), n_right=len(R), n_hits=hits,
              examples_missing=miss[:10])
    return {'n_left': len(L), 'n_right': len(R), 'n_hits': hits, 'hit_rate': rate}


# --------------------------------------------------------------------------- schema

def require_columns(header, required, what):
    """Schema compatibility: a consumer declares the columns it reads, and a missing one FAILS.

    A silently absent column is how the suspect flags were lost (Fix 2): `csv.DictWriter` is
    constructed with `extrasaction='ignore'`, so a field the row builder populates but the column
    list omits is dropped without a word.
    """
    have = set(header or [])
    missing = [c for c in required if c not in have]
    if missing:
        _fail('%s: required column(s) absent from the schema' % what,
              missing=missing, n_columns=len(have))
    return True


def require_schema_exact(header, declared, what):
    """The written header must be EXACTLY the declared schema -- same columns, same order.

    `require_columns` proves a required column is PRESENT; it passes a header that carries extra
    columns, and it says nothing about a header written from a stale column list. That is the
    hole F-1 came through: `OUTCOME_FIELD_MAP` grew five rule-9c-bis fields, the shipped CSV was
    written before it did, and every presence check still passed on 91 columns because the five
    were simply never asked for. Worse than a missing value: the rule-9c-bis unit-correction
    guard reads `units_verbatim` token by token, so against a CSV with no such column it can only
    ever read 0 -- a guard that cannot see its own input reports clean forever.

    So the header is compared against the schema the exporter DECLARES TODAY, recomputed from
    `OUTCOME_FIELD_MAP` on every run, and any difference in either direction fails:

      * a declared column absent from the header   the stale-artifact defect (F-1)
      * a header column nobody declares            a column dropped from the map, or renamed,
                                                   while the frozen column list kept it
      * the same columns in a different order      index-aligned joins are read positionally by
                                                   consumers and by `audit_unit_corrections`
    """
    have, want = list(header or []), list(declared or [])
    if have == want:
        return True
    missing = [c for c in want if c not in set(have)]
    unexpected = [c for c in have if c not in set(want)]
    if missing or unexpected:
        _fail('%s: the exported header is not the declared schema. A header written from a stale '
              'column list passes every presence check, and a guard that reads a column the CSV '
              'does not carry can only ever read 0.' % what,
              n_header=len(have), n_declared=len(want),
              declared_but_absent=missing, present_but_undeclared=unexpected)
    _fail('%s: the exported header holds the declared columns in a DIFFERENT ORDER. The \' || \' '
          'joins are read positionally, so column order is part of the schema.' % what,
          n_columns=len(have),
          first_difference=next('%d: header=%s declared=%s' % (i, a, b)
                                for i, (a, b) in enumerate(zip(have, want)) if a != b))


#: Unknown populated fields seen during one export, kept so the caller can write a sidecar.
#: {field_name: [ {where, value, record locators...}, ... ]}
UNKNOWN_FIELD_SIDECAR = {}


def reset_unknown_field_sidecar():
    """Start a fresh export. The sidecar is module state, so a second export in one process
    would otherwise inherit the first one's findings and misreport which batch they came from."""
    UNKNOWN_FIELD_SIDECAR.clear()


def require_fields_exported(row_keys, column_names, what, allow_dropped=(),
                            sidecar=False, row=None, locator=None):
    """Every field the row builder populates must have a column, or be exempted by name.

    This is the direct guard on `extrasaction='ignore'`.

    WHY A SIDECAR MODE (2026-12-21). Halting is right for a schema DEFECT and wrong for a field
    the contract never closed. Two consecutive external runs coined new spellings for the same
    quantities -- reported_sd_* then sem_*, figure_id then figure_ref -- and each halted the export
    until a human added a column. Across a 600-batch production run that is a manual intervention
    per batch, which is exactly what unattended operation cannot have.

    With `sidecar=True` an unknown POPULATED field is recorded in full -- name, value, and the
    record it came from -- and the row is exported without it. Nothing is discarded: the sidecar
    is written beside the CSV and the value is recoverable from it and from the original
    submission. What this mode does NOT soften: a missing mandatory column, a broken join, a
    header that disagrees with the declared schema, or an unreadable record all still fail hard.
    Those are defects. An unknown field name is a vocabulary the contract left open.
    """
    dropped = sorted(set(row_keys) - set(column_names) - set(allow_dropped))
    if not dropped:
        return True
    if not sidecar:
        _fail('%s: %d populated field(s) have no column and would be dropped silently by '
              "DictWriter(extrasaction='ignore')" % (what, len(dropped)),
              dropped=dropped, exempted=sorted(allow_dropped) or None)
    for f in dropped:
        UNKNOWN_FIELD_SIDECAR.setdefault(f, []).append(dict(
            where=what,
            locator=locator,
            value=(row or {}).get(f),
        ))
    return True


def unknown_field_report():
    """What the sidecar holds, consolidated ACROSS the whole export.

    `n_records` is how many records carried the field, so a field coined once by one extractor is
    visibly different from one the whole cohort uses -- that is the signal for which spellings
    deserve a real column in the next contract revision.
    """
    out = {}
    for f, hits in sorted(UNKNOWN_FIELD_SIDECAR.items()):
        out[f] = dict(n_records=len(hits),
                      first_seen=hits[0].get('locator'),
                      sample_values=[h.get('value') for h in hits[:5]],
                      records=hits)
    return out


# --------------------------------------------------------------------------- reporting

def coverage_line(label, r):
    """One printable line, so coverage is stated in the output and not only in an exception."""
    return ('  %-44s %3d/%-3d reached%s'
            % (label, r['n_reached'], r['n_expected'],
               ('  MISSING=%s' % r['missing'][:5]) if r['missing'] else ''))


# ------------------------------------------------------- contract-mandated field mappings
#: CONTRACT.md rule 9e: "`pair_basis` is also where the explicit-versus-enumerated distinction is
#: recorded, and the only place it is recorded. ... The mapping is fixed and total. ... Nothing
#: downstream re-derives this from the text."
#: FIX 4 exists because the exporter re-derived it anyway, from `intent_pair_link`,
#: `assignment_by_order`, `before_inferred` and `pair_source`, and disagreed with the contract on
#: 914/3021 pairs (30.3%) across 86 papers of the v9.3 run.
ENUMERATION_CLASS_BY_PAIR_BASIS = {
    'explicit': 'explicitly_discussed',
    'stated_series': 'systematically_enumerated',
    'systematic': 'systematically_enumerated',
}

#: What a cohort that predates `pair_basis` (v9.2 and earlier) gets. NOT a proxy: the distinction
#: is unavailable for those records and every statistic stratified on it is unavailable with it.
ENUMERATION_CLASS_UNAVAILABLE = 'unavailable_pre_v9_3_no_pair_basis'


def require_enumeration_mapping(basis_values, what):
    """Every observed `pair_basis` must be a key of the contract's fixed, total mapping.

    An unrecognised value means either an extractor invented a vocabulary item or the contract
    moved. Both are errors here: the alternative is a silent fall-through to 'unclear', which is
    how a re-derivation gets reintroduced.
    """
    seen = {v for v in basis_values if v is not None and str(v).strip() != ''}
    unknown = sorted(seen - set(ENUMERATION_CLASS_BY_PAIR_BASIS))
    if unknown:
        _fail('%s: pair_basis value(s) outside the contract mapping (CONTRACT.md rule 9e, '
              '"fixed and total")' % what,
              unknown=unknown, allowed=sorted(ENUMERATION_CLASS_BY_PAIR_BASIS))
    return True


def require_pair_basis_total(n_pairs, n_missing, what, max_missing=0):
    """`pair_basis` is REQUIRED on every v9.3 pair. Decide, explicitly, which cohort this is.

    Three cases, and the middle one is the dangerous one:
      * none missing              -> a v9.3 cohort; the mapping applies to every pair.
      * ALL missing               -> a cohort that predates the field (v9.2 pilot and earlier).
        Every pair is marked unavailable; nothing is back-filled from a proxy.
      * SOME missing              -> ERROR. A partially populated required field would silently
        produce a mixture of contract-derived and unavailable classes in one column, and any
        statistic over that column would be a blend of two different definitions.
    """
    if n_pairs <= 0:
        _fail('%s: no pairs to classify' % what, n_pairs=n_pairs)
    if n_missing == 0:
        return 'v9_3_pair_basis_present'
    if n_missing == n_pairs:
        return 'legacy_pre_pair_basis'
    if n_missing <= max_missing:
        return 'v9_3_pair_basis_partial_declared'
    _fail('%s: pair_basis is REQUIRED on every pair (CONTRACT.md rule 9e) but is absent on %d of '
          '%d. A partially populated required field cannot be mapped: the column would mix '
          'contract-derived classes with unavailable ones.' % (what, n_missing, n_pairs),
          n_pairs=n_pairs, n_missing=n_missing, max_missing=max_missing)


# ------------------------------------------------------- value agreement (not merely presence)

def cell(v):
    """The exact string `csv.DictWriter` writes for a Python value.

    The comparison below is against what is ON DISK, so the expected side must be rendered the
    same way: None becomes the empty cell, everything else `str()`. bool renders 'True'/'False',
    int renders without decoration. Empty string and the absent key both render '' here, which is
    why the export also carries the `*_resolved` booleans -- the CSV cannot distinguish them.
    """
    return '' if v is None else str(v)


def require_value_agreement(csv_path, expected, what, key='pair_uid', declared=(),
                            max_disagreements=0, report_limit=20):
    """Source record vs exported record, VALUE by VALUE, read back from disk.

    `require_columns` and `require_fields_exported` prove a column EXISTS. Three defects in a row
    showed that presence is not enough -- a column can exist and carry a value that disagrees with
    the source record:

      * `pair_basis`        existed in no column at all      (presence defect, Fix F6)
      * `unit_suspect`      existed in no column at all      (presence defect, Fix 2)
      * `enumeration_class` existed, and contradicted the contract on 30.3% of pairs  (VALUE defect)

    Only the third is caught by this function, and nothing before it could have caught it.

    `expected` is {key: {column: value}} built from the SOURCE records by the declared
    transformation for each column. Every column of the CSV must be either (a) present in
    `expected`, and then its cell must equal `cell(expected_value)` exactly, or (b) named in
    `declared` -- the explicit list of columns that are NOT a copy of a source field (joins from
    an external database, counts computed from the record, identifiers assembled by the exporter).
    A column that is neither is an UNDECLARED TRANSFORMATION and fails: that is the hole this
    function closes, because a silently rewritten column looks exactly like a faithfully copied
    one until someone compares the values.
    """
    import csv as _csv
    with open(csv_path, newline='', encoding='utf-8') as fh:
        rd = _csv.DictReader(fh)
        header = list(rd.fieldnames or [])
        got = {}
        for row in rd:
            got[row.get(key)] = row
    if not got:
        _fail('%s: exported CSV has no rows to compare' % what, path=csv_path)

    declared = set(declared)
    checked_cols = set()
    for m in expected.values():
        checked_cols |= set(m)
    undeclared = sorted(set(header) - checked_cols - declared - {key})
    if undeclared:
        _fail('%s: %d exported column(s) are compared against nothing. Declare each either as a '
              'copy of a source field or, explicitly, as a transformation.'
              % (what, len(undeclared)), undeclared=undeclared)

    missing_keys = sorted(set(expected) - set(got))
    extra_keys = sorted(set(got) - set(expected))
    if missing_keys or extra_keys:
        _fail('%s: exported rows do not correspond 1:1 with source records' % what,
              n_source=len(expected), n_exported=len(got),
              source_not_exported=missing_keys[:10], exported_not_in_source=extra_keys[:10])

    per_col = {}
    examples = []
    for k, exp_row in expected.items():
        row = got[k]
        for col, val in exp_row.items():
            if col not in row:
                per_col[col] = per_col.get(col, 0) + 1
                if len(examples) < report_limit:
                    examples.append({key: k, 'column': col, 'source': cell(val),
                                     'exported': '<COLUMN ABSENT>'})
                continue
            want, have = cell(val), row[col]
            if want != have:
                per_col[col] = per_col.get(col, 0) + 1
                if len(examples) < report_limit:
                    examples.append({key: k, 'column': col, 'source': want[:160],
                                     'exported': (have or '')[:160]})
    n_bad = sum(per_col.values())
    rep = {'what': what, 'n_rows': len(got), 'n_columns_compared': len(checked_cols),
           'n_columns_declared_transformed': len(declared & set(header)),
           'n_cells_compared': sum(len(v) for v in expected.values()),
           'n_disagreements': n_bad, 'disagreements_by_column': dict(sorted(per_col.items())),
           'examples': examples}
    if n_bad > max_disagreements:
        _fail('%s: %d exported cell(s) in %d column(s) disagree with the source record and are '
              'not a declared transformation' % (what, n_bad, len(per_col)),
              disagreements_by_column=rep['disagreements_by_column'],
              examples=examples[:5], max_disagreements=max_disagreements)
    return rep


def require_alignment(mismatches, what, max_mismatches=0, report_limit=10):
    """The ' || ' joins promise index alignment; this is where that promise is checked.

    The export's own header docstring states that "column k of one lines up with column k of the
    other". Nothing verified it. A join whose token count does not equal the number of outcomes
    (or whose text and quote columns disagree in length) silently reassigns values to the wrong
    endpoint -- a reviewer then reads endpoint 2's number against endpoint 1's unit.
    """
    if len(mismatches) > max_mismatches:
        _fail('%s: %d row(s) whose \' || \'-joined columns are not index-aligned. A misaligned '
              'join reassigns values to the wrong endpoint.' % (what, len(mismatches)),
              n_mismatched=len(mismatches), examples=list(mismatches)[:report_limit],
              max_mismatches=max_mismatches)
    return True


def require_unit_correction_flagged(occurrences, what, max_occurrences=0, report_limit=10):
    """Rule 9c-bis's three-field relationship: a CORRECTED unit must carry its flag.

    `units` holds the corrected, machine-readable unit; `units_verbatim` holds the unit AS
    PRINTED, damaged forms included. THE TWO DISAGREEING IS THE CORRECT SHAPE of a corrected
    outcome, not a defect and never a value-agreement failure -- each column is rebuilt from its
    own source field by its own declared transform, so the agreement check never compares one
    against the other.

    What is a defect is a disagreement with NO `unit_suspect: true` beside it. A silent correction
    then reaches the reviewer looking exactly like a faithful transcription, and the uncertainty
    rule 9c-bis exists to carry stops propagating. That is the same shape as every defect this
    file was written for: the signal is detected upstream and erased on the way out.

    WHY THIS IS ASSERTED ON A SYNTHETIC RECORD. Workstream B measured `corrected_unit_without_flag`
    at 0 of 5,081 outcomes on the v9.3 run -- but necessarily 0, because no record could carry
    `units_verbatim` at all until `OUTCOME_FIELD_MAP` was extended (of the 556 `unit_suspect`
    outcomes, 387 put a whole sentence in `units`, 94 the damaged unit itself, and 0 a corrected
    machine-readable unit). A guard whose only evidence is a corpus that cannot exercise it is not
    proven, so the test suite exercises this one on a synthetic record and on an injected mutation,
    before the first real corrected unit arrives rather than after.
    """
    if len(occurrences) > max_occurrences:
        _fail('%s: %d exported outcome(s) carry `units` != `units_verbatim` with no '
              '`unit_suspect: true`. A corrected unit without its flag is a SILENT correction: '
              'the reviewer cannot tell it from a faithful transcription (CONTRACT.md rule '
              '9c-bis).' % (what, len(occurrences)),
              n_occurrences=len(occurrences), examples=list(occurrences)[:report_limit],
              max_occurrences=max_occurrences)
    return True


def require_delimiter_free(occurrences, delim, what, max_occurrences=0, report_limit=10):
    """No source value may contain the join delimiter, or the join stops being reversible.

    If an extractor's quote itself contains ' || ', splitting the exported cell yields more tokens
    than there are outcomes and every token after it is attributed to the wrong endpoint. Measured
    at 0 occurrences over the v9.3 run cohort; asserted so it stays 0.
    """
    if len(occurrences) > max_occurrences:
        _fail('%s: %d source value(s) contain the join delimiter %r, so the exported join is not '
              'reversible' % (what, len(occurrences), delim),
              n_occurrences=len(occurrences), examples=list(occurrences)[:report_limit],
              max_occurrences=max_occurrences)
    return True
