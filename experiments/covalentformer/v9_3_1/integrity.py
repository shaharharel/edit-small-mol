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


def require_fields_exported(row_keys, column_names, what, allow_dropped=()):
    """Every field the row builder populates must have a column, or be exempted by name.

    This is the direct guard on `extrasaction='ignore'`.
    """
    dropped = sorted(set(row_keys) - set(column_names) - set(allow_dropped))
    if dropped:
        _fail('%s: %d populated field(s) have no column and would be dropped silently by '
              "DictWriter(extrasaction='ignore')" % (what, len(dropped)),
              dropped=dropped, exempted=sorted(allow_dropped) or None)
    return True


# --------------------------------------------------------------------------- reporting

def coverage_line(label, r):
    """One printable line, so coverage is stated in the output and not only in an exception."""
    return ('  %-44s %3d/%-3d reached%s'
            % (label, r['n_reached'], r['n_expected'],
               ('  MISSING=%s' % r['missing'][:5]) if r['missing'] else ''))
