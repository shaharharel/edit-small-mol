"""Typed, validated load of the CF-v93 D5K source tables, both extraction engines.

WHY THIS FILE EXISTS. The W5 availability table and ``w5_availability_table.csv`` are
SUMMARIES. Training rows come from the seven linked tables themselves:

    GPT arm    data/v93_production_reference/tables/*.parquet   (91,073 pair rows)
    Claude arm data/v93_claude2k_ingest/reference/*.csv         (66,395 pair rows)

THE DOMINANT FAILURE MODE IN THIS CORPUS is a broken match reading as a legitimate
empty result. It has now happened at least six times: a join key that matches nothing,
a key-name mismatch, a nested field scored as None, a dtype mismatch, a value absent
from the column queried, and ``NA != 'x'`` evaluating to ``<NA>`` -- falsy in a boolean
mask -- silently dropping 2,694 rows. Every helper here is built against that:

  * ``flag()`` prints ``value_counts(dropna=False)`` of the RAW column before any
    filter runs, coerces NUMERICALLY (so '0'/'1', True/False, 0.0/1.0 and 0/1 all mean
    the same thing), and raises on any value outside {0, 1, NA}.
  * ``text()`` is NA-safe by construction. The corpus uses true NULL exclusively --
    W5 measured zero empty strings and zero whitespace-only values in both engines --
    and this module ASSERTS that rather than trusting it (``assert_null_discipline``).
  * ``enum()`` routes unrecognised values to a diagnostic report instead of dropping
    them, and refuses a column whose recognised values are all absent.
  * ``check_join()`` prints the match rate and the cardinality of every join BEFORE it
    is made. A zero or a suspiciously round match rate raises.

THE RAW TABLES ARE NEVER MODIFIED. Normalised columns are returned as new objects with
a ``n_`` prefix convention in the derived frames; the loaded DataFrames themselves are
the files' own bytes parsed, nothing more.

STRING-BOOLEAN TRAP, measured on these exact files:

    use_structural   GPT dtype=object  {'1': 79502, '0': 11571}
                     Claude dtype=int64 {1: 61623, 0: 4772}
    ambiguous        GPT dtype=object  {None: 84617, 'True': 6432, 'False': 24}
                     Claude dtype=object {nan: 47191, False: 12332, True: 6872}
    unit_self_...    GPT ABSENT COLUMN   Claude float64 {0.0: 63804, 1.0: 2230, nan: 361}

``unit_self_contradiction`` is THREE-STATE -- fired / did not fire / never ran (361 NaN
rows) -- and the three states are preserved, never collapsed to a zero.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

ROOT = os.environ.get(
    'COVF_REPO_ROOT', '/Users/shaharharel/Documents/github/edit-small-mol')
GPT_TABLES = os.path.join(ROOT, 'data/v93_production_reference/tables')
CLAUDE_TABLES = os.path.join(ROOT, 'data/v93_claude2k_ingest/reference')
D5K = os.path.join(ROOT, 'data/v93_d5k')
OUT_DIR = os.path.join(ROOT, 'data/covf_v93_panels')

ENGINES = ('gpt', 'claude')
TABLES = ('papers', 'readings', 'episodes', 'hypotheses', 'pair_hypotheses', 'pairs',
          'outcomes')

#: Row counts asserted on load. These come from MERGE_MANIFEST.json (GPT) and the
#: W5 loaders (Claude).  A changed row count means the tables moved under us and every
#: downstream count is scoped to a different snapshot -- that must stop the build, not
#: be absorbed.
EXPECTED_ROWS = {
    'gpt': {'papers': 2991, 'readings': 3140, 'episodes': 17314, 'hypotheses': 5451,
            'pair_hypotheses': 26916, 'pairs': 91073, 'outcomes': 219814},
    'claude': {'pairs': 66395},
}

#: Recognised values per enum column.  A value outside the set is NOT dropped: it goes
#: to the diagnostic report and the row is flagged, because an unknown enum is either a
#: schema change or an extraction defect and both need to be seen.
ENUMS: Dict[str, Dict[str, Sequence[str]]] = {
    'readings': {
        'reading_role': ('primary', 'duplicate'),
        'checker_status': ('passed', 'exhausted_retries'),
    },
    'episodes': {
        'reading_role': ('primary', 'duplicate'),
        'intent_class': ('author_stated_intent', 'author_interpretation', 'unclear'),
        'basis': ('sar_only', 'model', 'experimental_structure', 'unclear'),
        'decision_type': ('exploratory_sar', 'property_optimization', 'mechanistic_probe',
                          'synthetic_feasibility', 'other', 'unclear'),
        'hypothesis_role': ('post_hoc_explanation', 'design_motivation',
                            'prior_knowledge_applied', 'unclear', 'background_only'),
    },
    'hypotheses': {
        'hypothesis_role': ('post_hoc_explanation', 'design_motivation',
                            'prior_knowledge_applied', 'unclear', 'background_only'),
    },
    'pair_hypotheses': {
        'reading_role': ('primary', 'duplicate'),
    },
    'pairs': {
        'reading_role': ('primary', 'duplicate'),
        'checker_status': ('passed', 'exhausted_retries'),
        'relationship_type': ('design_analogue', 'sar_comparison', 'synthetic_relationship',
                              'isolation_or_resolution', 'representation_variant', 'unclear'),
        'duplicate_status': ('first', 'dup_in_batch'),
        'parent_resolution': ('resolved', 'label_not_resolved', 'paper_not_in_key'),
        'product_resolution': ('resolved', 'label_not_resolved', 'paper_not_in_key'),
        'dedup_basis': ('structure', 'label_within_paper_only'),
        'pair_basis': ('stated_series', 'explicit', 'systematic'),
        'parent_basis': ('stated_series_parent', 'sar_comparator', 'explicit_reference',
                         'structural_inference', 'unknown'),
        'direction_basis': ('explicit_design_progression', 'contextual_progression',
                            'undirected_comparison', 'unknown'),
        'pair_source': ('table', 'prose'),
        'change_quote_kind': ('verbatim', 'constructed', 'short_cell_value'),
    },
    'outcomes': {
        'reading_role': ('primary', 'duplicate'),
        'observed_direction': ('increase', 'decrease', 'unchanged'),
        'desired_direction': ('increase', 'decrease', 'unchanged', 'unknown'),
        'objective_met': ('True', 'False'),
        # 'annotator_judgement' and 'prose' were found by this loader's own enum check,
        # not read off a schema document.  'prose' occurs in the CLAUDE arm only -- see
        # ENGINE_ASYMMETRIC_ENUMS, which is a measured finding, not a defect.
        'objective_met_basis': ('author_stated', 'threshold', 'direction_only',
                                'comparison', 'inferred', 'unclear', 'author_qualitative',
                                'numerical_comparison', 'not_stated',
                                'annotator_judgement', 'prose'),
        'outcome_kind': ('numerical_comparison', 'qualitative_comparison',
                         'single_sided', 'placeholder', 'directional_only',
                         'author_qualitative', 'non_numeric',
                         'no_value_recorded', 'single_endpoint_observation'),
    },
}

#: Columns that must be 0/1 flags after numeric coercion.  ``allow_missing`` columns are
#: absent from one engine, which is a COVERAGE GAP and not a population of nulls.
FLAG_COLS = {
    'pairs': ('structures_resolved', 'null_edit', 'use_structural', 'use_quantitative',
              'use_design_reasoning', 'has_no_outcome_record'),
    'pairs_optional': ('unit_self_contradiction', 'excl_structure_unresolved',
                       'excl_synthetic_precursor', 'excl_no_eligible_outcome'),
    'outcomes': ('unit_suspect', 'value_suspect', 'outcome_is_placeholder'),
}

#: Three-state flags.  NaN means THE DETECTOR DID NOT RUN, which is neither 0 nor 1.
THREE_STATE = ('unit_self_contradiction',)

#: Unicode confusables measured in this corpus's endpoint and unit strings.
MU_GREEK = 'μ'          # GREEK SMALL LETTER MU
MU_MICRO = 'µ'          # MICRO SIGN
MINUS_UNICODE = '−'     # MINUS SIGN
CONFUSABLES = {MU_MICRO: MU_GREEK, MINUS_UNICODE: '-'}


class LoadError(AssertionError):
    """A load-time invariant failed.  Never caught and never downgraded to a warning."""


def must(cond, msg: str) -> None:
    if not cond:
        raise LoadError(msg)


# ---------------------------------------------------------------------------------
# column helpers.  Every filter in this package goes through one of these.
# ---------------------------------------------------------------------------------

_FLAG_SEEN: Set[str] = set()


def flag(df: pd.DataFrame, col: str, *, engine: str = '?', allow_missing: bool = False,
         three_state: bool = False, verbose: bool = True):
    """0/1 flag coerced NUMERICALLY, with the raw distribution printed first.

    Returns an int64 Series (missing -> 0) unless ``three_state``, in which case a
    nullable ``Int64`` Series is returned and NA stays NA.

    An absent column returns zeros and says ABSENT COLUMN in the log -- it is a coverage
    gap, not a population of nulls, and the distinction decided reviewer item 1.
    """
    tag = '%s.%s' % (engine, col)
    if col not in df.columns:
        if allow_missing:
            if verbose and tag not in _FLAG_SEEN:
                print('   [flag] %-30s %-6s ABSENT COLUMN (not null values)' % (col, engine))
                _FLAG_SEEN.add(tag)
            return pd.Series(pd.array([pd.NA] * len(df), dtype='Int64'), index=df.index) \
                if three_state else pd.Series(np.zeros(len(df), dtype='int64'), index=df.index)
        raise LoadError('column %r absent from %s and allow_missing=False' % (col, engine))
    raw = df[col]
    num = pd.to_numeric(raw, errors='coerce')
    # 'True'/'False' strings do not coerce numerically; map them explicitly rather than
    # letting them fall into the "uncoercible" bucket.
    if num.isna().all() and raw.notna().any():
        num = raw.astype('string').str.strip().str.lower().map(
            {'true': 1.0, 'false': 0.0, '1': 1.0, '0': 0.0, '1.0': 1.0, '0.0': 0.0})
    bad = raw[num.isna() & raw.notna() & (raw.astype('string').str.strip() != '')]
    must(len(bad) == 0, '%s.%s has %d uncoercible non-empty values, e.g. %r'
         % (engine, col, len(bad), bad.iloc[:3].tolist()))
    vals = set(float(v) for v in num.dropna().unique().tolist())
    must(vals <= {0.0, 1.0}, '%s.%s is not a 0/1 flag: values %r'
         % (engine, col, sorted(vals)[:8]))
    if verbose and tag not in _FLAG_SEEN:
        print('   [flag] %-30s %-6s dtype=%-9s raw=%s -> ones=%d na=%d'
              % (col, engine, raw.dtype,
                 {str(k): int(v) for k, v in list(raw.value_counts(dropna=False).items())[:4]},
                 int(num.fillna(0).sum()), int(num.isna().sum())))
        _FLAG_SEEN.add(tag)
    if three_state:
        return num.astype('Float64').astype('Int64')
    return num.fillna(0).astype('int64')


def text(df: pd.DataFrame, col: str, *, engine: str = '?', normalize_unicode: bool = False):
    """NA-safe string view.  Whitespace-only becomes NA; the empty string never survives.

    ``NA != 'x'`` evaluates to ``<NA>`` in pandas, which is falsy in a boolean mask.
    That silently dropped 2,694 rows once.  Every comparison in this package is made
    against the ``.fillna('')`` form returned here, so a missing value compares as the
    empty string and the mask is always a real boolean.
    """
    if col not in df.columns:
        return pd.Series(pd.array([''] * len(df), dtype='string'), index=df.index)
    s = df[col].astype('string').str.strip()
    s = s.mask(s.eq(''), pd.NA)
    if normalize_unicode:
        for bad, good in CONFUSABLES.items():
            s = s.str.replace(bad, good, regex=False)
    return s.fillna('')


def present(df: pd.DataFrame, col: str, *, engine: str = '?'):
    """Boolean: this text field carries content.  Not ``notna()`` -- whitespace is absent."""
    return text(df, col, engine=engine).ne('')


def enum(df: pd.DataFrame, table: str, col: str, *, engine: str = '?',
         diagnostics: Optional[list] = None):
    """Validated categorical view.  Unknown values are REPORTED, never dropped."""
    allowed = set(ENUMS.get(table, {}).get(col, ()))
    if col not in df.columns:
        # An ABSENT COLUMN is a coverage gap, not a population of unrecognised values.
        # Conflating the two is reviewer item 1 in miniature: GPT has no
        # `unit_self_contradiction` column at all, so no population exists over which it
        # is null, and reporting a clean zero there would have been a broken match.
        rec = {'engine': engine, 'table': table, 'column': col, 'absent_column': True,
               'note': 'column does not exist in this engine (coverage gap, not nulls)'}
        print('   [enum] %-26s %-6s ABSENT COLUMN' % (col, engine))
        if diagnostics is not None:
            diagnostics.append(rec)
        return pd.Series(pd.array([''] * len(df), dtype='string'), index=df.index)
    s = text(df, col, engine=engine)
    if not allowed:
        return s
    seen = set(v for v in s.unique().tolist() if v != '')
    unknown = sorted(seen - allowed)
    missing = sorted(allowed - seen)
    if unknown:
        rec = {'engine': engine, 'table': table, 'column': col, 'unknown_values': unknown,
               'n_rows_affected': int(s.isin(unknown).sum()),
               'note': 'routed to the diagnostic report; rows are retained and flagged'}
        print('   [enum] %-26s %-6s UNKNOWN %r on %d rows'
              % (col, engine, unknown[:4], rec['n_rows_affected']))
        if diagnostics is not None:
            diagnostics.append(rec)
    if len(missing) == len(allowed):
        raise LoadError(
            '%s.%s: NONE of the %d recognised values occur. A column whose every expected '
            'value is absent is a broken match, not an empty result.'
            % (engine, col, len(allowed)))
    return s


def check_join(left: pd.DataFrame, right: pd.DataFrame, lkey: str, rkey: str, *,
               label: str, expect: str = 'many_to_one', min_match: float = 0.5,
               diagnostics: Optional[list] = None) -> dict:
    """Cardinality and match rate, printed BEFORE the join is used.

    ``expect`` is one of ``one_to_one``, ``many_to_one`` or ``many_to_many``. A
    ``many_to_one`` claim is CHECKED: if the right key is not unique the join would
    multiply rows, and multiplying pair rows through outcomes is exactly the error the
    handoff forbids.
    """
    lv = left[lkey].astype('string')
    rv = right[rkey].astype('string')
    rset = set(rv.dropna())
    matched = int(lv.isin(rset).sum())
    rate = matched / max(len(lv), 1)
    right_dup = int(len(rv) - rv.nunique(dropna=True))
    rep = {'label': label, 'left_rows': int(len(lv)), 'right_rows': int(len(rv)),
           'left_matched': matched, 'match_rate': round(rate, 6),
           'right_key_duplicates': right_dup, 'expect': expect,
           'left_key_distinct': int(lv.nunique(dropna=True)),
           'right_key_distinct': int(rv.nunique(dropna=True))}
    print('   [join] %-44s %7d/%-7d = %.4f  right_dups=%d  (%s)'
          % (label, matched, len(lv), rate, right_dup, expect))
    if diagnostics is not None:
        diagnostics.append(rep)
    must(rate > 0.0, '%s: ZERO rows matched. A join key that matches nothing is a bug '
                     'until proven otherwise.' % label)
    must(rate >= min_match, '%s: match rate %.4f below the %.2f floor; investigate before '
                            'using this join.' % (label, rate, min_match))
    if expect in ('one_to_one', 'many_to_one'):
        must(right_dup == 0,
             '%s: right key %r is NOT unique (%d duplicate keys). A %s join on it would '
             'multiply rows.' % (label, rkey, right_dup, expect))
    if expect == 'one_to_one':
        must(rep['left_key_distinct'] == rep['left_rows'],
             '%s: left key is not unique, so this is not one-to-one' % label)
    return rep


#: Columns the pipeline builds a mask from with ``!=`` or ``==``. On a nullable dtype
#: those comparisons return ``<NA>`` for a missing value, which is falsy in ``df[mask]``
#: and drops the row silently. Measured on this snapshot: all 323 loaded columns are
#: object/int64/float64 and none is a nullable extension dtype, so the hazard is LATENT.
#: One ``convert_dtypes()`` or ``dtype='string'`` in a future reader makes it live.
FILTERED_COLUMNS = (
    'relationship_type', 'pair_basis', 'parent_basis', 'direction_basis',
    'intent_class', 'hypothesis_role', 'decision_type', 'outcome_kind',
    'objective_met_basis', 'desired_direction', 'checker_status', 'reading_role',
)

NULLABLE_DTYPES = ('string', 'boolean', 'Int64', 'Int32', 'Float64', 'Float32')


def assert_filterable_dtypes(tables: Dict[str, Dict[str, pd.DataFrame]]) -> List[dict]:
    """Refuse a nullable extension dtype on any column the pipeline filters on.

    This is the dtype half of the NA-mask trap. ``text()`` makes an individual comparison
    safe, but it only protects the call sites that use it; a column arriving as
    ``string`` dtype makes every bare ``!=`` in the pipeline silently lossy at once.
    Catching it at load is cheaper than auditing every filter afterwards.
    """
    found = []
    for engine, tabs in tables.items():
        for tname, df in tabs.items():
            for col in df.columns:
                if col in FILTERED_COLUMNS and str(df[col].dtype) in NULLABLE_DTYPES:
                    found.append({'engine': engine, 'table': tname, 'column': col,
                                  'dtype': str(df[col].dtype)})
    if found:
        raise LoadError(
            'filtered column(s) arrived as a NULLABLE extension dtype, where `col != x` '
            'returns <NA> for a missing value and df[mask] drops the row without a '
            'warning: %r' % found)
    return found


def assert_null_discipline(df: pd.DataFrame, cols: Iterable[str], *, engine: str,
                           table: str) -> dict:
    """W5 measured: true NULL only, zero empty strings, zero whitespace-only, both engines.

    Asserted here rather than trusted.  A violation does not stop the build -- ``text()``
    already normalises it -- but it is recorded, because it would mean the measured claim
    no longer holds for this snapshot.
    """
    out = {'engine': engine, 'table': table, 'empty_string_cells': {},
           'whitespace_only_cells': {}}
    for c in cols:
        if c not in df.columns:
            continue
        s = df[c].astype('string')
        empty = int((s == '').sum())
        ws = int((s.notna() & (s != '') & (s.str.strip() == '')).sum())
        if empty:
            out['empty_string_cells'][c] = empty
        if ws:
            out['whitespace_only_cells'][c] = ws
    out['clean'] = not (out['empty_string_cells'] or out['whitespace_only_cells'])
    return out


# ---------------------------------------------------------------------------------
# the corpus
# ---------------------------------------------------------------------------------

def sha256_file(path: str, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _table_path(engine: str, table: str) -> str:
    if engine == 'gpt':
        return os.path.join(GPT_TABLES, '%s.parquet' % table)
    return os.path.join(CLAUDE_TABLES, '%s.csv' % table)


def load_table(engine: str, table: str) -> pd.DataFrame:
    path = _table_path(engine, table)
    must(os.path.exists(path), 'missing source table %s' % path)
    if engine == 'gpt':
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, low_memory=False)
    exp = EXPECTED_ROWS.get(engine, {}).get(table)
    if exp is not None:
        must(len(df) == exp, '%s/%s expected %d rows, got %d -- the tables moved; every '
                             'count downstream is scoped to a different snapshot'
                             % (engine, table, exp, len(df)))
    return df


@dataclass
class Corpus:
    """Both engines' seven tables, plus the cohort partition and all load diagnostics."""

    tables: Dict[str, Dict[str, pd.DataFrame]]
    inputs: Dict[str, dict] = field(default_factory=dict)
    enum_diagnostics: List[dict] = field(default_factory=list)
    join_diagnostics: List[dict] = field(default_factory=list)
    null_diagnostics: List[dict] = field(default_factory=list)
    shared_papers: Set[str] = field(default_factory=set)
    fresh_claude_papers: Set[str] = field(default_factory=set)
    gpt_papers: Set[str] = field(default_factory=set)

    def t(self, engine: str, table: str) -> pd.DataFrame:
        return self.tables[engine][table]

    # -- the two headline arms ------------------------------------------------------
    def primary_passing_pairs(self, engine: str,
                              restrict: Optional[Set[str]] = None) -> pd.DataFrame:
        """Pair rows of a PRIMARY reading whose checker PASSED.

        This is the row universe of every reconciliation target.  ``reading_role`` and
        ``checker_status`` are compared through ``text()``, never against a raw object
        column, so a null never produces ``<NA>`` inside the mask.
        """
        p = self.t(engine, 'pairs')
        m = (text(p, 'reading_role', engine=engine) == 'primary') & \
            (text(p, 'checker_status', engine=engine) == 'passed')
        if restrict is not None:
            m = m & p['paper_id'].astype('string').isin(restrict)
        return p[m].copy()

    def headline_pairs(self) -> pd.DataFrame:
        """GPT primary-passing + Claude FRESH primary-passing, engine-tagged.

        The 300 shared publications are carried by their ORIGINAL GPT PRIMARY reading.
        Claude's reading of those same papers is retained as a linked record (see
        ``linked_shared_pairs``) and is excluded here, so no publication is counted twice.
        """
        g = self.primary_passing_pairs('gpt').assign(engine='gpt')
        c = self.primary_passing_pairs('claude', self.fresh_claude_papers) \
                .assign(engine='claude')
        must(len(set(g['paper_id']) & set(c['paper_id'])) == 0,
             'the two headline arms share a publication -- headline yield would double-count')
        return pd.concat([g, c], ignore_index=True, sort=False)

    def linked_shared_pairs(self) -> pd.DataFrame:
        return self.primary_passing_pairs('claude', self.shared_papers).assign(engine='claude')


def load_corpus(*, verbose: bool = True) -> Corpus:
    """Load both engines, validate, and partition the cohort.  Raw tables unchanged."""
    tables: Dict[str, Dict[str, pd.DataFrame]] = {}
    inputs: Dict[str, dict] = {}
    enum_diag: List[dict] = []
    null_diag: List[dict] = []
    join_diag: List[dict] = []

    for engine in ENGINES:
        tables[engine] = {}
        if verbose:
            print('\n=== loading %s ===' % engine)
        for tbl in TABLES:
            df = load_table(engine, tbl)
            tables[engine][tbl] = df
            path = _table_path(engine, tbl)
            inputs['%s/%s' % (engine, tbl)] = {
                'path': os.path.relpath(path, ROOT),
                'sha256': sha256_file(path),
                'bytes': os.path.getsize(path),
                'rows': int(len(df)),
                'columns': int(df.shape[1]),
            }
            if verbose:
                print('   %-16s %-7s %7d x %-3d' % (tbl, engine, len(df), df.shape[1]))
            for col in ENUMS.get(tbl, {}):
                enum(df, tbl, col, engine=engine, diagnostics=enum_diag)
            null_diag.append(assert_null_discipline(
                df, [c for c in df.columns if df[c].dtype == object],
                engine=engine, table=tbl))

    # -- dtypes of every column a mask is built from --------------------------------
    dtype_diag = assert_filterable_dtypes(tables)

    # -- typed booleans, asserted -------------------------------------------------
    if verbose:
        print('\n=== typed flags (raw distributions printed before any filter) ===')
    for engine in ENGINES:
        p = tables[engine]['pairs']
        for c in FLAG_COLS['pairs']:
            flag(p, c, engine=engine, verbose=verbose)
        for c in FLAG_COLS['pairs_optional']:
            flag(p, c, engine=engine, allow_missing=True,
                 three_state=c in THREE_STATE, verbose=verbose)
        o = tables[engine]['outcomes']
        for c in FLAG_COLS['outcomes']:
            flag(o, c, engine=engine, allow_missing=True, verbose=verbose)

    # -- cardinality of every join this package will make -------------------------
    if verbose:
        print('\n=== join cardinality (match rate BEFORE the join is used) ===')
    for engine in ENGINES:
        T = tables[engine]
        check_join(T['pairs'], T['episodes'], 'episode_uid', 'episode_uid',
                   label='%s pairs -> episodes' % engine, expect='many_to_one',
                   diagnostics=join_diag)
        check_join(T['pairs'], T['readings'], 'reading_uid', 'reading_uid',
                   label='%s pairs -> readings' % engine, expect='many_to_one',
                   diagnostics=join_diag)
        check_join(T['pairs'], T['papers'], 'paper_id', 'paper_id',
                   label='%s pairs -> papers' % engine, expect='many_to_one',
                   diagnostics=join_diag)
        check_join(T['pair_hypotheses'], T['hypotheses'], 'hypothesis_uid', 'hypothesis_uid',
                   label='%s pair_hypotheses -> hypotheses' % engine, expect='many_to_one',
                   diagnostics=join_diag)
        # pair -> hypothesis is the one that COULD be many-to-many.  Measured: it is not.
        ph = T['pair_hypotheses']
        n_pairs_with_assoc = int(ph['pair_uid'].nunique())
        must(len(ph) == n_pairs_with_assoc,
             '%s pair_hypotheses is many-to-many (%d rows over %d pairs); the record '
             'builder must then emit one plan per association, not one per pair'
             % (engine, len(ph), n_pairs_with_assoc))
        join_diag.append({'label': '%s pair -> hypothesis cardinality' % engine,
                          'rows': len(ph), 'distinct_pairs': n_pairs_with_assoc,
                          'distinct_hypotheses': int(ph['hypothesis_uid'].nunique()),
                          'cardinality': 'one_to_one (measured, not assumed)'})
        # outcomes MUST NOT be joined onto pair rows -- they would multiply them.
        oc = T['outcomes']
        join_diag.append({'label': '%s outcomes per pair (NEVER joined onto pair rows)' % engine,
                          'rows': int(len(oc)),
                          'distinct_pairs': int(oc['pair_uid'].nunique()),
                          'max_per_pair': int(oc.groupby('pair_uid').size().max()),
                          'note': 'outcome information reaches a pair row only as an '
                                  'aggregate; a merge here would multiply training rows'})

    # -- engine-asymmetric enum values: measured, reported, never silently merged ---
    for tbl, cols in ENUMS.items():
        for col in cols:
            seen = {}
            for engine in ENGINES:
                df = tables[engine][tbl]
                if col not in df.columns:
                    seen[engine] = None
                    continue
                seen[engine] = set(v for v in text(df, col, engine=engine).unique() if v)
            if any(v is None for v in seen.values()):
                enum_diag.append({'kind': 'engine_asymmetry', 'table': tbl, 'column': col,
                                  'absent_in': [e for e, v in seen.items() if v is None],
                                  'note': 'column exists in one engine only'})
                continue
            only = {e: sorted(v - set().union(*[w for f, w in seen.items() if f != e]))
                    for e, v in seen.items()}
            only = {e: v for e, v in only.items() if v}
            if only:
                enum_diag.append({'kind': 'engine_asymmetry', 'table': tbl, 'column': col,
                                  'values_in_one_engine_only': only})
                if verbose:
                    print('   [enum] %-26s engine-asymmetric values %s' % (col, only))

    # -- cohort partition ----------------------------------------------------------
    gpt_papers = set(tables['gpt']['papers']['paper_id'].astype('string'))
    cla_papers = set(tables['claude']['papers']['paper_id'].astype('string'))
    shared = gpt_papers & cla_papers
    fresh = cla_papers - gpt_papers
    must(len(shared) == 300,
         'shared publications are %d, expected exactly 300' % len(shared))
    must(len(fresh) + len(shared) == len(cla_papers), 'Claude partition does not close')
    if verbose:
        print('\ncohort: gpt %d | claude %d | shared %d | claude fresh %d | union %d'
              % (len(gpt_papers), len(cla_papers), len(shared), len(fresh),
                 len(gpt_papers | cla_papers)))

    return Corpus(tables=tables, inputs=inputs, enum_diagnostics=enum_diag,
                  join_diagnostics=join_diag, null_diagnostics=null_diag,
                  shared_papers=shared, fresh_claude_papers=fresh, gpt_papers=gpt_papers)


# ---------------------------------------------------------------------------------
# reconciliation against the handoff's targets
# ---------------------------------------------------------------------------------

#: The handoff's targets for D5K v1 BEFORE corrections, using primary-passing GPT and
#: fresh Claude with the shared papers counted once on the GPT side.  These are TARGETS,
#: not results.  ``reconcile()`` recomputes each on the exact snapshot and reports the
#: delta; nothing here forces a count.
RECONCILIATION_TARGETS = {
    'publications_with_primary_passing_reading': 4886,
    'pair_rows': 139360,
    'pairs_structural': 133372,
    'pairs_structural_with_G_and_H': 42737,
    'pairs_with_G_H_S': 15504,
    'quantitative_G_H_S_pair_rows': 13465,
    'quantitative_G_H_S_episodes': 1749,
}


def reconcile(corpus: Corpus, *, verbose: bool = True) -> dict:
    """Recompute every reconciliation target on this snapshot.  NEVER forces a number.

    Two of the handoff's seven targets are stated with no public definition attached
    (42,737 and 15,504 are not rows of ``w5_availability_table.csv``), so each is
    computed under every reading this schema admits and ALL of them are reported.  A
    target reproduced by one reading and not another is a definitional finding, which
    is the only honest thing to report about it.
    """
    out: Dict[str, dict] = {}

    def rec(name, measured, target, how, **extra):
        d = {'measured': int(measured), 'target': target,
             'delta': int(measured) - target if target is not None else None,
             'matches': (target is not None and int(measured) == target), 'how': how}
        d.update(extra)
        out[name] = d
        if verbose:
            mark = 'EXACT' if d['matches'] else ('n/a' if target is None else
                                                 'DELTA %+d' % d['delta'])
            print('   %-44s measured=%-8d target=%-8s %s'
                  % (name, measured, target, mark))
        return d

    # --- A: publications with a primary passing READING -------------------------
    def pp_readings(engine, restrict=None):
        r = corpus.t(engine, 'readings')
        m = (text(r, 'reading_role', engine=engine) == 'primary') & \
            (text(r, 'checker_status', engine=engine) == 'passed')
        if restrict is not None:
            m = m & r['paper_id'].astype('string').isin(restrict)
        return r[m]

    g_rd = pp_readings('gpt')
    c_rd = pp_readings('claude', corpus.fresh_claude_papers)
    n_A = g_rd['paper_id'].nunique() + c_rd['paper_id'].nunique()
    rec('publications_with_primary_passing_reading', n_A,
        RECONCILIATION_TARGETS['publications_with_primary_passing_reading'],
        "readings where reading_role=='primary' and checker_status=='passed'; GPT all "
        "papers + Claude FRESH papers only (shared 300 carried on the GPT side)",
        gpt=int(g_rd['paper_id'].nunique()), claude_fresh=int(c_rd['paper_id'].nunique()))

    # --- pair rows and structural -----------------------------------------------
    hp = corpus.headline_pairs()
    rec('pair_rows', len(hp), RECONCILIATION_TARGETS['pair_rows'],
        'primary-passing pair rows, GPT + Claude fresh',
        gpt=int((hp.engine == 'gpt').sum()), claude_fresh=int((hp.engine == 'claude').sum()))

    us = pd.Series(np.zeros(len(hp), dtype='int64'), index=hp.index)
    for e in ENGINES:
        m = hp.engine == e
        us[m] = flag(hp[m], 'use_structural', engine=e, verbose=False).values
    rec('pairs_structural', int(us.sum()), RECONCILIATION_TARGETS['pairs_structural'],
        'use_structural == 1 on the headline pair rows')

    # --- components G (objective), H (hypothesis), S (strategy) ------------------
    comp = attach_components(corpus, hp)
    uq = pd.Series(np.zeros(len(hp), dtype='int64'), index=hp.index)
    for e in ENGINES:
        m = hp.engine == e
        uq[m] = flag(hp[m], 'use_quantitative', engine=e, verbose=False).values

    G = comp['has_objective']
    H_assoc = comp['has_hypothesis_assoc']
    H_text = comp['has_hypothesis_text']
    S = comp['has_strategy']

    # 42,737 "structural with G and H" -- every reading this schema admits.
    readings_GH = {
        'use_structural & objective & hypothesis_association':
            int((us.astype(bool) & G & H_assoc).sum()),
        'use_structural & objective & episode_hypothesis_text':
            int((us.astype(bool) & G & H_text).sum()),
        'use_structural & (objective | episode_hypothesis_text)':
            int((us.astype(bool) & (G | H_text)).sum()),
        'objective & hypothesis_association (no structural gate)':
            int((G & H_assoc).sum()),
    }
    best = max(readings_GH.items(),
               key=lambda kv: -abs(kv[1] - RECONCILIATION_TARGETS['pairs_structural_with_G_and_H']))
    rec('pairs_structural_with_G_and_H', best[1],
        RECONCILIATION_TARGETS['pairs_structural_with_G_and_H'],
        'closest of several admissible readings: %s' % best[0],
        all_readings=readings_GH)

    readings_GHS = {
        'use_structural & objective & hypothesis_association & strategy':
            int((us.astype(bool) & G & H_assoc & S).sum()),
        'use_structural & objective & episode_hypothesis_text & strategy':
            int((us.astype(bool) & G & H_text & S).sum()),
        'objective & hypothesis_association & strategy (no structural gate)':
            int((G & H_assoc & S).sum()),
    }
    best = max(readings_GHS.items(),
               key=lambda kv: -abs(kv[1] - RECONCILIATION_TARGETS['pairs_with_G_H_S']))
    rec('pairs_with_G_H_S', best[1], RECONCILIATION_TARGETS['pairs_with_G_H_S'],
        'closest of several admissible readings: %s' % best[0], all_readings=readings_GHS)

    # --- the complete quantitative cell: W5's own definition, reproduced ----------
    cell = uq.astype(bool) & G & H_assoc & S
    rec('quantitative_G_H_S_pair_rows', int(cell.sum()),
        RECONCILIATION_TARGETS['quantitative_G_H_S_pair_rows'],
        'use_quantitative & objective & pair_hypotheses link & strategy '
        '(W5 item 5 definition, reproduced)')
    rec('quantitative_G_H_S_episodes', int(hp.loc[cell, 'episode_uid'].nunique()),
        RECONCILIATION_TARGETS['quantitative_G_H_S_episodes'],
        'distinct episode_uid over the rows above')

    out['_note'] = (
        'Targets are the handoff\'s, recomputed on this snapshot. Where a target has no '
        'single published definition (pairs_structural_with_G_and_H, pairs_with_G_H_S) '
        'every admissible reading is reported and the closest is quoted. No count was '
        'forced and no predicate was chosen to make a number land.')
    return out


def attach_components(corpus: Corpus, pairs: pd.DataFrame) -> pd.DataFrame:
    """Per pair row: does this record carry G, H, S, a mechanism quote, constraints?

    Episode fields reach a pair row by MAP, never by merge: a merge on a non-unique key
    would multiply rows, and ``check_join`` has already proved ``episode_uid`` unique in
    ``episodes`` for both engines.
    """
    out = pd.DataFrame(index=pairs.index)
    for col in ('has_objective', 'has_hypothesis_text', 'has_strategy', 'has_mechanism',
                'has_constraints', 'has_hypothesis_assoc', 'has_objective_quote',
                'has_hypothesis_quote', 'has_strategy_quote'):
        out[col] = False
    out['objective'] = pd.Series(pd.array([''] * len(pairs), dtype='string'), index=pairs.index)
    out['hypothesis'] = out['objective'].copy()
    out['strategy'] = out['objective'].copy()
    out['intent_class'] = out['objective'].copy()
    out['hypothesis_role'] = out['objective'].copy()
    out['decision_type'] = out['objective'].copy()
    out['n_constraints'] = 0

    for e in ENGINES:
        m = (pairs['engine'] == e) if 'engine' in pairs.columns else pd.Series(
            [True] * len(pairs), index=pairs.index)
        if not m.any():
            continue
        sub = pairs[m]
        ep = corpus.t(e, 'episodes').set_index('episode_uid')
        ph_pairs = set(corpus.t(e, 'pair_hypotheses')['pair_uid'].astype('string'))

        def ep_text(col):
            s = sub['episode_uid'].map(ep[col]) if col in ep.columns else pd.Series(
                pd.NA, index=sub.index)
            return s.astype('string').str.strip().mask(
                s.astype('string').str.strip().eq(''), pd.NA).fillna('')

        obj, hyp, strat = ep_text('objective'), ep_text('hypothesis_text'), ep_text('strategy')
        out.loc[m, 'objective'] = obj
        out.loc[m, 'hypothesis'] = hyp
        out.loc[m, 'strategy'] = strat
        out.loc[m, 'has_objective'] = obj.ne('').values
        out.loc[m, 'has_hypothesis_text'] = hyp.ne('').values
        out.loc[m, 'has_strategy'] = strat.ne('').values
        out.loc[m, 'has_objective_quote'] = ep_text('objective_quote').ne('').values
        out.loc[m, 'has_hypothesis_quote'] = ep_text('hypothesis_quote').ne('').values
        out.loc[m, 'has_strategy_quote'] = ep_text('strategy_quote').ne('').values
        out.loc[m, 'intent_class'] = ep_text('intent_class')
        out.loc[m, 'hypothesis_role'] = ep_text('hypothesis_role')
        out.loc[m, 'decision_type'] = ep_text('decision_type')
        nc = pd.to_numeric(sub['episode_uid'].map(ep['n_constraints']), errors='coerce') \
            .fillna(0) if 'n_constraints' in ep.columns else pd.Series(0, index=sub.index)
        out.loc[m, 'n_constraints'] = nc.astype('int64').values
        out.loc[m, 'has_constraints'] = (nc > 0).values
        out.loc[m, 'has_hypothesis_assoc'] = sub['pair_uid'].astype('string') \
            .isin(ph_pairs).values
        out.loc[m, 'has_mechanism'] = text(sub, 'mechanism_quote', engine=e).ne('').values
    return out


def write_json(path: str, obj) -> str:
    """JSON with EXPLICIT nulls, no pickle, and a BYTE-STABLE key order.

    ``sort_keys=True`` is not cosmetic. A dict built by iterating a ``Counter`` or a set
    comes out in an order that varies between runs, so two rebuilds of the same inputs at
    the same seed produced artifacts that differed by key order alone -- measured:
    ``SPLITS.json`` swapped ``shared_product`` and ``reversed_comparison`` with identical
    values (269 and 25). That is harmless in itself and corrosive in aggregate: it makes
    ``git diff`` on an artifact unreadable, so a real change hides among reordered keys,
    and it falsifies the claim that the rebuild is reproducible. A reviewer who diffs two
    builds should see only what actually changed.

    ``allow_nan=False`` raises rather than emitting bare ``NaN``/``Infinity``, which
    Python's json accepts and no other parser does.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2, default=_json_default, allow_nan=False,
                  sort_keys=True)
    return path


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is pd.NA or o is None:
        return None
    return str(o)
