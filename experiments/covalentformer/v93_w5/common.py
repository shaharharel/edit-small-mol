"""Shared loaders and the ONE numeric-coercion helper for Workstream 5.

Every aggregation in W5 goes through `flag()` and `must()`.  The project has hit the
string-boolean trap three times in three costumes ('0'/'1', 'True'/'False', '0.0'/'1.0');
`flag()` coerces numerically and refuses silently-empty results.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = '/Users/shaharharel/Documents/github/edit-small-mol'
GPT_TABLES = os.path.join(ROOT, 'data/v93_production_reference/tables')
CLAUDE_TABLES = os.path.join(ROOT, 'data/v93_claude2k_ingest/reference')
D5K = os.path.join(ROOT, 'data/v93_d5k')
OUT = os.path.join(D5K, 'w5')


def must(cond, msg):
    if not cond:
        raise AssertionError('W5 ASSERTION FAILED: %s' % msg)


def flag(df, col, *, required=True, allow_missing=False):
    """Return an int64 Series of 0/1 for a flag column, coerced NUMERICALLY.

    Prints value_counts of the RAW column the first time each (id, col) is seen, so a
    dtype surprise is visible before any filter runs.  Raises if the column holds values
    outside {0, 1, NA} -- a flag that is not a flag must fail loudly, not be truncated.
    """
    if col not in df.columns:
        if allow_missing:
            print('   [flag] %-34s ABSENT COLUMN (not null values)' % col)
            return pd.Series(np.zeros(len(df), dtype='int64'), index=df.index)
        raise AssertionError('column %r absent and allow_missing=False' % col)
    raw = df[col]
    num = pd.to_numeric(raw, errors='coerce')
    bad = raw[num.isna() & raw.notna() & (raw.astype('string').str.strip() != '')]
    must(len(bad) == 0, 'column %r has %d uncoercible non-empty values, e.g. %r'
         % (col, len(bad), bad.iloc[:3].tolist()))
    vals = set(num.dropna().unique().tolist())
    must(vals <= {0.0, 1.0}, 'column %r is not a 0/1 flag: values %r' % (col, sorted(vals)[:8]))
    out = num.fillna(0).astype('int64')
    print('   [flag] %-34s dtype=%-10s raw_counts=%s -> ones=%d'
          % (col, raw.dtype, dict(raw.value_counts(dropna=False).head(4)), int(out.sum())))
    return out


def load_gpt_pairs():
    p = pd.read_parquet(os.path.join(GPT_TABLES, 'pairs.parquet'))
    must(len(p) == 91073, 'GPT pairs expected 91,073 rows, got %d' % len(p))
    return p


def load_claude_pairs():
    p = pd.read_csv(os.path.join(CLAUDE_TABLES, 'pairs.csv'), low_memory=False)
    must(len(p) == 66395, 'Claude pairs expected 66,395 rows, got %d' % len(p))
    return p


def dump(name, obj):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2, default=str)
    print('\nwrote %s' % path)
    return path
