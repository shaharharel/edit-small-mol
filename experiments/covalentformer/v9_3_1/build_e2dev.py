"""Build E2Dev: a larger goal-conditioned development evaluation panel.

E1Dev (46 queries) stays UNCHANGED for continuity. E2Dev is built from VALIDATION
publications only; the final held-out test split is never read.

Three things this builder refuses to do, each recorded rather than worked around:

  1. It does NOT expose reference reasoning in the inputs. `E2Dev_inputs.json` carries
     parent_smiles and objective and nothing else. Hypothesis and strategy live only in
     the scoring-side file, for the reasoning-design alignment metric.

  2. It does NOT manufacture a series level. No table in the D5K export carries a series
     or congeneric field (checked: pairs, episodes, papers, hypotheses). Series recovery
     is reported UNOBTAINABLE, never as zero -- the absent-vs-zero distinction, in a
     metric rather than a field.

  3. It does NOT relax eligibility to reach a query target. The waterfall is published
     with the panel and the ceiling is reported as measured.

Two traps this builder exists downstream of, both hit while writing it:

  * The pair flags are STRING "1"/"0", not booleans. `df[c] == True` returns a clean
    zero -- 13,335 rows became 0 at `structures_resolved` with no error. Every flag test
    here compares to the string, and `assert_nonzero` fails loudly if a stage empties.

  * `notna()` passes the empty string AND the literal "None". Presence is tested with
    `_present`, which requires len > 0 and != "None". `strategy` is the binding field by
    a wide margin (10,202 pairs -> 1,379), so a notna() test here would inflate the panel
    severalfold.
"""
from __future__ import annotations
import argparse, hashlib, json, os
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

COHORTS = ('CF-v93-Claude-2K', 'CF-v93-GPT-3K')
ENGINE = {'CF-v93-Claude-2K': 'claude', 'CF-v93-GPT-3K': 'gpt'}
PARTITION = 'validation'

# Stated with every table that quotes a similarity or a scaffold, after the 0.914 episode.
FP_POLICY = 'Morgan radius 2, 2048 bits, chirality ON (matches scoring/metrics._fp)'
SCAFFOLD_POLICY = 'Bemis-Murcko via MolToSmiles, stereochemistry PRESERVED'
POLICY_NOTE = ('These two policies deliberately disagree on stereo: MolToSmiles preserves it '
               'while the fingerprint is explicit about it. That mismatch is the 102-vs-97 '
               'scaffold discrepancy and is recorded, not reconciled.')
SERIES_UNAVAILABLE = {
    'status': 'UNOBTAINABLE',
    'reason': 'no series or congeneric field exists in any D5K table',
    'tables_checked': ['pairs', 'episodes', 'papers', 'hypotheses'],
    'note': 'Report as unobtainable. A manufactured series level would be an invented measurement.',
}


def _present(s: pd.Series) -> pd.Series:
    """Sentinel-aware presence: notna() passes '' and the literal 'None'."""
    t = s.astype(str).str.strip()
    return s.notna() & (t.str.len() > 0) & (t != 'None')


def _canon(smi):
    m = Chem.MolFromSmiles(str(smi))
    return Chem.MolToSmiles(m) if m else None


def _qid(parent_canonical: str, objective: str) -> str:
    h = hashlib.sha256(('%s|%s' % (parent_canonical, objective)).encode()).hexdigest()
    return 'e2_' + h[:16]


def load(inputs_dir: str) -> pd.DataFrame:
    frames = []
    for coh in COHORTS:
        d = os.path.join(inputs_dir, 'd5k', 'tables', coh)
        pr = pd.read_parquet(os.path.join(d, 'pairs.parquet'))
        ep = pd.read_parquet(os.path.join(d, 'episodes.parquet'))[
            ['episode_uid', 'objective', 'hypothesis_text', 'strategy']]
        m = pr.merge(ep, on='episode_uid', how='left')
        m['cohort'] = coh
        m['engine'] = ENGINE[coh]
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def build(inputs_dir: str, out_dir: str, require_reasoning: bool = True) -> dict:
    sa = json.load(open(os.path.join(inputs_dir, 'E1', 'panel', 'SPLIT_ASSIGNMENT.json')))
    assignment = sa['assignment']
    keep = {k for k, v in assignment.items() if v == PARTITION}
    if not keep:
        raise SystemExit('no %s publications in SPLIT_ASSIGNMENT -- refusing' % PARTITION)

    A = load(inputs_dir)
    waterfall = []

    def stage(label, df):
        waterfall.append({'stage': label, 'pairs': int(len(df)),
                          'papers': int(df['paper_id'].nunique()),
                          'episodes': int(df['episode_uid'].nunique())})
        if len(df) == 0:
            raise SystemExit(
                'stage %r emptied the panel. A clean zero here is the documented trap '
                '(the flags are STRING "1"/"0"); refusing rather than publishing 0 rows.' % label)
        return df

    A = stage('all pairs, both cohorts', A)
    A = stage('paper assigned to VALIDATION', A[A['paper_id'].isin(keep)])
    A = stage('parent_smiles present', A[_present(A['parent_smiles'])])
    A = stage('product_smiles present', A[_present(A['product_smiles'])])
    A = stage('structures_resolved == "1"', A[A['structures_resolved'] == '1'])
    A = stage('null_edit == "0"', A[A['null_edit'] == '0'])
    A = stage('use_structural == "1" (proxy filter)', A[A['use_structural'] == '1'])
    A = stage('duplicate_status == "first"', A[A['duplicate_status'] == 'first'])
    A = stage('objective present', A[_present(A['objective'])])

    A = A.copy()
    A['parent_canonical'] = [_canon(x) for x in A['parent_smiles']]
    A['product_canonical'] = [_canon(x) for x in A['product_smiles']]
    A = stage('both RDKit-parseable', A[A['parent_canonical'].notna() & A['product_canonical'].notna()])
    A = stage('canonical parent != product', A[A['parent_canonical'] != A['product_canonical']])
    if require_reasoning:
        A = stage('hypothesis AND strategy present',
                  A[_present(A['hypothesis_text']) & _present(A['strategy'])])

    A['query_id'] = [_qid(p, o) for p, o in zip(A['parent_canonical'], A['objective'])]

    inputs, scoring = [], {}
    for qid, g in A.groupby('query_id', sort=True):
        r0 = g.iloc[0]
        # INPUTS: parent and objective only. No reasoning, no references.
        inputs.append({'inputs': {'parent_smiles': r0['parent_canonical'],
                                  'objective': r0['objective']},
                       'join_keys': {'query_id': qid}})
        refs = sorted({x for x in g['product_canonical'] if x})
        scoring[qid] = {
            'direct': refs,
            'n_references': len(refs),
            'paper_id': r0['paper_id'],
            'engine': r0['engine'],
            'parent_smiles': r0['parent_canonical'],
            'objective': r0['objective'],
            'pair_uids': sorted(g['pair_uid'].astype(str).tolist()),
            'episode_uids': sorted({str(x) for x in g['episode_uid']}),
            # scoring-side only: the reasoning-design alignment metric needs these,
            # and they must never be rendered into a prompt.
            'reasoning': {'hypothesis': r0.get('hypothesis_text'), 'strategy': r0.get('strategy')},
        }

    os.makedirs(out_dir, exist_ok=True)
    meta = {
        'panel': 'E2Dev',
        'partition': PARTITION,
        'held_out_test': 'SEALED -- not read by this builder',
        'e1dev': 'unchanged; E2Dev is additive',
        'require_reasoning': require_reasoning,
        'n_queries': len(inputs),
        'n_references': int(sum(v['n_references'] for v in scoring.values())),
        'n_publications': int(A['paper_id'].nunique()),
        'n_episodes': int(A['episode_uid'].nunique()),
        'validation_publications_available': len(keep),
        'fingerprint_policy': FP_POLICY,
        'scaffold_policy': SCAFFOLD_POLICY,
        'policy_note': POLICY_NOTE,
        'series_level': SERIES_UNAVAILABLE,
        'waterfall': waterfall,
        'generation_constraint': 'parent_smiles and objective only; reference reasoning is NOT exposed',
    }
    json.dump(inputs, open(os.path.join(out_dir, 'E2Dev_inputs.json'), 'w'), indent=1)
    json.dump(scoring, open(os.path.join(out_dir, 'E2Dev_scoring_only.json'), 'w'), indent=1)
    json.dump(meta, open(os.path.join(out_dir, 'E2Dev_WATERFALL.json'), 'w'), indent=1)

    # Non-leakage control, asserted rather than asserted-in-prose.
    #
    # This is a STRUCTURAL check on the key set, not a substring scan of the serialized
    # JSON. The first version scanned for the words 'hypothesis', 'strategy', 'direct'
    # and 'product' and failed immediately -- on the word "direct" inside an objective's
    # own prose. A substring guard over free text cannot distinguish a leaked FIELD from
    # a vocabulary word an author happened to use, and the objectives are English
    # sentences about chemistry. Checking the keys answers the question actually asked.
    allowed_top = {'inputs', 'join_keys'}
    allowed_inputs = {'parent_smiles', 'objective'}
    allowed_keys = {'query_id'}
    for rec in inputs:
        assert set(rec) == allowed_top, 'input record keys %s' % sorted(rec)
        assert set(rec['inputs']) == allowed_inputs, 'inputs keys %s' % sorted(rec['inputs'])
        assert set(rec['join_keys']) == allowed_keys, 'join_keys %s' % sorted(rec['join_keys'])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--no-require-reasoning', action='store_true')
    a = ap.parse_args()
    m = build(a.inputs_dir, a.out_dir, require_reasoning=not a.no_require_reasoning)
    print('=== E2Dev built ===')
    for s in m['waterfall']:
        print('   %-44s pairs %6d  papers %4d  episodes %5d'
              % (s['stage'], s['pairs'], s['papers'], s['episodes']))
    print()
    print('   queries %d | references %d | publications %d | episodes %d'
          % (m['n_queries'], m['n_references'], m['n_publications'], m['n_episodes']))
    print('   series level: %s (%s)' % (m['series_level']['status'], m['series_level']['reason']))
    print('   inputs carry parent+objective only -- non-leakage asserted')


if __name__ == '__main__':
    main()
