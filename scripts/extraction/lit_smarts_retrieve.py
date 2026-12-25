#!/usr/bin/env python
"""Do the mined SMARTS actually retrieve the transformation they describe?

This is the step the whole intent-first architecture rests on and the one test we had not
run. An intent is only worth anything if its `smarts_from`/`smarts_to` pull matched pairs
out of ChEMBL that really are that edit -- a wrong SMARTS is worse than a null one,
because it silently labels the wrong pairs with an author's reasoning.

Retrieval is DIRECTIONAL, which is the part that is easy to get wrong:

    mol_a matches smarts_from and NOT smarts_to
    mol_b matches smarts_to   and NOT smarts_from

Without the two negative clauses a pattern like 'aryl nitrile' -> 'aryl carboxamide'
retrieves pairs in both directions and pairs where both molecules carry both groups, and
the delta then has no defined sign.

The same machinery answers the extractor-agreement question objectively. Two extractors
word a transformation differently ('phenyl at C-7 of the pyrazolo[3,4-d]pyrimidin-4-one'
vs 'phenyl at C-7 of the pyrazolopyrimidine') and write different SMARTS strings for it,
so neither text nor string comparison can tell agreement from paraphrase. The set of
pairs a SMARTS retrieves can: same pairs, same edit. Pass --compare for that.

Usage:
  python scripts/extraction/lit_smarts_retrieve.py \
      --intents data/lit_extract/intents --packets data/lit_extract/round4
  python scripts/extraction/lit_smarts_retrieve.py ... --compare data/lit_extract/intents_dup
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).parent))
from lit_residue_align import paper_target  # noqa: E402

RDLogger.DisableLog('rdApp.*')
PAIRS = 'data/overlapping_assays/extracted/shared_pairs_deduped.csv'


def load_pairs(path, targets):
    keep = ['mol_a_id', 'mol_b_id', 'target_chembl_id', 'delta', 'mol_a', 'mol_b',
            'is_within_assay']
    out = []
    for ch in pd.read_csv(path, usecols=keep, chunksize=500_000):
        out.append(ch[ch.target_chembl_id.isin(targets)])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=keep)


def match_cache(smiles_list):
    """SMILES -> Mol once; the same molecules recur across thousands of pairs."""
    cache = {}
    for s in smiles_list:
        if s not in cache:
            cache[s] = Chem.MolFromSmiles(s)
    return cache


def retrieve(df, mols, sf, st):
    """Pairs where a has `from` and not `to`, and b has `to` and not `from`."""
    pf, pt = Chem.MolFromSmarts(sf), Chem.MolFromSmarts(st)
    if pf is None or pt is None:
        return None
    hits = []
    for r in df.itertuples(index=False):
        ma, mb = mols.get(r.mol_a), mols.get(r.mol_b)
        if ma is None or mb is None:
            continue
        if (ma.HasSubstructMatch(pf) and not ma.HasSubstructMatch(pt)
                and mb.HasSubstructMatch(pt) and not mb.HasSubstructMatch(pf)):
            hits.append((r.mol_a_id, r.mol_b_id, r.delta, bool(r.is_within_assay)))
    return hits


def intents_with_smarts(path):
    d = json.loads(Path(path).read_text())
    out = []
    for it in d.get('intents', []):
        tr = it.get('transformation') or {}
        if tr.get('smarts_from') and tr.get('smarts_to'):
            out.append((it.get('intent_id'), tr['smarts_from'], tr['smarts_to'],
                        (it.get('purpose') or '')[:70]))
    return d.get('paper', {}), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intents', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--pairs', default=PAIRS)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--compare', help='a second intents dir; report retrieved-set overlap')
    ap.add_argument('--json-out')
    a = ap.parse_args()

    cx = sqlite3.connect(a.chembl_db)
    files = sorted(Path(a.intents).glob('*.json'))

    # resolve every paper's target first, so the 486 MB pair file is read once
    tgt_of = {}
    for f in files:
        paper, _ = intents_with_smarts(f)
        pk = Path(a.packets) / f"doc_{paper.get('doc_id')}.json"
        if not pk.exists():
            pk = Path(a.packets) / f'{f.stem}.json'
        if pk.exists():
            packet = json.loads(pk.read_text())
            tgt_of[f.name] = paper_target(cx, [p['assay_id'] for p in packet.get('pairs', [])])
    print(f'targets: {sorted(set(filter(None, tgt_of.values())))}')
    df = load_pairs(a.pairs, set(filter(None, tgt_of.values())))
    print(f'pair pool: {len(df):,} pairs on {df.target_chembl_id.nunique()} targets\n')

    results, rows = {}, []
    for f in files:
        tgt = tgt_of.get(f.name)
        sub = df[df.target_chembl_id == tgt] if tgt else df.iloc[:0]
        paper, its = intents_with_smarts(f)
        if not its:
            continue
        mols = match_cache(list(sub.mol_a) + list(sub.mol_b))
        print(f"== {f.name}  target {tgt}  pool {len(sub):,}  intents-with-SMARTS {len(its)}")
        for iid, sf, st, purpose in its:
            hits = retrieve(sub, mols, sf, st)
            if hits is None:
                print(f'   {iid:5} SMARTS FAILED TO PARSE')
                continue
            med = (sorted(abs(h[2]) for h in hits)[len(hits) // 2]) if hits else None
            win = sum(1 for h in hits if h[3])
            print(f'   {iid:5} {len(hits):5d} pairs  within {win:4d}  '
                  f"median|d| {med if med is None else round(med, 2)}  {purpose}")
            results[(f.name, iid)] = {(h[0], h[1]) for h in hits}
            rows.append(dict(file=f.name, intent=iid, target=tgt, n=len(hits),
                             within=win, median_abs_delta=med, purpose=purpose))
        print()

    tot = sum(r['n'] for r in rows)
    nz = sum(1 for r in rows if r['n'])
    print(f'{len(rows)} directional SMARTS pairs tested -> {tot:,} retrieved pairs; '
          f'{nz}/{len(rows)} retrieved at least one')

    if a.compare:
        print('\n-- extractor agreement by retrieved-pair set --')
        for f in files:
            g = Path(a.compare) / f.name
            if not g.exists():
                continue
            tgt = tgt_of.get(f.name)
            sub = df[df.target_chembl_id == tgt] if tgt else df.iloc[:0]
            mols = match_cache(list(sub.mol_a) + list(sub.mol_b))
            _, bits = intents_with_smarts(g)
            bsets = {}
            for iid, sf, st, _p in bits:
                h = retrieve(sub, mols, sf, st)
                if h:
                    bsets[iid] = {(x[0], x[1]) for x in h}
            asets = {k[1]: v for k, v in results.items() if k[0] == f.name and v}
            print(f'{f.name}: A has {len(asets)} retrieving intents, B has {len(bsets)}')
            for ka, va in asets.items():
                best, bj = None, 0.0
                for kb, vb in bsets.items():
                    j = len(va & vb) / len(va | vb)
                    if j > bj:
                        best, bj = kb, j
                verdict = ('IDENTICAL' if bj == 1.0 else 'SAME EDIT' if bj >= 0.5
                           else 'OVERLAP' if bj > 0 else 'NO COUNTERPART')
                print(f'   A:{ka:5} n={len(va):5d}  best B:{str(best):5} '
                      f'jaccard {bj:.2f}  {verdict}')

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rows, indent=1))
        print(f'\nwrote {a.json_out}')


if __name__ == '__main__':
    main()
