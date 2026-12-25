#!/usr/bin/env python
"""Flag SMARTS patterns too general to carry an author's reasoning.

A pattern that matches a quarter of all drug-like molecules is not identifying the group the
author discussed; it is identifying "has a benzene ring". Retrieval built on it attaches a
specific rationale -- "the 4-cyano was introduced to pick up the Asp295 hydrogen bond" -- to
arbitrary pairs, and nothing downstream can tell that it did, because the pair is real, the
delta is real, and the SMARTS matched.

Measured across one group of 4 papers: the median pattern hits 0.10% of random molecules,
which is the behaviour we want, but 4 of 159 hit more than 25%. Those 4 are worth more
scrutiny than the other 155 combined.

The hit rate is measured against molecules sampled from ChEMBL, not synthesised examples, so
"too general" means too general for the chemical space these papers live in.

Thresholds are reported, not enforced: a genuinely common group may be the subject of a
genuine intent (a coumarin pattern SHOULD match warfarin), so the output names the pattern
and its rate and leaves the judgement to a reader.

Usage:
  python scripts/extraction/lit_smarts_specificity.py --intents data/lit_extract/intents_100
  python scripts/extraction/lit_smarts_specificity.py --intents ... --n-mols 5000 --warn 0.15
"""
import argparse
import json
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')


def sample_molecules(db, n, seed=0):
    """n random drug-like structures from ChEMBL, as Mol objects."""
    cx = sqlite3.connect(db)
    rows = cx.execute(
        "SELECT cs.canonical_smiles FROM compound_structures cs "
        "JOIN compound_properties cp ON cp.molregno = cs.molregno "
        "WHERE cs.canonical_smiles IS NOT NULL AND cp.mw_freebase BETWEEN 150 AND 700"
    ).fetchmany(n * 4)
    rnd = random.Random(seed)
    rnd.shuffle(rows)
    out = []
    for (smi,) in rows:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            out.append(m)
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intents', required=True)
    ap.add_argument('--chembl-db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--n-mols', type=int, default=3000)
    ap.add_argument('--warn', type=float, default=0.25,
                    help='report any pattern matching more than this fraction')
    ap.add_argument('--json-out')
    a = ap.parse_args()

    # one entry per distinct pattern, remembering everywhere it is used
    where = defaultdict(list)
    for f in sorted(Path(a.intents).glob('doc_*.json')):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        for r in (d.get('records') or d.get('intents') or []):
            tr = r.get('transformation') or {}
            for side in ('smarts_from', 'smarts_to'):
                s = tr.get(side)
                if s:
                    where[s].append((f.stem, r.get('record_id') or r.get('intent_id'), side))
    if not where:
        raise SystemExit(f'no SMARTS found in {a.intents}')

    mols = sample_molecules(a.chembl_db, a.n_mols)
    print(f'{len(where)} distinct patterns, {sum(len(v) for v in where.values())} uses, '
          f'against {len(mols)} random ChEMBL molecules\n')

    rates = []
    unparsed = []
    for s, uses in where.items():
        p = Chem.MolFromSmarts(s)
        if p is None:
            unparsed.append((s, uses))
            continue
        hit = sum(1 for m in mols if m.HasSubstructMatch(p))
        rates.append((hit / len(mols), s, uses))
    rates.sort(reverse=True)

    import statistics as st
    med = st.median([r[0] for r in rates]) if rates else 0
    print(f'median hit rate {med:.2%}')
    bad = [r for r in rates if r[0] > a.warn]
    zero = [r for r in rates if r[0] == 0]
    print(f'patterns over {a.warn:.0%}: {len(bad)} · patterns matching nothing: {len(zero)}\n')

    if bad:
        print(f"TOO GENERAL (>{a.warn:.0%}) -- these attach a specific rationale to arbitrary pairs")
        print(f"{'rate':>7}  {'pattern':44} used in")
        for rate, s, uses in bad:
            u = ', '.join(f'{d}:{i}' for d, i, _ in uses[:3])
            print(f'{rate:7.1%}  {s[:44]:44} {u}')
        print()
    if zero:
        print('MATCHES NOTHING -- usually RDKit aromatising a Kekule-drawn ring, which fails')
        print('silently and reads as "this edit retrieved no pairs":')
        for rate, s, uses in zero[:10]:
            u = ', '.join(f'{d}:{i}' for d, i, _ in uses[:2])
            print(f'         {s[:44]:44} {u}')
        print()
    if unparsed:
        print(f'UNPARSEABLE: {len(unparsed)}')
        for s, uses in unparsed[:5]:
            print(f'         {s[:60]}  {uses[0][0]}:{uses[0][1]}')

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(
            [{'rate': r, 'smarts': s, 'uses': [list(u) for u in us]} for r, s, us in rates],
            indent=1))
        print(f'wrote {a.json_out}')


if __name__ == '__main__':
    main()
