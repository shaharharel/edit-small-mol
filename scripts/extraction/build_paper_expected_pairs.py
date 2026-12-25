#!/usr/bin/env python3
"""Per source paper, the analogue pairs we already know it contains: the answer key for extraction.

This is what makes the literature-mining POC measurable rather than anecdotal. For each paper we
independently know, from the PDB, which ligand pairs it deposited and what the structural change
was. So when an agent reads the paper and reports "compound 9a -> 10a, carboxamide to N-methyl
carboxamide, to exploit the gatekeeper", we can ask two separate questions:

  RECALL     did it find the pairs we know are in there?
  RATIONALE  did it attach a reason, and is the reason the author's or the agent's invention?

Recall is checkable because the key is independent of the paper text. Rationale is not checkable
this way at all -- it needs the verbatim quote the extractor is required to return -- which is
exactly why the extraction contract demands one.

MATCHING IS BY STRUCTURE, NOT BY NAME. A paper calls its compounds 9a, 10a, 23; the PDB calls the
same molecules J5N, RQT, 7KX. Nothing joins those labels, so the agent's extracted SMILES are
matched against the key by canonical SMILES and by Morgan-fingerprint similarity for near misses.
An agent that returns no SMILES can still be scored on rationale, but not on recall, and the report
says which.

Output: `data/source_papers/expected_pairs.json`
  {pmid: {journal, year, doi, title, n_rows, pdbs, pairs: [{pair, pdb, ligand_a, ligand_b,
                                                            smiles_a, smiles_b, target, delta_heavy}]}}
"""
import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SFT = os.path.join(ROOT, 'experiments', 'covalentformer', 'v6', 'sft_out_g3g4', 'sft_pocket.jsonl')
SURVEY = os.path.join(ROOT, 'data', 'source_papers', 'survey.json')
OUT = os.path.join(ROOT, 'data', 'source_papers', 'expected_pairs.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sft', default=SFT)
    ap.add_argument('--survey', default=SURVEY)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    canon = lambda s: (lambda m: Chem.MolToSmiles(m) if m else None)(Chem.MolFromSmiles(s or ''))
    heavy = lambda s: (lambda m: m.GetNumHeavyAtoms() if m else None)(Chem.MolFromSmiles(s or ''))

    surv = json.load(open(a.survey))
    pdb2pmid = {}
    for pmid, v in surv.items():
        for p in v.get('pdbs') or []:
            pdb2pmid[p] = pmid

    rows = [json.loads(l) for l in open(a.sft)]
    out = {}
    seen = collections.defaultdict(set)
    for r in rows:
        pmid = pdb2pmid.get(r['pdb'])
        if not pmid:
            continue
        # "6QLM HFH->J6B" -> ligand codes; the pair string is the only place they appear
        codes = r['pair'].split()[-1].split('->') if '->' in r['pair'] else ['', '']
        sa, sb = canon(r.get('input_smiles')), canon(r.get('analogue_smiles'))
        k = (r['pair'], sa, sb)
        if k in seen[pmid]:
            continue
        seen[pmid].add(k)
        v = surv[pmid]
        d = out.setdefault(pmid, {
            'journal': v.get('journal'), 'year': v.get('year'), 'doi': v.get('doi'),
            'title': v.get('title'), 'n_rows': v.get('n_rows'), 'pdbs': v.get('pdbs'),
            'is_oa': v.get('is_oa'), 'in_epmc': v.get('in_epmc'), 'pmcid': v.get('pmcid'),
            'pairs': []})
        ha, hb = heavy(sa), heavy(sb)
        d['pairs'].append({'pair': r['pair'], 'pdb': r['pdb'], 'target': r.get('target'),
                           'ligand_a': codes[0], 'ligand_b': codes[-1],
                           'smiles_a': sa, 'smiles_b': sb,
                           'delta_heavy': (hb - ha) if (ha is not None and hb is not None) else None})
    json.dump(out, open(a.out, 'w'), indent=1)
    npairs = sum(len(v['pairs']) for v in out.values())
    print('papers with an expected list: %d' % len(out))
    print('expected analogue pairs      : %d' % npairs)
    print('median pairs per paper       : %d' % sorted(len(v['pairs']) for v in out.values())[len(out) // 2])

    oa = {p: v for p, v in out.items() if v.get('is_oa') or v.get('in_epmc')}
    print('\nreachable now (OA or in EuropePMC): %d papers, %d pairs'
          % (len(oa), sum(len(v['pairs']) for v in oa.values())))
    print('\nrichest reachable papers:')
    for p, v in sorted(oa.items(), key=lambda kv: -len(kv[1]['pairs']))[:20]:
        print('  pmid %-9s %2d pairs  %-26s %-5s %s'
              % (p, len(v['pairs']), str(v['journal'])[:26], str(v['year']),
                 (v['title'] or '')[:46]))
    print('\nwrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
