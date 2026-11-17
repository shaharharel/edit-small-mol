#!/usr/bin/env python3
"""Pick 10 literature-extracted triplets for the report, and QA every one of them.

WHY EACH EXAMPLE CARRIES ITS OWN QA. The covalent-programme table above it shows rows labelled by
three reviewers and a chair; these rows were labelled by nobody. The molecules come from ChEMBL's
own curation of the paper's compound labels and the rationale is quoted from the paper's text, so
the failure modes are different and they are specific:

  * the two labels can resolve to molecules that are not an SAR pair at all (Tanimoto check),
  * the rationale can be about a different change than the one the pair embodies (grounding, and
    the heavy-atom delta against what the rationale says it is doing),
  * the potency delta can run the opposite way to the rationale's stated aim,
  * the rationale can be a RESULT restated rather than an instruction, which is the exact defect
    v4 of the brief was written to remove.

So every row shows its checks, including the ones it fails. A table of ten hand-picked rows with
no QA column is how the earlier generation sample ended up showing an arm "doing it right" on a
row where it was quietly wrong.

SELECTION IS STATED, NOT EDITORIAL: of the triplets that have a same-assay potency delta, one per
paper, ordered by |delta| so the chemistry is visible, then the first 10 by that order with the
Tanimoto gate applied. Nothing is dropped for failing a QA check -- a failing row is worth seeing.

Usage:
  python build_lit_samples.py --pairs <resolved csv> --subs <submissions dir> \
      --packets <packet dir> --out lit_samples.json
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Draw, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog('rdApp.*')

STOP = set('the a an of to in on at and or for with that this it its was were is are be been '
           'from by as which has have had not no than then so such these those'.split())
RES = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|'
                 r'TYR|VAL)[-\s]?(\d+)', re.I)
# an instruction starts by telling you what to do to the molecule
IMPERATIVE = re.compile(r'^\s*(replace|remove|delete|install|add|introduce|swap|extend|truncate|'
                        r'convert|move|shift|cap|methylate|fluorinate|invert|close|open|contract|'
                        r'expand|substitute|exchange|reduce|oxidi[sz]e|link|merge|cyclise|'
                        r'cyclize|shorten|lengthen|block|retain|keep|vary|place|attach)\b', re.I)


def toks(s):
    return {w for w in re.findall(r'[a-z][a-z0-9-]{2,}', (s or '').lower()) if w not in STOP}


def svg(mol, highlight=()):
    d = rdMolDraw2D.MolDraw2DSVG(250, 190)
    d.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=list(highlight),
                                       highlightAtomColors={i: (1.0, 0.62, 0.21)
                                                            for i in highlight})
    d.FinishDrawing()
    return d.GetDrawingText()


def changed_atoms(a, b):
    """Atoms of each molecule outside their MCS -- i.e. what the edit touched."""
    try:
        r = rdFMCS.FindMCS([a, b], timeout=8, completeRingsOnly=False,
                           ringMatchesRingOnly=True)
        if not r or not r.smartsString:
            return (), ()
        patt = Chem.MolFromSmarts(r.smartsString)
        ma = set(a.GetSubstructMatch(patt))
        mb = set(b.GetSubstructMatch(patt))
        return (tuple(i for i in range(a.GetNumAtoms()) if i not in ma),
                tuple(i for i in range(b.GetNumAtoms()) if i not in mb))
    except Exception:
        return (), ()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--subs', required=True)
    ap.add_argument('--packets', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--min-tc', type=float, default=0.4)
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(open(os.path.expanduser(a.pairs)))
            if (r.get('delta') or '').strip()]
    print('%d triplets with a same-assay delta' % len(rows))

    # episodes, by the provenance id the resolver stamps on each pair
    eps = {}
    for f in Path(os.path.expanduser(a.subs)).glob('*.json'):
        d = json.loads(f.read_text())
        for i, e in enumerate(d.get('episodes') or []):
            eps['%s#%d' % (f.stem, i)] = e
    packs = {}
    for f in Path(os.path.expanduser(a.packets)).glob('doc_*.json'):
        d = json.loads(f.read_text())
        packs[str(d.get('doc_id'))] = d

    # STRATIFY BY |delta|, don't rank by it. Ranking by |delta| returned ten rows of 4-6 log
    # units, every one of them a potency LOSS -- the extreme tail of a distribution whose median
    # is -0.109 and which is 43.4% gains. Those rows are the least representative in the set and
    # are also where a mis-resolved label is most likely to be hiding. Three strata instead:
    # a big move, an ordinary move, and a near-null, with the higher-Tanimoto pair preferred
    # inside each so the edit is legible.
    def stratum(r):
        d = abs(float(r['delta']))
        return 0 if d > 2 else (1 if d >= 0.3 else 2)

    want = {0: 3, 1: 4, 2: 3}
    rows.sort(key=lambda r: (stratum(r), -float(r.get('_tc') or 0)))
    buckets = {0: [], 1: [], 2: []}
    for r in rows:
        buckets[stratum(r)].append(r)
    ordered = []
    for k in (0, 1, 2):
        ordered += buckets[k]
    out, seen_doc, taken = [], set(), {0: 0, 1: 0, 2: 0}
    for r in ordered:
        if len(out) >= a.n:
            break
        k = stratum(r)
        if taken[k] >= want[k] or r['doc_id'] in seen_doc:
            continue
        ep = eps.get(r['intent_id'])
        if not ep or not ep.get('design_rationale'):
            continue
        ma, mb = Chem.MolFromSmiles(r['mol_a']), Chem.MolFromSmiles(r['mol_b'])
        if ma is None or mb is None:
            continue
        fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, 2048)
        fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, 2048)
        tc = DataStructs.TanimotoSimilarity(fa, fb)
        if tc < a.min_tc:
            continue
        seen_doc.add(r['doc_id'])
        taken[k] += 1
        ha, hb = changed_atoms(ma, mb)
        pk = packs.get(r['doc_id'], {})
        paper_text = (pk.get('body_text') or '') + ' ' + (pk.get('caption_text') or '')
        quote = ep.get('evidence_quote') or ''
        rat = ep.get('design_rationale') or ''
        named_res = {m.group(1).upper() + m.group(2) for m in RES.finditer(rat)}
        res_in_paper = {x for x in named_res
                        if re.search(x[:3] + r'[-\s]?' + x[3:], paper_text, re.I)}
        qa = {
            'both_parse': True,
            'tanimoto': round(tc, 3),
            'heavy_atom_delta': mb.GetNumHeavyAtoms() - ma.GetNumHeavyAtoms(),
            'quote_in_paper': bool(quote) and ' '.join(quote.split()[:8]).lower() in
                              ' '.join(paper_text.split()).lower(),
            'rationale_grounded_in_quote': (round(len(toks(rat) & toks(quote)) /
                                                  max(len(toks(rat)), 1), 2) if quote else None),
            'labels_in_quote': bool(r['label_a'] and r['label_a'] in quote) and
                               bool(r['label_b'] and r['label_b'] in quote),
            'reads_as_instruction': bool(IMPERATIVE.match(rat)),
            'residues_named': sorted(named_res),
            'residues_found_in_paper': sorted(res_in_paper),
            'delta_log': float(r['delta']),
            'after_is_more_potent': float(r['delta']) > 0,
        }
        out.append({
            'doc_id': r['doc_id'], 'title': pk.get('title') or '', 'journal': pk.get('journal'),
            'year': pk.get('year'), 'doi': pk.get('doi'), 'pubmed_id': pk.get('pubmed_id'),
            'target_chembl_id': r['target_chembl_id'],
            'label_a': r['label_a'], 'label_b': r['label_b'],
            'mol_a_id': r['mol_a_id'], 'mol_b_id': r['mol_b_id'],
            'hit_smiles': r['mol_a'], 'analogue_smiles': r['mol_b'],
            'hit_svg': svg(ma, ha), 'ana_svg': svg(mb, hb),
            'assay_id': r['assay_id'], 'std_type': r['std_type'],
            'value_a': r['value_a'], 'value_b': r['value_b'],
            'design_rationale': rat,
            'reason_verbatim': ep.get('reason_verbatim') or '',
            'evidence_quote': ' '.join(quote.split())[:700],
            'evidence_section': ep.get('evidence_section'),
            'intent_class': ep.get('intent_class'), 'basis': ep.get('basis'),
            'change_from': ep.get('change_from'), 'change_to': ep.get('change_to'),
            'outcome': ep.get('outcome'),
            'target_named': ep.get('target_named'),
            'residues_verbatim': ep.get('residues_verbatim'),
            'qa': qa,
        })
    json.dump(out, open(os.path.expanduser(a.out), 'w'), indent=1)
    print('wrote %s: %d examples from %d papers' % (a.out, len(out), len(seen_doc)))
    for x in out:
        q = x['qa']
        print('  doc %-7s Tc %.2f  dHA %+3d  delta %+6.2f  quote_in_paper %-5s '
              'grounded %-5s instruction %-5s res %d/%d'
              % (x['doc_id'], q['tanimoto'], q['heavy_atom_delta'], q['delta_log'],
                 q['quote_in_paper'], q['rationale_grounded_in_quote'],
                 q['reads_as_instruction'], len(q['residues_found_in_paper']),
                 len(q['residues_named'])))


if __name__ == '__main__':
    main()
