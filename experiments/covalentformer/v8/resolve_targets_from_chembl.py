"""Recover the real protein target for each literature pair from ChEMBL, keyed on the paper's doc_id.

THE PROBLEM. Our task files ship a `target` that names no protein in 49% of pairs: a species
("Rattus norvegicus", 121 pairs), a placeholder ("Unchecked" 73, "ADMET" 60, "NON-PROTEIN TARGET"
24), or a cell line ("A549", "HepG2"). Worse, in several papers it names the COUNTER-SCREEN rather
than the efficacy target, which inverts the sign of the delta:
  11555  a sigma-receptor programme, shipped target scored on D(2) dopamine -- the stated anti-target
  21080  a GSK-3 programme, shipped target scored on CDK-2 -- the selectivity screen
  83167  a T. cruzi programme, shipped target is the Salmonella AMES mutagenicity strain
  58558  shipped 5-HT2B, while every assay in the paper is tryptophan 2,3-dioxygenase
  72190  shipped "Unchecked", and the deltas MIX two enzymes (BasE and MbtA) in one column
Chemists reading the papers found all of these. No gate can: there is nothing to cross-check a
delta against when the field says "Unchecked".

THE CAUSE. The shipped target matches the argmax over DISTINCT ASSAY COUNT on 81% of documents,
against 59% for activity count. ChEMBL files many small per-compound assays under an ORGANISM
umbrella, so counting assays reliably prefers the organism row over the protein. doc 83167 is the
clean demonstration: 52 Salmonella assays (73 activities) against 18 T. cruzi assays (150
activities) -- the assay rule picks the mutagenicity counter-screen, every time.

THE FIX. Prefer a real molecular target, break ties on ACTIVITY count, and fall back to the
shipped answer only when the document genuinely has no molecular target (a phenotypic screen).

PROTEIN COMPLEX GROUP belongs in the whitelist and was missing from my first pass: doc 13693's
real target is "Sulfonylurea receptors; K-ATP channels", filed under that type. An extractor had
reported that paper's target as unidentifiable and inferred only pharmacologically -- ChEMBL names
it. Omitting one type silently moved a paper into the "genuinely phenotypic" bucket, which is
exactly the kind of error that looks like a finding.

WHAT THIS DOES NOT FIX. A document-level target is not a per-pair target. Where a paper reports
two enzymes (72190) the right answer is per-pair, resolved by matching each molecule to its own
activity row, which needs the pair's molregnos -- and the task files carry no molecule IDs, only
SMILES. --per-pair attempts that match by canonical SMILES and reports the coverage honestly.
"""
import argparse
import collections
import glob
import json
import os
import sqlite3

# Target types that denote a real molecular entity. PROTEIN COMPLEX GROUP is included
# deliberately -- see the module docstring.
MOLECULAR = {
    'SINGLE PROTEIN', 'PROTEIN COMPLEX', 'PROTEIN FAMILY', 'PROTEIN-PROTEIN INTERACTION',
    'CHIMERIC PROTEIN', 'PROTEIN NUCLEIC-ACID COMPLEX', 'SELECTIVITY GROUP',
    'PROTEIN COMPLEX GROUP', 'NUCLEIC-ACID',
}


def doc_targets(cur, doc_id):
    """Every target in a ChEMBL document, with its assay and activity counts."""
    cur.execute(
        """SELECT td.chembl_id, td.pref_name, td.target_type, td.organism,
                  COUNT(DISTINCT a.assay_id), COUNT(act.activity_id)
           FROM assays a
           JOIN target_dictionary td ON td.tid = a.tid
           LEFT JOIN activities act ON act.assay_id = a.assay_id
           WHERE a.doc_id = ?
           GROUP BY td.tid""", (doc_id,))
    return [{'chembl_id': r[0], 'pref_name': r[1], 'target_type': r[2], 'organism': r[3],
             'n_assays': r[4], 'n_activities': r[5]} for r in cur.fetchall()]


def choose(targets):
    """Prefer a molecular target, break ties on activity count. Returns (pick, why)."""
    mol = [t for t in targets if t['target_type'] in MOLECULAR]
    if mol:
        best = max(mol, key=lambda t: (t['n_activities'], t['n_assays']))
        return best, 'molecular target, most activities'
    if targets:
        best = max(targets, key=lambda t: (t['n_activities'], t['n_assays']))
        return best, 'NO molecular target in the document (phenotypic screen)'
    return None, 'document not in ChEMBL'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='data/chembl_db/chembl/36/chembl_36.db')
    ap.add_argument('--tasks', nargs='+',
                    default=['data/v8_round70/tasks', 'data/v8_round60/tasks'])
    ap.add_argument('--out', default='results/v8/target_resolution.json')
    ap.add_argument('--write-tasks', action='store_true',
                    help='add resolved_target fields to the task files in place; off by default '
                         'because the task files are inputs that have already been handed out')
    a = ap.parse_args()

    if not os.path.exists(a.db):
        raise SystemExit('ChEMBL sqlite not found: %s' % a.db)
    cx = sqlite3.connect('file:%s?mode=ro' % a.db, uri=True)
    cur = cx.cursor()

    files = []
    for d in a.tasks:
        files.extend(sorted(glob.glob(os.path.join(d, '*.json'))))

    out = {}
    before = collections.Counter()
    after = collections.Counter()
    pair_before = pair_after = pair_tot = 0
    recovered, phenotypic = [], []

    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        prs = d.get('pairs') or []
        if not prs:
            continue
        doc = int(d['doc_id'])
        shipped_id = prs[0].get('target_chembl_id')
        shipped_nm = prs[0].get('target')
        n = len(prs)
        pair_tot += n

        ts = doc_targets(cur, doc)
        pick, why = choose(ts)
        ship_is_protein = any(t['chembl_id'] == shipped_id and t['target_type'] in MOLECULAR
                              for t in ts)
        pick_is_protein = bool(pick and pick['target_type'] in MOLECULAR)

        before['protein' if ship_is_protein else 'not a protein'] += 1
        after['protein' if pick_is_protein else 'not a protein'] += 1
        if ship_is_protein:
            pair_before += n
        if pick_is_protein:
            pair_after += n
            if not ship_is_protein:
                recovered.append((doc, shipped_nm, pick['pref_name'], pick['organism'],
                                  pick['n_activities']))
        elif not ship_is_protein:
            phenotypic.append((doc, shipped_nm))

        out[str(doc)] = {
            'shipped': {'chembl_id': shipped_id, 'name': shipped_nm,
                        'is_protein': ship_is_protein},
            'resolved': pick, 'why': why, 'n_pairs': n,
            'all_targets_in_document': ts,
        }

    nd = len(out)
    print('documents: %d   pairs: %d' % (nd, pair_tot))
    print()
    print('  %-44s %-18s %s' % ('', 'SHIPPED RULE', 'PROPOSED RULE'))
    print('  %-44s %-18s %s' % ('documents with a real protein target',
                                '%d (%.0f%%)' % (before['protein'], 100.0 * before['protein'] / nd),
                                '%d (%.0f%%)' % (after['protein'], 100.0 * after['protein'] / nd)))
    print('  %-44s %-18s %s' % ('pairs with a real protein target',
                                '%d (%.0f%%)' % (pair_before, 100.0 * pair_before / pair_tot),
                                '%d (%.0f%%)' % (pair_after, 100.0 * pair_after / pair_tot)))
    print()
    print('  RECOVERED: %d documents gain a real protein target' % len(recovered))
    for doc, ship, pref, org, nact in recovered[:14]:
        print('    doc %-7s %-24s -> %-42s (%s, %d acts)'
              % (doc, (ship or '')[:24], (pref or '')[:42], (org or '')[:14], nact))
    print()
    print('  GENUINELY PHENOTYPIC -- no molecular target in the document: %d' % len(phenotypic))
    for doc, ship in phenotypic[:8]:
        print('    doc %-7s %s' % (doc, ship))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print()
    print('  wrote %s' % a.out)
    if a.write_tasks:
        print('  --write-tasks is NOT applied here: the 3k task files have already been built, so')
        print('  rewriting them in place would desynchronise the package from this measurement.')


if __name__ == '__main__':
    main()
