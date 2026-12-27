"""Stream the published MMP corpus and record which panel molecules/pairs appear.

CLAIM LEVEL: PUBLISHED-CORPUS OVERLAP. This is He et al. 2022's released MMP dataset
(the lineage REINVENT4 Table 4 identifies the mol2mol MMP prior with). It is NOT the
prior's own training pair list -- that checkpoint ships no pair list, only
`origina_data_source: "ChEMBL 28"` -- so nothing here can establish MEMBERSHIP.

Memory is O(panel), not O(corpus): the panel holds ~1,800 molecules, so the corpus is
streamed and tested against a hash set rather than loaded.
"""
import csv, json, sys
csv.field_size_limit(10**7)

panel = json.load(open(sys.argv[1]))        # {'mols': [...], 'pairs': [[p,r],...]}
corpus_csv = sys.argv[2]
out_path = sys.argv[3]

mols = set(panel['mols'])
want_pairs = {tuple(p) for p in panel['pairs']}

present_mols = {}            # molecule -> first (Doc_ID, Year) seen
present_pairs = {}           # (src,tgt) -> (Doc_ID, Year)
chembl_ids = {}              # molecule -> ChEMBL ID as the corpus labels it
n = 0
with open(corpus_csv, newline='') as fh:
    r = csv.DictReader(fh)
    for row in r:
        n += 1
        s, t = row['Source_Mol'], row['Target_Mol']
        s_in, t_in = s in mols, t in mols
        if not (s_in or t_in):
            continue
        meta = (row.get('Doc_ID'), row.get('Year'))
        if s_in:
            present_mols.setdefault(s, meta)
            chembl_ids.setdefault(s, row.get('Source_Mol_ID'))
        if t_in:
            present_mols.setdefault(t, meta)
            chembl_ids.setdefault(t, row.get('Target_Mol_ID'))
        if s_in and t_in:
            present_pairs.setdefault((s, t), meta)

json.dump({'corpus_rows': n,
           'present_mols': {k: list(v) for k, v in present_mols.items()},
           'present_pairs': [[a, b, m[0], m[1]] for (a, b), m in present_pairs.items()],
           'chembl_ids': chembl_ids},
          open(out_path, 'w'))
print(f"streamed {n} corpus rows | panel molecules present {len(present_mols)} of {len(mols)} "
      f"| directed pairs among panel molecules {len(present_pairs)}")
