"""Retrospective audit only. Never adjust eligibility based on these diagnostics."""
import csv,json,sys
from collections import Counter
from pathlib import Path
from functools import lru_cache
from reinvent.chemistry.conversions import convert_to_standardized_smiles
from mol2mol_data import sha

def audit(root, refs):
    clean={x["query_id"] for x in json.loads((root/"queries.json").read_text())}
    queries=[json.loads(line) for line in refs.read_text().splitlines()]
    assert len(clean)==256 and len({x["query_id"] for x in queries})==len(queries)==308
    assert clean <= {x["query_id"] for x in queries}
    config=json.loads((root/"datasets.json").read_text())
    norm=lru_cache(None)(convert_to_standardized_smiles)
    rows=[]
    for arm in ("12K","Extended"):
        source=root/(arm+".csv")
        assert sha(source)==config["summary"][arm]["sha256"]
        with source.open() as f:
            pairs={(r["Xs"],r["Ys"]) for r in csv.DictReader(f)}
        freq=Counter(x for x,y in pairs)
        with (root.parent/(arm+".parents.csv")).open("w") as f:
            writer=csv.writer(f)
            writer.writerow(["parent","distinct_products"])
            writer.writerows(sorted(freq.items()))
        for q in queries:
            x=norm(q["parent"])
            for scope in "DEP":
                ys={norm(y) for y in q[scope]}
                assert x and all(ys)
                rows.append(dict(arm=arm,query=q["query_id"],paper=q["paper_id"],clean=q["query_id"] in clean,
                     scope=scope,targets=len(ys),forward=sum((x,y) in pairs for y in ys),
                     reverse=sum((y,x) in pairs for y in ys),prior_targets=freq[x]))
    with (root.parent/"overlap.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for k in sorted({(r["arm"],r["scope"],r["clean"]) for r in rows}):
        group=[r for r in rows if (r["arm"],r["scope"],r["clean"])==k]
        print(k,len(group),{s:sum(bool(r[s]) for r in group) for s in ("forward","reverse","prior_targets")})
if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
