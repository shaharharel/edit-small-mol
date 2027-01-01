"""Full-stream legacy specificity diagnostics. The pair sweeps are quadratic."""
from collections import defaultdict
from pathlib import Path
import json

from sarsmith_eval.io.evaluation import encode, records, sha
import memorization_instruments as instruments
import reasoning_specificity as specificity
import source_supervision_quality as supervision


def cross_paper(units, field, refs):
    paper = {q: ref["paper_id"] for q, ref in refs.items()}
    source = [{field:t, "paper_id":paper[q], "parent_smiles":refs[q]["parent"]} for q,t in units]
    distinct, publication, _ = supervision.distinct_units(source,field)
    wrapped = [{"query_id":q,"attempts":[{"raw_text":f"<{field}>{t}</{field}>"}]}
               for q,t in units]
    return dict(
        field=field,
        scope="All provided draws, once per field draw. Cross-paper pairs are dependent.",
        units=len(units),
        nonempty=sum(bool(t.strip()) for _,t in units),
        reuse=specificity.reuse_split(wrapped,paper),
        near_duplicate=specificity.near_duplicate_sweep(units,paper),
        length_matching=specificity.length_matched_overlap(units,paper),
        publication_vocabulary=instruments.publication_vocabulary(distinct,publication),
        chemical_association=instruments.chemistry_within_paper(source,field),
    )


def build(out):
    refs={r["query_id"]:r for r in records(out/"references.jsonl")}
    cache=out/".secondary"
    cache.mkdir(exist_ok=True)
    draws=defaultdict(dict)
    for r in records(out/"plans.jsonl"):
        for field,idx in [("hypothesis","hypothesis_index"),("strategy","plan_index")]:
            draws[r["model"],field][r["query"],r[idx]]=r[field]
    signatures=[sha(Path(m.__file__).read_bytes()) for m in (specificity,supervision,instruments)]
    signatures.extend([sha(Path(__file__).read_bytes()),sha((out/"references.jsonl").read_bytes())])
    rows=[]
    for (model,field), entries in sorted(draws.items()):
        units=[(q,t) for (q,_),t in entries.items()]
        p=cache/(sha(encode((model,field,units,signatures)))+".json")
        if not p.exists():
            print('Cross-publication diagnostics',model,field,len(units),flush=True)
            tmp=p.with_suffix('.tmp')
            tmp.write_bytes(encode(dict(model=model,**cross_paper(units,field,refs))))
            tmp.replace(p)
        rows.append(json.loads(p.read_bytes()))
    temp=out/'.secondary.tmp'
    temp.write_bytes(encode(rows))
    temp.replace(out/'cross_publication.json')
