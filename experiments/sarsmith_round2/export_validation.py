"""Materialize only the validation population using the frozen reference builder."""
import json,sys
from pathlib import Path
import pandas as pd
from exposure12k import refs12

def export(dataset,out):
    table=pd.read_parquet(dataset/'validation.parquet')
    table=table[table.core]
    refs=refs12('validation')
    assert len(table)==1124 and len(refs)==308 and table.paper_id.nunique()==112
    with out.open('x') as stream:
        for q,g in table.groupby('prompt_group_M2'):
            r=refs[q]
            assert set(g.paper_id)=={r.paper_id}
            print(json.dumps(dict(query_id=q,paper_id=r.paper_id,parent=r.parent_key,
                objective=g.G.iloc[0],D=sorted(r.D),E=sorted(r.E),P=sorted(r.P),
                plans=g[['episode_uid','H','S','Y']].drop_duplicates().fillna('').to_dict('records'))),file=stream)
if __name__=='__main__':export(Path(sys.argv[1]),Path(sys.argv[2]))
