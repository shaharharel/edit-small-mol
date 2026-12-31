"""Reproduce an already released internal control, never load round-two test predictions."""
from official import root,met,unpack
from exposure12k import refs12
import json
refs=refs12()
assert len(refs)==520
hits=[]
for q,r in refs.items():
 doc=json.loads((root/'sealed/M1'/(q+'.json')).read_text())
 raw=unpack('M1',q,doc)
 stream=met.AttemptStream(q,r.parent_key,raw)
 v=met.score_query(stream,{k:getattr(r,k) for k in 'DEP'},20)
 hits.append(int(v.hit['D']))
print('Historical M1 Exact Hit@20',sum(hits),len(hits))
assert sum(hits)==46
