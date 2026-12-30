import hashlib,json,time
from reconcile_shard import retryable
def test_terminal(tmp_path):
 c=tmp_path/'M1-0';c.mkdir();(c/'id').write_text('111')
 f=tmp_path/'release';f.write_text(json.dumps(dict(model='M1',shards=[[0,2]])))
 (tmp_path/'test_XG.jsonl').write_text('{"query_id":"a"}\n{"query_id":"b"}')
 state=dict(checked=time.time(),jobs={'111':dict(claim='M1-0',state='TIMEOUT')})
 def probe(active,rows):
  return retryable(tmp_path,c,f,'/private/chechik-lab/harelsh2/biu-experiments/sar12_m',lambda cmd:hashlib.sha256(f.read_bytes()).hexdigest()+' release/M1.json\n'+rows,active,state)
 assert not probe({'111'},'a.json 123')
 assert not probe(set(),'a.json 123\nb.json 87')
 assert not probe(set(),'a.json 0')
 assert not probe(set(),'')
 assert probe(set(),'a.json 123')
 assert not probe(set(),'a.json 123')
